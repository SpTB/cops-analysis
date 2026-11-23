"""Immutable portable inputs for empirical VL2 fitting and belief replay.

The exporter calls the normal preparation and ideal-reference functions once
on a machine with the existing SM3 artifacts. Cluster workers load only JSON
and compressed numeric arrays; no MATLAB, pickle or source SM3 path is needed.
All chronological learning rows are retained, not merely scored intervals.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

SCHEMA = "empirical-vl2-input-bundle-v1"


def _publish_directory(source, destination, *, timeout=2., retry_interval=.05):
    """Retry only a short PermissionError sharing window, never numerical work.

    Kept local because this runtime also executes standalone on the cluster,
    without the local vl2_batch preparation package installed.
    """
    source, destination = Path(source), Path(destination)
    deadline = time.monotonic()+float(timeout)
    while True:
        try:
            source.rename(destination)
            return
        except PermissionError as error:
            if destination.exists() or time.monotonic() >= deadline:
                try:
                    _write_json(source/'publish_failure.json',
                        {'error':repr(error),'destination':str(destination),
                         'note':'Complete staging data preserved; publication did not succeed.'})
                except OSError:
                    # A genuine ACL failure may also forbid a diagnostic
                    # write. Keep the original publication exception intact.
                    pass
                raise
            time.sleep(min(float(retry_interval), max(0., deadline-time.monotonic())))


def _json(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if value is pd.NA or value is pd.NaT:
        return {"__missing__": True}
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else {"__float__": str(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Portable metadata keys must be strings")
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return {"__ndarray__": _json(value.tolist()), "dtype": value.dtype.str}
    if isinstance(value, pd.Timestamp):
        return {"__timestamp__": value.isoformat()}
    raise TypeError(f"Unsupported portable metadata type: {type(value).__name__}")


def _unjson(value):
    if isinstance(value, list):
        return [_unjson(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "__float__" in value:
        return float(value["__float__"])
    if "__missing__" in value:
        return pd.NA
    if "__ndarray__" in value:
        return np.asarray(_unjson(value["__ndarray__"]), dtype=value["dtype"])
    if "__timestamp__" in value:
        return pd.Timestamp(value["__timestamp__"])
    return {key: _unjson(item) for key, item in value.items()}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(_canonical({"dtype": array.dtype.str, "shape": array.shape}))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def write_tree(prefix, value):
    """Write a small dictionary/list tree whose large leaves are numeric arrays."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}

    def pack(item):
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError("Object arrays are forbidden in portable numeric inputs")
            key = f"a{len(arrays):05d}"
            arrays[key] = item
            return {"__array__": key, "dtype": item.dtype.str, "shape": list(item.shape),
                    "sha256": _array_sha256(item)}
        if isinstance(item, dict):
            return {str(key): pack(child) for key, child in item.items()}
        if isinstance(item, tuple):
            return {"__tuple__": [pack(child) for child in item]}
        if isinstance(item, list):
            return [pack(child) for child in item]
        return _json(item)

    encoded = pack(value)
    np.savez_compressed(str(prefix)+".npz", **arrays)
    _write_json(str(prefix)+".json", encoded)
    return hashlib.sha256(_canonical(encoded)).hexdigest()


def read_tree(prefix, *, verify=True):
    prefix = Path(prefix)
    encoded = _read_json(str(prefix)+".json")
    with np.load(str(prefix)+".npz", allow_pickle=False) as archive:
        def unpack(item):
            if isinstance(item, list):
                return [unpack(child) for child in item]
            if isinstance(item, dict) and "__array__" in item:
                array = archive[item["__array__"]]
                if array.dtype.str != item["dtype"] or list(array.shape) != item["shape"]:
                    raise ValueError("Portable array shape/dtype does not match its manifest")
                if verify and _array_sha256(array) != item["sha256"]:
                    raise ValueError("Portable array content checksum mismatch")
                return array
            if isinstance(item, dict) and "__tuple__" in item:
                return tuple(unpack(child) for child in item["__tuple__"])
            if isinstance(item, dict) and not any(key.startswith("__") for key in item):
                return {key: unpack(child) for key, child in item.items()}
            return _unjson(item)
        return unpack(encoded)


def write_frame(prefix, frame):
    """Columnar, categorical compressed table with no optional Parquet dependency."""
    frame = frame.reset_index(drop=True)
    columns, arrays = [], {}
    for index, name in enumerate(frame.columns):
        if not isinstance(name, str):
            raise TypeError("Portable table columns must have string names")
        series = frame[name]
        key = f"c{index:04d}"
        if isinstance(series.dtype, pd.CategoricalDtype):
            arrays[key] = series.cat.codes.to_numpy()
            spec = {"name": name, "kind": "categorical", "array": key,
                    "categories": _json(series.cat.categories.tolist()), "ordered": series.cat.ordered}
        elif series.dtype.kind in "biufcMm" and not pd.api.types.is_extension_array_dtype(series.dtype):
            array = series.to_numpy(copy=False)
            if array.dtype.kind in "Mm":
                array = array.view(np.int64)
            arrays[key] = array
            spec = {"name": name, "kind": "numeric", "array": key, "dtype": str(series.dtype)}
        else:
            # JSON dictionaries retain mixed scalars/lists exactly. Ordinary
            # string identity columns load as categoricals to avoid millions
            # of repeated Python strings in each fitting process.
            dictionary, lookup, codes = [], {}, np.empty(len(series), dtype=np.int32)
            values = series.tolist()
            strings = all(value is None or value is pd.NA or isinstance(value, str) for value in values)
            for row, value in enumerate(values):
                encoded = _json(value)
                label = _canonical(encoded)
                if label not in lookup:
                    lookup[label] = len(dictionary)
                    dictionary.append(encoded)
                codes[row] = lookup[label]
            arrays[key] = codes
            spec = {"name": name, "kind": "dictionary", "array": key, "values": dictionary,
                    "dtype": str(series.dtype), "string_categories": strings}
        columns.append(spec)
    return write_tree(prefix, {"schema": "portable-frame-v1", "n_rows": len(frame),
                               "columns": columns, "arrays": arrays})


def read_frame(prefix, *, verify=True):
    packed = read_tree(prefix, verify=verify)
    if packed["schema"] != "portable-frame-v1":
        raise ValueError("Unsupported portable table schema")
    result = {}
    for spec in packed["columns"]:
        array = packed["arrays"][spec["array"]]
        if spec["kind"] == "categorical":
            result[spec["name"]] = pd.Categorical.from_codes(array,
                categories=_unjson(spec["categories"]), ordered=spec["ordered"])
        elif spec["kind"] == "numeric":
            result[spec["name"]] = array.astype(spec["dtype"], copy=False)
        else:
            dictionary = [_unjson(value) for value in spec["values"]]
            if spec["string_categories"]:
                values = [dictionary[int(index)] for index in array]
                result[spec["name"]] = pd.Categorical(values)
            else:
                values = np.empty(len(array), dtype=object)
                values[:] = [dictionary[int(index)] for index in array]
                series = pd.Series(values)
                try:
                    series = series.astype(spec["dtype"])
                except (TypeError, ValueError):
                    pass
                result[spec["name"]] = series
    frame = pd.DataFrame(result, index=pd.RangeIndex(packed["n_rows"]))
    if len(frame) != packed["n_rows"]:
        raise ValueError("Portable table row count mismatch")
    return frame


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(child) for key, child in value.items()})
    if isinstance(value, list):
        return [_namespace(child) for child in value]
    return value


def _compact_ex(session, history):
    """Only task metadata read by the existing ideal/geometry implementations."""
    ex = session.get("ex")
    setup = _field(ex, "setup")
    cops = _field(_field(ex, "exp"), "CoPs")
    ctl, graph = _field(cops, "ctl"), _field(cops, "graph")
    screen = np.asarray(_field(setup, "screenRect", history["reward_map_rect_px"]), float).reshape(-1)
    if screen.size < 4 or not np.isfinite(screen[:4]).all():
        raise ValueError("Source session needs a finite screen rectangle for replay")
    reward_type = np.asarray(_field(ctl, "reward_type", "mult")).reshape(-1)
    independent = np.asarray(_field(ctl, "independent_accumulation", 0)).reshape(-1)
    dims = np.asarray(_field(graph, "texture_dims", []), float).reshape(-1)
    size = np.asarray(_field(graph, "size_mult", np.nan)).reshape(-1)
    packed = {"setup": {"screenRect": screen[:4].tolist()}, "exp": {"CoPs": {
        "ctl": {"reward_type": str(reward_type[0]) if reward_type.size else "mult",
                "independent_accumulation": float(independent[0]) if independent.size else 0.},
        "graph": {"texture_dims": dims.tolist(),
                  "size_mult": float(size[0]) if size.size else np.nan}}}}
    return packed


def _model_modules(notebooks_root=None):
    if notebooks_root is not None:
        root = Path(notebooks_root).resolve()
        sys.path.insert(0, str(root))
    core = importlib.import_module("vlfitting")
    beliefs = importlib.import_module("vlfitting_beliefs")
    if notebooks_root is not None:
        for module in (core, beliefs):
            if Path(module.__file__).resolve().parent != root:
                raise RuntimeError("Requested source root differs from an already imported VL2 module; use a fresh process")
    return core, beliefs


def _source_hashes(core, beliefs):
    modules = [core, beliefs, importlib.import_module("vlfitting_learners"),
               importlib.import_module("vlfitting_history"), importlib.import_module("rewlearn")]
    return {Path(module.__file__).name: file_sha256(module.__file__) for module in modules}


def _file_records(folder):
    return {str(path.relative_to(folder)).replace("\\", "/"):
            {"sha256": file_sha256(path), "bytes": path.stat().st_size}
            for path in sorted(folder.rglob("*")) if path.is_file()}


def _checked_path(root, relative):
    path = (Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Bundle path escapes its input directory")
    return path


def _verify_files(root, files):
    for relative, record in files.items():
        path = _checked_path(root, relative)
        if not path.is_file() or path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"Input archive integrity check failed: {relative}")


def _session_content(folder):
    names={"history":"history","operator":"operator","frame":"frame",
           "steps":"steps","events":"events","fixed_values":"fixed_values"}
    content={key:hashlib.sha256(_canonical(_read_json(folder/(name+".json")))).hexdigest()
             for key,name in names.items()}
    if (folder/"trials.json").exists():
        content["trials"]=hashlib.sha256(_canonical(_read_json(folder/"trials.json"))).hexdigest()
    content["history_tables"]={path.stem:hashlib.sha256(_canonical(_read_json(path))).hexdigest()
                               for path in sorted(folder.glob("history_table_*.json"))}
    if (folder/"recorded_events.json").exists():
        content["recorded_events"] = hashlib.sha256(_canonical(_read_json(folder/"recorded_events.json"))).hexdigest()
    content["metadata"]=_read_json(folder/"session.json")
    return content


def _paused_trial_ids(coverage):
    """Whole uncovered trials, including an otherwise irrelevant terminal tail."""
    values = []
    for key in ("missing_history_trials", "unscored_tail_missing_history_trials"):
        current = coverage.get(key, [])
        if isinstance(current, (list, tuple, np.ndarray)):
            values.extend(int(value) for value in current)
    return sorted(set(values))


def _paused_session_view(session, history, coverage):
    """Apply the explicit incomplete-history approximation to EVERY learner.

    Associative replays consume frozen observed masks. The fixed ideal consumes
    gaze and event tables instead, so muting only prepared event_count would
    silently give it extra evidence. Keep chronological rows/resets and archive
    original releases and gaze separately; never alter source recordings.
    """
    paused = _paused_trial_ids(coverage)
    if not paused:
        return session, history
    session, history = dict(session), {key:value for key,value in history.items()
                                       if not key.startswith("_jax")}
    steps = session["steps"].copy()
    original_mask = steps.trial.isin(paused).to_numpy(bool)
    order = np.asarray(history["order"], int)
    if len(steps) != int(history["n_steps"]) or order.shape != (len(steps),):
        raise ValueError("Paused history does not match chronological session rows")
    ordered_mask = original_mask[order]
    # Censor evidence, not the known physical release/refractory clock. The
    # existing replay observed=False branch reads these release times without
    # making a spatial/associability update.
    for key in ("learning_interval_observed", "probabilities"):
        history[key] = np.array(history[key], copy=True)
        history[key][ordered_mask] = False if key == "learning_interval_observed" else 0
    history["paused_history_trials"] = paused
    history["incomplete_history_policy"] = "pause"
    # The ideal's point-rate is exactly zero when gaze is missing. With all
    # release events removed, its within-trial survival evidence is neutral.
    for coordinate in ("gaze_x_px", "gaze_y_px"):
        if coordinate not in steps:
            raise ValueError("Ideal pause policy requires calibrated gaze columns")
        steps["recorded_"+coordinate] = steps[coordinate].to_numpy(copy=True)
        steps.loc[original_mask, coordinate] = np.nan
    events = session.get("events", pd.DataFrame()).copy()
    if len(events):
        omitted = events.trial.isin(paused)
    else:
        omitted = pd.Series(False, index=events.index, dtype=bool)
    recorded = events.copy()
    recorded["ignored_by_history_pause"] = omitted.to_numpy(bool)
    session.update(steps=steps, events=events.loc[~omitted].reset_index(drop=True),
        recorded_events=recorded, paused_history_trials=paused,
        paused_history_steps=int(original_mask.sum()), paused_history_rewards=int(omitted.sum()),
        incomplete_history_policy="pause",
        ideal_pause_semantics="zero gaze exposure and filtered releases in entire uncovered trials")
    return session, history


def export_dataset(dataset, destination, *, notebooks_root=None, prepare_options=None,
                   n_folds=5, seed=2026, threshold_sd_points=40., reward_rate_scale=1.,
                   label="Frozen empirical VL2 physical sessions"):
    """Export one immutable cohort using the ordinary local preparation code.

    Configure JAX CPU before calling when prepare_options['engine']='jax'.
    Destination must not exist. This function does not fit any value model.
    """
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite immutable input bundle: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    core, beliefs = _model_modules(notebooks_root)
    options = dict(grid_shape=31, latency_spread_ms=25., min_bout_age_sec=.1, max_gap_sec=.1,
        sensory_representation="sm3_undelayed", initial_rate=.5, eligibility_tau=.9,
        engine="jax", jax_precision="float64", value_scaling="uniform_density", missing_history_policy="error")
    options.update(prepare_options or {})
    raw_sessions = list(dataset["sessions"])
    source_ids = [str(session["session_id"]) for session in raw_sessions]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Physical session identities must be unique")
    prepared = core.prepare_dataset(dataset, **options)
    frame = prepared["frame"].reset_index(drop=True).copy()
    frame["global_row_id"] = np.arange(len(frame), dtype=np.int64)
    prepared["frame"] = frame
    no_learning_values = core.replay_aligned(prepared, "no_learning", {"alpha": 0.})
    source_lookup = dict(zip(source_ids, raw_sessions))
    coverage_lookup = {str(row["session_id"]): row
                      for row in prepared["history_coverage"].to_dict("records")}
    source_hashes = _source_hashes(core,beliefs)
    fold_records = []
    for animal in pd.unique(frame.animal.astype(str)):
        current = frame.loc[frame.animal.astype(str).eq(animal)]
        folds, unit = core.make_folds(current, n_folds=n_folds, cv_unit="session", seed=seed)
        for number, train, test, heldout in folds:
            fold_records.append({"animal": animal, "fold": int(number), "cv_unit": unit,
                "train_sessions": pd.unique(current.loc[train, "session_id"].astype(str)).tolist(),
                "test_sessions": list(map(str, heldout))})
    config = {**options, "n_folds_requested": int(n_folds), "seed": int(seed), "cv_unit": "session",
        "threshold_sd_points": float(threshold_sd_points), "reward_rate_scale": float(reward_rate_scale),
        "prior_sd_deg": None, "belief_reset_unit": "physical_source_file"}
    session_records = []
    with tempfile.TemporaryDirectory(prefix=destination.name+".staging-", dir=destination.parent) as directory:
        staging = Path(directory)
        write_frame(staging/"history_coverage", prepared["history_coverage"])
        for key in ("summary", "failures"):
            if isinstance(dataset.get(key), pd.DataFrame):
                write_frame(staging/key, dataset[key])
        if dataset.get("cohort_audit") is not None:
            _write_json(staging/"cohort_audit.json",_json(dataset["cohort_audit"]))
        for index, (history, operator, (start, stop)) in enumerate(zip(prepared["histories"], prepared["operators"], prepared["session_ranges"])):
            identity = str(frame.iloc[start].session_id)
            if not frame.iloc[start:stop].session_id.astype(str).eq(identity).all():
                raise ValueError("Prepared session ranges are not contiguous physical sessions")
            original = source_lookup[identity]
            session = dict(original)
            session["steps"] = original["steps"].sort_values(["trial", "step_onset_abs", "step"], kind="stable").reset_index(drop=True)
            if options["missing_history_policy"] == "pause":
                session, history = _paused_session_view(session, history, coverage_lookup.get(identity, {}))
                prepared["histories"][index] = history
                if frame.iloc[start:stop].trial.isin(session.get("paused_history_trials", [])).any():
                    raise ValueError("A paused whole trial still has scored rows; explicitly remove its score mask before export")
            session["reward_map_rect_px"] = np.asarray(history["reward_map_rect_px"])
            session["px_per_degree"] = float(history["px_per_degree"])
            packed_ex = _compact_ex(session, history)
            import rewlearn
            if not np.allclose(rewlearn._reward_map_rect(_namespace(_unjson(_json(packed_ex)))), history["reward_map_rect_px"], rtol=0., atol=1e-9):
                raise ValueError("Compact task geometry does not reproduce the original reward-map rectangle")
            ideal = beliefs.prepare_ideal_reference(session, history,
                threshold_sd_points=threshold_sd_points,reward_rate_scale=reward_rate_scale,
                prior_sd_deg=None,store_snapshots=False)["values"]
            ideal_aligned = core._alignment_values(np.asarray(ideal), operator[0], operator[1])
            if ideal_aligned.shape != (stop-start,2) or not np.isfinite(ideal_aligned).all():
                raise ValueError("Fixed ideal values do not match the common scored rows")
            relative = f"sessions/{index:04d}_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
            folder = staging/relative
            folder.mkdir(parents=True)
            history_tables={key:value for key,value in history.items() if isinstance(value,pd.DataFrame)}
            history_content = {key:value for key,value in history.items()
                               if not key.startswith("_jax") and key not in history_tables}
            history_sha = write_tree(folder/"history", history_content)
            history_table_files={}
            for table_index,(name,table) in enumerate(history_tables.items()):
                prefix=f"history_table_{table_index:03d}"
                write_frame(folder/prefix,table)
                history_table_files[name]=prefix
            operator_sha = write_tree(folder/"operator", operator)
            frame_sha = write_frame(folder/"frame",frame.iloc[start:stop])
            step_sha = write_frame(folder/"steps",session["steps"])
            event_sha = write_frame(folder/"events",session.get("events",pd.DataFrame()))
            if isinstance(session.get("recorded_events"), pd.DataFrame):
                write_frame(folder/"recorded_events", session["recorded_events"])
            if isinstance(session.get("trials"),pd.DataFrame):
                write_frame(folder/"trials",session["trials"])
            fixed_sha = write_tree(folder/"fixed_values",{"ideal_values":np.asarray(ideal_aligned),
                "ideal_unaligned_values":np.asarray(ideal),
                "no_learning_values":np.asarray(no_learning_values[start:stop])})
            # Scalar source metadata is provenance only. Original external
            # paths are never used by load_bundle or numerical replay.
            metadata = {key:value for key,value in original.items() if
                value is None or isinstance(value,(str,bool,int,float,np.generic,Path))}
            metadata.update(session_id=identity,animal=str(frame.iloc[start].animal),
                dataset=str(frame.iloc[start]["dataset"]),ex=packed_ex,
                reward_map_rect_px=history["reward_map_rect_px"],px_per_degree=history["px_per_degree"],
                reward_duration_sec=history["refractory_period"],
                parameters={**original.get("parameters",{}),"px_per_degree":history["px_per_degree"]},
                sensory_provenance=history.get("sensory_provenance",{}),
                sensory_representation="provided",original_sensory_representation=options["sensory_representation"])
            for key in ("paused_history_trials", "paused_history_steps", "paused_history_rewards",
                        "incomplete_history_policy", "ideal_pause_semantics"):
                if key in session:
                    metadata[key] = session[key]
            _write_json(folder/"session.json",_json(metadata))
            files = _file_records(folder)
            content_sha = hashlib.sha256(_canonical(_session_content(folder))).hexdigest()
            session_records.append({"session_id":identity,"animal":metadata["animal"],
                "dataset":metadata["dataset"],"relative_path":relative,"n_steps":int(history["n_steps"]),
                "n_scored":int(stop-start),"global_range":[int(start),int(stop)],
                "n_scored_intervals":int(stop-start),"n_rows":int(stop-start),
                "source_sha256":content_sha,"files":files,
                "history_tables":history_table_files,
                "stored_bytes":sum(record["bytes"] for record in files.values())})
            print(f"Input bundle sessions exported: {index+1}/{len(prepared['histories'])}; {identity}",flush=True)
        identity = {"schema":SCHEMA,"config":_json(config),"source_hashes":source_hashes,
            "sessions":[{key:record[key] for key in ("session_id","animal","source_sha256")} for record in session_records],
            "folds":fold_records}
        manifest = {"schema":SCHEMA,"bundle_id":hashlib.sha256(_canonical(identity)).hexdigest(),
            "identity":identity,"config":_json(config),"source_hashes":source_hashes,
            "label":str(label),"created_utc":datetime.now(timezone.utc).isoformat(),
            "sessions":session_records,"folds":fold_records,"n_scored":len(frame),
            "n_source_sessions":len(raw_sessions),"excluded_session_ids":sorted(set(source_ids)-set(r["session_id"] for r in session_records)),
            "preprocessing_seconds":float(prepared["seconds"]),
            "root_files":{path.name:{"sha256":file_sha256(path),"bytes":path.stat().st_size}
                          for path in staging.iterdir() if path.is_file()}}
        manifest["fingerprint"] = manifest["bundle_id"]
        manifest["stored_bytes_before_manifest"] = sum(path.stat().st_size for path in staging.rglob("*") if path.is_file())
        _write_json(staging/"bundle.json",manifest)
        _publish_directory(staging, destination)
    return manifest


def read_manifest(path):
    root = Path(path).resolve()
    manifest = _read_json(root/"bundle.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported empirical VL2 input schema")
    if hashlib.sha256(_canonical(manifest["identity"])).hexdigest() != manifest["bundle_id"]:
        raise ValueError("Input bundle identity checksum mismatch")
    for name in ("config","source_hashes","folds"):
        if _canonical(manifest[name]) != _canonical(manifest["identity"][name]):
            raise ValueError(f"Input manifest {name} differs from its immutable identity")
    records=[{key:record[key] for key in ("session_id","animal","source_sha256")}
             for record in manifest["sessions"]]
    if _canonical(records) != _canonical(manifest["identity"]["sessions"]):
        raise ValueError("Input manifest sessions differ from their immutable identity")
    if manifest['config'].get('global_row_id_policy') == 'derived_from_session_ranges_v1':
        offset = 0
        for record in manifest['sessions']:
            count = int(record['n_scored'])
            if record.get('global_range') != [offset, offset+count] or count <= 0:
                raise ValueError('Derived prediction-row ranges must be positive, contiguous physical sessions')
            offset += count
        if offset != int(manifest['n_scored']):
            raise ValueError('Derived prediction-row ranges do not cover the frozen cohort')
    return manifest


def verify_bundle(path):
    """Verify the complete archive using streamed file checksums, not JAX/RAM."""
    root=Path(path).resolve()
    manifest=read_manifest(root)
    _verify_files(root,manifest["root_files"])
    n_files=len(manifest["root_files"])
    total_bytes=sum(record["bytes"] for record in manifest["root_files"].values())
    for record in manifest["sessions"]:
        folder=_checked_path(root,record["relative_path"])
        _verify_files(folder,record["files"])
        if hashlib.sha256(_canonical(_session_content(folder))).hexdigest() != record["source_sha256"]:
            raise ValueError(f"Input session content identity mismatch: {record['session_id']}")
        n_files+=len(record["files"])
        total_bytes+=sum(item["bytes"] for item in record["files"].values())
    return {"passed":True,"bundle_id":manifest["bundle_id"],"fingerprint":manifest["bundle_id"],
            "sessions":len(manifest["sessions"]),"files_verified":n_files,"bytes_verified":total_bytes}


def export_session_record(session, history, frame, operator, fixed_values, destination):
    """Write one policy-resolved, fold-independent physical-session shard.

    No loader, sensory preparation or learner replay is performed here. This
    is the serialization part of export_dataset, shared by the stage cache.
    """
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=False)
    session = dict(session)
    session['reward_map_rect_px'] = np.asarray(history['reward_map_rect_px'])
    session['px_per_degree'] = float(history['px_per_degree'])
    packed_ex = _compact_ex(session, history)
    import rewlearn
    if not np.allclose(rewlearn._reward_map_rect(_namespace(_unjson(_json(packed_ex)))),
                       history['reward_map_rect_px'], rtol=0., atol=1e-9):
        raise ValueError('Compact task geometry does not reproduce the original reward-map rectangle')
    local_frame = frame.reset_index(drop=True).copy()
    local_frame['global_row_id'] = np.arange(len(local_frame), dtype=np.int64)
    tables = {key:value for key,value in history.items() if isinstance(value, pd.DataFrame)}
    content = {key:value for key,value in history.items()
               if not key.startswith('_jax') and key not in tables}
    write_tree(folder/'history', content)
    table_files = {}
    for index, (name, table) in enumerate(tables.items()):
        prefix = f'history_table_{index:03d}'
        write_frame(folder/prefix, table)
        table_files[name] = prefix
    write_tree(folder/'operator', operator)
    write_frame(folder/'frame', local_frame)
    write_frame(folder/'steps', session['steps'])
    write_frame(folder/'events', session.get('events', pd.DataFrame()))
    for name in ('trials', 'recorded_events'):
        if isinstance(session.get(name), pd.DataFrame):
            write_frame(folder/name, session[name])
    write_tree(folder/'fixed_values', fixed_values)
    metadata = {key:value for key,value in session.items() if
                value is None or isinstance(value, (str, bool, int, float, np.generic, Path))}
    metadata.update(session_id=str(local_frame.iloc[0].session_id),
        animal=str(local_frame.iloc[0].animal), dataset=str(local_frame.iloc[0]['dataset']),
        ex=packed_ex, reward_map_rect_px=history['reward_map_rect_px'],
        px_per_degree=history['px_per_degree'], reward_duration_sec=history['refractory_period'],
        parameters={**session.get('parameters', {}), 'px_per_degree':history['px_per_degree']},
        sensory_provenance=history.get('sensory_provenance', {}),
        sensory_representation='provided', original_sensory_representation=history.get(
            'sensory_provenance', {}).get('representation', 'sm3_undelayed'))
    for name in ('paused_history_trials', 'paused_history_steps', 'paused_history_rewards',
                 'incomplete_history_policy', 'ideal_pause_semantics'):
        if name in session:
            metadata[name] = session[name]
    _write_json(folder/'session.json', _json(metadata))
    files = _file_records(folder)
    return dict(session_id=metadata['session_id'], animal=metadata['animal'],
        dataset=metadata['dataset'], n_steps=int(history['n_steps']), n_scored=len(local_frame),
        n_scored_intervals=len(local_frame), n_rows=len(local_frame),
        source_sha256=hashlib.sha256(_canonical(_session_content(folder))).hexdigest(),
        files=files, history_tables=table_files,
        stored_bytes=sum(record['bytes'] for record in files.values()))


def assemble_session_records(records, destination, *, config, source_hashes, core,
                             n_folds=5, seed=2026, label='Frozen physical sessions',
                             dataset_metadata=None, progress=None):
    """Assemble cached shards and new CV metadata without numerical replay.

    records contain directory, record and coverage. Source files are copied,
    not recompressed; numerical arrays are never loaded into memory here.
    Global prediction IDs are deterministically derived at load from ranges,
    so changing CV seed does not rewrite all per-session frame arrays.
    """
    import shutil
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Immutable input destination exists: '+str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    ids = [str(item['record']['session_id']) for item in records]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Physical session IDs must be nonempty and unique')
    rows = []
    for item in records:
        metadata = _unjson(_read_json(Path(item['directory'])/'session.json'))
        rows.append(dict(session_id=item['record']['session_id'], animal=item['record']['animal'],
            dataset=item['record']['dataset'], date=metadata.get('date', ''), block=metadata.get('session', 1)))
    thin = pd.DataFrame(rows)
    folds = []
    for animal in pd.unique(thin.animal.astype(str)):
        current = thin.loc[thin.animal.astype(str).eq(animal)].reset_index(drop=True)
        if int(n_folds) < 2 or len(current) < int(n_folds):
            raise ValueError(f'{animal}: {len(current)} physical files cannot provide {n_folds} session folds')
        definitions, unit = core.make_folds(current, n_folds=n_folds, cv_unit='session', seed=seed)
        if unit != 'session' or len(definitions) != int(n_folds):
            raise ValueError('Session CV must not silently fall back to another unit/fold count')
        for number, train, test, heldout in definitions:
            folds.append(dict(animal=animal, fold=int(number), cv_unit='session',
                train_sessions=current.loc[train, 'session_id'].astype(str).tolist(),
                test_sessions=list(map(str, heldout))))
    config = {**config, 'seed':int(seed), 'n_folds_requested':int(n_folds), 'cv_unit':'session',
              'global_row_id_policy':'derived_from_session_ranges_v1'}
    folder = Path(tempfile.mkdtemp(prefix=destination.name+'.staging-', dir=destination.parent))
    coverage = pd.DataFrame([item.get('coverage', {}) for item in records])
    if 'missing_history_policy' in config:
        coverage['missing_history_policy'] = config['missing_history_policy']
    write_frame(folder/'history_coverage', coverage)
    write_frame(folder/'summary', thin)
    write_frame(folder/'failures', pd.DataFrame())
    if dataset_metadata:
        _write_json(folder/'cohort_audit.json', _json(dataset_metadata))
    completed, offset = [], 0
    for index, item in enumerate(records, 1):
        record = dict(item['record'])
        relative = 'sessions/'+hashlib.sha256((record['session_id']+record['source_sha256']).encode()).hexdigest()[:24]
        target = folder/relative
        target.parent.mkdir(exist_ok=True)
        shutil.copytree(item['directory'], target)
        count = int(record['n_scored'])
        record.update(relative_path=relative, global_range=[offset, offset+count])
        offset += count
        completed.append(record)
        if progress is not None:
            progress(f'ASSEMBLE {index}/{len(records)}: {record["session_id"]} (cached arrays)')
    identity = dict(schema=SCHEMA, config=_json(config), source_hashes=source_hashes,
        sessions=[{key:record[key] for key in ('session_id','animal','source_sha256')} for record in completed],
        folds=folds)
    manifest = dict(schema=SCHEMA, bundle_id=hashlib.sha256(_canonical(identity)).hexdigest(), identity=identity,
        fingerprint=hashlib.sha256(_canonical(identity)).hexdigest(), config=_json(config),
        source_hashes=source_hashes, label=str(label), created_utc=datetime.now(timezone.utc).isoformat(),
        sessions=completed, folds=folds, n_scored=offset, n_source_sessions=len(records),
        excluded_session_ids=[], preprocessing_seconds=0.,
        root_files={path.name:{'sha256':file_sha256(path),'bytes':path.stat().st_size}
                    for path in folder.iterdir() if path.is_file()})
    manifest['stored_bytes_before_manifest'] = sum(path.stat().st_size for path in folder.rglob('*') if path.is_file())
    _write_json(folder/'bundle.json', manifest)
    _publish_directory(folder, destination)
    return manifest


def load_bundle(path, session_ids=None, *, verify=True, engine="jax",load_histories=True,load_sessions=False):
    """Load selected sessions; fixed readout jobs may omit large history arrays.

    ``load_sessions=True`` additionally returns full plotting/ideal-replay
    session objects and requires histories. Normal fitting does not need them.
    """
    root = Path(path).resolve()
    manifest = read_manifest(root)
    if load_sessions and not load_histories:
        raise ValueError("Replay session objects require load_histories=True")
    requested = None if session_ids is None else ({session_ids} if isinstance(session_ids,str) else set(map(str,session_ids)))
    known = {record["session_id"] for record in manifest["sessions"]}
    if requested is not None and not requested <= known:
        raise KeyError(f"Unknown physical sessions: {sorted(requested-known)}")
    records = [record for record in manifest["sessions"] if requested is None or record["session_id"] in requested]
    if not records:
        raise ValueError("Input bundle selection contains no physical sessions")
    if verify:
        _verify_files(root,manifest["root_files"])
    frames,histories,operators,sessions,ranges,ideal,no_learning = [],[],[],[],[],[],[]
    offset = 0
    for record in records:
        folder = _checked_path(root,record["relative_path"])
        if verify:
            prefixes = ["frame.","fixed_values."]
            if load_histories:
                prefixes += ["history.","operator.","history_table_"]
            if load_sessions:
                prefixes += ["session.","steps.","events.","trials.","recorded_events."]
            _verify_files(folder,{name:value for name,value in record["files"].items()
                                  if any(name.startswith(prefix) for prefix in prefixes)})
        frame = read_frame(folder/"frame",verify=verify)
        if len(frame) != record["n_scored"] or not frame.session_id.astype(str).eq(record["session_id"]).all():
            raise ValueError("Input session frame identity/count mismatch")
        if manifest['config'].get('global_row_id_policy') == 'derived_from_session_ranges_v1':
            start, stop = map(int, record['global_range'])
            frame['global_row_id'] = np.arange(start, stop, dtype=np.int64)
        if load_histories:
            history = read_tree(folder/"history",verify=verify)
            for name,prefix in record.get("history_tables",{}).items():
                history[name]=read_frame(folder/prefix,verify=verify)
            operator = read_tree(folder/"operator",verify=verify)
            clocks = [np.asarray(history[key]) for key in ("onset","offset","event_times")]
            if any(array.dtype != np.dtype("float64") for array in clocks):
                raise ValueError("Physical clocks must remain float64 in archived inputs")
            histories.append(history)
            operators.append(operator)
        fixed = read_tree(folder/"fixed_values",verify=verify)
        if fixed["ideal_values"].shape != (len(frame),2):
            raise ValueError("Fixed ideal readout rows mismatch")
        if load_sessions:
            metadata = _unjson(_read_json(folder/"session.json"))
            metadata["ex"] = _namespace(metadata["ex"])
            metadata["steps"] = read_frame(folder/"steps",verify=verify)
            metadata["events"] = read_frame(folder/"events",verify=verify)
            if (folder/"recorded_events.json").exists():
                metadata["recorded_events"] = read_frame(folder/"recorded_events", verify=verify)
            if (folder/"trials.json").exists():
                metadata["trials"] = read_frame(folder/"trials",verify=verify)
            metadata["sensory_mean_deg"] = history.get("sensory_means_deg")
            metadata["sensory_sd_deg"] = history.get("sensory_sd_deg")
            metadata["ideal_unaligned_values"] = fixed["ideal_unaligned_values"]
            sessions.append(metadata)
        frames.append(frame)
        ranges.append((offset,offset+len(frame)))
        offset += len(frame)
        ideal.append(fixed["ideal_values"])
        no_learning.append(fixed["no_learning_values"])
    frame = pd.concat(frames,ignore_index=True)
    coverage = read_frame(root/"history_coverage",verify=verify)
    if "session_id" in coverage:
        coverage = coverage.loc[coverage.session_id.astype(str).isin([record["session_id"] for record in records])].reset_index(drop=True)
    animals = set(frame.animal.astype(str))
    folds = []
    for fold in manifest["folds"]:
        if fold["animal"] not in animals:
            continue
        folds.append({**fold,"heldout":list(fold["test_sessions"]),
            "train":frame.session_id.astype(str).isin(fold["train_sessions"]).to_numpy(),
            "test":frame.session_id.astype(str).isin(fold["test_sessions"]).to_numpy()})
    fixed_values = {"ideal_observer":np.concatenate(ideal),"no_learning":np.concatenate(no_learning)}
    return {"manifest":manifest,"prepared":{"frame":frame,"histories":histories,
        "operators":operators,"session_ranges":ranges,"seconds":manifest["preprocessing_seconds"],
        "engine":engine,"history_coverage":coverage,"session_ids":[record["session_id"] for record in records]},
        "folds":folds,"ideal_values":fixed_values["ideal_observer"],"no_learning_values":fixed_values["no_learning"],
        "fixed_values":fixed_values,
        "sessions":sessions}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    export = sub.add_parser("export")
    export.add_argument("--dataset-cache",type=Path,required=True)
    export.add_argument("--output",type=Path,required=True)
    export.add_argument("--notebooks-root",type=Path,required=True)
    export.add_argument("--grid-shape",type=int,default=31)
    export.add_argument("--n-folds",type=int,default=5)
    export.add_argument("--seed",type=int,default=2026)
    export.add_argument("--precision",choices=("mixed","float64"),default="float64")
    export.add_argument("--label",default="Frozen empirical VL2 physical sessions")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--bundle",type=Path,required=True)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        manifest = read_manifest(args.bundle)
        print(json.dumps({key:manifest[key] for key in ("bundle_id","label","config","sessions","folds")},indent=2))
    else:
        sys.path.insert(0,str(args.notebooks_root.resolve()))
        import vlfitting_runtime
        runtime = vlfitting_runtime.configure_jax(device="cpu",preallocate=False)
        from cops_artifacts import load_joblib_portable
        dataset = load_joblib_portable(args.dataset_cache)
        manifest = export_dataset(dataset,args.output,notebooks_root=args.notebooks_root,
            prepare_options={"grid_shape":args.grid_shape,"jax_precision":args.precision},
            n_folds=args.n_folds,seed=args.seed,label=args.label)
        print(json.dumps({"bundle":str(args.output.resolve()),"bundle_id":manifest["bundle_id"],
            "sessions":len(manifest["sessions"]),"n_scored":manifest["n_scored"],
            "stored_bytes":manifest["stored_bytes_before_manifest"],"runtime":runtime},indent=2))


if __name__ == "__main__":
    main()
