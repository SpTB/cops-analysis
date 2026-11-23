"""Bounded-memory spatial diagnostics for trusted saved VL2 model fits.

Only reduced trial/block metrics are cached as JSON. Spatial map histories,
raw gaze, sensory arrays and executable pickles are never stored here.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd

from cops_paths import host_path
import vlfitting_results as saved
import vlfitting_spatial as spatial

SCHEMA = "vl2-saved-spatial-workflow-v1"
CACHE_SCHEMA = "vl2-spatial-metric-cache-v1"


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, bool, int, float)):
        return value
    return repr(value)


def _digest(value):
    return hashlib.sha256(json.dumps(_clean(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _code_hashes():
    root = Path(__file__).resolve().parent
    return {name: saved._sha256(root/name) for name in (
        "vlfitting_results.py", "vlfitting_beliefs.py", "vlfitting_spatial.py",
        "vlfitting_spatial_workflow.py")}


def _parameter_identity(fitted, models):
    frame = fitted["fold_parameters"]
    selected = frame.loc[frame.model.astype(str).isin(models)].copy()
    # Absolute download paths do not change scientific parameters.
    selected = selected.drop(columns=["result_path"], errors="ignore")
    return selected.sort_values("model").to_dict("records")


def _source_identity(result):
    source = result.get("inspection_source", {})
    if source.get("kind") == "batch":
        design = source["design"]
        code = saved.batch_code_dir(result)
        # Check actual frozen files, not merely the recorded names, even when
        # a metric cache obviates numerical replay.
        for relative, expected in design.get("source_hashes", {}).items():
            path = (code/relative).resolve()
            if not path.is_relative_to(code.resolve()):
                raise ValueError("Frozen source path escapes its code directory")
            if not path.is_file() or saved._sha256(path) != expected:
                raise ValueError(f"Frozen source checksum mismatch: {relative}")
        return dict(kind="batch", fingerprint=design.get("fingerprint"),
            bundle_fingerprint=design.get("bundle_fingerprint"),
            manifest_sha256=design.get("bundle", {}).get("manifest_sha256"),
            source_hashes=design.get("source_hashes", {}))
    path = host_path(source["path"]) if source.get("path") else None
    return dict(kind=source.get("kind"),
        saved_fit_sha256=saved._sha256(path) if path is not None and path.is_file() else None,
        saved_fit_path=str(path) if path is not None else None)


def _file_stat(path):
    path = host_path(path)
    try:
        stat = path.stat()
        return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    except OSError:
        return dict(path=str(path), unavailable=True)


def _frame_identity(frame):
    if not isinstance(frame, pd.DataFrame):
        return None
    try:
        values = pd.util.hash_pandas_object(frame, index=True, categorize=False).to_numpy()
        checksum = hashlib.sha256(values.tobytes()).hexdigest()
    except TypeError:
        checksum = hashlib.sha256(frame.to_json(orient="split",
            double_precision=15, date_format="iso").encode()).hexdigest()
    return dict(columns=list(frame.columns), dtypes=list(map(str, frame.dtypes)),
        rows=len(frame), sha256=checksum, attrs=_clean(frame.attrs))


def _array_identity(value):
    array = np.ascontiguousarray(value)
    return dict(shape=list(array.shape), dtype=str(array.dtype),
        sha256=hashlib.sha256(memoryview(array).cast("B")).hexdigest())


def _local_history_identity(session):
    # Current data are loaded before any local cache lookup. This detects new
    # state exports/calibrations, not just changes to a saved fit filename.
    paths = {key: _file_stat(value) for key, value in session.items()
             if isinstance(value, (str, Path)) and ("path" in key or key.endswith("file"))}
    fit_path = session.get("sm3_fit_path")
    if fit_path is None and session.get("predictions_path") is not None:
        prediction = host_path(session["predictions_path"])
        fit_path = prediction.parent.parent/"fits"/(prediction.stem.removesuffix("_predictions")+".joblib")
    if fit_path is not None:
        paths["paired_sm3_fit"] = _file_stat(fit_path)
    return dict(session_id=str(session["session_id"]),
        tables={key: _frame_identity(session.get(key)) for key in ("steps", "events", "trials")},
        arrays={key: _array_identity(session[key]) for key in
            ("sensory_mean_deg", "sensory_sd_deg") if key in session},
        geometry={key: _clean(session.get(key)) for key in
            ("reward_map_rect_px", "px_per_degree", "reward_duration_sec", "parameters")},
        sensory_provenance=_clean(session.get("sensory_provenance")), paths=paths)


def _batch_history_identity(result, identity, bundle_dir):
    root = saved.resolve_batch_bundle(result, bundle_dir)
    manifest = saved._read(root/"bundle.json")
    rows = [row for row in manifest.get("sessions", ()) if str(row["session_id"]) == identity]
    if len(rows) != 1:
        raise ValueError(f"Portable bundle has no unique session: {identity}")
    row = rows[0]
    folder = (root/row["relative_path"]).resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ValueError("Portable session path escapes its bundle")
    files = {}
    for name, recorded in row.get("files", {}).items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise FileNotFoundError(f"Missing portable session file: {path}")
        stat = path.stat()
        if stat.st_size != int(recorded["bytes"]):
            raise ValueError(f"Portable session file size mismatch: {path}")
        files[name] = dict(recorded, mtime_ns=stat.st_mtime_ns)
    # On a cache miss the ordinary loader additionally checks every SHA256.
    # File identity changes force a miss; no large input arrays are cached.
    return dict(bundle_id=manifest.get("bundle_id", manifest.get("fingerprint")),
        source_sha256=row.get("source_sha256"), files=files)


def _reuse_models(payload, selected, present):
    identity = selected["inspection_source"]["selection"]
    if (str(payload.get("session_id")) != identity["session_id"]
            or payload.get("selection", {}).get("fold") != identity["fold"]):
        raise ValueError("Viewer payload belongs to a different session/fold")
    if _digest(_parameter_identity(payload["fit"], present)) != _digest(_parameter_identity(selected, present)):
        raise ValueError("Viewer payload uses different fitted parameters")
    maps = {label: model for label, model in payload["models"].items()
            if str(model.get("name", label)) in present}
    names = {str(model.get("name", label)) for label, model in maps.items()}
    return maps if names == set(present) else None


def _reuse_map_identity(models):
    # Separate explicitly reused map objects from default reference replay.
    # This prevents a manually edited viewer map from poisoning the cache for
    # the same fitted parameter vector. Event banks are reduced to Reward 0.
    result = {}
    for label, model in models.items():
        fields = {key: _array_identity(model[key]) for key in
            ("snapshot_beliefs", "prior", "x_axis_px", "y_axis_px") if key in model}
        table = model.get("reward_event_snapshots", pd.DataFrame())
        if {"event_in_trial", "phase"} <= set(table):
            mask = table.event_in_trial.astype(int).eq(0) & table.phase.eq("pre_reward")
            fields["trial_starts"] = _array_identity(np.asarray(model["reward_event_snapshot_beliefs"])[mask])
        result[str(model.get("name", label))] = fields
    return result


def _pack_frame(frame):
    return json.loads(frame.to_json(orient="table", index=False, double_precision=15))


def _unpack_frame(value):
    return pd.read_json(io.StringIO(json.dumps(value)), orient="table")


def _read_cache(path, fingerprint, identity, models):
    if not path.is_file():
        return None
    try:
        record = saved._read(path)
        content = record["content"]
        if (record.get("schema") != CACHE_SCHEMA or record.get("fingerprint") != fingerprint
                or record.get("content_sha256") != _digest(content)
                or content.get("session_id") != identity
                or content.get("models") != list(models)):
            raise ValueError("cache schema/fingerprint/coverage mismatch")
        result = {key: _unpack_frame(content[key]) for key in ("trials", "blocks")}
        for frame in result.values():
            if set(frame.model.astype(str)) != set(models) or set(frame.session_id.astype(str)) != {identity}:
                raise ValueError("cached tables have different model/session coverage")
        result["metadata"] = content["metadata"]
        return result
    except (KeyError, TypeError, ValueError, OSError) as error:
        warnings.warn(f"Ignoring invalid spatial metric cache {path.name}: {error}", UserWarning)
        return None


def _write_cache(path, fingerprint, identity, models, result):
    content = dict(session_id=identity, models=list(models),
        trials=_pack_frame(result["trials"]), blocks=_pack_frame(result["blocks"]),
        metadata=_clean(result["metadata"]))
    record = dict(schema=CACHE_SCHEMA, fingerprint=fingerprint,
        content_sha256=_digest(content), content=content)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
            prefix=".spatial-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
    temporary.replace(path)


def analyze_saved_spatial(result, *, session_ids=None, models=None, animal=None,
        coverage="common", fold=None, bundle_dir=None, data_root=None,
        output_root=None, prediction_roots=None, cache_dir=None, resume=True,
        progress=True, adaptation_sd=1., include_initial_block=False,
        reference_kind="task_mapping", peak_tie_rtol=1e-10, peak_tie_atol=0.,
        reuse_payloads=None):
    """Compute spatial accuracy from saved fits without fitting or using a GPU.

    ``coverage='common'`` restricts every model to the same physical sessions
    with completed selected fits for ALL requested models. ``'available'``
    permits unequal cohorts and emits a warning. Explicit session-CV folds
    that trained on a session are rejected. Trial-CV notebooks are permitted
    but clearly marked as not wholly out-of-session evaluation.

    Cache files contain compact JSON trial/block tables only. Batch identity
    uses checked frozen source/bundle metadata; local history is loaded and
    fingerprinted before cache lookup so updated SM3 data cannot be silently
    replaced by stale diagnostics. ``reuse_payloads`` may hold viewer payloads
    returned by ``reconstruct_session_models`` with the exact same parameters.
    """
    if coverage not in {"common", "available"}:
        raise ValueError("coverage must be 'common' or 'available'")
    if reference_kind not in {"task_mapping", "gaussian_readout"}:
        raise ValueError("reference_kind must be 'task_mapping' or 'gaussian_readout'")
    if not np.isfinite(adaptation_sd) or adaptation_sd <= 0:
        raise ValueError("adaptation_sd must be finite and positive")
    requested = saved._requested_models(result, models)
    sessions = saved.session_table(result, animal=None if animal in (None, "both") else animal)
    if session_ids is not None:
        wanted = (session_ids,) if isinstance(session_ids, str) else tuple(session_ids)
        wanted = tuple(dict.fromkeys(map(str, wanted)))
        unknown = set(wanted)-set(sessions.session_id.astype(str))
        if unknown:
            raise KeyError("Unknown physical session(s): " + ", ".join(sorted(unknown)))
        sessions = sessions.loc[sessions.session_id.astype(str).isin(wanted)]
    if sessions.empty:
        raise ValueError("No saved sessions match this spatial analysis")
    code_hashes, source = _code_hashes(), _source_identity(result)
    runtime = dict(numpy_version=np.__version__, pandas_version=pd.__version__,
                   replay="numpy_reference")
    options = dict(adaptation_sd=float(adaptation_sd), include_initial_block=bool(include_initial_block),
        reference_kind=reference_kind, peak_tie_rtol=float(peak_tie_rtol), peak_tie_atol=float(peak_tie_atol))
    cohort, coverage_rows = [], []
    for row in sessions.to_dict("records"):
        identity = str(row["session_id"])
        selected = saved.select_fold_for_session(result, identity, fold=fold)
        selection = selected["inspection_source"]["selection"]
        if selection["cv_unit"] == "session" and not selection["session_held_out"]:
            raise ValueError("Spatial session-CV diagnostics require the session's held-out fold, not a training fold")
        available = set(selected["fold_parameters"].model.astype(str))
        present = tuple(name for name in requested if name in available)
        missing = tuple(name for name in requested if name not in available)
        include = bool(present) and (coverage == "available" or not missing)
        if include:
            cohort.append((identity, selected, present))
        for name in requested:
            coverage_rows.append(dict(session_id=identity, animal=row.get("animal"),
                fold=selection["fold"], model=name, selected_available=name in available,
                session_included=include, included=include and name in available,
                session_held_out=selection["session_held_out"], cv_unit=selection["cv_unit"],
                reason=("included" if include and name in available else
                    "missing_selected_fit" if name not in available else
                    "excluded_common_cohort_missing: " + ", ".join(missing))))
    coverage_table = pd.DataFrame(coverage_rows)
    if coverage == "available":
        warnings.warn("Spatial coverage='available': models may use different sessions; inspect coverage before comparing means.", UserWarning)
    if not coverage_table.session_held_out.all():
        warnings.warn("Some spatial maps use trial-CV parameters; displayed physical sessions were not wholly held out.", UserWarning)
    if not cohort:
        warnings.warn("No sessions have the required completed-model coverage; inspect the coverage table.", UserWarning)
    trial_tables, block_tables, cache_rows, metric_metadata = [], [], [], None
    directory = host_path(cache_dir) if cache_dir is not None else None
    reuse_payloads = {} if reuse_payloads is None else reuse_payloads
    for index, (identity, selected, present) in enumerate(cohort, 1):
        if progress:
            print(f"Spatial metrics: {index}/{len(cohort)}; {identity}", flush=True)
        reused = reuse_payloads.get(identity)
        maps = _reuse_models(reused, selected, present) if reused is not None else None
        local_session = reused["session"] if maps is not None else None
        if result["inspection_source"]["kind"] == "batch":
            input_identity = _batch_history_identity(result, identity, bundle_dir)
        else:
            if local_session is None:
                local_session = saved.load_local_session(selected, identity,
                    data_root=data_root, output_root=output_root, prediction_roots=prediction_roots)
            input_identity = _local_history_identity(local_session)
        fingerprint = _digest(dict(schema=SCHEMA, session_id=identity,
            parameters=_parameter_identity(selected, present), config=selected.get("config", {}),
            selection=selected["inspection_source"]["selection"], source=source,
            input_identity=input_identity, options=options, code_hashes=code_hashes,
            runtime=runtime,
            reused_maps=_reuse_map_identity(maps) if maps is not None else None))
        path = directory/(fingerprint+".json") if directory is not None else None
        measured = _read_cache(path, fingerprint, identity, present) if path is not None and resume else None
        status = "cache" if measured is not None else "built"
        if measured is None:
            if maps is None:
                # Release the validation load before constructing a fresh local
                # payload. The ordinary cached loader may reload on this miss,
                # but no learner is replayed twice and old maps are not kept.
                local_session = None
                payload = saved.reconstruct_session_models(result, identity,
                    fold=selected["inspection_source"]["selection"]["fold"], models=present,
                    bundle_dir=bundle_dir, data_root=data_root, output_root=output_root,
                    prediction_roots=prediction_roots, store_reward_event_snapshots=False,
                    allow_missing_models=False, warn_missing=False)
                local_session, maps = payload["session"], payload["models"]
            measured = spatial.evaluate_session_maps(local_session, maps, **options)
            for key in ("trials", "blocks"):
                frame = measured[key].copy()
                frame["model_label"] = frame["model"]
                frame["model"] = frame["model_name"].astype(str)
                frame["animal"] = selected["inspection_source"]["selection"].get("animal")
                frame["fold"] = selected["inspection_source"]["selection"]["fold"]
                frame["session_held_out"] = selected["inspection_source"]["selection"]["session_held_out"]
                measured[key] = frame
            if set(measured["trials"].model) != set(present):
                raise ValueError("Spatial map model names do not match the selected parameter coverage")
            if path is not None:
                _write_cache(path, fingerprint, identity, present, measured)
        metric_metadata = measured["metadata"]
        trial_tables.append(measured["trials"])
        block_tables.append(measured["blocks"])
        cache_rows.append(dict(session_id=identity, status=status,
            fingerprint=fingerprint, cache_path=str(path) if path is not None else None))
        if progress:
            print(f"  {status}; {len(present)} models, {len(measured['trials'])} trial/model rows", flush=True)
        maps, local_session = None, None
        if "payload" in locals():
            del payload
    trials = pd.concat(trial_tables, ignore_index=True) if trial_tables else pd.DataFrame()
    blocks = pd.concat(block_tables, ignore_index=True) if block_tables else pd.DataFrame()
    if not trials.empty and trials.duplicated(["session_id", "model", "trial"]).any():
        raise ValueError("Duplicate physical trial/model diagnostics")
    summaries = []
    if not trials.empty:
        for animal_name, current in trials.groupby("animal", sort=False, dropna=False):
            matched = blocks.loc[blocks.animal.isna()] if pd.isna(animal_name) else blocks.loc[blocks.animal.eq(animal_name)]
            part = spatial.summarize_spatial_metrics(current, matched)
            labels = current.groupby("model", sort=False).model_label.first()
            part["model_label"] = part.model.map(labels)
            part["animal"] = animal_name
            summaries.append(part)
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    return dict(schema=SCHEMA, trials=trials, blocks=blocks, summary=summary,
        coverage=coverage_table, metadata=dict(coverage_mode=coverage,
            requested_models=list(requested), n_requested_sessions=len(sessions),
            n_included_sessions=len(cohort), session_ids=[item[0] for item in cohort],
            whole_sessions_held_out=bool(coverage_table.loc[coverage_table.included, "session_held_out"].all()),
            weighting="per animal/model: equal trial for accuracy; equal eligible block for successful-entry latency",
            cache_contents="JSON scalar trial/block metrics only; no maps, raw gaze, or executable pickle",
            cache_records=cache_rows, source=source, code_hashes=code_hashes, runtime=runtime,
            options=options, metrics=metric_metadata))
