"""Read trusted saved VL2 fits without fitting models or initializing JAX.

Notebook joblibs retain their prediction tables. Cluster inspection reads only
the selected/fixed result JSONs until a single portable session is requested.
Downloaded reports alone do not contain sufficient state for belief replay.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import warnings

import pandas as pd

from cops_paths import host_path

SCHEMA = "empirical-vl2-associative-v1"
SESSION_PATTERN = re.compile(
    r"^(?P<dataset>.+)_(?P<animal>lychee|kaki)_(?P<date>\d{4}\.\d{2}\.\d{2})_s(?P<session>\d+)$"
)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_latest_notebook_fit(fit_root, *, animal="lychee"):
    """Choose a top-level saved fit; never descend into background/checkpoints."""
    root = host_path(fit_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Saved-fit directory does not exist: {root}")
    pattern = f"{str(animal).lower()}_*.joblib" if animal else "*.joblib"
    candidates = [path for path in root.glob(pattern) if path.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No top-level {animal or ''} VL2 fits under {root}")
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _run_root(path):
    root = host_path(path).resolve()
    if (root / "design.json").is_file():
        return root
    if (root / "run" / "design.json").is_file():
        return root / "run"
    raise FileNotFoundError(
        f"No cluster design.json in {root} or its run/ child. "
        "Use the extracted FULL results archive, not the reports-only archive."
    )


def _parse_session(identity):
    match = SESSION_PATTERN.fullmatch(str(identity))
    if match is None:
        return {"session_id": str(identity)}
    return {"session_id": str(identity), **match.groupdict(),
            "session": int(match.group("session"))}


def _readout_names(root, design):
    explicit = design.get("study", {}).get("readout_parameter_names")
    if explicit is not None:
        return tuple(explicit)
    path = root / "code/src/vlfitting.py"
    if path.is_file():
        expected = design.get("source_hashes", {}).get("src/vlfitting.py")
        if expected is not None and _sha256(path) != expected:
            raise ValueError("Frozen source checksum mismatch: src/vlfitting.py")
        for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id == "READOUT_NAMES" for target in node.targets):
                return tuple(ast.literal_eval(node.value))
    import vlfitting
    return tuple(vlfitting.READOUT_NAMES)


def _batch_result(run_dir):
    root = _run_root(run_dir)
    design = _read(root / "design.json")
    if design.get("schema") != "vl2-empirical-cluster-v1":
        raise ValueError("Not an empirical VL2 cluster run")
    rows, records = [], []
    for role, folder in (("fixed", "fixed"), ("score", "selected")):
        for path in sorted((root / folder).glob("*/*/fold_*/result.json")):
            result = _read(path)
            if result.get("status") != "completed":
                continue
            task = result.get("task", {})
            animal = str(result.get("animal", task.get("animal", path.parts[-4])))
            model = str(result.get("model", task.get("model", path.parts[-3])))
            fold = int(result.get("fold", task.get("fold", path.parent.name.split("_")[-1])))
            if (animal != path.parts[-4] or model != path.parts[-3]
                    or fold != int(path.parent.name.split("_")[-1])):
                raise ValueError(f"Selected result identity differs from its saved path: {path}")
            if result.get("bundle_id") not in (None, design.get("bundle_fingerprint")):
                raise ValueError(f"Result belongs to another input bundle: {path}")
            theta = result.get("theta", ())
            readout_names = _readout_names(root, design) if theta else ()
            if len(theta) != len(readout_names):
                raise ValueError(f"Saved behavioral parameter names/count mismatch: {path}")
            row = dict(animal=animal, model=model, fold=fold,
                **result.get("parameters", {}),
                **dict(zip(readout_names, theta)),
                training_nll=result.get("training_nll"),
                penalized_objective=result.get("training_objective"),
                optimizer_success=result.get("optimizer_success"),
                learner_optimizer_success=result.get("learner_optimizer_success"),
                joint_gradient_converged=result.get("joint_gradient_converged"),
                readout_projected_gradient_max=result.get("readout_projected_gradient_max"),
                selected_start=result.get("start"),
                heldout_groups=result.get("heldout_groups", ()),
                review_flags=";".join(result.get("review_flags", ())),
                result_path=str(path), result_role=role)
            rows.append(row)
            records.append({"path": str(path), "result": result})
    parameters = pd.DataFrame(rows)
    if parameters.empty:
        raise ValueError("No completed selected/fixed fits found. Individual start results are not selected winners.")
    if parameters.duplicated(["animal", "model", "fold"]).any():
        raise ValueError("Duplicate selected result for an animal/model/fold")
    manifest_path = root / "input_manifest.json"
    manifest = _read(manifest_path) if manifest_path.is_file() else {}
    return dict(schema=SCHEMA, config={**design["study"], "evaluation": "cross_validated",
                    "actual_cv_unit": "session"},
        animal="both" if parameters.animal.nunique() > 1 else parameters.animal.iloc[0],
        fold_parameters=parameters, predictions=pd.DataFrame(), history_coverage=pd.DataFrame(),
        inspection_source=dict(kind="batch", path=str(root), run_dir=str(root),
            code_dir=str(root / "code"), design=design, input_manifest=manifest,
            selected_records=records, predictions_loaded=False))


def load_saved_result(*, source="auto", fit_path=None, run_dir=None,
                      fit_root=None, animal="lychee"):
    """Load user-owned notebook joblib or extracted full cluster results.

    Pickle and frozen Python code are executable formats: use trusted files.
    source='auto' prefers an explicitly supplied run_dir; otherwise a joblib.
    """
    source = str(source).lower()
    if source not in {"auto", "notebook", "batch"}:
        raise ValueError("source must be 'auto', 'notebook', or 'batch'")
    if fit_path is not None and run_dir is not None:
        raise ValueError("Supply fit_path OR run_dir, not both")
    if source == "batch" or source == "auto" and run_dir is not None:
        if run_dir is None:
            raise ValueError("Batch loading requires run_dir (extracted full results)")
        return _batch_result(run_dir)
    if run_dir is not None:
        raise ValueError("source='notebook' cannot use run_dir")
    if fit_path is None:
        if fit_root is None:
            raise ValueError("Supply fit_path or fit_root for saved notebook fits")
        path = find_latest_notebook_fit(fit_root, animal=animal)
    else:
        path = host_path(fit_path)
    import vlfitting
    fit = dict(vlfitting.load_fit(path))
    fit["inspection_source"] = dict(kind="notebook", path=str(path.resolve()),
        requested_animal=animal, predictions_loaded=True)
    return fit


def session_table(result, *, animal=None):
    """Return physical-session identities and their recorded held-out folds."""
    origin = result.get("inspection_source", {})
    records = {}
    if origin.get("kind") == "batch":
        for record in origin.get("input_manifest", {}).get("sessions", ()):
            identity = str(record["session_id"])
            metadata = {key: record[key] for key in ("animal", "dataset", "n_steps",
                "n_scored", "n_scored_intervals", "stored_bytes", "relative_path") if key in record}
            records[identity] = {**_parse_session(identity), **metadata}
        for name, folds in origin["design"].get("folds", {}).items():
            for fold in folds:
                for identity in fold.get("heldout_groups", fold.get("test_sessions", ())):
                    records.setdefault(str(identity), {**_parse_session(identity), "animal": name})
    else:
        for key in ("predictions", "history_coverage"):
            frame = result.get(key)
            if not isinstance(frame, pd.DataFrame) or "session_id" not in frame:
                continue
            columns = [name for name in ("session_id", "animal", "dataset", "date") if name in frame]
            for row in frame[columns].drop_duplicates().to_dict("records"):
                identity = str(row["session_id"])
                records[identity] = {**_parse_session(identity), **row}
    if not records:
        raise ValueError("Saved fit contains no physical-session identity metadata")
    parameters = result["fold_parameters"]
    for identity, record in records.items():
        selected = parameters
        if record.get("animal") is not None and "animal" in selected:
            selected = selected.loc[selected.animal.astype(str).eq(str(record["animal"]))]
        available = sorted(pd.to_numeric(selected.fold, errors="raise").astype(int).unique().tolist())
        if origin.get("kind") == "batch":
            heldout = [int(fold["fold"]) for folds in origin["design"].get("folds", {}).values()
                       for fold in folds if identity in fold.get("heldout_groups", fold.get("test_sessions", ()))]
        else:
            prediction = result.get("predictions", pd.DataFrame())
            heldout = sorted(prediction.loc[prediction.session_id.astype(str).eq(identity), "fold"].astype(int).unique().tolist()) if {"session_id", "fold"} <= set(prediction) else available
        record["folds"] = heldout
        record["available_parameter_folds"] = available
    table = pd.DataFrame(records.values())
    if animal is not None and "animal" in table:
        table = table.loc[table.animal.astype(str).eq(str(animal))]
    keys = [name for name in ("animal", "date", "session", "session_id") if name in table]
    return table.sort_values(keys).reset_index(drop=True)


def select_fold_for_session(result, session_id, *, fold=None):
    """Choose one actual fitted parameter vector per model, never fold means."""
    sessions = session_table(result)
    selected_session = sessions.loc[sessions.session_id.astype(str).eq(str(session_id))]
    if len(selected_session) != 1:
        raise KeyError(f"Unknown/ambiguous physical session: {session_id}")
    record = selected_session.iloc[0]
    available, heldout = record.available_parameter_folds, record.folds
    if fold is None:
        candidates = [value for value in heldout if value in available]
        if not candidates:
            raise ValueError("No completed fitted fold is available for this session's held-out rows")
        fold = min(candidates)
        if len(candidates) > 1:
            warnings.warn("This session has multiple trial-wise CV folds; using the first fitted fold, not an average. Set INSPECT_FOLD explicitly to compare folds.", UserWarning)
    if isinstance(fold, bool) or int(fold) != fold or int(fold) not in available:
        raise ValueError(f"fold must be one of {available}")
    fold = int(fold)
    parameters = result["fold_parameters"]
    mask = pd.to_numeric(parameters.fold).astype(int).eq(fold)
    if "animal" in parameters and pd.notna(record.get("animal")):
        mask &= parameters.animal.astype(str).eq(str(record.animal))
    parameters = parameters.loc[mask].copy()
    if parameters.empty or parameters.duplicated("model").any():
        raise ValueError("Inspection requires exactly one fitted row per model/fold/animal")
    selected = {key: value for key, value in result.items() if key != "animal_fits"}
    selected["fold_parameters"] = parameters
    selected["config"] = {**result.get("config", {}), "models": parameters.model.astype(str).tolist()}
    source = dict(result.get("inspection_source", {}))
    unit = selected["config"].get("actual_cv_unit", selected["config"].get("cv_unit", "unknown"))
    source["selection"] = dict(session_id=str(session_id), fold=fold,
        animal=record.get("animal"), parameter_mode="single_fitted_fold", cv_unit=unit,
        session_held_out=unit == "session" and fold in heldout,
        interpretation=("Whole physical session held out" if unit == "session" and fold in heldout else
                        "Within-session trial-fold parameters; not an entirely held-out session" if unit == "trial" else
                        "Explicit fitted fold; session may have contributed to training"))
    selected["inspection_source"] = source
    return selected


def batch_code_dir(result):
    source = result.get("inspection_source", {})
    if source.get("kind") != "batch":
        raise ValueError("A frozen cluster code directory requires a batch result")
    path = host_path(source["code_dir"])
    if not (path / "vl2_inputs.py").is_file():
        raise FileNotFoundError("Full cluster results must retain code/vl2_inputs.py; reports alone are insufficient")
    return path


def load_local_session(result, session_id, *, data_root, output_root,
                       prediction_roots=None, skip_load_errors=False):
    """Load only the recorded physical file, using normal notebook conventions.

    A 2.1 joblib does not contain complete gaze/reward histories. Its original
    data and existing SM3 predictions (or their caches) remain necessary. This
    never fits SM3 or value models; the ordinary loader may create missing
    MATLAB preprocessing caches in its usual writable cache directory.
    """
    if result.get("inspection_source", {}).get("kind") != "notebook":
        raise ValueError("Use load_batch_session for portable cluster histories")
    table = session_table(result)
    current = table.loc[table.session_id.astype(str).eq(str(session_id))]
    if len(current) != 1:
        raise KeyError(f"Unknown/ambiguous physical session: {session_id}")
    row = current.iloc[0]
    if any(pd.isna(row.get(key)) for key in ("animal", "dataset", "date", "session")):
        raise ValueError("Saved metadata does not identify the physical source; choose a fully identified session")
    import vlfitting_data
    config = result.get("config", {})
    loaded = vlfitting_data.load_sessions(host_path(data_root), host_path(output_root),
        str(row.animal), str(row.date), str(row.date), dataset=str(row.dataset),
        sessions=int(row.session), trial_from=None, trial_to=None,
        prediction_roots=prediction_roots, skip_load_errors=skip_load_errors,
        minimum_sessions=1, predictor_state_estimate=config.get("predictor_state_estimate", "filtered"),
        outcome_state_estimate=config.get("outcome_state_estimate", "smoothed"),
        force_gaze_export=False)
    matches = [session for session in loaded["sessions"] if str(session["session_id"]) == str(session_id)]
    if len(matches) != 1:
        raise ValueError("Loaded physical session does not match the saved fit identity")
    return matches[0]


def load_frozen_module(result, name):
    """Import trusted frozen source under a private alias, without replacing MAIN."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", str(name)):
        raise ValueError("Expected a simple frozen module name")
    code = batch_code_dir(result)
    relative = str(name) + ".py" if str(name).startswith("vl2_") else "src/" + str(name) + ".py"
    path = code / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    expected = result["inspection_source"]["design"].get("source_hashes", {}).get(relative)
    if expected is None:
        raise ValueError(f"No recorded checksum for frozen source: {relative}")
    if actual != expected:
        raise ValueError(f"Frozen source checksum mismatch: {relative}")
    alias = "_vl2_saved_" + hashlib.sha256((str(path.resolve()) + actual).encode()).hexdigest()[:20]
    if alias not in sys.modules:
        specification = importlib.util.spec_from_file_location(alias, path)
        module = importlib.util.module_from_spec(specification)
        sys.modules[alias] = module
        try:
            specification.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(alias, None)
            raise
    return sys.modules[alias]


def resolve_batch_bundle(result, bundle_dir=None):
    """Locate the one matching portable bundle; never use another cohort."""
    source = result.get("inspection_source", {})
    if source.get("kind") != "batch":
        raise ValueError("Portable input resolution requires a batch result")
    expected = source["design"].get("bundle_fingerprint")
    requested = bundle_dir if bundle_dir is not None else os.environ.get("COPS_VL2_INPUT_DIR")
    if requested is not None:
        candidates = [host_path(requested)]
    else:
        candidates = [host_path(source["design"].get("bundle", {}).get("path", ""))]
        root = host_path(source["run_dir"])
        for parent in list(root.parents)[:3]:
            candidates.extend(parent.glob("vl2_empirical_inputs*"))
    for path in dict.fromkeys(candidates):
        if not (path / "bundle.json").is_file():
            continue
        manifest = _read(path / "bundle.json")
        actual = manifest.get("bundle_id", manifest.get("fingerprint"))
        if actual == expected:
            manifest_hash = source["design"].get("bundle", {}).get("manifest_sha256")
            if manifest_hash is not None and _sha256(path / "bundle.json") != manifest_hash:
                raise ValueError("Portable input manifest checksum differs from the saved cluster run")
            return path.resolve()
        if requested is not None:
            raise ValueError("Input bundle does not match this saved cluster run's fingerprint")
    raise FileNotFoundError("Matching portable input bundle not found. Extract the original input archive and set BATCH_INPUT_DIR; the reports archive is insufficient.")


def load_batch_session(result, session_id, *, bundle_dir=None, return_history=False):
    """Load exactly one archived session/history, without raw files or MATLAB."""
    root = resolve_batch_bundle(result, bundle_dir)
    inputs = load_frozen_module(result, "vl2_inputs")
    loaded = inputs.load_bundle(root, session_ids=[str(session_id)], verify=True,
                               engine="numpy", load_histories=True, load_sessions=True)
    if len(loaded["sessions"]) != 1 or str(loaded["sessions"][0]["session_id"]) != str(session_id):
        raise ValueError("Archived session identity mismatch")
    session = loaded["sessions"][0]
    return (session, loaded["prepared"]["histories"][0]) if return_history else session


def _requested_models(result, models):
    if models is None or isinstance(models, str) and models.lower() == "all":
        values = result.get("config", {}).get("models")
        if values is None:
            values = pd.unique(result["fold_parameters"].model.astype(str))
    else:
        values = (models,) if isinstance(models, str) else models
    requested = tuple(dict.fromkeys(str(value) for value in values))
    if not requested:
        raise ValueError("models must select at least one fitted model")
    return requested


def reconstruct_session_models(result, session_id, *, fold=None, models=None,
        bundle_dir=None, data_root=None, output_root=None, prediction_roots=None,
        store_reward_event_snapshots=True, allow_missing_models=True,
        warn_missing=True):
    """Replay one physical session using its exact saved fold parameters.

    Batch sessions use the hash-verified portable history and frozen learner
    equations, including any extended parameter bounds. Notebook fits use the
    ordinary cached physical-session loader. This function does not refit any
    learner/readout and never averages folds or invents a winner for an
    unfinished model. Missing selected models are recorded explicitly.

    With ``store_reward_event_snapshots=False``, reconstruct trial maps and
    trial-start states only, avoiding the much larger reward-release map bank.
    The returned payload contains ``session``, ``fit``, ``models``, ``history``
    and ``selection`` plus canonical requested/available/missing model names.
    """
    requested = _requested_models(result, models)
    fitted = select_fold_for_session(result, session_id, fold=fold)
    available = tuple(fitted["fold_parameters"].model.astype(str))
    present = tuple(name for name in requested if name in available)
    missing = tuple(name for name in requested if name not in available)
    if missing and not allow_missing_models:
        raise ValueError("No completed selected fit in this session's fold for: "
                         + ", ".join(missing))
    if not present:
        raise ValueError(f"No requested model has a completed selected fit for {session_id}")
    if missing and warn_missing:
        warnings.warn(f"{session_id}: omitted models without completed selected "
            f"fits in fold {fitted['inspection_source']['selection']['fold']}: "
            + ", ".join(missing), UserWarning)
    history, learner_module, reward_builder = None, None, None
    kind = fitted["inspection_source"].get("kind")
    if kind == "batch":
        session, history = load_batch_session(fitted, session_id,
            bundle_dir=bundle_dir, return_history=True)
        learner_module = load_frozen_module(fitted, "vlfitting_learners")
        if "ideal_observer" in present:
            reward_builder = load_frozen_module(fitted, "rewlearn").build_ideal_reward_belief
    elif kind == "notebook":
        if data_root is None or output_root is None:
            raise ValueError("Notebook belief replay requires data_root and output_root")
        session = load_local_session(fitted, session_id, data_root=data_root,
            output_root=output_root, prediction_roots=prediction_roots)
    else:
        raise ValueError("Saved result must identify a notebook or batch inspection source")
    import vlfitting_beliefs
    maps = vlfitting_beliefs.build_value_inspector_models(
        session, fitted, models=present, learner_module=learner_module,
        prepared_history=history, reward_belief_builder=reward_builder,
        store_reward_event_snapshots=bool(store_reward_event_snapshots))
    if not maps:
        raise ValueError(f"No spatial maps could be reconstructed for {session_id}")
    return dict(session_id=str(session_id), session=session, fit=fitted, models=maps,
        history=history, selection=dict(fitted["inspection_source"]["selection"]),
        requested_models=requested, available_models=present, missing_models=missing,
        store_reward_event_snapshots=bool(store_reward_event_snapshots))


def iter_inspector_sessions(result, *, session_ids=None, animal=None, fold=None,
        models=None, bundle_dir=None, data_root=None, output_root=None,
        prediction_roots=None, store_reward_event_snapshots=False,
        allow_missing_models=True, progress=True):
    """Yield independently reconstructed sessions without retaining map banks.

    Use each session's held-out fold by default. A trial-CV notebook fit uses
    the existing explicit first-fold policy (not a fold average). Partial
    model availability remains in every payload; it must not be treated as
    equal coverage when computing comparisons. The caller should retain only
    reduced diagnostic tables, not accumulate these potentially large payloads.
    """
    table = session_table(result, animal=None if animal in (None, "both") else animal)
    if session_ids is not None:
        identities = (session_ids,) if isinstance(session_ids, str) else tuple(session_ids)
        identities = tuple(dict.fromkeys(str(value) for value in identities))
        unknown = set(identities) - set(table.session_id.astype(str))
        if unknown:
            raise KeyError("Unknown physical session(s): " + ", ".join(sorted(unknown)))
        table = table.loc[table.session_id.astype(str).isin(identities)]
    if table.empty:
        raise ValueError("No saved sessions match the requested spatial analysis")
    count = len(table)
    for index, identity in enumerate(table.session_id.astype(str), 1):
        if progress:
            print(f"Spatial replay: {index}/{count}; {identity}", flush=True)
        payload = reconstruct_session_models(result, identity, fold=fold, models=models,
            bundle_dir=bundle_dir, data_root=data_root, output_root=output_root,
            prediction_roots=prediction_roots,
            store_reward_event_snapshots=store_reward_event_snapshots,
            allow_missing_models=allow_missing_models, warn_missing=not progress)
        if progress and payload["missing_models"]:
            print("  Missing selected models: " + ", ".join(payload["missing_models"]), flush=True)
        yield payload
        del payload
