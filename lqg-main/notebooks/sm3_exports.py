"""Complete, provenance-checked SM3 exports; never fit or invent control states.

Isolated controls can be carried across a random-effects re-export ONLY when
the saved independent/calibration/data payload is unchanged. The newer random
CV estimates are deliberately retained, not replaced by an older model.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time
import sys

import joblib
import numpy as np
import pandas as pd

from cops_artifacts import load_joblib_portable

KEYS = ["block", "trial_no", "step"]
HISTORY_SCHEMA = "sm3-history-only-sidecar-v1"
HISTORY_SENSORY_COLUMNS = [
    f"sm3_history_{quantity}_{side}_{coordinate}_deg"
    for quantity in ("mean", "target") for side in ("left", "right") for coordinate in ("x", "y")
] + ["sm3_history_sd_left_deg", "sm3_history_sd_right_deg"]
_HISTORY_ARTIFACT_CACHE = {}
_HISTORY_DEPENDENCY_CACHE = {}
_HISTORY_FILE_HASH_CACHE = {}


def _normalized_independent(value):
    """Ignore only absent-versus-True bookkeeping added by later exporters."""
    if isinstance(value, dict):
        return {k: _normalized_independent(v) for k, v in value.items()
                if not (k == "optimize_independent" and isinstance(v, (bool, np.bool_)) and v)}
    if isinstance(value, list):
        return [_normalized_independent(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_normalized_independent(v) for v in value)
    return value


def control_compatibility(artifact, donor):
    """Strict compatibility of an EXISTING isolated control fit, not random_cv."""
    for key in ("animal", "date", "hard_threshold"):
        if artifact.get(key) != donor.get(key):
            return False, f"different {key}"
    if "independent" not in artifact or "independent" not in donor:
        return False, "missing independent model"
    if joblib.hash(_normalized_independent(artifact["independent"])) != joblib.hash(_normalized_independent(donor["independent"])):
        return False, "independent fit/calibration/source data differ"
    control = donor.get("no_background") or {}
    if (control.get("schema") != "isolated-no-background-targetidsens3-cv-v1"
            or control.get("fixed_parameter_source") != "one-target calibration"
            or not control.get("condition_results")):
        return False, "no isolated fitted controls"
    for key in ("animal", "date"):
        if control.get(key) != artifact.get(key):
            return False, f"control {key} differs"
    calibration = artifact["independent"].get("calibration") or artifact["independent"].get("two_stage", {}).get("calibration") or {}
    reference_models = [r["model"] for r in artifact["independent"].get("block_results", [])]
    gate_keys = ("kind", "exclusion_radius", "transition_width", "near_target_floor",
                 "integration_step_requested", "integration_dx", "integration_dy")
    for condition in control["condition_results"]:
        pair = condition["condition_pair"]
        matches = [f for f in calibration.get("condition_fits", [])
                   if np.isclose(f["backgroundNoiseLvl"], pair[0]) and np.isclose(f["targetVisibility"], pair[1])]
        if len(matches) != 1 or joblib.hash(matches[0]) != joblib.hash(condition.get("one_target_sensory_fit")):
            return False, "control fixed sensory calibration differs"
        model = condition["model"]
        gate = model.get("nontracking_emission_model", {})
        for ref in reference_models:
            other = ref.get("nontracking_emission_model", {})
            if any(joblib.hash(gate.get(k)) != joblib.hash(other.get(k)) for k in gate_keys):
                return False, "control nontracking geometry differs"
            for key in ("initial_tracking_probability", "screen_area"):
                if model.get("config", {}).get(key) != ref.get("config", {}).get(key):
                    return False, f"control {key} differs"
    return True, "same independent/calibration/data and isolated control geometry"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inherit_saved_controls(artifact, fit_directory, *, required=False):
    """Recover ONLY compatible controls, with explicit donor provenance."""
    if (artifact.get("no_background") or {}).get("condition_results"):
        return artifact
    stem = f"{artifact['animal']}_{artifact['date']}_targetidsens3_distance_gated_random_effect_cv"
    candidates = sorted(Path(fit_directory).glob(stem+"*.joblib"), key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    rejected = []
    for path in candidates:
        donor = load_joblib_portable(path)
        if not (donor.get("no_background") or {}).get("condition_results"):
            continue
        compatible, reason = control_compatibility(artifact, donor)
        if not compatible:
            rejected.append(f"{path.name}: {reason}")
            continue
        return {**artifact, "no_background": donor["no_background"],
                "no_background_provenance": {"method": "reused_existing_isolated_fit_no_refit",
                    "donor_fit": str(path), "donor_sha256": file_sha256(path),
                    "compatibility": reason}}
    if required or rejected:
        raise ValueError("No compatible saved no-background SM3 controls. " + "; ".join(rejected))
    return artifact


def complete_prediction_rows(artifact):
    """One exporter for ALL saved held-out SM3 conditions and derived columns."""
    import sm3_day
    import no_background
    threshold = float(artifact.get("hard_threshold", .9))
    main = sm3_day._prediction_rows(artifact["independent"], artifact["random_cv"], threshold)
    main["fit_scope"] = "background"
    control = artifact.get("no_background") or {}
    if control.get("condition_results"):
        main = pd.concat([main, no_background.sm3_prediction_rows(control, threshold)], ignore_index=True, sort=False)
    if not main.empty and main.duplicated(KEYS).any():
        raise ValueError("Complete SM3 export has duplicate block/trial/step keys")
    return main


def derived_columns_missing(table, columns):
    """Detect old appended controls whose columns exist but contain only NaN."""
    if not set(columns).issubset(table.columns):
        return True
    sensory = ["sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sensorimotor_latency_ms"]
    return bool(table[sensory].isna().any(axis=1).any())


def validate_precomputed_controls(artifact, table):
    """A cached/precomputed export must still contain every held-out control."""
    control = artifact.get("no_background") or {}
    if not control.get("condition_results"):
        return
    import no_background
    expected = no_background.sm3_prediction_rows(control, float(artifact.get("hard_threshold", .9)))
    if expected.empty:
        return
    if not set(KEYS+["backgroundNoiseLvl"]).issubset(table):
        raise ValueError("Precomputed SM3 export lacks control identity columns")
    actual = table.loc[np.isclose(table.backgroundNoiseLvl, -1)]
    if actual.duplicated(KEYS).any() or not expected.set_index(KEYS).sort_index().index.equals(actual.set_index(KEYS).sort_index().index):
        raise ValueError("Precomputed SM3 export has incomplete/duplicate held-out control keys")


def repair_selected_exports(root, *, dry_run=True, prediction_files=None):
    """Write new complete versions of selected incomplete pairs; retain originals.

    Defaults to the shared importer's newest-CSV rule. Explicit prediction_files
    also support audited older files selected by version-number-based loaders.
    No raw data, MATLAB or fitting is involved. Validation precedes any write.
    """
    root = Path(root).expanduser().resolve()
    grouped = {}
    suffix = "_predictions.csv"
    paths = ((root/"preds").glob("*_targetidsens3_distance_gated_random_effect_cv*_predictions.csv")
             if prediction_files is None else [Path(p).expanduser().resolve() for p in prediction_files])
    for path in paths:
        if path.parent.resolve() != root/"preds" or not path.name.endswith(suffix):
            raise ValueError("Explicit prediction files must be SM3 CSVs inside this export root's preds folder")
        name = path.name.split("_targetidsens3_distance_gated_random_effect_cv")[0]
        grouped.setdefault(name, []).append(path)
    rows = []
    for _, candidates in sorted(grouped.items()):
        prediction = max(candidates, key=lambda p: (p.stat().st_mtime, p.name))
        fit = root/"fits"/(prediction.name[:-len(suffix)]+".joblib")
        artifact = load_joblib_portable(fit)
        if (artifact.get("no_background") or {}).get("condition_results"):
            continue
        restored = inherit_saved_controls(artifact, root/"fits", required=True)
        row = {"animal": artifact["animal"], "date": artifact["date"], "source_fit": str(fit),
               "donor_fit": restored["no_background_provenance"]["donor_fit"], "dry_run": bool(dry_run)}
        if not dry_run:
            import sm3_day
            old = pd.read_csv(prediction)
            complete = complete_prediction_rows(restored)
            # Existing background tracking probabilities must not change.
            old = old.loc[~np.isclose(old.backgroundNoiseLvl, -1)].set_index(KEYS).sort_index()
            new = complete.loc[~np.isclose(complete.backgroundNoiseLvl, -1)].set_index(KEYS).sort_index()
            if not old.index.equals(new.index):
                raise ValueError(f"Background export keys changed: {fit.name}")
            for column in [c for c in old if "_pT" in c or "_pNonTracking" in c]:
                if not np.allclose(old[column], new[column], rtol=1e-9, atol=1e-10, equal_nan=True):
                    raise ValueError(f"Background state estimates changed: {fit.name}, {column}")
            paths = sm3_day.save_sm3_day_random_effect_cv(
                restored["independent"], restored["random_cv"], root,
                hard_threshold=restored.get("hard_threshold", .9),
                no_background_result=restored["no_background"],
                control_provenance={**restored["no_background_provenance"],
                    "reexported_from": str(fit), "reexported_from_sha256": file_sha256(fit)},
                prediction_table=complete)
            row.update({key: str(value) for key, value in paths.items()})
            row["control_trials"] = int(complete.loc[np.isclose(complete.backgroundNoiseLvl, -1), ["block", "trial_no"]].drop_duplicates().shape[0])
        rows.append(row)
        print(f"SM3 control exports {'checked' if dry_run else 'restored'}: {len(rows)}; {artifact['animal']} {artifact['date']}", flush=True)
    return pd.DataFrame(rows)


def _history_host_path(value):
    """Translate saved ordinary Windows paths without mounting any drive."""
    raw = os.fspath(value)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", raw):
        raw = f"/mnt/{raw[0].lower()}/"+raw[3:].replace("\\", "/")
    elif os.name == "nt" and re.match(r"^/mnt/[A-Za-z](?:/|$)", raw):
        raw = raw[5].upper()+":/"+raw[7:]
    return Path(raw).expanduser().resolve()


def _history_path_label(value):
    raw = str(value).replace("\\", "/")
    if re.match(r"^/mnt/[A-Za-z](?:/|$)", raw):
        raw = raw[5].upper()+":/"+raw[7:]
    if re.match(r"^[A-Za-z]:/", raw):
        raw = raw[0].upper()+raw[1:]
    return raw


def _history_file_identity(path, *, hash_contents=False):
    path = _history_host_path(path)
    if not path.is_file():
        return {"path": _history_path_label(path), "exists": False}
    stat = path.stat()
    value = {"path": _history_path_label(path), "exists": True,
             "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if hash_contents:
        key = (value["path"], stat.st_size, stat.st_mtime_ns)
        if key not in _HISTORY_FILE_HASH_CACHE:
            if len(_HISTORY_FILE_HASH_CACHE) > 128:
                _HISTORY_FILE_HASH_CACHE.clear()
            _HISTORY_FILE_HASH_CACHE[key] = file_sha256(path)
        value["sha256"] = _HISTORY_FILE_HASH_CACHE[key]
    return value


def _history_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf8")
    return hashlib.sha256(encoded).hexdigest()


def _history_source_hashes():
    root = Path(__file__).resolve().parent
    names = ("sm3_exports.py", "sm3_history.py", "sm3_day.py", "sm_day.py", "tid.py")
    result = {name: file_sha256(root/name) for name in names if (root/name).is_file()}
    for name in ("sm", "cops_eye"):
        loaded = sys.modules.get(name)
        path = getattr(loaded, "__file__", None)
        if path is None:
            try:
                spec = importlib.util.find_spec(name)
                path = spec.origin if spec is not None else None
            except (ImportError, ValueError):
                path = None
        if path and Path(path).is_file():
            result[name+".py"] = file_sha256(path)
    return result


def _history_paths(predictions_path):
    prediction = _history_host_path(predictions_path)
    if not prediction.name.endswith("_predictions.csv"):
        raise ValueError("An existing SM3 *_predictions.csv is required")
    stem = prediction.name[:-len("_predictions.csv")]
    fit = prediction.parent.parent/"fits"/(stem+".joblib")
    # Long OneDrive roots plus full SM3 stems exceed Windows MAX_PATH. The
    # manifest records readable source names; disk names remain compact.
    folder = prediction.parent/"learning_history"/hashlib.sha256(stem.encode()).hexdigest()[:12]
    return prediction, fit, folder, stem, folder/"manifest.json"


def _history_artifact(path):
    identity = _history_file_identity(path)
    if not identity["exists"]:
        raise FileNotFoundError("Learning-history inference needs the paired saved SM3 fit: "+str(path))
    key = (identity["path"], identity["bytes"], identity["mtime_ns"])
    if key not in _HISTORY_ARTIFACT_CACHE:
        # At most one saved day is retained. Never accumulate all day fits.
        _HISTORY_ARTIFACT_CACHE.clear()
        _HISTORY_ARTIFACT_CACHE[key] = load_joblib_portable(path)
    return _HISTORY_ARTIFACT_CACHE[key]


def _history_native_identities(dependencies):
    values = []
    for item in dependencies:
        path = item.get("path", item.get("export_path"))
        if path is None:
            raise ValueError("A rejected block is missing its authoritative native export path")
        value = _history_file_identity(path)
        if not value["exists"]:
            raise FileNotFoundError("Native SM3 export needed for rejected-block learning history: "+str(path))
        values.append({"block": int(item["block"]), **value})
    return sorted(values, key=lambda row: (row["block"], row["path"]))


def learning_history_dependency_identity(predictions_path, *, generate=False, progress=print):
    """Stable input identity without inference or rewriting any saved artifacts.

    A valid sidecar manifest provides native-file locations for cheap later
    calls. A new/stale fit is inspected once to discover those locations.
    This exact identity is safe for the reusable VL2 preparation cache keys.
    """
    if generate:
        _table, provenance = load_learning_history_predictions(predictions_path, progress=progress)
        return {key: provenance[key] for key in ("fingerprint", "identity")}
    prediction, fit, _folder, _stem, pointer = _history_paths(predictions_path)
    if not prediction.is_file():
        raise FileNotFoundError("Existing SM3 predictions not found: "+str(prediction))
    source = _history_file_identity(fit, hash_contents=True)
    if not source["exists"]:
        raise FileNotFoundError("Learning-history inference needs the paired saved SM3 fit: "+str(fit))
    observed = _history_file_identity(prediction, hash_contents=True)
    code = _history_source_hashes()
    preliminary = {"schema": HISTORY_SCHEMA, "source_fit": source,
                   "source_predictions": observed, "source_hashes": code}
    cache_key = _history_digest(preliminary)
    dependencies = _HISTORY_DEPENDENCY_CACHE.get(cache_key)
    if dependencies is None and pointer.is_file():
        try:
            saved = json.loads(pointer.read_text(encoding="utf8"))
            previous = saved["identity"]
            if all(previous.get(key) == value for key, value in preliminary.items()):
                dependencies = previous["native_exports"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if dependencies is None:
        import sm3_history
        dependencies = sm3_history.native_export_dependencies(_history_artifact(fit))
        _HISTORY_DEPENDENCY_CACHE[cache_key] = dependencies
        if len(_HISTORY_DEPENDENCY_CACHE) > 64:
            _HISTORY_DEPENDENCY_CACHE.clear()
    identity = {**preliminary, "native_exports": _history_native_identities(dependencies)}
    return {"fingerprint": _history_digest(identity), "identity": identity}


def _history_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"pending_{os.getpid()}_{time.time_ns()}.json")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False,
                                  default=_history_json_default)+"\n", encoding="utf8")
    pending.replace(path)


def _history_json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError("Unsupported history provenance value: "+type(value).__name__)


def _validate_history_only_rows(table, main_prediction=None):
    required = set(KEYS+["filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking",
        "sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sensorimotor_latency_ms",
        "sm3_history_only", "vl_score_mask", "prediction_role", "sm3_history_observed", "fold",
        *HISTORY_SENSORY_COLUMNS])
    if not required.issubset(table):
        raise ValueError("Learning-history sidecar lacks required columns: "+str(sorted(required-set(table))))
    if table.duplicated(KEYS).any():
        raise ValueError("Learning-history sidecar has duplicate block/trial/step keys")
    if not table.empty:
        if (not table.sm3_history_only.eq(True).all() or table.vl_score_mask.ne(False).any()
                or not table.prediction_role.eq("history_only").all()
                or not table.sm3_history_observed.eq(True).all()):
            raise ValueError("History-only inference must never acquire likelihood eligibility")
        keys = table[[*KEYS, "fold"]].to_numpy(float)
        if not np.isfinite(keys).all() or np.any(keys < 1) or np.any(keys != np.floor(keys)):
            raise ValueError("History-only physical keys and source fold must be positive integers")
        sensory = table[HISTORY_SENSORY_COLUMNS].to_numpy(float)
        if not np.isfinite(sensory).all() or np.any(table[["sm3_history_sd_left_deg", "sm3_history_sd_right_deg"]].to_numpy(float) <= 0):
            raise ValueError("History-only rows need finite canonical sensory coordinates and positive SDs")
        readout_sensory = table[["sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sensorimotor_latency_ms"]].to_numpy(float)
        if (not np.isfinite(readout_sensory).all() or np.any(readout_sensory[:,:2] <= 0)
                or np.any(readout_sensory[:,2] < 0)):
            raise ValueError("History-only rows need finite positive sensory SDs and nonnegative latency")
        for column in table:
            if (column.startswith("smoothed_") or "_xi" in column) and table[column].notna().any():
                raise ValueError("History-only inference cannot supply retrospective transition outcomes")
        probabilities = table[["filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking"]].to_numpy(float)
        finite = np.all(np.isfinite(probabilities), axis=1)
        if not finite.all() or np.any(probabilities[finite] < -1e-10) or np.any(probabilities[finite] > 1+1e-10) or not np.allclose(probabilities[finite].sum(axis=1), 1., atol=1e-8):
            raise ValueError("History-only filtered state probabilities must be normalized")
        if main_prediction is not None:
            main_keys = pd.read_csv(main_prediction, usecols=KEYS)
            if not table[KEYS].merge(main_keys, on=KEYS, how="inner").empty:
                raise ValueError("History-only rows overlap existing held-out/control SM3 predictions")


def _read_history_manifest(pointer, dependency):
    if not pointer.is_file():
        return None
    try:
        saved = json.loads(pointer.read_text(encoding="utf8"))
        if saved.get("schema") != HISTORY_SCHEMA or saved.get("fingerprint") != dependency["fingerprint"] or saved.get("identity") != dependency["identity"]:
            return None
        csv_path = _history_host_path(saved["predictions_path"])
        if not csv_path.is_relative_to(pointer.parent.resolve()):
            raise ValueError("Learning-history sidecar escaped its export directory")
        actual = _history_file_identity(csv_path, hash_contents=True)
        expected = saved["prediction_file"]
        if not actual["exists"] or any(actual.get(k) != expected.get(k) for k in ("bytes", "sha256")):
            return None
        table = pd.read_csv(csv_path)
        _validate_history_only_rows(table)
        return table, {**saved, "reused": True}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _history_process_alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        api = ctypes.windll.kernel32
        api.OpenProcess.restype = ctypes.c_void_p
        api.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        api.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        api.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = api.OpenProcess(0x1000, False, pid)
        if not handle:
            return api.GetLastError() == 5
        code = ctypes.c_ulong()
        try:
            return not api.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _history_publication_lock(pointer, progress=None, timeout=120.):
    """Serialize one day's inference; recover only a proven dead local owner."""
    path = pointer.with_suffix(".lock")
    owner = {"host":socket.gethostname(), "platform":os.name, "pid":os.getpid(),
             "token":str(time.time_ns())}
    start = time.monotonic()
    announced = False
    while True:
        try:
            with path.open("x", encoding="utf8") as stream:
                json.dump(owner, stream)
            break
        except FileExistsError:
            try:
                previous = json.loads(path.read_text(encoding="utf8"))
                if (previous.get("host") == owner["host"] and previous.get("platform") == os.name
                        and not _history_process_alive(int(previous.get("pid", -1)))):
                    path.rename(path.with_name(path.name+".orphaned_"+str(time.time_ns())))
                    continue
            except (OSError, ValueError, TypeError):
                pass
            if time.monotonic()-start > timeout:
                raise TimeoutError("Another learning-history export owns "+str(path)+
                                   "; let it finish and repeat this command")
            if not announced and progress is not None:
                progress("Another process is preparing this SM3 history; waiting for "+str(path))
                announced = True
            time.sleep(.1)
    try:
        yield
    finally:
        try:
            current = json.loads(path.read_text(encoding="utf8"))
            if current.get("token") == owner["token"]:
                path.unlink()
        except (OSError, ValueError):
            pass
def load_learning_history_predictions(predictions_path, *, auto_generate=True, progress=print):
    """Load/build an immutable inference-only sidecar; never refit or edit SM3.

    Both the saved fit and original held-out CSV stay byte-for-byte unchanged.
    Different source/native/code identities receive different sidecar files.
    Main prediction discovery never sees these files, because they live in a
    dedicated learning_history subdirectory rather than the main preds root.
    """
    prediction, fit, folder, stem, pointer = _history_paths(predictions_path)
    dependency = learning_history_dependency_identity(prediction)
    cached = _read_history_manifest(pointer, dependency)
    if cached is not None:
        return cached
    if not auto_generate:
        raise FileNotFoundError("No compatible history-only SM3 sidecar. Generate one for "+str(prediction))
    folder.mkdir(parents=True, exist_ok=True)
    with _history_publication_lock(pointer, progress=progress):
        dependency = learning_history_dependency_identity(prediction)
        cached = _read_history_manifest(pointer, dependency)
        if cached is not None:
            return cached
        return _build_learning_history_sidecar(prediction, fit, folder, stem, pointer,
                                              dependency, progress)


def _build_learning_history_sidecar(prediction, fit, folder, stem, pointer, dependency, progress):
    import sm3_history
    if progress is not None:
        progress("Preparing inference-only SM3 learning history (no parameter fitting): "+prediction.name)
    table, audit = sm3_history.history_prediction_rows(_history_artifact(fit), progress=progress)
    table = table.copy()
    # An empty complete-history artifact still gets an explicit cache record.
    if table.empty:
        for name in KEYS+["filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking",
                     "sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sensorimotor_latency_ms",
                     "sm3_history_only", "vl_score_mask", "prediction_role", "sm3_history_observed", "fold",
                     *HISTORY_SENSORY_COLUMNS]:
            if name not in table:
                table[name] = pd.Series(dtype=object)
    _validate_history_only_rows(table, prediction)
    if learning_history_dependency_identity(prediction) != dependency:
        raise RuntimeError("Saved SM3/native/source inputs changed during history inference; repeat preparation")
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "history_"+dependency["fingerprint"][:20]
    csv_path = folder/(prefix+"_predictions.csv")
    manifest_path = folder/(prefix+"_manifest.json")
    if not csv_path.exists():
        with tempfile.NamedTemporaryFile(prefix=prefix+".", suffix=".pending", dir=folder,
                                         mode="w", encoding="utf8", newline="", delete=False) as stream:
            temporary = Path(stream.name)
            table.to_csv(stream, index=False)
        temporary.replace(csv_path)
    else:
        # A previous interrupted publication is reusable only for identical
        # serialized content. Never overwrite a conflicting immutable file.
        expected_sha = hashlib.sha256(table.to_csv(index=False).encode("utf8")).hexdigest()
        if expected_sha != file_sha256(csv_path):
            raise ValueError("Conflicting immutable learning-history sidecar: "+str(csv_path))
    saved = {"schema": HISTORY_SCHEMA, **dependency, "predictions_path": str(csv_path),
             "prediction_file": _history_file_identity(csv_path, hash_contents=True),
             "source_fit_path": str(fit), "source_predictions_path": str(prediction),
             "manifest_path": str(manifest_path), "audit": audit,
             "created_utc_unix": time.time(), "n_rows": int(len(table)),
             "likelihood_eligibility": False, "method": "saved_fold_population_sm3_inference_only"}
    _history_json(manifest_path, saved)
    _history_json(pointer, saved)
    if progress is not None:
        progress(f"History-only SM3 sidecar ready: {len(table):,} intervals; original fit/predictions unchanged")
    return table, {**saved, "reused": False}


def repair_selected_learning_histories(root, *, dry_run=True, prediction_files=None, progress=print):
    """Prepare sidecars for existing paired fits; never fit SM3 or launch MATLAB."""
    root = _history_host_path(root)
    paths = (list((root/"preds").glob("*_targetidsens3_distance_gated_random_effect_cv*_predictions.csv"))
             if prediction_files is None else [_history_host_path(path) for path in prediction_files])
    grouped = {}
    for path in paths:
        prediction, fit, _folder, _stem, _pointer = _history_paths(path)
        if prediction.parent != root/"preds" or not fit.is_file():
            raise ValueError("Select paired SM3 prediction CSVs directly inside this root's preds folder")
        prefix = prediction.name.split("_targetidsens3_distance_gated_random_effect_cv")[0]
        grouped.setdefault(prefix, []).append(prediction)
    rows = []
    for candidates in grouped.values():
        def numeric_version(path):
            match = re.search(r"_random_effect_cv(?:_v(\d+))?_predictions\.csv$", path.name)
            if match is None:
                raise ValueError("Unrecognized SM3 prediction version name: "+path.name)
            return int(match.group(1) or 1)
        highest = max(numeric_version(path) for path in candidates)
        selected = [path for path in candidates if numeric_version(path) == highest]
        if len(selected) != 1:
            raise ValueError("Ambiguous highest-version SM3 predictions: "+str(selected))
        prediction = selected[0]
        dependency = learning_history_dependency_identity(prediction)
        row = {"source_predictions": str(prediction), "fingerprint": dependency["fingerprint"],
               "n_rejected_blocks": len(dependency["identity"]["native_exports"]), "dry_run": bool(dry_run)}
        if not dry_run:
            table, saved = load_learning_history_predictions(prediction, progress=progress)
            row.update(n_rows=len(table), manifest_path=saved["manifest_path"],
                       predictions_path=saved["predictions_path"], reused=saved["reused"])
        rows.append(row)
    return pd.DataFrame(rows)
