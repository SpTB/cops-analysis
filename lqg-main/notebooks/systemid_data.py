"""Raw, gap-preserving CoPs data for behavioral system identification.

Unlike SM3/CCG exports this loader never interpolates gaze or applies a
zero-phase filter. MATLAB reconstructs calibrated eye samples and the same
target clock used by the rest of CoPs analysis; Python loads a small v7 MAT
cache, including when the original experiment is a v7.3/HDF5 MAT file.

Coordinates are centered-display visual degrees, with the display's downward
positive y axis retained. All timestamps are seconds relative to TrialStart.
``coherence`` means target visibility, matching the other modeling notebooks;
the separate ``motion_coherence`` retains T.coherence when present.
"""

from __future__ import annotations

from datetime import date as calendar_date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from cops_animals import expand_animals, single_animal


EXPORT_VERSION = 1
_HERE = Path(__file__).resolve().parent
DATASET_FOLDERS = {"exp1": "experimental", "rewSwitches": "rewSwitches"}


def normalize_datasets(value="exp1"):
    """Return canonical task names; None/'both' selects both task folders."""
    if value is None:
        return tuple(DATASET_FOLDERS)
    if isinstance(value, str):
        if value.strip().lower() in {"both", "all"}:
            return tuple(DATASET_FOLDERS)
        value = (value,)
    aliases = {"exp1": "exp1", "experimental": "exp1",
               "rewswitches": "rewSwitches"}
    selected = []
    for item in value:
        key = str(item).strip().lower()
        if key not in aliases:
            raise ValueError("datasets must be exp1, rewSwitches, both/None, or a list of task names")
        if aliases[key] not in selected:
            selected.append(aliases[key])
    if not selected:
        raise ValueError("Select at least one dataset")
    return tuple(selected)


def systemid_selection(data_root, animal, date_from, date_to=None, *,
                       datasets="exp1", sessions=(1,), trial_from=None,
                       trial_to=None, n_targets=None, bg_values=None,
                       include_pre_trials=True, reference_source="auto",
                       sm3_missing_source="raise", sm3_max_age_sec=None):
    """Small, comparable source-selection record for stale-notebook guards."""
    def values(value, cast):
        return None if value is None else [cast(item) for item in np.atleast_1d(value)]
    return {"data_root": str(platform_path(data_root)), "animal": str(animal).lower(),
            "date_from": None if date_from is None or str(date_from).strip() == "" else normalize_date(date_from),
            "date_to": None if date_to is None or str(date_to).strip() == "" else normalize_date(date_to),
            "datasets": list(normalize_datasets(datasets)),
            "sessions": values(sessions, int), "trial_from": trial_from,
            "trial_to": trial_to, "n_targets": values(n_targets, int),
            "bg_values": values(bg_values, float),
            "include_pre_trials": bool(include_pre_trials),
            "reference_source": str(reference_source),
            "sm3_missing_source": str(sm3_missing_source),
            "sm3_max_age_sec": sm3_max_age_sec}


def assert_systemid_selection(result, expected):
    """Refuse to plot/fit old notebook objects after task/animal/date changes."""
    if isinstance(result, dict) and "prepared" in result:
        result = result["prepared"]
    actual = result.get("selection") if isinstance(result, dict) else None
    if actual != expected:
        changed = [key for key in expected if actual is None or actual.get(key) != expected[key]]
        raise ValueError(
            "Stale system-ID data for the current settings (" + ", ".join(changed) + "). "
            "Rerun session loading, response_data preparation, then this cell. "
            "Existing SM3 fits are reused; no SM3 refit is required."
        )


def platform_path(value):
    """Translate a drive-letter path to /mnt/<drive> under WSL/Linux.

    Network drives must actually be mounted there. There is intentionally no
    silent fallback to a different session/data directory.
    """
    raw = str(value)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", raw):
        raw = f"/mnt/{raw[0].lower()}/" + raw[3:].replace("\\", "/")
    return Path(raw).expanduser()


def normalize_date(value):
    """Use the shared sessionio convention, with a standalone fallback."""
    try:
        import sessionio
    except ImportError:
        sessionio = None
    if sessionio is not None:
        return sessionio.normalize_date(value)
    raw = str(value).strip()
    if raw.casefold() == "today":
        return calendar_date.today().strftime("%Y.%m.%d")
    compact = re.fullmatch(r"([A-Za-z]{3,9})(\d{1,2})", raw)
    if compact:
        for fmt in ("%b%d%Y", "%B%d%Y"):
            try:
                return datetime.strptime(
                    raw + str(calendar_date.today().year), fmt
                ).strftime("%Y.%m.%d")
            except ValueError:
                pass
    normalized = raw.replace("-", ".").replace("_", ".")
    return datetime.strptime(normalized, "%Y.%m.%d").strftime("%Y.%m.%d")


def _date_range(start, stop):
    start = datetime.strptime(normalize_date(start), "%Y.%m.%d").date()
    stop = datetime.strptime(normalize_date(stop), "%Y.%m.%d").date()
    if stop < start:
        raise ValueError("date_to must not precede date_from")
    return [(start + timedelta(days=i)).strftime("%Y.%m.%d")
            for i in range((stop-start).days+1)]


def _session_sort_key(path):
    match = re.match(r"^[A-Za-z]+_(\d{1,2})\.(\d{2})", path.name)
    if match:
        return (0, int(match[1])*60+int(match[2]), path.name.lower())
    return (1, path.stat().st_mtime, path.name.lower())


def list_session_files(data_root, animal, date, source_folder="experimental"):
    """List one-based sessions using the same ordering/exclusions as sessionio."""
    animal = single_animal(animal)
    if not source_folder or Path(source_folder).name != source_folder:
        raise ValueError("source_folder must be one folder name")
    root = platform_path(data_root)
    try:
        import sessionio
    except ImportError:
        sessionio = None
    if sessionio is not None:
        return sessionio.list_session_files(
            root, animal, date, source_folder=source_folder
        )
    folder = root / str(animal).lower() / normalize_date(date) / source_folder
    if not folder.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {folder}")
    files = [p for p in folder.glob("*.mat")
             if not p.name.startswith("dailyLog") and "EyeCal" not in p.name
             and not p.name.endswith("_modelling_processed.mat")
             and "hmm_predictions" not in p.name
             and "_systemid_raw" not in p.name]
    if not files:
        raise FileNotFoundError(f"No raw MAT files found in {folder}")
    return sorted(files, key=_session_sort_key)


def _export_dependencies(analysis_root):
    """Resolve MATLAB dependencies using the same order as the batch path.

    Most analysis helpers live in helpers/. The pinned task timing resolver
    lives at the cops-analysis root. A legacy nested analysis checkout can
    still resolve it from its parent after checking its own local helpers.
    """
    analysis_root = Path(analysis_root).resolve()
    roots = (analysis_root / "helpers", analysis_root, analysis_root.parent)
    files = [_HERE / "exportCoPsSystemId.m"]
    for name in (
        "reconstructEyePx.m", "computeStepIndices.m", "mapTargetsByStep.m",
        "inferFs.m", "px2deg.m", "safeDeltaField.m", "resolveCoPsWaitSecs.m",
        "getfieldOrNaN.m",
    ):
        found = next((root / name for root in roots if (root / name).is_file()), None)
        if found is None:
            searched = ", ".join(str(root / name) for root in roots)
            raise FileNotFoundError(f"Required raw-export helper missing: {name}. Searched: {searched}")
        files.append(found)
    return files


def _matlab_export_path(analysis_root, matlab):
    # MATLAB addpath prepends by default. Only include a legacy parent when
    # it supplied a required dependency; a standalone checkout stays local.
    analysis_root = Path(analysis_root).resolve()
    dependencies = _export_dependencies(analysis_root)
    legacy_roots = (analysis_root.parent,) if any(
        path.parent == analysis_root.parent for path in dependencies
    ) else ()
    roots = (_HERE, *legacy_roots, analysis_root, analysis_root / "helpers")
    return "".join(f"addpath('{_matlab_path(root, matlab)}'); " for root in roots)


def _fingerprint(source, options, analysis_root):
    stat = source.stat()
    files = _export_dependencies(analysis_root)
    code_hashes = {}
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Required raw-export helper missing: {path}")
        code_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        "version": EXPORT_VERSION, "source": str(source.resolve()),
        "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
        "options": options, "code_hashes": code_hashes,
        "code_paths": {path.name: str(path.resolve()) for path in files},
    }
    signature = hashlib.sha256(json.dumps(
        metadata, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()[:20]
    return signature, metadata


def _matlab_path(path, matlab):
    path = Path(path).resolve()
    if sys.platform != "win32" and str(matlab).lower().endswith(".exe"):
        converted = subprocess.run(
            ["wslpath", "-w", str(path)], capture_output=True,
            text=True, check=True,
        ).stdout.strip()
    else:
        converted = str(path)
    return converted.replace("\\", "/").replace("'", "''")


def ensure_systemid_export(
    source_path, cache_root, *, force=False, matlab_executable=None,
    matlab_analysis_root=None, include_pre_trials=True, eye_selection="mean",
    trial_from=None, trial_to=None, timeout_seconds=1800,
):
    """Create/reuse a fingerprinted raw export outside the experiment folder.

    ``matlab_analysis_root`` can point at another cops-analysis checkout
    root. An explicit path is useful when running a copied notebook.
    Both source metadata and used MATLAB helper contents invalidate a cache.
    """
    source = platform_path(source_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    analysis_root = (platform_path(matlab_analysis_root).resolve()
                     if matlab_analysis_root is not None else _HERE.parents[1])
    cache_root = platform_path(cache_root).resolve()
    if cache_root == source.parent or source.parent in cache_root.parents:
        raise ValueError("Keep cache_root outside the raw experimental folder")
    options = {
        "include_pre_trials": bool(include_pre_trials),
        "eye_selection": str(eye_selection),
        "trial_from": None if trial_from is None else int(trial_from),
        "trial_to": None if trial_to is None else int(trial_to),
        "gaze_filter": "none", "gaze_interpolation": "none",
    }
    signature, metadata = _fingerprint(source, options, analysis_root)
    destination = cache_root / f"{source.stem}_systemid_raw_{signature}.mat"
    if destination.is_file() and not force:
        return destination
    matlab = matlab_executable or shutil.which("matlab")
    if matlab is None and os.name != "nt":
        matlab = shutil.which("matlab.exe")
    if matlab is None:
        raise FileNotFoundError(
            "MATLAB is required for the first raw export (v7.3 is supported). "
            "Pass matlab_executable or create the cache from a MATLAB-enabled machine."
        )
    cache_root.mkdir(parents=True, exist_ok=True)
    descriptor, pending_name = tempfile.mkstemp(
        prefix="systemid_pending_", suffix=".mat", dir=cache_root
    )
    os.close(descriptor)
    pending = Path(pending_name)
    first = "NaN" if trial_from is None else str(int(trial_from))
    last = "NaN" if trial_to is None else str(int(trial_to))
    selection = str(eye_selection).replace("'", "''")
    manifest = json.dumps(metadata, sort_keys=True).replace("'", "''")
    command = (
        _matlab_export_path(analysis_root, matlab)
        + f"opts=struct('includePreTrials',{'true' if include_pre_trials else 'false'},"
        f"'eyeSelection','{selection}','trialFrom',{first},'trialTo',{last},"
        f"'manifest','{manifest}'); "
        f"exportCoPsSystemId('{_matlab_path(source, matlab)}',"
        f"'{_matlab_path(pending, matlab)}',opts);"
    )
    print(f"Exporting raw gaze/target clocks: {source.name}", flush=True)
    try:
        completed = subprocess.run(
            [str(matlab), "-batch", command], capture_output=True, text=True,
            timeout=float(timeout_seconds), check=False,
        )
        if completed.returncode != 0 or pending.stat().st_size == 0:
            detail = (completed.stdout + "\n" + completed.stderr).strip()[-6000:]
            raise RuntimeError("MATLAB raw system-ID export failed:\n" + detail)
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination


def _records(value):
    if isinstance(value, dict):
        return [value]
    if value is None:
        return []
    return [item for item in np.asarray(value, dtype=object).reshape(-1)
            if isinstance(item, dict)]


def load_systemid_export(path, *, session_id="session", date="", session_number=1,
                         source_path=None):
    """Read and validate one v7 raw export; also useful for standalone exports."""
    path = platform_path(path)
    loaded = loadmat(path, simplify_cells=True)
    if int(loaded.get("formatVersion", -1)) != EXPORT_VERSION:
        raise ValueError(f"Not a compatible system-ID raw export: {path}")
    if str(loaded.get("format", "")) != "CoPsSystemIdRaw":
        raise ValueError(f"Wrong MAT export format: {path}")
    trials, failures = [], []
    for raw in _records(loaded.get("trials")):
        number = int(raw["trial"])
        try:
            time = np.asarray(raw["time"], dtype=float).reshape(-1)
            gaze = np.asarray(raw["gaze"], dtype=float).reshape(-1, 2)
            valid = np.asarray(raw["valid"], dtype=bool).reshape(-1)
            step_time = np.asarray(raw["step_time"], dtype=float).reshape(-1)
            targets = np.asarray(raw["targets"], dtype=float).reshape(-1, 2, 2)
            center = np.asarray(raw["reward_center"], dtype=float).reshape(2)
            if (time.size < 3 or gaze.shape[0] != time.size
                    or valid.size != time.size):
                raise ValueError("eye time/gaze/valid lengths disagree or are too short")
            if step_time.size < 2 or targets.shape[0] != step_time.size:
                raise ValueError("target clock/position lengths disagree or are too short")
            if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
                raise ValueError("eye clock must be finite and strictly increasing")
            if not np.all(np.isfinite(step_time)) or np.any(np.diff(step_time) <= 0):
                raise ValueError("target clock must be finite and strictly increasing")
            if not np.all(np.isfinite(center)):
                raise ValueError("trial has no resolved physical reward center")
            valid &= np.all(np.isfinite(gaze), axis=1)
            gaze[~valid] = np.nan
            dt = np.diff(time)
            trial = {
                **raw, "session_id": str(session_id), "trial": number,
                "date": str(date), "session_number": int(session_number),
                "source_path": str(source_path or loaded.get("source_path", "")),
                "export_path": str(path), "time": time, "gaze": gaze,
                "valid": valid, "step_time": step_time, "targets": targets,
                "reward_center": center,
                "reward_sigma": float(raw.get("reward_sigma", np.nan)),
                "reward_times": np.asarray(raw.get("reward_times", []), dtype=float).reshape(-1),
                "bounds": np.asarray(raw.get("bounds", [np.nan]*4), dtype=float).reshape(4),
                "coherence": float(raw.get("coherence", np.nan)),
                "bg": float(raw.get("bg", np.nan)),
                "n_targets": int(raw["n_targets"]), "filtered_probs": None,
                "median_eye_dt": float(np.median(dt)),
                "max_eye_gap": float(np.max(dt)),
                "missing_gaze_fraction": float(1-np.mean(valid)),
                "coordinate_system": "centered_display_degrees_y_down",
            }
            trials.append(trial)
        except (KeyError, TypeError, ValueError) as exc:
            failures.append({"session_id": session_id, "trial": number,
                             "stage": "validate_export", "error": str(exc)})
    for item in _records(loaded.get("failures")):
        failures.append({"session_id": session_id, "trial": item.get("trial", np.nan),
                         "stage": "matlab_export", "error": str(item.get("error", ""))})
    return {"trials": trials, "failures": pd.DataFrame(failures)}


def load_systemid_sessions(
    data_root, animal, date_from, date_to=None, *, sessions=(1,),
    trial_from=None, trial_to=None, source_folder="experimental", cache_root=None,
    include_pre_trials=True, n_targets=None, bg_values=None,
    force_export=False, skip_load_errors=False, matlab_executable=None,
    matlab_analysis_root=None, eye_selection="mean", timeout_seconds=1800,
    reference_source="auto", prediction_root=None, prediction_files=None,
    sm3_missing_source="raise", sm3_max_age_sec=None,
    allow_empty=False,
):
    """Load one or multiple sessions with standard notebook selection options.

    ``sessions=None`` selects every chronological session on each selected day;
    an integer or one-based list selects specified sessions per day. A missing
    date folder in a range is skipped. Invalid/missing trials are listed in
    ``failures`` and never repaired/interpolated. A session-level failure raises
    unless ``skip_load_errors=True``. No usable sessions always raises.
    An empty date_to (None, empty string or whitespace) means the newest
    available raw-data date, not a single-day selection. Explicit equal dates
    select one day. New dates are included when loading is rerun.
    """
    animals = expand_animals(animal)
    if len(animals) > 1:
        options = dict(sessions=sessions, trial_from=trial_from, trial_to=trial_to,
                       source_folder=source_folder, cache_root=cache_root,
                       include_pre_trials=include_pre_trials, n_targets=n_targets, bg_values=bg_values,
                       force_export=force_export, skip_load_errors=skip_load_errors,
                       matlab_executable=matlab_executable, matlab_analysis_root=matlab_analysis_root,
                       eye_selection=eye_selection, timeout_seconds=timeout_seconds,
                       reference_source=reference_source, prediction_root=prediction_root,
                       sm3_missing_source=sm3_missing_source, sm3_max_age_sec=sm3_max_age_sec,
                       allow_empty=True)
        parts = []
        for name in animals:
            files = prediction_files.get(name, prediction_files) if isinstance(prediction_files, dict) else prediction_files
            part = load_systemid_sessions(data_root, name, date_from, date_to,
                                          prediction_files=files, **options)
            for trial in part["trials"]:
                trial["condition_dataset"] = f"animal={name}"
            parts.append(part)
        result = {"schema": "systemid-raw-v1", "animal": "both", "animals": animals,
                  "trials": [trial for part in parts for trial in part["trials"]]}
        for key in ("summary", "trial_summary", "failures", "state_sources", "state_summary", "state_coverage"):
            tables = [part[key] for part in parts if key in part and not part[key].empty]
            result[key] = pd.concat(tables, ignore_index=True, sort=False) if tables else pd.DataFrame()
        dataset_name = next((key for key, folder in DATASET_FOLDERS.items() if folder == source_folder), source_folder)
        result["selection"] = systemid_selection(
            data_root, animal, date_from, date_to, datasets=dataset_name,
            sessions=sessions, trial_from=trial_from, trial_to=trial_to, n_targets=n_targets,
            bg_values=bg_values, include_pre_trials=include_pre_trials, reference_source=reference_source,
            sm3_missing_source=sm3_missing_source, sm3_max_age_sec=sm3_max_age_sec)
        if not result["trials"] and not allow_empty:
            raise ValueError("No usable system-ID trials were loaded for either animal")
        return result
    animal = animals[0]
    dates = None
    range_error = None
    if sessions is not None:
        sessions = [int(sessions)] if np.isscalar(sessions) else [int(s) for s in sessions]
        if not sessions or min(sessions) < 1:
            raise ValueError("sessions must contain one-based positive session numbers")
        sessions = list(dict.fromkeys(sessions))
    for label, value in (("trial_from", trial_from), ("trial_to", trial_to)):
        if value is not None and (int(value) != value or int(value) < 1):
            raise ValueError(f"{label} must be a one-based integer or None")
    if trial_from is not None and trial_to is not None and trial_to < trial_from:
        raise ValueError("trial_to must not precede trial_from")
    open_from = date_from is None or str(date_from).strip() == ""
    open_to = date_to is None or str(date_to).strip() == ""
    if not open_from and not open_to:
        # Validate explicit bounds without touching raw storage.
        dates = _date_range(date_from, date_to)
    if cache_root is None:
        raise ValueError("Specify cache_root outside the raw data directory")
    if dates is None:
        import sessionio
        try:
            start, stop = sessionio.resolve_date_range(
                platform_path(data_root), animal, date_from, date_to,
                source_folder=source_folder)
            dates = _date_range(start, stop)
        except FileNotFoundError as exc:
            if not allow_empty:
                raise
            dates = []
            range_error = str(exc)
    allowed_targets = None if n_targets is None else np.atleast_1d(n_targets).astype(int)
    dataset_name = next((name for name, folder in DATASET_FOLDERS.items()
                         if source_folder == folder), str(source_folder))
    all_trials, failures, summaries = [], [], []
    if range_error is not None:
        failures.append({"stage": "discover_dates", "error": range_error})
    for date in dates:
        try:
            files = list_session_files(data_root, animal, date, source_folder)
        except FileNotFoundError as exc:
            if len(dates) > 1 or skip_load_errors or allow_empty:
                failures.append({"date": date, "stage": "list_sessions", "error": str(exc)})
                continue
            raise
        selected = list(range(1, len(files)+1)) if sessions is None else sessions
        for session_number in selected:
            sid = f"{str(animal).lower()}_{date}_s{session_number:02d}"
            try:
                if session_number > len(files):
                    raise IndexError(f"{sid}: only {len(files)} sessions available")
                source = files[session_number-1]
                export = ensure_systemid_export(
                    source, platform_path(cache_root) / str(animal).lower() / date,
                    force=force_export, matlab_executable=matlab_executable,
                    matlab_analysis_root=matlab_analysis_root,
                    include_pre_trials=include_pre_trials, eye_selection=eye_selection,
                    trial_from=trial_from, trial_to=trial_to, timeout_seconds=timeout_seconds,
                )
                loaded = load_systemid_export(
                    export, session_id=sid, date=date, session_number=session_number,
                    source_path=source,
                )
                failures.extend(loaded["failures"].to_dict("records"))
                trials = [t for t in loaded["trials"]
                          if (trial_from is None or t["trial"] >= trial_from)
                          and (trial_to is None or t["trial"] <= trial_to)
                          and (allowed_targets is None or t["n_targets"] in allowed_targets)
                          and (bg_values is None or np.any(np.isclose(t["bg"], bg_values)))]
                for trial in trials:
                    trial.update(animal=animal, dataset=dataset_name, source_folder=source_folder,
                                 source_session_id=sid, condition_dataset="")
                if not trials:
                    details = "; ".join(str(f.get("error", "")) for f in failures[-3:]
                                        if f.get("session_id") == sid)
                    raise ValueError(f"No usable trials match selection for {sid}. {details}")
                all_trials.extend(trials)
                n_eye = sum(len(t["time"]) for t in trials)
                summaries.append({
                    "session_id": sid, "date": date, "session": session_number,
                    "dataset": dataset_name, "source_folder": source_folder,
                    "n_trials": len(trials), "n_one_target": sum(t["n_targets"] == 1 for t in trials),
                    "n_two_target": sum(t["n_targets"] == 2 for t in trials),
                    "n_eye_samples": n_eye,
                    "missing_gaze_fraction": 1-sum(np.sum(t["valid"]) for t in trials)/n_eye,
                    "median_eye_dt_ms": 1000*np.median([t["median_eye_dt"] for t in trials]),
                    "max_eye_gap_ms": 1000*max(t["max_eye_gap"] for t in trials),
                    "target_timing_sources": ", ".join(sorted({str(t["timing_source"]) for t in trials})),
                    "eye_timing_sources": ", ".join(sorted({str(t.get("eye_timing_source", "not_exported")) for t in trials})),
                    "n_reward_centers": len(np.unique(np.stack([t["reward_center"] for t in trials]), axis=0)),
                    "source_path": str(source), "export_path": str(export),
                    "gaze_filter": "none", "gaze_interpolation": "none",
                })
                print(f"Loaded {sid}: {len(trials)} raw-gaze trials", flush=True)
            except Exception as exc:
                if not skip_load_errors:
                    raise
                failures.append({"session_id": sid, "date": date,
                                 "stage": "load_session", "error": str(exc)})
    if not all_trials and not allow_empty:
        detail = "; ".join(str(f.get("error", "")) for f in failures[-3:])
        raise ValueError("No usable system-ID trials were loaded. " + detail)
    trial_summary = pd.DataFrame([
        {k: t[k] for k in ("dataset", "source_folder", "session_id", "trial", "coherence", "bg", "n_targets",
                           "missing_gaze_fraction", "median_eye_dt", "max_eye_gap", "timing_source")}
        for t in all_trials
    ])
    result = {"trials": all_trials, "animal": animal, "animals": animals, "summary": pd.DataFrame(summaries),
            "trial_summary": trial_summary, "failures": pd.DataFrame(failures),
            "schema": "systemid-raw-v1"}
    for key in ("summary", "trial_summary", "failures"):
        if not result[key].empty:
            result[key]["animal"] = animal
    if source_folder in DATASET_FOLDERS.values():
        result["selection"] = systemid_selection(
            data_root, animal, date_from, date_to, datasets=dataset_name,
            sessions=sessions, trial_from=trial_from, trial_to=trial_to,
            n_targets=n_targets, bg_values=bg_values,
            include_pre_trials=include_pre_trials, reference_source=reference_source,
            sm3_missing_source=sm3_missing_source, sm3_max_age_sec=sm3_max_age_sec)
    # Lazy import: the state linker uses this module's date/path utilities.
    from systemid_states import attach_sm3_states, resolve_reference_source
    needs_states = any(resolve_reference_source(t, reference_source) == "pre_filtered"
                       for t in all_trials)
    if needs_states:
        if prediction_root is None and prediction_files is None:
            raise ValueError("Two-target auto analysis requires prediction_root with existing SM3 predictions; geometric fallback is disabled")
        result = attach_sm3_states(
            result, prediction_root, animal, prediction_files=prediction_files,
            missing_source=sm3_missing_source, max_state_age_sec=sm3_max_age_sec)
        for key in ("state_sources", "state_summary", "state_coverage"):
            if key in result and not result[key].empty:
                result[key]["animal"] = animal
    return result


def load_systemid_datasets(
    data_root, animal, date_from, date_to=None, *, datasets="exp1",
    output_root=None, cache_roots=None, prediction_roots=None,
    prediction_files=None, sessions=(1,), trial_from=None, trial_to=None,
    include_pre_trials=True, n_targets=None, bg_values=None,
    reference_source="auto", sm3_missing_source="raise", sm3_max_age_sec=None,
    **export_options,
):
    """Load exp1, reward switches, or both, matching each task's own SM3 files.

    ``datasets=None`` or ``'both'`` selects both. Paths default to
    output_root/<task>/systemId/raw_cache and output_root/<task>/hmm/tidSM3;
    task-keyed cache_roots/prediction_roots can override them. Sessions refer
    to physical files, never the internal reward blocks. In a combined load,
    session IDs and condition labels are task-specific, but calendar dates
    remain unchanged for whole-day cross-validation and bootstrap.

    Missing task folders in a mixed date range are audited, not substituted
    with another task. Missing SM3 sources obey sm3_missing_source, without
    fitting models or using a geometric fallback.
    """
    selected = normalize_datasets(datasets)
    multiple_animals = len(expand_animals(animal)) > 1
    if output_root is None and cache_roots is None:
        raise ValueError("Specify output_root or per-dataset cache_roots")
    caches = dict(cache_roots or {})
    predictions = dict(prediction_roots or {})
    if output_root is not None:
        output_root = platform_path(output_root)
        for name in selected:
            caches.setdefault(name, output_root/name/"systemId"/"raw_cache")
            predictions.setdefault(name, output_root/name/"hmm"/"tidSM3")
    missing_caches = [name for name in selected if name not in caches]
    if missing_caches:
        raise ValueError(f"Missing cache_roots for {missing_caches}")
    blocked = {"cache_root", "prediction_root", "source_folder", "allow_empty"} & export_options.keys()
    if blocked:
        raise ValueError(f"Use task-keyed paths rather than {sorted(blocked)}")
    combined = len(selected) > 1
    parts, task_rows = [], []
    table_keys = ("summary", "trial_summary", "failures", "state_sources",
                  "state_summary", "state_coverage")
    for name in selected:
        explicit_files = None
        if prediction_files is not None:
            explicit_files = prediction_files.get(name)
            if explicit_files is None and not combined:
                explicit_files = prediction_files
            elif explicit_files is None:
                raise ValueError("For both datasets, prediction_files must be keyed by task")
        part = load_systemid_sessions(
            data_root, animal, date_from, date_to, sessions=sessions,
            trial_from=trial_from, trial_to=trial_to,
            source_folder=DATASET_FOLDERS[name], cache_root=caches[name],
            prediction_root=predictions.get(name), prediction_files=explicit_files,
            include_pre_trials=include_pre_trials, n_targets=n_targets,
            bg_values=bg_values, reference_source=reference_source,
            sm3_missing_source=sm3_missing_source, sm3_max_age_sec=sm3_max_age_sec,
            allow_empty=combined, **export_options)
        for trial in part["trials"]:
            original_id = str(trial["session_id"])
            trial.update(dataset=name, source_folder=DATASET_FOLDERS[name],
                         source_session_id=original_id,
                         condition_dataset=(f"{name}, animal={trial['animal']}" if combined else f"animal={trial['animal']}")
                         if multiple_animals else name if combined else "")
            if combined:
                trial["session_id"] = f"{name}::{original_id}"
        for key in table_keys:
            if key not in part:
                continue
            table = pd.DataFrame(part[key]).copy()
            if not table.empty:
                table["dataset"], table["source_folder"] = name, DATASET_FOLDERS[name]
                if "session_id" in table:
                    table["source_session_id"] = table["session_id"]
                    if combined:
                        table["session_id"] = table["session_id"].map(
                            lambda value: f"{name}::{value}" if pd.notna(value) else value)
            part[key] = table
        usable = part["trials"]
        task_rows.append({"dataset": name, "source_folder": DATASET_FOLDERS[name],
                          "loaded_sessions": len(part.get("summary", [])),
                          "retained_sessions": len({t["session_id"] for t in usable}),
                          "retained_trials": len(usable),
                          "retained_one_target_trials": sum(t["n_targets"] == 1 for t in usable),
                          "retained_two_target_trials": sum(t["n_targets"] == 2 for t in usable),
                          "prediction_root": str(predictions.get(name, "")),
                          "cache_root": str(caches[name])})
        parts.append(part)
    result = {"trials": [trial for part in parts for trial in part["trials"]],
              "schema": "systemid-raw-v1", "datasets": selected,
              "animal": "both" if multiple_animals else expand_animals(animal)[0],
              "animals": expand_animals(animal),
              "dataset_summary": pd.DataFrame(task_rows)}
    for key in table_keys:
        tables = [part[key] for part in parts if key in part and not part[key].empty]
        result[key] = pd.concat(tables, ignore_index=True, sort=False) if tables else pd.DataFrame()
    if not result["trials"]:
        detail = "; ".join(result["failures"].get("error", pd.Series(dtype=str)).tail(3).astype(str))
        raise ValueError("No usable system-ID trials in the selected datasets. " + detail)
    result["selection"] = systemid_selection(
        data_root, animal, date_from, date_to, datasets=selected, sessions=sessions,
        trial_from=trial_from, trial_to=trial_to, n_targets=n_targets,
        bg_values=bg_values, include_pre_trials=include_pre_trials,
        reference_source=reference_source, sm3_missing_source=sm3_missing_source,
        sm3_max_age_sec=sm3_max_age_sec)
    result["notes"] = [
        "Reward center and width are read per trial, including internal reward-switch blocks.",
        "Combined conditions have task-specific baseline intercepts/motion kernels; other readout slopes remain shared.",
        "Internal reward blocks from one raw file remain one session group; calendar days are never split by task.",
    ]
    return result
