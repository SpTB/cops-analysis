"""Strict timestamp-prior linkage of held-out SM3 states to native trials.

CSV probabilities are retained on their original TrialStart-relative clock.
Only a strictly earlier sample can classify an input/event. No interpolation,
future CSV sample, smoothed estimate, geometric fallback, or cross-block
borrowing is permitted. This does NOT establish raw-data causality: legacy
SM3 gaze exports use centered step aggregation, interpolation, and/or zero-
phase filtering. Paired export options are reported in the source audit; the
existing posteriors are not recomputed. Gaps in score-mask-only CSVs expire after a short,
explicit maximum age rather than carrying the previous state indefinitely.

The SM3 CSV convention is TLeft/TRight = identities fixed at trial start, NOT
the currently left/right or reward-closer/farther target. The raw exporter uses
the same convention. A matched local fit artifact supplies target positions
for numerical identity verification; any needed permutation is applied once
per trial, never at a crossing. CSV probabilities themselves are not refit.
"""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
import hashlib
import json
import re

import numpy as np
import pandas as pd

from systemid_data import normalize_date, platform_path


PROBABILITY_COLUMNS = (
    "filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking",
)
IDENTITY_RULE = "initial-left-fixed"


def resolve_reference_source(trial, reference_source="auto"):
    """Resolve the analysis default without silently falling back for 2T.

    A single target is always selected model-free. Two-target ``auto`` means
    SM3 filtered state; a deliberately requested geometric comparison remains
    available under ``pre_gaze_nearest``/``model-free``.
    """
    source = str(reference_source).lower().replace("-", "_")
    if source not in {"auto", "pre_filtered", "pre_gaze_nearest", "model_free"}:
        raise ValueError("reference_source must be auto, pre_filtered, or pre_gaze_nearest")
    if int(trial["n_targets"]) == 1:
        return "model-free"
    return "pre_filtered" if source in {"auto", "pre_filtered"} else "pre_gaze_nearest"


def _validate_states(trial):
    if "state_time" not in trial or "state_probabilities" not in trial:
        raise ValueError(
            f"{trial.get('session_id', 'session')} trial {trial.get('trial')}: "
            "SM3 states are not attached. Call attach_sm3_states; geometric "
            "fallback is disabled."
        )
    time = np.asarray(trial["state_time"], dtype=float).reshape(-1)
    probabilities = np.asarray(trial["state_probabilities"], dtype=float)
    if probabilities.shape != (len(time), 3):
        raise ValueError("state_probabilities must have shape (len(state_time), 3)")
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError("state_time must be finite and strictly increasing")
    return time, probabilities


def lookup_pre_states(trial, query_time, *, max_age_sec=None):
    """Return strictly prior probabilities; NaNs mean missing or stale evidence.

    Returns ``(probabilities, source_time, reason)`` with the query's leading
    shape. Reasons are ``ok``, ``before_first_state``, ``state_gap``, or
    ``missing_probability``. Exact timestamp equality is deliberately excluded.
    """
    time, probabilities = _validate_states(trial)
    query = np.asarray(query_time, dtype=float)
    flat = query.reshape(-1)
    result = np.full((len(flat), 3), np.nan)
    source_time = np.full(len(flat), np.nan)
    reasons = np.full(len(flat), "before_first_state", dtype=object)
    age_limit = float(trial.get("state_max_age_sec", .036)
                      if max_age_sec is None else max_age_sec)
    if not np.isfinite(age_limit) or age_limit <= 0:
        raise ValueError("max_age_sec must be finite and positive")
    if len(time):
        index = np.searchsorted(time, flat, side="left") - 1
        exists = (index >= 0) & np.isfinite(flat)
        selected = np.flatnonzero(exists)
        if len(selected):
            preceding = index[selected]
            source_time[selected] = time[preceding]
            fresh = flat[selected] - time[preceding] <= age_limit
            finite = np.all(np.isfinite(probabilities[preceding]), axis=1)
            reasons[selected] = "state_gap"
            reasons[selected[fresh & ~finite]] = "missing_probability"
            good = selected[fresh & finite]
            result[good] = probabilities[index[good]]
            reasons[good] = "ok"
    return (result.reshape(query.shape + (3,)), source_time.reshape(query.shape),
            reasons.reshape(query.shape))


def select_pre_reference(trial, query, available=None, gaze=None, *,
                         reference_source="auto", hard_threshold=.9,
                         max_age_sec=None):
    """Select a zero-based fixed target identity using pre-event information.

    Probabilities must exceed (not equal) ``hard_threshold``. Confident N and
    ambiguous/missing states return ``None`` and a diagnostic reason; they are
    never substituted with the nearest target. ``available`` is either a 2x2
    array of current pre-input target positions or a length-two Boolean mask.
    """
    if not 0 <= float(hard_threshold) < 1:
        raise ValueError("hard_threshold must be in [0, 1)")
    source = resolve_reference_source(trial, reference_source)
    if available is None:
        availability = np.array([True, int(trial["n_targets"]) == 2])
        positions = None
    else:
        value = np.asarray(available)
        positions = np.asarray(value, dtype=float) if value.shape == (2, 2) else None
        availability = (np.all(np.isfinite(positions), axis=1) if positions is not None
                        else np.asarray(value, dtype=bool).reshape(2))
    if source == "model-free":
        return (0, "single_target") if availability[0] else (None, "target_unavailable")
    if source == "pre_gaze_nearest":
        if positions is None or gaze is None:
            raise ValueError("Geometric assignment requires pre-event positions and gaze")
        eye = np.asarray(gaze, dtype=float).reshape(2)
        distance = np.linalg.norm(positions-eye, axis=1)
        distance[~availability] = np.inf
        if not np.all(np.isfinite(eye)) or not np.any(np.isfinite(distance)):
            return None, "target_unavailable"
        return int(np.argmin(distance)), "geometric"
    probability, _, reason = lookup_pre_states(trial, float(query), max_age_sec=max_age_sec)
    if str(reason) != "ok":
        return None, str(reason)
    if probability[2] > hard_threshold:
        return None, "nontracking"
    target = int(np.argmax(probability[:2]))
    if probability[target] <= hard_threshold:
        return None, "ambiguous"
    return (target, "confident_tracking") if availability[target] else (None, "target_unavailable")


def _prediction_path(root, animal, date, prediction_files):
    key = f"{animal}_{date}"
    if prediction_files is not None:
        value = prediction_files.get(key, prediction_files.get(date))
        if value is None:
            raise FileNotFoundError(f"No explicit SM3 prediction file supplied for {key}")
        path = platform_path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = platform_path(root)
    root = root/"preds" if (root/"preds").is_dir() else root
    stem = f"{animal}_{date}_targetidsens3_distance_gated_random_effect_cv"
    pattern = re.compile(re.escape(stem) + r"(?:_v(\d+))?_predictions\.csv$")
    candidates = [(int(match[1] or 1), path)
                  for path in root.glob(stem + "*_predictions.csv")
                  if (match := pattern.fullmatch(path.name))]
    if not candidates:
        raise FileNotFoundError(f"No held-out SM3 predictions for {key} under {root}")
    largest = max(version for version, _ in candidates)
    selected = [path for version, path in candidates if version == largest]
    if len(selected) != 1:
        raise ValueError(f"Ambiguous SM3 prediction version for {key}; supply prediction_files")
    return selected[0]


def _load_day(path, animal, date):
    header = pd.read_csv(path, nrows=0).columns
    required = ["animal", "date", "block", "trial_no", "time_sec", "fold",
                "backgroundNoiseLvl", "targetVisibility", *PROBABILITY_COLUMNS]
    missing = set(required)-set(header)
    if missing:
        raise ValueError(f"{path.name}: missing required SM3 CV columns {sorted(missing)}")
    table = pd.read_csv(path, usecols=required)
    if table.empty:
        raise ValueError(f"Empty SM3 prediction CSV: {path}")
    if not table.animal.astype(str).str.lower().eq(animal).all():
        raise ValueError(f"Animal metadata mismatch in {path}")
    if {normalize_date(value) for value in table.date.astype(str).unique()} != {date}:
        raise ValueError(f"Date metadata mismatch in {path}")
    for column in ("block", "trial_no", "fold"):
        values = pd.to_numeric(table[column], errors="raise").to_numpy(float)
        if np.any(~np.isfinite(values)) or np.any(values < 1) or np.any(values != np.floor(values)):
            raise ValueError(f"Invalid held-out {column} identifiers in {path}")
        table[column] = values.astype(int)
    # A trial must be exclusively held out in one fold, not assembled from
    # independent in-sample fits or repeatedly predicted CV runs.
    if (table.groupby(["block", "trial_no"]).fold.nunique() != 1).any():
        raise ValueError(f"A trial has multiple CV folds in {path}")
    if table.duplicated(["block", "trial_no", "time_sec"]).any():
        raise ValueError(f"Duplicate SM3 trial/timestamps in {path}")
    probability = table.loc[:, PROBABILITY_COLUMNS].to_numpy(float)
    complete = np.all(np.isfinite(probability), axis=1)
    if np.any((probability[complete] < -1e-10) | (probability[complete] > 1+1e-10)):
        raise ValueError(f"Invalid probability outside [0, 1] in {path}")
    if np.any(np.abs(probability[complete].sum(axis=1)-1) > 1e-5):
        raise ValueError(f"SM3 filtered probabilities do not sum to one in {path}")
    if not np.all(np.isfinite(table.time_sec)):
        raise ValueError(f"Nonfinite SM3 timestamps in {path}")
    return table


def _identity_records(prediction_path):
    """Read only the matched, trusted-local artifact; retain small position QA."""
    import joblib
    stem = prediction_path.stem.removesuffix("_predictions")
    fit_path = prediction_path.parent.parent/"fits"/(stem+".joblib")
    if not fit_path.is_file():
        raise FileNotFoundError(
            f"Matched SM3 fit required to verify fixed target identities: {fit_path}"
        )
    saved = joblib.load(fit_path)
    blocks = saved.get("independent", {}).get("block_results", [])
    block_paths = {int(item["block"]): str(item.get("raw_path", "")) for item in blocks}
    # A retained fitting block can pool several chronological source files.
    # Their physical block identifiers, not the pooled block number, match CSV.
    day_data = saved.get("independent", {}).get("day_data", {})
    physical = day_data.get("physical_block_table")
    if physical is not None:
        physical = pd.DataFrame(physical)
        if {"block", "raw_path"}.issubset(physical.columns):
            block_paths.update({int(row.block): str(row.raw_path)
                                for row in physical.itertuples(index=False)})
    layout = _prediction_layout(day_data, physical)
    datasets = [(item["model"]["sensory_model"]["_data"], int(item["block"]))
                for item in blocks]
    no_background = saved.get("no_background") or {}
    datasets.extend((item["model"]["sensory_model"]["_data"], None)
                    for item in no_background.get("condition_results", []))
    records = {}
    for data, default_block in datasets:
        if str(data.get("position_unit")) != "deg":
            raise ValueError(f"Identity verification needs degree positions in {fit_path}")
        trial_ids = np.asarray(data["trial_idx"], int)
        sources = data.get("source_block")
        if sources is None:
            if default_block is None:
                raise ValueError(f"No source-block identity in {fit_path}")
            sources = np.full(len(trial_ids), default_block)
        for i, trial_id in enumerate(trial_ids):
            block = int(sources[i])
            time = np.asarray(data["t_rel"][i], float)
            left = np.asarray(data["x1"][i], float)
            right = np.asarray(data["x2"][i], float)
            valid = np.isfinite(time) & np.all(np.isfinite(left), axis=1) & np.all(np.isfinite(right), axis=1)
            if "mask" in data:
                # Fixed-length exports can retain intended target positions
                # and nominal timestamps after an aborted trial. Those rows
                # never supplied SM3 observations/predictions and cannot be
                # compared against the actual, shorter native display log.
                observed = np.asarray(data["mask"][i], dtype=bool)
                if observed.shape != valid.shape:
                    raise ValueError(f"Saved SM3 observation mask shape mismatch in {fit_path}")
                valid &= observed
            index = np.flatnonzero(valid)
            if not len(index):
                continue
            index = index[np.unique(np.linspace(0, len(index)-1, min(100, len(index))).astype(int))]
            records[(block, int(trial_id))] = {
                "time": time[index].copy(),
                "targets": np.stack((left[index], right[index]), axis=1),
                "source_path": block_paths.get(block, ""),
            }
    export_paths = [item.get("export_path") for item in blocks]
    export_paths.extend(data.get("source_path") for data, _ in datasets)
    metadata = _preprocessing_metadata(export_paths)
    metadata.update(layout)
    return records, fit_path, metadata


def _prediction_layout(day_data, physical):
    """Recover internal-block provenance from the matched saved artifact.

    In ordinary exp1 CSVs block is the chronological physical source file.
    In rewSwitches CSVs block is a day-wide internal-block identifier; the
    original whole-file trial number is retained, never reset within a block.
    """
    fields = {"block", "source_file_block", "internal_block", "raw_path"}
    internal = bool(day_data.get("config", {}).get("split_internal_blocks", False))
    internal |= physical is not None and fields.issubset(physical.columns)
    lookup = {}
    if internal:
        if physical is None or not fields.issubset(physical.columns):
            raise ValueError("Saved internal-block SM3 fit has no physical source-file/internal-block mapping")
        for row in physical.itertuples(index=False):
            values = np.asarray([row.block, row.source_file_block, row.internal_block], float)
            if np.any(~np.isfinite(values)) or np.any(values < 1) or np.any(values != np.floor(values)):
                raise ValueError("Invalid source-file/internal-block identifiers in saved SM3 provenance")
            block, source_file, joint = values.astype(int)
            key = (int(source_file), int(joint))
            if key in lookup:
                raise ValueError("Ambiguous SM3 physical-file/internal-block provenance")
            lookup[key] = {"prediction_block": int(block), "source_file_block": int(source_file),
                           "internal_block": int(joint), "source_path": str(row.raw_path)}
    return {
        "prediction_blocks_are_internal": bool(internal),
        "prediction_block_rule": ("physical source-file session + original joint_block"
                                  if internal else "physical source-file session"),
        "prediction_block_mapping": json.dumps(list(lookup.values()), sort_keys=True),
        "_prediction_block_lookup": lookup,
    }


def _rew_switches_trial(trial, dataset):
    labels = [trial.get("dataset", ""), trial.get("source_folder", ""),
              dataset.get("dataset", ""), dataset.get("source_folder", "")]
    if any(str(value).lower() == "rewswitches" for value in labels):
        return True
    parts = PureWindowsPath(str(trial.get("source_path", "")).replace("/", "\\")).parts
    return any(part.lower() == "rewswitches" for part in parts)


def _check_source_path(source, reference_source):
    """Permit Windows/WSL mounts, but never confuse task source folders."""
    if not source or not reference_source:
        return
    parts = lambda value: PureWindowsPath(str(value).replace("/", "\\")).parts
    left, right = parts(source), parts(reference_source)
    folders = lambda items: next((part.lower() for part in items
                                 if part.lower() in {"experimental", "rewswitches"}), None)
    left_folder, right_folder = folders(left), folders(right)
    if left[-1].lower() != right[-1].lower() or (
            left_folder is not None and right_folder is not None
            and left_folder != right_folder):
        raise ValueError(f"SM3/raw physical source-file mismatch: {source} vs {reference_source}")


def _prediction_block(trial, layout):
    """Map an unchanged raw physical-file/trial identity, without guessing."""
    session = int(trial["session_number"])
    if not layout.get("prediction_blocks_are_internal", False):
        return session
    value = float(trial.get("joint_block", np.nan))
    if not np.isfinite(value) or value < 1 or value != np.floor(value):
        raise ValueError(
            f"{trial['session_id']} trial {trial['trial']}: internal-block SM3 linkage "
            "requires the original finite joint_block; re-export the raw trial metadata"
        )
    key = (session, int(value))
    record = layout.get("_prediction_block_lookup", {}).get(key)
    if record is None:
        raise FileNotFoundError(
            f"No SM3 mapping for physical source file {session}, internal block {int(value)} "
            f"on {trial['date']}"
        )
    source = str(trial.get("source_path", ""))
    if not source or source in {"[]", "None"}:
        raise ValueError("Internal-block SM3 linkage requires the original raw source_path")
    _check_source_path(source, record["source_path"])
    return int(record["prediction_block"])


def _preprocessing_metadata(export_paths):
    """Read small opts variables, not gaze/target arrays, from paired exports."""
    from scipy.io import loadmat
    # Combined no-background fits save a '; '-joined list of source exports.
    paths = list(dict.fromkeys(part.strip()
                              for value in export_paths if value
                              for part in str(value).split(";") if part.strip()))
    observed, errors = [], []
    for value in paths:
        path = platform_path(value)
        if not path.is_file():
            errors.append(f"missing export: {value}")
            continue
        try:
            loaded = loadmat(path, simplify_cells=True, variable_names=["opts"])
            options = loaded.get("opts")
            if not isinstance(options, dict):
                errors.append(f"no saved opts: {value}")
                continue
            observed.append({"gaze_lowpass_hz": float(options.get("lowpassHz", np.nan)),
                             "gaze_interp_blink_sec": float(options.get("interpBlinkSec", np.nan)),
                             "gaze_aggregation": str(options.get("gazeAgg", "unknown"))})
        except (OSError, ValueError, NotImplementedError) as exc:
            errors.append(f"could not read opts: {value}: {exc}")
    metadata = {"state_preprocessing_causal": False,
                "preprocessing_export_paths": " | ".join(paths),
                "preprocessing_metadata_status": "verified_saved_opts" if observed and not errors else "incomplete_or_unknown",
                "preprocessing_metadata_notes": " | ".join(errors),
                "state_causality_note": "Only CSV timestamps are prior; original SM3 gaze preprocessing/centered aggregation can include future raw samples."}
    for name in ("gaze_lowpass_hz", "gaze_interp_blink_sec", "gaze_aggregation"):
        values = list(dict.fromkeys(item[name] for item in observed))
        metadata[name] = values[0] if len(values) == 1 else (" | ".join(map(str, values)) if values else np.nan)
    return metadata


def _verify_identity(trial, record, *, tolerance_deg=.75):
    """Compare both identity permutations against the saved fitting positions.

    Small constant target-clock alignment differences are profiled strictly for
    this OFFLINE position QA, never to shift a state probability timestamp.
    The best permutation must be spatially accurate and unambiguous. Identity
    can be swapped once for a trial, never at target crossings.
    """
    source = str(trial.get("source_path", ""))
    reference_source = record.get("source_path", "")
    _check_source_path(source, reference_source)
    time = np.asarray(trial["step_time"], float)
    targets = np.asarray(trial["targets"], float)
    query = record["time"]
    expected = record["targets"]
    scores = np.full((2, 25), np.inf)
    offsets = np.linspace(-.12, .12, 25)
    for j, offset in enumerate(offsets):
        index = np.searchsorted(time, query+offset, side="right")-1
        keep = (index >= 0) & (index < len(time))
        if np.sum(keep) < min(5, len(query)):
            continue
        observed = targets[index[keep]]
        desired = expected[keep]
        for permutation in range(2):
            delta = observed[:, ::-1] - desired if permutation else observed-desired
            distance = np.linalg.norm(delta, axis=2)
            finite = np.all(np.isfinite(distance), axis=1)
            if np.sum(finite) >= min(5, len(query)):
                scores[permutation, j] = np.median(distance[finite])
    best = np.min(scores, axis=1)
    swap = int(np.argmin(best))
    error = float(best[swap])
    margin = float(best[1-swap]-error)
    if not np.isfinite(error) or error > tolerance_deg or margin < .25:
        raise ValueError(
            f"SM3/raw target identity could not be verified for {trial['session_id']} "
            f"trial {trial['trial']}: position error={error:.3f} deg, "
            f"permutation margin={margin:.3f} deg"
        )
    return bool(swap), error, margin, float(offsets[np.argmin(scores[swap])])


def attach_sm3_states(dataset, prediction_root, animal, *, prediction_files=None,
                      max_state_age_sec=None, missing_source="raise",
                      verify_identity=True):
    """Attach OOF filtered probabilities to raw two-target trials, by day/block.

    ``prediction_root`` can be the tidSM3 folder or its preds subfolder. The
    highest numbered CSV revision is chosen and explicitly reported; paths can
    instead be fixed with ``prediction_files={date: path}``. Ordinary exp1 CSV
    block equals chronological source-file session_number. In rewSwitches the
    paired saved provenance maps (source-file session_number, joint_block) to
    the CSV internal-block identifier; original whole-file trial IDs are kept.
    The paired fit is used only for target-position/source verification, never
    as a source of in-sample probabilities. Missing trials remain with NaNs at
    queries. A missing day/block source raises unless ``missing_source='exclude'``
    was explicitly requested; excluded trials are recorded in state_coverage.
    Explicit exclusion can return one-target-only or empty components so a
    multi-dataset loader can retain other available sources and their audits.
    One-target trials pass through unchanged and always use model-free selection.
    """
    animal = str(animal).lower()
    if missing_source not in {"raise", "exclude"}:
        raise ValueError("missing_source must be 'raise' or 'exclude'")
    if max_state_age_sec is not None and (not np.isfinite(max_state_age_sec)
                                         or max_state_age_sec <= 0):
        raise ValueError("max_state_age_sec must be finite and positive")
    days, paths, absent, identity, fit_paths, preprocessing = {}, {}, {}, {}, {}, {}
    grouped_rows, block_sets, normalized_dates = {}, {}, {}
    def date_key(value):
        raw = str(value)
        if raw not in normalized_dates:
            normalized_dates[raw] = normalize_date(raw)
        return normalized_dates[raw]
    for trial in dataset["trials"]:
        if int(trial["n_targets"]) != 2:
            continue
        date = date_key(trial["date"])
        if date in days or date in absent:
            continue
        try:
            path = _prediction_path(prediction_root, animal, date, prediction_files)
            days[date] = _load_day(path, animal, date)
            # Build integer row lookups once, not a full CSV-length Boolean
            # mask (and block set) for each raw trial in a large date range.
            grouped_rows[date] = days[date].groupby(
                ["block", "trial_no"], sort=False
            ).indices
            block_sets[date] = set(days[date].block.unique())
            paths[date] = path
            if verify_identity or any(_rew_switches_trial(item, dataset)
                                      for item in dataset["trials"]
                                      if int(item["n_targets"]) == 2 and date_key(item["date"]) == date):
                identity[date], fit_paths[date], preprocessing[date] = _identity_records(path)
        except FileNotFoundError as exc:
            if missing_source == "raise":
                raise
            absent[date] = str(exc)
    attached, audit = [], []
    for original in dataset["trials"]:
        trial = dict(original)
        if int(trial["n_targets"]) != 2:
            attached.append(trial)
            continue
        date = date_key(trial["date"])
        session = int(trial["session_number"])
        number = int(trial["trial"])
        row = {"session_id": trial["session_id"], "date": date,
               "session_number": session, "trial": number,
               "n_input_times": max(len(trial["step_time"])-1, 0)}
        block_error = absent.get(date)
        prediction_block = None
        if block_error is None:
            try:
                prediction_block = _prediction_block(trial, preprocessing.get(date, {}))
                if prediction_block not in block_sets[date]:
                    block_error = f"No SM3 prediction block {prediction_block} for {date} (physical source file {session})"
            except FileNotFoundError as exc:
                block_error = str(exc)
        row.update(prediction_block=prediction_block, joint_block=trial.get("joint_block", np.nan))
        if block_error is not None:
            error = block_error
            if missing_source == "raise":
                raise FileNotFoundError(error)
            audit.append({**row, "status": "excluded_missing_source", "error": error,
                          "n_predictions": 0, "n_preinput_covered": 0})
            continue
        day = days[date]
        indices = grouped_rows[date].get((prediction_block, number), np.empty(0, dtype=int))
        layout = preprocessing.get(date, {})
        if not len(indices) and layout.get("prediction_blocks_are_internal", False):
            other_blocks = [item["prediction_block"]
                            for item in layout.get("_prediction_block_lookup", {}).values()
                            if item["source_file_block"] == session
                            and item["prediction_block"] != prediction_block]
            if any((other, number) in grouped_rows[date] for other in other_blocks):
                raise ValueError(
                    f"{trial['session_id']} original trial {number}: raw joint_block disagrees "
                    "with the matched SM3 internal-block provenance; no other block is substituted"
                )
        table = day.iloc[indices].sort_values("time_sec")
        state_time = table.time_sec.to_numpy(float)
        probability = table.loc[:, PROBABILITY_COLUMNS].to_numpy(float)
        identity_swapped, identity_error, identity_margin, identity_qa_offset = False, np.nan, np.nan, np.nan
        if len(table):
            if not np.allclose(table.backgroundNoiseLvl, float(trial["bg"]), atol=1e-6):
                raise ValueError(f"SM3 background mismatch: {trial['session_id']} trial {number}")
            if not np.allclose(table.targetVisibility, float(trial["coherence"]), atol=1e-6):
                raise ValueError(f"SM3 visibility mismatch: {trial['session_id']} trial {number}")
            eye_time = np.asarray(trial["time"], float)
            # CSV t_rel and native eye times share TrialStart, never GO-reset.
            if state_time[0] < eye_time[0]-.2 or state_time[-1] > eye_time[-1]+.2:
                raise ValueError(f"SM3/native TrialStart clock mismatch: {trial['session_id']} trial {number}")
            if verify_identity:
                record = identity[date].get((prediction_block, number))
                if record is None:
                    raise ValueError(f"No fitted target positions to verify SM3 identities for {trial['session_id']} trial {number}")
                identity_swapped, identity_error, identity_margin, identity_qa_offset = _verify_identity(trial, record)
                if identity_swapped:
                    probability = probability[:, [1, 0, 2]]
        differences = np.diff(state_time)
        typical_dt = float(np.median(differences)) if len(differences) else .024
        age = (float(max_state_age_sec) if max_state_age_sec is not None
               else min(.1, 1.5*typical_dt))
        trial.update(state_time=state_time, state_probabilities=probability,
                     state_max_age_sec=age, state_estimate="filtered",
                     state_prediction_path=str(paths[date]), state_is_held_out=True,
                     state_prediction_block=int(prediction_block),
                     state_identity_rule=IDENTITY_RULE,
                     state_identity_verified=bool(verify_identity and len(table)),
                     state_identity_swapped=identity_swapped,
                     state_fold=(int(table.fold.iloc[0]) if len(table) else None))
        queries = np.asarray(trial["step_time"], float)[1:]
        pre_probability, _, reason = lookup_pre_states(trial, queries)
        covered = np.all(np.isfinite(pre_probability), axis=1)
        attached.append(trial)
        audit.append({**row, "status": "attached" if len(table) else "missing_trial",
                      "n_predictions": len(table), "fold": trial["state_fold"],
                      "state_max_age_sec": age, "median_state_dt_sec": typical_dt,
                      "identity_swapped": identity_swapped,
                      "identity_position_error_deg": identity_error,
                      "identity_permutation_margin_deg": identity_margin,
                      "identity_qa_offset_sec": identity_qa_offset,
                      "n_preinput_covered": int(covered.sum()),
                      "preinput_coverage": float(covered.mean()) if len(covered) else np.nan,
                      "n_preinput_confident_tracking": int(np.sum(np.max(pre_probability[:, :2], axis=1) > .9)),
                      "prediction_path": str(paths[date])})
    coverage = pd.DataFrame(audit)
    summary = (coverage.groupby(["session_id", "date", "session_number"], as_index=False)
               .agg(n_two_target_trials=("trial", "size"),
                    n_predictions=("n_predictions", "sum"),
                    n_input_times=("n_input_times", "sum"),
                    n_preinput_covered=("n_preinput_covered", "sum"))) if len(coverage) else pd.DataFrame()
    if len(summary):
        summary["preinput_coverage"] = summary.n_preinput_covered/summary.n_input_times
    sources = pd.DataFrame([
        {"animal": animal, "date": date, "prediction_path": str(paths[date]),
         "n_blocks": len(block_sets[date]), "n_trials": len(grouped_rows[date]),
         "n_rows": len(day), "state_estimate": "filtered", "held_out_folds": str(sorted(day.fold.unique())),
         "fit_path": str(fit_paths.get(date, "")),
         "prediction_sha256": hashlib.sha256(paths[date].read_bytes()).hexdigest(),
         "fit_sha256": (hashlib.sha256(fit_paths[date].read_bytes()).hexdigest()
                         if date in fit_paths else ""),
         "identity_rule": IDENTITY_RULE,
         "identity_validation": ("numeric comparison with matched saved fitting positions" if verify_identity else "UNVERIFIED; explicit verify_identity=False"),
         "time_alignment": "original TrialStart seconds; strictly prior CSV samples; no interpolation",
         **{key: value for key, value in preprocessing.get(date, {
             "state_preprocessing_causal": False, "preprocessing_metadata_status": "not_checked"
         }).items() if not key.startswith("_")}}
        for date, day in days.items()
    ])
    if missing_source == "raise" and len(coverage) and not any(
            int(t["n_targets"]) == 2 and len(t.get("state_time", [])) for t in attached):
        raise ValueError("No two-target trial had usable matching SM3 states. See selected dates/blocks/trials.")
    result = dict(dataset)
    result.update(trials=attached, state_coverage=coverage, state_summary=summary,
                  state_sources=sources)
    return result
