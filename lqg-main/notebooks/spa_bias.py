"""Target-centered spatial gaze-bias maps for selected CoPs sessions.

The analysis deliberately excludes reward-location variables.  Gaze is aligned
to the target identified by the held-out SM/SM3 state probabilities, then target
screen-position cells can be standardized to equal total influence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import sessionio
import sm_prediction_data
import batch_sm
from cops_animals import expand_animals


_ANIMAL_ALIASES = {
    "ka": "kaki", "kaki": "kaki", "ly": "lychee", "lychee": "lychee",
}


def _animal_name(value):
    key = str(value).strip().lower()
    if key not in _ANIMAL_ALIASES:
        raise ValueError("animal must be ka/kaki or ly/lychee")
    return _ANIMAL_ALIASES[key]


def _selection_rows(selections):
    """Validate the notebook's explicit animal/date/session selections."""
    if isinstance(selections, Mapping):
        selections = [selections]
    if not isinstance(selections, Sequence) or isinstance(selections, (str, bytes)):
        raise TypeError("selections must be a sequence of dictionaries")
    rows = []
    for selection in selections:
        if not isinstance(selection, Mapping):
            raise TypeError("each selection must be a dictionary")
        if "animal" not in selection or "date" not in selection:
            raise ValueError("each selection needs 'animal' and 'date'")
        sessions = selection.get("sessions", selection.get("session"))
        if sessions is None:
            normalized_sessions = None
        else:
            if np.isscalar(sessions):
                sessions = [sessions]
            normalized_sessions = sorted({int(value) for value in sessions})
            if not normalized_sessions or normalized_sessions[0] < 1:
                raise ValueError("sessions must contain positive one-based integers")
        rows.append({
            "animal": _animal_name(selection["animal"]),
            "date": sessionio.normalize_date(selection["date"]),
            "sessions": normalized_sessions,
        })
    if not rows:
        raise ValueError("at least one session selection is required")
    return rows


def range_selections(data_root, animals, date_from, date_to=None, *, session=None):
    """Resolve the same inclusive animal/date/session interface as saccTiming."""
    animals = expand_animals(animals)
    date_from, date_to = sm_prediction_data.resolve_date_range(
        date_from, date_to
    )
    jobs = batch_sm.discover_sm_days(
        data_root, animals=animals, date_from=date_from, date_to=date_to
    )
    if jobs.empty:
        raise ValueError("No experimental days were found in the requested date range")
    selections = []
    for animal in animals:
        animal_jobs = jobs.loc[jobs["animal"] == animal]
        if session is not None and len(animal_jobs) != 1:
            raise ValueError(
                "session selects one chronological block from one day; set "
                "date_from and date_to explicitly to the same day; empty date_to selects all later dates"
            )
        for row in animal_jobs.itertuples(index=False):
            selections.append({
                "animal": animal,
                "date": str(row.date),
                "sessions": None if session is None else [int(session)],
            })
    return selections


def session_range_inventory(
    data_root, animals, date_from, date_to=None, *, session=None,
):
    """List sessions selected by the saccTiming-style range configuration."""
    selections = range_selections(
        data_root, animals, date_from, date_to, session=session
    )
    return selected_session_inventory(data_root, selections)


def selected_session_inventory(data_root, selections):
    """Return available files and flag missing day folders without crashing."""
    records = []
    for selection in _selection_rows(selections):
        requested = selection["sessions"]
        try:
            session_rows = sessionio.session_file_table(
                data_root, selection["animal"], selection["date"]
            )
        except (FileNotFoundError, OSError) as exc:
            missing_sessions = requested if requested is not None else [pd.NA]
            for block in missing_sessions:
                records.append({
                    "animal": selection["animal"],
                    "date": selection["date"],
                    "session": block,
                    "encoded_time": "",
                    "file_name": "",
                    "size_mb": np.nan,
                    "path": None,
                    "selected": True,
                    "status": "missing",
                    "error": f"{type(exc).__name__}: {exc}",
                })
            continue
        for row in session_rows:
            record = dict(row)
            record.update({
                "animal": selection["animal"],
                "date": selection["date"],
                "selected": requested is None or row["session"] in requested,
                "status": "available",
                "error": "",
            })
            records.append(record)
    if not records:
        return pd.DataFrame(columns=[
            "animal", "date", "session", "encoded_time", "file_name",
            "size_mb", "path", "selected", "status", "error",
        ])
    result = pd.DataFrame.from_records(records)
    return result.drop_duplicates(["animal", "date", "session"]).sort_values(
        ["animal", "date", "session"], ignore_index=True
    )


def load_selected_sessions(
    data_root,
    prediction_root,
    selections,
    *,
    model="sm3",
    modeling_output_root=None,
    save_modeling_exports=True,
    include_pre_trials=True,
    background_noise_gt=0.0,
    fail_fast=True,
):
    """Load selected blocks using the same export/HMM alignment as saccTiming.

    ``selections`` is a list such as::

        [{"animal": "kaki", "date": "Jul02", "sessions": [1, 3]}]

    Set ``sessions`` to ``None`` to load every chronological block that day.
    """
    loaded, report = [], []
    for selection in _selection_rows(selections):
        animal, date = selection["animal"], selection["date"]
        try:
            files = sessionio.list_session_files(data_root, animal, date)
            blocks = selection["sessions"] or list(range(1, len(files) + 1))
            prediction_file = sm_prediction_data.find_state_predictions(
                prediction_root, animal, date, model=model
            )
        except Exception as exc:
            blocks = selection["sessions"] or [pd.NA]
            for block in blocks:
                report.append({
                    "animal": animal, "date": date, "block": block,
                    "status": "failed", "file_name": "", "n_trials": 0,
                    "matched_prediction_rows": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            print(f"[spatial bias] {animal} {date} FAILED: {type(exc).__name__}: {exc}")
            if fail_fast:
                raise
            continue
        for block in blocks:
            if block > len(files):
                error = (
                    f"IndexError: session={block} is outside 1..{len(files)} "
                    f"for {animal}/{date}"
                )
                report.append({
                    "animal": animal, "date": date, "block": block,
                    "status": "failed", "file_name": "", "n_trials": 0,
                    "matched_prediction_rows": 0, "error": error,
                })
                if fail_fast:
                    raise IndexError(error.removeprefix("IndexError: "))
                continue
            ex_path = files[block - 1]
            print(f"[spatial bias] {animal} {date} block {block}: {ex_path.name}")
            try:
                prepared = sm_prediction_data.prepare_state_data(
                    ex_path,
                    prediction_file,
                    block=block,
                    save_modeling_export=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )
                prepared["animal"] = animal
                prepared["date"] = date
                loaded.append(prepared)
                report.append({
                    "animal": animal, "date": date, "block": block,
                    "status": "loaded", "file_name": ex_path.name,
                    "n_trials": int(len(prepared["data"]["trial_idx"])),
                    "matched_prediction_rows": int(
                        prepared["matched_prediction_rows"]
                    ),
                    "error": "",
                })
            except Exception as exc:
                report.append({
                    "animal": animal, "date": date, "block": block,
                    "status": "failed", "file_name": ex_path.name,
                    "n_trials": 0, "matched_prediction_rows": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"  FAILED: {type(exc).__name__}: {exc}")
                if fail_fast:
                    raise
    if not loaded:
        raise ValueError("No selected sessions were loaded")
    return {
        "schema": "spatial-bias-sessions-v1",
        "sessions": loaded,
        "report": pd.DataFrame.from_records(report),
        "model": str(model),
    }


def load_session_range(
    data_root,
    prediction_root,
    animals,
    date_from,
    date_to=None,
    *,
    session=None,
    **load_options,
):
    """Load sessions with the same range arguments used by saccTiming."""
    animals = expand_animals(animals)
    selections = range_selections(
        data_root, animals, date_from, date_to, session=session
    )
    result = load_selected_sessions(
        data_root, prediction_root, selections, **load_options
    )
    resolved_from, resolved_to = sm_prediction_data.resolve_date_range(
        date_from, date_to
    )
    result.update({
        "animals": animals,
        "date_from": sessionio.normalize_date(resolved_from),
        "date_to": None if resolved_to is None else sessionio.normalize_date(resolved_to),
        "session": None if session is None else int(session),
    })
    return result


def _sample_durations(time):
    """Approximate the exposure represented by each target-step sample."""
    time = np.asarray(time, dtype=float)
    result = np.zeros(time.shape, dtype=float)
    finite = np.flatnonzero(np.isfinite(time))
    if not finite.size:
        return result
    ordered_time = time[finite]
    positive = np.diff(ordered_time)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    fallback = float(np.median(positive)) if positive.size else 1.0
    dt = np.diff(ordered_time, append=ordered_time[-1] + fallback)
    dt[~np.isfinite(dt) | (dt <= 0)] = fallback
    if positive.size:
        dt = np.minimum(dt, 3.0 * fallback)
    result[finite] = dt
    return result


def extract_target_relative_samples(
    loaded,
    *,
    state_estimate="smoothed",
    min_state_probability=0.5,
    trial_from=None,
    trial_to=None,
):
    """Create a reward-free table of gaze relative to the tracked target.

    The export coordinate system has screen-down positive y.  Returned ``*_y``
    coordinates are flipped so positive y is up in the maps.
    """
    sessions = loaded.get("sessions", loaded) if isinstance(loaded, Mapping) else loaded
    records = []
    for prepared in sessions:
        data = prepared["data"]
        state, confidence, _ = sm_prediction_data.state_arrays(
            prepared, state_estimate
        )
        for row, trial in enumerate(data["trial_idx"]):
            trial = int(trial)
            if trial_from is not None and trial < int(trial_from):
                continue
            if trial_to is not None and trial > int(trial_to):
                continue
            gaze = np.asarray(data["gaze"][row], float)
            target1 = np.asarray(data["x1"][row], float)
            target2 = np.asarray(data["x2"][row], float)
            time = np.asarray(data["t_rel"][row], float)
            step = np.asarray(data["step"][row], float)
            trial_state = np.asarray(state[row], float)
            trial_confidence = np.asarray(confidence[row], float)
            target = np.full_like(gaze, np.nan)
            target[trial_state == 1] = target1[trial_state == 1]
            target[trial_state == 2] = target2[trial_state == 2]
            duration = _sample_durations(time)
            keep = (
                np.asarray(data["mask"][row], bool)
                & np.all(np.isfinite(gaze), axis=1)
                & np.all(np.isfinite(target), axis=1)
                & np.isfinite(time)
                & np.isfinite(trial_confidence)
                & (trial_confidence >= float(min_state_probability))
                & np.isin(trial_state, [1, 2])
                & np.isfinite(duration) & (duration > 0)
            )
            for index in np.flatnonzero(keep):
                error = gaze[index] - target[index]
                records.append({
                    "animal": prepared["animal"],
                    "date": prepared["date"],
                    "block": int(prepared["block"]),
                    "session_id": (
                        f"{prepared['animal']}_{prepared['date']}_"
                        f"b{int(prepared['block']):02d}"
                    ),
                    "trial": trial,
                    "step": int(step[index]) if np.isfinite(step[index]) else -1,
                    "time_s": float(time[index]),
                    "tracked_state": int(trial_state[index]),
                    "state_probability": float(trial_confidence[index]),
                    "gaze_x_deg": float(gaze[index, 0]),
                    "gaze_y_deg": float(-gaze[index, 1]),
                    "target_x_deg": float(target[index, 0]),
                    "target_y_deg": float(-target[index, 1]),
                    "error_x_deg": float(error[0]),
                    "error_y_deg": float(-error[1]),
                    "sample_weight_s": float(duration[index]),
                    "background_noise": float(data["background"][row]),
                    "target_visibility": float(data["visibility"][row]),
                })
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise ValueError(
            "No samples passed the gaze, target, and HMM-confidence filters"
        )
    return result


def extract_all_target_samples(
    loaded,
    *,
    trial_from=None,
    trial_to=None,
):
    """Create target-position exposure independent of gaze and HMM tracking.

    Both targets contribute at every finite target step.  Each receives half
    the step duration, so summed control exposure is on the same one-target
    time scale as the HMM-selected tracked-target exposure.
    """
    sessions = loaded.get("sessions", loaded) if isinstance(loaded, Mapping) else loaded
    records = []
    for prepared in sessions:
        data = prepared["data"]
        for row, trial in enumerate(data["trial_idx"]):
            trial = int(trial)
            if trial_from is not None and trial < int(trial_from):
                continue
            if trial_to is not None and trial > int(trial_to):
                continue
            target1 = np.asarray(data["x1"][row], float)
            target2 = np.asarray(data["x2"][row], float)
            time = np.asarray(data["t_rel"][row], float)
            step = np.asarray(data["step"][row], float)
            duration = _sample_durations(time)
            available = np.asarray(data["target_available"][row], bool)
            keep = (
                available
                & np.all(np.isfinite(target1), axis=1)
                & np.all(np.isfinite(target2), axis=1)
                & np.isfinite(time)
                & np.isfinite(duration) & (duration > 0)
            )
            for index in np.flatnonzero(keep):
                for target_id, target in ((1, target1), (2, target2)):
                    records.append({
                        "animal": prepared["animal"],
                        "date": prepared["date"],
                        "block": int(prepared["block"]),
                        "trial": trial,
                        "step": (
                            int(step[index]) if np.isfinite(step[index]) else -1
                        ),
                        "target_id": target_id,
                        "target_x_deg": float(target[index, 0]),
                        "target_y_deg": float(-target[index, 1]),
                        "sample_weight_s": float(duration[index] / 2.0),
                    })
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise ValueError("No finite two-target samples are available for control coverage")
    return result


def extract_tracking_independent_gaze_samples(
    loaded,
    *,
    trial_from=None,
    trial_to=None,
):
    """Create valid gaze/target samples without HMM state conditioning.

    Each valid gaze sample is paired once with each of the two targets.  Both
    rows receive half the step duration, so gaze retains one full step of mass
    while the target denominator represents the equally weighted union of the
    two target occupancies.
    """
    sessions = loaded.get("sessions", loaded) if isinstance(loaded, Mapping) else loaded
    records = []
    for prepared in sessions:
        data = prepared["data"]
        for row, trial in enumerate(data["trial_idx"]):
            trial = int(trial)
            if trial_from is not None and trial < int(trial_from):
                continue
            if trial_to is not None and trial > int(trial_to):
                continue
            gaze = np.asarray(data["gaze"][row], float)
            target1 = np.asarray(data["x1"][row], float)
            target2 = np.asarray(data["x2"][row], float)
            time = np.asarray(data["t_rel"][row], float)
            step = np.asarray(data["step"][row], float)
            duration = _sample_durations(time)
            keep = (
                np.asarray(data["mask"][row], bool)
                & np.all(np.isfinite(gaze), axis=1)
                & np.all(np.isfinite(target1), axis=1)
                & np.all(np.isfinite(target2), axis=1)
                & np.isfinite(time)
                & np.isfinite(duration) & (duration > 0)
            )
            for index in np.flatnonzero(keep):
                for target_id, target in ((1, target1), (2, target2)):
                    records.append({
                        "animal": prepared["animal"],
                        "date": prepared["date"],
                        "block": int(prepared["block"]),
                        "session_id": (
                            f"{prepared['animal']}_{prepared['date']}_"
                            f"b{int(prepared['block']):02d}"
                        ),
                        "trial": trial,
                        "step": (
                            int(step[index]) if np.isfinite(step[index]) else -1
                        ),
                        "target_id": target_id,
                        "gaze_x_deg": float(gaze[index, 0]),
                        "gaze_y_deg": float(-gaze[index, 1]),
                        "target_x_deg": float(target[index, 0]),
                        "target_y_deg": float(-target[index, 1]),
                        "sample_weight_s": float(duration[index] / 2.0),
                        "background_noise": float(data["background"][row]),
                        "target_visibility": float(data["visibility"][row]),
                    })
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise ValueError(
            "No valid gaze samples are available for tracking-independent mapping"
        )
    return result


def extract_nontracking_gaze_samples(
    loaded,
    *,
    state_estimate="smoothed",
    min_state_probability=0.5,
    trial_from=None,
    trial_to=None,
):
    """Create gaze/both-target samples confidently assigned to SM3 state N."""
    sessions = loaded.get("sessions", loaded) if isinstance(loaded, Mapping) else loaded
    records = []
    saw_three_state_model = False
    for prepared in sessions:
        data = prepared["data"]
        state, confidence, is_three_state = sm_prediction_data.state_arrays(
            prepared, state_estimate
        )
        saw_three_state_model |= bool(is_three_state)
        if not is_three_state:
            continue
        for row, trial in enumerate(data["trial_idx"]):
            trial = int(trial)
            if trial_from is not None and trial < int(trial_from):
                continue
            if trial_to is not None and trial > int(trial_to):
                continue
            gaze = np.asarray(data["gaze"][row], float)
            target1 = np.asarray(data["x1"][row], float)
            target2 = np.asarray(data["x2"][row], float)
            time = np.asarray(data["t_rel"][row], float)
            step = np.asarray(data["step"][row], float)
            trial_state = np.asarray(state[row], float)
            trial_confidence = np.asarray(confidence[row], float)
            duration = _sample_durations(time)
            keep = (
                np.asarray(data["mask"][row], bool)
                & np.all(np.isfinite(gaze), axis=1)
                & np.all(np.isfinite(target1), axis=1)
                & np.all(np.isfinite(target2), axis=1)
                & np.isfinite(time)
                & np.isfinite(trial_confidence)
                & (trial_confidence >= float(min_state_probability))
                & (trial_state == 3)
                & np.isfinite(duration) & (duration > 0)
            )
            for index in np.flatnonzero(keep):
                for target_id, target in ((1, target1), (2, target2)):
                    records.append({
                        "animal": prepared["animal"],
                        "date": prepared["date"],
                        "block": int(prepared["block"]),
                        "session_id": (
                            f"{prepared['animal']}_{prepared['date']}_"
                            f"b{int(prepared['block']):02d}"
                        ),
                        "trial": trial,
                        "step": (
                            int(step[index]) if np.isfinite(step[index]) else -1
                        ),
                        "target_id": target_id,
                        "state_probability": float(trial_confidence[index]),
                        "gaze_x_deg": float(gaze[index, 0]),
                        "gaze_y_deg": float(-gaze[index, 1]),
                        "target_x_deg": float(target[index, 0]),
                        "target_y_deg": float(-target[index, 1]),
                        "sample_weight_s": float(duration[index] / 2.0),
                        "background_noise": float(data["background"][row]),
                        "target_visibility": float(data["visibility"][row]),
                    })
    result = pd.DataFrame.from_records(records)
    if not saw_three_state_model:
        raise ValueError(
            "Nontracking maps require SM3 probabilities with a nontracking state"
        )
    if result.empty:
        raise ValueError(
            "No nontracking samples passed the confidence and validity filters"
        )
    return result


def target_position_weights(
    samples,
    *,
    standardize=True,
    position_bin_size_deg=2.0,
    min_cell_exposure_s=1.0,
):
    """Attach analysis weights, optionally equalizing target-position cells."""
    frame = samples.copy()
    base = frame["sample_weight_s"].to_numpy(float)
    finite = np.isfinite(base) & (base > 0)
    if standardize:
        size = float(position_bin_size_deg)
        if not np.isfinite(size) or size <= 0:
            raise ValueError("position_bin_size_deg must be positive")
        frame["target_cell_x"] = np.floor(frame["target_x_deg"] / size).astype(int)
        frame["target_cell_y"] = np.floor(frame["target_y_deg"] / size).astype(int)
        group = ["target_cell_x", "target_cell_y"]
        exposure = frame.groupby(group, sort=False)["sample_weight_s"].transform("sum")
        finite &= np.isfinite(exposure) & (exposure >= float(min_cell_exposure_s))
        frame = frame.loc[finite].copy()
        exposure = exposure.loc[finite].to_numpy(float)
        frame["analysis_weight"] = (
            frame["sample_weight_s"].to_numpy(float) / exposure
        )
    else:
        frame = frame.loc[finite].copy()
        frame["target_cell_x"] = 0
        frame["target_cell_y"] = 0
        frame["analysis_weight"] = frame["sample_weight_s"].to_numpy(float)
    total = float(frame["analysis_weight"].sum())
    if frame.empty or not np.isfinite(total) or total <= 0:
        raise ValueError("No target-position cells have enough exposure")
    frame["analysis_weight"] /= total
    return frame


def compute_spatial_bias_map(
    samples,
    *,
    standardize=True,
    position_bin_size_deg=2.0,
    min_cell_exposure_s=1.0,
    error_limit_deg=6.0,
    bin_size_deg=0.25,
    smooth_sigma_deg=0.5,
):
    """Estimate a smoothed 2-D target-relative gaze probability density."""
    limit, bin_size = float(error_limit_deg), float(bin_size_deg)
    sigma = float(smooth_sigma_deg)
    if limit <= 0 or bin_size <= 0 or sigma < 0:
        raise ValueError("map limits/bin size must be positive and sigma nonnegative")
    weighted = target_position_weights(
        samples,
        standardize=standardize,
        position_bin_size_deg=position_bin_size_deg,
        min_cell_exposure_s=min_cell_exposure_s,
    )
    edges = np.arange(-limit, limit + bin_size * 0.5, bin_size)
    if edges[-1] < limit:
        edges = np.r_[edges, limit]
    counts, x_edges, y_edges = np.histogram2d(
        weighted["error_x_deg"], weighted["error_y_deg"],
        bins=(edges, edges), weights=weighted["analysis_weight"],
    )
    smooth = gaussian_filter(
        counts, sigma=sigma / bin_size, mode="constant", cval=0.0
    ) if sigma > 0 else counts.copy()
    mass = float(smooth.sum())
    density = smooth / (mass * bin_size ** 2) if mass > 0 else smooth
    weights = weighted["analysis_weight"].to_numpy(float)
    x = weighted["error_x_deg"].to_numpy(float)
    y = weighted["error_y_deg"].to_numpy(float)
    mean_x, mean_y = np.average(x, weights=weights), np.average(y, weights=weights)
    return {
        "density": density,
        "counts": counts,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "x_centers": (x_edges[:-1] + x_edges[1:]) / 2,
        "y_centers": (y_edges[:-1] + y_edges[1:]) / 2,
        "mean_x_deg": float(mean_x),
        "mean_y_deg": float(mean_y),
        "magnitude_deg": float(np.hypot(mean_x, mean_y)),
        "direction_deg": float(np.degrees(np.arctan2(mean_y, mean_x))),
        "n_samples": int(len(weighted)),
        "n_target_cells": int(weighted[["target_cell_x", "target_cell_y"]].drop_duplicates().shape[0]),
        "map_weight_fraction": float(counts.sum()),
        "weighted_samples": weighted,
        "standardized": bool(standardize),
    }


def compute_controlled_gaze_heatmap(
    samples,
    *,
    bounds_deg=None,
    bin_size_deg=0.25,
    smooth_sigma_deg=0.5,
    target_pseudocount=1e-6,
):
    """Compute the gazeHeat-style log2(gaze/target) spatial map.

    Gaze and the HMM-selected tracked target are binned in absolute screen
    coordinates, smoothed, and separately normalized as PDFs.  The displayed
    variable matches the default in gazeHeat.m.  No bias vector or other
    directional-bias statistic is calculated.
    """
    bin_size = float(bin_size_deg)
    sigma = float(smooth_sigma_deg)
    pseudocount = float(target_pseudocount)
    if bin_size <= 0 or sigma < 0 or pseudocount < 0:
        raise ValueError(
            "bin size must be positive; sigma and pseudocount must be nonnegative"
        )
    columns = [
        "gaze_x_deg", "gaze_y_deg", "target_x_deg", "target_y_deg",
        "sample_weight_s",
    ]
    frame = samples.loc[:, columns].replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame.loc[frame["sample_weight_s"] > 0].copy()
    if frame.empty:
        raise ValueError("No finite gaze/target samples are available for the map")
    if bounds_deg is None:
        x_values = np.r_[frame["gaze_x_deg"], frame["target_x_deg"]]
        y_values = np.r_[frame["gaze_y_deg"], frame["target_y_deg"]]
        bounds_deg = (
            np.floor(x_values.min() / bin_size) * bin_size,
            np.ceil(x_values.max() / bin_size) * bin_size,
            np.floor(y_values.min() / bin_size) * bin_size,
            np.ceil(y_values.max() / bin_size) * bin_size,
        )
    x_min, x_max, y_min, y_max = map(float, bounds_deg)
    if not (x_max > x_min and y_max > y_min):
        raise ValueError("bounds_deg must be (x_min, x_max, y_min, y_max)")
    x_edges = np.arange(x_min, x_max + bin_size * 0.5, bin_size)
    y_edges = np.arange(y_min, y_max + bin_size * 0.5, bin_size)
    if x_edges[-1] < x_max:
        x_edges = np.r_[x_edges, x_max]
    if y_edges[-1] < y_max:
        y_edges = np.r_[y_edges, y_max]
    weights = frame["sample_weight_s"].to_numpy(float)
    counts, _, _ = np.histogram2d(
        frame["gaze_x_deg"], frame["gaze_y_deg"],
        bins=(x_edges, y_edges), weights=weights,
    )
    target_counts, _, _ = np.histogram2d(
        frame["target_x_deg"], frame["target_y_deg"],
        bins=(x_edges, y_edges), weights=weights,
    )
    smooth_counts = gaussian_filter(
        counts, sigma=sigma / bin_size, mode="constant", cval=0.0
    ) if sigma > 0 else counts.copy()
    smooth_target_counts = gaussian_filter(
        target_counts, sigma=sigma / bin_size, mode="constant", cval=0.0
    ) if sigma > 0 else target_counts.copy()
    bin_area = bin_size ** 2
    gaze_density = smooth_counts / (smooth_counts.sum() * bin_area)
    target_density = (
        smooth_target_counts / (smooth_target_counts.sum() * bin_area)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.log2(
            (gaze_density + pseudocount) / (target_density + pseudocount)
        )
    return {
        "density": density,
        "counts": counts,
        "targetCounts": target_counts,
        "smoothCounts": smooth_counts,
        "smoothTargetCounts": smooth_target_counts,
        "gazeDensity": gaze_density,
        "targetDensity": target_density,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "xEdgesDeg": x_edges,
        "yEdgesDeg": y_edges,
        "colorbarLabel": "log2(gaze density / tracked-target density)",
        "targetNormalize": "logRatio",
        "targetPseudocount": pseudocount,
        "n_samples": int(len(frame)),
    }


def _bias_vector(samples, options):
    weighted = target_position_weights(samples, **options)
    weight = weighted["analysis_weight"].to_numpy(float)
    return np.array([
        np.average(weighted["error_x_deg"], weights=weight),
        np.average(weighted["error_y_deg"], weights=weight),
    ])


def estimate_spatial_bias(
    samples,
    *,
    standardize=True,
    position_bin_size_deg=2.0,
    min_cell_exposure_s=1.0,
    n_bootstrap=2000,
    confidence=0.95,
    random_state=2026,
):
    """Estimate per-animal bias vectors with clustered bootstrap intervals."""
    options = {
        "standardize": bool(standardize),
        "position_bin_size_deg": float(position_bin_size_deg),
        "min_cell_exposure_s": float(min_cell_exposure_s),
    }
    rng = np.random.default_rng(random_state)
    output = []
    for animal, frame in samples.groupby("animal", sort=False):
        point = _bias_vector(frame, options)
        dates = frame["date"].astype(str).unique()
        if len(dates) > 1:
            unit_column, units = "date", dates
        else:
            unit_column = "session_id"
            units = frame[unit_column].astype(str).unique()
        draws = []
        if len(units) > 1 and int(n_bootstrap) > 0:
            groups = {str(unit): group for unit, group in frame.groupby(unit_column)}
            for _ in range(int(n_bootstrap)):
                sampled = rng.choice(units, size=len(units), replace=True)
                bootstrap = pd.concat(
                    [groups[str(unit)] for unit in sampled], ignore_index=True
                )
                try:
                    draws.append(_bias_vector(bootstrap, options))
                except ValueError:
                    continue
        draws = np.asarray(draws, dtype=float)
        alpha = (1.0 - float(confidence)) / 2.0
        if draws.ndim == 2 and len(draws):
            low = np.quantile(draws, alpha, axis=0)
            high = np.quantile(draws, 1.0 - alpha, axis=0)
        else:
            low = high = np.full(2, np.nan)
        weighted = target_position_weights(frame, **options)
        output.append({
            "animal": animal,
            "bias_x_deg": point[0], "bias_x_ci_low": low[0],
            "bias_x_ci_high": high[0], "bias_y_deg": point[1],
            "bias_y_ci_low": low[1], "bias_y_ci_high": high[1],
            "bias_magnitude_deg": float(np.hypot(*point)),
            "bias_direction_deg": float(np.degrees(np.arctan2(point[1], point[0]))),
            "n_samples": int(len(weighted)),
            "exposure_min": float(weighted["sample_weight_s"].sum() / 60.0),
            "n_days": int(frame["date"].nunique()),
            "n_sessions": int(frame["session_id"].nunique()),
            "n_target_cells": int(weighted[["target_cell_x", "target_cell_y"]].drop_duplicates().shape[0]),
            "bootstrap_unit": unit_column if len(units) > 1 else "none",
            "n_bootstrap_valid": int(len(draws)) if draws.ndim == 2 else 0,
        })
    return pd.DataFrame.from_records(output).set_index("animal")


def plot_spatial_bias_maps(samples, *, animals=None, standardize=True, **map_options):
    """Plot one target-centered heat map per animal on a common color scale."""
    import matplotlib.pyplot as plt

    animals = list(samples["animal"].unique()) if animals is None else list(animals)
    results = {
        animal: compute_spatial_bias_map(
            samples.loc[samples["animal"] == animal],
            standardize=standardize,
            **map_options,
        )
        for animal in animals
    }
    positive = np.concatenate([
        result["density"][result["density"] > 0] for result in results.values()
    ])
    vmax = float(np.quantile(positive, 0.995)) if positive.size else None
    figure, axes = plt.subplots(
        1, len(animals), figsize=(5.1 * len(animals), 4.5),
        constrained_layout=True, squeeze=False,
    )
    image = None
    for axis, animal in zip(axes[0], animals):
        result = results[animal]
        image = axis.imshow(
            result["density"].T,
            origin="lower",
            extent=[result["x_edges"][0], result["x_edges"][-1],
                    result["y_edges"][0], result["y_edges"][-1]],
            cmap="magma", vmin=0, vmax=vmax, aspect="equal",
            interpolation="nearest",
        )
        axis.axhline(0, color="white", lw=0.7, alpha=0.7)
        axis.axvline(0, color="white", lw=0.7, alpha=0.7)
        axis.plot(0, 0, marker="+", color="cyan", ms=10, mew=1.8)
        axis.annotate(
            "", xy=(result["mean_x_deg"], result["mean_y_deg"]), xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "cyan", "lw": 2.0},
        )
        axis.set(
            xlabel="gaze x - tracked target x (deg)",
            ylabel="gaze y - tracked target y (deg; up positive)",
            title=(
                f"{animal}: {'target-position standardized' if standardize else 'pooled'}\n"
                f"bias=({result['mean_x_deg']:.2f}, {result['mean_y_deg']:.2f}) deg"
            ),
        )
    if image is not None:
        colorbar = figure.colorbar(image, ax=list(axes[0]), shrink=0.88)
        colorbar.set_label("smoothed gaze-error probability density (1/deg²)")
    return figure, axes[0], results


def plot_controlled_gaze_heatmaps(
    samples, *, independent_samples=None, nontracking_samples=None,
    animals=None, **map_options,
):
    """Plot tracked and optional tracking-independent gazeHeat-style maps."""
    import matplotlib.pyplot as plt

    animals = list(samples["animal"].unique()) if animals is None else list(animals)
    percentile = float(map_options.pop("color_limit_prctile", 99.0))
    row_specs = []
    if independent_samples is not None:
        row_specs.append((
            "tracking_independent",
            independent_samples,
            "valid gaze / both-target occupancy (tracking-independent)",
        ))
    row_specs.append((
        "hmm_tracked",
        samples,
        "valid gaze / HMM-selected target occupancy",
    ))
    if nontracking_samples is not None:
        row_specs.append((
            "hmm_nontracking",
            nontracking_samples,
            "SM3 nontracking gaze / both-target occupancy",
        ))
    if "bounds_deg" not in map_options or map_options["bounds_deg"] is None:
        bin_size = float(map_options.get("bin_size_deg", 0.25))
        all_frames = [frame for _, frame, _ in row_specs]
        x_values = np.concatenate([
            np.r_[frame["gaze_x_deg"], frame["target_x_deg"]]
            for frame in all_frames
        ])
        y_values = np.concatenate([
            np.r_[frame["gaze_y_deg"], frame["target_y_deg"]]
            for frame in all_frames
        ])
        map_options["bounds_deg"] = (
            np.floor(np.nanmin(x_values) / bin_size) * bin_size,
            np.ceil(np.nanmax(x_values) / bin_size) * bin_size,
            np.floor(np.nanmin(y_values) / bin_size) * bin_size,
            np.ceil(np.nanmax(y_values) / bin_size) * bin_size,
        )
    results = {
        key: {
            animal: compute_controlled_gaze_heatmap(
                frame.loc[frame["animal"] == animal], **map_options
            )
            for animal in animals
        }
        for key, frame, _ in row_specs
    }
    finite = np.concatenate([
        result["density"][np.isfinite(result["density"])]
        for row_results in results.values() for result in row_results.values()
    ])
    vmax = float(np.percentile(np.abs(finite), percentile)) if finite.size else None
    if vmax is not None and vmax <= 0:
        vmax = None
    figure, axes = plt.subplots(
        len(row_specs), len(animals),
        figsize=(5.1 * len(animals), 4.5 * len(row_specs)),
        constrained_layout=True, squeeze=False,
    )
    image = None
    for row, (key, _, label) in enumerate(row_specs):
        for column, animal in enumerate(animals):
            axis = axes[row, column]
            result = results[key][animal]
            image = axis.imshow(
                result["density"].T,
                origin="lower",
                extent=[result["x_edges"][0], result["x_edges"][-1],
                        result["y_edges"][0], result["y_edges"][-1]],
                cmap="RdBu_r", vmin=None if vmax is None else -vmax, vmax=vmax,
                aspect="equal", interpolation="nearest",
            )
            axis.axhline(0, color="black", lw=0.6, alpha=0.45)
            axis.axvline(0, color="black", lw=0.6, alpha=0.45)
            axis.set(
                xlabel="x position (deg)",
                ylabel="y position (deg; up positive)",
                title=f"{animal}: {label}",
            )
    if image is not None:
        colorbar = figure.colorbar(image, ax=list(axes[0]), shrink=0.88)
        colorbar.set_label(
            "log2(gaze density / tracked-target density)"
        )
    return figure, axes, results


def plot_target_position_coverage(
    samples, *, control_samples=None, animals=None, bin_size_deg=1.0,
):
    """Plot tracked-target exposure, optionally beside all-target control exposure."""
    import matplotlib.pyplot as plt

    animals = list(samples["animal"].unique()) if animals is None else list(animals)
    row_specs = []
    if control_samples is not None:
        row_specs.append((
            control_samples,
            "all generated targets (tracking-independent)",
        ))
    row_specs.append((samples, "HMM-selected tracked target"))
    n_rows = len(row_specs)
    figure, axes = plt.subplots(
        n_rows, len(animals),
        figsize=(5.0 * len(animals), 4.1 * n_rows),
        constrained_layout=True, squeeze=False,
    )
    for column, animal in enumerate(animals):
        animal_frames = [
            frame.loc[frame["animal"] == animal] for frame, _ in row_specs
        ]
        nonempty = [frame for frame in animal_frames if not frame.empty]
        if not nonempty:
            raise ValueError(f"No target-coverage samples are available for {animal}")
        x_all = np.concatenate([
            frame["target_x_deg"].to_numpy(float) for frame in nonempty
        ])
        y_all = np.concatenate([
            frame["target_y_deg"].to_numpy(float) for frame in nonempty
        ])
        lower = np.floor(min(x_all.min(), y_all.min()) / bin_size_deg) * bin_size_deg
        upper = np.ceil(max(x_all.max(), y_all.max()) / bin_size_deg) * bin_size_deg
        edges = np.arange(lower, upper + bin_size_deg, bin_size_deg)
        for row, ((_, label), frame) in enumerate(zip(row_specs, animal_frames)):
            axis = axes[row, column]
            x = frame["target_x_deg"].to_numpy(float)
            y = frame["target_y_deg"].to_numpy(float)
            hist, x_edges, y_edges = np.histogram2d(
                x, y, bins=(edges, edges), weights=frame["sample_weight_s"]
            )
            image = axis.imshow(
                hist.T / 60.0, origin="lower",
                extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
                cmap="viridis", aspect="equal", interpolation="nearest",
            )
            axis.axhline(0, color="white", lw=0.6, alpha=0.6)
            axis.axvline(0, color="white", lw=0.6, alpha=0.6)
            axis.set(
                xlabel="target x (deg)",
                ylabel="target y (deg; up positive)",
                title=f"{animal}: {label}",
            )
            figure.colorbar(image, ax=axis, label="minutes")
    return figure, axes

