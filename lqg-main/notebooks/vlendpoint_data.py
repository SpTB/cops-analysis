"""Causal, model-independent saccade endpoints and a neutral motor baseline.

This module does not import a learner, inspect reward locations, or infer a
landing target.  It deliberately separates gaze-only event detection from
pre-event predictor construction. Native REMoDNaV is the default detector;
supply high-resolution events from that shared classifier. The historical
step-sampled pilot is available only through explicit ``detector='legacy'``.

Coordinates remain in the source coordinate frame: pixel coordinates are
divided by pixels per degree, without silently subtracting the screen center.
Belief grids used downstream must use this same frame.  No missing gaze is
interpolated.  ``model_mask`` is not used: it can depend on a fitted model.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import ndtr


DEFAULT_FEATURES = (
    "target_left", "target_right", "screen_center", "previous_movement",
)


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def resolve_pixels_per_degree(session, explicit=None):
    """Resolve an explicit/session calibration or the exported SD unit ratio.

    The physical reward SD is used *only as a unit calibration*, never as a
    validity mask, reward-position predictor or endpoint selection criterion.
    A nonconstant exported px/deg ratio is rejected rather than averaged away.
    Pure-degree data need no pixel calibration and may return ``None``.
    """
    steps = session["steps"]
    calibration = explicit if explicit is not None else session.get("px_per_degree")
    ratios = np.empty(0)
    if {"reward_sigma_px", "reward_sigma_deg"}.issubset(steps):
        px = steps["reward_sigma_px"].to_numpy(float)
        deg = steps["reward_sigma_deg"].to_numpy(float)
        good = np.isfinite(px) & np.isfinite(deg) & (px > 0) & (deg > 0)
        ratios = px[good]/deg[good]
    if ratios.size:
        ratio = float(np.median(ratios))
        if not np.allclose(ratios, ratio, rtol=1e-3, atol=1e-6):
            raise ValueError("Exported pixel/degree calibrations are inconsistent")
        if calibration is None:
            calibration = ratio
        elif not np.isclose(float(calibration), ratio, rtol=1e-3, atol=1e-6):
            raise ValueError("Explicit pixels_per_degree conflicts with the export")
    return None if calibration is None else _positive(calibration, "pixels_per_degree")


def resolve_filtered_probabilities(session, *, columns=None, source=None):
    """Return causal state probabilities, or ``None`` for a neutral baseline.

    Explicit ``columns`` require ``source='filtered'``.  Otherwise names
    ``filtered_pTLeft/filtered_pTRight/filtered_pNonTracking`` or
    ``filtered_p_left/filtered_p_right/filtered_p_nontracking`` are recognized.
    Generic ``choice_p_*`` columns are accepted only when session metadata says
    ``predictor_state_estimate='filtered'`` (or its old ``state_estimate`` alias).
    Unknown/smoothed generic columns are never silently reused.  When no causal
    source exists, both targets remain in an unweighted state-independent
    baseline; events are not selected by probability confidence.
    """
    steps = session["steps"]
    if columns is not None:
        if str(source).strip().lower() != "filtered":
            raise ValueError("Explicit probability columns require source='filtered'")
        columns = tuple(columns)
        if len(columns) != 3 or not set(columns).issubset(steps):
            raise ValueError("Supply three existing filtered probability columns")
        provenance = "explicit-filtered"
    else:
        known = (
            ("filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking"),
            ("filtered_p_left", "filtered_p_right", "filtered_p_nontracking"),
        )
        columns = next((names for names in known if set(names).issubset(steps)), None)
        provenance = "named-filtered"
        if columns is None:
            declared = str(session.get("predictor_state_estimate", session.get("state_estimate", ""))).lower()
            choice = ("choice_p_left", "choice_p_right", "choice_p_nontracking")
            if declared == "filtered" and set(choice).issubset(steps):
                columns, provenance = choice, "session-declared-filtered"
        if columns is None:
            return None, {"source": "unavailable-state-independent", "columns": ()}
    values = steps.loc[:, list(columns)].to_numpy(dtype=float, copy=True)
    finite = np.all(np.isfinite(values), axis=1)
    if np.any(values[finite] < 0) or np.any(values[finite] > 1):
        raise ValueError("Filtered probabilities must be in [0,1]")
    if np.any(~np.isclose(values[finite].sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Filtered three-state probabilities must sum to one")
    # Retain partial missingness as unavailable; do not infer a state from it.
    values[~finite] = np.nan
    return values, {"source": provenance, "columns": tuple(columns)}


def _xy(table, prefix, pixels_per_degree):
    degree_names = [f"{prefix}_x_deg", f"{prefix}_y_deg"]
    if set(degree_names).issubset(table):
        return table.loc[:, degree_names].to_numpy(float)
    pixel_names = [f"{prefix}_x_px", f"{prefix}_y_px"]
    if set(pixel_names).issubset(table):
        if pixels_per_degree is None:
            raise ValueError("Pixel data require an explicit or exported pixels_per_degree calibration")
        return table.loc[:, pixel_names].to_numpy(float)/pixels_per_degree
    raise ValueError(f"Missing {prefix} x/y coordinates in deg or px")


def _screen_center(session, explicit, pixels_per_degree):
    center = explicit if explicit is not None else session.get("screen_center_deg")
    if center is not None:
        center = np.asarray(center, float)
        if center.shape != (2,) or not np.all(np.isfinite(center)):
            raise ValueError("screen_center_deg must be a finite x/y pair")
        return center
    rect = session.get("screen_rect_px")
    if rect is None:
        rect = _field(_field(session.get("ex"), "setup"), "screenRect")
    if rect is None or pixels_per_degree is None:
        raise ValueError("Provide screen_center_deg, or screenRect and pixels_per_degree")
    rect = np.asarray(rect, float).reshape(-1)
    if len(rect) != 4 or not np.all(np.isfinite(rect)):
        raise ValueError("screenRect must contain four finite pixel coordinates")
    return np.array([(rect[0]+rect[2])/2, (rect[1]+rect[3])/2])/pixels_per_degree


def _trial_groups(steps, time_column):
    if "trial" not in steps or time_column not in steps:
        raise ValueError(f"steps needs trial and {time_column}")
    temporary = pd.DataFrame({
        "trial": steps["trial"].to_numpy(),
        "time": pd.to_numeric(steps[time_column], errors="coerce").to_numpy(),
        "row": np.arange(len(steps)),
    })
    output = {}
    for trial, group in temporary.groupby("trial", sort=False):
        # Unknown timestamps cannot be placed between valid samples without
        # making an implicit interpolation assumption. Entirely timestamp-free
        # trials have no events; partially missing clocks require an audit.
        finite_clock = np.isfinite(group["time"].to_numpy(float))
        if not np.any(finite_clock):
            output[trial] = (np.empty(0), np.empty(0, int))
            continue
        if not np.all(finite_clock):
            raise ValueError(f"Trial {trial!r} has partially missing sample timestamps; resolve the clock before endpoint extraction")
        group = group.sort_values("time", kind="stable")
        times, rows = group["time"].to_numpy(float), group["row"].to_numpy(int)
        finite = np.isfinite(times)
        times, rows = times[finite], rows[finite]
        if len(times) and np.any(np.diff(times) <= 0):
            raise ValueError(f"Trial {trial!r} has duplicate/nonincreasing sample times")
        output[trial] = (times, rows)
    return output


def build_event_alignment(
    steps, events, *, time_column="gaze_t_rel_sec", half_width_ms=25.0,
    gaussian_sd_ms=12.5, max_gap_sec=0.075,
):
    """Map event planning windows to causal, piecewise-constant source rows.

    Returns one dict per event: ``indices`` (original ``steps.iloc`` positions),
    normalized Gaussian interval ``weights``, ``valid`` and ``reason``. Source
    timestamps must be strictly before saccade onset. No interpolation bridges
    missing rows/gaps. Gaussian support is onset minus fitted latency +/-25 ms
    by default, with SD12.5 ms. Full window coverage is required; truncated
    beginning-of-trial windows are not silently renormalized into another lag.

    The helper uses no reward, gaze endpoint, learner map or tracking label.
    Its row/weight objects can be reused unchanged for every learner candidate.
    """
    width = _positive(half_width_ms, "half_width_ms")/1000
    sigma = _positive(gaussian_sd_ms, "gaussian_sd_ms")/1000
    gap = _positive(max_gap_sec, "max_gap_sec")
    groups = _trial_groups(steps, time_column)
    required = {"trial", "onset_sec", "latency_ms"}
    if not required.issubset(events):
        raise ValueError(f"events needs {sorted(required)}")
    output = []
    for row in events.itertuples(index=False):
        onset, latency = float(row.onset_sec), float(row.latency_ms)/1000
        center = onset-latency
        lo, hi = center-width, min(center+width, np.nextafter(onset, -np.inf))
        item = {"indices": np.empty(0, int), "weights": np.empty(0),
                "valid": False, "reason": "missing-trial", "planning_time_sec": center,
                "window_start_sec": lo, "window_end_sec": hi}
        output.append(item)
        if row.trial not in groups:
            continue
        times, original = groups[row.trial]
        if not np.isfinite(onset+latency) or latency <= width or hi <= lo:
            item["reason"] = "invalid-latency-window"
            continue
        # Each observed source row represents [time_i,time_{i+1}), without
        # borrowing any information from the next row's target/map value.
        first = int(np.searchsorted(times, lo, side="right")-1)
        last = int(np.searchsorted(times, hi, side="left"))
        if first < 0 or last >= len(times) or last <= first:
            item["reason"] = "window-not-covered"
            continue
        selected = np.arange(first, last)
        support_start = np.maximum(times[selected], lo)
        support_stop = np.minimum(times[selected+1], hi)
        if np.any(times[selected+1]-times[selected] > gap) or np.any(times[selected] >= onset):
            item["reason"] = "window-gap"
            continue
        weights = ndtr((support_stop-center)/sigma)-ndtr((support_start-center)/sigma)
        positive = weights > 0
        if not np.any(positive):
            item["reason"] = "zero-window-mass"
            continue
        item.update(indices=original[selected[positive]], weights=weights[positive]/weights[positive].sum(),
                    valid=True, reason="ok")
    return output


def _pilot_candidates(steps, groups, gaze, valid, speed, amplitude, duration, gap):
    candidates = []
    for trial, (time, rows) in groups.items():
        if len(rows) < 3:
            continue
        dt = np.diff(time)
        good = valid[rows[:-1]] & valid[rows[1:]] & (dt > 0) & (dt <= gap)
        displacement = np.diff(gaze[rows], axis=0)
        velocity = np.linalg.norm(displacement, axis=1)/dt
        high = good & np.isfinite(velocity) & (velocity >= speed)
        boundaries = np.diff(np.r_[False, high, False].astype(int))
        for first, stop in zip(np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)):
            start, end = first, stop
            interval = time[end]-time[start]
            delta = gaze[rows[end]]-gaze[rows[start]]
            magnitude = float(np.linalg.norm(delta))
            if 0 < interval <= duration and magnitude >= amplitude:
                candidates.append({
                    "trial": trial, "onset_sec": float(time[start]), "offset_sec": float(time[end]),
                    "start_x_deg": gaze[rows[start], 0], "start_y_deg": gaze[rows[start], 1],
                    "endpoint_x_deg": gaze[rows[end], 0], "endpoint_y_deg": gaze[rows[end], 1],
                    "start_source_row": int(rows[start]), "end_source_row": int(rows[end]),
                    "source": "step-sampled-pilot", "gaze_complete": True,
                })
    return candidates


def build_endpoint_events(
    session, *, raw_events=None, pixels_per_degree=None, screen_center_deg=None,
    detector="remodnav", remodnav_settings=None,
    screen_bounds_deg=None,
    probability_columns=None, probability_source=None,
    sensorimotor_latency_ms=None, time_column="gaze_t_rel_sec",
    latency_half_width_ms=25.0, latency_gaussian_sd_ms=12.5,
    speed_threshold_deg_per_sec=30.0, min_amplitude_deg=1.0,
    max_duration_sec=0.20, max_gap_sec=0.075,
):
    """Build candidate-independent observations and causal motor predictors.

    ``session`` follows ``vallearn.load_value_session``: ``steps`` is a table
    with trial, step, gaze_t_rel_sec, gaze/t_left/t_right x/y in px or deg, and
    sm3_sensorimotor_latency_ms. A scalar latency can explicitly override that
    column. Optional ``gaze_valid`` is honored; no HMM state/target/reward-based
    inclusion criterion is applied.

    If supplied, ``raw_events`` needs trial/onset_sec/offset_sec and
    start_x/y_deg + endpoint_x/y_deg (or corresponding _px pairs). It must also
    explicitly certify ``gaze_complete=True`` per event, because event endpoints
    alone cannot reveal an intervening high-resolution blink. False-certified
    events are discarded. Available coarse gaze is independently checked for
    gaps. Without raw_events, only explicit ``detector='legacy'`` may use the
    step-sampled pilot. The native REMoDNaV default never falls back to a
    detector on the modeling-step grid. Supplied events are not re-detected or
    presumed to originate from REMoDNaV; their caller metadata is retained.

    Event detection can use movement amplitude/duration as gaze-only detection
    criteria, but neither is used as a baseline regressor. Pre-event filtered
    state probabilities use the latest sample *strictly before* onset. Missing
    probabilities trigger state-independent target controls for that row, not
    a guessed/smoothed state or removal. Events include all tracking states.

    Returned DataFrame coordinates use visual degrees in the original frame.
    ``attrs`` records causal provenance, exclusions and reusable source-row
    latency quadrature. Endpoint observations are never used for predictors.
    """
    detector_name = str(detector).strip().lower().replace("_", "-")
    if detector_name not in {"remodnav", "legacy", "manual", "step-pilot"}:
        raise ValueError("detector must be 'remodnav' or explicit 'legacy'")
    if detector_name != "remodnav":
        detector_name = "legacy"
    if raw_events is None and detector_name == "remodnav":
        raise ValueError(
            "Native REMoDNaV is the default saccade detector. Supply high-resolution "
            "raw_events with gaze_complete=True; modeling-step gaze is not a native "
            "recording. Explicitly set detector='legacy' only for the historical "
            "step-sampled pilot."
        )
    if detector_name == "legacy" and remodnav_settings:
        raise ValueError("remodnav_settings are not used by detector='legacy'")
    external_metadata = dict(getattr(raw_events, "attrs", {})) if raw_events is not None else {}
    steps = session["steps"].copy()
    if not isinstance(steps, pd.DataFrame):
        raise TypeError("session['steps'] must be a DataFrame")
    gap = _positive(max_gap_sec, "max_gap_sec")
    duration_max = _positive(max_duration_sec, "max_duration_sec")
    speed = _positive(speed_threshold_deg_per_sec, "speed_threshold_deg_per_sec")
    if not np.isfinite(min_amplitude_deg) or min_amplitude_deg < 0:
        raise ValueError("min_amplitude_deg must be finite and nonnegative")
    ppd = resolve_pixels_per_degree(session, pixels_per_degree)
    center = _screen_center(session, screen_center_deg, ppd)
    gaze, left, right = (_xy(steps, name, ppd) for name in ("gaze", "t_left", "t_right"))
    probabilities, provenance = resolve_filtered_probabilities(
        session, columns=probability_columns, source=probability_source,
    )
    valid = np.all(np.isfinite(gaze), axis=1)
    if "gaze_valid" in steps:
        valid &= steps["gaze_valid"].fillna(False).to_numpy(bool)
    bounds = None
    if screen_bounds_deg is not None:
        bounds = np.asarray(screen_bounds_deg, float).reshape(-1)
        if bounds.shape != (4,) or not np.all(np.isfinite(bounds)) or np.any(bounds[2:] <= bounds[:2]):
            raise ValueError("screen_bounds_deg must be finite [xmin,ymin,xmax,ymax]")
        valid &= np.all((gaze >= bounds[:2]) & (gaze <= bounds[2:]), axis=1)
    groups = _trial_groups(steps, time_column)
    if sensorimotor_latency_ms is None:
        if "sm3_sensorimotor_latency_ms" not in steps:
            raise ValueError("SM3 latency is required; provide sensorimotor_latency_ms explicitly")
        latency = steps["sm3_sensorimotor_latency_ms"].to_numpy(float)
        latency_source = "sm3-pre-event"
    else:
        latency = np.full(len(steps), _positive(sensorimotor_latency_ms, "sensorimotor_latency_ms"))
        latency_source = "explicit-fixed"
    excluded = Counter()
    if raw_events is None:
        candidates = _pilot_candidates(steps, groups, gaze, valid, speed,
                                       float(min_amplitude_deg), duration_max, gap)
    else:
        raw_events = pd.DataFrame(raw_events).copy()
        if not {"trial", "onset_sec", "offset_sec", "gaze_complete"}.issubset(raw_events):
            raise ValueError("External events need trial,onset_sec,offset_sec,gaze_complete; endpoints alone cannot certify blink-free events")
        starts, ends = _xy(raw_events, "start", ppd), _xy(raw_events, "endpoint", ppd)
        candidates = []
        for number, record in enumerate(raw_events.to_dict("records")):
            if pd.isna(record["gaze_complete"]) or not bool(record["gaze_complete"]):
                excluded["external-incomplete-gaze"] += 1
                continue
            record.update(start_x_deg=starts[number, 0], start_y_deg=starts[number, 1],
                          endpoint_x_deg=ends[number, 0], endpoint_y_deg=ends[number, 1],
                          source="external-high-resolution")
            candidates.append(record)
    records = []
    for candidate in candidates:
        trial = candidate["trial"]
        if trial not in groups:
            excluded["missing-trial"] += 1
            continue
        times, rows = groups[trial]
        onset, offset = float(candidate["onset_sec"]), float(candidate["offset_sec"])
        start = np.array([candidate["start_x_deg"], candidate["start_y_deg"]], float)
        end = np.array([candidate["endpoint_x_deg"], candidate["endpoint_y_deg"]], float)
        if (not np.all(np.isfinite(np.r_[onset, offset, start, end]))
                or offset <= onset or offset-onset > duration_max):
            excluded["invalid-event"] += 1
            continue
        if bounds is not None and (np.any(start < bounds[:2]) or np.any(start > bounds[2:])
                                   or np.any(end < bounds[:2]) or np.any(end > bounds[2:])):
            excluded["outside-screen-bounds"] += 1
            continue
        # Bracketing rows are for missing-data checks, not endpoint interpolation.
        first = int(np.searchsorted(times, onset, side="right")-1)
        last = int(np.searchsorted(times, offset, side="left"))
        prior = int(np.searchsorted(times, onset, side="left")-1)
        if first < 0 or last >= len(times) or prior < 0:
            excluded["event-not-covered-or-no-prior"] += 1
            continue
        covered = rows[first:last+1]
        if (not np.all(valid[covered]) or not np.all(valid[rows[prior:prior+1]])
                or np.any(np.diff(times[first:last+1]) > gap)
                or onset-times[prior] > gap):
            excluded["missing-gaze-or-gap"] += 1
            continue
        prior_row = int(rows[prior])
        if not np.isfinite(latency[prior_row]) or latency[prior_row] <= 0:
            excluded["missing-latency"] += 1
            continue
        record = {key: candidate[key] for key in (
            "trial", "onset_sec", "offset_sec", "start_x_deg", "start_y_deg",
            "endpoint_x_deg", "endpoint_y_deg", "source",
        )}
        record.update(
            session_id=str(session.get("session_id", f"{session.get('animal', '')}_{session.get('date', '')}_{session.get('session', 1)}")),
            duration_sec=offset-onset, amplitude_deg=float(np.linalg.norm(end-start)),
            displacement_x_deg=end[0]-start[0], displacement_y_deg=end[1]-start[1],
            start_source_row=int(rows[first]), end_source_row=int(rows[last]),
            pre_source_row=prior_row, pre_probability_time_sec=float(times[prior]),
            latency_ms=float(latency[prior_row]),
            start_step=steps.iloc[rows[first]].get("step", first),
            end_step=steps.iloc[rows[last]].get("step", last),
            background_noise=steps.iloc[prior_row].get("background_noise", np.nan),
            target_visibility=steps.iloc[prior_row].get("target_visibility", np.nan),
            # This vector ends at known start gaze, never at the observed endpoint.
            previous_movement_x_deg=start[0]-gaze[prior_row, 0],
            previous_movement_y_deg=start[1]-gaze[prior_row, 1],
        )
        state = probabilities[prior_row] if probabilities is not None else np.full(3, np.nan)
        record.update(pre_p_left=state[0], pre_p_right=state[1], pre_p_nontracking=state[2])
        records.append(record)
    if not records:
        raise ValueError(f"No blink-free saccade events with pre-onset context: {dict(excluded)}")
    result = pd.DataFrame(records)
    alignments = build_event_alignment(steps, result, time_column=time_column,
                                      half_width_ms=latency_half_width_ms,
                                      gaussian_sd_ms=latency_gaussian_sd_ms, max_gap_sec=gap)
    accepted, accepted_alignments = [], []
    for row_number, alignment in enumerate(alignments):
        if not alignment["valid"]:
            excluded[alignment["reason"]] += 1
            continue
        source_rows, weights = alignment["indices"], alignment["weights"]
        # Missing target samples invalidate this event equally for all models.
        if not np.all(np.isfinite(left[source_rows])) or not np.all(np.isfinite(right[source_rows])):
            excluded["missing-pre-event-target"] += 1
            continue
        record = result.iloc[row_number].to_dict()
        record.update(planning_time_sec=alignment["planning_time_sec"],
                      latency_window_start_sec=alignment["window_start_sec"],
                      latency_window_end_sec=alignment["window_end_sec"],
                      latency_window_n_steps=len(source_rows))
        target_left, target_right = weights@left[source_rows], weights@right[source_rows]
        start = np.array([record["start_x_deg"], record["start_y_deg"]])
        state_available = np.all(np.isfinite([record["pre_p_left"], record["pre_p_right"], record["pre_p_nontracking"]]))
        gains = [record["pre_p_left"], record["pre_p_right"]] if state_available else [1., 1.]
        record["state_weighting_available"] = bool(state_available)
        for label, location, gain in zip(("left", "right"), (target_left, target_right), gains):
            record[f"target_{label}_x_deg"], record[f"target_{label}_y_deg"] = location
            vector = gain*(location-start)
            record[f"f_target_{label}_x"], record[f"f_target_{label}_y"] = vector
            sd_column = f"sensory_sd_T{'Left' if label == 'left' else 'Right'}_deg"
            sd = steps[sd_column].to_numpy(float)[source_rows] if sd_column in steps else np.full(len(weights), np.nan)
            # A variance mixture, not an average SD, for the same temporal window.
            record[f"sensory_sd_{label}_deg"] = float(np.sqrt(weights@(sd*sd))) if np.all(np.isfinite(sd)) else np.nan
        record["f_screen_center_x"], record["f_screen_center_y"] = center-start
        record["f_previous_movement_x"] = record["previous_movement_x_deg"]
        record["f_previous_movement_y"] = record["previous_movement_y_deg"]
        accepted.append(record)
        accepted_alignments.append(alignment)
    if not accepted:
        raise ValueError(f"No saccade events have covered causal planning windows: {dict(excluded)}")
    output = pd.DataFrame(accepted).sort_values(["session_id", "trial", "onset_sec"], kind="stable")
    order = output.index.to_numpy(int)
    output = output.reset_index(drop=True)
    output.insert(0, "event_id", np.arange(len(output), dtype=int))
    output.attrs.update(
        schema="causal-endpoint-events-v1", coordinate_frame="source coordinates divided by pixels_per_degree; no recentering",
        position_unit="deg", pixels_per_degree=ppd, screen_center_deg=center,
        screen_bounds_deg=bounds, n_invalid_gaze_samples=int((~valid).sum()),
        probability_provenance=provenance, latency_source=latency_source,
        latency_half_width_ms=float(latency_half_width_ms), latency_gaussian_sd_ms=float(latency_gaussian_sd_ms),
        event_source="step-sampled-pilot" if raw_events is None else "external-high-resolution",
        detector="legacy" if raw_events is None else "external",
        requested_detector=detector_name,
        external_detector_metadata={key: external_metadata[key] for key in
            ("detector", "detector_config", "detector_signature") if key in external_metadata},
        detector_sampling="modeling-step pilot" if raw_events is None else "caller-supplied high-resolution endpoints; not re-detected",
        gap_validation="source-step finite gaze + gaze_valid; external events additionally certify high-resolution completeness",
        excluded=dict(excluded), n_detected_candidates=len(candidates),
        step_alignment=[accepted_alignments[index] for index in order],
        baseline_features=DEFAULT_FEATURES, state_independent_fallback=True,
        forbidden_predictors=("amplitude_deg", "duration_sec", "endpoint_x_deg", "endpoint_y_deg", "landing_state", "reward_center"),
    )
    return output


def _design(events, feature_names):
    names = []
    for name in feature_names:
        for axis in ("x", "y"):
            plain, degrees = f"f_{name}_{axis}", f"f_{name}_{axis}_deg"
            names.append(plain if plain in events else degrees)
    if not set(names).issubset(events):
        raise ValueError("Missing pre-event feature columns: "+", ".join(sorted(set(names)-set(events))))
    # N x 2 coordinates x P isotropic vector gains.
    return events.loc[:, names].to_numpy(float).reshape(len(events), len(feature_names), 2).transpose(0, 2, 1)


def _fit_baseline_part(design, displacement, ridge, covariance_floor_deg, fit_intercept):
    x = design.reshape(-1, design.shape[-1])
    y = displacement.reshape(-1)
    n_vector_features = design.shape[-1]
    if fit_intercept:
        # Calibration bias is a fixed *2-D* vector, not one isotropic scalar.
        x = np.column_stack([x, np.tile(np.eye(2), (len(displacement), 1))])
    scale = np.sqrt(np.mean(x*x, axis=0))
    scale[scale < 1e-12] = 1.
    normalized = x/scale
    penalty = ridge*np.eye(x.shape[1])
    if fit_intercept:
        penalty[-2:, -2:] = 0.
    fitted = np.linalg.solve(normalized.T@normalized+penalty, normalized.T@y)/scale
    coefficients = fitted[:n_vector_features]
    intercept = fitted[n_vector_features:] if fit_intercept else np.zeros(2)
    residual = displacement-np.einsum("ncp,p->nc", design, coefficients)-intercept
    # Normal likelihood centered on the fitted prediction: do not subtract a
    # residual mean unless that mean is also added to the prediction.
    covariance = residual.T@residual/len(residual)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    covariance = (eigenvectors*np.maximum(eigenvalues, covariance_floor_deg**2))@eigenvectors.T
    return {"coefficients": coefficients, "covariance": covariance, "n_train": len(residual),
            "feature_scale": scale, "intercept_deg": intercept,
            "training_residual_mean": residual.mean(axis=0)}


def fit_endpoint_baseline(
    events, train_mask, *, ridge=1e-3, covariance_floor_deg=0.2,
    features=DEFAULT_FEATURES, by_condition=True, minimum_stratum_events=30,
    minimum_training_events=8, fit_intercept=True,
):
    """Fit target/screen/previous-vector gains and 2-D endpoint covariance.

    Only ``train_mask`` rows determine coefficients, feature scales, stratum
    selection and covariance. One shared scalar coefficient per vector applies
    to x/y. Target-left/right vectors (optionally weighted by explicitly causal
    pre-state probabilities), screen-center vector and previous movement are
    the default basis. No midpoint is added because it is redundant with two
    unweighted target vectors. Neither observed amplitude/duration nor a landing
    state is a regressor. A training-fitted two-coordinate intercept absorbs
    fixed calibration bias by default, so a reward map cannot obtain spurious
    credit for a constant eye-tracker offset. Shared ridge regularization handles correlated motor
    vectors; eigenvalue flooring prevents singular predictive densities.

    Optional per-background/visibility models use training data only. Unknown
    or too-small strata use the training-global model. This is a neutral
    baseline, not a learned reward pull; no belief map is consulted.
    """
    features = tuple(features)
    if not features or not set(features).issubset(DEFAULT_FEATURES):
        raise ValueError("features must be a subset of the approved pre-event vector basis")
    ridge = _positive(ridge, "ridge")
    floor = _positive(covariance_floor_deg, "covariance_floor_deg")
    mask = np.asarray(train_mask)
    if mask.shape != (len(events),) or mask.dtype != bool:
        raise ValueError("train_mask must be a boolean vector with one entry per event")
    design = _design(events, features)
    endpoint = events[["endpoint_x_deg", "endpoint_y_deg"]].to_numpy(float)
    start = events[["start_x_deg", "start_y_deg"]].to_numpy(float)
    finite = np.all(np.isfinite(design), axis=(1, 2)) & np.all(np.isfinite(endpoint-start), axis=1)
    selected = mask & finite
    if selected.sum() < max(int(minimum_training_events), len(features)+1):
        raise ValueError("Too few finite training events for the neutral endpoint baseline")
    global_fit = _fit_baseline_part(design[selected], (endpoint-start)[selected], ridge, floor, bool(fit_intercept))
    strata = {}
    condition_columns = ("background_noise", "target_visibility")
    if by_condition and set(condition_columns).issubset(events):
        training = events.loc[selected, list(condition_columns)]
        for key, group in training.groupby(list(condition_columns), dropna=True):
            if len(group) >= max(int(minimum_stratum_events), len(features)+1):
                # Convert labels to row positions; input event index need not be RangeIndex.
                part_mask = selected.copy()
                for name, value in zip(condition_columns, key):
                    part_mask &= events[name].to_numpy() == value
                strata[tuple(key)] = _fit_baseline_part(design[part_mask], (endpoint-start)[part_mask], ridge, floor, bool(fit_intercept))
    return {"schema": "neutral-endpoint-baseline-v1", "features": features,
            "global": global_fit, "strata": strata, "condition_columns": condition_columns,
            "ridge": ridge, "covariance_floor_deg": floor,
            "fit_intercept": bool(fit_intercept),
            "training_event_ids": events.loc[selected, "event_id"].to_numpy(copy=True) if "event_id" in events else np.flatnonzero(selected),
            "n_training_events": int(selected.sum()), "probability_provenance": events.attrs.get("probability_provenance"),
            "position_unit": "deg"}


def predict_endpoint_baseline(events, baseline):
    """Return ``(endpoint_means[N,2], covariance[N,2,2])`` without using endpoints.

    Invalid pre-event design rows receive NaN predictions; the same feature
    validity mask must be fixed before comparing learner candidates. Held-out
    endpoints, amplitudes, durations and post-event states are never read.
    """
    design = _design(events, baseline["features"])
    start = events[["start_x_deg", "start_y_deg"]].to_numpy(float)
    means = (start+np.einsum("ncp,p->nc", design, baseline["global"]["coefficients"])
             +baseline["global"].get("intercept_deg", np.zeros(2)))
    covariance = np.broadcast_to(baseline["global"]["covariance"], (len(events), 2, 2)).copy()
    columns = baseline["condition_columns"]
    if baseline["strata"] and set(columns).issubset(events):
        for key, fitted in baseline["strata"].items():
            selected = np.ones(len(events), bool)
            for name, value in zip(columns, key):
                selected &= events[name].to_numpy() == value
            means[selected] = (start[selected]+np.einsum("ncp,p->nc", design[selected], fitted["coefficients"])
                               +fitted.get("intercept_deg", np.zeros(2)))
            covariance[selected] = fitted["covariance"]
    valid = np.all(np.isfinite(design), axis=(1, 2)) & np.all(np.isfinite(start), axis=1)
    means[~valid], covariance[~valid] = np.nan, np.nan
    return means, covariance
