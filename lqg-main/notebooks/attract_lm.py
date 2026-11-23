"""Saccade-endpoint vector models for tracked target, other target, and reward."""

from __future__ import annotations

from pathlib import Path
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.special import gammaincc, gammaln, i0e, i1e, logsumexp
from joblib import Parallel, delayed
from tqdm.auto import tqdm
try:
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError:
    @contextmanager
    def threadpool_limits(*args,**kwargs):
        yield

import sessionio
import cops_eye
from animal_results import (
    map_animal_data,
    map_animals,
    normalize_animals,
    select_animal,
)
from sm_prediction_data import (
    find_state_predictions as find_attractor_predictions,
    prepare_state_data as prepare_attractor_data,
    prepare_state_day as prepare_attractor_day,
    resolve_date_range as _resolve_attractor_date_range,
    resolve_prepared_latency_ms as _resolve_prepared_latency_ms,
    state_arrays as _state_arrays,
)


def resolve_selected_animals(selection, available):
    """Resolve one, ``'both'``, or an ordered animal-name sequence."""
    available = tuple(available)
    if isinstance(selection, str) and selection.strip().lower() == "both":
        selected = available
    else:
        selected = normalize_animals(selection)
    missing = [animal for animal in selected if animal not in available]
    if missing:
        raise KeyError(
            "Unavailable animal selection: " + ", ".join(map(str, missing))
            + "; available: " + ", ".join(map(str, available))
        )
    return selected


def clean_figure_for_export(
    figure, axes, *, remove_titles=True, remove_legends=True,
):
    """Remove presentation-only titles and legends before vector export."""
    axes_array = np.asarray(axes, dtype=object).reshape(-1)
    if remove_titles:
        if getattr(figure, "_suptitle", None) is not None:
            figure._suptitle.remove()
            figure._suptitle = None
        for axis in axes_array:
            axis.set_title("")
    if remove_legends:
        for legend in list(figure.legends):
            legend.remove()
        for axis in axes_array:
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()
    return figure, axes


def detect_attractor_saccades(
    prepared,
    *,
    state_estimate="smoothed",
    sensorimotor_latency_ms=150.0,
    sensorimotor_latency_spread_ms=0.0,
    sensorimotor_latency_offset_ms=0.0,
    sensorimotor_latency_spread_weighting="uniform",
    state_stability_ms=100.0,
    post_state_stability_ms=100.0,
    min_state_segment_duration_ms=0.0,
    bridge_nontracking_segments_shorter_than_ms=0.0,
    require_state_assignment=True,
    min_state_probability=0.5,
    speed_threshold_deg_s=30.0,
    min_amplitude_deg=0.5,
    max_duration_s=0.30,
    detector="remodnav", remodnav_settings=None, legacy_settings=None,
):
    """Detect native-rate events without filtering their direction.

    Target geometry is evaluated at ``onset - sensorimotor_latency_ms``.  A
    positive ``sensorimotor_latency_spread_ms`` replaces that single target
    sample with a uniform or Gaussian-weighted mean over the corresponding
    +/- window. The Gaussian SD is half the spread. The upper edge is clipped
    at saccade onset so the predictors never use post-onset positions.

    REMoDNaV is the default. Speed/amplitude thresholds below are legacy-only;
    the separate maximum analysis duration is retained for both backends.
    Native eye traces are required for REMoDNaV; no 30-Hz fallback is inferred.
    """
    data = prepared["data"]
    detector = cops_eye._detector_name(detector)
    resolved_legacy = dict(speed_threshold=speed_threshold_deg_s,
        min_amplitude=min_amplitude_deg, min_duration=.008,
        max_duration=max_duration_s, smooth_samples=5)
    resolved_legacy.update(dict(legacy_settings or {}))
    detector_config = cops_eye.saccade_detector_config(detector,
        remodnav_settings=remodnav_settings, legacy_settings=resolved_legacy)
    detector_signature = cops_eye.saccade_detector_signature(detector,
        remodnav_settings=remodnav_settings, legacy_settings=resolved_legacy)
    prepared["saccade_detector_config"] = detector_config
    prepared["saccade_detector_signature"] = detector_signature
    support = {"signature": detector_signature, "intervals_by_trial": {}}
    prepared["saccade_detection_support"] = support
    state, confidence, is_three_state = _state_arrays(prepared, state_estimate)
    records = []
    fitted_latency_ms = _resolve_prepared_latency_ms(
        prepared, sensorimotor_latency_ms
    )
    latency_offset_ms = float(sensorimotor_latency_offset_ms)
    if not np.isfinite(latency_offset_ms):
        raise ValueError("sensorimotor_latency_offset_ms must be finite")
    latency_ms = fitted_latency_ms + latency_offset_ms
    if latency_ms < 0:
        raise ValueError(
            "fitted/numeric latency plus sensorimotor_latency_offset_ms "
            "must be nonnegative"
        )
    latency_s = latency_ms / 1000.0
    latency_spread_s = float(sensorimotor_latency_spread_ms) / 1000.0
    if not np.isfinite(latency_spread_s) or latency_spread_s < 0:
        raise ValueError(
            "sensorimotor_latency_spread_ms must be finite and nonnegative"
        )
    spread_weighting = str(
        sensorimotor_latency_spread_weighting
    ).strip().lower()
    if spread_weighting not in {"uniform", "gaussian"}:
        raise ValueError(
            "sensorimotor_latency_spread_weighting must be 'uniform' or "
            "'gaussian'"
        )
    stability_s = float(state_stability_ms) / 1000.0
    post_stability_s = float(post_state_stability_ms) / 1000.0
    min_segment_duration_s = float(min_state_segment_duration_ms) / 1000.0
    if (
        not np.isfinite(min_segment_duration_s)
        or min_segment_duration_s < 0
    ):
        raise ValueError(
            "min_state_segment_duration_ms must be finite and nonnegative"
        )
    bridge_nontracking_s = (
        float(bridge_nontracking_segments_shorter_than_ms) / 1000.0
    )
    if not np.isfinite(bridge_nontracking_s) or bridge_nontracking_s < 0:
        raise ValueError(
            "bridge_nontracking_segments_shorter_than_ms must be finite "
            "and nonnegative"
        )
    for row in range(len(data["trial_idx"])):
        trial_no = int(data["trial_idx"][row])
        native = prepared.get("native_eye", {}).get(trial_no)
        if native is None:
            if detector == "remodnav":
                raise ValueError(
                    f"Trial {trial_no}: REMoDNaV requires native-rate eye data. "
                    "Reload using sm_prediction_data.prepare_state_data/day; "
                    "use detector='legacy' explicitly for the historical step-sampled pilot."
                )
            gaze = np.asarray(data["gaze"][row], float)
            time = np.asarray(data["t_rel"][row], float)
            valid = np.asarray(data["gaze_available"][row], bool) & np.all(np.isfinite(gaze), axis=1) & np.isfinite(time)
        else:
            gaze = np.asarray(native["gaze_deg"], float)
            time = np.asarray(native["time"], float)
            valid = np.asarray(native["valid"], bool) & np.all(np.isfinite(gaze), axis=1) & np.isfinite(time)
        step_time = np.asarray(data["t_rel"][row], float)
        finite_steps = np.flatnonzero(np.isfinite(step_time))
        if not finite_steps.size:
            continue
        finite_time = step_time[finite_steps]
        insertion = np.searchsorted(finite_time, time)
        right = np.clip(insertion, 0, len(finite_time) - 1)
        left = np.clip(insertion - 1, 0, len(finite_time) - 1)
        choose_left = np.abs(time - finite_time[left]) <= np.abs(time - finite_time[right])
        nearest_step = finite_steps[np.where(choose_left, left, right)]
        original_native_state = state[row, nearest_step]
        native_state = original_native_state.copy()
        native_confidence = confidence[row, nearest_step]
        native_finite_time = time[np.isfinite(time)]
        positive_dt = np.diff(native_finite_time)
        positive_dt = positive_dt[positive_dt > 0]
        typical_native_dt = (
            float(np.median(positive_dt)) if len(positive_dt) else 0.0
        )
        bridged_nontracking = np.zeros(len(time), bool)
        bridged_nontracking_duration = np.full(len(time), np.nan)
        if bridge_nontracking_s > 0:
            confident_state = (
                np.isfinite(time) & np.isfinite(original_native_state)
                & np.isfinite(native_confidence)
                & (native_confidence >= float(min_state_probability))
            )
            index = 0
            while index < len(time):
                if not (
                    confident_state[index]
                    and original_native_state[index] == 3
                ):
                    index += 1
                    continue
                stop = index + 1
                while (
                    stop < len(time) and confident_state[stop]
                    and original_native_state[stop] == 3
                ):
                    stop += 1
                duration_s = max(
                    float(time[stop - 1] + typical_native_dt - time[index]),
                    0.0,
                )
                before = index - 1
                after = stop
                same_target_flanks = (
                    duration_s < bridge_nontracking_s
                    and before >= 0 and after < len(time)
                    and confident_state[before] and confident_state[after]
                    and original_native_state[before] in (1, 2)
                    and original_native_state[after]
                    == original_native_state[before]
                )
                if same_target_flanks:
                    native_state[index:stop] = original_native_state[before]
                    bridged_nontracking[index:stop] = True
                    bridged_nontracking_duration[index:stop] = duration_s
                index = stop
        # Identify complete confidence-qualified hard-state segments on the
        # native eye-time grid. A saccade is assigned to the segment containing
        # its presaccadic sample, including the future portion of that segment.
        state_segment_start = np.full(len(time), np.nan)
        state_segment_stop = np.full(len(time), np.nan)
        state_segment_duration = np.full(len(time), np.nan)
        state_segment_id = np.full(len(time), -1, int)
        state_eligible = (
            np.isfinite(time) & np.isfinite(native_state)
            & np.isfinite(native_confidence)
            & (native_confidence >= float(min_state_probability))
        )
        segment_number = 0
        index = 0
        while index < len(time):
            if not state_eligible[index]:
                index += 1
                continue
            stop = index + 1
            while (
                stop < len(time) and state_eligible[stop]
                and native_state[stop] == native_state[index]
            ):
                stop += 1
            segment_number += 1
            start_time = float(time[index])
            stop_time = float(time[stop - 1] + typical_native_dt)
            duration_s = max(stop_time - start_time, 0.0)
            state_segment_start[index:stop] = start_time
            state_segment_stop[index:stop] = stop_time
            state_segment_duration[index:stop] = duration_s
            state_segment_id[index:stop] = segment_number
            index = stop
        detection = cops_eye.detect_saccades(
            time, gaze[:, 0], gaze[:, 1], valid=valid,
            detector=detector, remodnav_settings=remodnav_settings,
            legacy_settings=resolved_legacy,
        )
        if detector == "remodnav":
            valid = valid & np.asarray(detection["valid_mask"], bool)
            support_edges = np.diff(np.r_[False, valid, False].astype(int))
            support["intervals_by_trial"][trial_no] = [
                (float(time[a]), float(time[b-1]+typical_native_dt))
                for a,b in zip(np.flatnonzero(support_edges == 1),
                               np.flatnonzero(support_edges == -1))
            ]
        speed = detection["speed"]
        for first, last in zip(detection["start_indices"], detection["stop_indices"]):
            first, last = int(first), int(last)
            pre = first - 1
            if pre < 0 or not valid[pre] or not valid[last]:
                continue
            duration = float(time[last] - time[pre])
            movement = gaze[last] - gaze[pre]
            amplitude = float(np.linalg.norm(movement))
            if (duration <= 0 or duration > max_duration_s
                    or (detector == "legacy" and amplitude < float(resolved_legacy["min_amplitude"]))):
                continue
            start_state = native_state[pre]
            state_is_usable = bool(
                start_state in (1, 2, 3)
                and np.isfinite(native_confidence[pre])
                and native_confidence[pre] >= min_state_probability
            )
            if require_state_assignment and not state_is_usable:
                continue
            if not state_is_usable:
                start_state = np.nan
            segment_duration_s = float(state_segment_duration[pre])
            if min_segment_duration_s > 0 and (
                not np.isfinite(segment_duration_s)
                or segment_duration_s < min_segment_duration_s
            ):
                continue
            stable_start_time = time[pre] - stability_s
            stable_indices = np.flatnonzero(
                (time >= stable_start_time) & (time <= time[pre])
            )
            if (
                require_state_assignment and stable_indices.size
                and np.any(native_state[stable_indices] != start_state)
            ):
                continue
            post_stop_time = time[last] + post_stability_s
            post_indices = np.flatnonzero(
                (time >= time[last]) & (time <= post_stop_time)
            )
            endpoint_state = native_state[last]
            endpoint_probability = native_confidence[last]
            post_stable = bool(
                post_indices.size
                and np.isfinite(endpoint_state)
                and endpoint_probability >= min_state_probability
                and np.all(native_state[post_indices] == endpoint_state)
                and np.all(native_confidence[post_indices] >= min_state_probability)
            )
            if not state_is_usable or not post_stable:
                transition_type = "ambiguous"
            elif start_state == 3 and endpoint_state in (1, 2):
                transition_type = "acquire"
            elif start_state == 3 and endpoint_state == 3:
                transition_type = "nontracking"
            elif endpoint_state == start_state:
                transition_type = "maintain"
            elif endpoint_state in (1, 2):
                transition_type = "switch"
            elif endpoint_state == 3:
                transition_type = "loss"
            else:
                transition_type = "ambiguous"
            if start_state in (1, 2):
                reference_target_state = int(start_state)
            elif transition_type == "acquire":
                # For N -> target events, define the destination as the
                # acquired target and the remaining target as "other".
                reference_target_state = int(endpoint_state)
            elif transition_type == "nontracking":
                reference_target_state = None
            elif require_state_assignment:
                # An ambiguous event beginning in N cannot define tracked and
                # other target vectors and is not usable in this model.
                continue
            else:
                reference_target_state = None
            plan_time = time[pre] - latency_s
            planning_candidates = finite_steps[step_time[finite_steps] <= plan_time]
            planning = int(planning_candidates[-1]) if planning_candidates.size else int(nearest_step[pre])
            if latency_spread_s == 0:
                planning_window = np.asarray([planning], int)
            else:
                window_start = plan_time - latency_spread_s
                window_stop = min(plan_time + latency_spread_s, float(time[pre]))
                planning_window = finite_steps[
                    (step_time[finite_steps] >= window_start)
                    & (step_time[finite_steps] <= window_stop)
                ]
                finite_targets = (
                    np.all(np.isfinite(data["x1"][row, planning_window]), axis=1)
                    & np.all(np.isfinite(data["x2"][row, planning_window]), axis=1)
                )
                planning_window = planning_window[finite_targets]
                if not planning_window.size:
                    planning_window = np.asarray([planning], int)
            target1_window = np.asarray(
                data["x1"][row, planning_window], float
            )
            target2_window = np.asarray(
                data["x2"][row, planning_window], float
            )
            if latency_spread_s > 0 and spread_weighting == "gaussian":
                gaussian_sd_s = latency_spread_s / 2.0
                target_weights = np.exp(-0.5 * (
                    (step_time[planning_window] - plan_time) / gaussian_sd_s
                ) ** 2)
                target_weights /= target_weights.sum()
                t1 = np.average(target1_window, axis=0, weights=target_weights)
                t2 = np.average(target2_window, axis=0, weights=target_weights)
            else:
                gaussian_sd_s = np.nan
                t1 = np.mean(target1_window, axis=0)
                t2 = np.mean(target2_window, axis=0)
            reward = np.asarray(data["reward_center"][row], float)
            if not all(np.all(np.isfinite(value)) for value in (t1, t2, reward)):
                continue
            if reference_target_state is None:
                tracked = other = np.full(2, np.nan)
            else:
                tracked = t1 if reference_target_state == 1 else t2
                other = t2 if reference_target_state == 1 else t1
            origin = gaze[pre]
            record = {
                "block": prepared["block"],
                "trial": trial_no,
                "row": row,
                "start_index": pre,
                "end_index": last,
                "planning_index": planning,
                "planning_window_start_index": int(planning_window[0]),
                "planning_window_stop_index": int(planning_window[-1]),
                "planning_window_n_samples": int(len(planning_window)),
                "sensorimotor_latency_ms": float(latency_s * 1000.0),
                "sensorimotor_latency_base_ms": float(fitted_latency_ms),
                "sensorimotor_latency_offset_ms": latency_offset_ms,
                "sensorimotor_latency_spread_ms": float(
                    latency_spread_s * 1000.0
                ),
                "sensorimotor_latency_spread_weighting": (
                    "point" if latency_spread_s == 0 else spread_weighting
                ),
                "sensorimotor_latency_gaussian_sd_ms": (
                    float(gaussian_sd_s * 1000.0)
                    if np.isfinite(gaussian_sd_s) else np.nan
                ),
                "native_eye_timing": native is not None,
                "start_time_s": float(time[pre]),
                "end_time_s": float(time[last]),
                "duration_s": duration,
                "original_start_state": (
                    int(original_native_state[pre])
                    if np.isfinite(original_native_state[pre]) else np.nan
                ),
                "start_in_bridged_nontracking": bool(
                    bridged_nontracking[pre]
                ),
                "bridged_nontracking_segment_duration_ms": (
                    float(1000.0 * bridged_nontracking_duration[pre])
                    if np.isfinite(bridged_nontracking_duration[pre])
                    else np.nan
                ),
                "bridge_nontracking_segments_shorter_than_ms": float(
                    bridge_nontracking_s * 1000.0
                ),
                "state_segment_id_local": int(state_segment_id[pre]),
                "state_segment_start_time_s": float(
                    state_segment_start[pre]
                ),
                "state_segment_stop_time_s": float(
                    state_segment_stop[pre]
                ),
                "state_segment_duration_ms": float(
                    1000.0 * segment_duration_s
                ),
                "min_state_segment_duration_ms": float(
                    min_segment_duration_s * 1000.0
                ),
                "amplitude_deg": amplitude,
                "peak_speed_deg_s": float(np.nanmax(speed[first:last + 1])),
                "start_state": (
                    int(start_state) if np.isfinite(start_state) else np.nan
                ),
                "tracked_state": (
                    reference_target_state
                    if reference_target_state is not None else np.nan
                ),
                "state_probability": float(native_confidence[pre]),
                "state_assignment_required": bool(require_state_assignment),
                "endpoint_state": (
                    int(endpoint_state) if np.isfinite(endpoint_state) else np.nan
                ),
                "endpoint_state_probability": (
                    float(endpoint_probability)
                    if np.isfinite(endpoint_probability) else np.nan
                ),
                "post_state_stable": post_stable,
                "transition_type": transition_type,
                "dx": float(movement[0]), "dy": float(movement[1]),
                "start_x": float(origin[0]), "start_y": float(origin[1]),
                "target1_dx": float(t1[0] - origin[0]),
                "target1_dy": float(t1[1] - origin[1]),
                "target2_dx": float(t2[0] - origin[0]),
                "target2_dy": float(t2[1] - origin[1]),
                "tracked_dx": float(tracked[0] - origin[0]),
                "tracked_dy": float(tracked[1] - origin[1]),
                "other_dx": float(other[0] - origin[0]),
                "other_dy": float(other[1] - origin[1]),
                "reward_dx": float(reward[0] - origin[0]),
                "reward_dy": float(reward[1] - origin[1]),
                # Export coordinates are centered on the physical screen.
                "center_dx": float(-origin[0]),
                "center_dy": float(-origin[1]),
                "backgroundNoiseLvl": float(data["background"][row]),
                "targetVisibility": float(data["visibility"][row]),
            }
            records.append(record)
    events = pd.DataFrame.from_records(records)
    if events.empty:
        raise ValueError("No saccades passed the requested detection/state criteria")
    events["event_id"] = np.arange(1, len(events) + 1)
    events["is_three_state"] = bool(is_three_state)
    events["saccade_detector"] = detector
    events["saccade_detector_signature"] = detector_signature
    events.attrs["saccade_detector_config"] = detector_config
    events.attrs["analysis_max_saccade_duration_sec"] = float(max_duration_s)
    return events


def detect_attractor_day_saccades(prepared_day, **kwargs):
    """Detect and concatenate events from all prepared blocks in one day."""
    tables = [
        detect_attractor_saccades(prepared, **kwargs)
        for prepared in prepared_day["blocks"]
    ]
    events = pd.concat(tables, ignore_index=True)
    events["event_id"] = np.arange(1, len(events) + 1)
    events["animal"] = prepared_day["animal"]
    events["date"] = prepared_day["date"]
    return events


def _design(events, predictors):
    predictors = tuple(predictors)
    n = len(events)
    x = np.zeros((2 * n, 2 + len(predictors)))
    y = np.r_[events["dx"].to_numpy(float), events["dy"].to_numpy(float)]
    x[:n, 0] = 1.0
    x[n:, 1] = 1.0
    for column, predictor in enumerate(predictors, start=2):
        x[:n, column] = events[f"{predictor}_dx"].to_numpy(float)
        x[n:, column] = events[f"{predictor}_dy"].to_numpy(float)
    names = ("intercept_x", "intercept_y") + predictors
    event_clusters = _event_clusters(events)
    clusters = np.r_[event_clusters, event_clusters]
    return x, y, names, clusters


def _event_clusters(events):
    """Return trial-within-block cluster codes (trial numbers repeat by block)."""
    if "block" in events.columns:
        keys = pd.MultiIndex.from_arrays([
            events["block"].to_numpy(), events["trial"].to_numpy()
        ])
    else:
        keys = pd.Index(events["trial"].to_numpy())
    return keys.factorize(sort=False)[0]


def _fit_ols(events, predictors):
    x, y, names, clusters = _design(events, predictors)
    finite = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x, y, clusters = x[finite], y[finite], clusters[finite]
    bread = np.linalg.pinv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    unique_clusters = np.unique(clusters)
    meat = np.zeros((x.shape[1], x.shape[1]))
    for cluster in unique_clusters:
        selected = clusters == cluster
        score = x[selected].T @ residual[selected]
        meat += np.outer(score, score)
    correction = 1.0
    if len(unique_clusters) > 1 and len(y) > x.shape[1]:
        correction = (
            len(unique_clusters) / (len(unique_clusters) - 1)
            * (len(y) - 1) / (len(y) - x.shape[1])
        )
    covariance = correction * bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    z = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    table = pd.DataFrame({
        "parameter": names,
        "estimate": beta,
        "cluster_se": se,
        "z": z,
        "p_value": 2.0 * norm.sf(np.abs(z)),
        "ci_low": beta - 1.96 * se,
        "ci_high": beta + 1.96 * se,
    })
    design_rank=int(np.linalg.matrix_rank(x))
    return {
        "predictors": tuple(predictors), "parameters": table,
        "beta": beta, "covariance": covariance,
        "rmse_component_deg": float(np.sqrt(np.mean(residual ** 2))),
        "rmse_2d_deg": float(np.sqrt(np.mean(
            residual[:len(events)] ** 2 + residual[len(events):] ** 2
        ))),
        "condition_number": float(np.linalg.cond(x)),
        "design_rank": design_rank,"n_parameters": int(x.shape[1]),
        "full_rank": bool(design_rank==x.shape[1]),
        "n_events": int(len(events)), "n_trials": int(len(unique_clusters)),
    }


def _group_folds(events, n_folds, seed):
    event_groups = _event_clusters(events)
    trials = np.unique(event_groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(trials)
    mapping = {
        trial: fold + 1
        for fold, group in enumerate(np.array_split(trials, min(n_folds, len(trials))))
        for trial in group
    }
    return np.asarray([mapping[group] for group in event_groups], dtype=int)


def fit_attractor_lm(events, *, n_folds=5, seed=1):
    """Fit nested vector models and compare held-out saccade endpoints."""
    events = events.copy().reset_index(drop=True)
    folds = _group_folds(events, int(n_folds), int(seed))
    specifications = {
        "tracked": ("tracked",),
        "tracked+other": ("tracked", "other"),
        "tracked+reward": ("tracked", "reward"),
        "full": ("tracked", "other", "reward", "center"),
    }
    fits, cv_rows = {}, []
    for name, predictors in specifications.items():
        fits[name] = _fit_ols(events, predictors)
        squared_errors = []
        for fold in np.unique(folds):
            train = events.loc[folds != fold]
            test = events.loc[folds == fold]
            trained = _fit_ols(train, predictors)
            x_test, y_test, _, _ = _design(test, predictors)
            residual = y_test - x_test @ trained["beta"]
            n_test = len(test)
            squared_errors.extend(
                (residual[:n_test] ** 2 + residual[n_test:] ** 2).tolist()
            )
        cv_rows.append({
            "model": name,
            "predictors": "+".join(predictors),
            "n_events": len(events),
            "cv_rmse_2d_deg": float(np.sqrt(np.mean(squared_errors))),
            "condition_number": fits[name]["condition_number"],
        })
    full = fits["full"]
    if not full["full_rank"]:
        warnings.warn(
            "The full tracked/other/reward/center vector model is rank-deficient. "
            "This is expected for a single session with a fixed reward centre; "
            "pool blocks with different reward locations before interpreting "
            "reward and screen-centre coefficients.",
            RuntimeWarning,stacklevel=2,
        )
    parameter = full["parameters"].set_index("parameter")
    contrast = float(parameter.loc["other", "estimate"] - parameter.loc["tracked", "estimate"])
    vector = np.zeros(len(full["beta"]))
    names = list(full["parameters"]["parameter"])
    vector[names.index("other")] = 1.0
    vector[names.index("tracked")] = -1.0
    contrast_se = float(np.sqrt(max(vector @ full["covariance"] @ vector, 0.0)))
    contrast_z = contrast / contrast_se if contrast_se > 0 else np.nan
    return {
        "schema": "attractor-vector-lm-v1",
        "events": events,
        "fits": fits,
        "cv_comparison": pd.DataFrame(cv_rows).sort_values("cv_rmse_2d_deg"),
        "other_minus_tracked": pd.DataFrame([{
            "contrast": "other - tracked",
            "estimate": contrast,
            "cluster_se": contrast_se,
            "z": contrast_z,
            "p_value": 2.0 * norm.sf(abs(contrast_z)),
        }]),
        "config": {"n_folds": int(n_folds), "seed": int(seed)},
    }


def _cross_validated_rmse(events, predictors, n_folds, seed):
    folds = _group_folds(events, int(n_folds), int(seed))
    squared_errors = []
    for fold in np.unique(folds):
        train = events.loc[folds != fold]
        test = events.loc[folds == fold]
        trained = _fit_ols(train, predictors)
        x_test, y_test, _, _ = _design(test, predictors)
        residual = y_test - x_test @ trained["beta"]
        n_test = len(test)
        squared_errors.extend(
            (residual[:n_test] ** 2 + residual[n_test:] ** 2).tolist()
        )
    return float(np.sqrt(np.mean(squared_errors)))


def _leave_one_block_out_rmse(events, predictors):
    if "block" not in events.columns or events["block"].nunique() < 2:
        return np.nan
    squared_errors = []
    for block in pd.unique(events["block"]):
        train = events.loc[events["block"] != block]
        test = events.loc[events["block"] == block]
        trained = _fit_ols(train, predictors)
        x_test, y_test, _, _ = _design(test, predictors)
        residual = y_test - x_test @ trained["beta"]
        n_test = len(test)
        squared_errors.extend(
            (residual[:n_test] ** 2 + residual[n_test:] ** 2).tolist()
        )
    return float(np.sqrt(np.mean(squared_errors)))


def fit_attractor_center_comparison(events, *, n_folds=5, seed=1):
    """Compare the three-attractor model with an explicit screen-center pull."""
    events = events.copy().reset_index(drop=True)
    required = {"center_dx", "center_dy"}
    if not required.issubset(events.columns):
        raise ValueError("Rerun event detection to create center-vector columns")
    predictor_sets = {
        "targets+reward": ("tracked", "other", "reward"),
        "targets+reward+center": ("tracked", "other", "reward", "center"),
    }
    fits, rows = {}, []
    for offset, (name, predictors) in enumerate(predictor_sets.items()):
        fits[name] = _fit_ols(events, predictors)
        rows.append({
            "model": name,
            "predictors": "+".join(predictors),
            "n_events": len(events),
            "n_trial_blocks": len(np.unique(_event_clusters(events))),
            "trial_cv_rmse_2d_deg": _cross_validated_rmse(
                events, predictors,
                min(int(n_folds), len(np.unique(_event_clusters(events)))),
                int(seed) + offset,
            ),
            "block_cv_rmse_2d_deg": _leave_one_block_out_rmse(
                events, predictors
            ),
            "condition_number": fits[name]["condition_number"],
        })
    return {
        "schema": "attractor-center-comparison-v1",
        "events": events,
        "fits": fits,
        "comparison": pd.DataFrame(rows).sort_values("trial_cv_rmse_2d_deg"),
    }


def summarize_attractor_center_comparison(comparison):
    print("Held-out model comparison")
    print(comparison["comparison"].to_string(index=False))
    print("\nCoefficients with explicit screen-center attractor")
    table = comparison["fits"]["targets+reward+center"]["parameters"]
    print(table.to_string(index=False))
    return table


def plot_attractor_center_comparison(comparison):
    import matplotlib.pyplot as plt

    tables = []
    for model_name, fit in comparison["fits"].items():
        table = fit["parameters"].copy()
        table = table.loc[table["parameter"].isin(
            ["tracked", "other", "reward", "center"]
        )]
        table["model"] = model_name
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    parameters = ["tracked", "other", "reward", "center"]
    labels = ["Tracked target", "Other target", "Reward", "Screen center"]
    figure, axis = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    offsets = {"targets+reward": -0.12, "targets+reward+center": 0.12}
    colors = {"targets+reward": "#7570b3", "targets+reward+center": "#1b9e77"}
    for model_name, group in table.groupby("model", sort=False):
        lookup = group.set_index("parameter")
        present = [parameter for parameter in parameters if parameter in lookup.index]
        x = np.asarray([parameters.index(parameter) for parameter in present], float)
        estimates = np.asarray([lookup.loc[p, "estimate"] for p in present])
        low = np.asarray([lookup.loc[p, "ci_low"] for p in present])
        high = np.asarray([lookup.loc[p, "ci_high"] for p in present])
        axis.errorbar(
            x + offsets[model_name], estimates,
            yerr=[estimates - low, high - estimates],
            fmt="o", capsize=4, linewidth=1.4,
            color=colors[model_name], label=model_name,
        )
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xticks(np.arange(len(parameters)), labels)
    axis.set_ylabel("Attractor weight")
    axis.set_title("Effect of adding a screen-center attractor")
    axis.legend(frameon=False)
    return figure, axis


def fit_attractor_lm_by_transition(
    events,
    *,
    transition_types=("maintain", "switch", "acquire"),
    n_folds=5,
    seed=1,
    min_events=20,
    min_trials=5,
):
    """Fit separate attractor models for stable maintenance and state switches."""
    if "transition_type" not in events.columns:
        raise ValueError("Events have no transition_type; rerun detect_attractor_saccades")
    models = {}
    rows = []
    for offset, transition_type in enumerate(transition_types):
        selected = events.loc[events["transition_type"] == transition_type].copy()
        n_events = len(selected)
        n_trials = selected["trial"].nunique()
        if n_events < int(min_events) or n_trials < int(min_trials):
            rows.append({
                "transition_type": transition_type,
                "n_events": n_events,
                "n_trials": n_trials,
                "status": "too few events",
            })
            continue
        model = fit_attractor_lm(
            selected,
            n_folds=min(int(n_folds), int(n_trials)),
            seed=int(seed) + offset,
        )
        models[transition_type] = model
        full = model["fits"]["full"]["parameters"].set_index("parameter")
        contrast = model["other_minus_tracked"].iloc[0]
        rows.append({
            "transition_type": transition_type,
            "n_events": n_events,
            "n_trials": n_trials,
            "status": "fitted",
            "tracked": full.loc["tracked", "estimate"],
            "other": full.loc["other", "estimate"],
            "reward": full.loc["reward", "estimate"],
            "center": full.loc["center", "estimate"],
            "other_minus_tracked": contrast["estimate"],
            "contrast_p_value": contrast["p_value"],
            "cv_rmse_2d_deg": model["cv_comparison"].loc[
                model["cv_comparison"]["model"] == "full", "cv_rmse_2d_deg"
            ].iloc[0],
        })
    return {
        "schema": "attractor-vector-lm-by-transition-v1",
        "models": models,
        "comparison": pd.DataFrame(rows),
    }


def summarize_attractor_lm(model):
    print("Four-attractor saccade endpoint model")
    print(model["fits"]["full"]["parameters"].to_string(index=False))
    print("\nHeld-out comparison")
    print(model["cv_comparison"].to_string(index=False))
    print("\nDirect coefficient test")
    print(model["other_minus_tracked"].to_string(index=False))
    return model["fits"]["full"]["parameters"]


def plot_attractor_coefficients(model):
    import matplotlib.pyplot as plt

    table = model["fits"]["full"]["parameters"]
    table = table.loc[table["parameter"].isin(
        ["tracked", "other", "reward", "center"]
    )].copy()
    figure, axis = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
    x = np.arange(len(table))
    axis.errorbar(
        x, table["estimate"],
        yerr=[table["estimate"] - table["ci_low"], table["ci_high"] - table["estimate"]],
        fmt="o", color="#2c7fb8", capsize=4, linewidth=1.5,
    )
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xticks(x, ["Tracked target", "Other target", "Reward", "Screen center"])
    axis.set_ylabel("Attractor weight")
    axis.set_title("Shared x/y vector coefficients (trial-clustered 95% CI)")
    return figure, axis


# ---------------------------------------------------------------------------
# Static convex-attractor model

_STATIC_ATTRACTORS = ("tracked", "other", "reward", "center")


def _contiguous_tracking_runs(state, usable):
    runs = []
    start = None
    active_state = None
    for index in range(len(state) + 1):
        current = state[index] if index < len(state) and usable[index] else np.nan
        if current not in (1, 2):
            if start is not None:
                runs.append((start, index - 1, int(active_state)))
                start, active_state = None, None
        elif start is None:
            start, active_state = index, current
        elif current != active_state:
            runs.append((start, index - 1, int(active_state)))
            start, active_state = index, current
    return runs


def _static_chunks_one_block(
    prepared, *, state_estimate, min_state_probability,
    sensorimotor_latency_ms, edge_trim_ms, min_chunk_duration_ms,
):
    data = prepared["data"]
    state, confidence, _ = _state_arrays(prepared, state_estimate)
    latency_s = _resolve_prepared_latency_ms(
        prepared, sensorimotor_latency_ms
    ) / 1000.0
    trim_s = float(edge_trim_ms) / 1000.0
    min_duration_s = float(min_chunk_duration_ms) / 1000.0
    records = []
    for row, trial_no in enumerate(data["trial_idx"]):
        time = np.asarray(data["t_rel"][row], float)
        gaze = np.asarray(data["gaze"][row], float)
        x1 = np.asarray(data["x1"][row], float)
        x2 = np.asarray(data["x2"][row], float)
        reward = np.asarray(data["reward_center"][row], float)
        usable = (
            np.asarray(data["gaze_available"][row], bool)
            & np.all(np.isfinite(gaze), axis=1)
            & np.isfinite(time)
            & np.isfinite(confidence[row])
            & (confidence[row] >= float(min_state_probability))
            & np.isin(state[row], [1, 2])
        )
        if not np.all(np.isfinite(reward)):
            continue
        chunk_no = 0
        for first, last, tracked_state in _contiguous_tracking_runs(state[row], usable):
            indices = np.arange(first, last + 1)
            if indices.size == 0:
                continue
            start_time, stop_time = time[first], time[last]
            selected = indices[
                (time[indices] >= start_time + trim_s)
                & (time[indices] <= stop_time - trim_s)
            ]
            if selected.size < 2:
                continue
            planning = np.searchsorted(time, time[selected] - latency_s, side="right") - 1
            valid_planning = (planning >= 0) & (planning < len(time))
            selected, planning = selected[valid_planning], planning[valid_planning]
            if selected.size < 2:
                continue
            tracked_all = x1 if tracked_state == 1 else x2
            other_all = x2 if tracked_state == 1 else x1
            sample_valid = (
                np.all(np.isfinite(tracked_all[planning]), axis=1)
                & np.all(np.isfinite(other_all[planning]), axis=1)
                & np.all(np.isfinite(gaze[selected]), axis=1)
            )
            selected, planning = selected[sample_valid], planning[sample_valid]
            if selected.size < 2:
                continue
            dt = np.diff(time[selected])
            median_dt = float(np.nanmedian(dt[dt > 0])) if np.any(dt > 0) else 0.0
            duration_s = float(time[selected[-1]] - time[selected[0]] + median_dt)
            if duration_s < min_duration_s:
                continue
            chunk_no += 1
            mean_gaze = np.mean(gaze[selected], axis=0)
            mean_tracked = np.mean(tracked_all[planning], axis=0)
            mean_other = np.mean(other_all[planning], axis=0)
            records.append({
                "block": int(prepared["block"]),
                "trial": int(trial_no),
                "row": int(row),
                "chunk": int(chunk_no),
                "tracked_state": int(tracked_state),
                "n_samples": int(selected.size),
                "duration_s": duration_s,
                "start_time_s": float(time[selected[0]]),
                "end_time_s": float(time[selected[-1]]),
                "mean_state_probability": float(np.mean(confidence[row, selected])),
                "gaze_x": float(mean_gaze[0]), "gaze_y": float(mean_gaze[1]),
                "tracked_x": float(mean_tracked[0]), "tracked_y": float(mean_tracked[1]),
                "other_x": float(mean_other[0]), "other_y": float(mean_other[1]),
                "reward_x": float(reward[0]), "reward_y": float(reward[1]),
                "center_x": 0.0, "center_y": 0.0,
                "backgroundNoiseLvl": float(data["background"][row]),
                "targetVisibility": float(data["visibility"][row]),
            })
    return pd.DataFrame.from_records(records)


def build_static_attractor_chunks(
    prepared,
    *,
    state_estimate="smoothed",
    min_state_probability=0.5,
    sensorimotor_latency_ms=150.0,
    edge_trim_ms=100.0,
    min_chunk_duration_ms=200.0,
):
    """Build tracking-chunk means for the static convex-attractor model."""
    if prepared.get("schema") == "attractor-step-day-v1":
        tables = [
            _static_chunks_one_block(
                block,
                state_estimate=state_estimate,
                min_state_probability=min_state_probability,
                sensorimotor_latency_ms=sensorimotor_latency_ms,
                edge_trim_ms=edge_trim_ms,
                min_chunk_duration_ms=min_chunk_duration_ms,
            )
            for block in prepared["blocks"]
        ]
        tables = [table for table in tables if not table.empty]
        if not tables:
            raise ValueError("No tracking chunks passed the static-model criteria")
        chunks = pd.concat(tables, ignore_index=True)
        chunks["animal"] = prepared["animal"]
        chunks["date"] = prepared["date"]
    else:
        chunks = _static_chunks_one_block(
            prepared,
            state_estimate=state_estimate,
            min_state_probability=min_state_probability,
            sensorimotor_latency_ms=sensorimotor_latency_ms,
            edge_trim_ms=edge_trim_ms,
            min_chunk_duration_ms=min_chunk_duration_ms,
        )
        if chunks.empty:
            raise ValueError("No tracking chunks passed the static-model criteria")
    chunks["chunk_id"] = np.arange(1, len(chunks) + 1)
    return chunks


def _static_arrays(chunks, attractors, weighting):
    attractors = tuple(attractors)
    gaze = chunks[["gaze_x", "gaze_y"]].to_numpy(float)
    locations = np.stack([
        chunks[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in attractors
    ], axis=1)
    if weighting == "episode":
        sample_weight = np.ones(len(chunks), dtype=float)
    elif weighting == "duration":
        sample_weight = chunks["duration_s"].to_numpy(float)
    else:
        raise ValueError("weighting must be 'episode' or 'duration'")
    finite = (
        np.all(np.isfinite(gaze), axis=1)
        & np.all(np.isfinite(locations), axis=(1, 2))
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    return gaze[finite], locations[finite], sample_weight[finite], finite


def _static_softmax(logits):
    values = np.r_[0.0, np.asarray(logits, float)]
    values -= np.max(values)
    weights = np.exp(values)
    return weights / np.sum(weights)


def _fit_static_attractor_one(chunks, attractors, weighting="episode"):
    attractors = tuple(attractors)
    if not attractors or attractors[0] != "tracked":
        raise ValueError("Static specifications must use tracked as the reference attractor")
    gaze, locations, sample_weight, finite = _static_arrays(chunks, attractors, weighting)
    if len(gaze) < 2:
        raise ValueError("Too few finite chunks for static-attractor fitting")

    def objective(logits):
        weights = _static_softmax(logits)
        prediction = np.einsum("k,nkd->nd", weights, locations)
        distance_sq = np.sum((gaze - prediction) ** 2, axis=1)
        return float(np.average(distance_sq, weights=sample_weight))

    if len(attractors) == 1:
        result = None
        weights = np.array([1.0])
        converged = True
        message = "tracked-only model has no free attraction weights"
    else:
        starts = [
            np.full(len(attractors) - 1, value, dtype=float)
            for value in (-2.0, 0.0, 2.0)
        ]
        results = [
            minimize(objective, start, method="L-BFGS-B", bounds=[(-12, 12)] * len(start))
            for start in starts
        ]
        result = min(results, key=lambda item: float(item.fun))
        weights = _static_softmax(result.x)
        converged = bool(result.success)
        message = str(result.message)

    prediction = np.einsum("k,nkd->nd", weights, locations)
    residual = gaze - prediction
    distance_sq = np.sum(residual ** 2, axis=1)
    sigma2 = max(float(np.average(distance_sq, weights=sample_weight) / 2.0), 1e-12)
    nll = np.log(2.0 * np.pi * sigma2) + distance_sq / (2.0 * sigma2)
    weight_lookup = dict.fromkeys(_STATIC_ATTRACTORS, 0.0)
    weight_lookup.update(dict(zip(attractors, weights)))
    return {
        "attractors": attractors,
        "weights": pd.DataFrame({
            "attractor": _STATIC_ATTRACTORS,
            "weight": [weight_lookup[name] for name in _STATIC_ATTRACTORS],
            "included": [name in attractors for name in _STATIC_ATTRACTORS],
        }),
        "weight_lookup": weight_lookup,
        "logits": None if result is None else np.asarray(result.x, float),
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(distance_sq, weights=sample_weight))),
        "nll_per_chunk": float(np.average(nll, weights=sample_weight)),
        "converged": converged,
        "message": message,
        "n_chunks": int(len(gaze)),
        "effective_weight": float(np.sum(sample_weight)),
    }


def _predict_static_attractor(chunks, fit, weighting):
    attractors = fit["attractors"]
    gaze, locations, sample_weight, finite = _static_arrays(chunks, attractors, weighting)
    weights = np.asarray([fit["weight_lookup"][name] for name in attractors])
    prediction = np.einsum("k,nkd->nd", weights, locations)
    distance_sq = np.sum((gaze - prediction) ** 2, axis=1)
    sigma2 = max(float(fit["sigma_deg"]) ** 2, 1e-12)
    nll = np.log(2.0 * np.pi * sigma2) + distance_sq / (2.0 * sigma2)
    return {
        "distance_sq": distance_sq,
        "sample_weight": sample_weight,
        "nll": nll,
        "finite": finite,
        "prediction": prediction,
    }


def fit_static_attractor_model(
    chunks, *, n_folds=5, seed=1, weighting="episode",
):
    """Fit and trial-cross-validate nested static convex-attractor models."""
    chunks = chunks.copy().reset_index(drop=True)
    specifications = {
        "tracked": ("tracked",),
        "tracked+reward": ("tracked", "reward"),
        "tracked+reward+other": ("tracked", "reward", "other"),
        "full": ("tracked", "reward", "other", "center"),
    }
    n_groups = len(np.unique(_event_clusters(chunks)))
    if n_groups < 2:
        raise ValueError("Static model cross-validation requires at least two trials")
    folds = _group_folds(chunks, min(int(n_folds), n_groups), int(seed))
    fits, comparison_rows, fold_weight_rows = {}, [], []
    for model_name, attractors in specifications.items():
        fit = _fit_static_attractor_one(chunks, attractors, weighting)
        fits[model_name] = fit
        cv_distance_sq, cv_weights, cv_nll = [], [], []
        for fold in np.unique(folds):
            train = chunks.loc[folds != fold].reset_index(drop=True)
            test = chunks.loc[folds == fold].reset_index(drop=True)
            fold_fit = _fit_static_attractor_one(train, attractors, weighting)
            prediction = _predict_static_attractor(test, fold_fit, weighting)
            cv_distance_sq.extend(prediction["distance_sq"])
            cv_weights.extend(prediction["sample_weight"])
            cv_nll.extend(prediction["nll"])
            for attractor, value in fold_fit["weight_lookup"].items():
                fold_weight_rows.append({
                    "model": model_name, "fold": int(fold),
                    "attractor": attractor, "weight": float(value),
                    "converged": bool(fold_fit["converged"]),
                })
        cv_distance_sq = np.asarray(cv_distance_sq, float)
        cv_weights = np.asarray(cv_weights, float)
        cv_nll = np.asarray(cv_nll, float)
        comparison_rows.append({
            "model": model_name,
            "attractors": "+".join(attractors),
            "n_chunks": len(chunks),
            "n_trial_blocks": n_groups,
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "cv_rmse_2d_deg": float(np.sqrt(np.average(cv_distance_sq, weights=cv_weights))),
            "cv_nll_per_chunk": float(np.average(cv_nll, weights=cv_weights)),
            "sigma_deg": fit["sigma_deg"],
            "converged": bool(fit["converged"]),
        })
    return {
        "schema": "static-convex-attractor-v1",
        "chunks": chunks,
        "fits": fits,
        "comparison": pd.DataFrame(comparison_rows).sort_values("cv_nll_per_chunk"),
        "fold_weights": pd.DataFrame(fold_weight_rows),
        "config": {
            "n_folds": int(min(int(n_folds), n_groups)),
            "seed": int(seed), "weighting": weighting,
        },
    }


def summarize_static_attractor_model(model):
    print("Static convex-attractor held-out comparison")
    print(model["comparison"].to_string(index=False))
    print("\nFull-model attraction weights")
    print(model["fits"]["full"]["weights"].to_string(index=False))
    return model["fits"]["full"]["weights"]


def plot_static_attractor_weights(model):
    import matplotlib.pyplot as plt

    order = list(_STATIC_ATTRACTORS)
    labels = ["Tracked target", "Other target", "Reward", "Screen center"]
    full = model["fits"]["full"]["weights"].set_index("attractor")
    folds = model["fold_weights"]
    folds = folds.loc[folds["model"] == "full"]
    figure, axis = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    for index, name in enumerate(order):
        values = folds.loc[folds["attractor"] == name, "weight"].to_numpy(float)
        if values.size:
            offsets = np.linspace(-0.09, 0.09, values.size)
            axis.scatter(index + offsets, values, color="#777777", alpha=0.65, s=28)
        axis.plot(index, full.loc[name, "weight"], "o", color="#0072B2", ms=8)
    axis.set_xticks(np.arange(len(order)), labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Convex attraction weight")
    axis.set_title("Static full model: full-data estimate and CV-fold fits")
    axis.grid(axis="y", alpha=0.2)
    return figure, axis


def plot_static_attractor_comparison(model):
    import matplotlib.pyplot as plt

    table = model["comparison"].copy()
    order = ["tracked", "tracked+reward", "tracked+reward+other", "full"]
    table = table.set_index("model").loc[order].reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), constrained_layout=True)
    axes[0].bar(np.arange(len(table)), table["cv_rmse_2d_deg"], color="#56B4E9")
    axes[1].bar(np.arange(len(table)), table["cv_nll_per_chunk"], color="#009E73")
    labels = ["Tracked", "+ Reward", "+ Other", "+ Center"]
    for axis, ylabel in zip(axes, ["Held-out 2D RMSE (deg)", "Held-out NLL per chunk"]):
        axis.set_xticks(np.arange(len(table)), labels, rotation=20, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Static convex-attractor model comparison")
    return figure, axes




def prepare_static_attractor_range(
    data_root,
    prediction_root,
    animal,
    date_from,
    date_to=None,
    *,
    model="sm3",
    modeling_output_root=None,
    save_modeling_exports=True,
    include_pre_trials=True,
    background_noise_gt=0.0,
    fail_fast=False,
    **chunk_options,
):
    """Load held-out HMM data and build static chunks across a date range."""
    import batch_sm

    aliases = {"ka": "kaki", "kaki": "kaki", "ly": "lychee", "lychee": "lychee"}
    animal_key = str(animal).strip().lower()
    if animal_key not in aliases:
        raise ValueError("animal must be ka/kaki or ly/lychee")
    animal_name = aliases[animal_key]
    date_from, date_to = _resolve_attractor_date_range(date_from, date_to)
    jobs = batch_sm.discover_sm_days(
        data_root, animals=(animal_name,), date_from=date_from, date_to=date_to
    )
    if jobs.empty:
        raise ValueError("No experimental days were found in the requested date range")
    tables, report = [], []
    for index, job in jobs.iterrows():
        date = str(job.date)
        print(f"[static {index + 1}/{len(jobs)}] {animal_name} {date}")
        try:
            prediction_file = find_attractor_predictions(
                prediction_root, animal_name, date, model=model
            )
            prepared_day = prepare_attractor_day(
                data_root, animal_name, date, prediction_file,
                save_modeling_exports=save_modeling_exports,
                modeling_output_root=modeling_output_root,
                include_pre_trials=include_pre_trials,
                background_noise_gt=background_noise_gt,
            )
            chunks = build_static_attractor_chunks(prepared_day, **chunk_options)
            chunks["day_id"] = f"{animal_name}_{date}"
            tables.append(chunks)
            report.append({
                "animal": animal_name, "date": date, "status": "loaded",
                "n_blocks": int(chunks["block"].nunique()),
                "n_trials": int(chunks[["block", "trial"]].drop_duplicates().shape[0]),
                "n_chunks": int(len(chunks)), "error": "",
            })
        except Exception as exc:
            report.append({
                "animal": animal_name, "date": date, "status": "failed",
                "n_blocks": 0, "n_trials": 0, "n_chunks": 0,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            if fail_fast:
                raise
    if not tables:
        raise ValueError("No requested days produced usable static-attractor chunks")
    chunks = pd.concat(tables, ignore_index=True)
    chunks["range_chunk_id"] = np.arange(1, len(chunks) + 1)
    return {
        "schema": "static-attractor-range-v1",
        "animal": animal_name,
        "date_from": str(date_from),
        "date_to": str(jobs.iloc[-1].date) if date_to is None else str(date_to),
        "chunks": chunks,
        "report": pd.DataFrame(report),
    }


_DISTANCE_ATTRACTORS = ("other", "reward", "center")


def _add_static_distances(chunks):
    chunks = chunks.copy()
    tracked = chunks[["tracked_x", "tracked_y"]].to_numpy(float)
    for name in _DISTANCE_ATTRACTORS:
        location = chunks[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        chunks[f"distance_{name}_deg"] = np.linalg.norm(location - tracked, axis=1)
    if "day_id" not in chunks:
        if {"animal", "date"}.issubset(chunks.columns):
            chunks["day_id"] = chunks["animal"].astype(str) + "_" + chunks["date"].astype(str)
        else:
            chunks["day_id"] = "day1"
    return chunks


def _distance_sample_weights(chunks, weighting):
    if weighting == "episode":
        values = np.ones(len(chunks), float)
    elif weighting == "duration":
        values = chunks["duration_s"].to_numpy(float)
    elif weighting == "equal_day":
        counts = chunks.groupby("day_id")["day_id"].transform("size").to_numpy(float)
        values = 1.0 / counts
    else:
        raise ValueError("weighting must be 'equal_day', 'episode', or 'duration'")
    values = values / np.mean(values)
    return values


def _distance_weight_matrix(
    parameters, distances, centers, fit_distance,
    active_attractors=_DISTANCE_ATTRACTORS,
):
    parameters = np.asarray(parameters, float)
    active_attractors = tuple(active_attractors)
    active_columns = np.asarray(
        [_DISTANCE_ATTRACTORS.index(name) for name in active_attractors], dtype=int
    )
    n_active = len(active_attractors)
    alpha = parameters[:n_active]
    beta = parameters[n_active:] if fit_distance else np.zeros(n_active)
    active_logits = (
        alpha[None, :]
        + (distances[:, active_columns] - centers[None, active_columns]) * beta[None, :]
    )
    logits = np.full((len(distances), len(_STATIC_ATTRACTORS)), -np.inf)
    logits[:, 0] = 0.0  # tracked target is the reference attractor
    for column, name in enumerate(active_attractors):
        logits[:, _STATIC_ATTRACTORS.index(name)] = active_logits[:, column]
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / np.sum(weights, axis=1, keepdims=True)


def _fit_static_distance_one(
    chunks, *, fit_distance, include_other=True, weighting="equal_day", centers=None,
):
    chunks = _add_static_distances(chunks).reset_index(drop=True)
    locations = np.stack([
        chunks[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in _STATIC_ATTRACTORS
    ], axis=1)
    gaze = chunks[["gaze_x", "gaze_y"]].to_numpy(float)
    distances = chunks[[f"distance_{name}_deg" for name in _DISTANCE_ATTRACTORS]].to_numpy(float)
    sample_weight = _distance_sample_weights(chunks, weighting)
    finite = (
        np.all(np.isfinite(locations), axis=(1, 2))
        & np.all(np.isfinite(gaze), axis=1)
        & np.all(np.isfinite(distances), axis=1)
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    locations, gaze = locations[finite], gaze[finite]
    distances, sample_weight = distances[finite], sample_weight[finite]
    if len(gaze) < 4:
        raise ValueError("Too few finite chunks for distance-dependent fitting")
    if centers is None:
        centers = np.asarray([
            np.average(distances[:, column], weights=sample_weight)
            for column in range(distances.shape[1])
        ])
    else:
        centers = np.asarray(centers, float)

    active_attractors = (
        _DISTANCE_ATTRACTORS if include_other else ("reward", "center")
    )

    def objective(parameters):
        weights = _distance_weight_matrix(
            parameters, distances, centers, fit_distance, active_attractors
        )
        prediction = np.einsum("nk,nkd->nd", weights, locations)
        distance_sq = np.sum((gaze - prediction) ** 2, axis=1)
        return float(np.average(distance_sq, weights=sample_weight))

    constant = _fit_static_attractor_one(
        chunks.loc[finite].reset_index(drop=True),
        ("tracked",) + active_attractors,
        "episode" if weighting == "equal_day" else weighting,
    )
    typical = constant["weight_lookup"]
    tracked_weight = max(float(typical["tracked"]), 1e-8)
    alpha_start = np.log(np.asarray([
        max(float(typical[name]), 1e-8) / tracked_weight
        for name in active_attractors
    ]))
    n_active = len(active_attractors)
    starts = [
        np.r_[alpha_start, np.zeros(n_active)] if fit_distance else alpha_start,
        np.zeros(2 * n_active if fit_distance else n_active),
    ]
    bounds = [(-12, 12)] * n_active + ([(-2, 2)] * n_active if fit_distance else [])
    results = [minimize(objective, start, method="L-BFGS-B", bounds=bounds) for start in starts]
    result = min(results, key=lambda item: float(item.fun))
    parameters = np.asarray(result.x, float)
    weights = _distance_weight_matrix(
        parameters, distances, centers, fit_distance, active_attractors
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    residual = gaze - prediction
    distance_sq = np.sum(residual ** 2, axis=1)
    sigma2 = max(float(np.average(distance_sq, weights=sample_weight) / 2.0), 1e-12)
    nll = np.log(2 * np.pi * sigma2) + distance_sq / (2 * sigma2)
    typical_weights = _distance_weight_matrix(
        parameters, centers[None, :], centers, fit_distance, active_attractors
    )[0]
    parameter_names = [f"alpha_{name}" for name in active_attractors]
    if fit_distance:
        parameter_names += [f"beta_distance_{name}_per_deg" for name in active_attractors]
    return {
        "fit_distance": bool(fit_distance),
        "include_other": bool(include_other),
        "active_attractors": active_attractors,
        "parameters": pd.DataFrame({"parameter": parameter_names, "estimate": parameters}),
        "parameter_lookup": dict(zip(parameter_names, parameters)),
        "distance_centers": dict(zip(_DISTANCE_ATTRACTORS, centers)),
        "typical_weights": pd.DataFrame({
            "attractor": _STATIC_ATTRACTORS, "weight": typical_weights,
        }),
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(distance_sq, weights=sample_weight))),
        "nll_per_chunk": float(np.average(nll, weights=sample_weight)),
        "converged": bool(result.success), "message": str(result.message),
        "n_chunks": int(len(gaze)), "n_days": int(chunks.loc[finite, "day_id"].nunique()),
    }


def _predict_static_distance(chunks, fit, weighting):
    chunks = _add_static_distances(chunks).reset_index(drop=True)
    locations = np.stack([
        chunks[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in _STATIC_ATTRACTORS
    ], axis=1)
    gaze = chunks[["gaze_x", "gaze_y"]].to_numpy(float)
    distances = chunks[[f"distance_{name}_deg" for name in _DISTANCE_ATTRACTORS]].to_numpy(float)
    sample_weight = _distance_sample_weights(chunks, weighting)
    parameters = fit["parameters"]["estimate"].to_numpy(float)
    centers = np.asarray([fit["distance_centers"][name] for name in _DISTANCE_ATTRACTORS])
    weights = _distance_weight_matrix(
        parameters, distances, centers, fit["fit_distance"],
        fit["active_attractors"],
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    distance_sq = np.sum((gaze - prediction) ** 2, axis=1)
    sigma2 = max(float(fit["sigma_deg"]) ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + distance_sq / (2 * sigma2)
    return distance_sq, nll, sample_weight, prediction


def fit_static_distance_attractor_model(
    chunks, *, weighting="equal_day",
):
    """Compare constant and linear-distance convex models across held-out days."""
    chunks = _add_static_distances(chunks).reset_index(drop=True)
    days = pd.unique(chunks["day_id"])
    if len(days) < 2:
        raise ValueError("Distance model requires at least two days for held-out-day validation")
    specifications = {
        "constant": (False, True),
        "linear_distance": (True, True),
        "constant_no_other": (False, False),
        "linear_distance_no_other": (True, False),
    }
    fits, comparison_rows, daily_rows, fold_parameter_rows = {}, [], [], []
    prediction_rows = []
    for model_name, (fit_distance, include_other) in specifications.items():
        fit = _fit_static_distance_one(
            chunks, fit_distance=fit_distance, include_other=include_other,
            weighting=weighting,
        )
        fits[model_name] = fit
        daily_mse, daily_nll = [], []
        for held_out_day in days:
            train = chunks.loc[chunks["day_id"] != held_out_day].reset_index(drop=True)
            test = chunks.loc[chunks["day_id"] == held_out_day].reset_index(drop=True)
            fold_fit = _fit_static_distance_one(
                train, fit_distance=fit_distance, include_other=include_other,
                weighting=weighting,
            )
            distance_sq, nll, weight, prediction = _predict_static_distance(
                test, fold_fit, weighting
            )
            train_weight = _distance_sample_weights(train, weighting)
            train_gaze = train[["gaze_x", "gaze_y"]].to_numpy(float)
            train_mean_gaze = np.average(train_gaze, axis=0, weights=train_weight)
            test_gaze = test[["gaze_x", "gaze_y"]].to_numpy(float)
            baseline_sq = np.sum((test_gaze - train_mean_gaze) ** 2, axis=1)
            day_mse = float(np.average(distance_sq, weights=weight))
            day_nll = float(np.average(nll, weights=weight))
            day_baseline_mse = float(np.average(baseline_sq, weights=weight))
            day_r2 = 1.0 - day_mse / day_baseline_mse if day_baseline_mse > 0 else np.nan
            daily_mse.append(day_mse)
            daily_nll.append(day_nll)
            daily_rows.append({
                "model": model_name, "held_out_day": held_out_day,
                "n_chunks": len(test),
                "rmse_2d_deg": float(np.sqrt(day_mse)),
                "nll_per_chunk": day_nll,
                "predictive_r2": day_r2,
                "baseline_rmse_2d_deg": float(np.sqrt(day_baseline_mse)),
            })
            for row_index in range(len(test)):
                prediction_rows.append({
                    "model": model_name,
                    "held_out_day": held_out_day,
                    "observed_x_deg": test_gaze[row_index, 0],
                    "observed_y_deg": test_gaze[row_index, 1],
                    "predicted_x_deg": prediction[row_index, 0],
                    "predicted_y_deg": prediction[row_index, 1],
                    "error_2d_deg": float(np.sqrt(distance_sq[row_index])),
                    "sample_weight": weight[row_index],
                })
            for row in fold_fit["parameters"].itertuples(index=False):
                fold_parameter_rows.append({
                    "model": model_name, "held_out_day": held_out_day,
                    "parameter": row.parameter, "estimate": row.estimate,
                    "converged": fold_fit["converged"],
                })
        comparison_rows.append({
            "model": model_name, "n_days": len(days), "n_chunks": len(chunks),
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "day_cv_rmse_2d_deg": float(np.sqrt(np.mean(daily_mse))),
            "day_cv_nll_per_chunk": float(np.mean(daily_nll)),
            "mean_day_predictive_r2": float(np.nanmean([
                row["predictive_r2"] for row in daily_rows
                if row["model"] == model_name
            ])),
            "sigma_deg": fit["sigma_deg"], "converged": fit["converged"],
        })
    return {
        "schema": "static-distance-attractor-v1",
        "chunks": chunks,
        "fits": fits,
        "comparison": pd.DataFrame(comparison_rows).sort_values("day_cv_nll_per_chunk"),
        "daily_cv": pd.DataFrame(daily_rows),
        "cv_predictions": pd.DataFrame(prediction_rows),
        "fold_parameters": pd.DataFrame(fold_parameter_rows),
        "config": {"weighting": weighting, "cv": "leave-one-day-out"},
    }


def summarize_static_distance_attractor_model(model):
    print("Static distance-dependent attractor comparison")
    print(model["comparison"].to_string(index=False))
    fit = model["fits"]["linear_distance"]
    print("\nLinear-distance parameters")
    print(fit["parameters"].to_string(index=False))
    print("\nAttraction weights at the population-centered distances")
    print(fit["typical_weights"].to_string(index=False))
    print("\nDistance centers (deg)")
    print(pd.Series(fit["distance_centers"]).to_string())
    return fit["parameters"]


def plot_static_distance_attractor_model(model):
    import matplotlib.pyplot as plt

    fit = model["fits"]["linear_distance"]
    parameters = fit["parameters"].set_index("parameter")
    folds = model["fold_parameters"]
    folds = folds.loc[
        (folds["model"] == "linear_distance")
        & folds["parameter"].str.startswith("beta_distance_")
    ]
    names = list(_DISTANCE_ATTRACTORS)
    beta_names = [f"beta_distance_{name}_per_deg" for name in names]
    labels = ["Other target", "Reward", "Screen center"]
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    for index, (name, parameter) in enumerate(zip(names, beta_names)):
        values = folds.loc[folds["parameter"] == parameter, "estimate"].to_numpy(float)
        offsets = np.linspace(-0.09, 0.09, len(values)) if len(values) else np.array([])
        axes[0].scatter(index + offsets, values, color="#777777", alpha=.6, s=25)
        axes[0].plot(index, parameters.loc[parameter, "estimate"], "o", color="#0072B2", ms=8)
    axes[0].axhline(0, color="black", ls="--", lw=1)
    axes[0].set_xticks(range(3), labels, rotation=18, ha="right")
    axes[0].set_ylabel("Distance slope in log-weight per deg")
    axes[0].set_title("Linear distance moderation")

    typical = fit["typical_weights"].set_index("attractor").loc[list(_STATIC_ATTRACTORS)]
    axes[1].bar(range(4), typical["weight"], color="#56B4E9")
    axes[1].set_xticks(range(4), ["Tracked", "Other", "Reward", "Center"], rotation=18, ha="right")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Weight")
    axes[1].set_title("Weights at typical distances")

    comparison_order = [
        "constant_no_other", "linear_distance_no_other",
        "constant", "linear_distance",
    ]
    comparison = model["comparison"].set_index("model").loc[comparison_order]
    axes[2].bar(
        range(4), comparison["day_cv_nll_per_chunk"],
        color=["#BBBBBB", "#66C2A5", "#777777", "#009E73"],
    )
    axes[2].set_xticks(
        range(4),
        ["Constant\nno other", "Linear\nno other", "Constant\nfull", "Linear\nfull"],
    )
    axes[2].set_ylabel("Leave-one-day-out NLL per chunk")
    axes[2].set_title("Generalization to unseen days")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    return figure, axes


def plot_static_distance_goodness_of_fit(model, model_name="linear_distance"):
    """Plot held-out observed-versus-predicted gaze and day-level predictive R2."""
    import matplotlib.pyplot as plt

    predictions = model["cv_predictions"]
    predictions = predictions.loc[predictions["model"] == model_name].copy()
    if predictions.empty:
        raise ValueError(f"No held-out predictions were stored for {model_name!r}")
    daily = model["daily_cv"].loc[model["daily_cv"]["model"] == model_name].copy()
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    for axis, coordinate in zip(axes[:2], ("x", "y")):
        observed = predictions[f"observed_{coordinate}_deg"].to_numpy(float)
        predicted = predictions[f"predicted_{coordinate}_deg"].to_numpy(float)
        limits = np.nanpercentile(np.r_[observed, predicted], [0.5, 99.5])
        padding = max((limits[1] - limits[0]) * .04, .1)
        limits = [limits[0] - padding, limits[1] + padding]
        axis.hexbin(observed, predicted, gridsize=45, mincnt=1, cmap="viridis")
        axis.plot(limits, limits, "k--", lw=1)
        axis.set(xlim=limits, ylim=limits,
                 xlabel=f"Observed gaze {coordinate} (deg)",
                 ylabel=f"Held-out predicted gaze {coordinate} (deg)",
                 title=f"{coordinate.upper()} coordinate")
        axis.set_aspect("equal", adjustable="box")
    positions = np.arange(len(daily))
    axes[2].bar(positions, daily["predictive_r2"], color="#56B4E9")
    axes[2].axhline(0, color="black", ls="--", lw=1)
    axes[2].set_xticks(positions, [str(value).split("_")[-1] for value in daily["held_out_day"]],
                       rotation=55, ha="right")
    axes[2].set_ylabel("Predictive R-squared")
    axes[2].set_title("Generalization by held-out day")
    for axis in axes:
        axis.grid(alpha=.18)
    figure.suptitle(f"Held-out prediction quality: {model_name}")
    return figure, axes


def recover_static_distance_attractor_parameters(
    model, *, mode="range", n_parameter_sets=24, repetitions_per_set=2,
    parameter_ranges=None, n_repetitions=None, seed=1, n_jobs=12,
):
    """Recover full linear-model parameters over fitted or plausible true values."""
    from scipy.stats import qmc

    mode = str(mode).strip().lower()
    if mode not in {"range", "fitted"}:
        raise ValueError("mode must be 'range' or 'fitted'")
    if n_repetitions is not None:
        if mode == "fitted":
            repetitions_per_set = int(n_repetitions)
        else:
            n_parameter_sets = int(n_repetitions)
            repetitions_per_set = 1
    if n_parameter_sets < 1 or repetitions_per_set < 1:
        raise ValueError("n_parameter_sets and repetitions_per_set must be positive")
    chunks = _add_static_distances(model["chunks"]).reset_index(drop=True)
    truth_fit = model["fits"]["linear_distance"]
    parameter_names = truth_fit["parameters"]["parameter"].tolist()
    fitted_truth = truth_fit["parameters"].set_index("parameter")["estimate"]
    default_ranges = {
        "alpha_other": (-4.0, 0.0),
        "alpha_reward": (-4.0, 0.0),
        "alpha_center": (-4.0, 0.0),
        "beta_distance_other_per_deg": (-0.5, 0.5),
        "beta_distance_reward_per_deg": (-0.5, 0.5),
        "beta_distance_center_per_deg": (-0.5, 0.5),
    }
    if parameter_ranges is not None:
        unknown = set(parameter_ranges) - set(parameter_names)
        if unknown:
            raise ValueError(f"Unknown parameter ranges: {sorted(unknown)}")
        default_ranges.update(parameter_ranges)
    if mode == "fitted":
        truth_sets = np.asarray([fitted_truth.loc[parameter_names].to_numpy(float)])
    else:
        lower = np.asarray([default_ranges[name][0] for name in parameter_names], float)
        upper = np.asarray([default_ranges[name][1] for name in parameter_names], float)
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(lower >= upper):
            raise ValueError("Each parameter range must contain finite (lower, upper) values")
        design = qmc.LatinHypercube(d=len(parameter_names), seed=seed).random(n_parameter_sets)
        truth_sets = qmc.scale(design, lower, upper)

    locations = np.stack([
        chunks[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in _STATIC_ATTRACTORS
    ], axis=1)
    distances = chunks[[
        f"distance_{name}_deg" for name in _DISTANCE_ATTRACTORS
    ]].to_numpy(float)
    centers = np.asarray([
        truth_fit["distance_centers"][name] for name in _DISTANCE_ATTRACTORS
    ])
    jobs = [
        (set_index, repetition)
        for set_index in range(len(truth_sets))
        for repetition in range(repetitions_per_set)
    ]
    child_seeds = np.random.SeedSequence(seed + 7919).spawn(len(jobs))

    def recover_one(job_index, set_index, repetition):
        true_parameters = truth_sets[set_index]
        weights = _distance_weight_matrix(
            true_parameters, distances, centers, True, _DISTANCE_ATTRACTORS
        )
        mean_prediction = np.einsum("nk,nkd->nd", weights, locations)
        rng = np.random.default_rng(child_seeds[job_index])
        simulated = chunks.copy()
        simulated[["gaze_x", "gaze_y"]] = (
            mean_prediction +
            rng.normal(0.0, truth_fit["sigma_deg"], size=mean_prediction.shape)
        )
        recovered = _fit_static_distance_one(
            simulated, fit_distance=True, include_other=True,
            weighting=model["config"]["weighting"],
            centers=centers,
        )
        lookup = recovered["parameter_lookup"]
        return {
            "parameter_set": set_index + 1,
            "repetition": repetition + 1,
            "converged": recovered["converged"],
            **{f"true_{name}": value for name, value in zip(parameter_names, true_parameters)},
            **{f"recovered_{name}": lookup[name] for name in parameter_names},
        }

    if int(n_jobs) == 1:
        recovered_rows = [
            recover_one(job_index, set_index, repetition)
            for job_index, (set_index, repetition) in enumerate(jobs)
        ]
    else:
        from joblib import Parallel, delayed
        recovered_rows = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(recover_one)(job_index, set_index, repetition)
            for job_index, (set_index, repetition) in enumerate(jobs)
        )
    recovered = pd.DataFrame(recovered_rows)
    summary_rows = []
    for name in parameter_names:
        true_values = recovered[f"true_{name}"].to_numpy(float)
        values = recovered[f"recovered_{name}"].to_numpy(float)
        errors = values - true_values
        if np.std(true_values) > 0:
            calibration_slope, calibration_intercept = np.polyfit(true_values, values, 1)
            correlation = np.corrcoef(true_values, values)[0, 1]
        else:
            calibration_slope = calibration_intercept = correlation = np.nan
        summary_rows.append({
            "parameter": name,
            "true_min": float(np.min(true_values)),
            "true_max": float(np.max(true_values)),
            "bias": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "correlation": float(correlation),
            "calibration_intercept": float(calibration_intercept),
            "calibration_slope": float(calibration_slope),
        })
    return {
        "schema": "static-distance-attractor-recovery-v2",
        "mode": mode,
        "recovered": recovered,
        "summary": pd.DataFrame(summary_rows),
        "parameter_ranges": default_ranges,
        "n_parameter_sets": int(len(truth_sets)),
        "repetitions_per_set": int(repetitions_per_set),
        "n_repetitions": int(len(jobs)),
        "n_converged": int(recovered["converged"].sum()),
        "seed": int(seed),
    }


def plot_static_distance_parameter_recovery(recovery):
    """Plot generating versus recovered full-model parameters."""
    import matplotlib.pyplot as plt

    summary = recovery["summary"]
    recovered = recovery["recovered"]
    parameters = summary["parameter"].tolist()
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 8.0), constrained_layout=True)
    for axis, name in zip(axes.ravel(), parameters):
        true_values = recovered[f"true_{name}"].to_numpy(float)
        values = recovered[f"recovered_{name}"].to_numpy(float)
        limits = [min(true_values.min(), values.min()), max(true_values.max(), values.max())]
        padding = max((limits[1] - limits[0]) * .06, .02)
        limits = [limits[0] - padding, limits[1] + padding]
        axis.scatter(true_values, values, color="#0072B2", alpha=.45, s=22)
        axis.plot(limits, limits, "k--", lw=1)
        axis.set(xlim=limits, ylim=limits, xlabel="Generating value", ylabel="Recovered value")
        label = name.replace("beta_distance_", "beta ").replace("_per_deg", "").replace("alpha_", "alpha ")
        row = summary.loc[summary["parameter"] == name].iloc[0]
        axis.set_title(f"{label}\nr={row.correlation:.2f}, slope={row.calibration_slope:.2f}")
        axis.grid(alpha=.2)
    figure.suptitle(
        f"Full linear-attractor recovery across {recovery['n_parameter_sets']} parameter sets "
        f"({recovery['n_converged']}/{recovery['n_repetitions']} converged)"
    )
    return figure, axes


_DYNAMIC_ATTRACTORS = ("tracked", "other", "reward", "center")


def _dynamic_sample_weights(events, weighting):
    """Weights for saccade-level dynamic models only."""
    weighting = str(weighting).strip().lower()
    if weighting == "saccade":
        values = np.ones(len(events), float)
    elif weighting == "duration":
        values = events["duration_s"].to_numpy(float)
    elif weighting == "equal_day":
        counts = events.groupby("day_id")["day_id"].transform("size").to_numpy(float)
        values = 1.0 / counts
    else:
        raise ValueError("weighting must be 'saccade', 'duration', or 'equal_day'")
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Dynamic-model sample weights must be finite and positive")
    return values / np.mean(values)


def prepare_dynamic_attractor_range(
    data_root, prediction_root, animal, date_from, date_to=None, *,
    model="sm3", modeling_output_root=None, save_modeling_exports=True,
    include_pre_trials=True, background_noise_gt=0.0,
    transition_types=("maintain",), session=None,
    trial_from=None, trial_to=None, fail_fast=False,
    build_timing_risk_set=False, timing_options=None,
    **detection_options,
):
    """Detect latency-adjusted saccades across a range of experimental days."""
    import batch_sm

    aliases = {"ka": "kaki", "kaki": "kaki", "ly": "lychee", "lychee": "lychee"}
    animal_key = str(animal).strip().lower()
    if animal_key not in aliases:
        raise ValueError("animal must be ka/kaki or ly/lychee")
    animal_name = aliases[animal_key]
    date_from, date_to = _resolve_attractor_date_range(date_from, date_to)
    jobs = batch_sm.discover_sm_days(
        data_root, animals=(animal_name,), date_from=date_from, date_to=date_to
    )
    if jobs.empty:
        raise ValueError("No experimental days were found in the requested date range")
    if session is not None and len(jobs) != 1:
        raise ValueError(
            "session selects one chronological block from one day; set date_from "
            "and date_to explicitly to the same day; empty date_to selects all later dates"
        )
    if trial_from is not None and int(trial_from) < 1:
        raise ValueError("trial_from must be at least 1")
    if trial_to is not None and int(trial_to) < 1:
        raise ValueError("trial_to must be at least 1")
    if (
        trial_from is not None and trial_to is not None
        and int(trial_from) > int(trial_to)
    ):
        raise ValueError("trial_from cannot exceed trial_to")
    tables, timing_tables, report = [], [], []
    allowed = set(transition_types) if transition_types is not None else None
    for index, job in jobs.iterrows():
        date = str(job.date)
        print(f"[dynamic {index + 1}/{len(jobs)}] {animal_name} {date}")
        try:
            prediction_file = find_attractor_predictions(
                prediction_root, animal_name, date, model=model
            )
            if session is None:
                prepared_day = prepare_attractor_day(
                    data_root, animal_name, date, prediction_file,
                    save_modeling_exports=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )
                all_events = detect_attractor_day_saccades(
                    prepared_day, **detection_options
                )
                if build_timing_risk_set:
                    timing_tables.append(build_saccade_timing_risk_set_day(
                        prepared_day, all_events=all_events,
                        **dict(timing_options or {}),
                    ))
                events = all_events
            else:
                session_number = int(session)
                ex_path = sessionio.select_session_file(
                    data_root, animal_name, date, session_number
                )
                prepared = prepare_attractor_data(
                    ex_path, prediction_file, block=session_number,
                    save_modeling_export=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )
                all_events = detect_attractor_saccades(
                    prepared, **detection_options
                )
                all_events["animal"] = animal_name
                all_events["date"] = date
                if build_timing_risk_set:
                    timing_tables.append(build_saccade_timing_risk_set(
                        prepared, all_events=all_events,
                        animal=animal_name, date=date,
                        **dict(timing_options or {}),
                    ))
                events = all_events
                events["animal"] = animal_name
                events["date"] = date
            if allowed is not None:
                events = events.loc[events["transition_type"].isin(allowed)].copy()
            if trial_from is not None:
                events = events.loc[events["trial"] >= int(trial_from)].copy()
            if trial_to is not None:
                events = events.loc[events["trial"] <= int(trial_to)].copy()
            if events.empty:
                raise ValueError(
                    "No saccades passed the requested transition/trial filters"
                )
            events["day_id"] = f"{animal_name}_{date}"
            tables.append(events)
            report.append({
                "animal": animal_name, "date": date, "status": "loaded",
                "n_blocks": int(events["block"].nunique()),
                "n_trials": int(events[["block", "trial"]].drop_duplicates().shape[0]),
                "n_saccades": int(len(events)), "error": "",
            })
        except Exception as exc:
            report.append({
                "animal": animal_name, "date": date, "status": "failed",
                "n_blocks": 0, "n_trials": 0, "n_saccades": 0,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            if fail_fast:
                raise
    if not tables:
        raise ValueError("No requested days produced usable dynamic-attractor saccades")
    events = pd.concat(tables, ignore_index=True)
    events["range_event_id"] = np.arange(1, len(events) + 1)
    result = {
        "schema": "dynamic-attractor-range-v1", "animal": animal_name,
        "date_from": str(date_from),
        "date_to": str(jobs.iloc[-1].date) if date_to is None else str(date_to),
        "events": events, "report": pd.DataFrame(report),
        "session": None if session is None else int(session),
        "trial_from": None if trial_from is None else int(trial_from),
        "trial_to": None if trial_to is None else int(trial_to),
        "saccade_detector_config": events.attrs.get("saccade_detector_config"),
        "saccade_detector_signature": str(events["saccade_detector_signature"].iloc[0]),
    }
    if build_timing_risk_set:
        if not timing_tables:
            raise ValueError("No requested days produced a timing risk set")
        risk = pd.concat(timing_tables, ignore_index=True)
        if trial_from is not None:
            risk = risk.loc[risk["trial"] >= int(trial_from)].copy()
        if trial_to is not None:
            risk = risk.loc[risk["trial"] <= int(trial_to)].copy()
        if risk.empty:
            raise ValueError("No timing-risk rows passed the requested trial filters")
        risk["risk_row_id"] = np.arange(1, len(risk) + 1)
        result["timing_risk_set"] = risk
    return result


def _add_dynamic_geometry(events):
    required={
        *(f"{name}_{coordinate}" for name in ("end",)+_DYNAMIC_ATTRACTORS
          for coordinate in ("x","y")),
        *(f"dynamic_distance_{name}_deg" for name in _DYNAMIC_ATTRACTORS),
        "day_id",
    }
    if required.issubset(events.columns):
        return events.copy()
    events = events.copy()
    for coordinate in ("x", "y"):
        events[f"end_{coordinate}"] = events[f"start_{coordinate}"] + events[f"d{coordinate}"]
        events[f"tracked_{coordinate}"] = events[f"start_{coordinate}"] + events[f"tracked_d{coordinate}"]
        events[f"other_{coordinate}"] = events[f"start_{coordinate}"] + events[f"other_d{coordinate}"]
        events[f"reward_{coordinate}"] = events[f"start_{coordinate}"] + events[f"reward_d{coordinate}"]
        events[f"center_{coordinate}"] = 0.0
    origin = events[["start_x", "start_y"]].to_numpy(float)
    for name in _DYNAMIC_ATTRACTORS:
        location = events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        events[f"dynamic_distance_{name}_deg"] = np.linalg.norm(location - origin, axis=1)
    if "day_id" not in events:
        if {"animal", "date"}.issubset(events.columns):
            events["day_id"] = events["animal"].astype(str) + "_" + events["date"].astype(str)
        else:
            events["day_id"] = "day1"
    return events


def _dynamic_weight_matrix(parameters, distances, centers, fit_distance, active_attractors):
    active_attractors = tuple(active_attractors)
    columns = np.asarray([_DYNAMIC_ATTRACTORS.index(name) for name in active_attractors])
    n_active = len(active_attractors)
    alpha = np.asarray(parameters[:n_active], float)
    beta = np.asarray(parameters[n_active:], float) if fit_distance else np.zeros(n_active)
    active_logits = alpha[None, :] + (
        distances[:, columns] - centers[None, columns]
    ) * beta[None, :]
    # Column zero is pre-saccadic gaze ('stay'), with reference logit zero.
    logits = np.full((len(distances), 1 + len(_DYNAMIC_ATTRACTORS)), -np.inf)
    logits[:, 0] = 0.0
    for column, name in enumerate(active_attractors):
        logits[:, 1 + _DYNAMIC_ATTRACTORS.index(name)] = active_logits[:, column]
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def _fit_dynamic_attractor_one(
    events, *, fit_distance, include_other=True, weighting="saccade",
    centers=None, active_attractors=None,
):
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[events[[f"{name}_x", f"{name}_y"]].to_numpy(float) for name in _DYNAMIC_ATTRACTORS],
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in _DYNAMIC_ATTRACTORS
    ]].to_numpy(float, copy=True)
    sample_weight = _dynamic_sample_weights(events, weighting)
    finite = (
        np.all(np.isfinite(locations), axis=(1, 2))
        & np.all(np.isfinite(endpoint), axis=1)
        & np.all(np.isfinite(distances), axis=1)
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    events = events.loc[finite].reset_index(drop=True)
    locations, endpoint = locations[finite], endpoint[finite]
    distances, sample_weight = distances[finite], sample_weight[finite]
    if len(endpoint) < 10:
        raise ValueError("Too few finite saccades for dynamic-attractor fitting")
    if centers is None:
        centers = np.asarray([
            np.average(distances[:, column], weights=sample_weight)
            for column in range(distances.shape[1])
        ])
    else:
        centers = np.asarray(centers, float)
    active = (
        _DYNAMIC_ATTRACTORS if include_other
        else ("tracked", "reward", "center")
    ) if active_attractors is None else tuple(active_attractors)
    if not active or len(set(active)) != len(active):
        raise ValueError("active_attractors must be non-empty and unique")
    unknown = set(active).difference(_DYNAMIC_ATTRACTORS)
    if unknown:
        raise ValueError(f"Unknown dynamic attractors: {sorted(unknown)}")
    n_active = len(active)

    def objective(parameters):
        weights = _dynamic_weight_matrix(parameters, distances, centers, fit_distance, active)
        prediction = np.einsum("nk,nkd->nd", weights, locations)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        return float(np.average(squared, weights=sample_weight))

    base_alphas = np.full(n_active, -1.5)
    starts = [base_alphas, np.zeros(n_active), np.full(n_active, -3.0)]
    if fit_distance:
        starts = [
            np.r_[alpha, np.full(n_active, slope)]
            for alpha in starts for slope in (0.0, -0.1, 0.1)
        ]
    bounds = [(-12, 12)] * n_active + ([(-2, 2)] * n_active if fit_distance else [])
    results = [minimize(objective, start, method="L-BFGS-B", bounds=bounds) for start in starts]
    result = min(results, key=lambda item: float(item.fun))
    parameters = np.asarray(result.x, float)
    weights = _dynamic_weight_matrix(parameters, distances, centers, fit_distance, active)
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(np.average(squared, weights=sample_weight) / 2), 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    typical = _dynamic_weight_matrix(
        parameters, centers[None, :], centers, fit_distance, active
    )[0]
    names = [f"alpha_{name}" for name in active]
    if fit_distance:
        names += [f"beta_distance_{name}_per_deg" for name in active]
    return {
        "fit_distance": bool(fit_distance),
        "include_other": "other" in active,
        "active_attractors": tuple(active),
        "parameters": pd.DataFrame({"parameter": names, "estimate": parameters}),
        "parameter_lookup": dict(zip(names, parameters)),
        "distance_centers": dict(zip(_DYNAMIC_ATTRACTORS, centers)),
        "typical_weights": pd.DataFrame({
            "attractor": ("stay",) + _DYNAMIC_ATTRACTORS, "weight": typical,
        }),
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=sample_weight))),
        "nll_per_saccade": float(np.average(nll, weights=sample_weight)),
        "converged": bool(result.success), "message": str(result.message),
        "n_saccades": int(len(endpoint)), "n_days": int(events["day_id"].nunique()),
    }


def _predict_dynamic_attractor(events, fit, weighting):
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[events[[f"{name}_x", f"{name}_y"]].to_numpy(float) for name in _DYNAMIC_ATTRACTORS],
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[f"dynamic_distance_{name}_deg" for name in _DYNAMIC_ATTRACTORS]].to_numpy(float)
    centers = np.asarray([fit["distance_centers"][name] for name in _DYNAMIC_ATTRACTORS])
    parameters = fit["parameters"]["estimate"].to_numpy(float)
    weights = _dynamic_weight_matrix(
        parameters, distances, centers, fit["fit_distance"], fit["active_attractors"]
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    stay_squared = np.sum((endpoint - locations[:, 0]) ** 2, axis=1)
    sigma2 = max(fit["sigma_deg"] ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    return squared, stay_squared, nll, _dynamic_sample_weights(events, weighting), prediction


def _fit_dynamic_cv_fold(
    events,cv_labels,held_out_unit,cv_method,model_name,
    fit_distance,active_attractors,weighting,
):
    """Fit and score one independent dynamic-attractor CV split."""
    selected=cv_labels==held_out_unit
    train=events.loc[~selected].reset_index(drop=True)
    test=events.loc[selected].reset_index(drop=True)
    held_out_label=(str(held_out_unit) if cv_method=="leave-one-day-out"
                    else f"fold_{int(held_out_unit)}")
    with threadpool_limits(limits=1):
        fold_fit=_fit_dynamic_attractor_one(
            train,fit_distance=fit_distance,weighting=weighting,
            active_attractors=active_attractors,
        )
        squared,stay_squared,nll,weight,prediction=_predict_dynamic_attractor(
            test,fold_fit,weighting,
        )
    # Geometry was computed once before CV; slicing retains these columns.
    train_weight=_dynamic_sample_weights(train,weighting)
    train_endpoints=train[["end_x","end_y"]].to_numpy(float)
    train_displacements=train[["dx","dy"]].to_numpy(float)
    mean_train_endpoint=np.average(train_endpoints,axis=0,weights=train_weight)
    mean_train_displacement=np.average(train_displacements,axis=0,weights=train_weight)
    endpoint=test[["end_x","end_y"]].to_numpy(float)
    displacement=test[["dx","dy"]].to_numpy(float)
    endpoint_baseline_squared=np.sum((endpoint-mean_train_endpoint)**2,axis=1)
    displacement_baseline_squared=np.sum(
        (displacement-mean_train_displacement)**2,axis=1
    )
    mse=float(np.average(squared,weights=weight))
    stay_mse=float(np.average(stay_squared,weights=weight))
    endpoint_baseline_mse=float(np.average(endpoint_baseline_squared,weights=weight))
    displacement_baseline_mse=float(np.average(
        displacement_baseline_squared,weights=weight
    ))
    nll_mean=float(np.average(nll,weights=weight))
    daily_row={
        "model":model_name,"held_out_day":held_out_label,
        "n_saccades":len(test),"rmse_2d_deg":np.sqrt(mse),
        "stay_baseline_rmse_2d_deg":np.sqrt(stay_mse),
        "endpoint_predictive_r2":(
            1-mse/endpoint_baseline_mse if endpoint_baseline_mse>0 else np.nan
        ),
        "displacement_predictive_r2":(
            1-mse/displacement_baseline_mse
            if displacement_baseline_mse>0 else np.nan
        ),
        "fraction_displacement_error_explained_vs_stay":(
            1-mse/stay_mse if stay_mse>0 else np.nan
        ),
        "nll_per_saccade":nll_mean,
    }
    prediction_table=pd.DataFrame({
        "model":model_name,"held_out_day":held_out_label,
        "observed_x_deg":endpoint[:,0],"observed_y_deg":endpoint[:,1],
        "predicted_x_deg":prediction[:,0],"predicted_y_deg":prediction[:,1],
        "error_2d_deg":np.sqrt(squared),
    })
    parameter_table=fold_fit["parameters"].copy()
    parameter_table.insert(0,"held_out_day",held_out_label)
    parameter_table.insert(0,"model",model_name)
    parameter_table["converged"]=fold_fit["converged"]
    return {
        "mse":mse,"stay_mse":stay_mse,
        "endpoint_baseline_mse":endpoint_baseline_mse,
        "displacement_baseline_mse":displacement_baseline_mse,
        "nll_mean":nll_mean,"daily_row":daily_row,
        "prediction_table":prediction_table,"parameter_table":parameter_table,
    }


def fit_dynamic_distance_attractor_model(
    events, *, weighting="saccade", n_jobs=12, model_specifications=None,
):
    """Fit configurable convex endpoint models with leave-one-day-out CV."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    days = pd.unique(events["day_id"])
    if len(days) >= 2:
        cv_labels = events["day_id"].to_numpy()
        cv_units = list(days)
        cv_method = "leave-one-day-out"
    else:
        n_groups = len(np.unique(_event_clusters(events)))
        if n_groups < 2:
            raise ValueError("Dynamic model requires at least two trials for validation")
        cv_labels = _group_folds(events, min(5, n_groups), seed=1)
        cv_units = list(np.unique(cv_labels))
        cv_method = "held-out-trial-folds"
    if model_specifications is None:
        model_specifications = {
            "constant_no_center": {
                "fit_distance": False,
                "active_attractors": ("tracked", "other", "reward"),
            },
            "linear_distance_no_center": {
                "fit_distance": True,
                "active_attractors": ("tracked", "other", "reward"),
            },
            "constant": {
                "fit_distance": False,
                "active_attractors": _DYNAMIC_ATTRACTORS,
            },
            "linear_distance": {
                "fit_distance": True,
                "active_attractors": _DYNAMIC_ATTRACTORS,
            },
        }
    specifications = {}
    for model_name, specification in model_specifications.items():
        fit_distance = bool(specification["fit_distance"])
        active = tuple(specification["active_attractors"])
        if not active or len(set(active)) != len(active):
            raise ValueError(
                f"{model_name}: active_attractors must be non-empty and unique"
            )
        unknown = set(active).difference(_DYNAMIC_ATTRACTORS)
        if unknown:
            raise ValueError(
                f"{model_name}: unknown attractors {sorted(unknown)}"
            )
        specifications[str(model_name)] = (fit_distance, active)
    fits, comparisons, daily_rows, fold_rows, prediction_rows = {}, [], [], [], []
    if not isinstance(n_jobs,(int,np.integer)) or int(n_jobs)==0:
        raise ValueError("n_jobs must be a nonzero integer")
    n_jobs=int(n_jobs)
    for model_name, (fit_distance, active_attractors) in specifications.items():
        with threadpool_limits(limits=1):
            fit = _fit_dynamic_attractor_one(
                events, fit_distance=fit_distance, weighting=weighting,
                active_attractors=active_attractors,
            )
        fits[model_name] = fit
        workers=(min(n_jobs,len(cv_units)) if n_jobs>0 else n_jobs)
        jobs=(
            [_fit_dynamic_cv_fold(
                events,cv_labels,unit,cv_method,model_name,
                fit_distance,active_attractors,weighting,
             ) for unit in cv_units]
            if workers==1 else
            Parallel(n_jobs=workers,prefer="threads")(
                delayed(_fit_dynamic_cv_fold)(
                    events,cv_labels,unit,cv_method,model_name,
                    fit_distance,active_attractors,weighting,
                ) for unit in cv_units
            )
        )
        day_mse=[job["mse"] for job in jobs]
        day_stay_mse=[job["stay_mse"] for job in jobs]
        day_endpoint_baseline_mse=[job["endpoint_baseline_mse"] for job in jobs]
        day_displacement_baseline_mse=[job["displacement_baseline_mse"] for job in jobs]
        day_nll=[job["nll_mean"] for job in jobs]
        daily_rows.extend(job["daily_row"] for job in jobs)
        prediction_rows.extend(job["prediction_table"] for job in jobs)
        fold_rows.extend(job["parameter_table"] for job in jobs)
        comparisons.append({
            "model": model_name, "n_days": len(days), "n_saccades": len(events),
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "day_cv_rmse_2d_deg": float(np.sqrt(np.mean(day_mse))),
            "day_cv_nll_per_saccade": float(np.mean(day_nll)),
            "day_cv_endpoint_predictive_r2": float(
                1 - np.mean(day_mse) / np.mean(day_endpoint_baseline_mse)
            ),
            "day_cv_displacement_predictive_r2": float(
                1 - np.mean(day_mse) / np.mean(day_displacement_baseline_mse)
            ),
            "day_cv_fraction_displacement_error_explained_vs_stay": float(
                1 - np.mean(day_mse) / np.mean(day_stay_mse)
            ),
            "sigma_deg": fit["sigma_deg"], "converged": fit["converged"],
        })
    return {
        "schema": "dynamic-distance-attractor-v1", "events": events, "fits": fits,
        "comparison": pd.DataFrame(comparisons).sort_values("day_cv_nll_per_saccade"),
        "daily_cv": pd.DataFrame(daily_rows),
        "fold_parameters":pd.concat(fold_rows,ignore_index=True),
        "cv_predictions":pd.concat(prediction_rows,ignore_index=True),
        "config": {"weighting": weighting, "distance_reference": "pre_saccadic_gaze",
                   "cv": cv_method, "transition_types": ["maintain"],
                   "n_jobs":n_jobs,"parallel_axis":"cv_units_within_model",
                   "geometry_precomputed":True,
                   "model_specifications": {
                       name: {
                           "fit_distance": fit_distance,
                           "active_attractors": active,
                       }
                       for name, (fit_distance, active) in specifications.items()
                   }},
    }


def summarize_dynamic_distance_attractor_model(model):
    print("Dynamic convex saccade-endpoint comparison")
    print(model["comparison"].to_string(index=False))
    fit = model["fits"]["linear_distance"]
    print("\nFull linear-distance parameters")
    print(fit["parameters"].to_string(index=False))
    print("\nWeights at centered distances")
    print(fit["typical_weights"].to_string(index=False))
    return fit["parameters"]


def compare_dynamic_attractor_models(
    model, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Compare nested dynamic models using paired held-out-day NLL.

    Negative deltas favor the more complex model. The complex model is selected
    only when the complete paired-bootstrap interval is below zero; otherwise
    the prespecified simpler model is retained.
    """
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be at least one")
    labels = {
        "linear_distance": "Full linear",
        "constant": "Full constant",
        "linear_distance_no_center": "Linear, no center",
    }
    daily = model["daily_cv"].loc[
        lambda frame: frame["model"].isin(labels)
    ].copy()
    daily["model_label"] = daily["model"].map(labels)
    daily_nll = daily.pivot(
        index="held_out_day", columns="model_label",
        values="nll_per_saccade",
    ).reindex(columns=list(labels.values()))
    summary = pd.DataFrame({
        "mean_nll_per_saccade": daily_nll.mean(),
        "sd_across_days": daily_nll.std(ddof=1),
        "n_days": daily_nll.notna().sum().astype(int),
    }).sort_values("mean_nll_per_saccade")
    summary.index.name = "model"
    summary = summary.reset_index()

    comparisons = (
        ("Distance effect", "Full linear", "Full constant"),
        (
            "Screen-center contribution", "Full linear",
            "Linear, no center",
        ),
    )
    rng = np.random.default_rng(random_state)
    alpha = (1 - float(confidence)) / 2
    rows = []
    for comparison, complex_name, simple_name in comparisons:
        differences = (
            daily_nll[complex_name] - daily_nll[simple_name]
        ).dropna().to_numpy(float)
        if len(differences) < 2:
            raise ValueError(
                f"{comparison} requires at least two paired held-out units"
            )
        draw_indices = rng.integers(
            0, len(differences), size=(int(n_bootstrap), len(differences))
        )
        draw_means = differences[draw_indices].mean(axis=1)
        lower, upper = np.quantile(draw_means, [alpha, 1 - alpha])
        mean_delta = float(differences.mean())
        complex_supported = bool(upper < 0)
        rows.append({
            "comparison": comparison,
            "complex_model": complex_name,
            "simpler_model": simple_name,
            "mean_delta_nll_per_saccade": mean_delta,
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "predictive_density_ratio_complex_vs_simple": float(
                np.exp(-mean_delta)
            ),
            "n_paired_days": int(len(differences)),
            "decision": (
                f"Prefer {complex_name}"
                if complex_supported else f"Prefer {simple_name}"
            ),
            "complex_model_supported": complex_supported,
        })
    return {
        "summary": summary,
        "paired_daily_nll": daily_nll.reset_index(),
        "decisions": pd.DataFrame(rows),
        "config": {
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap),
            "random_state": random_state,
            "primary_metric": "held-out NLL per saccade",
            "rule": "prefer complex only when paired CI is entirely below zero",
        },
    }


def plot_dynamic_distance_attractor_model(
    model, *, distance_style="points", weight_style="bars",
    bar_variability="sd", bar_show_points=True, parameter_style=None,
    panels=("distance", "weights", "comparison"),
    distance_attractors=None,
    distance_point_size=10,
    remove_top_right_spines=False,
):
    """Plot distance slopes, endpoint weights, and held-out model quality.

    Styles can independently be ``'bars'``, ``'points'``, or ``'boxplot'``.
    Bars show SD or SEM across leave-one-day-out estimates by default.
    ``parameter_style`` is retained as a backward-compatible override of both.
    ``distance_attractors`` can hide selected slopes from the moderation panel
    without changing the attractors displayed in the weights panel.
    """
    import matplotlib.pyplot as plt

    if parameter_style is not None:
        distance_style = weight_style = parameter_style
    valid_styles = {"bars", "points", "boxplot"}
    if distance_style not in valid_styles or weight_style not in valid_styles:
        raise ValueError("plot styles must be 'bars', 'points', or 'boxplot'")
    if bar_variability not in {"sd", "sem", "none", None}:
        raise ValueError("bar_variability must be 'sd', 'sem', or 'none'")
    panels = tuple(panels)
    allowed_panels = {"distance", "weights", "comparison"}
    if not panels or len(set(panels)) != len(panels):
        raise ValueError("panels must be non-empty and unique")
    if set(panels).difference(allowed_panels):
        raise ValueError(
            "panels may contain only 'distance', 'weights', and 'comparison'"
        )
    fit = model["fits"]["linear_distance"]
    parameters = fit["parameters"].set_index("parameter")
    names = list(fit["active_attractors"])
    if distance_attractors is None:
        distance_names = names
    else:
        distance_names = list(distance_attractors)
        unknown = set(distance_names).difference(names)
        if unknown:
            raise ValueError(
                "distance_attractors contains inactive attractors: "
                + ", ".join(sorted(unknown))
            )
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.4 * len(panels), 4.2),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    panel_axes = dict(zip(panels, axes))
    slope_names = [
        f"beta_distance_{name}_per_deg" for name in distance_names
    ]
    slope_estimates = np.asarray([
        parameters.loc[name, "estimate"] for name in slope_names
    ], float)
    folds = model["fold_parameters"].query("model == 'linear_distance'")
    slope_folds = folds.pivot(
        index="held_out_day", columns="parameter", values="estimate"
    ).reindex(columns=slope_names).to_numpy(float)

    def draw_parameter_panel(
        axis, estimates, fold_values, style, color, point_size=8,
    ):
        positions = np.arange(len(estimates))
        finite_columns = [
            values[np.isfinite(values)] for values in fold_values.T
        ] if fold_values.ndim == 2 else [np.array([])] * len(estimates)
        if style == "bars":
            variability = np.asarray([
                np.std(values, ddof=1) if len(values) > 1 else 0.0
                for values in finite_columns
            ])
            if bar_variability == "sem":
                variability = np.asarray([
                    value / np.sqrt(len(values)) if len(values) else 0.0
                    for value, values in zip(variability, finite_columns)
                ])
            yerr = None if bar_variability in {"none", None} else variability
            axis.bar(
                positions, estimates, color=color, yerr=yerr, capsize=3,
                error_kw={"ecolor": "#555555", "elinewidth": 1.1},
            )
            if bar_show_points:
                for position, values in enumerate(finite_columns):
                    offsets = np.linspace(-0.10, 0.10, len(values))
                    axis.scatter(
                        position + offsets, values, color="#777777",
                        edgecolor="white", linewidth=0.35, alpha=0.7,
                        s=22, zorder=3,
                    )
        elif style == "points":
            for position, (estimate, values) in enumerate(zip(
                estimates, finite_columns
            )):
                offsets = np.linspace(-0.10, 0.10, len(values))
                axis.scatter(
                    position + offsets, values, color="#888888", alpha=0.55,
                    s=0.375 * point_size ** 2, zorder=2,
                )
                axis.plot(
                    position, estimate, "o", color="#0072B2",
                    ms=point_size,
                    zorder=3,
                )
        else:
            available = [values if len(values) else np.array([np.nan])
                         for values in finite_columns]
            boxes = axis.boxplot(
                available, positions=positions, widths=0.55,
                patch_artist=True, showfliers=True,
            )
            for box in boxes["boxes"]:
                box.set(facecolor="#DDDDDD", edgecolor="#666666")
            for element in ("whiskers", "caps", "medians"):
                for artist in boxes[element]:
                    artist.set(color="#666666")
            axis.plot(
                positions, estimates, "o", color="#0072B2", ms=7,
                linestyle="none", zorder=3,
            )

    if "distance" in panel_axes:
        distance_axis = panel_axes["distance"]
        draw_parameter_panel(
            distance_axis, slope_estimates, slope_folds, distance_style,
            "#0072B2", point_size=distance_point_size,
        )
        distance_axis.axhline(0, color="black", ls="--", lw=1)
        distance_axis.set_xticks(
            range(len(distance_names)), distance_names, rotation=20, ha="right"
        )
        distance_axis.set_ylabel("Log-weight change per degree")
        distance_axis.set_title("Distance moderation")
    typical = fit["typical_weights"].loc[
        lambda frame: frame["attractor"].isin(("stay",) + tuple(names))
    ].reset_index(drop=True)
    alpha_names = [f"alpha_{name}" for name in names]
    fold_probabilities = []
    for _, group in folds.groupby("held_out_day", sort=False):
        lookup = group.set_index("parameter")["estimate"]
        if not all(name in lookup.index for name in alpha_names):
            continue
        logits = np.r_[0.0, [lookup.loc[name] for name in alpha_names]]
        logits -= np.max(logits)
        probabilities = np.exp(logits)
        fold_probabilities.append(probabilities / probabilities.sum())
    fold_probabilities = np.asarray(fold_probabilities, float)
    if not len(fold_probabilities):
        fold_probabilities = np.empty((0, len(typical)))
    if "weights" in panel_axes:
        weight_axis = panel_axes["weights"]
        draw_parameter_panel(
            weight_axis, typical["weight"].to_numpy(float),
            fold_probabilities, weight_style, "#56B4E9",
        )
        weight_axis.set_xticks(
            range(len(typical)), typical["attractor"], rotation=20, ha="right"
        )
        weight_axis.set_ylabel("Endpoint weight")
        weight_axis.set_title("Weights at typical distances")
    preferred_order = [
        "constant_no_center", "linear_distance_no_center",
        "constant", "linear_distance",
    ]
    available = list(model["comparison"]["model"])
    order = [name for name in preferred_order if name in available]
    order += [name for name in available if name not in order]
    comparison = model["comparison"].set_index("model").loc[order]
    labels = {
        "constant_no_center": "Constant\nno center",
        "linear_distance_no_center": "Linear\nno center",
        "constant": "Constant\nfull",
        "linear_distance": "Linear\nfull",
    }
    colors = ["#BBBBBB", "#66C2A5", "#777777", "#009E73"]
    if "comparison" in panel_axes:
        comparison_axis = panel_axes["comparison"]
        comparison_axis.bar(
            range(len(order)), comparison["day_cv_nll_per_saccade"],
            color=[colors[index % len(colors)] for index in range(len(order))],
        )
        comparison_axis.set_xticks(
            range(len(order)),
            [labels.get(name, name.replace("_", "\n")) for name in order],
        )
        comparison_axis.set_ylabel("Held-out NLL per saccade")
        comparison_axis.set_title("Unseen-day prediction")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return figure, axes


def plot_dynamic_distance_goodness_of_fit(model, model_name="linear_distance"):
    import matplotlib.pyplot as plt

    predictions = model["cv_predictions"].query("model == @model_name")
    daily = model["daily_cv"].query("model == @model_name")
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    for axis, coordinate in zip(axes[:2], ("x", "y")):
        observed = predictions[f"observed_{coordinate}_deg"].to_numpy(float)
        predicted = predictions[f"predicted_{coordinate}_deg"].to_numpy(float)
        limits = np.nanpercentile(np.r_[observed, predicted], [.5, 99.5])
        pad = max(np.ptp(limits) * .04, .1); limits = [limits[0] - pad, limits[1] + pad]
        axis.hexbin(observed, predicted, gridsize=45, mincnt=1, cmap="viridis")
        axis.plot(limits, limits, "k--", lw=1)
        axis.set(xlim=limits, ylim=limits, xlabel=f"Observed endpoint {coordinate} (deg)",
                 ylabel=f"Held-out predicted endpoint {coordinate} (deg)", title=f"{coordinate.upper()} endpoint")
        axis.set_aspect("equal", adjustable="box")
    positions = np.arange(len(daily), dtype=float)
    width = .25
    metrics = [
        ("endpoint_predictive_r2", "Endpoint R-squared", "#0072B2"),
        ("displacement_predictive_r2", "Displacement R-squared", "#009E73"),
        ("fraction_displacement_error_explained_vs_stay", "Improvement vs stay", "#E69F00"),
    ]
    for offset, (column, label, color) in zip((-width, 0, width), metrics):
        axes[2].bar(positions + offset, daily[column], width=width, color=color, label=label)
    axes[2].axhline(0, color="black", ls="--", lw=1)
    axes[2].set_xticks(positions, [str(day).split("_")[-1] for day in daily["held_out_day"]], rotation=55, ha="right")
    axes[2].set_ylabel("Held-out fit metric"); axes[2].set_title("Held-out days")
    axes[2].legend(frameon=False, fontsize=8)
    for axis in axes: axis.grid(alpha=.18)
    return figure, axes


# ---------------------------------------------------------------------------
# Symmetric target pull during stable nontracking (N -> N) episodes

_NONTRACKING_MODELS = {
    "no_target": (False, False),
    "symmetric_constant_target": (True, False),
    "symmetric_linear_target": (True, True),
}


def _add_nontracking_geometry(events):
    events = events.copy()
    for coordinate in ("x", "y"):
        events[f"end_{coordinate}"] = (
            events[f"start_{coordinate}"] + events[f"d{coordinate}"]
        )
        for name, source in (
            ("target1", "target1"), ("target2", "target2"),
            ("reward", "reward"), ("center", "center"),
        ):
            events[f"{name}_{coordinate}"] = (
                events[f"start_{coordinate}"]
                + events[f"{source}_d{coordinate}"]
            )
    origin = events[["start_x", "start_y"]].to_numpy(float)
    for name in ("target1", "target2", "reward", "center"):
        location = events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        events[f"nontracking_distance_{name}_deg"] = np.linalg.norm(
            location - origin, axis=1
        )
    return events


def order_targets_left_right(events):
    """Return events with independent dynamic attractors ordered left/right.

    Target locations are the latency-adjusted locations already stored in the
    event table.  The left target is the one with the smaller horizontal
    coordinate on that saccade; target identity is allowed to swap over time.
    For compatibility with the general dynamic-gain fitter, left is stored in
    the internal ``tracked`` fields and right in ``other``.  Explicit
    ``target_left``/``target_right`` fields and configuration labels preserve
    the intended interpretation.
    """
    result = _add_nontracking_geometry(events).reset_index(drop=True)
    target1_x = result["target1_x"].to_numpy(float)
    target2_x = result["target2_x"].to_numpy(float)
    finite = np.isfinite(target1_x) & np.isfinite(target2_x)
    if not np.all(finite):
        result = result.loc[finite].reset_index(drop=True)
        target1_x = result["target1_x"].to_numpy(float)
        target2_x = result["target2_x"].to_numpy(float)
    target1_is_left = target1_x <= target2_x
    for coordinate in ("x", "y"):
        target1 = result[f"target1_{coordinate}"].to_numpy(float)
        target2 = result[f"target2_{coordinate}"].to_numpy(float)
        left = np.where(target1_is_left, target1, target2)
        right = np.where(target1_is_left, target2, target1)
        result[f"target_left_{coordinate}"] = left
        result[f"target_right_{coordinate}"] = right
        result[f"tracked_{coordinate}"] = left
        result[f"other_{coordinate}"] = right
        start = result[f"start_{coordinate}"].to_numpy(float)
        result[f"tracked_d{coordinate}"] = left - start
        result[f"other_d{coordinate}"] = right - start
    result["target_left_original_state"] = np.where(target1_is_left, 1, 2)
    result["target_right_original_state"] = np.where(target1_is_left, 2, 1)
    result["target_ordering"] = "instantaneous_horizontal_position"
    return result


def order_targets_segment_fixed_left_right(events):
    """Assign stable left/right target identities within each state segment.

    The target to the left at the first eligible saccade of a confidence-
    qualified state segment remains ``segment_left`` until that segment ends,
    even if the physical targets subsequently cross.  Segment boundaries are
    defined by day, block, trial, and ``state_segment_id_local``. Events that
    do not belong to a qualified segment retain instantaneous left/right
    ordering so the all-saccade sample is preserved.

    For compatibility with the general dynamic-gain fitter, segment-left is
    stored in the internal ``tracked`` fields and segment-right in ``other``;
    no tracked-target identity is used in choosing either component.
    """
    result = _add_nontracking_geometry(events).reset_index(drop=True)
    required = {
        "day_id", "block", "trial", "state_segment_id_local",
        "start_time_s", "target1_x", "target2_x",
    }
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(
            "Segment-fixed target ordering is missing columns: "
            + ", ".join(sorted(missing))
        )
    target1_x = result["target1_x"].to_numpy(float)
    target2_x = result["target2_x"].to_numpy(float)
    finite_targets = np.isfinite(target1_x) & np.isfinite(target2_x)
    if not np.all(finite_targets):
        result = result.loc[finite_targets].reset_index(drop=True)
        target1_x = result["target1_x"].to_numpy(float)
        target2_x = result["target2_x"].to_numpy(float)
    target1_is_left = target1_x <= target2_x
    source = np.full(len(result), "instantaneous_fallback", object)
    segment_id = result["state_segment_id_local"].to_numpy(float)
    qualified = np.isfinite(segment_id) & (segment_id >= 0)
    group_columns = ["day_id", "block", "trial", "state_segment_id_local"]
    for _, indices in result.loc[qualified].groupby(
        group_columns, sort=False
    ).groups.items():
        indices = np.asarray(list(indices), int)
        times = result.loc[indices, "start_time_s"].to_numpy(float)
        first = indices[int(np.nanargmin(times))]
        segment_target1_is_left = bool(target1_x[first] <= target2_x[first])
        target1_is_left[indices] = segment_target1_is_left
        source[indices] = "first_saccade_in_state_segment"
    for coordinate in ("x", "y"):
        target1 = result[f"target1_{coordinate}"].to_numpy(float)
        target2 = result[f"target2_{coordinate}"].to_numpy(float)
        left = np.where(target1_is_left, target1, target2)
        right = np.where(target1_is_left, target2, target1)
        result[f"segment_left_{coordinate}"] = left
        result[f"segment_right_{coordinate}"] = right
        result[f"tracked_{coordinate}"] = left
        result[f"other_{coordinate}"] = right
        start = result[f"start_{coordinate}"].to_numpy(float)
        result[f"tracked_d{coordinate}"] = left - start
        result[f"other_d{coordinate}"] = right - start
    result["segment_left_original_state"] = np.where(
        target1_is_left, 1, 2
    )
    result["segment_right_original_state"] = np.where(
        target1_is_left, 2, 1
    )
    result["target_ordering"] = "state_segment_fixed_horizontal_position"
    result["target_ordering_source"] = source
    return result


def _nontracking_weight_matrix(parameters, parameter_names, distances, centers,
                               include_targets, target_distance):
    lookup = dict(zip(parameter_names, np.asarray(parameters, float)))
    logits = np.full((len(distances), 5), -np.inf)
    logits[:, 0] = 0.0  # stay is the reference component
    if include_targets:
        target_intercept = lookup["alpha_target_shared"]
        target_slope = (
            lookup["beta_distance_target_shared_per_deg"]
            if target_distance else 0.0
        )
        logits[:, 1] = target_intercept + target_slope * (
            distances[:, 0] - centers["target"]
        )
        logits[:, 2] = target_intercept + target_slope * (
            distances[:, 1] - centers["target"]
        )
    for column, name in ((3, "reward"), (4, "center")):
        logits[:, column] = (
            lookup[f"alpha_{name}"]
            + lookup[f"beta_distance_{name}_per_deg"]
            * (distances[:, column - 1] - centers[name])
        )
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def _fit_nontracking_attractor_one(
    events, *, include_targets, target_distance, weighting="saccade",
    centers=None,
):
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    component_names = ("stay", "target1", "target2", "reward", "center")
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[
            events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
            for name in component_names[1:]
        ],
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distance_names = ("target1", "target2", "reward", "center")
    distances = events[[
        f"nontracking_distance_{name}_deg" for name in distance_names
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    finite = (
        np.all(np.isfinite(locations), axis=(1, 2))
        & np.all(np.isfinite(endpoint), axis=1)
        & np.all(np.isfinite(distances), axis=1)
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    events = events.loc[finite].reset_index(drop=True)
    locations, endpoint = locations[finite], endpoint[finite]
    distances, sample_weight = distances[finite], sample_weight[finite]
    if len(events) < 10:
        raise ValueError("Too few finite nontracking saccades for fitting")
    if centers is None:
        centers = {
            "target": float(np.average(
                distances[:, :2].ravel(),
                weights=np.repeat(sample_weight, 2),
            )),
            "reward": float(np.average(distances[:, 2], weights=sample_weight)),
            "center": float(np.average(distances[:, 3], weights=sample_weight)),
        }
    parameter_names = []
    if include_targets:
        parameter_names.append("alpha_target_shared")
    parameter_names += ["alpha_reward", "alpha_center"]
    if target_distance:
        parameter_names.append("beta_distance_target_shared_per_deg")
    parameter_names += [
        "beta_distance_reward_per_deg", "beta_distance_center_per_deg",
    ]

    def objective(parameters):
        weights = _nontracking_weight_matrix(
            parameters, parameter_names, distances, centers,
            include_targets, target_distance,
        )
        prediction = np.einsum("nk,nkd->nd", weights, locations)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        return float(np.average(squared, weights=sample_weight))

    n_alpha = 2 + int(include_targets)
    n_beta = 2 + int(target_distance)
    starts = [
        np.r_[np.full(n_alpha, alpha), np.full(n_beta, slope)]
        for alpha in (-3.0, -1.5, 0.0) for slope in (-0.1, 0.0, 0.1)
    ]
    bounds = [(-12, 12)] * n_alpha + [(-2, 2)] * n_beta
    results = [
        minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        for start in starts
    ]
    result = min(results, key=lambda item: float(item.fun))
    parameters = np.asarray(result.x, float)
    weights = _nontracking_weight_matrix(
        parameters, parameter_names, distances, centers,
        include_targets, target_distance,
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(np.average(squared, weights=sample_weight) / 2), 1e-12)
    typical_distances = np.array([[centers["target"], centers["target"],
                                   centers["reward"], centers["center"]]])
    typical_weights = _nontracking_weight_matrix(
        parameters, parameter_names, typical_distances, centers,
        include_targets, target_distance,
    )[0]
    return {
        "include_targets": bool(include_targets),
        "target_distance": bool(target_distance),
        "parameters": pd.DataFrame({
            "parameter": parameter_names, "estimate": parameters,
        }),
        "parameter_lookup": dict(zip(parameter_names, parameters)),
        "distance_centers": dict(centers),
        "typical_weights": pd.DataFrame({
            "component": component_names, "weight": typical_weights,
        }),
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=sample_weight))),
        "n_saccades": int(len(events)),
        "n_days": int(events["day_id"].nunique()),
        "converged": bool(result.success),
        "message": str(result.message),
    }


def _predict_nontracking_attractor(events, fit, weighting):
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    component_names = ("stay", "target1", "target2", "reward", "center")
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[
            events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
            for name in component_names[1:]
        ],
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"nontracking_distance_{name}_deg"
        for name in ("target1", "target2", "reward", "center")
    ]].to_numpy(float)
    parameters = fit["parameters"]
    weights = _nontracking_weight_matrix(
        parameters["estimate"], parameters["parameter"], distances,
        fit["distance_centers"], fit["include_targets"],
        fit["target_distance"],
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(fit["sigma_deg"] ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    return squared, nll, _dynamic_sample_weights(events, weighting), prediction


def fit_nontracking_attractor_models(
    events, *, weighting="saccade", n_jobs=12,
    transition_types=("nontracking",),
):
    """Fit nested symmetric-target endpoint models to selected N-start saccades."""
    transition_types = tuple(transition_types)
    events = events.loc[events["transition_type"].isin(transition_types)].copy()
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    if events.empty:
        raise ValueError("No stable nontracking saccades were supplied")
    days = list(pd.unique(events["day_id"]))
    if len(days) < 2:
        raise ValueError("Nontracking model comparison requires at least two days")
    fits, comparison_rows, daily_rows, fold_rows, prediction_rows = {}, [], [], [], [],
    workers = min(int(n_jobs), len(days)) if int(n_jobs) > 0 else int(n_jobs)
    for model_name, (include_targets, target_distance) in _NONTRACKING_MODELS.items():
        fit = _fit_nontracking_attractor_one(
            events, include_targets=include_targets,
            target_distance=target_distance, weighting=weighting,
        )
        fits[model_name] = fit

        def fit_fold(day):
            train = events.loc[events["day_id"].ne(day)].reset_index(drop=True)
            test = events.loc[events["day_id"].eq(day)].reset_index(drop=True)
            fold_fit = _fit_nontracking_attractor_one(
                train, include_targets=include_targets,
                target_distance=target_distance, weighting=weighting,
            )
            squared, nll, weight, prediction = _predict_nontracking_attractor(
                test, fold_fit, weighting,
            )
            parameter_table = fold_fit["parameters"].copy()
            parameter_table.insert(0, "held_out_day", str(day))
            parameter_table.insert(0, "model", model_name)
            prediction_table = pd.DataFrame({
                "model": model_name, "held_out_day": str(day),
                "observed_x_deg": test["end_x"],
                "observed_y_deg": test["end_y"],
                "predicted_x_deg": prediction[:, 0],
                "predicted_y_deg": prediction[:, 1],
            })
            return {
                "daily": {
                    "model": model_name, "held_out_day": str(day),
                    "n_saccades": int(len(test)),
                    "rmse_2d_deg": float(np.sqrt(np.average(
                        squared, weights=weight
                    ))),
                    "nll_per_saccade": float(np.average(nll, weights=weight)),
                },
                "parameters": parameter_table,
                "predictions": prediction_table,
            }

        jobs = (
            [fit_fold(day) for day in days]
            if workers == 1 else Parallel(n_jobs=workers, prefer="threads")(
                delayed(fit_fold)(day) for day in days
            )
        )
        daily_rows.extend(job["daily"] for job in jobs)
        fold_rows.extend(job["parameters"] for job in jobs)
        prediction_rows.extend(job["predictions"] for job in jobs)
        comparison_rows.append({
            "model": model_name,
            "n_days": len(days),
            "n_saccades": len(events),
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "day_cv_rmse_2d_deg": float(np.mean([
                job["daily"]["rmse_2d_deg"] for job in jobs
            ])),
            "day_cv_nll_per_saccade": float(np.mean([
                job["daily"]["nll_per_saccade"] for job in jobs
            ])),
            "converged": fit["converged"],
        })
    return {
        "schema": "nontracking-symmetric-attractor-v1",
        "events": events,
        "fits": fits,
        "comparison": pd.DataFrame(comparison_rows).sort_values(
            "day_cv_nll_per_saccade"
        ),
        "daily_cv": pd.DataFrame(daily_rows),
        "fold_parameters": pd.concat(fold_rows, ignore_index=True),
        "cv_predictions": pd.concat(prediction_rows, ignore_index=True),
        "config": {
            "weighting": weighting,
            "models": dict(_NONTRACKING_MODELS),
            "target_constraint": "shared intercept and shared distance slope",
            "transition_types": transition_types,
            "cv": "leave-one-day-out",
        },
    }


def compare_nontracking_attractor_models(
    model, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Apply paired held-out-day decisions to symmetric target-pull models."""
    daily = model["daily_cv"].pivot(
        index="held_out_day", columns="model", values="nll_per_saccade"
    )
    comparisons = (
        ("Target pull", "symmetric_linear_target", "no_target"),
        (
            "Target-distance moderation", "symmetric_linear_target",
            "symmetric_constant_target",
        ),
    )
    rng = np.random.default_rng(random_state)
    alpha = (1 - float(confidence)) / 2
    rows = []
    for label, complex_name, simple_name in comparisons:
        differences = (daily[complex_name] - daily[simple_name]).dropna().to_numpy()
        if len(differences) < 2:
            raise ValueError(f"{label} requires at least two paired days")
        indices = rng.integers(
            0, len(differences), size=(int(n_bootstrap), len(differences))
        )
        draws = differences[indices].mean(axis=1)
        lower, upper = np.quantile(draws, [alpha, 1 - alpha])
        mean_delta = float(differences.mean())
        rows.append({
            "comparison": label,
            "complex_model": complex_name,
            "simpler_model": simple_name,
            "mean_delta_nll_per_saccade": mean_delta,
            "ci_lower": float(lower), "ci_upper": float(upper),
            "n_paired_days": int(len(differences)),
            "complex_model_supported": bool(upper < 0),
            "decision": (
                f"Prefer {complex_name}" if upper < 0
                else f"Prefer {simple_name}"
            ),
        })
    return {
        "summary": model["comparison"].copy(),
        "paired_daily_nll": daily.reset_index(),
        "decisions": pd.DataFrame(rows),
    }


def plot_nontracking_attractor_models(model):
    """Plot symmetric target parameters, typical weights, and CV NLL."""
    import matplotlib.pyplot as plt

    fit = model["fits"]["symmetric_linear_target"]
    folds = model["fold_parameters"].query(
        "model == 'symmetric_linear_target'"
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    parameter_names = (
        "alpha_target_shared", "beta_distance_target_shared_per_deg",
    )
    lookup = fit["parameter_lookup"]
    for position, parameter in enumerate(parameter_names):
        values = folds.loc[folds["parameter"].eq(parameter), "estimate"].to_numpy()
        axes[0].scatter(
            position + np.linspace(-0.10, 0.10, len(values)), values,
            color="#888888", alpha=0.55, s=24,
        )
        axes[0].plot(position, lookup[parameter], "o", color="#0072B2", ms=8)
    axes[0].axhline(0, color="black", ls="--", lw=1)
    axes[0].set_xticks((0, 1), ("Shared target\nintercept", "Shared target\ndistance"))
    axes[0].set_title("Symmetric target pull")
    typical = fit["typical_weights"]
    axes[1].bar(range(len(typical)), typical["weight"], color="#56B4E9")
    axes[1].set_xticks(
        range(len(typical)), typical["component"], rotation=25, ha="right"
    )
    axes[1].set_ylabel("Endpoint weight")
    axes[1].set_title("Weights at typical distances")
    order = list(_NONTRACKING_MODELS)
    comparison = model["comparison"].set_index("model").loc[order]
    axes[2].bar(
        range(len(order)), comparison["day_cv_nll_per_saccade"],
        color=("#BBBBBB", "#66C2A5", "#009E73"),
    )
    axes[2].set_xticks(
        range(len(order)), ("No target", "Constant target", "Linear target"),
        rotation=20, ha="right",
    )
    axes[2].set_ylabel("Held-out NLL per saccade")
    axes[2].set_title("Unseen-day prediction")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    return figure, axes


def plot_nontracking_attractor_parameters(
    model, *, distance_style="points", weight_style="bars",
    bar_variability="sd", bar_show_points=True,
    distance_components=("target_shared", "reward", "center"),
    distance_point_size=10, panels=("weights", "distance"),
    remove_top_right_spines=False,
):
    """Plot nontracking endpoint weights and distance moderation.

    The shared target coefficient is shown once in the moderation panel while
    the weights panel retains separate target-1 and target-2 endpoint weights.
    """
    import matplotlib.pyplot as plt

    valid_styles = {"bars", "points", "boxplot"}
    if distance_style not in valid_styles or weight_style not in valid_styles:
        raise ValueError("plot styles must be 'bars', 'points', or 'boxplot'")
    if bar_variability not in {"sd", "sem", "none", None}:
        raise ValueError("bar_variability must be 'sd', 'sem', or 'none'")
    panels = tuple(panels)
    if not panels or len(set(panels)) != len(panels):
        raise ValueError("panels must be non-empty and unique")
    if set(panels).difference({"weights", "distance"}):
        raise ValueError("panels may contain only 'weights' and 'distance'")

    component_parameters = {
        "target_shared": "beta_distance_target_shared_per_deg",
        "reward": "beta_distance_reward_per_deg",
        "center": "beta_distance_center_per_deg",
    }
    distance_components = tuple(distance_components)
    unknown = set(distance_components).difference(component_parameters)
    if unknown:
        raise ValueError(
            "distance_components contains unknown components: "
            + ", ".join(sorted(unknown))
        )

    fit = model["fits"]["symmetric_linear_target"]
    parameters = fit["parameters"].set_index("parameter")["estimate"]
    folds = model["fold_parameters"].query(
        "model == 'symmetric_linear_target'"
    )
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.4 * len(panels), 4.2),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    panel_axes = dict(zip(panels, axes))

    def draw_parameter_panel(
        axis, estimates, fold_values, style, color, point_size=8,
    ):
        positions = np.arange(len(estimates))
        finite_columns = (
            [values[np.isfinite(values)] for values in fold_values.T]
            if fold_values.ndim == 2
            else [np.array([])] * len(estimates)
        )
        if style == "bars":
            variability = np.asarray([
                np.std(values, ddof=1) if len(values) > 1 else 0.0
                for values in finite_columns
            ])
            if bar_variability == "sem":
                variability = np.asarray([
                    value / np.sqrt(len(values)) if len(values) else 0.0
                    for value, values in zip(variability, finite_columns)
                ])
            yerr = None if bar_variability in {"none", None} else variability
            axis.bar(
                positions, estimates, color=color, yerr=yerr, capsize=3,
                error_kw={"ecolor": "#555555", "elinewidth": 1.1},
            )
            if bar_show_points:
                for position, values in enumerate(finite_columns):
                    offsets = np.linspace(-0.10, 0.10, len(values))
                    axis.scatter(
                        position + offsets, values, color="#777777",
                        edgecolor="white", linewidth=0.35, alpha=0.7,
                        s=22, zorder=3,
                    )
        elif style == "points":
            for position, (estimate, values) in enumerate(zip(
                estimates, finite_columns
            )):
                offsets = np.linspace(-0.10, 0.10, len(values))
                axis.scatter(
                    position + offsets, values, color="#888888", alpha=0.55,
                    s=0.375 * point_size ** 2, zorder=2,
                )
                axis.plot(
                    position, estimate, "o", color="#0072B2",
                    ms=point_size, zorder=3,
                )
        else:
            available = [
                values if len(values) else np.array([np.nan])
                for values in finite_columns
            ]
            boxes = axis.boxplot(
                available, positions=positions, widths=0.55,
                patch_artist=True, showfliers=True,
            )
            for box in boxes["boxes"]:
                box.set(facecolor="#DDDDDD", edgecolor="#666666")
            for element in ("whiskers", "caps", "medians"):
                for artist in boxes[element]:
                    artist.set(color="#666666")
            axis.plot(
                positions, estimates, "o", color="#0072B2", ms=7,
                linestyle="none", zorder=3,
            )

    typical = fit["typical_weights"].reset_index(drop=True)
    fold_probabilities = []
    alpha_for_component = {
        "stay": None,
        "target1": "alpha_target_shared",
        "target2": "alpha_target_shared",
        "reward": "alpha_reward",
        "center": "alpha_center",
    }
    required_alphas = {
        parameter for parameter in alpha_for_component.values()
        if parameter is not None
    }
    for _, group in folds.groupby("held_out_day", sort=False):
        lookup = group.set_index("parameter")["estimate"]
        if not required_alphas.issubset(lookup.index):
            continue
        logits = np.asarray([
            0.0 if alpha_for_component[component] is None
            else lookup.loc[alpha_for_component[component]]
            for component in typical["component"]
        ], float)
        logits -= np.max(logits)
        probabilities = np.exp(logits)
        fold_probabilities.append(probabilities / probabilities.sum())
    fold_probabilities = np.asarray(fold_probabilities, float)
    if not len(fold_probabilities):
        fold_probabilities = np.empty((0, len(typical)))

    if "weights" in panel_axes:
        weight_axis = panel_axes["weights"]
        draw_parameter_panel(
            weight_axis, typical["weight"].to_numpy(float),
            fold_probabilities, weight_style, "#56B4E9",
        )
        weight_axis.set_xticks(
            range(len(typical)), typical["component"], rotation=20, ha="right"
        )
        weight_axis.set_ylabel("Endpoint weight")
        weight_axis.set_title("Weights at typical distances")

    if "distance" in panel_axes:
        distance_axis = panel_axes["distance"]
        distance_parameters = [
            component_parameters[component]
            for component in distance_components
        ]
        distance_estimates = np.asarray([
            parameters.loc[parameter] for parameter in distance_parameters
        ], float)
        distance_folds = folds.pivot(
            index="held_out_day", columns="parameter", values="estimate"
        ).reindex(columns=distance_parameters).to_numpy(float)
        draw_parameter_panel(
            distance_axis, distance_estimates, distance_folds,
            distance_style, "#0072B2", point_size=distance_point_size,
        )
        distance_axis.axhline(0, color="black", ls="--", lw=1)
        labels = {
            "target_shared": "target", "reward": "reward", "center": "center",
        }
        distance_axis.set_xticks(
            range(len(distance_components)),
            [labels[component] for component in distance_components],
            rotation=20, ha="right",
        )
        distance_axis.set_ylabel("Log-weight change per degree")
        distance_axis.set_title("Distance moderation")

    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return figure, axes


def _nontracking_distance_form_basis(
    distances, sample_weight, form, basis_info=None,
):
    """Build shared-target and separate reward/center distance features."""
    distances = np.asarray(distances, float)
    sample_weight = np.asarray(sample_weight, float)
    if basis_info is None:
        basis_info = {}
        target_values = distances[:, :2].reshape(-1)
        _, basis_info["target_shared"] = _dynamic_distance_basis(
            target_values[:, None], np.repeat(sample_weight, 2), form
        )
        for column, component in ((2, "reward"), (3, "center")):
            _, basis_info[component] = _dynamic_distance_basis(
                distances[:, [column]], sample_weight, form
            )
    features = []
    for column, component in (
        (0, "target_shared"), (1, "target_shared"),
        (2, "reward"), (3, "center"),
    ):
        values, _ = _dynamic_distance_basis(
            distances[:, [column]], sample_weight, form,
            info=basis_info[component],
        )
        features.append(values[:, 0, :])
    return np.stack(features, axis=1), basis_info


def _nontracking_distance_form_weight_matrix(
    parameters, parameter_names, features, form,
):
    lookup = dict(zip(parameter_names, np.asarray(parameters, float)))
    logits = np.full((len(features), 5), -np.inf, float)
    logits[:, 0] = 0.0
    logits[:, 1] = lookup["alpha_target_shared"]
    logits[:, 2] = lookup["alpha_target_shared"]
    logits[:, 3] = lookup["alpha_reward"]
    if "alpha_center" in lookup:
        logits[:, 4] = lookup["alpha_center"]
    labels = {
        "constant": (),
        "linear": ("linear_per_deg",),
        "log": ("log1p_distance",),
        "saturating": ("saturating",),
        "spline": ("near_per_deg", "far_per_deg"),
    }[form]
    for basis_index, label in enumerate(labels):
        target = lookup[f"beta_{label}_target_shared"]
        logits[:, 1] += target * features[:, 0, basis_index]
        logits[:, 2] += target * features[:, 1, basis_index]
        logits[:, 3] += (
            lookup[f"beta_{label}_reward"] * features[:, 2, basis_index]
        )
        if f"beta_{label}_center" in lookup:
            logits[:, 4] += (
                lookup[f"beta_{label}_center"] * features[:, 3, basis_index]
            )
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def _fit_nontracking_distance_form_one(
    events, form, weighting="saccade", basis_info=None,
    include_center=True,
):
    form = str(form).strip().lower()
    if form not in {"constant", "linear", "log", "saturating", "spline"}:
        raise ValueError(
            "form must be constant, linear, log, saturating, or spline"
        )
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    components = ("stay", "target1", "target2", "reward", "center")
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[
            events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
            for name in components[1:]
        ],
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"nontracking_distance_{name}_deg"
        for name in ("target1", "target2", "reward", "center")
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    finite = (
        np.all(np.isfinite(locations), axis=(1, 2))
        & np.all(np.isfinite(endpoint), axis=1)
        & np.all(np.isfinite(distances), axis=1)
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    events = events.loc[finite].reset_index(drop=True)
    locations, endpoint = locations[finite], endpoint[finite]
    distances, sample_weight = distances[finite], sample_weight[finite]
    if len(events) < 10:
        raise ValueError("Too few finite nontracking saccades for fitting")
    features, basis_info = _nontracking_distance_form_basis(
        distances, sample_weight, form, basis_info=basis_info
    )
    labels = {
        "constant": (),
        "linear": ("linear_per_deg",),
        "log": ("log1p_distance",),
        "saturating": ("saturating",),
        "spline": ("near_per_deg", "far_per_deg"),
    }[form]
    parameter_components = ["target_shared", "reward"]
    if include_center:
        parameter_components.append("center")
    parameter_names = [f"alpha_{name}" for name in parameter_components]
    for label in labels:
        parameter_names.extend(
            f"beta_{label}_{name}" for name in parameter_components
        )

    def objective(parameters):
        weights = _nontracking_distance_form_weight_matrix(
            parameters, parameter_names, features, form
        )
        prediction = np.einsum("nk,nkd->nd", weights, locations)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        return float(np.average(squared, weights=sample_weight))

    n_alpha = len(parameter_components)
    n_beta = n_alpha * len(labels)
    starts = []
    for alpha in (-3.0, -1.5, 0.0):
        starts.append(np.r_[np.full(n_alpha, alpha), np.zeros(n_beta)])
        for slope in (-0.1, 0.1):
            starts.append(
                np.r_[np.full(n_alpha, alpha), np.full(n_beta, slope)]
            )
    bounds = [(-12, 12)] * n_alpha + [(-2, 2)] * n_beta
    results = [
        minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        for start in starts
    ]
    result = min(results, key=lambda item: float(item.fun))
    parameters = np.asarray(result.x, float)
    weights = _nontracking_distance_form_weight_matrix(
        parameters, parameter_names, features, form
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(np.average(squared, weights=sample_weight) / 2), 1e-12)
    zero_features = np.zeros((1, 4, len(labels)))
    typical_weights = _nontracking_distance_form_weight_matrix(
        parameters, parameter_names, zero_features, form
    )[0]
    return {
        "form": form,
        "include_center": bool(include_center),
        "active_components": tuple(parameter_components),
        "parameters": pd.DataFrame({
            "parameter": parameter_names, "estimate": parameters,
        }),
        "parameter_lookup": dict(zip(parameter_names, parameters)),
        "basis_info": basis_info,
        "typical_weights": pd.DataFrame({
            "component": components, "weight": typical_weights,
        }),
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=sample_weight))),
        "n_saccades": int(len(events)),
        "n_days": int(events["day_id"].nunique()),
        "converged": bool(result.success),
        "message": str(result.message),
        "n_parameters": int(len(parameters)),
    }


def _predict_nontracking_distance_form(events, fit, weighting="saccade"):
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    components = ("stay", "target1", "target2", "reward", "center")
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[
            events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
            for name in components[1:]
        ],
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"nontracking_distance_{name}_deg"
        for name in ("target1", "target2", "reward", "center")
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _nontracking_distance_form_basis(
        distances, sample_weight, fit["form"], basis_info=fit["basis_info"]
    )
    parameters = fit["parameters"]
    weights = _nontracking_distance_form_weight_matrix(
        parameters["estimate"], parameters["parameter"], features, fit["form"]
    )
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(fit["sigma_deg"] ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    return squared, nll, sample_weight, prediction


def _fit_nontracking_gain_one(
    events, form, weighting="saccade", basis_info=None,
    gain_bounds=(0.1, 2.5), coherence_moderation=False,
    coherence_info=None,
):
    """Fit a symmetric-target nontracking model with movement gain."""
    form = str(form).strip().lower()
    if form not in {"constant", "linear"}:
        raise ValueError("nontracking gain form must be constant or linear")
    gain_bounds = tuple(float(value) for value in gain_bounds)
    if len(gain_bounds) != 2 or not (0 < gain_bounds[0] < gain_bounds[1]):
        raise ValueError("gain_bounds must be two increasing positive values")
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    component_names = ("target1", "target2", "reward", "center")
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in component_names
    ], axis=1)
    start = events[["start_x", "start_y"]].to_numpy(float)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"nontracking_distance_{name}_deg" for name in component_names
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    finite = (
        np.all(np.isfinite(locations), axis=(1, 2))
        & np.all(np.isfinite(start), axis=1)
        & np.all(np.isfinite(endpoint), axis=1)
        & np.all(np.isfinite(distances), axis=1)
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    events = events.loc[finite].reset_index(drop=True)
    locations, start, endpoint = (
        locations[finite], start[finite], endpoint[finite]
    )
    distances, sample_weight = distances[finite], sample_weight[finite]
    if len(events) < 10:
        raise ValueError("Too few finite nontracking saccades for gain fitting")
    features, basis_info = _nontracking_distance_form_basis(
        distances, sample_weight, form, basis_info=basis_info
    )
    n_basis = features.shape[2]
    coherence_z = None
    if coherence_moderation:
        coherence = events["targetVisibility"].to_numpy(float)
        if coherence_info is None:
            center = float(np.average(coherence, weights=sample_weight))
            scale = float(np.sqrt(np.average(
                (coherence - center) ** 2, weights=sample_weight
            )))
            coherence_info = {
                "column": "targetVisibility", "center": center,
                "scale": scale,
            }
        else:
            coherence_info = dict(coherence_info)
            center = float(coherence_info["center"])
            scale = float(coherence_info["scale"])
        if not np.isfinite(scale) or scale <= 1e-8:
            raise ValueError(
                "Coherence moderation requires variation in targetVisibility"
            )
        coherence_z = (coherence - center) / scale

    # T1 and T2 share both intercept (fixed to zero) and distance slope.
    # Reward and center are estimated relative to the symmetric target pair.
    def unpack(parameters):
        alpha_reward, alpha_center = parameters[:2]
        distance_start = 2
        distance_stop = distance_start + 3 * n_basis
        beta = parameters[distance_start:distance_stop].reshape(n_basis, 3)
        if coherence_moderation:
            gamma = parameters[distance_stop:distance_stop + 2]
        else:
            gamma = np.zeros(2, float)
        gain = float(np.exp(parameters[-1]))
        return alpha_reward, alpha_center, beta, gamma, gain

    def predict(parameters):
        alpha_reward, alpha_center, beta, gamma, gain = unpack(parameters)
        logits = np.zeros((len(events), 4), float)
        logits[:, 2] = alpha_reward
        logits[:, 3] = alpha_center
        for basis_index in range(n_basis):
            logits[:, 0] += beta[basis_index, 0] * features[:, 0, basis_index]
            logits[:, 1] += beta[basis_index, 0] * features[:, 1, basis_index]
            logits[:, 2] += beta[basis_index, 1] * features[:, 2, basis_index]
            logits[:, 3] += beta[basis_index, 2] * features[:, 3, basis_index]
        if coherence_moderation:
            logits[:, 2] += coherence_z * gamma[0]
            logits[:, 3] += coherence_z * gamma[1]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits); weights /= weights.sum(axis=1, keepdims=True)
        equilibrium = np.einsum("nk,nkd->nd", weights, locations)
        prediction = start + gain * (equilibrium - start)
        return prediction, weights

    def objective(parameters):
        prediction, _ = predict(parameters)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        return float(np.average(squared, weights=sample_weight))

    starts = []
    for alpha in (-1.5, 0.0, 1.5):
        slopes = (-0.1, 0.0, 0.1) if n_basis else (0.0,)
        for slope in slopes:
            initial = [
                np.full(2, alpha), np.full(3 * n_basis, slope),
            ]
            if coherence_moderation:
                initial.append(np.zeros(2))
            initial.append(np.asarray([0.0]))
            starts.append(np.concatenate(initial))
    bounds = (
        [(-12.0, 12.0)] * 2
        + [(-2.0, 2.0)] * (3 * n_basis)
        + ([(-4.0, 4.0)] * 2 if coherence_moderation else [])
        + [(np.log(gain_bounds[0]), np.log(gain_bounds[1]))]
    )
    results = [
        minimize(objective, initial, method="L-BFGS-B", bounds=bounds)
        for initial in starts
    ]
    result = min(results, key=lambda item: float(item.fun))
    parameter_values = np.asarray(result.x, float)
    prediction, weights = predict(parameter_values)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(np.average(squared, weights=sample_weight) / 2), 1e-12)
    alpha_reward, alpha_center, _, _, gain = unpack(parameter_values)
    basis_labels = {"constant": (), "linear": ("linear_per_deg",)}[form]
    names = ["alpha_reward", "alpha_center"]
    names.extend(
        f"beta_{label}_{name}"
        for label in basis_labels
        for name in ("target_shared", "reward", "center")
    )
    if coherence_moderation:
        names.extend(("gamma_coherence_sd_reward", "gamma_coherence_sd_center"))
    names.append("log_gain")
    lookup = dict(zip(names, parameter_values)); lookup["gain"] = gain
    typical_logits = np.asarray([0.0, 0.0, alpha_reward, alpha_center])
    typical_weights = np.exp(typical_logits - typical_logits.max())
    typical_weights /= typical_weights.sum()
    return {
        "endpoint_model": (
            f"nontracking_{form}_gain_coherence"
            if coherence_moderation else f"nontracking_{form}_gain"
        ),
        "form": form, "active_components": component_names,
        "target_constraint": "symmetric target intercept and distance slope",
        "parameters": pd.DataFrame({
            "parameter": names, "estimate": parameter_values,
        }),
        "parameter_lookup": lookup, "basis_info": basis_info,
        "gain": gain, "gain_bounds": gain_bounds,
        "coherence_moderation": bool(coherence_moderation),
        "coherence_info": coherence_info,
        "typical_weights": pd.DataFrame({
            "component": component_names, "weight": typical_weights,
        }),
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=sample_weight))),
        "converged": bool(result.success), "message": str(result.message),
        "n_parameters": int(len(parameter_values)),
    }


def _predict_nontracking_gain(
    events, fit, weighting="saccade", return_component_pull=False,
):
    """Score a fitted symmetric-target nontracking gain model."""
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    names = ("target1", "target2", "reward", "center")
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float) for name in names
    ], axis=1)
    start = events[["start_x", "start_y"]].to_numpy(float)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"nontracking_distance_{name}_deg" for name in names
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _nontracking_distance_form_basis(
        distances, sample_weight, fit["form"], basis_info=fit["basis_info"]
    )
    lookup = fit["parameter_lookup"]
    logits = np.zeros((len(events), 4), float)
    logits[:, 2] = lookup["alpha_reward"]
    logits[:, 3] = lookup["alpha_center"]
    if fit["form"] == "linear":
        beta_target = lookup["beta_linear_per_deg_target_shared"]
        logits[:, 0] += beta_target * features[:, 0, 0]
        logits[:, 1] += beta_target * features[:, 1, 0]
        logits[:, 2] += lookup["beta_linear_per_deg_reward"] * features[:, 2, 0]
        logits[:, 3] += lookup["beta_linear_per_deg_center"] * features[:, 3, 0]
    if fit.get("coherence_moderation", False):
        info = fit["coherence_info"]
        coherence = events[info.get("column", "targetVisibility")].to_numpy(float)
        coherence_z = (coherence - float(info["center"])) / float(info["scale"])
        logits[:, 2] += coherence_z * lookup["gamma_coherence_sd_reward"]
        logits[:, 3] += coherence_z * lookup["gamma_coherence_sd_center"]
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits); weights /= weights.sum(axis=1, keepdims=True)
    equilibrium = np.einsum("nk,nkd->nd", weights, locations)
    prediction = start + float(fit["gain"]) * (equilibrium - start)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(fit["sigma_deg"]) ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    if return_component_pull:
        distances_from_start = np.linalg.norm(
            locations - start[:, None, :], axis=2
        )
        component_pull_deg = (
            float(fit["gain"]) * weights * distances_from_start
        )
        return squared, nll, sample_weight, prediction, component_pull_deg
    return squared, nll, sample_weight, prediction


def fit_nontracking_distance_form_comparison(
    events, *, forms=("linear", "log", "saturating", "spline"),
    weighting="saccade", n_jobs=12, model_specifications=None,
    transition_types=("nontracking",),
):
    """Compare symmetric T1/T2 distance shapes in selected N-start saccades."""
    transition_types = tuple(transition_types)
    events = events.loc[events["transition_type"].isin(transition_types)].copy()
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    allowed_forms = {"constant", "linear", "log", "saturating", "spline"}
    if model_specifications is None:
        forms = tuple(str(form).strip().lower() for form in forms)
        invalid = set(forms).difference(allowed_forms)
        if invalid:
            raise ValueError(f"Unknown distance forms: {sorted(invalid)}")
        if len(set(forms)) != len(forms):
            raise ValueError("forms must be unique")
        specifications = {
            form: {"form": form, "include_center": True} for form in forms
        }
    else:
        if not isinstance(model_specifications, dict) or not model_specifications:
            raise ValueError("model_specifications must be a non-empty dictionary")
        specifications = {}
        for name, raw in model_specifications.items():
            specification = dict(raw)
            form = str(specification.get("form", "")).strip().lower()
            if form not in allowed_forms:
                raise ValueError(f"Model {name!r} has unknown form {form!r}")
            specifications[str(name)] = {
                "form": form,
                "include_center": bool(specification.get("include_center", True)),
            }
    days = list(pd.unique(events["day_id"]))
    if len(days) < 2:
        raise ValueError("Distance-form comparison requires at least two days")
    workers = min(int(n_jobs), len(days)) if int(n_jobs) > 0 else int(n_jobs)
    fits, comparison_rows, daily_rows, fold_rows = {}, [], [], []

    def fit_fold(day, model_name, specification):
        train = events.loc[events["day_id"].ne(day)].reset_index(drop=True)
        test = events.loc[events["day_id"].eq(day)].reset_index(drop=True)
        with threadpool_limits(limits=1):
            fold_fit = _fit_nontracking_distance_form_one(
                train, specification["form"], weighting=weighting,
                include_center=specification["include_center"],
            )
        squared, nll, weight, _ = _predict_nontracking_distance_form(
            test, fold_fit, weighting
        )
        return day, fold_fit, float(np.average(
            squared, weights=weight
        )), float(np.average(nll, weights=weight))

    for model_name, specification in specifications.items():
        with threadpool_limits(limits=1):
            fit = _fit_nontracking_distance_form_one(
                events, specification["form"], weighting=weighting,
                include_center=specification["include_center"],
            )
        fits[model_name] = fit
        jobs = (
            [fit_fold(day, model_name, specification) for day in days]
            if workers == 1 else Parallel(n_jobs=workers, prefer="threads")(
                delayed(fit_fold)(day, model_name, specification) for day in days
            )
        )
        for day, fold_fit, mse, nll_mean in jobs:
            daily_rows.append({
                "distance_form": model_name,
                "model": model_name,
                "cv_mode": "leave-one-day-out",
                "held_out_day": str(day),
                "n_saccades": int(events["day_id"].eq(day).sum()),
                "rmse_2d_deg": float(np.sqrt(mse)),
                "nll_per_saccade": nll_mean,
            })
            for row in fold_fit["parameters"].itertuples(index=False):
                fold_rows.append({
                    "distance_form": model_name,
                    "model": model_name,
                    "held_out_day": str(day),
                    "parameter": row.parameter,
                    "estimate": row.estimate,
                    "converged": fold_fit["converged"],
                })
        comparison_rows.append({
            "distance_form": model_name,
            "model": model_name,
            "form": specification["form"],
            "includes_center": specification["include_center"],
            "n_parameters": fit["n_parameters"],
            "n_days": len(days),
            "n_saccades": len(events),
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "cv_rmse_2d_deg": float(np.sqrt(np.mean([
                job[2] for job in jobs
            ]))),
            "cv_nll_per_saccade": float(np.mean([
                job[3] for job in jobs
            ])),
            "converged": fit["converged"],
        })
    return {
        "schema": "nontracking-distance-form-comparison-v1",
        "events": events,
        "fits": fits,
        "comparison": pd.DataFrame(comparison_rows).sort_values(
            "cv_nll_per_saccade"
        ),
        "daily_cv": pd.DataFrame(daily_rows),
        "fold_parameters": pd.DataFrame(fold_rows),
        "config": {
            "weighting": weighting,
            "model_type": "pooled",
            "cv": "leave-one-day-out",
            "forms": tuple(spec["form"] for spec in specifications.values()),
            "model_specifications": specifications,
            "target_constraint": "shared intercept and distance function",
            "transition_types": transition_types,
            "n_jobs": int(n_jobs),
        },
    }


def fit_two_stage_nontracking_dynamic_attractor_models(
    events, *, model_specifications, weighting="saccade", cv_mode="both",
    stage_one_unit="day", within_unit_folds=5,
    min_saccades_per_unit=100, min_trials_per_unit=10,
    n_jobs=12, verbose=0, transition_types=("nontracking",),
):
    """Fit symmetric-target N-start models separately by day or block."""
    transition_types = tuple(transition_types)
    events = events.loc[events["transition_type"].isin(transition_types)].copy()
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    if not isinstance(model_specifications, dict) or not model_specifications:
        raise ValueError("model_specifications must be a non-empty dictionary")
    allowed_forms = {"constant", "linear", "log", "saturating", "spline"}
    specifications = {}
    for name, raw in model_specifications.items():
        specification = dict(raw)
        form = str(specification.get("form", "")).strip().lower()
        if form not in allowed_forms:
            raise ValueError(f"Model {name!r} has unknown form {form!r}")
        specifications[str(name)] = {
            "form": form,
            "include_center": bool(specification.get("include_center", True)),
        }
    stage_one_unit = str(stage_one_unit).strip().lower()
    if stage_one_unit not in {"day", "block"}:
        raise ValueError("stage_one_unit must be day or block")
    cv_mode = str(cv_mode).strip().lower().replace("_", "-")
    if cv_mode not in {"both", "within-unit", "none"}:
        raise ValueError("cv_mode must be both, within-unit, or none")
    events["_two_stage_unit_id"] = events["day_id"].astype(str)
    if stage_one_unit == "block":
        events["_two_stage_unit_id"] += "|block=" + events["block"].astype(str)

    eligible, excluded = [], []
    for unit_id, unit_events in events.groupby("_two_stage_unit_id", sort=False):
        unit_events = unit_events.reset_index(drop=True)
        n_trials = unit_events[["block", "trial"]].drop_duplicates().shape[0]
        reason = (
            "too_few_saccades" if len(unit_events) < int(min_saccades_per_unit)
            else "too_few_trials" if n_trials < int(min_trials_per_unit)
            else ""
        )
        if reason:
            excluded.append({
                "unit_id": unit_id, "day_id": unit_events["day_id"].iloc[0],
                "block": (unit_events["block"].iloc[0]
                          if stage_one_unit == "block" else np.nan),
                "n_saccades": len(unit_events), "n_trials": n_trials,
                "reason": reason,
            })
        else:
            eligible.append((unit_id, unit_events))
    if not eligible:
        raise ValueError(
            f"No {stage_one_unit}s satisfy the minimum saccade/trial criteria"
        )

    def fit_unit(unit_id, unit_events, model_name, specification):
        with threadpool_limits(limits=1):
            full_fit = _fit_nontracking_distance_form_one(
                unit_events, specification["form"], weighting=weighting,
                include_center=specification["include_center"],
            )
        squared, nll, sample_weight, _ = _predict_nontracking_distance_form(
            unit_events, full_fit, weighting
        )
        folds = []
        if cv_mode in {"both", "within-unit"}:
            trial_key = (
                unit_events["block"].astype(str) + "|"
                + unit_events["trial"].astype(str)
            )
            trial_codes = pd.factorize(trial_key, sort=True)[0]
            n_folds = min(int(within_unit_folds), int(trial_codes.max() + 1))
            for fold in range(n_folds):
                test_rows = trial_codes == fold
                if not test_rows.any() or (~test_rows).sum() < 10:
                    continue
                with threadpool_limits(limits=1):
                    fold_fit = _fit_nontracking_distance_form_one(
                        unit_events.loc[~test_rows].reset_index(drop=True),
                        specification["form"], weighting=weighting,
                        include_center=specification["include_center"],
                    )
                fold_squared, fold_nll, fold_weight, _ = (
                    _predict_nontracking_distance_form(
                        unit_events.loc[test_rows].reset_index(drop=True),
                        fold_fit, weighting,
                    )
                )
                folds.append({
                    "fold": fold + 1, "n_saccades": int(test_rows.sum()),
                    "squared_error_sum": float(np.sum(fold_squared * fold_weight)),
                    "nll_sum": float(np.sum(fold_nll * fold_weight)),
                    "weight_sum": float(np.sum(fold_weight)),
                })
        return {
            "unit_id": unit_id, "model": model_name, "fit": full_fit,
            "folds": folds, "day_id": str(unit_events["day_id"].iloc[0]),
            "block": (unit_events["block"].iloc[0]
                      if stage_one_unit == "block" else np.nan),
            "n_saccades": len(unit_events),
            "n_trials": unit_events[["block", "trial"]].drop_duplicates().shape[0],
            "train_squared_error_sum": float(np.sum(squared * sample_weight)),
            "train_nll_sum": float(np.sum(nll * sample_weight)),
            "train_weight_sum": float(np.sum(sample_weight)),
        }

    jobs = [
        (unit_id, unit_events, model_name, specification)
        for unit_id, unit_events in eligible
        for model_name, specification in specifications.items()
    ]
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    results = (
        [fit_unit(*job) for job in jobs] if workers == 1 else
        Parallel(n_jobs=workers, prefer="threads", verbose=int(verbose))(
            delayed(fit_unit)(*job) for job in jobs
        )
    )
    parameter_rows, score_rows, fold_rows = [], [], []
    unit_fits = {}
    for result in results:
        unit_fits.setdefault(result["model"], {})[result["unit_id"]] = result["fit"]
        common = {key: result[key] for key in (
            "model", "unit_id", "day_id", "block", "n_saccades", "n_trials"
        )}
        for row in result["fit"]["parameters"].itertuples(index=False):
            parameter_rows.append({
                **common, "parameter": row.parameter,
                "estimate": float(row.estimate),
                "converged": bool(result["fit"]["converged"]),
            })
        cv_weight = sum(row["weight_sum"] for row in result["folds"])
        score_rows.append({
            **common,
            "train_rmse_2d_deg": np.sqrt(
                result["train_squared_error_sum"] / result["train_weight_sum"]
            ),
            "train_nll_per_saccade": (
                result["train_nll_sum"] / result["train_weight_sum"]
            ),
            "cv_rmse_2d_deg": (np.sqrt(sum(
                row["squared_error_sum"] for row in result["folds"]
            ) / cv_weight) if cv_weight else np.nan),
            "cv_nll_per_saccade": (sum(
                row["nll_sum"] for row in result["folds"]
            ) / cv_weight if cv_weight else np.nan),
        })
        fold_rows.extend({**common, **row} for row in result["folds"])

    unit_parameters = pd.DataFrame(parameter_rows)
    summary_rows = []
    for (model_name, parameter), group in unit_parameters.groupby(
        ["model", "parameter"], sort=False
    ):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        mean = float(np.average(values, weights=weights))
        denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
        variance = (np.sum(weights * (values - mean) ** 2) / denominator
                    if denominator > 0 else np.nan)
        effective_n = weights.sum() ** 2 / np.sum(weights ** 2)
        summary_rows.append({
            "model": model_name, "parameter": parameter, "estimate": mean,
            "weighted_sd_across_units": float(np.sqrt(variance)),
            "weighted_sem_across_units": float(np.sqrt(variance / effective_n)),
            "n_units": len(group), "n_saccades": int(weights.sum()),
            "effective_n_units": float(effective_n),
        })
    parameter_summary = pd.DataFrame(summary_rows)
    unit_scores = pd.DataFrame(score_rows)
    score_column = ("cv_nll_per_saccade" if cv_mode != "none"
                    else "train_nll_per_saccade")
    comparison_rows = []
    for model_name, group in unit_scores.groupby("model", sort=False):
        valid = group.loc[np.isfinite(group[score_column])]
        specification = specifications[model_name]
        weighted_nll = float(np.average(
            valid[score_column], weights=valid["n_saccades"]
        ))
        comparison_rows.append({
            "distance_form": model_name, "model": model_name,
            "form": specification["form"],
            "includes_center": specification["include_center"],
            "n_units": len(valid), "n_saccades": int(valid["n_saccades"].sum()),
            "cv_nll_per_saccade": weighted_nll,
            "weighted_nll_per_saccade": weighted_nll,
        })

    # Express the stage-two coefficients on a common all-event distance basis.
    aggregate_fits = {}
    clean_events = events.drop(columns="_two_stage_unit_id")
    distances = clean_events[[
        f"nontracking_distance_{name}_deg"
        for name in ("target1", "target2", "reward", "center")
    ]].to_numpy(float)
    all_weights = _dynamic_sample_weights(clean_events, weighting)
    for model_name, specification in specifications.items():
        _, basis_info = _nontracking_distance_form_basis(
            distances, all_weights, specification["form"]
        )
        parameters = parameter_summary.loc[
            lambda frame: frame["model"].eq(model_name),
            ["parameter", "estimate"],
        ].reset_index(drop=True)
        labels = {
            "constant": (), "linear": ("linear_per_deg",),
            "log": ("log1p_distance",), "saturating": ("saturating",),
            "spline": ("near_per_deg", "far_per_deg"),
        }[specification["form"]]
        typical = _nontracking_distance_form_weight_matrix(
            parameters["estimate"], parameters["parameter"],
            np.zeros((1, 4, len(labels))), specification["form"],
        )[0]
        model_results = [row for row in results if row["model"] == model_name]
        sigma2 = np.average(
            [row["fit"]["sigma_deg"] ** 2 for row in model_results],
            weights=[row["n_saccades"] for row in model_results],
        )
        aggregate_fits[model_name] = {
            "form": specification["form"],
            "include_center": specification["include_center"],
            "parameters": parameters,
            "parameter_lookup": parameters.set_index("parameter")["estimate"].to_dict(),
            "basis_info": basis_info,
            "typical_weights": pd.DataFrame({
                "component": ("stay", "target1", "target2", "reward", "center"),
                "weight": typical,
            }),
            "sigma_deg": float(np.sqrt(sigma2)), "n_saccades": len(clean_events),
            "n_days": clean_events["day_id"].nunique(), "converged": True,
            "n_parameters": len(parameters),
        }
    daily_cv = unit_scores.assign(
        distance_form=unit_scores["model"],
        held_out_day=unit_scores["unit_id"], cv_mode="within-unit",
        nll_per_saccade=unit_scores[score_column],
    )
    fold_parameters = unit_parameters.assign(
        distance_form=unit_parameters["model"],
        held_out_day=unit_parameters["unit_id"],
    )
    return {
        "schema": "two-stage-nontracking-dynamic-attractor-v1",
        "events": clean_events, "fits": aggregate_fits,
        "unit_fits": unit_fits, "unit_parameters": unit_parameters,
        "parameter_summary": parameter_summary, "unit_scores": unit_scores,
        "fold_scores": pd.DataFrame(fold_rows),
        "fold_parameters": fold_parameters, "daily_cv": daily_cv,
        "comparison": pd.DataFrame(comparison_rows).sort_values(
            "cv_nll_per_saccade"
        ),
        "excluded_units": pd.DataFrame(excluded),
        "config": {
            "model_type": "two-stage", "stage_one_unit": stage_one_unit,
            "weighting": weighting, "cv_mode": cv_mode,
            "within_unit_folds": int(within_unit_folds),
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
            "model_specifications": specifications,
            "target_constraint": "shared target intercept and distance function",
            "transition_types": transition_types,
            "n_jobs": int(n_jobs),
        },
    }


def compare_nontracking_dynamic_attractor_models(
    fitted, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Compare pooled or two-stage symmetric nontracking candidates."""
    if fitted.get("config", {}).get("model_type") == "two-stage":
        return compare_two_stage_dynamic_attractor_models(
            fitted, confidence=confidence, n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
    return compare_distance_form_models(
        fitted, models=tuple(fitted["fits"]), confidence=confidence,
        n_bootstrap=n_bootstrap, random_state=random_state,
    )


def plot_nontracking_distance_form_comparison(comparison):
    """Plot nontracking distance-form CV using the common comparison layout."""
    return plot_dynamic_distance_form_comparison(comparison)


def compare_distance_form_models(
    comparison, *, models=None, confidence=0.95,
    n_bootstrap=10000, random_state=2026,
):
    """Formally compare distance forms using paired held-out-unit NLL."""
    daily = comparison["daily_cv"].copy()
    if "cv_mode" in daily:
        modes = set(daily["cv_mode"].dropna())
        primary = (
            "leave-one-day-out" if "leave-one-day-out" in modes
            else "within-day" if "within-day" in modes
            else daily["cv_mode"].dropna().iloc[0]
        )
        daily = daily.loc[daily["cv_mode"].eq(primary)].copy()
    else:
        primary = comparison.get("config", {}).get("cv", "held-out")

    available = tuple(pd.unique(daily["distance_form"]))
    models = available if models is None else tuple(models)
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError("models must contain at least two unique distance forms")
    unknown = set(models).difference(available)
    if unknown:
        raise ValueError(f"Models have no held-out results: {sorted(unknown)}")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")

    paired = daily.pivot_table(
        index="held_out_day", columns="distance_form",
        values="nll_per_saccade", aggfunc="mean",
    ).reindex(columns=models).dropna()
    if len(paired) < 2:
        raise ValueError("Formal comparison requires at least two paired units")

    summary = pd.DataFrame({
        "model": models,
        "mean_held_out_nll": [float(paired[model].mean()) for model in models],
        "sem_across_units": [float(paired[model].sem()) for model in models],
        "n_paired_units": len(paired),
    }).sort_values("mean_held_out_nll").reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))

    rng = np.random.default_rng(random_state)
    alpha = (1 - float(confidence)) / 2
    rows = []
    for first_index, first in enumerate(models):
        for second in models[first_index + 1:]:
            difference = (paired[first] - paired[second]).to_numpy(float)
            draws = difference[rng.integers(
                0, len(difference),
                size=(int(n_bootstrap), len(difference)),
            )].mean(axis=1)
            lower, upper = np.quantile(draws, [alpha, 1 - alpha])
            mean = float(difference.mean())
            rows.append({
                "model_a": first,
                "model_b": second,
                "delta_nll_a_minus_b": mean,
                "ci_lower": float(lower),
                "ci_upper": float(upper),
                "better_model": (
                    first if upper < 0
                    else second if lower > 0
                    else "inconclusive"
                ),
                "n_paired_units": int(len(difference)),
            })
    pairwise = pd.DataFrame(rows)

    candidate = summary.loc[0, "model"]
    candidate_supported = True
    for row in pairwise.itertuples(index=False):
        if candidate in (row.model_a, row.model_b):
            candidate_supported &= row.better_model == candidate
    if candidate_supported:
        decision = (
            f"Prefer {candidate}: it has lower held-out NLL than every "
            f"alternative with {confidence:.0%} paired-bootstrap intervals "
            "excluding zero."
        )
    else:
        decision = (
            f"No unique winner at {confidence:.0%} confidence. {candidate} "
            "has the lowest mean held-out NLL, but does not formally beat "
            "every alternative."
        )
    return {
        "summary": summary,
        "pairwise": pairwise,
        "paired_nll": paired.reset_index(),
        "decision": decision,
        "config": {
            "models": models,
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap),
            "random_state": random_state,
            "validation": primary,
            "rule": "winner must beat every alternative with CI excluding zero",
        },
    }


def plot_nontracking_distance_form_parameters(comparison, model="saturating"):
    """Plot full and held-out-day nontracking distance-form parameters."""
    import matplotlib.pyplot as plt

    model = str(model).strip().lower()
    if model not in comparison["fits"]:
        available = ", ".join(comparison["fits"])
        raise ValueError(f"Unknown distance model {model!r}; choose from {available}")
    fit = comparison["fits"][model]
    parameters = fit["parameters"].copy()
    full_lookup = parameters.set_index("parameter")["estimate"]
    folds = comparison["fold_parameters"].loc[
        lambda frame: frame["distance_form"].eq(model)
    ].copy()
    distance_names = parameters.loc[
        parameters["parameter"].str.startswith("beta_"), "parameter"
    ].tolist()
    if fit["form"] == "spline":
        available = set(distance_names)
        distance_names = [
            f"beta_{part}_per_deg_{component}"
            for component in ("target_shared", "reward", "center")
            for part in ("near", "far")
            if f"beta_{part}_per_deg_{component}" in available
        ]
    figure, axes = plt.subplots(
        1, 2, figsize=(12.4, 4.5), constrained_layout=True
    )
    component_alphas = (
        None, "alpha_target_shared", "alpha_target_shared", "alpha_reward",
        "alpha_center",
    )
    labels = ("stay", "target1", "target2", "reward", "center")
    full_logits = np.asarray([
        0.0 if name is None else (
            full_lookup.loc[name] if name in full_lookup.index else -np.inf
        )
        for name in component_alphas
    ])
    full_logits -= full_logits.max()
    full_probabilities = np.exp(full_logits)
    full_probabilities /= full_probabilities.sum()
    fold_probabilities = []
    for _, group in folds.groupby("held_out_day", sort=False):
        lookup = group.set_index("parameter")["estimate"]
        required = {name for name in component_alphas
                    if name is not None and name in full_lookup.index}
        if not required.issubset(lookup.index):
            continue
        logits = np.asarray([
            0.0 if name is None else (
                lookup.loc[name] if name in lookup.index else -np.inf
            )
            for name in component_alphas
        ])
        logits -= logits.max()
        probability = np.exp(logits)
        fold_probabilities.append(probability / probability.sum())
    fold_probabilities = np.asarray(fold_probabilities)
    for position, estimate in enumerate(full_probabilities):
        if len(fold_probabilities):
            values = fold_probabilities[:, position]
            axes[0].scatter(
                position + np.linspace(-.10, .10, len(values)), values,
                color="#777777", alpha=.55, s=26,
            )
        axes[0].plot(position, estimate, "o", color="#0072B2", ms=8)
    axes[0].set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Endpoint weight probability")
    axes[0].set_title("Weights at centered distance features")

    for position, name in enumerate(distance_names):
        values = folds.loc[folds["parameter"].eq(name), "estimate"].to_numpy()
        axes[1].scatter(
            position + np.linspace(-.10, .10, len(values)), values,
            color="#777777", alpha=.55, s=26,
        )
        axes[1].plot(position, full_lookup.loc[name], "o", color="#0072B2", ms=8)
    parameter_labels = []
    for name in distance_names:
        label = name.replace("beta_", "").replace("_per_deg", "")
        label = label.replace("log1p_distance_", "log ")
        label = label.replace("saturating_", "sat ")
        label = label.replace("near_", "near ").replace("far_", "far ")
        label = label.replace("target_shared", "target")
        parameter_labels.append(label)
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xticks(
        range(len(distance_names)), parameter_labels, rotation=28, ha="right"
    )
    axes[1].set_ylabel("Log-weight coefficient")
    axes[1].set_title("Distance effects")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    figure.suptitle(
        f"Nontracking distance parameters: {model}\n"
        "blue = all data; gray = held-out-day training fits"
    )
    return figure, axes


def _nontracking_distance_form_weights(
    events, fit, weighting="saccade", reward_distance=None,
):
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    distances = events[[
        f"nontracking_distance_{name}_deg"
        for name in ("target1", "target2", "reward", "center")
    ]].to_numpy(float, copy=True)
    if reward_distance is not None:
        distances[:, 2] = float(reward_distance)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _nontracking_distance_form_basis(
        distances, sample_weight, fit["form"], basis_info=fit["basis_info"]
    )
    parameters = fit["parameters"]
    weights = _nontracking_distance_form_weight_matrix(
        parameters["estimate"], parameters["parameter"], features, fit["form"]
    )
    return weights, sample_weight, events


def plot_nontracking_reward_pull_vs_distance(
    comparison, *, model="saturating", n_bins=10, grid_points=150,
    confidence=0.95, n_bootstrap=2000, random_state=2026,
):
    """Compare nontracking reward pull with model-assisted empirical weights."""
    import matplotlib.pyplot as plt

    model = str(model).strip().lower()
    if model not in comparison["fits"]:
        available = ", ".join(comparison["fits"])
        raise ValueError(f"Unknown distance model {model!r}; choose from {available}")
    if int(n_bins) < 2 or int(grid_points) < 2:
        raise ValueError("n_bins and grid_points must both be at least 2")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")
    fit = comparison["fits"][model]
    weighting = comparison.get("config", {}).get("weighting", "saccade")
    weights, sample_weight, events = _nontracking_distance_form_weights(
        comparison["events"], fit, weighting=weighting
    )
    origin = events[["start_x", "start_y"]].to_numpy(float)
    observed = events[["end_x", "end_y"]].to_numpy(float) - origin
    names = ("target1", "target2", "reward", "center")
    vectors = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float) - origin
        for name in names
    ], axis=1)
    reward_index = names.index("reward")
    nonreward = np.ones(len(names), dtype=bool)
    nonreward[reward_index] = False
    nuisance_prediction = np.einsum(
        "nk,nkd->nd", weights[:, 1:][:, nonreward], vectors[:, nonreward]
    )
    reward_vector = vectors[:, reward_index]
    reward_norm_sq = np.sum(reward_vector ** 2, axis=1)
    numerator = np.sum(
        (observed - nuisance_prediction) * reward_vector, axis=1
    )
    empirical_weight = np.full(len(events), np.nan)
    np.divide(
        numerator, reward_norm_sq, out=empirical_weight,
        where=reward_norm_sq > 1e-10,
    )
    reward_distance = events[
        "nontracking_distance_reward_deg"
    ].to_numpy(float)
    finite = (
        np.isfinite(reward_distance) & np.isfinite(empirical_weight)
        & np.isfinite(sample_weight) & (sample_weight > 0)
    )
    if finite.sum() < int(n_bins) * 2:
        raise ValueError("Too few finite events for the requested distance bins")
    events = events.loc[finite].reset_index(drop=True)
    reward_distance = reward_distance[finite]
    empirical_weight = empirical_weight[finite]
    sample_weight = sample_weight[finite]
    edges = np.unique(np.quantile(
        reward_distance, np.linspace(0, 1, int(n_bins) + 1)
    ))
    if len(edges) < 3:
        raise ValueError("Reward distance has too few distinct values to bin")
    bin_index = np.clip(
        np.digitize(reward_distance, edges[1:-1], right=False),
        0, len(edges) - 2,
    )
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - float(confidence)) / 2.0
    rows = []
    for index in range(len(edges) - 1):
        selected = bin_index == index
        if not selected.any():
            continue
        day_estimates = []
        for day in pd.unique(events.loc[selected, "day_id"]):
            day_rows = selected & events["day_id"].eq(day).to_numpy()
            day_estimates.append(np.average(
                empirical_weight[day_rows], weights=sample_weight[day_rows]
            ))
        day_estimates = np.asarray(day_estimates, float)
        estimate = float(np.mean(day_estimates))
        if len(day_estimates) > 1 and int(n_bootstrap) > 0:
            draws = day_estimates[rng.integers(
                0, len(day_estimates),
                size=(int(n_bootstrap), len(day_estimates)),
            )].mean(axis=1)
            lower, upper = np.quantile(draws, [alpha, 1 - alpha])
        else:
            lower = upper = np.nan
        rows.append({
            "distance_deg": float(np.average(
                reward_distance[selected], weights=sample_weight[selected]
            )),
            "empirical_reward_weight": estimate,
            "ci_lower": float(lower), "ci_upper": float(upper),
            "n_events": int(selected.sum()),
            "n_days": int(len(day_estimates)),
        })
    empirical = pd.DataFrame(rows)
    lower_grid, upper_grid = np.quantile(reward_distance, [0.01, 0.99])
    distance_grid = np.linspace(lower_grid, upper_grid, int(grid_points))
    model_weight = []
    for distance in distance_grid:
        grid_weights, grid_sample_weight, _ = (
            _nontracking_distance_form_weights(
                comparison["events"], fit, weighting=weighting,
                reward_distance=distance,
            )
        )
        model_weight.append(np.average(
            grid_weights[:, 1 + reward_index], weights=grid_sample_weight
        ))
    figure, axis = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    axis.plot(
        distance_grid, model_weight, color="#0072B2", lw=2.3,
        label=f"Full {model} model",
    )
    valid_interval = np.isfinite(empirical["ci_lower"])
    if valid_interval.any():
        interval = empirical.loc[valid_interval]
        axis.errorbar(
            interval["distance_deg"], interval["empirical_reward_weight"],
            yerr=np.vstack([
                interval["empirical_reward_weight"] - interval["ci_lower"],
                interval["ci_upper"] - interval["empirical_reward_weight"],
            ]),
            fmt="none", ecolor="#666666", elinewidth=1.2, capsize=3,
            zorder=2,
        )
    axis.scatter(
        empirical["distance_deg"], empirical["empirical_reward_weight"],
        color="#666666", edgecolor="white", linewidth=0.5, s=42,
        label=f"Model-assisted data ({confidence:.0%} day bootstrap CI)",
        zorder=3,
    )
    axis.set_xlabel("Reward distance from pre-saccadic gaze (deg)")
    axis.set_ylabel("Reward endpoint weight")
    axis.set_title("Nontracking reward pull as a function of distance")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    return figure, axis, empirical


def _dynamic_distance_basis(distances, sample_weight, form, info=None):
    """Construct centered distance features for alternative log-weight forms."""
    form = str(form).strip().lower()
    if form not in {"constant", "linear", "log", "saturating", "spline"}:
        raise ValueError(
            "form must be constant, linear, log, saturating, or spline"
        )
    distances = np.asarray(distances, float)
    if form == "constant":
        return np.empty((len(distances), distances.shape[1], 0)), {"form": form}
    if info is None:
        if form == "log":
            transformed = np.log1p(distances)
            center = np.asarray([
                np.average(transformed[:, column], weights=sample_weight)
                for column in range(transformed.shape[1])
            ])
            info = {"form": form, "center": center}
        elif form == "saturating":
            center = np.asarray([
                np.average(distances[:, column], weights=sample_weight)
                for column in range(distances.shape[1])
            ])
            scale = np.asarray([
                np.sqrt(np.average(
                    (distances[:, column] - center[column]) ** 2,
                    weights=sample_weight,
                )) for column in range(distances.shape[1])
            ])
            scale = np.maximum(scale, 1e-6)
            raw = np.tanh((distances - center[None, :]) / scale[None, :])
            feature_center = np.asarray([
                np.average(raw[:, column], weights=sample_weight)
                for column in range(raw.shape[1])
            ])
            info = {
                "form": form, "center": center, "scale": scale,
                "feature_center": feature_center,
            }
        elif form == "spline":
            knots = []
            for column in range(distances.shape[1]):
                order = np.argsort(distances[:, column])
                ordered_distance = distances[order, column]
                ordered_weight = sample_weight[order]
                index = np.searchsorted(
                    np.cumsum(ordered_weight), .5 * np.sum(ordered_weight)
                )
                knots.append(ordered_distance[min(index, len(order) - 1)])
            knots = np.asarray(knots)
            near = np.minimum(distances - knots[None, :], 0.0)
            far = np.maximum(distances - knots[None, :], 0.0)
            info = {
                "form": form, "knots": knots,
                "near_center": np.asarray([
                    np.average(near[:, column], weights=sample_weight)
                    for column in range(near.shape[1])
                ]),
                "far_center": np.asarray([
                    np.average(far[:, column], weights=sample_weight)
                    for column in range(far.shape[1])
                ]),
            }
        else:
            center = np.asarray([
                np.average(distances[:, column], weights=sample_weight)
                for column in range(distances.shape[1])
            ])
            info = {"form": form, "center": center}
    if form == "log":
        first = np.log1p(distances) - np.asarray(info["center"])[None, :]
    elif form == "linear":
        first = distances - np.asarray(info["center"])[None, :]
    elif form == "saturating":
        first = np.tanh(
            (distances - np.asarray(info["center"])[None, :])
            / np.asarray(info["scale"])[None, :]
        ) - np.asarray(info["feature_center"])[None, :]
    else:
        knots = np.asarray(info["knots"])
        near = (
            np.minimum(distances - knots[None, :], 0.0)
            - np.asarray(info["near_center"])[None, :]
        )
        far = (
            np.maximum(distances - knots[None, :], 0.0)
            - np.asarray(info["far_center"])[None, :]
        )
        return np.stack([near, far], axis=2), info
    if form in {"linear", "log", "saturating"}:
        return first[:, :, None], info
    raise RuntimeError("Unhandled distance form")


def _fit_dynamic_distance_form_one(
    events, form, weighting="saccade", basis_info=None, learning_form="none",
    model_type="pooled", effect_group="day_id", random_effect_sd=0.5,
    active_attractors=None,
):
    active_attractors = (
        _DYNAMIC_ATTRACTORS if active_attractors is None
        else tuple(active_attractors)
    )
    if not active_attractors or len(set(active_attractors)) != len(active_attractors):
        raise ValueError("active_attractors must contain unique attractor names")
    unknown = set(active_attractors).difference(_DYNAMIC_ATTRACTORS)
    if unknown:
        raise ValueError(f"Unknown dynamic attractors: {sorted(unknown)}")
    active_columns = np.asarray([
        _DYNAMIC_ATTRACTORS.index(name) for name in active_attractors
    ], int)
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    all_locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[events[[f"{name}_x", f"{name}_y"]].to_numpy(float) for name in _DYNAMIC_ATTRACTORS],
    ], axis=1)
    locations = all_locations[:, np.r_[0, active_columns + 1], :]
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active_attractors
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, basis_info = _dynamic_distance_basis(
        distances, sample_weight, form, info=basis_info
    )
    learning_form = str(learning_form).strip().lower()
    if learning_form not in {"none", "linear", "log"}:
        raise ValueError("learning_form must be none, linear, or log")
    experience = np.maximum(events["trial"].to_numpy(float) - 1.0, 0.0)
    if learning_form == "linear":
        learning_predictor = experience / 10.0
    elif learning_form == "log":
        learning_predictor = np.log1p(experience)
    else:
        learning_predictor = np.zeros(len(events), float)
    n_basis = features.shape[2]
    n_attractors = len(active_attractors)
    requested_type, effective_type, group_design, effect_design_spec, group_labels = (
        _resolve_effect_structure(events, model_type, effect_group)
    )
    n_group_parameters = (
        group_design.shape[1] * n_attractors if effective_type != "pooled" else 0
    )
    base_parameter_count = n_attractors + n_basis * n_attractors + int(learning_form != "none")

    def weights_for(parameters):
        alpha = parameters[:n_attractors]
        distance_stop = n_attractors + n_basis * n_attractors
        coefficients = parameters[n_attractors:distance_stop].reshape(
            n_basis, n_attractors
        )
        logits_active = np.broadcast_to(alpha, (len(events), n_attractors)).copy()
        for basis_index in range(n_basis):
            logits_active += features[:, :, basis_index] * coefficients[basis_index][None, :]
        if learning_form != "none":
            if "reward" not in active_attractors:
                raise ValueError(
                    "A reward learning effect requires reward in active_attractors"
                )
            reward_column = active_attractors.index("reward")
            logits_active[:, reward_column] += parameters[distance_stop] * learning_predictor
        if n_group_parameters:
            offsets = parameters[base_parameter_count:].reshape(
                group_design.shape[1], n_attractors
            )
            logits_active += group_design @ offsets
        logits = np.c_[np.zeros(len(events)), logits_active]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        return weights / weights.sum(axis=1, keepdims=True)

    def objective(parameters):
        prediction = np.einsum("nk,nkd->nd", weights_for(parameters), locations)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        value = float(np.average(squared, weights=sample_weight))
        if effective_type == "random" and n_group_parameters:
            offsets = parameters[base_parameter_count:].reshape(
                group_design.shape[1], n_attractors
            )
            scales = _random_effect_scales(
                effect_design_spec, random_effect_sd
            )[:, None]
            value += float(np.sum((offsets / scales) ** 2)) / len(events)
        return value

    starts = []
    for alpha_value in (-3.0, -1.5, 0.0):
        base = np.full(n_attractors, alpha_value)
        coefficient = np.zeros((n_basis, n_attractors))
        learning_start = np.zeros(1) if learning_form != "none" else np.empty(0)
        starts.append(np.r_[base, coefficient.ravel(), learning_start,
                            np.zeros(n_group_parameters)])
        if n_basis:
            for slope in (-.1, .1):
                candidate = coefficient.copy(); candidate[0] = slope
                starts.append(np.r_[base, candidate.ravel(), learning_start,
                                    np.zeros(n_group_parameters)])
    bounds = [(-12, 12)] * n_attractors
    for basis_index in range(n_basis):
        bounds.extend([(-2.0, 2.0)] * n_attractors)
    if learning_form != "none":
        bounds.append((-2.0, 2.0))
    bounds.extend([(-6.0, 6.0)] * n_group_parameters)
    results = [minimize(objective, start, method="L-BFGS-B", bounds=bounds) for start in starts]
    result = min(results, key=lambda item: float(item.fun))
    parameters = np.asarray(result.x, float)
    weights = weights_for(parameters)
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(np.average(squared, weights=sample_weight) / 2), 1e-12)
    names = [f"alpha_{name}" for name in active_attractors]
    basis_labels = {
        "linear": ("linear_per_deg",),
        "log": ("log1p_distance",),
        "saturating": ("saturating",),
        "spline": ("near_per_deg", "far_per_deg"),
        "constant": (),
    }[form]
    for label in basis_labels:
        names.extend([f"beta_{label}_{name}" for name in active_attractors])
    if learning_form == "linear":
        names.append("gamma_reward_per_10_trials")
    elif learning_form == "log":
        names.append("gamma_reward_log1p_experience")
    return {
        "form": form, "learning_form": learning_form,
        "active_attractors": active_attractors,
        "parameters": pd.DataFrame({"parameter": names, "estimate": parameters[:base_parameter_count]}),
        "parameter_lookup": dict(zip(names, parameters[:base_parameter_count])), "basis_info": basis_info,
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=sample_weight))),
        "converged": bool(result.success), "message": str(result.message),
        "n_parameters": int(len(parameters)), "weights": weights,
        "model_type_requested": requested_type, "model_type": effective_type,
        "effect_group": effect_group, "effect_groups": group_labels,
        "effect_design_spec": effect_design_spec,
        "group_effect_parameters": parameters[base_parameter_count:].reshape(
            group_design.shape[1], n_attractors
        ) if n_group_parameters else np.empty((0, n_attractors)),
        "random_effect_sd": tuple(np.asarray(random_effect_sd, float).reshape(-1)),
    }


def _predict_dynamic_distance_form(events, fit, weighting):
    active_attractors = tuple(fit.get(
        "active_attractors", _DYNAMIC_ATTRACTORS
    ))
    active_columns = np.asarray([
        _DYNAMIC_ATTRACTORS.index(name) for name in active_attractors
    ], int)
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    all_locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[events[[f"{name}_x", f"{name}_y"]].to_numpy(float) for name in _DYNAMIC_ATTRACTORS],
    ], axis=1)
    locations = all_locations[:, np.r_[0, active_columns + 1], :]
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active_attractors
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _dynamic_distance_basis(
        distances, sample_weight, fit["form"], info=fit["basis_info"]
    )
    n_attractors = len(active_attractors); n_basis = features.shape[2]
    parameters = fit["parameters"]["estimate"].to_numpy(float)
    alpha = parameters[:n_attractors]
    distance_stop = n_attractors + n_basis * n_attractors
    coefficients = parameters[n_attractors:distance_stop].reshape(
        n_basis, n_attractors
    )
    logits_active = np.broadcast_to(alpha, (len(events), n_attractors)).copy()
    for basis_index in range(n_basis):
        logits_active += features[:, :, basis_index] * coefficients[basis_index][None, :]
    learning_form = fit.get("learning_form", "none")
    if learning_form != "none":
        experience = np.maximum(events["trial"].to_numpy(float) - 1.0, 0.0)
        learning_predictor = (
            experience / 10.0 if learning_form == "linear"
            else np.log1p(experience)
        )
        logits_active[:, active_attractors.index("reward")] += (
            parameters[distance_stop] * learning_predictor
        )
    if fit.get("model_type", "pooled") != "pooled":
        contrast = _effect_design_for_fit(events, fit)
        logits_active += contrast @ np.asarray(fit["group_effect_parameters"])
    logits = np.c_[np.zeros(len(events)), logits_active]
    logits -= logits.max(axis=1, keepdims=True); weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    prediction = np.einsum("nk,nkd->nd", weights, locations)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(fit["sigma_deg"] ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    return squared, nll, sample_weight


def _fit_dynamic_linear_gain_one(
    events, weighting="saccade", basis_info=None, gain_bounds=(0.1, 2.5),
    active_attractors=None, coherence_moderation=False, coherence_info=None,
    form="linear",
):
    """Fit a constant- or linear-distance model with movement gain.

    Unlike the standard dynamic model, this model has no start-position
    (``stay``) attractor.  External-attractor weights sum to one and select an
    equilibrium point; a positive gain scales the displacement from the
    saccade start toward that point.  Gains below/above one describe systematic
    under/overshoot without asking the stay weight to absorb movement gain.
    """
    active_attractors = (
        _DYNAMIC_ATTRACTORS if active_attractors is None
        else tuple(active_attractors)
    )
    if len(active_attractors) < 2 or len(set(active_attractors)) != len(active_attractors):
        raise ValueError("active_attractors must contain at least two unique names")
    unknown = set(active_attractors).difference(_DYNAMIC_ATTRACTORS)
    if unknown:
        raise ValueError(f"Unknown dynamic attractors: {sorted(unknown)}")
    gain_bounds = tuple(float(value) for value in gain_bounds)
    if len(gain_bounds) != 2 or not (0 < gain_bounds[0] < gain_bounds[1]):
        raise ValueError("gain_bounds must be two increasing positive values")
    form = str(form).strip().lower()
    if form not in {"constant", "linear"}:
        raise ValueError("gain-model form must be 'constant' or 'linear'")

    events = _add_dynamic_geometry(events).reset_index(drop=True)
    start = events[["start_x", "start_y"]].to_numpy(float)
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in active_attractors
    ], axis=1)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active_attractors
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, basis_info = _dynamic_distance_basis(
        distances, sample_weight, form, info=basis_info
    )
    n_attractors = len(active_attractors)
    n_basis = features.shape[2]
    coherence_z = None
    if coherence_moderation:
        coherence_column = "targetVisibility"
        if coherence_column not in events:
            raise ValueError(
                "Coherence moderation requires a targetVisibility column"
            )
        coherence = events[coherence_column].to_numpy(float)
        if not np.all(np.isfinite(coherence)):
            raise ValueError("targetVisibility contains non-finite values")
        if coherence_info is None:
            coherence_center = float(np.average(
                coherence, weights=sample_weight
            ))
            coherence_scale = float(np.sqrt(np.average(
                (coherence - coherence_center) ** 2, weights=sample_weight
            )))
            coherence_info = {
                "column": coherence_column,
                "center": coherence_center,
                "scale": coherence_scale,
            }
        else:
            coherence_info = dict(coherence_info)
            coherence_column = coherence_info.get(
                "column", coherence_column
            )
            coherence_center = float(coherence_info["center"])
            coherence_scale = float(coherence_info["scale"])
        if not np.isfinite(coherence_scale) or coherence_scale <= 1e-8:
            raise ValueError(
                "Coherence moderation requires variation in targetVisibility"
            )
        coherence_z = (coherence - coherence_center) / coherence_scale

    # The first external attractor is the logit reference.  Fixing its
    # intercept and coherence slope to zero identifies the external-only
    # softmax.  With the standard ordering this makes tracked the reference.
    def unpack(parameters):
        alpha = np.r_[0.0, parameters[:n_attractors - 1]]
        distance_start = n_attractors - 1
        distance_stop = distance_start + n_basis * n_attractors
        beta = parameters[distance_start:distance_stop].reshape(
            n_basis, n_attractors
        )
        if coherence_moderation:
            coherence_stop = distance_stop + n_attractors - 1
            gamma = np.r_[0.0, parameters[distance_stop:coherence_stop]]
        else:
            coherence_stop = distance_stop
            gamma = np.zeros(n_attractors, float)
        gain = float(np.exp(parameters[-1]))
        return alpha, beta, gamma, gain

    def predict(parameters):
        alpha, beta, gamma, gain = unpack(parameters)
        logits = np.broadcast_to(alpha, (len(events), n_attractors)).copy()
        for basis_index in range(n_basis):
            logits += (
                features[:, :, basis_index]
                * beta[basis_index][None, :]
            )
        if coherence_moderation:
            logits += coherence_z[:, None] * gamma[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        equilibrium = np.einsum("nk,nkd->nd", weights, locations)
        prediction = start + gain * (equilibrium - start)
        return prediction, weights

    def objective(parameters):
        prediction, _ = predict(parameters)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        return float(np.average(squared, weights=sample_weight))

    starts = []
    for alpha_value in (-1.5, 0.0, 1.5):
        alpha_start = np.full(n_attractors - 1, alpha_value)
        slopes = (-0.1, 0.0, 0.1) if n_basis else (0.0,)
        for slope in slopes:
            initial = [
                alpha_start,
                np.full(n_basis * n_attractors, slope),
            ]
            if coherence_moderation:
                initial.append(np.zeros(n_attractors - 1))
            initial.append(np.asarray([0.0]))
            starts.append(np.concatenate(initial))
    bounds = (
        [(-12.0, 12.0)] * (n_attractors - 1)
        + [(-2.0, 2.0)] * (n_basis * n_attractors)
        + ([(-4.0, 4.0)] * (n_attractors - 1) if coherence_moderation else [])
        + [(np.log(gain_bounds[0]), np.log(gain_bounds[1]))]
    )
    results = [
        minimize(objective, initial, method="L-BFGS-B", bounds=bounds)
        for initial in starts
    ]
    result = min(results, key=lambda item: float(item.fun))
    parameter_values = np.asarray(result.x, float)
    prediction, weights = predict(parameter_values)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(np.average(squared, weights=sample_weight) / 2), 1e-12)
    alpha, beta, gamma, gain = unpack(parameter_values)
    basis_labels = {
        "constant": (), "linear": ("linear_per_deg",),
    }[form]
    names = (
        [f"alpha_{name}" for name in active_attractors[1:]]
        + [
            f"beta_{label}_{name}"
            for label in basis_labels for name in active_attractors
        ]
        + (
            [f"gamma_coherence_sd_{name}" for name in active_attractors[1:]]
            if coherence_moderation else []
        )
        + ["log_gain"]
    )
    lookup = dict(zip(names, parameter_values))
    lookup["gain"] = gain
    return {
        "endpoint_model": (
            f"{form}_gain_coherence" if coherence_moderation
            else f"{form}_gain"
        ),
        "form": form,
        "learning_form": "none",
        "active_attractors": active_attractors,
        "reference_attractor": active_attractors[0],
        "parameters": pd.DataFrame({
            "parameter": names, "estimate": parameter_values,
        }),
        "parameter_lookup": lookup,
        "basis_info": basis_info,
        "gain": gain,
        "sigma_deg": float(np.sqrt(sigma2)),
        "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=sample_weight))),
        "converged": bool(result.success),
        "message": str(result.message),
        "n_parameters": int(len(parameter_values)),
        "weights": weights,
        "typical_weights": pd.DataFrame({
            "attractor": active_attractors,
            "weight": np.exp(alpha) / np.exp(alpha).sum(),
        }),
        "model_type_requested": "pooled",
        "model_type": "pooled",
        "effect_group": None,
        "gain_bounds": gain_bounds,
        "coherence_moderation": bool(coherence_moderation),
        "coherence_info": coherence_info,
    }


def _predict_dynamic_linear_gain(
    events, fit, weighting, return_component_pull=False,
    return_prediction=False,
):
    active_attractors = tuple(fit["active_attractors"])
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    start = events[["start_x", "start_y"]].to_numpy(float)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in active_attractors
    ], axis=1)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active_attractors
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _dynamic_distance_basis(
        distances, sample_weight, fit.get("form", "linear"),
        info=fit["basis_info"]
    )
    parameters = fit["parameter_lookup"]
    alpha = np.asarray([
        0.0 if name == fit["reference_attractor"]
        else parameters[f"alpha_{name}"]
        for name in active_attractors
    ])
    logits = np.broadcast_to(alpha, (len(events), len(active_attractors))).copy()
    basis_labels = {
        "constant": (), "linear": ("linear_per_deg",),
    }[fit.get("form", "linear")]
    for basis_index, label in enumerate(basis_labels):
        beta = np.asarray([
            parameters[f"beta_{label}_{name}"]
            for name in active_attractors
        ])
        logits += features[:, :, basis_index] * beta[None, :]
    if fit.get("coherence_moderation", False):
        coherence_info = fit.get("coherence_info") or {}
        coherence_column = coherence_info.get("column", "targetVisibility")
        if coherence_column not in events:
            raise ValueError(
                f"Coherence-moderated prediction requires {coherence_column}"
            )
        coherence = events[coherence_column].to_numpy(float)
        if not np.all(np.isfinite(coherence)):
            raise ValueError(f"{coherence_column} contains non-finite values")
        coherence_z = (
            coherence - float(coherence_info["center"])
        ) / float(coherence_info["scale"])
        gamma = np.asarray([
            0.0 if name == fit["reference_attractor"]
            else parameters[f"gamma_coherence_sd_{name}"]
            for name in active_attractors
        ])
        logits += coherence_z[:, None] * gamma[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits); weights /= weights.sum(axis=1, keepdims=True)
    equilibrium = np.einsum("nk,nkd->nd", weights, locations)
    prediction = start + float(fit["gain"]) * (equilibrium - start)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma2 = max(float(fit["sigma_deg"]) ** 2, 1e-12)
    nll = np.log(2 * np.pi * sigma2) + squared / (2 * sigma2)
    if return_component_pull:
        distances_from_start = np.linalg.norm(
            locations - start[:, None, :], axis=2
        )
        component_pull_deg = (
            float(fit["gain"]) * weights * distances_from_start
        )
        if return_prediction:
            return squared, nll, sample_weight, prediction, component_pull_deg
        return squared, nll, sample_weight, component_pull_deg
    if return_prediction:
        return squared, nll, sample_weight, prediction
    return squared, nll, sample_weight


def _fit_dynamic_linear_gain_student_t_one(
    events, initial_fit, weighting="saccade", df_bounds=(2.05, 200.0),
    truncation_radius_deg=None,
):
    """Jointly refit a dynamic gain mean under isotropic bivariate Student-t.

    When ``truncation_radius_deg`` is supplied, the density is normalized
    over the disk whose radius is that value.  This is a proper truncated
    likelihood, rather than clipping residuals after fitting.
    """
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    active = tuple(initial_fit["active_attractors"])
    form = str(initial_fit.get("form", "linear"))
    if form not in {"constant", "linear"}:
        raise ValueError("Student-t gain fitting supports constant or linear")
    df_bounds = tuple(float(value) for value in df_bounds)
    if len(df_bounds) != 2 or not (2 < df_bounds[0] < df_bounds[1]):
        raise ValueError("df_bounds must be increasing and above 2")
    if truncation_radius_deg is not None:
        truncation_radius_deg = float(truncation_radius_deg)
        if not np.isfinite(truncation_radius_deg) or truncation_radius_deg <= 0:
            raise ValueError("truncation_radius_deg must be finite and positive")
    start = events[["start_x", "start_y"]].to_numpy(float)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in active
    ], axis=1)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _dynamic_distance_basis(
        distances, sample_weight, form, info=initial_fit["basis_info"]
    )
    n_attractors = len(active)
    n_basis = features.shape[2]
    coherence_moderation = bool(initial_fit.get("coherence_moderation", False))
    coherence_z = None
    if coherence_moderation:
        coherence_info = dict(initial_fit["coherence_info"])
        coherence = events[
            coherence_info.get("column", "targetVisibility")
        ].to_numpy(float)
        coherence_z = (
            coherence - float(coherence_info["center"])
        ) / float(coherence_info["scale"])
    core_names = initial_fit["parameters"]["parameter"].tolist()
    core_initial = initial_fit["parameters"]["estimate"].to_numpy(float)
    gain_bounds = tuple(initial_fit.get("gain_bounds", (0.1, 2.5)))
    core_bounds = (
        [(-12.0, 12.0)] * (n_attractors - 1)
        + [(-2.0, 2.0)] * (n_basis * n_attractors)
        + (
            [(-4.0, 4.0)] * (n_attractors - 1)
            if coherence_moderation else []
        )
        + [(np.log(gain_bounds[0]), np.log(gain_bounds[1]))]
    )
    if len(core_bounds) != len(core_initial):
        raise ValueError("Initial Gaussian fit has incompatible parameters")

    def unpack_core(parameters):
        alpha = np.r_[0.0, parameters[:n_attractors - 1]]
        distance_start = n_attractors - 1
        distance_stop = distance_start + n_basis * n_attractors
        beta = parameters[distance_start:distance_stop].reshape(
            n_basis, n_attractors
        )
        if coherence_moderation:
            coherence_stop = distance_stop + n_attractors - 1
            gamma = np.r_[0.0, parameters[distance_stop:coherence_stop]]
        else:
            gamma = np.zeros(n_attractors, float)
        gain = float(np.exp(parameters[-1]))
        return alpha, beta, gamma, gain

    def predict(core_parameters):
        alpha, beta, gamma, gain = unpack_core(core_parameters)
        logits = np.broadcast_to(alpha, (len(events), n_attractors)).copy()
        for basis_index in range(n_basis):
            logits += features[:, :, basis_index] * beta[basis_index][None, :]
        if coherence_moderation:
            logits += coherence_z[:, None] * gamma[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        equilibrium = np.einsum("nk,nkd->nd", weights, locations)
        return start + gain * (equilibrium - start), weights

    def negative_log_likelihood(parameters):
        core = parameters[:len(core_initial)]
        sigma = float(np.exp(parameters[-2]))
        df = float(2.0 + np.exp(parameters[-1]))
        prediction, _ = predict(core)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        log_density = (
            gammaln((df + 2.0) / 2.0) - gammaln(df / 2.0)
            - np.log(df * np.pi) - 2.0 * np.log(sigma)
            - ((df + 2.0) / 2.0) * np.log1p(
                squared / (df * sigma ** 2)
            )
        )
        if truncation_radius_deg is not None:
            outside = squared >= truncation_radius_deg ** 2
            if np.any(outside):
                # Preserve a finite objective for L-BFGS-B while strongly
                # penalizing means that move observations outside support.
                excess = np.sqrt(squared[outside]) - truncation_radius_deg
                return float(1e8 + 1e6 * np.sum(excess ** 2))
            log_tail = -(df / 2.0) * np.log1p(
                truncation_radius_deg ** 2 / (df * sigma ** 2)
            )
            log_normalizer = np.log(-np.expm1(log_tail))
            log_density -= log_normalizer
        return float(-np.average(log_density, weights=sample_weight))

    sigma_start = max(float(initial_fit["sigma_deg"]), 1e-4)
    starts = [
        np.r_[core_initial, np.log(sigma_start), np.log(df - 2.0)]
        for df in (3.0, 5.0, 10.0, 30.0)
        if df_bounds[0] <= df <= df_bounds[1]
    ]
    if not starts:
        middle_df = np.sqrt(df_bounds[0] * df_bounds[1])
        starts = [
            np.r_[core_initial, np.log(sigma_start), np.log(middle_df - 2.0)]
        ]
    bounds = (
        core_bounds
        + [(np.log(0.02), np.log(30.0))]
        + [(np.log(df_bounds[0] - 2.0), np.log(df_bounds[1] - 2.0))]
    )
    optimizations = [
        minimize(
            negative_log_likelihood, initial, method="L-BFGS-B",
            bounds=bounds, options={"maxiter": 600},
        )
        for initial in starts
    ]
    optimization = min(optimizations, key=lambda item: float(item.fun))
    parameters = np.asarray(optimization.x, float)
    core = parameters[:len(core_initial)]
    sigma = float(np.exp(parameters[-2]))
    df = float(2.0 + np.exp(parameters[-1]))
    prediction, weights = predict(core)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    fitted = dict(initial_fit)
    fitted_names = core_names + ["log_sigma", "log_df_minus_two"]
    fitted_values = np.r_[core, parameters[-2:]]
    lookup = dict(zip(fitted_names, fitted_values))
    lookup.update({"sigma_deg": sigma, "student_t_df": df})
    error_model = (
        "truncated_student_t"
        if truncation_radius_deg is not None else "student_t"
    )
    fitted.update({
        "error_model": error_model,
        "endpoint_model": f"{form}_gain_coherence_{error_model}"
        if coherence_moderation else f"{form}_gain_{error_model}",
        "parameters": pd.DataFrame({
            "parameter": fitted_names, "estimate": fitted_values,
        }),
        "parameter_lookup": lookup,
        "gain": float(np.exp(core[-1])),
        "sigma_deg": sigma,
        "student_t_df": df,
        "truncation_radius_deg": truncation_radius_deg,
        "nll_per_saccade": float(optimization.fun),
        "rmse_2d_deg": float(np.sqrt(np.average(
            squared, weights=sample_weight
        ))),
        "n_parameters": int(len(fitted_values)),
        "weights": weights,
        "converged": bool(optimization.success),
        "message": str(optimization.message),
    })
    return fitted


def _fit_dynamic_linear_gain_gaussian_mixture_one(
    events, initial_fit, weighting="saccade",
    tail_probability_bounds=(0.005, 0.40), sigma_ratio_bounds=(1.05, 30.0),
):
    """Jointly refit a dynamic gain mean under a two-Gaussian residual mixture."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    active = tuple(initial_fit["active_attractors"])
    form = str(initial_fit.get("form", "linear"))
    if form not in {"constant", "linear"}:
        raise ValueError("Mixture gain fitting supports constant or linear")
    probability_bounds = tuple(float(x) for x in tail_probability_bounds)
    ratio_bounds = tuple(float(x) for x in sigma_ratio_bounds)
    if (
        len(probability_bounds) != 2
        or not (0 < probability_bounds[0] < probability_bounds[1] < 0.5)
    ):
        raise ValueError("tail_probability_bounds must lie within (0, 0.5)")
    if len(ratio_bounds) != 2 or not (1 < ratio_bounds[0] < ratio_bounds[1]):
        raise ValueError("sigma_ratio_bounds must be increasing and above 1")
    start = events[["start_x", "start_y"]].to_numpy(float)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in active
    ], axis=1)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active
    ]].to_numpy(float)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _dynamic_distance_basis(
        distances, sample_weight, form, info=initial_fit["basis_info"]
    )
    n_attractors = len(active)
    n_basis = features.shape[2]
    coherence_moderation = bool(initial_fit.get("coherence_moderation", False))
    coherence_z = None
    if coherence_moderation:
        coherence_info = dict(initial_fit["coherence_info"])
        coherence = events[
            coherence_info.get("column", "targetVisibility")
        ].to_numpy(float)
        coherence_z = (
            coherence - float(coherence_info["center"])
        ) / float(coherence_info["scale"])
    core_names = initial_fit["parameters"]["parameter"].tolist()
    core_initial = initial_fit["parameters"]["estimate"].to_numpy(float)
    gain_bounds = tuple(initial_fit.get("gain_bounds", (0.1, 2.5)))
    core_bounds = (
        [(-12.0, 12.0)] * (n_attractors - 1)
        + [(-2.0, 2.0)] * (n_basis * n_attractors)
        + (
            [(-4.0, 4.0)] * (n_attractors - 1)
            if coherence_moderation else []
        )
        + [(np.log(gain_bounds[0]), np.log(gain_bounds[1]))]
    )
    if len(core_bounds) != len(core_initial):
        raise ValueError("Initial Gaussian fit has incompatible parameters")

    def unpack_core(parameters):
        alpha = np.r_[0.0, parameters[:n_attractors - 1]]
        distance_start = n_attractors - 1
        distance_stop = distance_start + n_basis * n_attractors
        beta = parameters[distance_start:distance_stop].reshape(
            n_basis, n_attractors
        )
        if coherence_moderation:
            coherence_stop = distance_stop + n_attractors - 1
            gamma = np.r_[0.0, parameters[distance_stop:coherence_stop]]
        else:
            gamma = np.zeros(n_attractors, float)
        gain = float(np.exp(parameters[-1]))
        return alpha, beta, gamma, gain

    def predict(core_parameters):
        alpha, beta, gamma, gain = unpack_core(core_parameters)
        logits = np.broadcast_to(alpha, (len(events), n_attractors)).copy()
        for basis_index in range(n_basis):
            logits += features[:, :, basis_index] * beta[basis_index][None, :]
        if coherence_moderation:
            logits += coherence_z[:, None] * gamma[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        equilibrium = np.einsum("nk,nkd->nd", weights, locations)
        return start + gain * (equilibrium - start), weights

    def unpack_error(parameters):
        sigma_core = float(np.exp(parameters[-3]))
        sigma_ratio = float(np.exp(parameters[-2]))
        tail_probability = float(1.0 / (1.0 + np.exp(-parameters[-1])))
        return sigma_core, sigma_core * sigma_ratio, tail_probability

    def negative_log_likelihood(parameters):
        core = parameters[:len(core_initial)]
        sigma_core, sigma_tail, tail_probability = unpack_error(parameters)
        prediction, _ = predict(core)
        squared = np.sum((endpoint - prediction) ** 2, axis=1)
        core_log_density = (
            np.log1p(-tail_probability) - np.log(2.0 * np.pi)
            - 2.0 * np.log(sigma_core)
            - squared / (2.0 * sigma_core ** 2)
        )
        tail_log_density = (
            np.log(tail_probability) - np.log(2.0 * np.pi)
            - 2.0 * np.log(sigma_tail)
            - squared / (2.0 * sigma_tail ** 2)
        )
        log_density = logsumexp(
            np.vstack([core_log_density, tail_log_density]), axis=0
        )
        return float(-np.average(log_density, weights=sample_weight))

    gaussian_sigma = max(float(initial_fit["sigma_deg"]), 1e-4)
    starts = []
    for probability, core_fraction, ratio in (
        (0.05, 0.60, 3.0), (0.10, 0.50, 4.0),
        (0.20, 0.45, 5.0), (0.10, 0.75, 2.0),
    ):
        probability = np.clip(probability, *probability_bounds)
        ratio = np.clip(ratio, *ratio_bounds)
        logit_probability = np.log(probability / (1.0 - probability))
        starts.append(np.r_[
            core_initial, np.log(gaussian_sigma * core_fraction),
            np.log(ratio), logit_probability,
        ])
    probability_logit_bounds = tuple(
        np.log(value / (1.0 - value)) for value in probability_bounds
    )
    bounds = (
        core_bounds
        + [(np.log(0.02), np.log(30.0))]
        + [(np.log(ratio_bounds[0]), np.log(ratio_bounds[1]))]
        + [probability_logit_bounds]
    )
    optimizations = [
        minimize(
            negative_log_likelihood, initial, method="L-BFGS-B",
            bounds=bounds, options={"maxiter": 700},
        )
        for initial in starts
    ]
    optimization = min(optimizations, key=lambda item: float(item.fun))
    parameters = np.asarray(optimization.x, float)
    core = parameters[:len(core_initial)]
    sigma_core, sigma_tail, tail_probability = unpack_error(parameters)
    prediction, weights = predict(core)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    rms_sigma = float(np.sqrt(
        (1.0 - tail_probability) * sigma_core ** 2
        + tail_probability * sigma_tail ** 2
    ))
    fitted = dict(initial_fit)
    fitted_names = core_names + [
        "log_sigma_core", "log_sigma_ratio", "logit_tail_probability",
    ]
    fitted_values = np.r_[core, parameters[-3:]]
    lookup = dict(zip(fitted_names, fitted_values))
    lookup.update({
        "sigma_core_deg": sigma_core, "sigma_tail_deg": sigma_tail,
        "tail_probability": tail_probability, "sigma_deg": rms_sigma,
    })
    fitted.update({
        "error_model": "gaussian_mixture",
        "endpoint_model": f"{form}_gain_coherence_gaussian_mixture"
        if coherence_moderation else f"{form}_gain_gaussian_mixture",
        "parameters": pd.DataFrame({
            "parameter": fitted_names, "estimate": fitted_values,
        }),
        "parameter_lookup": lookup,
        "gain": float(np.exp(core[-1])),
        "sigma_deg": rms_sigma,
        "sigma_core_deg": sigma_core,
        "sigma_tail_deg": sigma_tail,
        "tail_probability": tail_probability,
        "nll_per_saccade": float(optimization.fun),
        "rmse_2d_deg": float(np.sqrt(np.average(
            squared, weights=sample_weight
        ))),
        "n_parameters": int(len(fitted_values)),
        "weights": weights,
        "converged": bool(optimization.success),
        "message": str(optimization.message),
    })
    return fitted


def _predict_dynamic_gain_gaussian_mixture(events, fit, weighting="saccade"):
    """Score a fitted two-Gaussian dynamic gain model."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    prediction, _ = _predict_dynamic_endpoint_mean(
        events, fit, "gaussian_mixture_gain"
    )
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    core = float(fit["sigma_core_deg"])
    tail = float(fit["sigma_tail_deg"])
    probability = float(fit["tail_probability"])
    log_density = logsumexp(np.vstack([
        np.log1p(-probability) - np.log(2.0 * np.pi)
        - 2.0 * np.log(core) - squared / (2.0 * core ** 2),
        np.log(probability) - np.log(2.0 * np.pi)
        - 2.0 * np.log(tail) - squared / (2.0 * tail ** 2),
    ]), axis=0)
    return (
        squared, -log_density, _dynamic_sample_weights(events, weighting),
        prediction,
    )


def _predict_dynamic_gain_student_t(events, fit, weighting="saccade"):
    """Score a fitted (optionally radially truncated) Student-t gain model."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    prediction, _ = _predict_dynamic_endpoint_mean(
        events, fit, "student_t_gain"
    )
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    squared = np.sum((endpoint - prediction) ** 2, axis=1)
    sigma = float(fit["sigma_deg"])
    df = float(fit["student_t_df"])
    log_density = (
        gammaln((df + 2.0) / 2.0) - gammaln(df / 2.0)
        - np.log(df * np.pi) - 2.0 * np.log(sigma)
        - ((df + 2.0) / 2.0) * np.log1p(
            squared / (df * sigma ** 2)
        )
    )
    truncation_radius = fit.get("truncation_radius_deg")
    if truncation_radius is not None:
        truncation_radius = float(truncation_radius)
        log_tail = -(df / 2.0) * np.log1p(
            truncation_radius ** 2 / (df * sigma ** 2)
        )
        log_density -= np.log(-np.expm1(log_tail))
        log_density = np.where(
            squared < truncation_radius ** 2, log_density, -np.inf
        )
    return (
        squared, -log_density, _dynamic_sample_weights(events, weighting),
        prediction,
    )


def fit_dynamic_stay_gain_comparison(
    events, *, weighting="saccade", gain_bounds=(0.1, 2.5), n_jobs=12,
    verbose=0, models=("linear_stay", "linear_gain"),
    model_type="pooled", stage_one_unit="day", within_unit_folds=5,
    min_saccades_per_unit=100, min_trials_per_unit=10,
):
    """Fit pooled or two-stage stay, gain, and coherence-gain models.

    The coherence candidate adds one standardized-coherence slope for each
    non-reference attractor.  Tracked is the reference: its intercept and
    coherence slope are fixed to zero.  Generalization is evaluated by
    Pooled generalization uses leave-one-day-out cross-validation. Two-stage
    fitting estimates one model per requested unit (day by default), averages
    coefficients with saccade-count weights, and compares candidates using
    within-unit held-out trials.
    """
    model_type = str(model_type).strip().lower().replace("_", "-")
    if model_type not in {"pooled", "2-stage", "two-stage"}:
        raise ValueError("model_type must be 'pooled' or '2-stage'")
    if model_type in {"2-stage", "two-stage"}:
        return _fit_two_stage_dynamic_stay_gain_comparison(
            events, weighting=weighting, gain_bounds=gain_bounds,
            n_jobs=n_jobs, verbose=verbose, models=models,
            stage_one_unit=stage_one_unit,
            within_unit_folds=within_unit_folds,
            min_saccades_per_unit=min_saccades_per_unit,
            min_trials_per_unit=min_trials_per_unit,
        )
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    days = pd.unique(events["day_id"])
    if len(days) < 2:
        raise ValueError("Stay/gain comparison requires at least two days")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    model_names = tuple(models)
    allowed_models = {"linear_stay", "linear_gain", "linear_gain_coherence"}
    if (
        not model_names or len(set(model_names)) != len(model_names)
        or set(model_names).difference(allowed_models)
    ):
        raise ValueError(
            "models must contain unique values chosen from "
            "'linear_stay', 'linear_gain', and 'linear_gain_coherence'"
        )

    def fit_model(frame, model_name):
        if model_name == "linear_stay":
            fit = _fit_dynamic_distance_form_one(
                frame, "linear", weighting, model_type="pooled",
                active_attractors=_DYNAMIC_ATTRACTORS,
            )
            fit["endpoint_model"] = "linear_stay"
            return fit
        return _fit_dynamic_linear_gain_one(
            frame, weighting=weighting, gain_bounds=gain_bounds,
            active_attractors=_DYNAMIC_ATTRACTORS,
            coherence_moderation=(model_name == "linear_gain_coherence"),
        )

    def predict_model(frame, fit, model_name):
        if model_name == "linear_stay":
            return _predict_dynamic_distance_form(frame, fit, weighting)
        return _predict_dynamic_linear_gain(frame, fit, weighting)

    full_fits = {}
    for model_name in model_names:
        with threadpool_limits(limits=1):
            full_fits[model_name] = fit_model(events, model_name)

    jobs = [(model_name, str(day)) for model_name in model_names for day in days]

    def fit_fold(model_name, held_out_day):
        test_rows = events["day_id"].astype(str).to_numpy() == str(held_out_day)
        train = events.loc[~test_rows].reset_index(drop=True)
        test = events.loc[test_rows].reset_index(drop=True)
        with threadpool_limits(limits=1):
            fold_fit = fit_model(train, model_name)
        squared, nll, weights = predict_model(test, fold_fit, model_name)
        parameter_rows = fold_fit["parameters"].copy()
        parameter_rows["model"] = model_name
        parameter_rows["held_out_day"] = str(held_out_day)
        if model_name.startswith("linear_gain"):
            parameter_rows = pd.concat([
                parameter_rows,
                pd.DataFrame({
                    "parameter": ["gain"], "estimate": [fold_fit["gain"]],
                    "model": [model_name], "held_out_day": [str(held_out_day)],
                }),
            ], ignore_index=True)
        return ({
            "model": model_name,
            "held_out_day": str(held_out_day),
            "n_saccades": len(test),
            "rmse_2d_deg": float(np.sqrt(np.average(squared, weights=weights))),
            "nll_per_saccade": float(np.average(nll, weights=weights)),
            "converged": bool(fold_fit["converged"]),
        }, parameter_rows, fold_fit)

    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    if workers == 1:
        fitted_jobs = [fit_fold(*job) for job in jobs]
    else:
        fitted_jobs = Parallel(n_jobs=workers, prefer="threads", verbose=int(verbose))(
            delayed(fit_fold)(*job) for job in jobs
        )
    daily_cv = pd.DataFrame([item[0] for item in fitted_jobs])
    fold_parameters = pd.concat([item[1] for item in fitted_jobs], ignore_index=True)
    cv_fits = {model_name: {} for model_name in model_names}
    for score, _, fold_fit in fitted_jobs:
        cv_fits[score["model"]][score["held_out_day"]] = fold_fit
    comparison_rows = []
    for model_name in model_names:
        fit = full_fits[model_name]
        selected = daily_cv.loc[daily_cv["model"] == model_name]
        weighted_nll = np.average(
            selected["nll_per_saccade"], weights=selected["n_saccades"]
        )
        weighted_mse = np.average(
            selected["rmse_2d_deg"] ** 2, weights=selected["n_saccades"]
        )
        comparison_rows.append({
            "model": model_name,
            "n_parameters": fit["n_parameters"],
            "n_days": len(days),
            "n_saccades": len(events),
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "day_mean_cv_nll": float(selected["nll_per_saccade"].mean()),
            "cv_nll_per_saccade": float(weighted_nll),
            "cv_rmse_2d_deg": float(np.sqrt(weighted_mse)),
            "converged": fit["converged"],
        })
    comparison = pd.DataFrame(comparison_rows).sort_values("cv_nll_per_saccade")
    return {
        "schema": "dynamic-stay-gain-comparison-v1",
        "events": events,
        "fits": full_fits,
        "comparison": comparison,
        "daily_cv": daily_cv,
        "fold_parameters": fold_parameters,
        "cv_fits": cv_fits,
        "config": {
            "model_type": "pooled",
            "weighting": weighting,
            "gain_bounds": tuple(gain_bounds),
            "cv_mode": "leave-one-day-out",
            "n_jobs": int(n_jobs),
            "parallel_axis": "model_by_held_out_day",
            "active_attractors": _DYNAMIC_ATTRACTORS,
            "models": model_names,
        },
    }


def _fit_two_stage_dynamic_stay_gain_comparison(
    events, *, weighting="saccade", gain_bounds=(0.1, 2.5), n_jobs=12,
    verbose=0, models=("linear_stay", "linear_gain"),
    stage_one_unit="day", within_unit_folds=5,
    min_saccades_per_unit=100, min_trials_per_unit=10,
):
    """Fit one stay/gain model per day or block and aggregate coefficients."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    model_names = tuple(models)
    allowed_models = {"linear_stay", "linear_gain", "linear_gain_coherence"}
    if (
        not model_names or len(set(model_names)) != len(model_names)
        or set(model_names).difference(allowed_models)
    ):
        raise ValueError(
            "models must contain unique values chosen from "
            "'linear_stay', 'linear_gain', and 'linear_gain_coherence'"
        )
    stage_one_unit = str(stage_one_unit).strip().lower()
    if stage_one_unit not in {"day", "block"}:
        raise ValueError("stage_one_unit must be 'day' or 'block'")
    if int(within_unit_folds) < 2:
        raise ValueError("within_unit_folds must be at least 2")
    if int(min_saccades_per_unit) < 10:
        raise ValueError("min_saccades_per_unit must be at least 10")
    if int(min_trials_per_unit) < 2:
        raise ValueError("min_trials_per_unit must be at least 2")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    required = {"day_id", "block", "trial"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(
            "Two-stage stay/gain fitting requires columns: "
            + ", ".join(sorted(missing))
        )

    events["_two_stage_unit_id"] = events["day_id"].astype(str)
    if stage_one_unit == "block":
        events["_two_stage_unit_id"] += (
            "|block=" + events["block"].astype(str)
        )
    eligible, excluded_rows = [], []
    for unit_id, frame in events.groupby("_two_stage_unit_id", sort=False):
        frame = frame.reset_index(drop=True)
        n_trials = int(frame[["block", "trial"]].drop_duplicates().shape[0])
        reason = ""
        if len(frame) < int(min_saccades_per_unit):
            reason = "too_few_saccades"
        elif n_trials < int(min_trials_per_unit):
            reason = "too_few_trials"
        if reason:
            excluded_rows.append({
                "unit_id": str(unit_id),
                "day_id": str(frame["day_id"].iloc[0]),
                "block": (
                    frame["block"].iloc[0]
                    if stage_one_unit == "block" else np.nan
                ),
                "n_saccades": int(len(frame)), "n_trials": n_trials,
                "reason": reason,
            })
        else:
            eligible.append((str(unit_id), frame))
    if len(eligible) < 2:
        raise ValueError(
            f"Two-stage fitting requires at least two eligible {stage_one_unit}s"
        )
    eligible_events = pd.concat(
        [frame for _, frame in eligible], ignore_index=True
    )
    distances = eligible_events[[
        f"dynamic_distance_{name}_deg" for name in _DYNAMIC_ATTRACTORS
    ]].to_numpy(float)
    global_weight = _dynamic_sample_weights(eligible_events, weighting)
    _, shared_basis_info = _dynamic_distance_basis(
        distances, global_weight, "linear"
    )
    shared_coherence_info = None
    if "linear_gain_coherence" in model_names:
        coherence = eligible_events["targetVisibility"].to_numpy(float)
        center = float(np.average(coherence, weights=global_weight))
        scale = float(np.sqrt(np.average(
            (coherence - center) ** 2, weights=global_weight
        )))
        if not np.isfinite(scale) or scale <= 1e-8:
            raise ValueError(
                "Coherence moderation requires variation in targetVisibility"
            )
        shared_coherence_info = {
            "column": "targetVisibility", "center": center, "scale": scale,
        }

    def fit_model(frame, model_name):
        if model_name == "linear_stay":
            fit = _fit_dynamic_distance_form_one(
                frame, "linear", weighting=weighting,
                basis_info=shared_basis_info, model_type="pooled",
                active_attractors=_DYNAMIC_ATTRACTORS,
            )
            fit["endpoint_model"] = "linear_stay"
            return fit
        return _fit_dynamic_linear_gain_one(
            frame, weighting=weighting, basis_info=shared_basis_info,
            gain_bounds=gain_bounds, active_attractors=_DYNAMIC_ATTRACTORS,
            coherence_moderation=(model_name == "linear_gain_coherence"),
            coherence_info=(
                shared_coherence_info
                if model_name == "linear_gain_coherence" else None
            ),
        )

    def predict_model(frame, fit, model_name):
        if model_name == "linear_stay":
            return _predict_dynamic_distance_form(frame, fit, weighting)
        return _predict_dynamic_linear_gain(frame, fit, weighting)

    def fit_unit(unit_id, frame, model_name):
        with threadpool_limits(limits=1):
            full_fit = fit_model(frame, model_name)
        train_squared, train_nll, train_weight = predict_model(
            frame, full_fit, model_name
        )
        trial_key = frame["block"].astype(str) + "|" + frame["trial"].astype(str)
        trial_codes = pd.factorize(trial_key, sort=True)[0]
        n_folds = min(int(within_unit_folds), int(trial_codes.max() + 1))
        assignments = trial_codes % n_folds
        cv_squared_sum = cv_nll_sum = cv_weight_sum = 0.0
        n_cv = 0
        for fold in range(n_folds):
            test_rows = assignments == fold
            train_rows = ~test_rows
            if test_rows.sum() == 0 or train_rows.sum() < 10:
                continue
            train = frame.loc[train_rows].reset_index(drop=True)
            test = frame.loc[test_rows].reset_index(drop=True)
            with threadpool_limits(limits=1):
                fold_fit = fit_model(train, model_name)
            squared, nll, fold_weight = predict_model(
                test, fold_fit, model_name
            )
            cv_squared_sum += float(np.sum(squared * fold_weight))
            cv_nll_sum += float(np.sum(nll * fold_weight))
            cv_weight_sum += float(np.sum(fold_weight))
            n_cv += int(len(test))
        return {
            "unit_id": unit_id, "model": model_name, "fit": full_fit,
            "n_saccades": int(len(frame)),
            "n_trials": int(frame[["block", "trial"]].drop_duplicates().shape[0]),
            "day_id": str(frame["day_id"].iloc[0]),
            "block": (
                frame["block"].iloc[0]
                if stage_one_unit == "block" else np.nan
            ),
            "train_squared_sum": float(np.sum(train_squared * train_weight)),
            "train_nll_sum": float(np.sum(train_nll * train_weight)),
            "train_weight_sum": float(np.sum(train_weight)),
            "cv_squared_sum": cv_squared_sum, "cv_nll_sum": cv_nll_sum,
            "cv_weight_sum": cv_weight_sum, "n_cv_saccades": n_cv,
        }

    jobs = [
        (unit_id, frame, model_name)
        for unit_id, frame in eligible for model_name in model_names
    ]
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    fitted_units = (
        [fit_unit(*job) for job in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_unit)(*job) for job in jobs)
    )

    unit_fits = {model_name: {} for model_name in model_names}
    parameter_rows, score_rows = [], []
    for result in fitted_units:
        model_name = result["model"]
        unit_id = result["unit_id"]
        fit = result["fit"]
        unit_fits[model_name][unit_id] = fit
        common = {
            "model": model_name, "unit_id": unit_id,
            "held_out_day": unit_id, "day_id": result["day_id"],
            "block": result["block"], "n_saccades": result["n_saccades"],
            "n_trials": result["n_trials"],
        }
        for parameter in fit["parameters"].itertuples(index=False):
            parameter_rows.append({
                **common, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "converged": bool(fit["converged"]),
            })
        if model_name.startswith("linear_gain"):
            parameter_rows.append({
                **common, "parameter": "gain", "estimate": float(fit["gain"]),
                "converged": bool(fit["converged"]),
            })
        cv_weight = result["cv_weight_sum"]
        score_rows.append({
            **common,
            "train_rmse_2d_deg": float(np.sqrt(
                result["train_squared_sum"] / result["train_weight_sum"]
            )),
            "train_nll_per_saccade": float(
                result["train_nll_sum"] / result["train_weight_sum"]
            ),
            "rmse_2d_deg": (
                float(np.sqrt(result["cv_squared_sum"] / cv_weight))
                if cv_weight else np.nan
            ),
            "nll_per_saccade": (
                float(result["cv_nll_sum"] / cv_weight)
                if cv_weight else np.nan
            ),
            "n_cv_saccades": result["n_cv_saccades"],
            "converged": bool(fit["converged"]),
        })
    unit_parameters = pd.DataFrame(parameter_rows)
    daily_cv = pd.DataFrame(score_rows)

    summary_rows = []
    for (model_name, parameter), group in unit_parameters.groupby(
        ["model", "parameter"], sort=False
    ):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        mean = float(np.average(values, weights=weights))
        denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
        variance = (
            float(np.sum(weights * (values - mean) ** 2) / denominator)
            if denominator > 0 else np.nan
        )
        effective_n = float(weights.sum() ** 2 / np.sum(weights ** 2))
        summary_rows.append({
            "model": model_name, "parameter": parameter, "estimate": mean,
            "weighted_sd_across_units": float(np.sqrt(variance)),
            "weighted_sem_across_units": (
                float(np.sqrt(variance / effective_n))
                if np.isfinite(variance) and effective_n > 0 else np.nan
            ),
            "n_units": int(len(group)), "n_saccades": int(weights.sum()),
            "effective_n_units": effective_n,
        })
    parameter_summary = pd.DataFrame(summary_rows)

    aggregate_fits = {}
    for model_name in model_names:
        model_summary = parameter_summary.loc[
            lambda frame: frame["model"].eq(model_name)
        ].set_index("parameter")
        first_fit = next(iter(unit_fits[model_name].values()))
        aggregate = dict(first_fit)
        core_names = first_fit["parameters"]["parameter"].tolist()
        core_values = model_summary.reindex(core_names)["estimate"].to_numpy(float)
        aggregate["parameters"] = pd.DataFrame({
            "parameter": core_names, "estimate": core_values,
        })
        aggregate["parameter_lookup"] = dict(zip(core_names, core_values))
        if model_name.startswith("linear_gain"):
            aggregate["gain"] = float(np.exp(
                aggregate["parameter_lookup"]["log_gain"]
            ))
            aggregate["parameter_lookup"]["gain"] = aggregate["gain"]
        alpha = (
            np.r_[0.0, [
                aggregate["parameter_lookup"][f"alpha_{name}"]
                for name in _DYNAMIC_ATTRACTORS[1:]
            ]]
            if model_name.startswith("linear_gain") else
            np.r_[0.0, [
                aggregate["parameter_lookup"][f"alpha_{name}"]
                for name in _DYNAMIC_ATTRACTORS
            ]]
        )
        probabilities = np.exp(alpha - np.max(alpha))
        probabilities /= probabilities.sum()
        aggregate["typical_weights"] = pd.DataFrame({
            "attractor": (
                _DYNAMIC_ATTRACTORS if model_name.startswith("linear_gain")
                else ("stay",) + _DYNAMIC_ATTRACTORS
            ),
            "weight": probabilities,
        })
        model_results = [
            result for result in fitted_units if result["model"] == model_name
        ]
        result_weights = np.asarray([
            result["n_saccades"] for result in model_results
        ], float)
        aggregate["sigma_deg"] = float(np.sqrt(np.average([
            result["fit"]["sigma_deg"] ** 2 for result in model_results
        ], weights=result_weights)))
        aggregate["rmse_2d_deg"] = float(np.sqrt(np.average([
            result["fit"]["rmse_2d_deg"] ** 2 for result in model_results
        ], weights=result_weights)))
        aggregate["converged"] = bool(all(
            result["fit"]["converged"] for result in model_results
        ))
        aggregate["coefficient_source"] = (
            f"sample-weighted {stage_one_unit}-level estimates"
        )
        aggregate_fits[model_name] = aggregate

    comparison_rows = []
    for model_name in model_names:
        scores = daily_cv.loc[lambda frame: frame["model"].eq(model_name)]
        valid = scores.loc[np.isfinite(scores["nll_per_saccade"])]
        comparison_rows.append({
            "model": model_name,
            "n_parameters": aggregate_fits[model_name]["n_parameters"],
            "n_days": int(valid["day_id"].nunique()),
            "n_units": int(len(valid)),
            "n_saccades": int(valid["n_saccades"].sum()),
            "train_rmse_2d_deg": float(np.average(
                scores["train_rmse_2d_deg"], weights=scores["n_saccades"]
            )),
            "day_mean_cv_nll": float(valid["nll_per_saccade"].mean()),
            "cv_nll_per_saccade": float(np.average(
                valid["nll_per_saccade"], weights=valid["n_saccades"]
            )),
            "cv_rmse_2d_deg": float(np.sqrt(np.average(
                valid["rmse_2d_deg"] ** 2, weights=valid["n_saccades"]
            ))),
            "converged": aggregate_fits[model_name]["converged"],
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "cv_nll_per_saccade"
    ).reset_index(drop=True)
    return {
        "schema": "dynamic-stay-gain-comparison-v1",
        "events": eligible_events.drop(columns="_two_stage_unit_id"),
        "fits": aggregate_fits, "unit_fits": unit_fits,
        "comparison": comparison, "daily_cv": daily_cv,
        "fold_parameters": unit_parameters,
        "unit_parameters": unit_parameters,
        "parameter_summary": parameter_summary,
        "excluded_units": pd.DataFrame(excluded_rows),
        "config": {
            "model_type": "2-stage", "stage_one_unit": stage_one_unit,
            "stage_two_weighting": "n_saccades", "weighting": weighting,
            "gain_bounds": tuple(gain_bounds), "models": model_names,
            "within_unit_folds": int(within_unit_folds),
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
            "n_jobs": int(n_jobs), "parallel_axis": f"{stage_one_unit}_by_model",
            "active_attractors": _DYNAMIC_ATTRACTORS,
        },
    }


def compare_dynamic_stay_gain_models(
    fitted, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
    model_a="linear_gain", model_b="linear_stay",
):
    """Paired unit-bootstrap inference for candidate A minus candidate B NLL."""
    if fitted.get("schema") != "dynamic-stay-gain-comparison-v1":
        raise ValueError("Expected a dynamic stay/gain comparison result")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")
    available = set(fitted.get("fits", {}))
    if model_a not in available or model_b not in available:
        raise KeyError(
            f"Requested comparison {model_a!r} vs {model_b!r}; available "
            f"models are {', '.join(sorted(available))}"
        )
    paired = fitted["daily_cv"].pivot(
        index="held_out_day", columns="model", values="nll_per_saccade"
    ).dropna(subset=[model_a, model_b])
    difference = (paired[model_a] - paired[model_b]).to_numpy(float)
    if not len(difference):
        raise ValueError("No paired held-out days were available")
    rng = np.random.default_rng(random_state)
    sampled = rng.choice(
        difference, size=(int(n_bootstrap), len(difference)), replace=True
    ).mean(axis=1)
    alpha = 1.0 - float(confidence)
    lower, upper = np.quantile(sampled, [alpha / 2, 1 - alpha / 2])
    estimate = float(difference.mean())
    if upper < 0:
        decision = model_a
    elif lower > 0:
        decision = model_b
    else:
        decision = "inconclusive"
    summary = pd.DataFrame([{
        "contrast": f"{model_a} minus {model_b} held-out NLL",
        "estimate": estimate,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence": float(confidence),
        "n_days": len(difference),
        "preferred_model": decision,
    }])
    return summary, paired.reset_index()


def plot_dynamic_stay_gain_parameters(
    fitted, model_name="linear_gain", *, point_size=9,
    show_cv_fits=True, remove_top_right_spines=False,
):
    """Plot weights and distance effects for a fitted stay/gain candidate.

    For pooled results, gray points are leave-one-day-out training fits. For
    two-stage results, they are the stage-one day/block fits. The colored point
    is the pooled fit or the sample-weighted stage-two aggregate.
    The gain candidate has an additional panel for its natural-scale movement
    gain, with one denoting movement exactly to the external equilibrium.  The
    coherence candidate also shows its three log-weight slopes relative to the
    tracked reference, per one training-set SD increase in coherence.
    """
    import matplotlib.pyplot as plt

    if fitted.get("schema") != "dynamic-stay-gain-comparison-v1":
        raise ValueError("Expected a dynamic stay/gain comparison result")
    if model_name not in fitted.get("fits", {}):
        available = ", ".join(fitted.get("fits", {}))
        raise KeyError(f"Unknown model {model_name!r}; choose from {available}")
    fit = fitted["fits"][model_name]
    active = tuple(fit["active_attractors"])
    fold_parameters = fitted["fold_parameters"].loc[
        lambda frame: frame["model"].eq(model_name)
    ]
    fold_table = fold_parameters.pivot(
        index="held_out_day", columns="parameter", values="estimate"
    )

    is_gain = model_name.startswith("linear_gain")
    has_coherence = bool(fit.get("coherence_moderation", False))
    if is_gain:
        alpha_names = [f"alpha_{name}" for name in active[1:]]
        full_alpha = np.r_[0.0, [
            fit["parameter_lookup"][name] for name in alpha_names
        ]]
        fold_alpha = np.c_[
            np.zeros(len(fold_table)),
            fold_table.reindex(columns=alpha_names).to_numpy(float),
        ]
        weight_labels = active
    else:
        alpha_names = [f"alpha_{name}" for name in active]
        full_alpha = np.r_[0.0, [
            fit["parameter_lookup"][name] for name in alpha_names
        ]]
        fold_alpha = np.c_[
            np.zeros(len(fold_table)),
            fold_table.reindex(columns=alpha_names).to_numpy(float),
        ]
        weight_labels = ("stay",) + active

    def softmax_rows(values):
        values = np.asarray(values, float)
        values = values - np.nanmax(values, axis=-1, keepdims=True)
        probabilities = np.exp(values)
        return probabilities / np.nansum(probabilities, axis=-1, keepdims=True)

    full_weights = softmax_rows(full_alpha[None, :])[0]
    fold_weights = softmax_rows(fold_alpha) if len(fold_alpha) else np.empty(
        (0, len(full_weights))
    )
    beta_names = [f"beta_linear_per_deg_{name}" for name in active]
    full_beta = np.asarray([
        fit["parameter_lookup"][name] for name in beta_names
    ], float)
    fold_beta = fold_table.reindex(columns=beta_names).to_numpy(float)

    panels = ["weights", "distance"]
    if has_coherence:
        panels.append("coherence")
    if is_gain:
        panels.append("gain")
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.3 * len(panels), 4.1),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()

    def draw(axis, full_values, cv_values, labels, color, reference=None):
        positions = np.arange(len(labels))
        if show_cv_fits and len(cv_values):
            for position, values in enumerate(np.asarray(cv_values).T):
                finite = values[np.isfinite(values)]
                offsets = np.linspace(-0.10, 0.10, len(finite))
                axis.scatter(
                    position + offsets, finite, color="#888888", alpha=0.55,
                    s=0.38 * point_size ** 2, zorder=2,
                )
        axis.plot(
            positions, full_values, "o", color=color, ms=point_size,
            linestyle="none", zorder=3,
        )
        if reference is not None:
            axis.axhline(reference, color="black", ls="--", lw=1)
        axis.set_xticks(positions, labels, rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.2)

    draw(
        axes[0], full_weights, fold_weights, weight_labels, "#56B4E9",
    )
    axes[0].set_ylabel("Endpoint weight")
    axes[0].set_title("Weights at typical distances")
    draw(
        axes[1], full_beta, fold_beta, active, "#0072B2", reference=0.0,
    )
    axes[1].set_ylabel("Log-weight change per degree")
    axes[1].set_title("Distance moderation")

    next_panel = 2
    if has_coherence:
        gamma_names = [f"gamma_coherence_sd_{name}" for name in active[1:]]
        full_gamma = np.asarray([
            fit["parameter_lookup"][name] for name in gamma_names
        ], float)
        fold_gamma = fold_table.reindex(columns=gamma_names).to_numpy(float)
        draw(
            axes[next_panel], full_gamma, fold_gamma, active[1:],
            "#009E73", reference=0.0,
        )
        axes[next_panel].set_ylabel("Log-weight change per coherence SD")
        axes[next_panel].set_title("Coherence moderation vs tracked")
        next_panel += 1
    if is_gain:
        cv_gain = fold_table.reindex(columns=["gain"]).to_numpy(float)
        draw(
            axes[next_panel], np.asarray([fit["gain"]]), cv_gain,
            ("gain",), "#D55E00", reference=1.0,
        )
        axes[next_panel].set_ylabel("Movement gain")
        axes[next_panel].set_title("Movement scaling")
    if remove_top_right_spines:
        for axis in axes:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return figure, axes


def _predict_dynamic_endpoint_mean(
    events, fit, model_name, *, exclude_attractors=(),
):
    """Return mean endpoints for a fitted dynamic stay or gain model.

    This accepts both the legacy named stay/gain candidates and the newer
    configurable constant/linear gain fits. ``model_name`` is retained for
    backwards compatibility; the fitted object is authoritative for the
    endpoint formulation, distance form, and active attractors.
    """
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    active = tuple(fit["active_attractors"])
    start = events[["start_x", "start_y"]].to_numpy(float)
    locations = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float)
        for name in active
    ], axis=1)
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active
    ]].to_numpy(float)
    form = str(fit.get("form", "linear")).strip().lower()
    features, _ = _dynamic_distance_basis(
        distances, np.ones(len(events)), form, info=fit["basis_info"]
    )
    lookup = fit["parameter_lookup"]
    exclude_attractors = tuple(exclude_attractors)
    unknown = set(exclude_attractors).difference(_DYNAMIC_ATTRACTORS)
    if unknown:
        raise ValueError(f"Unknown attractors: {sorted(unknown)}")
    excluded_active = tuple(
        name for name in exclude_attractors if name in active
    )
    endpoint_model = str(fit.get("endpoint_model", ""))
    is_gain = (
        endpoint_model == "gain" or "gain" in endpoint_model
        or str(model_name).startswith("linear_gain")
    )
    if is_gain:
        reference = fit["reference_attractor"]
        alpha = np.asarray([
            0.0 if name == reference else lookup[f"alpha_{name}"]
            for name in active
        ])
        logits = np.broadcast_to(alpha, (len(events), len(active))).copy()
        basis_labels = {
            "constant": (), "linear": ("linear_per_deg",),
        }
        if form not in basis_labels:
            raise ValueError(
                "Dynamic gain endpoint prediction currently supports "
                "constant and linear distance forms"
            )
        for basis_index, label in enumerate(basis_labels[form]):
            beta = np.asarray([
                lookup[f"beta_{label}_{name}"] for name in active
            ])
            logits += features[:, :, basis_index] * beta[None, :]
        if fit.get("coherence_moderation", False):
            coherence_info = fit.get("coherence_info") or {}
            coherence_column = coherence_info.get(
                "column", "targetVisibility"
            )
            if coherence_column not in events:
                raise ValueError(
                    "Coherence-moderated prediction requires "
                    f"{coherence_column}"
                )
            coherence = events[coherence_column].to_numpy(float)
            coherence_z = (
                coherence - float(coherence_info["center"])
            ) / float(coherence_info["scale"])
            gamma = np.asarray([
                0.0 if name == reference
                else lookup[f"gamma_coherence_sd_{name}"]
                for name in active
            ])
            logits += coherence_z[:, None] * gamma[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits); weights /= weights.sum(axis=1, keepdims=True)
        for name in excluded_active:
            weights[:, active.index(name)] = 0.0
        if np.any(weights.sum(axis=1) <= 0):
            raise ValueError("Cannot ablate every active attractor")
        weights /= weights.sum(axis=1, keepdims=True)
        equilibrium = np.einsum("nk,nkd->nd", weights, locations)
        prediction = start + float(fit["gain"]) * (equilibrium - start)
        return prediction, weights
    if model_name != "linear_stay":
        raise ValueError(
            "model_name must be linear_stay, linear_gain, or "
            "linear_gain_coherence"
        )
    beta = np.asarray([
        lookup[f"beta_linear_per_deg_{name}"] for name in active
    ])
    alpha = np.asarray([lookup[f"alpha_{name}"] for name in active])
    active_logits = alpha[None, :] + features[:, :, 0] * beta[None, :]
    logits = np.c_[np.zeros(len(events)), active_logits]
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits); weights /= weights.sum(axis=1, keepdims=True)
    for name in excluded_active:
        weights[:, 1 + active.index(name)] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    all_locations = np.concatenate([start[:, None, :], locations], axis=1)
    return np.einsum("nk,nkd->nd", weights, all_locations), weights


def dynamic_tracking_bias_posterior_predictive(
    fitted, model_name="linear_gain", *, n_simulations=2000,
    confidence=0.95, random_state=2026, cross_validated=True,
    n_distance_bins=10, n_coherence_bins=None,
    two_stage_prediction="aggregate", tracking_reference="model",
):
    """Simulate reward-directed endpoint bias during tracking.

    With ``cross_validated=True``, pooled predictions use a fit that omitted
    each day. For two-stage results, ``two_stage_prediction='aggregate'`` uses
    the stage-two coefficients, ``'stage-one'`` reconstructs each unit using
    its own already-fitted day/block model, and ``'integrated'`` applies every
    unit model to every geometry and averages predictions using stage-two
    sample-size weights. Simulations retain the observed geometry and add
    isotropic endpoint noise. Reward bias is expressed in visual degrees
    toward reward. Coherence uses quantile strata unless the requested number
    reaches the number of observed values, in which case the actual discrete
    experimental levels are preserved. ``tracking_reference='state'`` keeps
    the fitted attractor geometry unchanged but evaluates bias/error against
    target 1 or target 2 according to the presaccadic ``tracked_state``. This
    permits state-blind left/right models to be evaluated on tracking events.
    """
    supported_schemas = {
        "dynamic-stay-gain-comparison-v1",
        "two-stage-dynamic-gain-v1",
        "two-stage-dynamic-gain-student-t-v1",
        "two-stage-dynamic-gain-truncated-student-t-v1",
        "two-stage-dynamic-gain-gaussian-mixture-v1",
    }
    schema = fitted.get("schema")
    if schema not in supported_schemas:
        raise ValueError(
            "Expected a dynamic stay/gain comparison or two-stage dynamic "
            "gain result"
        )
    is_student_t_result = schema in {
        "two-stage-dynamic-gain-student-t-v1",
        "two-stage-dynamic-gain-truncated-student-t-v1",
    }
    is_error_refit_result = (
        is_student_t_result
        or schema == "two-stage-dynamic-gain-gaussian-mixture-v1"
    )
    available_fits = (
        fitted.get("unit_fits", {}) if is_error_refit_result
        else fitted.get("fits", {})
    )
    if model_name not in available_fits:
        available = ", ".join(available_fits)
        raise KeyError(f"Unknown model {model_name!r}; choose from {available}")
    if int(n_simulations) < 1:
        raise ValueError("n_simulations must be positive")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")
    if int(n_distance_bins) < 2:
        raise ValueError("n_distance_bins must be at least two")
    if n_coherence_bins is not None and int(n_coherence_bins) < 2:
        raise ValueError("n_coherence_bins must be at least two or None")
    tracking_reference = str(tracking_reference).strip().lower().replace(
        "_", "-"
    )
    if tracking_reference not in {"model", "state"}:
        raise ValueError("tracking_reference must be 'model' or 'state'")
    fitted_model_type = fitted.get("config", {}).get("model_type", "pooled")
    is_two_stage = (
        schema in {
            "two-stage-dynamic-gain-v1",
            "two-stage-dynamic-gain-student-t-v1",
            "two-stage-dynamic-gain-truncated-student-t-v1",
            "two-stage-dynamic-gain-gaussian-mixture-v1",
        }
        or str(fitted_model_type).lower().startswith("2-stage")
        or str(fitted_model_type).lower().startswith("two-stage")
    )
    two_stage_prediction = str(two_stage_prediction).strip().lower().replace(
        "_", "-"
    )
    if two_stage_prediction not in {"aggregate", "stage-one", "integrated"}:
        raise ValueError(
            "two_stage_prediction must be 'aggregate', 'stage-one', or "
            "'integrated'"
        )
    if is_two_stage and cross_validated:
        raise ValueError(
            "cross_validated=True is only defined for pooled fits. For a "
            "two-stage fit, use cross_validated=False to predict from the "
            "sample-weighted stage-two coefficients."
        )
    if is_error_refit_result and two_stage_prediction != "stage-one":
        raise ValueError(
            "Error-model refit posterior prediction currently requires "
            "two_stage_prediction='stage-one'"
        )
    if not is_two_stage and two_stage_prediction != "aggregate":
        raise ValueError(
            "Non-aggregate two_stage_prediction modes require a two-stage fit"
        )
    events = _add_dynamic_geometry(fitted["events"]).reset_index(drop=True)
    weighting = fitted.get("config", {}).get("weighting", "saccade")
    mean_endpoint = np.full((len(events), 2), np.nan)
    decomposition_attractors = _DYNAMIC_ATTRACTORS
    ablated_endpoints = {
        name: np.full((len(events), 2), np.nan)
        for name in decomposition_attractors
    }
    sigma = np.full(len(events), np.nan)
    sigma_core = np.full(len(events), np.nan)
    sigma_tail = np.full(len(events), np.nan)
    tail_probability = np.zeros(len(events), float)
    student_t_df = np.full(len(events), np.nan)
    truncation_radius = np.full(len(events), np.inf)
    if is_error_refit_result:
        first_fit = next(iter(fitted["unit_fits"][model_name].values()))
        selected_error_model = first_fit.get("error_model", "student_t")
    else:
        selected_error_model = fitted["fits"][model_name].get(
            "error_model", "gaussian"
        )
    is_gaussian_mixture = selected_error_model == "gaussian_mixture"
    is_student_t = selected_error_model in {
        "student_t", "truncated_student_t"
    }
    prediction_source = np.full(len(events), "", object)

    def assign_residual_parameters(selected, current_fit):
        current_sigma = float(current_fit["sigma_deg"])
        sigma[selected] = current_sigma
        if current_fit.get("error_model", "gaussian") == "gaussian_mixture":
            sigma_core[selected] = float(current_fit["sigma_core_deg"])
            sigma_tail[selected] = float(current_fit["sigma_tail_deg"])
            tail_probability[selected] = float(
                current_fit["tail_probability"]
            )
        else:
            sigma_core[selected] = current_sigma
            sigma_tail[selected] = current_sigma
            tail_probability[selected] = 0.0
        if current_fit.get("error_model") in {
            "student_t", "truncated_student_t"
        }:
            student_t_df[selected] = float(current_fit["student_t_df"])
            current_radius = current_fit.get("truncation_radius_deg")
            if current_radius is not None:
                truncation_radius[selected] = float(current_radius)

    def refit(train):
        if model_name.startswith("linear_gain"):
            return _fit_dynamic_linear_gain_one(
                train, weighting=weighting,
                gain_bounds=fitted.get("config", {}).get(
                    "gain_bounds", (0.1, 2.5)
                ),
                active_attractors=_DYNAMIC_ATTRACTORS,
                coherence_moderation=(model_name == "linear_gain_coherence"),
            )
        fit = _fit_dynamic_distance_form_one(
            train, "linear", weighting=weighting, model_type="pooled",
            active_attractors=_DYNAMIC_ATTRACTORS,
        )
        fit["endpoint_model"] = "linear_stay"
        return fit

    if cross_validated:
        day_values = events["day_id"].astype(str).to_numpy()
        days = pd.unique(day_values)
        if len(days) < 2:
            raise ValueError("Cross-validated simulation requires at least two days")
        stored_fits = fitted.get("cv_fits", {}).get(model_name, {})
        for day in days:
            selected = day_values == day
            fold_fit = stored_fits.get(str(day))
            if fold_fit is None:
                with threadpool_limits(limits=1):
                    fold_fit = refit(events.loc[~selected].reset_index(drop=True))
            predicted, _ = _predict_dynamic_endpoint_mean(
                events.loc[selected].reset_index(drop=True), fold_fit, model_name
            )
            mean_endpoint[selected] = predicted
            for name in decomposition_attractors:
                ablated_endpoints[name][selected], _ = (
                    _predict_dynamic_endpoint_mean(
                        events.loc[selected].reset_index(drop=True), fold_fit,
                        model_name, exclude_attractors=(name,),
                    )
                )
            assign_residual_parameters(selected, fold_fit)
            prediction_source[selected] = f"held-out:{day}"
    elif is_two_stage and two_stage_prediction == "stage-one":
        stage_one_unit = fitted.get("config", {}).get("stage_one_unit", "day")
        unit_ids = events["day_id"].astype(str)
        if stage_one_unit == "block":
            unit_ids = unit_ids + "|block=" + events["block"].astype(str)
        unit_ids = unit_ids.to_numpy()
        stored_fits = fitted.get("unit_fits", {}).get(model_name, {})
        if not stored_fits:
            raise ValueError(
                "This result does not contain saved stage-one fits; rerun the "
                "two-stage fitting cell with the current attract_lm module."
            )
        for unit_id in pd.unique(unit_ids):
            selected = unit_ids == unit_id
            unit_fit = stored_fits.get(str(unit_id))
            if unit_fit is None:
                raise KeyError(f"No saved stage-one fit for unit {unit_id!r}")
            unit_events = events.loc[selected].reset_index(drop=True)
            mean_endpoint[selected], _ = _predict_dynamic_endpoint_mean(
                unit_events, unit_fit, model_name
            )
            for name in decomposition_attractors:
                ablated_endpoints[name][selected], _ = (
                    _predict_dynamic_endpoint_mean(
                        unit_events, unit_fit, model_name,
                        exclude_attractors=(name,),
                    )
                )
            assign_residual_parameters(selected, unit_fit)
            prediction_source[selected] = f"stage-one:{unit_id}"
    elif is_two_stage and two_stage_prediction == "integrated":
        stored_fits = fitted.get("unit_fits", {}).get(model_name, {})
        if not stored_fits:
            raise ValueError(
                "This result does not contain saved stage-one fits; rerun the "
                "two-stage fitting cell with the current attract_lm module."
            )
        unit_parameters = fitted.get("unit_parameters")
        if unit_parameters is None or unit_parameters.empty:
            raise ValueError("Two-stage integration requires unit_parameters")
        unit_sizes = (
            unit_parameters.loc[lambda frame: frame["model"].eq(model_name),
                                ["unit_id", "n_saccades"]]
            .drop_duplicates("unit_id").set_index("unit_id")["n_saccades"]
        )
        unit_ids = [unit_id for unit_id in stored_fits if unit_id in unit_sizes]
        if not unit_ids:
            raise ValueError("No stage-one fits had corresponding unit weights")
        integration_weights = unit_sizes.reindex(unit_ids).to_numpy(float)
        integration_weights /= integration_weights.sum()
        predicted_by_unit = []
        ablated_by_unit = {
            name: [] for name in decomposition_attractors
        }
        residual_variance = []
        core_variance = []
        tail_variance = []
        mixture_probability = []
        for unit_id in unit_ids:
            unit_fit = stored_fits[unit_id]
            predicted, _ = _predict_dynamic_endpoint_mean(
                events, unit_fit, model_name
            )
            predicted_by_unit.append(predicted)
            for name in decomposition_attractors:
                ablated, _ = _predict_dynamic_endpoint_mean(
                    events, unit_fit, model_name,
                    exclude_attractors=(name,),
                )
                ablated_by_unit[name].append(ablated)
            residual_variance.append(float(unit_fit["sigma_deg"]) ** 2)
            if is_gaussian_mixture:
                core_variance.append(float(unit_fit["sigma_core_deg"]) ** 2)
                tail_variance.append(float(unit_fit["sigma_tail_deg"]) ** 2)
                mixture_probability.append(float(
                    unit_fit["tail_probability"]
                ))
        predicted_by_unit = np.stack(predicted_by_unit, axis=0)
        mean_endpoint[:] = np.average(
            predicted_by_unit, axis=0, weights=integration_weights
        )
        for name in decomposition_attractors:
            ablated_endpoints[name][:] = np.average(
                np.stack(ablated_by_unit[name], axis=0), axis=0,
                weights=integration_weights,
            )
        # Moment-match the mixture of day/block predictions. The first term is
        # residual endpoint variance; the second is between-unit prediction
        # variance, averaged over the two endpoint coordinates.
        within_variance = float(np.average(
            residual_variance, weights=integration_weights
        ))
        between_variance = np.average(
            np.sum((predicted_by_unit - mean_endpoint[None, :, :]) ** 2, axis=2)
            / 2.0,
            axis=0, weights=integration_weights,
        )
        if is_gaussian_mixture:
            tail_probability[:] = float(np.average(
                mixture_probability, weights=integration_weights
            ))
            sigma_core[:] = np.sqrt(
                float(np.average(core_variance, weights=integration_weights))
                + between_variance
            )
            sigma_tail[:] = np.sqrt(
                float(np.average(tail_variance, weights=integration_weights))
                + between_variance
            )
            sigma[:] = np.sqrt(
                (1.0 - tail_probability) * sigma_core ** 2
                + tail_probability * sigma_tail ** 2
            )
        else:
            sigma[:] = np.sqrt(within_variance + between_variance)
            sigma_core[:] = sigma
            sigma_tail[:] = sigma
        prediction_source[:] = "stage-two:integrated-unit-predictions"
    else:
        full_fit = fitted["fits"][model_name]
        mean_endpoint[:], _ = _predict_dynamic_endpoint_mean(
            events, full_fit, model_name
        )
        for name in decomposition_attractors:
            ablated_endpoints[name][:], _ = _predict_dynamic_endpoint_mean(
                events, full_fit, model_name, exclude_attractors=(name,)
            )
        assign_residual_parameters(np.ones(len(events), bool), full_fit)
        prediction_source[:] = "full-fit"
    if (
        not np.all(np.isfinite(mean_endpoint))
        or any(
            not np.all(np.isfinite(endpoint))
            for endpoint in ablated_endpoints.values()
        )
        or not np.all(np.isfinite(sigma))
        or not np.all(np.isfinite(sigma_core))
        or not np.all(np.isfinite(sigma_tail))
        or (is_student_t and not np.all(np.isfinite(student_t_df)))
    ):
        raise RuntimeError("Posterior-predictive endpoint construction was incomplete")

    if tracking_reference == "state":
        required = {
            "tracked_state", "target1_x", "target1_y", "target2_x",
            "target2_y",
        }
        missing = required.difference(events.columns)
        if missing:
            raise ValueError(
                "State-referenced evaluation is missing columns: "
                + ", ".join(sorted(missing))
            )
        tracked_state = events["tracked_state"].to_numpy(float)
        target1 = events[["target1_x", "target1_y"]].to_numpy(float)
        target2 = events[["target2_x", "target2_y"]].to_numpy(float)
        tracked = np.full_like(target1, np.nan)
        tracked[tracked_state == 1] = target1[tracked_state == 1]
        tracked[tracked_state == 2] = target2[tracked_state == 2]
        has_tracking_reference = np.isin(tracked_state, (1, 2))
    else:
        tracked = events[["tracked_x", "tracked_y"]].to_numpy(float)
        has_tracking_reference = np.all(np.isfinite(tracked), axis=1)
    reward = events[["reward_x", "reward_y"]].to_numpy(float)
    target_to_reward = reward - tracked
    target_reward_distance = np.linalg.norm(target_to_reward, axis=1)
    valid = (
        has_tracking_reference & np.isfinite(target_reward_distance)
        & (target_reward_distance > 1e-12)
    )
    reward_direction = np.full_like(target_to_reward, np.nan)
    reward_direction[valid] = (
        target_to_reward[valid] / target_reward_distance[valid, None]
    )

    def reward_bias(endpoint):
        values = np.sum((endpoint - tracked) * reward_direction, axis=1)
        values[~valid] = np.nan
        return values

    observed_endpoint = events[["end_x", "end_y"]].to_numpy(float)
    observed_tracking_error = np.linalg.norm(
        observed_endpoint - tracked, axis=1
    )
    deterministic_tracking_error = np.linalg.norm(
        mean_endpoint - tracked, axis=1
    )
    no_reward_endpoint = ablated_endpoints["reward"]
    observed_bias = reward_bias(observed_endpoint)
    expected_bias = reward_bias(mean_endpoint)
    no_reward_bias = reward_bias(no_reward_endpoint)
    attributed_bias = np.sum(
        (mean_endpoint - no_reward_endpoint) * reward_direction, axis=1
    )
    attributed_bias[~valid] = np.nan
    ablation_effect = {
        component: np.sum(
            (mean_endpoint - endpoint) * reward_direction, axis=1
        )
        for component, endpoint in ablated_endpoints.items()
    }
    for component in decomposition_attractors:
        ablation_effect[component][~valid] = np.nan

    valid_distances = target_reward_distance[valid]
    requested_bins = min(int(n_distance_bins), len(np.unique(valid_distances)))
    if requested_bins < 2:
        raise ValueError("Target-to-reward distance has fewer than two unique values")
    bin_code = np.full(len(events), -1, int)
    bin_code[valid] = pd.qcut(
        valid_distances, q=requested_bins, labels=False, duplicates="drop"
    ).astype(int)
    bins = np.unique(bin_code[bin_code >= 0])
    if len(bins) < 2:
        raise ValueError("Target-to-reward distance could not form two bins")

    coherence = events["targetVisibility"].to_numpy(float)
    coherence_code = np.full(len(events), -1, int)
    coherence_cells = []
    if n_coherence_bins is not None:
        coherence_valid = valid & np.isfinite(coherence)
        coherence_levels = np.sort(np.unique(coherence[coherence_valid]))
        requested_coherence_bins = min(
            int(n_coherence_bins), len(coherence_levels)
        )
        if requested_coherence_bins < 2:
            raise ValueError("Coherence has fewer than two unique values")
        if requested_coherence_bins == len(coherence_levels):
            # Coherence is commonly an experimental factor with a small set
            # of deliberately chosen values. Quantile cuts can merge such
            # levels when their frequencies differ, so preserve each actual
            # value when the caller requests all observed levels.
            coherence_code[coherence_valid] = np.searchsorted(
                coherence_levels, coherence[coherence_valid]
            )
        else:
            coherence_code[coherence_valid] = pd.qcut(
                coherence[coherence_valid], q=requested_coherence_bins,
                labels=False, duplicates="drop",
            ).astype(int)
        coherence_bins = np.unique(coherence_code[coherence_code >= 0])
        if len(coherence_bins) < 2:
            raise ValueError("Coherence could not form two strata")
        label_names = (
            ["Low", "High"] if len(coherence_bins) == 2 else
            ["Low", "Middle", "High"] if len(coherence_bins) == 3 else
            [f"Q{index + 1}" for index in range(len(coherence_bins))]
        )
        for label_index, coherence_bin in enumerate(coherence_bins):
            in_stratum = coherence_valid & (coherence_code == coherence_bin)
            stratum_distances = target_reward_distance[in_stratum]
            stratum_n_bins = min(
                int(n_distance_bins), len(np.unique(stratum_distances))
            )
            if stratum_n_bins < 2:
                stratum_codes = np.zeros(len(stratum_distances), dtype=int)
            else:
                stratum_codes = pd.qcut(
                    stratum_distances, q=stratum_n_bins, labels=False,
                    duplicates="drop",
                ).astype(int)
            stratum_rows = np.flatnonzero(in_stratum)
            for distance_bin in np.unique(stratum_codes):
                selected = np.zeros(len(events), bool)
                selected[stratum_rows[stratum_codes == distance_bin]] = True
                coherence_cells.append({
                    "coherence_bin": int(coherence_bin),
                    "coherence_label": label_names[label_index],
                    "distance_bin": int(distance_bin),
                    "selected": selected,
                })

    rng = np.random.default_rng(random_state)
    simulated_overall = np.empty(int(n_simulations), float)
    simulated_bins = np.full((int(n_simulations), len(bins)), np.nan)
    simulated_coherence_cells = np.full(
        (int(n_simulations), len(coherence_cells)), np.nan
    )
    simulated_error_overall = np.empty(int(n_simulations), float)
    simulated_error_bins = np.full(
        (int(n_simulations), len(bins)), np.nan
    )
    simulated_error_coherence_cells = np.full(
        (int(n_simulations), len(coherence_cells)), np.nan
    )
    for simulation in range(int(n_simulations)):
        if is_gaussian_mixture:
            tail_draw = rng.random(len(events)) < tail_probability
            draw_sigma = np.where(tail_draw, sigma_tail, sigma_core)
            residual = (
                rng.normal(size=mean_endpoint.shape) * draw_sigma[:, None]
            )
        elif is_student_t:
            draw_scale = sigma / np.sqrt(
                rng.chisquare(student_t_df) / student_t_df
            )
            residual = (
                rng.normal(size=mean_endpoint.shape) * draw_scale[:, None]
            )
            rejected = (
                np.linalg.norm(residual, axis=1) >= truncation_radius
            )
            while np.any(rejected):
                rejected_df = student_t_df[rejected]
                replacement_scale = sigma[rejected] / np.sqrt(
                    rng.chisquare(rejected_df) / rejected_df
                )
                residual[rejected] = (
                    rng.normal(size=(int(rejected.sum()), 2))
                    * replacement_scale[:, None]
                )
                rejected = (
                    np.linalg.norm(residual, axis=1) >= truncation_radius
                )
        else:
            draw_sigma = sigma
            residual = (
                rng.normal(size=mean_endpoint.shape) * draw_sigma[:, None]
            )
        endpoint = mean_endpoint + residual
        values = reward_bias(endpoint)
        error_values = np.linalg.norm(endpoint - tracked, axis=1)
        simulated_overall[simulation] = float(np.nanmean(values))
        simulated_error_overall[simulation] = float(
            np.nanmean(error_values[valid])
        )
        for column, bin_value in enumerate(bins):
            selected = bin_code == bin_value
            simulated_bins[simulation, column] = float(np.nanmean(
                values[selected]
            ))
            simulated_error_bins[simulation, column] = float(np.nanmean(
                error_values[selected]
            ))
        for column, cell in enumerate(coherence_cells):
            selected = cell["selected"]
            simulated_coherence_cells[simulation, column] = float(
                np.nanmean(values[selected])
            )
            simulated_error_coherence_cells[simulation, column] = float(
                np.nanmean(error_values[selected])
            )
    simulations = pd.DataFrame({
        "simulation": np.arange(1, int(n_simulations) + 1),
        "mean_reward_bias_deg": simulated_overall,
        "mean_tracking_error_deg": simulated_error_overall,
    })
    alpha = 1.0 - float(confidence)
    observed_mean = float(np.nanmean(observed_bias))
    lower, upper = np.quantile(simulated_overall, [alpha / 2, 1 - alpha / 2])
    lower_tail = (
        np.sum(simulated_overall <= observed_mean) + 1
    ) / (len(simulated_overall) + 1)
    upper_tail = (
        np.sum(simulated_overall >= observed_mean) + 1
    ) / (len(simulated_overall) + 1)
    observed_error_mean = float(np.nanmean(observed_tracking_error[valid]))
    error_lower, error_upper = np.quantile(
        simulated_error_overall, [alpha / 2, 1 - alpha / 2]
    )
    error_lower_tail = (
        np.sum(simulated_error_overall <= observed_error_mean) + 1
    ) / (len(simulated_error_overall) + 1)
    error_upper_tail = (
        np.sum(simulated_error_overall >= observed_error_mean) + 1
    ) / (len(simulated_error_overall) + 1)
    summary = pd.DataFrame([{
        "metric": "mean_reward_bias_deg",
        "observed": observed_mean,
        "simulated_mean": float(np.mean(simulated_overall)),
        "ci_lower": float(lower), "ci_upper": float(upper),
        "model_attributed_reward_pull_deg": float(np.nanmean(attributed_bias)),
        "no_reward_predicted_bias_deg": float(np.nanmean(no_reward_bias)),
        **{
            f"full_context_{component}_effect_deg": float(np.nanmean(
                ablation_effect[component]
            ))
            for component in decomposition_attractors
        },
        "posterior_predictive_p_two_sided": float(min(
            1.0, 2 * min(lower_tail, upper_tail)
        )),
        "observed_mean_tracking_error_deg": observed_error_mean,
        "simulated_mean_tracking_error_deg": float(np.mean(
            simulated_error_overall
        )),
        "tracking_error_ci_lower": float(error_lower),
        "tracking_error_ci_upper": float(error_upper),
        "deterministic_mean_tracking_error_deg": float(np.nanmean(
            deterministic_tracking_error[valid]
        )),
        "tracking_error_p_two_sided": float(min(
            1.0, 2 * min(error_lower_tail, error_upper_tail)
        )),
    }])
    binned_rows = []
    for column, bin_value in enumerate(bins):
        selected = bin_code == bin_value
        values = simulated_bins[:, column]
        error_values = simulated_error_bins[:, column]
        bin_lower, bin_upper = np.quantile(
            values, [alpha / 2, 1 - alpha / 2]
        )
        error_bin_lower, error_bin_upper = np.quantile(
            error_values, [alpha / 2, 1 - alpha / 2]
        )
        binned_rows.append({
            "distance_bin": int(bin_value),
            "n_saccades": int(selected.sum()),
            "target_reward_distance_deg": float(np.mean(
                target_reward_distance[selected]
            )),
            "observed_reward_bias_deg": float(np.nanmean(
                observed_bias[selected]
            )),
            "predicted_reward_bias_deg": float(np.nanmean(
                expected_bias[selected]
            )),
            "no_reward_predicted_bias_deg": float(np.nanmean(
                no_reward_bias[selected]
            )),
            "simulated_mean_reward_bias_deg": float(np.mean(values)),
            "simulated_ci_lower": float(bin_lower),
            "simulated_ci_upper": float(bin_upper),
            "model_attributed_reward_pull_deg": float(np.nanmean(
                attributed_bias[selected]
            )),
            "observed_tracking_error_deg": float(np.nanmean(
                observed_tracking_error[selected]
            )),
            "deterministic_tracking_error_deg": float(np.nanmean(
                deterministic_tracking_error[selected]
            )),
            "simulated_mean_tracking_error_deg": float(np.mean(error_values)),
            "tracking_error_ci_lower": float(error_bin_lower),
            "tracking_error_ci_upper": float(error_bin_upper),
            **{
                f"full_context_{component}_effect_deg": float(np.nanmean(
                    ablation_effect[component][selected]
                ))
                for component in decomposition_attractors
            },
        })
    binned = pd.DataFrame(binned_rows)
    coherence_binned_rows = []
    for column, cell in enumerate(coherence_cells):
        selected = cell["selected"]
        values = simulated_coherence_cells[:, column]
        error_values = simulated_error_coherence_cells[:, column]
        cell_lower, cell_upper = np.quantile(
            values, [alpha / 2, 1 - alpha / 2]
        )
        error_cell_lower, error_cell_upper = np.quantile(
            error_values, [alpha / 2, 1 - alpha / 2]
        )
        coherence_binned_rows.append({
            "coherence_bin": cell["coherence_bin"],
            "coherence_label": cell["coherence_label"],
            "coherence_mean": float(np.mean(coherence[selected])),
            "coherence_min": float(np.min(coherence[selected])),
            "coherence_max": float(np.max(coherence[selected])),
            "distance_bin": cell["distance_bin"],
            "n_saccades": int(selected.sum()),
            "target_reward_distance_deg": float(np.mean(
                target_reward_distance[selected]
            )),
            "observed_reward_bias_deg": float(np.nanmean(
                observed_bias[selected]
            )),
            "predicted_reward_bias_deg": float(np.nanmean(
                expected_bias[selected]
            )),
            "simulated_mean_reward_bias_deg": float(np.mean(values)),
            "simulated_ci_lower": float(cell_lower),
            "simulated_ci_upper": float(cell_upper),
            "model_attributed_reward_pull_deg": float(np.nanmean(
                attributed_bias[selected]
            )),
            "observed_tracking_error_deg": float(np.nanmean(
                observed_tracking_error[selected]
            )),
            "deterministic_tracking_error_deg": float(np.nanmean(
                deterministic_tracking_error[selected]
            )),
            "simulated_mean_tracking_error_deg": float(np.mean(error_values)),
            "tracking_error_ci_lower": float(error_cell_lower),
            "tracking_error_ci_upper": float(error_cell_upper),
            **{
                f"full_context_{component}_effect_deg": float(np.nanmean(
                    ablation_effect[component][selected]
                ))
                for component in decomposition_attractors
            },
        })
    binned_by_coherence = pd.DataFrame(coherence_binned_rows)
    event_predictions = events[[
        "day_id", "transition_type", "start_x", "start_y", "end_x", "end_y",
        "tracked_x", "tracked_y", "reward_x", "reward_y",
    ]].copy()
    event_predictions["predicted_end_x"] = mean_endpoint[:, 0]
    event_predictions["predicted_end_y"] = mean_endpoint[:, 1]
    event_predictions["predictive_sigma_deg"] = sigma
    event_predictions["predictive_sigma_core_deg"] = sigma_core
    event_predictions["predictive_sigma_tail_deg"] = sigma_tail
    event_predictions["predictive_tail_probability"] = tail_probability
    event_predictions["predictive_student_t_df"] = student_t_df
    event_predictions["predictive_truncation_radius_deg"] = (
        truncation_radius
    )
    event_predictions["prediction_source"] = prediction_source
    event_predictions["evaluation_tracked_x"] = tracked[:, 0]
    event_predictions["evaluation_tracked_y"] = tracked[:, 1]
    event_predictions["evaluation_has_tracking_reference"] = valid
    event_predictions["target_reward_distance_deg"] = target_reward_distance
    event_predictions["observed_reward_bias_deg"] = observed_bias
    event_predictions["predicted_reward_bias_deg"] = expected_bias
    event_predictions["no_reward_predicted_bias_deg"] = no_reward_bias
    event_predictions["model_attributed_reward_pull_deg"] = attributed_bias
    event_predictions["observed_tracking_error_deg"] = observed_tracking_error
    event_predictions[
        "deterministic_tracking_error_deg"
    ] = deterministic_tracking_error
    for component in decomposition_attractors:
        event_predictions[
            f"full_context_{component}_effect_deg"
        ] = ablation_effect[component]
    event_predictions["distance_bin"] = bin_code
    event_predictions["targetVisibility"] = coherence
    event_predictions["coherence_bin"] = coherence_code
    return {
        "schema": "dynamic-tracking-bias-ppc-v1",
        "model_name": model_name,
        "cross_validated": bool(cross_validated),
        "prediction_mode": (
            "stage-one-reconstruction"
            if is_two_stage
            and two_stage_prediction == "stage-one" else
            "stage-two-integrated-predictions"
            if is_two_stage
            and two_stage_prediction == "integrated" else
            "stage-two-aggregate" if is_two_stage else
            "leave-one-day-out" if cross_validated else "pooled-full-fit"
        ),
        "n_simulations": int(n_simulations),
        "confidence": float(confidence),
        "tracking_reference": tracking_reference,
        "summary": summary,
        "simulations": simulations,
        "binned": binned,
        "binned_by_coherence": binned_by_coherence,
        "event_predictions": event_predictions,
    }


def plot_dynamic_tracking_bias_posterior_predictive(
    predictive_check, *, bins=35, color="#999999", observed_color="#7B3294",
    remove_top_right_spines=True, stratify_by_coherence=False,
    coherence_colors=None,
):
    """Plot tracking-bias checks, optionally adding coherence-stratified panels."""
    import matplotlib.pyplot as plt

    if predictive_check.get("schema") != "dynamic-tracking-bias-ppc-v1":
        raise ValueError("Expected a dynamic tracking-bias predictive check")
    summary = predictive_check["summary"].iloc[0]
    simulations = predictive_check["simulations"]
    binned = predictive_check["binned"]
    n_panels = 4 if stratify_by_coherence else 3
    figure, axes = plt.subplots(
        1, n_panels, figsize=(4.5 * n_panels, 4.0),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    values = simulations["mean_reward_bias_deg"].to_numpy(float)
    axes[0].hist(values, bins=int(bins), color=color, alpha=0.8, density=True)
    axes[0].axvline(
        summary["observed"], color=observed_color, lw=2.2, label="Observed"
    )
    axes[0].axvspan(
        summary["ci_lower"], summary["ci_upper"], color="#56B4E9",
        alpha=0.18, label="Predictive interval",
    )
    axes[0].set_xlabel("Mean reward-directed endpoint bias (deg)")
    axes[0].set_ylabel("Simulation density")
    axes[0].set_title("Overall bias")

    distance = binned["target_reward_distance_deg"].to_numpy(float)
    axes[1].fill_between(
        distance, binned["simulated_ci_lower"],
        binned["simulated_ci_upper"], color="#56B4E9", alpha=0.22,
    )
    axes[1].plot(
        distance, binned["simulated_mean_reward_bias_deg"],
        color="#0072B2", lw=2, label="Model prediction",
    )
    axes[1].plot(
        distance, binned["observed_reward_bias_deg"], "o",
        color=observed_color, ms=6, label="Observed",
    )
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xlabel("Tracked target–reward distance (deg)")
    axes[1].set_ylabel("Reward-directed endpoint bias (deg)")
    axes[1].set_title("All coherence levels")

    if stratify_by_coherence:
        coherence_binned = predictive_check.get("binned_by_coherence")
        if coherence_binned is None or coherence_binned.empty:
            raise ValueError(
                "No coherence-stratified results are available. Recreate the "
                "predictive check with n_coherence_bins=2 or greater."
            )
        coherence_bins = sorted(coherence_binned["coherence_bin"].unique())
        if coherence_colors is None:
            cmap = plt.get_cmap("viridis")
            colors = {
                value: cmap(position) for value, position in zip(
                    coherence_bins,
                    np.linspace(0.18, 0.88, len(coherence_bins)),
                )
            }
        elif isinstance(coherence_colors, dict):
            colors = {
                value: coherence_colors.get(
                    value, coherence_colors.get(str(value), "#555555")
                ) for value in coherence_bins
            }
        else:
            supplied = list(coherence_colors)
            if len(supplied) < len(coherence_bins):
                raise ValueError(
                    "coherence_colors must have at least one color per "
                    "coherence stratum"
                )
            if all(
                isinstance(value, (int, np.integer))
                and 0 <= int(value) < len(supplied)
                for value in coherence_bins
            ):
                colors = {
                    value: supplied[int(value)] for value in coherence_bins
                }
            else:
                colors = dict(zip(coherence_bins, supplied))
        for coherence_bin in coherence_bins:
            group = coherence_binned.loc[
                lambda frame: frame["coherence_bin"].eq(coherence_bin)
            ].sort_values("target_reward_distance_deg")
            group_distance = group[
                "target_reward_distance_deg"
            ].to_numpy(float)
            mean_coherence = np.average(
                group["coherence_mean"], weights=group["n_saccades"]
            )
            stratum_label = str(group["coherence_label"].iloc[0])
            label = f"{stratum_label} coherence ({mean_coherence:.2g})"
            stratum_color = colors[coherence_bin]
            axes[2].fill_between(
                group_distance, group["simulated_ci_lower"],
                group["simulated_ci_upper"], color=stratum_color, alpha=0.14,
            )
            axes[2].plot(
                group_distance, group["simulated_mean_reward_bias_deg"],
                color=stratum_color, lw=2, label=label,
            )
            axes[2].plot(
                group_distance, group["observed_reward_bias_deg"], "o",
                color=stratum_color, markerfacecolor="white",
                markeredgewidth=1.4, ms=6,
            )
            axes[3].plot(
                group_distance, group["model_attributed_reward_pull_deg"],
                "o-", color=stratum_color, lw=2, ms=6, label=label,
            )
        axes[2].axhline(0, color="black", ls="--", lw=1)
        axes[2].set_xlabel("Tracked target–reward distance (deg)")
        axes[2].set_ylabel("Reward-directed endpoint bias (deg)")
        axes[2].set_title("Conditioned on coherence")

    effect_axis = axes[3] if stratify_by_coherence else axes[2]
    if not stratify_by_coherence:
        effect_axis.plot(
            distance, binned["model_attributed_reward_pull_deg"], "o-",
            color="#D55E00", lw=2, ms=6,
        )
    effect_axis.axhline(0, color="black", ls="--", lw=1)
    effect_axis.set_xlabel("Tracked target–reward distance (deg)")
    effect_axis.set_ylabel("Full minus no-reward endpoint (deg)")
    effect_axis.set_title("Model-attributed reward pull")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    if stratify_by_coherence:
        axes[2].legend(frameon=False)
        axes[3].legend(frameon=False)
    return figure, axes


def plot_dynamic_tracking_error_posterior_predictive(
    predictive_check, *, bins=35, color="#999999",
    observed_color="#7B3294", remove_top_right_spines=True,
    stratify_by_coherence=False, coherence_colors=None,
):
    """Plot posterior-predictive tracking error against reward distance.

    Tracking error is the Euclidean distance between the saccade endpoint and
    the tracked target. The posterior prediction includes the fitted endpoint
    residual distribution; the third panel shows the error of the deterministic
    mean endpoint before residual noise is added. When coherence
    stratification is requested, a pooled distance panel is shown first.
    """
    import matplotlib.pyplot as plt

    if predictive_check.get("schema") != "dynamic-tracking-bias-ppc-v1":
        raise ValueError("Expected a dynamic tracking-bias predictive check")
    summary = predictive_check["summary"].iloc[0]
    simulations = predictive_check["simulations"]
    binned = predictive_check["binned"]
    required = {
        "observed_mean_tracking_error_deg",
        "tracking_error_ci_lower", "tracking_error_ci_upper",
    }
    if not required.issubset(summary.index) or (
        "mean_tracking_error_deg" not in simulations
        or "observed_tracking_error_deg" not in binned
    ):
        raise ValueError(
            "This predictive result predates tracking-error output; rerun "
            "dynamic_tracking_bias_posterior_predictive first"
        )
    n_panels = 4 if stratify_by_coherence else 3
    figure, axes = plt.subplots(
        1, n_panels, figsize=(4.5 * n_panels, 4.0),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    values = simulations["mean_tracking_error_deg"].to_numpy(float)
    axes[0].hist(values, bins=int(bins), color=color, alpha=0.8, density=True)
    axes[0].axvline(
        summary["observed_mean_tracking_error_deg"],
        color=observed_color, lw=2.2, label="Observed",
    )
    axes[0].axvspan(
        summary["tracking_error_ci_lower"],
        summary["tracking_error_ci_upper"],
        color="#56B4E9", alpha=0.18, label="Predictive interval",
    )
    axes[0].set_xlabel("Mean tracking error (deg)")
    axes[0].set_ylabel("Simulation density")
    axes[0].set_title("Overall tracking error")

    distance = binned["target_reward_distance_deg"].to_numpy(float)
    axes[1].fill_between(
        distance, binned["tracking_error_ci_lower"],
        binned["tracking_error_ci_upper"],
        color="#56B4E9", alpha=0.22,
    )
    axes[1].plot(
        distance, binned["simulated_mean_tracking_error_deg"],
        color="#0072B2", lw=2, label="Model prediction",
    )
    axes[1].plot(
        distance, binned["observed_tracking_error_deg"], "o",
        color=observed_color, ms=6, label="Observed",
    )
    axes[1].set_xlabel("Tracked target–reward distance (deg)")
    axes[1].set_ylabel("Tracking error (deg)")
    axes[1].set_title("All coherence levels")

    if stratify_by_coherence:
        coherence_binned = predictive_check.get("binned_by_coherence")
        if coherence_binned is None or coherence_binned.empty:
            raise ValueError(
                "No coherence-stratified results are available. Recreate the "
                "predictive check with n_coherence_bins=2 or greater."
            )
        coherence_bins = sorted(coherence_binned["coherence_bin"].unique())
        if coherence_colors is None:
            cmap = plt.get_cmap("viridis")
            colors = {
                value: cmap(position) for value, position in zip(
                    coherence_bins,
                    np.linspace(0.18, 0.88, len(coherence_bins)),
                )
            }
        elif isinstance(coherence_colors, dict):
            colors = {
                value: coherence_colors.get(
                    value, coherence_colors.get(str(value), "#555555")
                ) for value in coherence_bins
            }
        else:
            supplied = list(coherence_colors)
            if len(supplied) < len(coherence_bins):
                raise ValueError(
                    "coherence_colors must have at least one color per "
                    "coherence stratum"
                )
            if all(
                isinstance(value, (int, np.integer))
                and 0 <= int(value) < len(supplied)
                for value in coherence_bins
            ):
                colors = {
                    value: supplied[int(value)] for value in coherence_bins
                }
            else:
                colors = dict(zip(coherence_bins, supplied))
        for coherence_bin in coherence_bins:
            group = coherence_binned.loc[
                lambda frame: frame["coherence_bin"].eq(coherence_bin)
            ].sort_values("target_reward_distance_deg")
            group_distance = group[
                "target_reward_distance_deg"
            ].to_numpy(float)
            mean_coherence = np.average(
                group["coherence_mean"], weights=group["n_saccades"]
            )
            stratum_label = str(group["coherence_label"].iloc[0])
            label = f"{stratum_label} coherence ({mean_coherence:.2g})"
            stratum_color = colors[coherence_bin]
            axes[2].fill_between(
                group_distance, group["tracking_error_ci_lower"],
                group["tracking_error_ci_upper"],
                color=stratum_color, alpha=0.14,
            )
            axes[2].plot(
                group_distance, group["simulated_mean_tracking_error_deg"],
                color=stratum_color, lw=2, label=label,
            )
            axes[2].plot(
                group_distance, group["observed_tracking_error_deg"], "o",
                color=stratum_color, markerfacecolor="white",
                markeredgewidth=1.4, ms=6,
            )
            axes[3].plot(
                group_distance, group["deterministic_tracking_error_deg"],
                "o-", color=stratum_color, lw=2, ms=6, label=label,
            )
        axes[2].set_xlabel("Tracked target–reward distance (deg)")
        axes[2].set_ylabel("Tracking error (deg)")
        axes[2].set_title("Conditioned on coherence")

    deterministic_axis = axes[3] if stratify_by_coherence else axes[2]
    if not stratify_by_coherence:
        deterministic_axis.plot(
            distance, binned["deterministic_tracking_error_deg"], "o-",
            color="#D55E00", lw=2, ms=6,
        )
    deterministic_axis.set_xlabel("Tracked target–reward distance (deg)")
    deterministic_axis.set_ylabel("Mean-endpoint error (deg)")
    deterministic_axis.set_title("Deterministic model error")
    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    if stratify_by_coherence:
        axes[2].legend(frameon=False)
        axes[3].legend(frameon=False)
    return figure, axes


def dynamic_tracking_residual_components(predictive_check):
    """Decompose endpoint residuals toward and perpendicular to the target.

    Radial residuals are positive when the observed endpoint lies farther in
    the direction from the deterministic prediction toward the tracked target.
    Tangential residuals are signed after a 90-degree counterclockwise rotation
    of that radial direction. Under the fitted isotropic residual model, both
    components are conditionally independent zero-mean Gaussians with the same
    event-specific standard deviation.
    """
    if predictive_check.get("schema") != "dynamic-tracking-bias-ppc-v1":
        raise ValueError("Expected a dynamic tracking-bias predictive check")
    predictions = predictive_check.get("event_predictions")
    required = {
        "end_x", "end_y", "predicted_end_x", "predicted_end_y",
        "tracked_x", "tracked_y", "predictive_sigma_deg",
    }
    if predictions is None or not required.issubset(predictions.columns):
        missing = sorted(required.difference(
            [] if predictions is None else predictions.columns
        ))
        raise ValueError(
            "event_predictions is missing residual columns: "
            + ", ".join(missing)
        )
    observed = predictions[["end_x", "end_y"]].to_numpy(float)
    predicted = predictions[
        ["predicted_end_x", "predicted_end_y"]
    ].to_numpy(float)
    tracked = predictions[["tracked_x", "tracked_y"]].to_numpy(float)
    sigma = predictions["predictive_sigma_deg"].to_numpy(float)
    to_target = tracked - predicted
    deterministic_error = np.linalg.norm(to_target, axis=1)
    valid = (
        np.all(np.isfinite(observed), axis=1)
        & np.all(np.isfinite(predicted), axis=1)
        & np.all(np.isfinite(tracked), axis=1)
        & np.isfinite(sigma) & (sigma > 0)
        & np.isfinite(deterministic_error) & (deterministic_error > 1e-10)
    )
    if valid.sum() < 2:
        raise ValueError("Too few valid endpoint residuals to decompose")
    radial_unit = to_target[valid] / deterministic_error[valid, None]
    tangential_unit = np.c_[-radial_unit[:, 1], radial_unit[:, 0]]
    residual = observed[valid] - predicted[valid]
    radial = np.sum(residual * radial_unit, axis=1)
    tangential = np.sum(residual * tangential_unit, axis=1)
    keep_columns = [
        column for column in (
            "day_id", "transition_type", "targetVisibility",
            "target_reward_distance_deg", "distance_bin", "coherence_bin",
        ) if column in predictions
    ]
    components = predictions.loc[valid, keep_columns].reset_index(drop=True)
    components["deterministic_tracking_error_deg"] = (
        deterministic_error[valid]
    )
    components["radial_residual_deg"] = radial
    components["tangential_residual_deg"] = tangential
    components["predictive_sigma_deg"] = sigma[valid]
    model_sd = float(np.sqrt(np.mean(sigma[valid] ** 2)))
    rows = []
    for name, values in (("radial", radial), ("tangential", tangential)):
        observed_sd = float(np.std(values, ddof=1))
        rows.append({
            "component": name,
            "n_saccades": int(len(values)),
            "observed_mean_deg": float(np.mean(values)),
            "observed_median_deg": float(np.median(values)),
            "observed_sd_deg": observed_sd,
            "model_mean_deg": 0.0,
            "model_implied_sd_deg": model_sd,
            "observed_to_model_sd_ratio": observed_sd / model_sd,
            "observed_q025_deg": float(np.quantile(values, 0.025)),
            "observed_q975_deg": float(np.quantile(values, 0.975)),
        })
    return {
        "schema": "dynamic-tracking-residual-components-v1",
        "components": components,
        "summary": pd.DataFrame(rows),
        "prediction_mode": predictive_check.get("prediction_mode"),
    }


def plot_dynamic_tracking_residual_distributions(
    predictive_check, *, bins=60, radial_color="#009E73",
    tangential_color="#7B3294", gaussian_color="#222222",
    remove_top_right_spines=True,
):
    """Compare radial/tangential endpoint residuals with fitted Gaussians."""
    import matplotlib.pyplot as plt

    result = dynamic_tracking_residual_components(predictive_check)
    components = result["components"]
    summary = result["summary"]
    sigma = components["predictive_sigma_deg"].to_numpy(float)
    values_by_component = {
        "radial": components["radial_residual_deg"].to_numpy(float),
        "tangential": components[
            "tangential_residual_deg"
        ].to_numpy(float),
    }
    observed_limit = max(
        float(np.quantile(np.abs(values), 0.995))
        for values in values_by_component.values()
    )
    model_limit = 4.0 * float(np.sqrt(np.mean(sigma ** 2)))
    limit = max(observed_limit, model_limit, 1e-6)
    grid = np.linspace(-limit, limit, 500)
    gaussian_density = np.asarray([
        np.mean(
            np.exp(-0.5 * (value / sigma) ** 2)
            / (np.sqrt(2.0 * np.pi) * sigma)
        )
        for value in grid
    ])
    figure, axes = plt.subplots(
        1, 2, figsize=(9.5, 4.1), constrained_layout=True, squeeze=False,
        sharex=True,
    )
    axes = axes.ravel()
    specifications = (
        ("radial", "Radial residual", radial_color),
        ("tangential", "Tangential residual", tangential_color),
    )
    for axis, (component, title, component_color) in zip(
        axes, specifications
    ):
        values = values_by_component[component]
        component_summary = summary.loc[
            lambda frame: frame["component"].eq(component)
        ].iloc[0]
        axis.hist(
            values, bins=int(bins), range=(-limit, limit), density=True,
            color=component_color, alpha=0.52, label="Observed residuals",
        )
        axis.plot(
            grid, gaussian_density, color=gaussian_color, ls="--", lw=2.2,
            label="Fitted Gaussian",
        )
        axis.axvline(0, color="#777777", lw=1)
        axis.axvline(
            component_summary["observed_mean_deg"],
            color=component_color, lw=2, label="Observed mean",
        )
        axis.set_xlim(-limit, limit)
        axis.set_xlabel("Endpoint residual (deg)")
        axis.set_ylabel("Density")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    return figure, axes, result


def dynamic_tracking_residuals_by_condition(
    predictive_check, *, condition="coherence", n_distance_bins=10,
    confidence=0.95,
):
    """Summarize radial/tangential residual moments by task condition."""
    from statistics import NormalDist

    condition = str(condition).strip().lower().replace("-", "_")
    condition = {
        "distance": "reward_distance",
        "reward": "reward_distance",
        "rewarddistance": "reward_distance",
    }.get(condition, condition)
    if condition not in {"coherence", "reward_distance"}:
        raise ValueError("condition must be coherence or reward_distance")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")
    result = dynamic_tracking_residual_components(predictive_check)
    components = result["components"].copy()
    if condition == "coherence":
        if "targetVisibility" not in components:
            raise ValueError("Residual events do not contain targetVisibility")
        values = components["targetVisibility"].to_numpy(float)
        levels = np.sort(np.unique(values[np.isfinite(values)]))
        if len(levels) < 2:
            raise ValueError("Coherence has fewer than two valid levels")
        components["_condition_code"] = np.searchsorted(levels, values)
        groups = [
            (int(index), float(level), float(level), float(level))
            for index, level in enumerate(levels)
        ]
        condition_label = "Coherence"
    else:
        if "target_reward_distance_deg" not in components:
            raise ValueError(
                "Residual events do not contain target_reward_distance_deg"
            )
        values = components["target_reward_distance_deg"].to_numpy(float)
        finite = np.isfinite(values)
        n_unique = len(np.unique(values[finite]))
        requested = min(int(n_distance_bins), n_unique)
        if requested < 2:
            raise ValueError("Reward distance has fewer than two valid values")
        codes = np.full(len(components), -1, int)
        codes[finite] = pd.qcut(
            values[finite], q=requested, labels=False, duplicates="drop"
        ).astype(int)
        components["_condition_code"] = codes
        groups = []
        for code in np.unique(codes[codes >= 0]):
            selected_values = values[codes == code]
            groups.append((
                int(code), float(np.mean(selected_values)),
                float(np.min(selected_values)),
                float(np.max(selected_values)),
            ))
        condition_label = "Tracked target–reward distance (deg)"
    critical = NormalDist().inv_cdf(0.5 + float(confidence) / 2.0)
    rows = []
    for code, condition_value, condition_min, condition_max in groups:
        selected = components["_condition_code"].eq(code).to_numpy()
        sigma = components.loc[selected, "predictive_sigma_deg"].to_numpy(
            float
        )
        for component in ("radial", "tangential"):
            residual = components.loc[
                selected, f"{component}_residual_deg"
            ].to_numpy(float)
            observed_sd = float(np.std(residual, ddof=1))
            mean_sem = observed_sd / np.sqrt(len(residual))
            rows.append({
                "condition": condition,
                "condition_label": condition_label,
                "condition_code": code,
                "condition_value": condition_value,
                "condition_min": condition_min,
                "condition_max": condition_max,
                "component": component,
                "n_saccades": int(len(residual)),
                "observed_mean_deg": float(np.mean(residual)),
                "observed_mean_sem_deg": mean_sem,
                "observed_mean_ci_lower": float(
                    np.mean(residual) - critical * mean_sem
                ),
                "observed_mean_ci_upper": float(
                    np.mean(residual) + critical * mean_sem
                ),
                "observed_sd_deg": observed_sd,
                "model_mean_deg": 0.0,
                "model_implied_sd_deg": float(np.sqrt(np.mean(sigma ** 2))),
            })
    return {
        "schema": "dynamic-tracking-residual-condition-v1",
        "condition": condition,
        "condition_label": condition_label,
        "confidence": float(confidence),
        "summary": pd.DataFrame(rows),
        "components": components.drop(columns="_condition_code"),
        "prediction_mode": predictive_check.get("prediction_mode"),
    }


def plot_dynamic_tracking_residuals_by_condition(
    predictive_check, *, condition="coherence", n_distance_bins=10,
    confidence=0.95, radial_color="#009E73",
    tangential_color="#7B3294", model_color="#222222",
    remove_top_right_spines=True,
):
    """Plot conditional residual means and SDs against model assumptions."""
    import matplotlib.pyplot as plt

    result = dynamic_tracking_residuals_by_condition(
        predictive_check, condition=condition,
        n_distance_bins=n_distance_bins, confidence=confidence,
    )
    summary = result["summary"]
    figure, axes = plt.subplots(
        2, 2, figsize=(10.0, 7.0), constrained_layout=True,
        squeeze=False, sharex="col",
    )
    specifications = (
        ("radial", "Radial residual", radial_color),
        ("tangential", "Tangential residual", tangential_color),
    )
    for column, (component, title, component_color) in enumerate(
        specifications
    ):
        table = summary.loc[
            lambda frame: frame["component"].eq(component)
        ].sort_values("condition_value")
        x = table["condition_value"].to_numpy(float)
        mean = table["observed_mean_deg"].to_numpy(float)
        lower = table["observed_mean_ci_lower"].to_numpy(float)
        upper = table["observed_mean_ci_upper"].to_numpy(float)
        axes[0, column].errorbar(
            x, mean, yerr=np.vstack([mean - lower, upper - mean]),
            fmt="o-", color=component_color, lw=2, ms=6, capsize=3,
            label="Observed",
        )
        axes[0, column].axhline(
            0, color=model_color, ls="--", lw=1.7,
            label="Model expectation",
        )
        axes[0, column].set_ylabel("Mean residual (deg)")
        axes[0, column].set_title(title)
        axes[1, column].plot(
            x, table["observed_sd_deg"], "o-", color=component_color,
            lw=2, ms=6, label="Observed SD",
        )
        axes[1, column].plot(
            x, table["model_implied_sd_deg"], "--", color=model_color,
            lw=2, label="Gaussian-implied SD",
        )
        axes[1, column].set_xlabel(result["condition_label"])
        axes[1, column].set_ylabel("Residual SD (deg)")
        axes[1, column].set_ylim(bottom=0)
        for row in range(2):
            axis = axes[row, column]
            axis.grid(axis="y", alpha=0.2)
            if remove_top_right_spines:
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False)
    return figure, axes, result


def plot_animals_dynamic_tracking_residuals_by_condition(
    predictive_checks, *, animals=None, condition="coherence",
    n_distance_bins=10, confidence=0.95, animal_colors=None,
    model_color="#222222", remove_top_right_spines=True,
):
    """Overlay multiple animals' conditional residual diagnostics."""
    import matplotlib.pyplot as plt

    if not isinstance(predictive_checks, dict) or not predictive_checks:
        raise ValueError("predictive_checks must be a non-empty animal mapping")
    selected_animals = resolve_selected_animals(
        tuple(predictive_checks) if animals is None else animals,
        predictive_checks,
    )
    default_colors = {
        "kaki": "#0072B2", "lychee": "#D55E00",
    }
    if animal_colors is not None:
        default_colors.update(dict(animal_colors))
    fallback = plt.get_cmap("tab10")
    colors = {
        animal: default_colors.get(animal, fallback(index % 10))
        for index, animal in enumerate(selected_animals)
    }
    results = {
        animal: dynamic_tracking_residuals_by_condition(
            predictive_checks[animal], condition=condition,
            n_distance_bins=n_distance_bins, confidence=confidence,
        )
        for animal in selected_animals
    }
    first_result = results[selected_animals[0]]
    figure, axes = plt.subplots(
        2, 2, figsize=(10.0, 7.0), constrained_layout=True,
        squeeze=False, sharex="col",
    )
    for column, component in enumerate(("radial", "tangential")):
        title = (
            "Radial residual" if component == "radial"
            else "Tangential residual"
        )
        for animal in selected_animals:
            table = results[animal]["summary"].loc[
                lambda frame: frame["component"].eq(component)
            ].sort_values("condition_value")
            x = table["condition_value"].to_numpy(float)
            mean = table["observed_mean_deg"].to_numpy(float)
            lower = table["observed_mean_ci_lower"].to_numpy(float)
            upper = table["observed_mean_ci_upper"].to_numpy(float)
            color = colors[animal]
            axes[0, column].errorbar(
                x, mean, yerr=np.vstack([mean - lower, upper - mean]),
                fmt="o-", color=color, lw=2, ms=6, capsize=3,
                label=str(animal),
            )
            axes[1, column].plot(
                x, table["observed_sd_deg"], "o-", color=color,
                lw=2, ms=6, label=f"{animal} observed",
            )
            axes[1, column].plot(
                x, table["model_implied_sd_deg"], "--", color=color,
                lw=2, label=f"{animal} model",
            )
        axes[0, column].axhline(
            0, color=model_color, ls="--", lw=1.7,
            label="Model expectation" if column == 0 else None,
        )
        axes[0, column].set_ylabel("Mean residual (deg)")
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel(first_result["condition_label"])
        axes[1, column].set_ylabel("Residual SD (deg)")
        axes[1, column].set_ylim(bottom=0)
        for row in range(2):
            axis = axes[row, column]
            axis.grid(axis="y", alpha=0.2)
            if remove_top_right_spines:
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False)
    return figure, axes, results


def compare_dynamic_tracking_error_residual_generators(
    predictive_check, *, n_draws=500000, random_state=2026,
    quantile_probabilities=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
):
    """Compare Gaussian and empirical residual draws without refitting.

    Empirical draws resample paired radial/tangential residual vectors in the
    target-aligned coordinate frame. They preserve the joint marginal shape
    and anisotropy, while deliberately breaking associations with distance,
    coherence, and the original event. This isolates residual-distribution
    shape from conditional residual structure.
    """
    if int(n_draws) < 1000:
        raise ValueError("n_draws must be at least 1000")
    probabilities = np.asarray(quantile_probabilities, float)
    if (
        probabilities.ndim != 1 or len(probabilities) < 3
        or np.any(~np.isfinite(probabilities))
        or np.any(probabilities <= 0) or np.any(probabilities >= 1)
        or np.any(np.diff(probabilities) <= 0)
    ):
        raise ValueError(
            "quantile_probabilities must be increasing values between 0 and 1"
        )
    residual_result = dynamic_tracking_residual_components(predictive_check)
    components = residual_result["components"]
    deterministic_error = components[
        "deterministic_tracking_error_deg"
    ].to_numpy(float)
    radial = components["radial_residual_deg"].to_numpy(float)
    tangential = components["tangential_residual_deg"].to_numpy(float)
    sigma = components["predictive_sigma_deg"].to_numpy(float)
    observed_error = np.sqrt(
        (deterministic_error - radial) ** 2 + tangential ** 2
    )
    rng = np.random.default_rng(random_state)
    event_index = rng.integers(0, len(components), size=int(n_draws))
    sampled_deterministic = deterministic_error[event_index]
    sampled_sigma = sigma[event_index]
    gaussian_radial = rng.normal(size=int(n_draws)) * sampled_sigma
    gaussian_tangential = rng.normal(size=int(n_draws)) * sampled_sigma
    gaussian_error = np.sqrt(
        (sampled_deterministic - gaussian_radial) ** 2
        + gaussian_tangential ** 2
    )
    residual_index = rng.integers(0, len(components), size=int(n_draws))
    empirical_error = np.sqrt(
        (sampled_deterministic - radial[residual_index]) ** 2
        + tangential[residual_index] ** 2
    )
    distributions = {
        "observed": observed_error,
        "gaussian": gaussian_error,
        "empirical": empirical_error,
    }
    summary_rows = []
    quantile_rows = []
    for name, values in distributions.items():
        quantiles = np.quantile(values, probabilities)
        summary_rows.append({
            "generator": name,
            "n_values": int(len(values)),
            "mean_error_deg": float(np.mean(values)),
            "median_error_deg": float(np.median(values)),
            "sd_error_deg": float(np.std(values, ddof=1)),
            "rms_error_deg": float(np.sqrt(np.mean(values ** 2))),
            "q90_error_deg": float(np.quantile(values, 0.90)),
            "q95_error_deg": float(np.quantile(values, 0.95)),
            "q99_error_deg": float(np.quantile(values, 0.99)),
        })
        quantile_rows.extend({
            "generator": name, "probability": float(probability),
            "tracking_error_deg": float(value),
        } for probability, value in zip(probabilities, quantiles))
    if "distance_bin" not in components:
        raise ValueError("Residual events do not contain distance_bin")
    distance_bin = components["distance_bin"].to_numpy(int)
    target_distance = components[
        "target_reward_distance_deg"
    ].to_numpy(float)
    sampled_bin = distance_bin[event_index]
    binned_rows = []
    for bin_value in np.unique(distance_bin[distance_bin >= 0]):
        observed_selected = distance_bin == bin_value
        sampled_selected = sampled_bin == bin_value
        binned_rows.append({
            "distance_bin": int(bin_value),
            "target_reward_distance_deg": float(np.mean(
                target_distance[observed_selected]
            )),
            "n_observed": int(observed_selected.sum()),
            "n_draws": int(sampled_selected.sum()),
            "observed_error_deg": float(np.mean(
                observed_error[observed_selected]
            )),
            "gaussian_error_deg": float(np.mean(
                gaussian_error[sampled_selected]
            )),
            "empirical_error_deg": float(np.mean(
                empirical_error[sampled_selected]
            )),
        })
    return {
        "schema": "dynamic-tracking-error-residual-generator-v1",
        "summary": pd.DataFrame(summary_rows),
        "quantiles": pd.DataFrame(quantile_rows),
        "binned": pd.DataFrame(binned_rows),
        "distributions": distributions,
        "config": {
            "n_draws": int(n_draws), "random_state": random_state,
            "quantile_probabilities": tuple(probabilities),
            "empirical_resampling": "paired radial/tangential residuals",
            "conditioning": "none",
        },
    }


def compare_dynamic_tracking_error_student_t(
    gaussian_fitted, student_t_fitted, *, model_name="constant_full",
    n_draws=500000, n_distance_bins=10, random_state=2026,
    quantile_probabilities=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
):
    """Compare observed, Gaussian, and refitted Student-t tracking errors.

    Both ordinary and radially truncated Student-t fits are supported.
    """
    student_schema = student_t_fitted.get("schema")
    allowed_schemas = {
        "two-stage-dynamic-gain-student-t-v1",
        "two-stage-dynamic-gain-truncated-student-t-v1",
    }
    if student_schema not in allowed_schemas:
        raise ValueError("Expected a two-stage Student-t gain fit")
    is_truncated = (
        student_schema == "two-stage-dynamic-gain-truncated-student-t-v1"
    )
    if int(n_draws) < 1000:
        raise ValueError("n_draws must be at least 1000")
    probabilities = np.asarray(quantile_probabilities, float)
    if (
        probabilities.ndim != 1 or len(probabilities) < 3
        or np.any(probabilities <= 0) or np.any(probabilities >= 1)
        or np.any(np.diff(probabilities) <= 0)
    ):
        raise ValueError("quantile_probabilities must increase within (0, 1)")
    gaussian_predictive = dynamic_tracking_bias_posterior_predictive(
        gaussian_fitted, model_name=model_name, n_simulations=1,
        n_distance_bins=n_distance_bins, cross_validated=False,
        two_stage_prediction="integrated",
    )
    gaussian_events = gaussian_predictive["event_predictions"].reset_index(
        drop=True
    )
    events = _add_dynamic_geometry(
        student_t_fitted["events"]
    ).reset_index(drop=True)
    if len(events) != len(gaussian_events):
        raise ValueError("Gaussian and Student-t event counts differ")
    student_name = student_t_fitted["model_name"]
    unit_fits = student_t_fitted["unit_fits"][student_name]
    unit_scores = student_t_fitted["unit_scores"].set_index("unit_id")
    unit_ids = [unit_id for unit_id in unit_fits if unit_id in unit_scores.index]
    unit_weights = unit_scores.reindex(unit_ids)["n_saccades"].to_numpy(float)
    unit_weights /= unit_weights.sum()
    student_predictions = []
    student_sigma = []
    student_df = []
    student_truncation_radius = []
    for unit_id in unit_ids:
        fit = unit_fits[unit_id]
        prediction, _ = _predict_dynamic_endpoint_mean(
            events, fit, "student_t_gain"
        )
        student_predictions.append(prediction)
        student_sigma.append(float(fit["sigma_deg"]))
        student_df.append(float(fit["student_t_df"]))
        student_truncation_radius.append(
            float(fit.get("truncation_radius_deg", np.inf))
        )
    student_predictions = np.stack(student_predictions, axis=0)
    student_sigma = np.asarray(student_sigma, float)
    student_df = np.asarray(student_df, float)
    student_truncation_radius = np.asarray(
        student_truncation_radius, float
    )
    observed_endpoint = events[["end_x", "end_y"]].to_numpy(float)
    tracked = events[["tracked_x", "tracked_y"]].to_numpy(float)
    observed_error = np.linalg.norm(observed_endpoint - tracked, axis=1)
    gaussian_prediction = gaussian_events[
        ["predicted_end_x", "predicted_end_y"]
    ].to_numpy(float)
    gaussian_sigma = gaussian_events["predictive_sigma_deg"].to_numpy(float)
    rng = np.random.default_rng(random_state)
    event_index = rng.integers(0, len(events), size=int(n_draws))
    gaussian_residual = (
        rng.normal(size=(int(n_draws), 2))
        * gaussian_sigma[event_index, None]
    )
    gaussian_endpoint = gaussian_prediction[event_index] + gaussian_residual
    gaussian_error = np.linalg.norm(
        gaussian_endpoint - tracked[event_index], axis=1
    )
    selected_units = rng.choice(
        len(unit_ids), size=int(n_draws), p=unit_weights
    )
    selected_df = student_df[selected_units]
    student_scale = (
        student_sigma[selected_units]
        / np.sqrt(rng.chisquare(selected_df) / selected_df)
    )
    student_residual = (
        rng.normal(size=(int(n_draws), 2)) * student_scale[:, None]
    )
    if is_truncated:
        selected_radius = student_truncation_radius[selected_units]
        rejected = np.linalg.norm(student_residual, axis=1) >= selected_radius
        # Rejection sampling is exact for the radially truncated bivariate t.
        while np.any(rejected):
            selected_df_rejected = selected_df[rejected]
            replacement_scale = (
                student_sigma[selected_units[rejected]]
                / np.sqrt(
                    rng.chisquare(selected_df_rejected)
                    / selected_df_rejected
                )
            )
            student_residual[rejected] = (
                rng.normal(size=(int(rejected.sum()), 2))
                * replacement_scale[:, None]
            )
            rejected = (
                np.linalg.norm(student_residual, axis=1) >= selected_radius
            )
    student_endpoint = (
        student_predictions[selected_units, event_index] + student_residual
    )
    student_error = np.linalg.norm(
        student_endpoint - tracked[event_index], axis=1
    )
    student_generator = (
        "truncated_student_t" if is_truncated else "student_t"
    )
    distributions = {
        "observed": observed_error,
        "gaussian": gaussian_error,
        student_generator: student_error,
    }
    summary_rows = []
    quantile_rows = []
    for name, values in distributions.items():
        summary_rows.append({
            "generator": name, "n_values": int(len(values)),
            "mean_error_deg": float(np.mean(values)),
            "median_error_deg": float(np.median(values)),
            "sd_error_deg": float(np.std(values, ddof=1)),
            "rms_error_deg": float(np.sqrt(np.mean(values ** 2))),
            "q90_error_deg": float(np.quantile(values, 0.90)),
            "q95_error_deg": float(np.quantile(values, 0.95)),
            "q99_error_deg": float(np.quantile(values, 0.99)),
        })
        quantiles = np.quantile(values, probabilities)
        quantile_rows.extend({
            "generator": name, "probability": float(probability),
            "tracking_error_deg": float(value),
        } for probability, value in zip(probabilities, quantiles))
    distance = gaussian_events["target_reward_distance_deg"].to_numpy(float)
    finite = np.isfinite(distance)
    codes = np.full(len(events), -1, int)
    codes[finite] = pd.qcut(
        distance[finite], q=min(int(n_distance_bins), len(np.unique(
            distance[finite]
        ))), labels=False, duplicates="drop",
    ).astype(int)
    sampled_codes = codes[event_index]
    binned_rows = []
    for code in np.unique(codes[codes >= 0]):
        observed_selected = codes == code
        sampled_selected = sampled_codes == code
        binned_rows.append({
            "distance_bin": int(code),
            "target_reward_distance_deg": float(np.mean(
                distance[observed_selected]
            )),
            "n_observed": int(observed_selected.sum()),
            "n_draws": int(sampled_selected.sum()),
            "observed_error_deg": float(np.mean(
                observed_error[observed_selected]
            )),
            "gaussian_error_deg": float(np.mean(
                gaussian_error[sampled_selected]
            )),
            f"{student_generator}_error_deg": float(np.mean(
                student_error[sampled_selected]
            )),
        })
    return {
        "schema": "dynamic-tracking-error-residual-generator-v1",
        "summary": pd.DataFrame(summary_rows),
        "quantiles": pd.DataFrame(quantile_rows),
        "binned": pd.DataFrame(binned_rows),
        "distributions": distributions,
        "fit_summary": student_t_fitted["summary"].copy(),
        "unit_scores": student_t_fitted["unit_scores"].copy(),
        "config": {
            "n_draws": int(n_draws), "random_state": random_state,
            "quantile_probabilities": tuple(probabilities),
            "model_name": model_name,
            "student_t_model_name": student_name,
            "student_t_generator": student_generator,
        },
    }


def compare_dynamic_tracking_error_gaussian_mixture(
    gaussian_fitted, mixture_fitted, *, model_name="constant_full",
    n_draws=500000, n_distance_bins=10, random_state=2026,
    quantile_probabilities=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
):
    """Compare observed, single-Gaussian, and refitted mixture errors."""
    if mixture_fitted.get("schema") != (
        "two-stage-dynamic-gain-gaussian-mixture-v1"
    ):
        raise ValueError("Expected a two-stage Gaussian-mixture gain fit")
    if int(n_draws) < 1000:
        raise ValueError("n_draws must be at least 1000")
    probabilities = np.asarray(quantile_probabilities, float)
    if (
        probabilities.ndim != 1 or len(probabilities) < 3
        or np.any(probabilities <= 0) or np.any(probabilities >= 1)
        or np.any(np.diff(probabilities) <= 0)
    ):
        raise ValueError("quantile_probabilities must increase within (0, 1)")
    gaussian_predictive = dynamic_tracking_bias_posterior_predictive(
        gaussian_fitted, model_name=model_name, n_simulations=1,
        n_distance_bins=n_distance_bins, cross_validated=False,
        two_stage_prediction="integrated",
    )
    gaussian_events = gaussian_predictive["event_predictions"].reset_index(
        drop=True
    )
    events = _add_dynamic_geometry(
        mixture_fitted["events"]
    ).reset_index(drop=True)
    if len(events) != len(gaussian_events):
        raise ValueError("Gaussian and mixture event counts differ")
    mixture_name = mixture_fitted["model_name"]
    unit_fits = mixture_fitted["unit_fits"][mixture_name]
    unit_scores = mixture_fitted["unit_scores"].set_index("unit_id")
    unit_ids = [unit_id for unit_id in unit_fits if unit_id in unit_scores.index]
    unit_weights = unit_scores.reindex(unit_ids)["n_saccades"].to_numpy(float)
    unit_weights /= unit_weights.sum()
    mixture_predictions = []
    sigma_core = []
    sigma_tail = []
    tail_probability = []
    for unit_id in unit_ids:
        fit = unit_fits[unit_id]
        prediction, _ = _predict_dynamic_endpoint_mean(
            events, fit, "gaussian_mixture_gain"
        )
        mixture_predictions.append(prediction)
        sigma_core.append(float(fit["sigma_core_deg"]))
        sigma_tail.append(float(fit["sigma_tail_deg"]))
        tail_probability.append(float(fit["tail_probability"]))
    mixture_predictions = np.stack(mixture_predictions, axis=0)
    sigma_core = np.asarray(sigma_core, float)
    sigma_tail = np.asarray(sigma_tail, float)
    tail_probability = np.asarray(tail_probability, float)
    observed_endpoint = events[["end_x", "end_y"]].to_numpy(float)
    tracked = events[["tracked_x", "tracked_y"]].to_numpy(float)
    observed_error = np.linalg.norm(observed_endpoint - tracked, axis=1)
    gaussian_prediction = gaussian_events[
        ["predicted_end_x", "predicted_end_y"]
    ].to_numpy(float)
    gaussian_sigma = gaussian_events["predictive_sigma_deg"].to_numpy(float)
    rng = np.random.default_rng(random_state)
    event_index = rng.integers(0, len(events), size=int(n_draws))
    gaussian_endpoint = gaussian_prediction[event_index] + (
        rng.normal(size=(int(n_draws), 2))
        * gaussian_sigma[event_index, None]
    )
    gaussian_error = np.linalg.norm(
        gaussian_endpoint - tracked[event_index], axis=1
    )
    selected_units = rng.choice(
        len(unit_ids), size=int(n_draws), p=unit_weights
    )
    is_tail = rng.random(int(n_draws)) < tail_probability[selected_units]
    selected_sigma = sigma_core[selected_units].copy()
    selected_sigma[is_tail] = sigma_tail[selected_units[is_tail]]
    mixture_endpoint = mixture_predictions[selected_units, event_index] + (
        rng.normal(size=(int(n_draws), 2)) * selected_sigma[:, None]
    )
    mixture_error = np.linalg.norm(
        mixture_endpoint - tracked[event_index], axis=1
    )
    distributions = {
        "observed": observed_error,
        "gaussian": gaussian_error,
        "gaussian_mixture": mixture_error,
    }
    summary_rows = []
    quantile_rows = []
    for name, values in distributions.items():
        summary_rows.append({
            "generator": name, "n_values": int(len(values)),
            "mean_error_deg": float(np.mean(values)),
            "median_error_deg": float(np.median(values)),
            "sd_error_deg": float(np.std(values, ddof=1)),
            "rms_error_deg": float(np.sqrt(np.mean(values ** 2))),
            "q90_error_deg": float(np.quantile(values, 0.90)),
            "q95_error_deg": float(np.quantile(values, 0.95)),
            "q99_error_deg": float(np.quantile(values, 0.99)),
            "max_error_deg": float(np.max(values)),
        })
        quantiles = np.quantile(values, probabilities)
        quantile_rows.extend({
            "generator": name, "probability": float(probability),
            "tracking_error_deg": float(value),
        } for probability, value in zip(probabilities, quantiles))
    distance = gaussian_events["target_reward_distance_deg"].to_numpy(float)
    finite = np.isfinite(distance)
    codes = np.full(len(events), -1, int)
    codes[finite] = pd.qcut(
        distance[finite], q=min(int(n_distance_bins), len(np.unique(
            distance[finite]
        ))), labels=False, duplicates="drop",
    ).astype(int)
    sampled_codes = codes[event_index]
    binned_rows = []
    for code in np.unique(codes[codes >= 0]):
        observed_selected = codes == code
        sampled_selected = sampled_codes == code
        binned_rows.append({
            "distance_bin": int(code),
            "target_reward_distance_deg": float(np.mean(
                distance[observed_selected]
            )),
            "n_observed": int(observed_selected.sum()),
            "n_draws": int(sampled_selected.sum()),
            "observed_error_deg": float(np.mean(
                observed_error[observed_selected]
            )),
            "gaussian_error_deg": float(np.mean(
                gaussian_error[sampled_selected]
            )),
            "gaussian_mixture_error_deg": float(np.mean(
                mixture_error[sampled_selected]
            )),
        })
    return {
        "schema": "dynamic-tracking-error-residual-generator-v1",
        "summary": pd.DataFrame(summary_rows),
        "quantiles": pd.DataFrame(quantile_rows),
        "binned": pd.DataFrame(binned_rows),
        "distributions": distributions,
        "fit_summary": mixture_fitted["summary"].copy(),
        "unit_scores": mixture_fitted["unit_scores"].copy(),
        "config": {
            "n_draws": int(n_draws), "random_state": random_state,
            "quantile_probabilities": tuple(probabilities),
            "model_name": model_name,
            "mixture_model_name": mixture_name,
        },
    }


def plot_dynamic_tracking_error_residual_generators(
    comparison, *, bins=80, observed_color="#222222",
    gaussian_color="#D55E00", empirical_color="#009E73",
    student_t_color="#7B3294",
    remove_top_right_spines=True,
):
    """Plot observed, Gaussian, and empirical-residual tracking errors."""
    import matplotlib.pyplot as plt

    if comparison.get("schema") != (
        "dynamic-tracking-error-residual-generator-v1"
    ):
        raise ValueError("Expected a residual-generator comparison")
    distributions = comparison["distributions"]
    colors = {
        "observed": observed_color, "gaussian": gaussian_color,
        "empirical": empirical_color, "student_t": student_t_color,
        "truncated_student_t": student_t_color,
        "gaussian_mixture": empirical_color,
    }
    labels = {
        "observed": "Observed", "gaussian": "Gaussian residuals",
        "empirical": "Empirical residuals", "student_t": "Student-t",
        "truncated_student_t": "Truncated Student-t",
        "gaussian_mixture": "Gaussian mixture",
    }
    generator_names = [
        name for name in distributions if name != "observed"
    ]
    fallback = plt.get_cmap("tab10")
    for index, name in enumerate(distributions):
        colors.setdefault(name, fallback(index % 10))
        labels.setdefault(name, str(name).replace("_", " ").title())
    upper = max(
        float(np.quantile(values, 0.995))
        for values in distributions.values()
    )
    edges = np.linspace(0, upper, int(bins) + 1)
    figure, axes = plt.subplots(
        1, 4, figsize=(18.0, 4.1), constrained_layout=True,
        squeeze=False,
    )
    axes = axes.ravel()
    for name, values in distributions.items():
        axes[0].hist(
            values, bins=edges, density=True, histtype="step", lw=2,
            color=colors[name], label=labels[name],
        )
        sorted_values = np.sort(values)
        keep = np.unique(np.linspace(
            0, len(sorted_values) - 1,
            min(2500, len(sorted_values)), dtype=int,
        ))
        survival = (len(sorted_values) - keep) / len(sorted_values)
        axes[1].plot(
            sorted_values[keep], survival, color=colors[name], lw=2,
            label=labels[name],
        )
    axes[0].set_xlabel("Tracking error (deg)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Error distribution")
    axes[1].set_xlabel("Tracking error (deg)")
    axes[1].set_ylabel("Proportion exceeding value")
    axes[1].set_yscale("log")
    axes[1].set_title("Upper tail")
    quantiles = comparison["quantiles"]
    observed_quantiles = quantiles.loc[
        lambda frame: frame["generator"].eq("observed")
    ].set_index("probability")["tracking_error_deg"]
    for name in generator_names:
        values = quantiles.loc[
            lambda frame: frame["generator"].eq(name)
        ].set_index("probability")["tracking_error_deg"]
        common = observed_quantiles.index.intersection(values.index)
        axes[2].plot(
            observed_quantiles.loc[common], values.loc[common], "o-",
            color=colors[name], lw=2, ms=5, label=labels[name],
        )
    qq_limit = max(axes[2].get_xlim()[1], axes[2].get_ylim()[1])
    axes[2].plot([0, qq_limit], [0, qq_limit], "--", color="#777777", lw=1)
    axes[2].set_xlim(0, qq_limit)
    axes[2].set_ylim(0, qq_limit)
    axes[2].set_xlabel("Observed tracking-error quantile (deg)")
    axes[2].set_ylabel("Generated quantile (deg)")
    axes[2].set_title("Quantile calibration")
    binned = comparison["binned"].sort_values(
        "target_reward_distance_deg"
    )
    distance = binned["target_reward_distance_deg"]
    axes[3].plot(
        distance, binned["observed_error_deg"], "o-",
        color=observed_color, lw=2, label="Observed",
    )
    for name in generator_names:
        axes[3].plot(
            distance, binned[f"{name}_error_deg"], "o-",
            color=colors[name], lw=2, label=labels[name],
        )
    axes[3].set_xlabel("Tracked target–reward distance (deg)")
    axes[3].set_ylabel("Mean tracking error (deg)")
    axes[3].set_title("Mean error by reward distance")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    axes[2].legend(frameon=False)
    axes[3].legend(frameon=False)
    return figure, axes


def plot_dynamic_tracking_bias_decomposition(
    predictive_check, *, components=("tracked", "other", "reward", "center"),
    show_total=True, show_observed=False, component_colors=None,
    title=None, remove_top_right_spines=True, stratify_by_coherence=False,
):
    """Plot full-context ablations, optionally in coherence-stratum panels."""
    import matplotlib.pyplot as plt

    if predictive_check.get("schema") != "dynamic-tracking-bias-ppc-v1":
        raise ValueError("Expected a dynamic tracking-bias predictive check")
    binned = predictive_check["binned"]
    colors = {
        "tracked": "#0072B2", "other": "#CC79A7",
        "reward": "#D55E00", "center": "#777777",
    }
    if component_colors is not None:
        colors.update(component_colors)
    components = tuple(components)
    allowed_components = ("tracked", "other", "reward", "center")
    if (
        not components or len(set(components)) != len(components)
        or set(components).difference(allowed_components)
    ):
        raise ValueError(
            "components must contain unique values chosen from tracked, "
            "other, reward, and center"
        )
    labels = {
        "tracked": "Tracked target", "other": "Untracked target",
        "reward": "Reward", "center": "Screen center",
    }
    if stratify_by_coherence:
        coherence_binned = predictive_check.get("binned_by_coherence")
        if coherence_binned is None or coherence_binned.empty:
            raise ValueError(
                "No coherence-stratified results are available. Recreate the "
                "predictive check with n_coherence_bins=2 or greater."
            )
        groups = [
            (coherence_bin, coherence_binned.loc[
                lambda frame: frame["coherence_bin"].eq(coherence_bin)
            ].sort_values("target_reward_distance_deg"))
            for coherence_bin in sorted(
                coherence_binned["coherence_bin"].unique()
            )
        ]
    else:
        groups = [(None, binned)]
    figure, axes = plt.subplots(
        1, len(groups), figsize=(6.0 * len(groups), 4.4),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    base_title = (
        "Full-context attractor ablations (not additive)"
        if title is None else str(title)
    )
    for panel, ((coherence_bin, group), axis) in enumerate(zip(groups, axes)):
        distance = group["target_reward_distance_deg"].to_numpy(float)
        for component in components:
            axis.plot(
                distance,
                group[f"full_context_{component}_effect_deg"],
                "o-", color=colors[component], lw=2, ms=5,
                label=labels[component],
            )
        if show_total:
            axis.plot(
                distance, group["predicted_reward_bias_deg"],
                color="#009E73", lw=2.6, label="Full predicted bias",
            )
        if show_observed:
            axis.plot(
                distance, group["observed_reward_bias_deg"], "o--",
                color="#222222", lw=1.5, ms=5, label="Observed bias",
            )
        axis.axhline(0, color="black", ls="--", lw=1)
        axis.set_xlabel("Tracked target–reward distance (deg)")
        axis.set_ylabel("Change when attractor is disabled (deg toward reward)")
        if coherence_bin is None:
            axis.set_title(base_title)
        else:
            mean_coherence = np.average(
                group["coherence_mean"], weights=group["n_saccades"]
            )
            stratum_label = str(group["coherence_label"].iloc[0])
            axis.set_title(
                f"{base_title}\n{stratum_label} coherence "
                f"(mean={mean_coherence:.2g})"
            )
        if panel == 0:
            axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return (figure, axes) if stratify_by_coherence else (figure, axes[0])


def plot_dynamic_tracking_bias_decomposition_by_component(
    predictive_check, *, components=("reward", "center", "other"),
    coherence_colors=None, title=None, remove_top_right_spines=True,
):
    """Plot one ablation panel per component with coherence overlaid."""
    import matplotlib.pyplot as plt

    if predictive_check.get("schema") != "dynamic-tracking-bias-ppc-v1":
        raise ValueError("Expected a dynamic tracking-bias predictive check")
    coherence_binned = predictive_check.get("binned_by_coherence")
    if coherence_binned is None or coherence_binned.empty:
        raise ValueError(
            "No coherence-stratified results are available. Recreate the "
            "predictive check with n_coherence_bins=2 or greater."
        )
    components = tuple(components)
    allowed_components = ("tracked", "other", "reward", "center")
    if (
        not components or len(set(components)) != len(components)
        or set(components).difference(allowed_components)
    ):
        raise ValueError(
            "components must contain unique values chosen from tracked, "
            "other, reward, and center"
        )
    component_labels = {
        "tracked": "Tracked target", "other": "Untracked target",
        "reward": "Reward", "center": "Screen center",
    }
    coherence_bins = sorted(coherence_binned["coherence_bin"].unique())
    if coherence_colors is None:
        cmap = plt.get_cmap("viridis")
        colors = {
            value: cmap(position) for value, position in zip(
                coherence_bins,
                np.linspace(0.08, 0.92, len(coherence_bins)),
            )
        }
    elif isinstance(coherence_colors, dict):
        colors = {
            value: coherence_colors.get(
                value, coherence_colors.get(str(value), "#555555")
            ) for value in coherence_bins
        }
    else:
        supplied = list(coherence_colors)
        if len(supplied) < len(coherence_bins):
            raise ValueError(
                "coherence_colors must have at least one color per "
                "coherence stratum"
            )
        if all(
            isinstance(value, (int, np.integer))
            and 0 <= int(value) < len(supplied)
            for value in coherence_bins
        ):
            colors = {
                value: supplied[int(value)] for value in coherence_bins
            }
        else:
            colors = dict(zip(coherence_bins, supplied))

    figure, axes = plt.subplots(
        1, len(components), figsize=(5.2 * len(components), 4.4),
        constrained_layout=True, squeeze=False, sharey=True,
    )
    axes = axes.ravel()
    for axis, component in zip(axes, components):
        for coherence_bin in coherence_bins:
            group = coherence_binned.loc[
                lambda frame: frame["coherence_bin"].eq(coherence_bin)
            ].sort_values("target_reward_distance_deg")
            mean_coherence = np.average(
                group["coherence_mean"], weights=group["n_saccades"]
            )
            if np.isclose(
                group["coherence_min"].min(), group["coherence_max"].max()
            ):
                label = f"Coherence = {mean_coherence:g}"
            else:
                stratum_label = str(group["coherence_label"].iloc[0])
                label = f"{stratum_label} coherence ({mean_coherence:.2g})"
            axis.plot(
                group["target_reward_distance_deg"],
                group[f"full_context_{component}_effect_deg"],
                "o-", color=colors[coherence_bin], lw=2, ms=5,
                label=label,
            )
        axis.axhline(0, color="black", ls="--", lw=1)
        axis.set_xlabel("Tracked target–reward distance (deg)")
        axis.set_title(component_labels[component])
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].set_ylabel(
        "Change when attractor is disabled (deg toward reward)"
    )
    axes[-1].legend(frameon=False)
    if title is not None:
        figure.suptitle(str(title))
    return figure, axes


def plot_dynamic_no_reward_tracking_bias(predictive_check, **kwargs):
    """Compatibility alias for the full tracking-bias decomposition plot."""
    if "show_full_prediction" in kwargs and "show_observed" not in kwargs:
        kwargs["show_observed"] = kwargs.pop("show_full_prediction")
    return plot_dynamic_tracking_bias_decomposition(
        predictive_check, **kwargs
    )


def _endpoint_pressure_from_fit(risk, fit):
    """Evaluate a fitted endpoint equilibrium on timing-risk rows."""
    required = [
        *(f"{name}_{axis}" for name in _DYNAMIC_ATTRACTORS for axis in ("d" + "x", "d" + "y")),
        *(f"{name}_distance_deg" for name in _DYNAMIC_ATTRACTORS),
    ]
    missing = [name for name in required if name not in risk]
    if missing:
        raise ValueError(
            "The timing risk set lacks endpoint-pressure geometry. Re-run the "
            f"dynamic-range preparation cell. Missing: {missing[:6]}"
        )
    distances = risk[[f"{name}_distance_deg" for name in _DYNAMIC_ATTRACTORS]].to_numpy(float)
    features, _ = _dynamic_distance_basis(
        distances, np.ones(len(risk)), fit["form"], info=fit["basis_info"]
    )
    parameters = fit["parameters"].set_index("parameter")["estimate"]
    n_attractors = len(_DYNAMIC_ATTRACTORS); n_basis = features.shape[2]
    alpha = np.asarray([parameters[f"alpha_{name}"] for name in _DYNAMIC_ATTRACTORS])
    logits_active = np.broadcast_to(alpha, (len(risk), n_attractors)).copy()
    basis_labels = {
        "constant": (), "linear": ("linear_per_deg",),
        "log": ("log1p_distance",), "saturating": ("saturating",),
        "spline": ("near_per_deg", "far_per_deg"),
    }[fit["form"]]
    for basis_index, label in enumerate(basis_labels):
        coefficient = np.asarray([
            parameters[f"beta_{label}_{name}"] for name in _DYNAMIC_ATTRACTORS
        ])
        logits_active += features[:, :, basis_index] * coefficient
    learning_form = fit.get("learning_form", "none")
    if learning_form != "none":
        experience = np.maximum(risk["trial"].to_numpy(float) - 1.0, 0.0)
        learning = experience / 10 if learning_form == "linear" else np.log1p(experience)
        parameter_name = (
            "gamma_reward_per_10_trials" if learning_form == "linear"
            else "gamma_reward_log1p_experience"
        )
        logits_active[:, _DYNAMIC_ATTRACTORS.index("reward")] += parameters[parameter_name] * learning
    if fit.get("model_type", "pooled") != "pooled":
        contrast = _effect_design_for_fit(risk, fit)
        logits_active += contrast @ np.asarray(fit["group_effect_parameters"])
    logits = np.c_[np.zeros(len(risk)), logits_active]
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits); weights /= weights.sum(axis=1, keepdims=True)
    vectors = np.zeros((len(risk), 1 + n_attractors, 2))
    for column, name in enumerate(_DYNAMIC_ATTRACTORS, start=1):
        vectors[:, column] = risk[[f"{name}_dx", f"{name}_dy"]].to_numpy(float)
    displacement = np.einsum("nk,nkd->nd", weights, vectors)
    return pd.DataFrame({
        "endpoint_pressure_dx": displacement[:, 0],
        "endpoint_pressure_dy": displacement[:, 1],
        "endpoint_pressure_deg": np.linalg.norm(displacement, axis=1),
    }, index=risk.index)


def crossfit_endpoint_pressure(
    prepared_range, *, endpoint_form="log", weighting="saccade",
    cv_mode="within-day", within_day_folds=5, model_type="pooled",
    effect_group="day_id", random_effect_sd=0.5, n_jobs=12,
):
    """Create leakage-resistant endpoint-equilibrium pressure for timing fits."""
    events = _add_dynamic_geometry(prepared_range["events"]).reset_index(drop=True)
    risk = prepared_range["timing_risk_set"].copy().reset_index(drop=True)
    endpoint_form = str(endpoint_form).strip().lower()
    cv_mode = str(cv_mode).strip().lower().replace("_", "-")
    if cv_mode not in {"within-day", "leave-one-day-out"}:
        raise ValueError("cv_mode must be within-day or leave-one-day-out")

    def fold_codes(frame):
        keys = (
            _effect_group_series(frame, effect_group).astype(str) + "|"
            + frame["block"].astype(str) + "|" + frame["trial"].astype(str)
        )
        hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy(np.uint64)
        return (hashed % int(within_day_folds)).astype(int)

    splits = []
    if cv_mode == "within-day":
        event_fold, risk_fold = fold_codes(events), fold_codes(risk)
        for fold in range(int(within_day_folds)):
            splits.append((f"fold_{fold+1}", event_fold != fold, risk_fold == fold))
    else:
        event_primary = _effect_group_series(events, effect_group, primary=True).to_numpy()
        risk_primary = _effect_group_series(risk, effect_group, primary=True).to_numpy()
        for day in pd.unique(risk_primary):
            splits.append((day, event_primary != day, risk_primary == day))

    def fit_split(label, train_rows, test_rows):
        fit = _fit_dynamic_distance_form_one(
            events.loc[train_rows].reset_index(drop=True), endpoint_form, weighting,
            model_type=model_type, effect_group=effect_group,
            random_effect_sd=random_effect_sd,
        )
        pressure = _endpoint_pressure_from_fit(risk.loc[test_rows], fit)
        return label, np.flatnonzero(test_rows), pressure, fit

    workers = min(int(n_jobs), len(splits)) if int(n_jobs) > 0 else int(n_jobs)
    fitted = Parallel(n_jobs=workers, prefer="threads")(
        delayed(fit_split)(*split) for split in splits
    )
    output = np.full((len(risk), 3), np.nan)
    fold_label = np.full(len(risk), "", object)
    fold_fits = {}
    for label, rows, pressure, fit in fitted:
        output[rows] = pressure.to_numpy(float)
        fold_label[rows] = label; fold_fits[label] = fit
    risk[["endpoint_pressure_dx", "endpoint_pressure_dy", "endpoint_pressure_deg"]] = output
    risk["endpoint_pressure_fold"] = fold_label
    full_fit = _fit_dynamic_distance_form_one(
        events, endpoint_form, weighting, model_type=model_type,
        effect_group=effect_group, random_effect_sd=random_effect_sd,
    )
    full_pressure = _endpoint_pressure_from_fit(risk, full_fit)
    for column in full_pressure:
        risk[f"full_{column}"] = full_pressure[column]
    return {
        "schema": "crossfitted-endpoint-pressure-v1", "risk_set": risk,
        "events": events, "fold_fits": fold_fits, "full_fit": full_fit,
        "config": {"endpoint_form": endpoint_form, "weighting": weighting,
                   "cv_mode": cv_mode, "within_day_folds": int(within_day_folds),
                   "model_type": model_type, "effect_group": effect_group},
    }


def fit_dynamic_distance_form_comparison(
    events, *, forms=("constant", "linear", "log", "saturating", "spline"),
    weighting="saccade", n_jobs=12, model_type="pooled",
    effect_group="day_id", cv_mode="both", within_day_folds=5,
    random_effect_sd=0.5,
):
    """Compare full dynamic models with alternative log-weight distance forms."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    days = pd.unique(events["day_id"])
    _, effective_model_type, _, _, _ = _resolve_effect_structure(
        events, model_type, effect_group
    )
    cv_mode = str(cv_mode).lower().replace("_", "-")
    splits = []
    if cv_mode in {"within-day", "both"}:
        assignments = np.full(len(events), -1, int)
        day_values = _effect_group_series(events, effect_group, primary=True).to_numpy()
        for day in pd.unique(day_values):
            selected = day_values == day
            trial_codes = pd.factorize(events.loc[selected, ["block", "trial"]].astype(str).agg("_".join, axis=1))[0]
            assignments[np.flatnonzero(selected)] = trial_codes % min(int(within_day_folds), max(trial_codes.max()+1, 2))
        for fold in np.unique(assignments):
            test = assignments == fold
            splits.append(("within-day", f"fold_{fold+1}", ~test, test))
    if cv_mode in {"leave-one-day-out", "both"} and len(days) >= 2:
        values = _effect_group_series(events, effect_group, primary=True).to_numpy()
        for day in days:
            test = values == str(day)
            splits.append(("leave-one-day-out", str(day), ~test, test))
    if not splits:
        raise ValueError("No CV splits were available")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    n_jobs = int(n_jobs)
    workers = min(n_jobs, len(splits)) if n_jobs > 0 else n_jobs
    fits, comparison_rows, daily_rows, fold_rows = {}, [], [], []

    def fit_one_fold(split, form):
        validation, held_out, train_rows, test_rows = split
        train = events.loc[train_rows].reset_index(drop=True)
        test = events.loc[test_rows].reset_index(drop=True)
        with threadpool_limits(limits=1):
            fold_fit = _fit_dynamic_distance_form_one(
                train, form, weighting, model_type=effective_model_type,
                effect_group=effect_group, random_effect_sd=random_effect_sd,
            )
        squared, nll, weight = _predict_dynamic_distance_form(test, fold_fit, weighting)
        return validation, held_out, test, fold_fit, float(np.average(squared, weights=weight)), float(np.average(nll, weights=weight))

    for form in forms:
        with threadpool_limits(limits=1):
            fit = _fit_dynamic_distance_form_one(
                events, form, weighting, model_type=effective_model_type,
                effect_group=effect_group, random_effect_sd=random_effect_sd,
            )
        fits[form] = fit
        daily_mse, daily_nll = [], []
        jobs = (
            [fit_one_fold(split, form) for split in splits]
            if workers == 1 else
            Parallel(n_jobs=workers, prefer="threads")(
                delayed(fit_one_fold)(split, form) for split in splits
            )
        )
        for validation, held_out, test, fold_fit, mse, nll_mean in jobs:
            daily_mse.append(mse); daily_nll.append(nll_mean)
            daily_rows.append({
                "distance_form": form, "cv_mode": validation, "held_out_day": held_out,
                "n_saccades": len(test), "rmse_2d_deg": np.sqrt(mse),
                "nll_per_saccade": nll_mean,
            })
            for row in fold_fit["parameters"].itertuples(index=False):
                fold_rows.append({
                    "distance_form": form, "held_out_day": held_out,
                    "parameter": row.parameter, "estimate": row.estimate,
                    "converged": fold_fit["converged"],
                })
        primary_jobs = [job for job in jobs if job[0] == "within-day"] or jobs
        primary_mse = [job[4] for job in primary_jobs]; primary_nll = [job[5] for job in primary_jobs]
        comparison_rows.append({
            "distance_form": form, "n_parameters": fit["n_parameters"],
            "n_days": len(days), "n_saccades": len(events),
            "train_rmse_2d_deg": fit["rmse_2d_deg"],
            "cv_rmse_2d_deg": float(np.sqrt(np.mean(primary_mse))),
            "cv_nll_per_saccade": float(np.mean(primary_nll)),
            "converged": fit["converged"],
        })
    return {
        "schema": "dynamic-distance-form-comparison-v1", "events": events,
        "fits": fits,
        "comparison": pd.DataFrame(comparison_rows).sort_values("cv_nll_per_saccade"),
        "daily_cv": pd.DataFrame(daily_rows), "fold_parameters": pd.DataFrame(fold_rows),
        "config": {"weighting": weighting, "cv": cv_mode, "forms": tuple(forms),
                   "n_jobs": n_jobs, "parallel_axis": "cv_units_within_model",
                   "model_type_requested": str(model_type).lower(),
                   "model_type": effective_model_type, "effect_group": effect_group,
                   "random_effect_sd": tuple(np.asarray(
                       random_effect_sd, float
                   ).reshape(-1))},
    }


def fit_pooled_dynamic_attractor_models(
    events, *, model_specifications, weighting="saccade", cv_mode="both",
    within_day_folds=5, n_jobs=12, verbose=0,
):
    """Fit one coefficient vector per candidate across all saccades.

    Full-data fits supply the reported coefficients. Held-out-day fits supply
    paired model-comparison scores and diagnostic coefficient variability. If
    only within-day validation is requested, complete trial folds are used.
    """
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    if not isinstance(model_specifications, dict) or not model_specifications:
        raise ValueError("model_specifications must be a non-empty dictionary")
    allowed_forms = {"constant", "linear", "log", "saturating", "spline"}
    specifications = {}
    for name, raw in model_specifications.items():
        specification = dict(raw)
        form = str(specification.get("form", "")).strip().lower()
        active = tuple(specification.get(
            "active_attractors", _DYNAMIC_ATTRACTORS
        ))
        unknown = set(active).difference(_DYNAMIC_ATTRACTORS)
        if form not in allowed_forms:
            raise ValueError(
                f"Model {name!r} has unknown distance form {form!r}"
            )
        if not active or unknown or len(set(active)) != len(active):
            raise ValueError(
                f"Model {name!r} has invalid active_attractors {active!r}"
            )
        specifications[str(name)] = {
            "form": form, "active_attractors": active,
        }
    cv_mode = str(cv_mode).strip().lower().replace("_", "-")
    cv_mode = {"within-unit": "within-day"}.get(cv_mode, cv_mode)
    if cv_mode not in {"both", "within-day", "leave-one-day-out", "none"}:
        raise ValueError(
            "cv_mode must be both, within-day, leave-one-day-out, or none"
        )
    if int(within_day_folds) < 2:
        raise ValueError("within_day_folds must be at least 2")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")

    splits = []
    days = events["day_id"].astype(str).to_numpy()
    if cv_mode in {"both", "leave-one-day-out"} and len(np.unique(days)) >= 2:
        for day in pd.unique(days):
            test = days == day
            splits.append(("leave-one-day-out", str(day), ~test, test))
    if cv_mode in {"both", "within-day"}:
        assignments = np.full(len(events), -1, int)
        for day in pd.unique(days):
            selected = days == day
            trial_key = (
                events.loc[selected, "block"].astype(str) + "|"
                + events.loc[selected, "trial"].astype(str)
            )
            codes = pd.factorize(trial_key, sort=True)[0]
            folds = min(int(within_day_folds), int(codes.max() + 1))
            assignments[np.flatnonzero(selected)] = codes % max(folds, 1)
        for fold in np.unique(assignments[assignments >= 0]):
            test = assignments == fold
            if test.any() and (~test).sum() >= 10:
                splits.append(("within-day", f"fold_{fold + 1}", ~test, test))

    def fit_full(model_name, specification):
        with threadpool_limits(limits=1):
            fit = _fit_dynamic_distance_form_one(
                events, specification["form"], weighting=weighting,
                model_type="pooled",
                active_attractors=specification["active_attractors"],
            )
        squared, nll, weight = _predict_dynamic_distance_form(
            events, fit, weighting
        )
        return model_name, fit, squared, nll, weight

    def fit_split(model_name, specification, split):
        validation, unit_id, train_rows, test_rows = split
        train = events.loc[train_rows].reset_index(drop=True)
        test = events.loc[test_rows].reset_index(drop=True)
        with threadpool_limits(limits=1):
            fit = _fit_dynamic_distance_form_one(
                train, specification["form"], weighting=weighting,
                model_type="pooled",
                active_attractors=specification["active_attractors"],
            )
        squared, nll, weight = _predict_dynamic_distance_form(
            test, fit, weighting
        )
        return model_name, validation, unit_id, fit, test, squared, nll, weight

    full_jobs = list(specifications.items())
    split_jobs = [
        (model_name, specification, split)
        for model_name, specification in specifications.items()
        for split in splits
    ]
    total_jobs = len(full_jobs) + len(split_jobs)
    workers = min(int(n_jobs), total_jobs) if int(n_jobs) > 0 else int(n_jobs)
    if workers == 1:
        full_results = [fit_full(*job) for job in full_jobs]
        split_results = [fit_split(*job) for job in split_jobs]
    else:
        results = Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )([
            delayed(fit_full)(*job) for job in full_jobs
        ] + [
            delayed(fit_split)(*job) for job in split_jobs
        ])
        full_results = results[:len(full_jobs)]
        split_results = results[len(full_jobs):]

    fits = {}; train_scores = {}
    for model_name, fit, squared, nll, weight in full_results:
        fits[model_name] = fit
        train_scores[model_name] = {
            "train_rmse_2d_deg": float(np.sqrt(np.average(
                squared, weights=weight
            ))),
            "train_nll_per_saccade": float(np.average(nll, weights=weight)),
        }
    split_rows = []; split_parameters = []; split_fits = {}
    for model_name, validation, unit_id, fit, test, squared, nll, weight in split_results:
        split_fits.setdefault(model_name, {}).setdefault(validation, {})[
            unit_id
        ] = fit
        common = {
            "model": model_name, "validation": validation,
            "unit_id": unit_id, "n_saccades": int(len(test)),
        }
        split_rows.append({
            **common,
            "cv_rmse_2d_deg": float(np.sqrt(np.average(
                squared, weights=weight
            ))),
            "cv_nll_per_saccade": float(np.average(nll, weights=weight)),
        })
        for parameter in fit["parameters"].itertuples(index=False):
            split_parameters.append({
                **common, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "converged": bool(fit["converged"]),
            })
    fold_scores = pd.DataFrame(split_rows)
    primary_validation = (
        "leave-one-day-out"
        if not fold_scores.empty
        and fold_scores["validation"].eq("leave-one-day-out").any()
        else "within-day"
        if not fold_scores.empty else "training"
    )
    if primary_validation == "training":
        unit_scores = pd.DataFrame([{
            "model": model_name, "unit_id": "pooled",
            "n_saccades": int(len(events)),
            "cv_rmse_2d_deg": np.nan, "cv_nll_per_saccade": np.nan,
            **score,
        } for model_name, score in train_scores.items()])
    else:
        unit_scores = fold_scores.loc[
            fold_scores["validation"].eq(primary_validation)
        ].copy()
        unit_scores["train_rmse_2d_deg"] = np.nan
        unit_scores["train_nll_per_saccade"] = np.nan
    parameter_table = pd.DataFrame(split_parameters)
    diagnostic_parameters = (
        parameter_table.loc[
            parameter_table["validation"].eq(primary_validation)
        ].copy()
        if not parameter_table.empty and primary_validation != "training"
        else pd.DataFrame(columns=[
            "model", "unit_id", "n_saccades", "parameter", "estimate",
            "converged",
        ])
    )
    parameter_rows = []
    for model_name, fit in fits.items():
        local = diagnostic_parameters.loc[
            diagnostic_parameters.get("model", pd.Series(dtype=str)).eq(model_name)
        ] if not diagnostic_parameters.empty else diagnostic_parameters
        for parameter in fit["parameters"].itertuples(index=False):
            values = local.loc[
                local.get("parameter", pd.Series(dtype=str)).eq(parameter.parameter),
                "estimate",
            ].to_numpy(float) if not local.empty else np.array([], float)
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            parameter_rows.append({
                "model": model_name, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "weighted_sd_across_units": sd,
                "weighted_sem_across_units": (
                    sd / np.sqrt(len(values)) if len(values) > 1 else np.nan
                ),
                "n_units": int(len(values)), "n_saccades": int(len(events)),
                "effective_n_units": float(len(values)),
            })
    parameter_summary = pd.DataFrame(parameter_rows)
    score_column = (
        "cv_nll_per_saccade"
        if primary_validation != "training" else "train_nll_per_saccade"
    )
    comparison_rows = []
    for model_name, specification in specifications.items():
        group = unit_scores.loc[unit_scores["model"].eq(model_name)]
        valid = group.loc[np.isfinite(group[score_column])]
        comparison_rows.append({
            "model": model_name,
            "distance_form": specification["form"],
            "includes_center": "center" in specification["active_attractors"],
            "n_units": int(len(valid)),
            "n_saccades": int(valid["n_saccades"].sum()),
            "weighted_nll_per_saccade": float(np.average(
                valid[score_column], weights=valid["n_saccades"]
            )),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "weighted_nll_per_saccade"
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    return {
        "schema": "pooled-dynamic-attractor-v1", "events": events,
        "fits": fits, "cv_fits": split_fits,
        "unit_parameters": diagnostic_parameters,
        "parameter_summary": parameter_summary,
        "unit_scores": unit_scores, "fold_scores": fold_scores,
        "comparison": comparison,
        "excluded_units": pd.DataFrame(),
        "config": {
            "model_type": "pooled", "effect_group": None,
            "comparison_unit": (
                "day" if primary_validation == "leave-one-day-out" else "fold"
            ),
            "weighting": weighting, "cv_mode": cv_mode,
            "primary_validation": primary_validation,
            "within_day_folds": int(within_day_folds),
            "model_specifications": specifications, "n_jobs": int(n_jobs),
            "parallel_axis": "model_by_cv_split",
        },
    }


def fit_two_stage_dynamic_attractor_models(
    events, *, model_specifications, weighting="saccade", cv_mode="both",
    stage_one_unit="day", within_unit_folds=5,
    min_saccades_per_unit=100, min_trials_per_unit=10,
    n_jobs=12, verbose=0,
):
    """Fit one dynamic endpoint model per day or block, then aggregate.

    Full unit fits provide the stage-one coefficient estimates. ``cv_mode``
    may be ``"both"`` (training and within-unit held-out scores),
    ``"within-unit"``, or ``"none"``. Model comparison uses held-out trials
    within each unit whenever they are requested.
    """
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    if not isinstance(model_specifications, dict) or not model_specifications:
        raise ValueError("model_specifications must be a non-empty dictionary")
    allowed_forms = {"constant", "linear", "log", "saturating", "spline"}
    specifications = {}
    for name, raw in model_specifications.items():
        specification = dict(raw)
        form = str(specification.get("form", "")).strip().lower()
        if form not in allowed_forms:
            raise ValueError(
                f"Model {name!r} has unknown distance form {form!r}"
            )
        active = tuple(specification.get(
            "active_attractors", _DYNAMIC_ATTRACTORS
        ))
        unknown = set(active).difference(_DYNAMIC_ATTRACTORS)
        if not active or unknown or len(set(active)) != len(active):
            raise ValueError(
                f"Model {name!r} has invalid active_attractors {active!r}"
            )
        specifications[str(name)] = {
            "form": form, "active_attractors": active,
        }
    stage_one_unit = str(stage_one_unit).strip().lower()
    if stage_one_unit not in {"day", "block"}:
        raise ValueError("stage_one_unit must be day or block")
    cv_mode = str(cv_mode).strip().lower().replace("_", "-")
    cv_mode = {
        "within-day": "within-unit", "within-block": "within-unit",
    }.get(cv_mode, cv_mode)
    if cv_mode not in {"both", "within-unit", "none"}:
        raise ValueError("cv_mode must be both, within-unit, or none")
    if int(within_unit_folds) < 2:
        raise ValueError("within_unit_folds must be at least 2")
    if int(min_saccades_per_unit) < 10:
        raise ValueError("min_saccades_per_unit must be at least 10")
    if int(min_trials_per_unit) < 2:
        raise ValueError("min_trials_per_unit must be at least 2")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")

    events["_two_stage_unit_id"] = events["day_id"].astype(str)
    if stage_one_unit == "block":
        events["_two_stage_unit_id"] += (
            "|block=" + events["block"].astype(str)
        )
    eligible = []
    excluded_rows = []
    for unit_id, unit_events in events.groupby(
        "_two_stage_unit_id", sort=False
    ):
        unit_events = unit_events.reset_index(drop=True)
        n_trials = int(unit_events[["block", "trial"]].drop_duplicates().shape[0])
        reason = ""
        if len(unit_events) < int(min_saccades_per_unit):
            reason = "too_few_saccades"
        elif n_trials < int(min_trials_per_unit):
            reason = "too_few_trials"
        if reason:
            excluded_rows.append({
                "unit_id": unit_id,
                "day_id": str(unit_events["day_id"].iloc[0]),
                "block": (
                    unit_events["block"].iloc[0]
                    if stage_one_unit == "block" else np.nan
                ),
                "n_saccades": int(len(unit_events)),
                "n_trials": n_trials, "reason": reason,
            })
        else:
            eligible.append((unit_id, unit_events))
    if not eligible:
        raise ValueError(
            f"No {stage_one_unit}s satisfy the minimum saccade and trial requirements"
        )

    def fit_model_in_unit(unit_id, unit_events, model_name, specification):
        with threadpool_limits(limits=1):
            full_fit = _fit_dynamic_distance_form_one(
                unit_events, specification["form"], weighting=weighting,
                model_type="pooled",
                active_attractors=specification["active_attractors"],
            )
        train_squared, train_nll, train_weight = (
            _predict_dynamic_distance_form(unit_events, full_fit, weighting)
        )
        fold_rows = []
        if cv_mode in {"both", "within-unit"}:
            trial_key = (
                unit_events["block"].astype(str) + "|"
                + unit_events["trial"].astype(str)
            )
            trial_codes = pd.factorize(trial_key, sort=True)[0]
            n_folds = min(int(within_unit_folds), int(trial_codes.max() + 1))
            assignments = trial_codes % n_folds
            for fold in range(n_folds):
                test_rows = assignments == fold
                train_rows = ~test_rows
                if test_rows.sum() == 0 or train_rows.sum() < 10:
                    continue
                train = unit_events.loc[train_rows].reset_index(drop=True)
                test = unit_events.loc[test_rows].reset_index(drop=True)
                with threadpool_limits(limits=1):
                    fold_fit = _fit_dynamic_distance_form_one(
                        train, specification["form"], weighting=weighting,
                        model_type="pooled",
                        active_attractors=specification["active_attractors"],
                    )
                squared, nll, weight = _predict_dynamic_distance_form(
                    test, fold_fit, weighting
                )
                fold_rows.append({
                    "fold": int(fold + 1),
                    "n_saccades": int(len(test)),
                    "squared_error_sum": float(np.sum(squared * weight)),
                    "nll_sum": float(np.sum(nll * weight)),
                    "weight_sum": float(np.sum(weight)),
                })
        return {
            "unit_id": unit_id, "model": model_name,
            "fit": full_fit, "folds": fold_rows,
            "train_squared_error_sum": float(np.sum(
                train_squared * train_weight
            )),
            "train_nll_sum": float(np.sum(train_nll * train_weight)),
            "train_weight_sum": float(np.sum(train_weight)),
            "n_saccades": int(len(unit_events)),
            "n_trials": int(unit_events[["block", "trial"]].drop_duplicates().shape[0]),
            "day_id": str(unit_events["day_id"].iloc[0]),
            "block": (
                unit_events["block"].iloc[0]
                if stage_one_unit == "block" else np.nan
            ),
        }

    jobs = [
        (unit_id, unit_events, model_name, specification)
        for unit_id, unit_events in eligible
        for model_name, specification in specifications.items()
    ]
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    fitted = (
        [fit_model_in_unit(*job) for job in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_model_in_unit)(*job) for job in jobs)
    )

    fits, parameter_rows, score_rows, fold_rows = {}, [], [], []
    for result in fitted:
        fits.setdefault(result["model"], {})[result["unit_id"]] = result["fit"]
        common = {
            key: result[key] for key in (
                "model", "unit_id", "day_id", "block",
                "n_saccades", "n_trials",
            )
        }
        for parameter in result["fit"]["parameters"].itertuples(index=False):
            parameter_rows.append({
                **common, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "converged": bool(result["fit"]["converged"]),
            })
        folds = result["folds"]
        cv_weight = sum(row["weight_sum"] for row in folds)
        score_rows.append({
            **common,
            "train_rmse_2d_deg": float(np.sqrt(
                result["train_squared_error_sum"]
                / result["train_weight_sum"]
            )),
            "train_nll_per_saccade": float(
                result["train_nll_sum"] / result["train_weight_sum"]
            ),
            "cv_rmse_2d_deg": (
                float(np.sqrt(sum(
                    row["squared_error_sum"] for row in folds
                ) / cv_weight)) if cv_weight else np.nan
            ),
            "cv_nll_per_saccade": (
                float(sum(row["nll_sum"] for row in folds) / cv_weight)
                if cv_weight else np.nan
            ),
            "n_cv_saccades": int(sum(row["n_saccades"] for row in folds)),
        })
        fold_rows.extend({**common, **row} for row in folds)

    unit_parameters = pd.DataFrame(parameter_rows)
    summary_rows = []
    for (model_name, parameter), group in unit_parameters.groupby(
        ["model", "parameter"], sort=False
    ):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        mean = float(np.average(values, weights=weights))
        denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
        variance = (
            float(np.sum(weights * (values - mean) ** 2) / denominator)
            if denominator > 0 else np.nan
        )
        effective_n = float(weights.sum() ** 2 / np.sum(weights ** 2))
        sem = (
            float(np.sqrt(variance / effective_n))
            if np.isfinite(variance) and effective_n > 0 else np.nan
        )
        summary_rows.append({
            "model": model_name, "parameter": parameter,
            "estimate": mean, "weighted_sd_across_units": np.sqrt(variance),
            "weighted_sem_across_units": sem,
            "n_units": int(len(group)),
            "n_saccades": int(weights.sum()), "effective_n_units": effective_n,
        })
    parameter_summary = pd.DataFrame(summary_rows)
    unit_scores = pd.DataFrame(score_rows)
    score_column = (
        "cv_nll_per_saccade"
        if cv_mode in {"both", "within-unit"}
        else "train_nll_per_saccade"
    )
    comparison_rows = []
    for model_name, group in unit_scores.groupby("model", sort=False):
        valid = group.loc[np.isfinite(group[score_column])]
        comparison_rows.append({
            "model": model_name,
            "distance_form": specifications[model_name]["form"],
            "includes_center": "center" in specifications[model_name]["active_attractors"],
            "n_units": int(len(valid)),
            "n_saccades": int(valid["n_saccades"].sum()),
            "weighted_nll_per_saccade": float(np.average(
                valid[score_column], weights=valid["n_saccades"]
            )),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "weighted_nll_per_saccade"
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    return {
        "schema": "two-stage-dynamic-attractor-v1",
        "events": events.drop(columns="_two_stage_unit_id"),
        "fits": fits, "unit_parameters": unit_parameters,
        "parameter_summary": parameter_summary,
        "unit_scores": unit_scores, "fold_scores": pd.DataFrame(fold_rows),
        "comparison": comparison, "excluded_units": pd.DataFrame(excluded_rows),
        "config": {
            "model_type": "two-stage", "effect_group": stage_one_unit,
            "stage_one_unit": stage_one_unit,
            "stage_two_weighting": "n_saccades", "weighting": weighting,
            "cv_mode": cv_mode, "within_unit_folds": int(within_unit_folds),
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
            "model_specifications": specifications, "n_jobs": int(n_jobs),
            "parallel_axis": f"{stage_one_unit}_by_model",
        },
    }


def fit_two_stage_block_dynamic_attractor_models(
    events, *, model_specifications, weighting="saccade", cv_mode="both",
    within_block_folds=5, min_saccades_per_block=30,
    min_trials_per_block=3, n_jobs=12, verbose=0,
):
    """Backward-compatible block-unit two-stage dynamic model."""
    return fit_two_stage_dynamic_attractor_models(
        events, model_specifications=model_specifications,
        weighting=weighting, cv_mode=cv_mode, stage_one_unit="block",
        within_unit_folds=within_block_folds,
        min_saccades_per_unit=min_saccades_per_block,
        min_trials_per_unit=min_trials_per_block,
        n_jobs=n_jobs, verbose=verbose,
    )


def fit_two_stage_day_dynamic_attractor_models(
    events, *, model_specifications, weighting="saccade", cv_mode="both",
    within_day_folds=5, min_saccades_per_day=100,
    min_trials_per_day=10, n_jobs=12, verbose=0,
):
    """Fit one model per day and aggregate day coefficients by sample size."""
    return fit_two_stage_dynamic_attractor_models(
        events, model_specifications=model_specifications,
        weighting=weighting, cv_mode=cv_mode, stage_one_unit="day",
        within_unit_folds=within_day_folds,
        min_saccades_per_unit=min_saccades_per_day,
        min_trials_per_unit=min_trials_per_day,
        n_jobs=n_jobs, verbose=verbose,
    )


def fit_two_stage_dynamic_gain_models(
    events, *, model_specifications, weighting="saccade",
    stage_one_unit="day", within_unit_folds=5,
    min_saccades_per_unit=100, min_trials_per_unit=10,
    gain_bounds=(0.1, 2.5), n_jobs=12, verbose=0,
    existing_result=None,
):
    """Fit and compare constant/linear movement-gain models by day or block.

    Every candidate has an explicit movement gain and no stay attractor. Model
    specifications choose the distance form, active external attractors,
    whether coherence moderates their logits, and ``error_model`` (``gaussian``
    or ``gaussian_mixture``). Distance and coherence centering are shared
    across stage-one units so their coefficients can be aggregated.

    When ``existing_result`` is supplied, candidates already present there are
    reused and only missing specifications are fitted. The returned object
    contains the union, which makes notebook fitting safely resumable.
    """
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    if not isinstance(model_specifications, dict) or not model_specifications:
        raise ValueError("model_specifications must be a non-empty dictionary")
    specifications = {}
    for name, raw in model_specifications.items():
        raw = dict(raw)
        form = str(raw.get("form", "")).strip().lower()
        active = tuple(raw.get("active_attractors", _DYNAMIC_ATTRACTORS))
        coherence = bool(raw.get("coherence_moderation", False))
        error_model = str(raw.get("error_model", "gaussian")).strip().lower()
        unknown = set(active).difference(_DYNAMIC_ATTRACTORS)
        if form not in {"constant", "linear"}:
            raise ValueError(
                f"Gain model {name!r} must use constant or linear distance"
            )
        if error_model not in {"gaussian", "gaussian_mixture"}:
            raise ValueError(
                f"Gain model {name!r} error_model must be gaussian or "
                "gaussian_mixture"
            )
        if (
            len(active) < 2 or len(set(active)) != len(active) or unknown
            or active[0] != "tracked"
        ):
            raise ValueError(
                f"Gain model {name!r} must have tracked first, followed by "
                "at least one unique known attractor"
            )
        specifications[str(name)] = {
            "form": form, "active_attractors": active,
            "coherence_moderation": coherence,
            "error_model": error_model,
            "tail_probability_bounds": tuple(raw.get(
                "tail_probability_bounds", (0.005, 0.40)
            )),
            "sigma_ratio_bounds": tuple(raw.get(
                "sigma_ratio_bounds", (1.05, 30.0)
            )),
            "endpoint_model": "gain",
        }
    stage_one_unit = str(stage_one_unit).strip().lower()
    if stage_one_unit not in {"day", "block"}:
        raise ValueError("stage_one_unit must be day or block")
    if int(within_unit_folds) < 2:
        raise ValueError("within_unit_folds must be at least 2")
    if int(min_saccades_per_unit) < 10:
        raise ValueError("min_saccades_per_unit must be at least 10")
    if int(min_trials_per_unit) < 2:
        raise ValueError("min_trials_per_unit must be at least 2")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")

    if existing_result is not None:
        if existing_result.get("schema") != "two-stage-dynamic-gain-v1":
            raise ValueError("existing_result is not a two-stage gain fit")
        old_config = existing_result.get("config", {})
        if str(old_config.get("stage_one_unit", stage_one_unit)) != stage_one_unit:
            raise ValueError("existing_result uses a different stage_one_unit")
        existing_names = set(existing_result.get("fits", {}))
        missing = {
            name: model_specifications[name]
            for name in specifications if name not in existing_names
        }
        if not missing:
            return existing_result
        addition = fit_two_stage_dynamic_gain_models(
            events, model_specifications=missing, weighting=weighting,
            stage_one_unit=stage_one_unit,
            within_unit_folds=within_unit_folds,
            min_saccades_per_unit=min_saccades_per_unit,
            min_trials_per_unit=min_trials_per_unit,
            gain_bounds=gain_bounds, n_jobs=n_jobs, verbose=verbose,
        )
        merged = dict(existing_result)
        for key in ("fits", "unit_fits"):
            merged[key] = {
                **existing_result.get(key, {}), **addition.get(key, {})
            }
        for key in (
            "unit_parameters", "parameter_summary", "unit_scores",
            "daily_cv", "fold_scores",
        ):
            frames = [
                frame for frame in (
                    existing_result.get(key), addition.get(key)
                ) if isinstance(frame, pd.DataFrame) and not frame.empty
            ]
            merged[key] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        comparison = pd.concat([
            existing_result.get("comparison", pd.DataFrame()),
            addition.get("comparison", pd.DataFrame()),
        ], ignore_index=True)
        comparison = comparison.drop_duplicates("model", keep="last").sort_values(
            "weighted_nll_per_saccade"
        ).reset_index(drop=True)
        if "error_model" not in comparison:
            comparison["error_model"] = np.nan
        model_error_models = {
            name: specification["error_model"]
            for name, specification in specifications.items()
        }
        comparison["error_model"] = comparison["model"].map(
            model_error_models
        ).fillna(comparison["error_model"])
        comparison["rank"] = np.arange(1, len(comparison) + 1)
        columns = ["rank"] + [
            column for column in comparison.columns if column != "rank"
        ]
        merged["comparison"] = comparison[columns]
        merged["config"] = dict(old_config)
        merged["config"]["model_specifications"] = {
            **old_config.get("model_specifications", {}), **specifications
        }
        merged["config"]["n_jobs"] = int(n_jobs)
        return merged

    events["_two_stage_unit_id"] = events["day_id"].astype(str)
    if stage_one_unit == "block":
        events["_two_stage_unit_id"] += (
            "|block=" + events["block"].astype(str)
        )
    eligible, excluded_rows = [], []
    for unit_id, frame in events.groupby("_two_stage_unit_id", sort=False):
        frame = frame.reset_index(drop=True)
        n_trials = int(frame[["block", "trial"]].drop_duplicates().shape[0])
        reason = ""
        if len(frame) < int(min_saccades_per_unit):
            reason = "too_few_saccades"
        elif n_trials < int(min_trials_per_unit):
            reason = "too_few_trials"
        if reason:
            excluded_rows.append({
                "unit_id": str(unit_id),
                "day_id": str(frame["day_id"].iloc[0]),
                "block": (
                    frame["block"].iloc[0]
                    if stage_one_unit == "block" else np.nan
                ),
                "n_saccades": int(len(frame)), "n_trials": n_trials,
                "reason": reason,
            })
        else:
            eligible.append((str(unit_id), frame))
    if len(eligible) < 2:
        raise ValueError(
            f"Two-stage fitting requires at least two eligible {stage_one_unit}s"
        )
    eligible_events = pd.concat(
        [frame for _, frame in eligible], ignore_index=True
    )
    global_weight = _dynamic_sample_weights(eligible_events, weighting)
    shared_design = {}
    for model_name, specification in specifications.items():
        active = specification["active_attractors"]
        distances = eligible_events[[
            f"dynamic_distance_{name}_deg" for name in active
        ]].to_numpy(float)
        _, basis_info = _dynamic_distance_basis(
            distances, global_weight, specification["form"]
        )
        coherence_info = None
        if specification["coherence_moderation"]:
            coherence = eligible_events["targetVisibility"].to_numpy(float)
            center = float(np.average(coherence, weights=global_weight))
            scale = float(np.sqrt(np.average(
                (coherence - center) ** 2, weights=global_weight
            )))
            if not np.isfinite(scale) or scale <= 1e-8:
                raise ValueError(
                    "Coherence moderation requires variation in targetVisibility"
                )
            coherence_info = {
                "column": "targetVisibility", "center": center,
                "scale": scale,
            }
        shared_design[model_name] = (basis_info, coherence_info)

    def fit_model(frame, model_name):
        specification = specifications[model_name]
        basis_info, coherence_info = shared_design[model_name]
        gaussian_fit = _fit_dynamic_linear_gain_one(
            frame, weighting=weighting, basis_info=basis_info,
            gain_bounds=gain_bounds,
            active_attractors=specification["active_attractors"],
            coherence_moderation=specification["coherence_moderation"],
            coherence_info=coherence_info, form=specification["form"],
        )
        if specification["error_model"] == "gaussian":
            return gaussian_fit
        return _fit_dynamic_linear_gain_gaussian_mixture_one(
            frame, gaussian_fit, weighting=weighting,
            tail_probability_bounds=specification[
                "tail_probability_bounds"
            ],
            sigma_ratio_bounds=specification["sigma_ratio_bounds"],
        )

    def predict_model(frame, fit):
        if fit.get("error_model") == "gaussian_mixture":
            squared, nll, sample_weight, _ = (
                _predict_dynamic_gain_gaussian_mixture(
                    frame, fit, weighting
                )
            )
            return squared, nll, sample_weight
        return _predict_dynamic_linear_gain(frame, fit, weighting)

    def fit_unit(unit_id, frame, model_name):
        with threadpool_limits(limits=1):
            full_fit = fit_model(frame, model_name)
        train_squared, train_nll, train_weight = predict_model(frame, full_fit)
        trial_key = frame["block"].astype(str) + "|" + frame["trial"].astype(str)
        trial_codes = pd.factorize(trial_key, sort=True)[0]
        n_folds = min(int(within_unit_folds), int(trial_codes.max() + 1))
        assignments = trial_codes % n_folds
        fold_rows = []
        for fold in range(n_folds):
            test_rows = assignments == fold
            train_rows = ~test_rows
            if not test_rows.any() or train_rows.sum() < 10:
                continue
            train = frame.loc[train_rows].reset_index(drop=True)
            test = frame.loc[test_rows].reset_index(drop=True)
            with threadpool_limits(limits=1):
                fold_fit = fit_model(train, model_name)
            squared, nll, fold_weight = predict_model(test, fold_fit)
            fold_rows.append({
                "fold": int(fold + 1), "n_saccades": int(len(test)),
                "squared_error_sum": float(np.sum(squared * fold_weight)),
                "nll_sum": float(np.sum(nll * fold_weight)),
                "weight_sum": float(np.sum(fold_weight)),
            })
        return {
            "unit_id": unit_id, "model": model_name, "fit": full_fit,
            "n_saccades": int(len(frame)),
            "n_trials": int(frame[["block", "trial"]].drop_duplicates().shape[0]),
            "day_id": str(frame["day_id"].iloc[0]),
            "block": (
                frame["block"].iloc[0]
                if stage_one_unit == "block" else np.nan
            ),
            "train_squared_error_sum": float(np.sum(
                train_squared * train_weight
            )),
            "train_nll_sum": float(np.sum(train_nll * train_weight)),
            "train_weight_sum": float(np.sum(train_weight)),
            "folds": fold_rows,
        }

    jobs = [
        (unit_id, frame, model_name)
        for unit_id, frame in eligible for model_name in specifications
    ]
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    fitted_units = (
        [fit_unit(*job) for job in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_unit)(*job) for job in jobs)
    )

    unit_fits = {name: {} for name in specifications}
    parameter_rows, score_rows, fold_score_rows = [], [], []
    for result in fitted_units:
        fit = result["fit"]
        unit_fits[result["model"]][result["unit_id"]] = fit
        common = {
            key: result[key] for key in (
                "model", "unit_id", "day_id", "block", "n_saccades",
                "n_trials",
            )
        }
        for parameter in fit["parameters"].itertuples(index=False):
            parameter_rows.append({
                **common, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "converged": bool(fit["converged"]),
            })
        parameter_rows.append({
            **common, "parameter": "gain", "estimate": float(fit["gain"]),
            "converged": bool(fit["converged"]),
        })
        folds = result["folds"]
        cv_weight = sum(row["weight_sum"] for row in folds)
        score_rows.append({
            **common,
            "train_rmse_2d_deg": float(np.sqrt(
                result["train_squared_error_sum"]
                / result["train_weight_sum"]
            )),
            "train_nll_per_saccade": float(
                result["train_nll_sum"] / result["train_weight_sum"]
            ),
            "cv_rmse_2d_deg": (
                float(np.sqrt(sum(
                    row["squared_error_sum"] for row in folds
                ) / cv_weight)) if cv_weight else np.nan
            ),
            "cv_nll_per_saccade": (
                float(sum(row["nll_sum"] for row in folds) / cv_weight)
                if cv_weight else np.nan
            ),
            "n_cv_saccades": int(sum(row["n_saccades"] for row in folds)),
            "converged": bool(fit["converged"]),
        })
        fold_score_rows.extend({**common, **row} for row in folds)
    unit_parameters = pd.DataFrame(parameter_rows)
    unit_scores = pd.DataFrame(score_rows)

    summary_rows = []
    for (model_name, parameter), group in unit_parameters.groupby(
        ["model", "parameter"], sort=False
    ):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        mean = float(np.average(values, weights=weights))
        denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
        variance = (
            float(np.sum(weights * (values - mean) ** 2) / denominator)
            if denominator > 0 else np.nan
        )
        effective_n = float(weights.sum() ** 2 / np.sum(weights ** 2))
        summary_rows.append({
            "model": model_name, "parameter": parameter, "estimate": mean,
            "weighted_sd_across_units": float(np.sqrt(variance)),
            "weighted_sem_across_units": (
                float(np.sqrt(variance / effective_n))
                if np.isfinite(variance) and effective_n > 0 else np.nan
            ),
            "n_units": int(len(group)), "n_saccades": int(weights.sum()),
            "effective_n_units": effective_n,
        })
    parameter_summary = pd.DataFrame(summary_rows)

    aggregate_fits = {}
    for model_name, specification in specifications.items():
        first_fit = next(iter(unit_fits[model_name].values()))
        model_summary = parameter_summary.loc[
            lambda frame: frame["model"].eq(model_name)
        ].set_index("parameter")
        core_names = first_fit["parameters"]["parameter"].tolist()
        core_values = model_summary.reindex(core_names)["estimate"].to_numpy(float)
        aggregate = dict(first_fit)
        aggregate["parameters"] = pd.DataFrame({
            "parameter": core_names, "estimate": core_values,
        })
        aggregate["parameter_lookup"] = dict(zip(core_names, core_values))
        aggregate["gain"] = float(np.exp(
            aggregate["parameter_lookup"]["log_gain"]
        ))
        aggregate["parameter_lookup"]["gain"] = aggregate["gain"]
        alpha = np.r_[0.0, [
            aggregate["parameter_lookup"][f"alpha_{name}"]
            for name in specification["active_attractors"][1:]
        ]]
        probabilities = np.exp(alpha - np.max(alpha))
        probabilities /= probabilities.sum()
        aggregate["typical_weights"] = pd.DataFrame({
            "attractor": specification["active_attractors"],
            "weight": probabilities,
        })
        model_results = [
            result for result in fitted_units
            if result["model"] == model_name
        ]
        result_weights = np.asarray([
            result["n_saccades"] for result in model_results
        ], float)
        if specification["error_model"] == "gaussian_mixture":
            log_sigma_core = aggregate["parameter_lookup"]["log_sigma_core"]
            log_sigma_ratio = aggregate["parameter_lookup"]["log_sigma_ratio"]
            logit_tail = aggregate["parameter_lookup"][
                "logit_tail_probability"
            ]
            aggregate["sigma_core_deg"] = float(np.exp(log_sigma_core))
            aggregate["sigma_tail_deg"] = float(np.exp(
                log_sigma_core + log_sigma_ratio
            ))
            aggregate["tail_probability"] = float(
                1.0 / (1.0 + np.exp(-logit_tail))
            )
            aggregate["sigma_deg"] = float(np.sqrt(
                (1.0 - aggregate["tail_probability"])
                * aggregate["sigma_core_deg"] ** 2
                + aggregate["tail_probability"]
                * aggregate["sigma_tail_deg"] ** 2
            ))
        else:
            aggregate["sigma_deg"] = float(np.sqrt(np.average([
                result["fit"]["sigma_deg"] ** 2 for result in model_results
            ], weights=result_weights)))
        aggregate["converged"] = bool(all(
            result["fit"]["converged"] for result in model_results
        ))
        aggregate["coefficient_source"] = (
            f"sample-weighted {stage_one_unit}-level estimates"
        )
        aggregate_fits[model_name] = aggregate

    comparison_rows = []
    for model_name, specification in specifications.items():
        scores = unit_scores.loc[lambda frame: frame["model"].eq(model_name)]
        valid = scores.loc[np.isfinite(scores["cv_nll_per_saccade"])]
        comparison_rows.append({
            "model": model_name, "distance_form": specification["form"],
            "error_model": specification["error_model"],
            "includes_reward": "reward" in specification["active_attractors"],
            "includes_center": "center" in specification["active_attractors"],
            "n_parameters": aggregate_fits[model_name]["n_parameters"],
            "n_units": int(len(valid)),
            "n_saccades": int(valid["n_saccades"].sum()),
            "weighted_nll_per_saccade": float(np.average(
                valid["cv_nll_per_saccade"], weights=valid["n_saccades"]
            )),
            "weighted_rmse_2d_deg": float(np.sqrt(np.average(
                valid["cv_rmse_2d_deg"] ** 2, weights=valid["n_saccades"]
            ))),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "weighted_nll_per_saccade"
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    return {
        "schema": "two-stage-dynamic-gain-v1",
        "events": eligible_events.drop(columns="_two_stage_unit_id"),
        "fits": aggregate_fits, "unit_fits": unit_fits,
        "unit_parameters": unit_parameters,
        "parameter_summary": parameter_summary,
        "unit_scores": unit_scores, "daily_cv": unit_scores,
        "fold_scores": pd.DataFrame(fold_score_rows),
        "comparison": comparison,
        "excluded_units": pd.DataFrame(excluded_rows),
        "config": {
            "model_type": "two-stage-gain", "stage_one_unit": stage_one_unit,
            "effect_group": stage_one_unit, "stage_two_weighting": "n_saccades",
            "weighting": weighting, "gain_bounds": tuple(gain_bounds),
            "within_unit_folds": int(within_unit_folds),
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
            "model_specifications": specifications, "n_jobs": int(n_jobs),
            "parallel_axis": f"{stage_one_unit}_by_model",
        },
    }


def fit_two_stage_dynamic_gain_student_t(
    gaussian_fitted, *, model_name="constant_full", n_jobs=12, verbose=0,
    df_bounds=(2.05, 200.0), truncation_minimum_radius_deg=None,
):
    """Refit saved day/block gain means under a bivariate Student-t error.

    Set ``truncation_minimum_radius_deg`` (for example, 16) for a proper
    radially truncated Student-t.  Each stage-one unit uses the larger of
    this minimum and its largest endpoint residual under the reference
    Gaussian mean, ensuring that all empirical observations remain in the
    truncated likelihood's support.
    """
    if gaussian_fitted.get("schema") != "two-stage-dynamic-gain-v1":
        raise ValueError("Expected a two-stage dynamic gain reference fit")
    if model_name not in gaussian_fitted.get("unit_fits", {}):
        raise KeyError(f"Unknown reference model {model_name!r}")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    if truncation_minimum_radius_deg is not None:
        truncation_minimum_radius_deg = float(truncation_minimum_radius_deg)
        if (
            not np.isfinite(truncation_minimum_radius_deg)
            or truncation_minimum_radius_deg <= 0
        ):
            raise ValueError(
                "truncation_minimum_radius_deg must be finite and positive"
            )
    events = _add_dynamic_geometry(
        gaussian_fitted["events"]
    ).reset_index(drop=True)
    config = gaussian_fitted.get("config", {})
    stage_one_unit = config.get("stage_one_unit", "day")
    weighting = config.get("weighting", "saccade")
    unit_id = events["day_id"].astype(str)
    if stage_one_unit == "block":
        unit_id += "|block=" + events["block"].astype(str)
    events["_student_t_unit_id"] = unit_id
    reference_units = gaussian_fitted["unit_fits"][model_name]

    def fit_unit(current_id, gaussian_fit):
        frame = events.loc[
            events["_student_t_unit_id"].eq(str(current_id))
        ].drop(columns="_student_t_unit_id").reset_index(drop=True)
        if frame.empty:
            raise KeyError(f"No events matched stage-one unit {current_id!r}")
        truncation_radius = None
        if truncation_minimum_radius_deg is not None:
            reference_prediction, _ = _predict_dynamic_endpoint_mean(
                frame, gaussian_fit, "gaussian_gain"
            )
            endpoint = frame[["end_x", "end_y"]].to_numpy(float)
            empirical_maximum = float(np.max(np.linalg.norm(
                endpoint - reference_prediction, axis=1
            )))
            truncation_radius = max(
                truncation_minimum_radius_deg,
                np.nextafter(empirical_maximum, np.inf),
            )
        with threadpool_limits(limits=1):
            student_fit = _fit_dynamic_linear_gain_student_t_one(
                frame, gaussian_fit, weighting=weighting,
                df_bounds=df_bounds,
                truncation_radius_deg=truncation_radius,
            )
        student_squared, student_nll, sample_weight, _ = (
            _predict_dynamic_gain_student_t(frame, student_fit, weighting)
        )
        gaussian_squared, gaussian_nll, gaussian_weight = (
            _predict_dynamic_linear_gain(frame, gaussian_fit, weighting)
        )
        if not np.allclose(sample_weight, gaussian_weight):
            raise RuntimeError("Gaussian and Student-t weights differ")
        weight_sum = float(sample_weight.sum())
        return {
            "unit_id": str(current_id), "fit": student_fit,
            "n_saccades": int(len(frame)), "weight_sum": weight_sum,
            "gaussian_nll_per_saccade": float(np.sum(
                gaussian_nll * sample_weight
            ) / weight_sum),
            "student_t_nll_per_saccade": float(np.sum(
                student_nll * sample_weight
            ) / weight_sum),
            "gaussian_rmse_2d_deg": float(np.sqrt(np.sum(
                gaussian_squared * sample_weight
            ) / weight_sum)),
            "student_t_rmse_2d_deg": float(np.sqrt(np.sum(
                student_squared * sample_weight
            ) / weight_sum)),
        }

    jobs = list(reference_units.items())
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    fitted_units = (
        [fit_unit(*job) for job in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_unit)(*job) for job in jobs)
    )
    student_name = (
        f"{model_name}_truncated_student_t"
        if truncation_minimum_radius_deg is not None
        else f"{model_name}_student_t"
    )
    unit_fits = {
        result["unit_id"]: result["fit"] for result in fitted_units
    }
    score_rows = []
    parameter_rows = []
    for result in fitted_units:
        fit = result["fit"]
        gaussian_fit = reference_units[result["unit_id"]]
        n = result["n_saccades"]
        gaussian_k = int(gaussian_fit["n_parameters"]) + 1
        student_k = int(fit["n_parameters"])
        score_rows.append({
            key: result[key] for key in (
                "unit_id", "n_saccades", "gaussian_nll_per_saccade",
                "student_t_nll_per_saccade", "gaussian_rmse_2d_deg",
                "student_t_rmse_2d_deg",
            )
        } | {
            "delta_nll_student_t_minus_gaussian": (
                result["student_t_nll_per_saccade"]
                - result["gaussian_nll_per_saccade"]
            ),
            "gaussian_aic": 2 * gaussian_k + 2 * n * result[
                "gaussian_nll_per_saccade"
            ],
            "student_t_aic": 2 * student_k + 2 * n * result[
                "student_t_nll_per_saccade"
            ],
            "student_t_df": float(fit["student_t_df"]),
            "student_t_sigma_deg": float(fit["sigma_deg"]),
            "truncation_radius_deg": fit.get("truncation_radius_deg"),
            "gaussian_sigma_deg": float(gaussian_fit["sigma_deg"]),
            "converged": bool(fit["converged"]),
        })
        for parameter in fit["parameters"].itertuples(index=False):
            parameter_rows.append({
                "model": student_name, "unit_id": result["unit_id"],
                "n_saccades": n, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
            })
    unit_scores = pd.DataFrame(score_rows)
    unit_parameters = pd.DataFrame(parameter_rows)
    weights = unit_scores["n_saccades"].to_numpy(float)
    summary = pd.DataFrame([{
        "model": student_name,
        "n_units": int(len(unit_scores)),
        "n_saccades": int(unit_scores["n_saccades"].sum()),
        "gaussian_nll_per_saccade": float(np.average(
            unit_scores["gaussian_nll_per_saccade"], weights=weights
        )),
        "student_t_nll_per_saccade": float(np.average(
            unit_scores["student_t_nll_per_saccade"], weights=weights
        )),
        "delta_nll_student_t_minus_gaussian": float(np.average(
            unit_scores["delta_nll_student_t_minus_gaussian"], weights=weights
        )),
        "gaussian_rmse_2d_deg": float(np.sqrt(np.average(
            unit_scores["gaussian_rmse_2d_deg"] ** 2, weights=weights
        ))),
        "student_t_rmse_2d_deg": float(np.sqrt(np.average(
            unit_scores["student_t_rmse_2d_deg"] ** 2, weights=weights
        ))),
        "weighted_student_t_df": float(np.average(
            unit_scores["student_t_df"], weights=weights
        )),
        "all_converged": bool(unit_scores["converged"].all()),
    }])
    return {
        "schema": (
            "two-stage-dynamic-gain-truncated-student-t-v1"
            if truncation_minimum_radius_deg is not None
            else "two-stage-dynamic-gain-student-t-v1"
        ),
        "events": events.drop(columns="_student_t_unit_id"),
        "reference_model_name": model_name,
        "model_name": student_name,
        "unit_fits": {student_name: unit_fits},
        "unit_parameters": unit_parameters,
        "unit_scores": unit_scores,
        "summary": summary,
        "config": {
            "stage_one_unit": stage_one_unit, "weighting": weighting,
            "df_bounds": tuple(df_bounds), "n_jobs": int(n_jobs),
            "error_model": (
                "radially_truncated_isotropic_bivariate_student_t"
                if truncation_minimum_radius_deg is not None
                else "isotropic_bivariate_student_t"
            ),
            "truncation_minimum_radius_deg": (
                truncation_minimum_radius_deg
            ),
            "truncation_rule": (
                "max(minimum_radius, stage-one empirical residual maximum)"
                if truncation_minimum_radius_deg is not None else None
            ),
            "reference_schema": gaussian_fitted.get("schema"),
        },
    }


def dynamic_gain_error_refit_parameter_view(fitted):
    """Adapt a two-stage error-model refit for gain-parameter plotting.

    The returned object contains the same fitted day/block means; it only
    supplies the weighted stage-two summaries expected by
    :func:`plot_dynamic_gain_parameters`.
    """
    if fitted.get("schema") not in {
        "two-stage-dynamic-gain-student-t-v1",
        "two-stage-dynamic-gain-truncated-student-t-v1",
        "two-stage-dynamic-gain-gaussian-mixture-v1",
    }:
        raise ValueError("Expected a two-stage gain error-model refit")
    model_name = fitted["model_name"]
    unit_fits = fitted["unit_fits"][model_name]
    scores = fitted["unit_scores"].set_index("unit_id")
    parameter_rows = []
    for unit_id, unit_fit in unit_fits.items():
        n_saccades = int(scores.loc[str(unit_id), "n_saccades"])
        for parameter in unit_fit["parameters"].itertuples(index=False):
            parameter_rows.append({
                "model": model_name, "unit_id": str(unit_id),
                "n_saccades": n_saccades,
                "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "converged": bool(unit_fit["converged"]),
            })
        parameter_rows.append({
            "model": model_name, "unit_id": str(unit_id),
            "n_saccades": n_saccades, "parameter": "gain",
            "estimate": float(unit_fit["gain"]),
            "converged": bool(unit_fit["converged"]),
        })
    unit_parameters = pd.DataFrame(parameter_rows)
    summary_rows = []
    for parameter, group in unit_parameters.groupby("parameter", sort=False):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        mean = float(np.average(values, weights=weights))
        denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
        variance = (
            float(np.sum(weights * (values - mean) ** 2) / denominator)
            if denominator > 0 else np.nan
        )
        effective_n = float(weights.sum() ** 2 / np.sum(weights ** 2))
        summary_rows.append({
            "model": model_name, "parameter": parameter,
            "estimate": mean,
            "weighted_sd_across_units": float(np.sqrt(variance)),
            "weighted_sem_across_units": (
                float(np.sqrt(variance / effective_n))
                if np.isfinite(variance) and effective_n > 0 else np.nan
            ),
            "n_units": int(len(group)), "n_saccades": int(weights.sum()),
            "effective_n_units": effective_n,
        })
    parameter_summary = pd.DataFrame(summary_rows)
    first_fit = next(iter(unit_fits.values()))
    aggregate = dict(first_fit)
    core_names = first_fit["parameters"]["parameter"].tolist()
    summary_lookup = parameter_summary.set_index("parameter")["estimate"]
    core_values = summary_lookup.reindex(core_names).to_numpy(float)
    aggregate["parameters"] = pd.DataFrame({
        "parameter": core_names, "estimate": core_values,
    })
    aggregate["parameter_lookup"] = dict(zip(core_names, core_values))
    aggregate["gain"] = float(np.exp(
        aggregate["parameter_lookup"]["log_gain"]
    ))
    aggregate["parameter_lookup"]["gain"] = aggregate["gain"]
    active = tuple(first_fit["active_attractors"])
    alpha = np.asarray([
        0.0 if name == first_fit["reference_attractor"]
        else aggregate["parameter_lookup"][f"alpha_{name}"]
        for name in active
    ])
    probabilities = np.exp(alpha - alpha.max())
    aggregate["typical_weights"] = pd.DataFrame({
        "attractor": active, "weight": probabilities / probabilities.sum(),
    })
    specification = {
        "form": first_fit.get("form", "linear"),
        "active_attractors": active,
        "coherence_moderation": bool(first_fit.get(
            "coherence_moderation", False
        )),
        "error_model": first_fit.get("error_model", "gaussian"),
    }
    plot_scores = fitted["unit_scores"].copy()
    plot_scores["model"] = model_name
    return {
        "schema": "two-stage-dynamic-gain-v1",
        "events": fitted["events"],
        "fits": {model_name: aggregate},
        "unit_fits": {model_name: unit_fits},
        "unit_parameters": unit_parameters,
        "parameter_summary": parameter_summary,
        "unit_scores": plot_scores,
        "config": {
            **fitted.get("config", {}),
            "model_type": "two-stage-gain",
            "within_unit_folds": int(
                fitted.get("config", {}).get("within_unit_folds", 2)
            ),
            "gain_bounds": tuple(first_fit.get("gain_bounds", (0.1, 2.5))),
            "model_specifications": {model_name: specification},
        },
    }


def dynamic_gain_student_t_parameter_view(fitted):
    """Backward-compatible Student-t parameter-view alias."""
    if fitted.get("schema") not in {
        "two-stage-dynamic-gain-student-t-v1",
        "two-stage-dynamic-gain-truncated-student-t-v1",
    }:
        raise ValueError("Expected a two-stage Student-t gain fit")
    return dynamic_gain_error_refit_parameter_view(fitted)


def fit_two_stage_dynamic_gain_gaussian_mixture(
    gaussian_fitted, *, model_name="constant_full", n_jobs=12, verbose=0,
    tail_probability_bounds=(0.005, 0.40), sigma_ratio_bounds=(1.05, 30.0),
):
    """Refit saved day/block gain means under a two-Gaussian error mixture."""
    if gaussian_fitted.get("schema") != "two-stage-dynamic-gain-v1":
        raise ValueError("Expected a two-stage dynamic gain reference fit")
    if model_name not in gaussian_fitted.get("unit_fits", {}):
        raise KeyError(f"Unknown reference model {model_name!r}")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    events = _add_dynamic_geometry(
        gaussian_fitted["events"]
    ).reset_index(drop=True)
    config = gaussian_fitted.get("config", {})
    stage_one_unit = config.get("stage_one_unit", "day")
    weighting = config.get("weighting", "saccade")
    unit_id = events["day_id"].astype(str)
    if stage_one_unit == "block":
        unit_id += "|block=" + events["block"].astype(str)
    events["_mixture_unit_id"] = unit_id
    reference_units = gaussian_fitted["unit_fits"][model_name]

    def fit_unit(current_id, gaussian_fit):
        frame = events.loc[
            events["_mixture_unit_id"].eq(str(current_id))
        ].drop(columns="_mixture_unit_id").reset_index(drop=True)
        if frame.empty:
            raise KeyError(f"No events matched stage-one unit {current_id!r}")
        with threadpool_limits(limits=1):
            mixture_fit = _fit_dynamic_linear_gain_gaussian_mixture_one(
                frame, gaussian_fit, weighting=weighting,
                tail_probability_bounds=tail_probability_bounds,
                sigma_ratio_bounds=sigma_ratio_bounds,
            )
        mixture_squared, mixture_nll, sample_weight, _ = (
            _predict_dynamic_gain_gaussian_mixture(
                frame, mixture_fit, weighting
            )
        )
        gaussian_squared, gaussian_nll, gaussian_weight = (
            _predict_dynamic_linear_gain(frame, gaussian_fit, weighting)
        )
        if not np.allclose(sample_weight, gaussian_weight):
            raise RuntimeError("Gaussian and mixture weights differ")
        weight_sum = float(sample_weight.sum())
        return {
            "unit_id": str(current_id), "fit": mixture_fit,
            "n_saccades": int(len(frame)), "weight_sum": weight_sum,
            "gaussian_nll_per_saccade": float(np.sum(
                gaussian_nll * sample_weight
            ) / weight_sum),
            "mixture_nll_per_saccade": float(np.sum(
                mixture_nll * sample_weight
            ) / weight_sum),
            "gaussian_rmse_2d_deg": float(np.sqrt(np.sum(
                gaussian_squared * sample_weight
            ) / weight_sum)),
            "mixture_rmse_2d_deg": float(np.sqrt(np.sum(
                mixture_squared * sample_weight
            ) / weight_sum)),
        }

    jobs = list(reference_units.items())
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    fitted_units = (
        [fit_unit(*job) for job in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_unit)(*job) for job in jobs)
    )
    mixture_name = f"{model_name}_gaussian_mixture"
    unit_fits = {
        result["unit_id"]: result["fit"] for result in fitted_units
    }
    score_rows = []
    parameter_rows = []
    for result in fitted_units:
        fit = result["fit"]
        gaussian_fit = reference_units[result["unit_id"]]
        n = result["n_saccades"]
        gaussian_k = int(gaussian_fit["n_parameters"]) + 1
        mixture_k = int(fit["n_parameters"])
        score_rows.append({
            "unit_id": result["unit_id"], "n_saccades": n,
            "gaussian_nll_per_saccade": result[
                "gaussian_nll_per_saccade"
            ],
            "mixture_nll_per_saccade": result["mixture_nll_per_saccade"],
            "delta_nll_mixture_minus_gaussian": (
                result["mixture_nll_per_saccade"]
                - result["gaussian_nll_per_saccade"]
            ),
            "gaussian_rmse_2d_deg": result["gaussian_rmse_2d_deg"],
            "mixture_rmse_2d_deg": result["mixture_rmse_2d_deg"],
            "gaussian_aic": 2 * gaussian_k + 2 * n * result[
                "gaussian_nll_per_saccade"
            ],
            "mixture_aic": 2 * mixture_k + 2 * n * result[
                "mixture_nll_per_saccade"
            ],
            "delta_aic_mixture_minus_gaussian": (
                2 * mixture_k + 2 * n * result["mixture_nll_per_saccade"]
                - 2 * gaussian_k - 2 * n * result[
                    "gaussian_nll_per_saccade"
                ]
            ),
            "sigma_core_deg": float(fit["sigma_core_deg"]),
            "sigma_tail_deg": float(fit["sigma_tail_deg"]),
            "tail_probability": float(fit["tail_probability"]),
            "gaussian_sigma_deg": float(gaussian_fit["sigma_deg"]),
            "converged": bool(fit["converged"]),
        })
        for parameter in fit["parameters"].itertuples(index=False):
            parameter_rows.append({
                "model": mixture_name, "unit_id": result["unit_id"],
                "n_saccades": n, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
            })
    unit_scores = pd.DataFrame(score_rows)
    unit_parameters = pd.DataFrame(parameter_rows)
    weights = unit_scores["n_saccades"].to_numpy(float)
    summary = pd.DataFrame([{
        "model": mixture_name,
        "n_units": int(len(unit_scores)),
        "n_saccades": int(unit_scores["n_saccades"].sum()),
        "gaussian_nll_per_saccade": float(np.average(
            unit_scores["gaussian_nll_per_saccade"], weights=weights
        )),
        "mixture_nll_per_saccade": float(np.average(
            unit_scores["mixture_nll_per_saccade"], weights=weights
        )),
        "delta_nll_mixture_minus_gaussian": float(np.average(
            unit_scores["delta_nll_mixture_minus_gaussian"], weights=weights
        )),
        "total_delta_aic_mixture_minus_gaussian": float(
            unit_scores["delta_aic_mixture_minus_gaussian"].sum()
        ),
        "gaussian_rmse_2d_deg": float(np.sqrt(np.average(
            unit_scores["gaussian_rmse_2d_deg"] ** 2, weights=weights
        ))),
        "mixture_rmse_2d_deg": float(np.sqrt(np.average(
            unit_scores["mixture_rmse_2d_deg"] ** 2, weights=weights
        ))),
        "weighted_sigma_core_deg": float(np.average(
            unit_scores["sigma_core_deg"], weights=weights
        )),
        "weighted_sigma_tail_deg": float(np.average(
            unit_scores["sigma_tail_deg"], weights=weights
        )),
        "weighted_tail_probability": float(np.average(
            unit_scores["tail_probability"], weights=weights
        )),
        "all_converged": bool(unit_scores["converged"].all()),
    }])
    return {
        "schema": "two-stage-dynamic-gain-gaussian-mixture-v1",
        "events": events.drop(columns="_mixture_unit_id"),
        "reference_model_name": model_name,
        "model_name": mixture_name,
        "unit_fits": {mixture_name: unit_fits},
        "unit_parameters": unit_parameters,
        "unit_scores": unit_scores,
        "summary": summary,
        "config": {
            "stage_one_unit": stage_one_unit, "weighting": weighting,
            "tail_probability_bounds": tuple(tail_probability_bounds),
            "sigma_ratio_bounds": tuple(sigma_ratio_bounds),
            "n_jobs": int(n_jobs),
            "error_model": "two_component_isotropic_gaussian_mixture",
            "reference_schema": gaussian_fitted.get("schema"),
        },
    }


def fit_two_stage_nontracking_gain_models(
    events, *, model_specifications, weighting="saccade",
    stage_one_unit="day", within_unit_folds=5,
    min_saccades_per_unit=100, min_trials_per_unit=10,
    gain_bounds=(0.1, 2.5), n_jobs=12, verbose=0,
    transition_types=("nontracking",),
):
    """Fit symmetric-target movement-gain models to nontracking saccades.

    Target 1 and target 2 share their intercept and distance coefficient, so
    their arbitrary labels cannot create an apparent target preference. Each
    day or block is fitted independently, then coefficients are aggregated
    across stage-one units using their saccade counts.
    """
    transition_types = tuple(transition_types)
    events = events.loc[events["transition_type"].isin(transition_types)].copy()
    events = _add_nontracking_geometry(events).reset_index(drop=True)
    if not isinstance(model_specifications, dict) or not model_specifications:
        raise ValueError("model_specifications must be a non-empty dictionary")
    specifications = {}
    for name, raw in model_specifications.items():
        raw = dict(raw)
        form = str(raw.get("form", "")).strip().lower()
        if form not in {"constant", "linear"}:
            raise ValueError(
                f"Nontracking gain model {name!r} must use constant or linear"
            )
        specifications[str(name)] = {
            "form": form,
            "coherence_moderation": bool(
                raw.get("coherence_moderation", False)
            ),
            "endpoint_model": "gain",
            "active_attractors": ("target1", "target2", "reward", "center"),
        }
    stage_one_unit = str(stage_one_unit).strip().lower()
    if stage_one_unit not in {"day", "block"}:
        raise ValueError("stage_one_unit must be day or block")
    if int(within_unit_folds) < 2:
        raise ValueError("within_unit_folds must be at least 2")
    if int(min_saccades_per_unit) < 10:
        raise ValueError("min_saccades_per_unit must be at least 10")
    if int(min_trials_per_unit) < 2:
        raise ValueError("min_trials_per_unit must be at least 2")
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")

    events["_two_stage_unit_id"] = events["day_id"].astype(str)
    if stage_one_unit == "block":
        events["_two_stage_unit_id"] += (
            "|block=" + events["block"].astype(str)
        )
    eligible, excluded_rows = [], []
    for unit_id, frame in events.groupby("_two_stage_unit_id", sort=False):
        frame = frame.reset_index(drop=True)
        n_trials = int(frame[["block", "trial"]].drop_duplicates().shape[0])
        reason = ""
        if len(frame) < int(min_saccades_per_unit):
            reason = "too_few_saccades"
        elif n_trials < int(min_trials_per_unit):
            reason = "too_few_trials"
        if reason:
            excluded_rows.append({
                "unit_id": str(unit_id),
                "day_id": str(frame["day_id"].iloc[0]),
                "block": (
                    frame["block"].iloc[0]
                    if stage_one_unit == "block" else np.nan
                ),
                "n_saccades": int(len(frame)), "n_trials": n_trials,
                "reason": reason,
            })
        else:
            eligible.append((str(unit_id), frame))
    if len(eligible) < 2:
        raise ValueError(
            f"Two-stage fitting requires at least two eligible {stage_one_unit}s"
        )
    eligible_events = pd.concat(
        [frame for _, frame in eligible], ignore_index=True
    )
    global_weight = _dynamic_sample_weights(eligible_events, weighting)
    component_names = ("target1", "target2", "reward", "center")
    distances = eligible_events[[
        f"nontracking_distance_{name}_deg" for name in component_names
    ]].to_numpy(float)
    shared_design = {}
    for model_name, specification in specifications.items():
        _, basis_info = _nontracking_distance_form_basis(
            distances, global_weight, specification["form"]
        )
        coherence_info = None
        if specification["coherence_moderation"]:
            coherence = eligible_events["targetVisibility"].to_numpy(float)
            center = float(np.average(coherence, weights=global_weight))
            scale = float(np.sqrt(np.average(
                (coherence - center) ** 2, weights=global_weight
            )))
            if not np.isfinite(scale) or scale <= 1e-8:
                raise ValueError(
                    "Coherence moderation requires variation in targetVisibility"
                )
            coherence_info = {
                "column": "targetVisibility", "center": center,
                "scale": scale,
            }
        shared_design[model_name] = (basis_info, coherence_info)

    def fit_model(frame, model_name):
        specification = specifications[model_name]
        basis_info, coherence_info = shared_design[model_name]
        return _fit_nontracking_gain_one(
            frame, form=specification["form"], weighting=weighting,
            basis_info=basis_info, gain_bounds=gain_bounds,
            coherence_moderation=specification["coherence_moderation"],
            coherence_info=coherence_info,
        )

    def fit_unit(unit_id, frame, model_name):
        with threadpool_limits(limits=1):
            full_fit = fit_model(frame, model_name)
        train_squared, train_nll, train_weight, _ = (
            _predict_nontracking_gain(frame, full_fit, weighting)
        )
        trial_key = frame["block"].astype(str) + "|" + frame["trial"].astype(str)
        trial_codes = pd.factorize(trial_key, sort=True)[0]
        n_folds = min(int(within_unit_folds), int(trial_codes.max() + 1))
        assignments = trial_codes % n_folds
        fold_rows = []
        for fold in range(n_folds):
            test_rows = assignments == fold
            train_rows = ~test_rows
            if not test_rows.any() or train_rows.sum() < 10:
                continue
            train = frame.loc[train_rows].reset_index(drop=True)
            test = frame.loc[test_rows].reset_index(drop=True)
            with threadpool_limits(limits=1):
                fold_fit = fit_model(train, model_name)
            squared, nll, fold_weight, _ = _predict_nontracking_gain(
                test, fold_fit, weighting
            )
            fold_rows.append({
                "fold": int(fold + 1), "n_saccades": int(len(test)),
                "squared_error_sum": float(np.sum(squared * fold_weight)),
                "nll_sum": float(np.sum(nll * fold_weight)),
                "weight_sum": float(np.sum(fold_weight)),
            })
        return {
            "unit_id": unit_id, "model": model_name, "fit": full_fit,
            "n_saccades": int(len(frame)),
            "n_trials": int(frame[["block", "trial"]].drop_duplicates().shape[0]),
            "day_id": str(frame["day_id"].iloc[0]),
            "block": (
                frame["block"].iloc[0]
                if stage_one_unit == "block" else np.nan
            ),
            "train_squared_error_sum": float(np.sum(
                train_squared * train_weight
            )),
            "train_nll_sum": float(np.sum(train_nll * train_weight)),
            "train_weight_sum": float(np.sum(train_weight)),
            "folds": fold_rows,
        }

    jobs = [
        (unit_id, frame, model_name)
        for unit_id, frame in eligible for model_name in specifications
    ]
    workers = min(int(n_jobs), len(jobs)) if int(n_jobs) > 0 else int(n_jobs)
    fitted_units = (
        [fit_unit(*job) for job in jobs]
        if workers == 1 else Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(delayed(fit_unit)(*job) for job in jobs)
    )

    unit_fits = {name: {} for name in specifications}
    parameter_rows, score_rows, fold_score_rows = [], [], []
    for result in fitted_units:
        fit = result["fit"]
        unit_fits[result["model"]][result["unit_id"]] = fit
        common = {
            key: result[key] for key in (
                "model", "unit_id", "day_id", "block", "n_saccades",
                "n_trials",
            )
        }
        for parameter in fit["parameters"].itertuples(index=False):
            parameter_rows.append({
                **common, "parameter": parameter.parameter,
                "estimate": float(parameter.estimate),
                "converged": bool(fit["converged"]),
            })
        parameter_rows.append({
            **common, "parameter": "gain", "estimate": float(fit["gain"]),
            "converged": bool(fit["converged"]),
        })
        folds = result["folds"]
        cv_weight = sum(row["weight_sum"] for row in folds)
        score_rows.append({
            **common,
            "train_rmse_2d_deg": float(np.sqrt(
                result["train_squared_error_sum"]
                / result["train_weight_sum"]
            )),
            "train_nll_per_saccade": float(
                result["train_nll_sum"] / result["train_weight_sum"]
            ),
            "cv_rmse_2d_deg": (
                float(np.sqrt(sum(
                    row["squared_error_sum"] for row in folds
                ) / cv_weight)) if cv_weight else np.nan
            ),
            "cv_nll_per_saccade": (
                float(sum(row["nll_sum"] for row in folds) / cv_weight)
                if cv_weight else np.nan
            ),
            "n_cv_saccades": int(sum(row["n_saccades"] for row in folds)),
            "converged": bool(fit["converged"]),
        })
        fold_score_rows.extend({**common, **row} for row in folds)
    unit_parameters = pd.DataFrame(parameter_rows)
    unit_scores = pd.DataFrame(score_rows)

    summary_rows = []
    for (model_name, parameter), group in unit_parameters.groupby(
        ["model", "parameter"], sort=False
    ):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        mean = float(np.average(values, weights=weights))
        denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
        variance = (
            float(np.sum(weights * (values - mean) ** 2) / denominator)
            if denominator > 0 else np.nan
        )
        effective_n = float(weights.sum() ** 2 / np.sum(weights ** 2))
        summary_rows.append({
            "model": model_name, "parameter": parameter, "estimate": mean,
            "weighted_sd_across_units": float(np.sqrt(variance)),
            "weighted_sem_across_units": (
                float(np.sqrt(variance / effective_n))
                if np.isfinite(variance) and effective_n > 0 else np.nan
            ),
            "n_units": int(len(group)), "n_saccades": int(weights.sum()),
            "effective_n_units": effective_n,
        })
    parameter_summary = pd.DataFrame(summary_rows)

    aggregate_fits = {}
    for model_name, specification in specifications.items():
        first_fit = next(iter(unit_fits[model_name].values()))
        model_summary = parameter_summary.loc[
            lambda frame: frame["model"].eq(model_name)
        ].set_index("parameter")
        core_names = first_fit["parameters"]["parameter"].tolist()
        core_values = model_summary.reindex(core_names)["estimate"].to_numpy(float)
        aggregate = dict(first_fit)
        aggregate["parameters"] = pd.DataFrame({
            "parameter": core_names, "estimate": core_values,
        })
        aggregate["parameter_lookup"] = dict(zip(core_names, core_values))
        aggregate["gain"] = float(np.exp(
            aggregate["parameter_lookup"]["log_gain"]
        ))
        aggregate["parameter_lookup"]["gain"] = aggregate["gain"]
        logits = np.asarray([
            0.0, 0.0, aggregate["parameter_lookup"]["alpha_reward"],
            aggregate["parameter_lookup"]["alpha_center"],
        ])
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()
        aggregate["typical_weights"] = pd.DataFrame({
            "component": component_names, "weight": probabilities,
        })
        model_results = [
            result for result in fitted_units if result["model"] == model_name
        ]
        result_weights = np.asarray([
            result["n_saccades"] for result in model_results
        ], float)
        aggregate["sigma_deg"] = float(np.sqrt(np.average([
            result["fit"]["sigma_deg"] ** 2 for result in model_results
        ], weights=result_weights)))
        aggregate["converged"] = bool(all(
            result["fit"]["converged"] for result in model_results
        ))
        aggregate["coefficient_source"] = (
            f"sample-weighted {stage_one_unit}-level estimates"
        )
        aggregate_fits[model_name] = aggregate

    comparison_rows = []
    for model_name, specification in specifications.items():
        scores = unit_scores.loc[lambda frame: frame["model"].eq(model_name)]
        valid = scores.loc[np.isfinite(scores["cv_nll_per_saccade"])]
        comparison_rows.append({
            "model": model_name, "distance_form": specification["form"],
            "includes_reward": True, "includes_center": True,
            "n_parameters": aggregate_fits[model_name]["n_parameters"],
            "n_units": int(len(valid)),
            "n_saccades": int(valid["n_saccades"].sum()),
            "weighted_nll_per_saccade": float(np.average(
                valid["cv_nll_per_saccade"], weights=valid["n_saccades"]
            )),
            "weighted_rmse_2d_deg": float(np.sqrt(np.average(
                valid["cv_rmse_2d_deg"] ** 2, weights=valid["n_saccades"]
            ))),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "weighted_nll_per_saccade"
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    return {
        "schema": "two-stage-nontracking-gain-v1",
        "events": eligible_events.drop(columns="_two_stage_unit_id"),
        "fits": aggregate_fits, "unit_fits": unit_fits,
        "unit_parameters": unit_parameters,
        "parameter_summary": parameter_summary,
        "unit_scores": unit_scores, "daily_cv": unit_scores,
        "fold_scores": pd.DataFrame(fold_score_rows),
        "comparison": comparison,
        "excluded_units": pd.DataFrame(excluded_rows),
        "config": {
            "model_type": "two-stage-nontracking-gain",
            "stage_one_unit": stage_one_unit,
            "effect_group": stage_one_unit, "stage_two_weighting": "n_saccades",
            "weighting": weighting, "gain_bounds": tuple(gain_bounds),
            "within_unit_folds": int(within_unit_folds),
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
            "model_specifications": specifications,
            "target_constraint": "symmetric target intercept and distance slope",
            "transition_types": transition_types, "n_jobs": int(n_jobs),
            "parallel_axis": f"{stage_one_unit}_by_model",
        },
    }


def compare_two_stage_dynamic_attractor_models(
    fitted, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Compare two-stage candidates by paired, sample-weighted unit CV NLL."""
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")
    scores = fitted["unit_scores"].copy()
    unit_name = fitted.get("config", {}).get(
        "stage_one_unit",
        fitted.get("config", {}).get("comparison_unit", "unit"),
    )
    score_column = (
        "cv_nll_per_saccade"
        if scores["cv_nll_per_saccade"].notna().any()
        else "train_nll_per_saccade"
    )
    values = scores.pivot(
        index="unit_id", columns="model", values=score_column
    )
    weights = scores.drop_duplicates("unit_id").set_index(
        "unit_id"
    )["n_saccades"]
    values = values.dropna().sort_index()
    weights = weights.reindex(values.index).to_numpy(float)
    if len(values) < 2:
        raise ValueError(
            f"Formal comparison requires at least two paired {unit_name}s"
        )
    models = list(values.columns)
    means = {
        model: float(np.average(values[model], weights=weights))
        for model in models
    }
    summary = fitted["comparison"].copy().sort_values(
        "weighted_nll_per_saccade"
    ).reset_index(drop=True)
    rng = np.random.default_rng(random_state)
    alpha = (1 - float(confidence)) / 2
    rows = []
    for first_index, first in enumerate(models):
        for second in models[first_index + 1:]:
            difference = (values[first] - values[second]).to_numpy(float)
            indices = rng.integers(
                0, len(values), size=(int(n_bootstrap), len(values))
            )
            sampled_difference = difference[indices]
            sampled_weights = weights[indices]
            draws = np.sum(
                sampled_difference * sampled_weights, axis=1
            ) / np.sum(sampled_weights, axis=1)
            lower, upper = np.quantile(draws, [alpha, 1 - alpha])
            delta = means[first] - means[second]
            rows.append({
                "model_a": first, "model_b": second,
                "delta_nll_a_minus_b": delta,
                "ci_lower": float(lower), "ci_upper": float(upper),
                "better_model": (
                    first if upper < 0 else second if lower > 0
                    else "inconclusive"
                ),
                "n_paired_units": int(len(values)),
            })
    pairwise = pd.DataFrame(rows)
    candidate = summary.loc[0, "model"]
    relevant = pairwise.loc[
        pairwise["model_a"].eq(candidate) | pairwise["model_b"].eq(candidate)
    ]
    supported = bool(len(relevant)) and bool(
        relevant["better_model"].eq(candidate).all()
    )
    decision = (
        f"Prefer {candidate}: it beats every alternative in paired {unit_name} "
        f"comparisons at {confidence:.0%} confidence."
        if supported else
        f"No unique winner at {confidence:.0%} confidence. {candidate} has "
        "the lowest sample-weighted held-out NLL, but does not beat every "
        "alternative conclusively."
    )
    return {
        "summary": summary, "pairwise": pairwise,
        "paired_unit_nll": values.reset_index(), "decision": decision,
        "config": {
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap), "random_state": random_state,
            "score": score_column, "weighting": "n_saccades",
            "rule": "winner must beat every alternative with CI excluding zero",
        },
    }


def plot_dynamic_gain_model_comparison(
    fitted, *, scale="delta", show_unit_points=True,
    remove_top_right_spines=True,
):
    """Plot raw NLL or paired NLL differences from the best model."""
    import matplotlib.pyplot as plt

    supported = {
        "two-stage-dynamic-gain-v1",
        "two-stage-nontracking-gain-v1",
    }
    if fitted.get("schema") not in supported:
        raise ValueError("Expected a two-stage dynamic gain result")
    scale = str(scale).strip().lower()
    if scale not in {"delta", "raw"}:
        raise ValueError("scale must be 'delta' or 'raw'")
    order = fitted["comparison"].sort_values(
        "weighted_nll_per_saccade"
    )["model"].tolist()
    scores = fitted["unit_scores"]
    means = fitted["comparison"].set_index("model").reindex(order)
    reference = order[0]
    paired = scores.pivot(
        index="unit_id", columns="model", values="cv_nll_per_saccade"
    ).reindex(columns=order)
    if scale == "delta":
        plotted_means = (
            means["weighted_nll_per_saccade"]
            - means.loc[reference, "weighted_nll_per_saccade"]
        )
        plotted_units = paired.subtract(paired[reference], axis=0)
        ylabel = f"Δ held-out NLL per saccade vs {reference}"
        plotted_order = order[1:]
    else:
        plotted_means = means["weighted_nll_per_saccade"]
        plotted_units = paired
        ylabel = "Within-day held-out NLL per saccade"
        plotted_order = order
    figure, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    positions = np.arange(len(plotted_order))
    axis.bar(
        positions, plotted_means.reindex(plotted_order),
        color="#56B4E9", alpha=0.8,
    )
    if show_unit_points:
        for position, model_name in zip(positions, plotted_order):
            values = plotted_units[model_name].dropna().to_numpy(float)
            offsets = np.linspace(-0.12, 0.12, len(values))
            axis.scatter(
                position + offsets, values, s=24, color="#666666",
                alpha=0.65, zorder=3,
            )
    axis.set_xticks(
        positions, [name.replace("_", "\n") for name in plotted_order]
    )
    axis.set_ylabel(ylabel)
    axis.set_title(
        "Dynamic gain model comparison"
        + (" (paired differences)" if scale == "delta" else "")
    )
    if scale == "delta":
        axis.axhline(0, color="black", lw=1)
    axis.grid(axis="y", alpha=0.2)
    if remove_top_right_spines:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    return figure, axis


GAIN_STRENGTH_COLORS = {
    "tracked": "#56B4E9",
    "target1": "#56B4E9",
    "target2": "#56B4E9",
    "other": "#D55E00",
    "reward": "#00A651",
    "center": "#EC008C",
}


def _weighted_stage_two_sem(unit_values, unit_weights):
    """Sample-weighted SEM across stage-one units, column by column."""
    values = np.asarray(unit_values, float)
    weights = np.asarray(unit_weights, float)
    if values.ndim != 2 or len(values) != len(weights):
        raise ValueError("unit_values and unit_weights have incompatible shapes")
    mean = np.average(values, axis=0, weights=weights)
    denominator = weights.sum() - np.sum(weights ** 2) / weights.sum()
    effective_n = weights.sum() ** 2 / np.sum(weights ** 2)
    if denominator <= 0 or effective_n <= 0:
        return np.full(values.shape[1], np.nan)
    variance = np.sum(
        weights[:, None] * (values - mean[None, :]) ** 2, axis=0
    ) / denominator
    return np.sqrt(variance / effective_n)


def _two_stage_gain_component_pull(fitted, model_name, *, nontracking=False):
    """Return unit and stage-two mean component displacement magnitudes."""
    events = fitted["events"].reset_index(drop=True)
    stage_one_unit = fitted["config"].get("stage_one_unit", "day")
    unit_id = events["day_id"].astype(str)
    if stage_one_unit == "block":
        unit_id = unit_id + "|block=" + events["block"].astype(str)
    weighting = fitted["config"].get("weighting", "saccade")
    rows, counts, labels = [], [], []
    for current_id, unit_fit in fitted["unit_fits"][model_name].items():
        frame = events.loc[unit_id.eq(str(current_id))].reset_index(drop=True)
        if frame.empty:
            continue
        if nontracking:
            *_, sample_weight, _prediction, component_pull = (
                _predict_nontracking_gain(
                    frame, unit_fit, weighting,
                    return_component_pull=True,
                )
            )
            current_labels = tuple(unit_fit["active_components"])
        else:
            *_, sample_weight, component_pull = _predict_dynamic_linear_gain(
                frame, unit_fit, weighting, return_component_pull=True,
            )
            current_labels = tuple(unit_fit["active_attractors"])
        if labels and current_labels != labels:
            raise ValueError("Stage-one fits use inconsistent attractor sets")
        labels = current_labels
        rows.append(np.average(
            component_pull, axis=0, weights=sample_weight
        ))
        counts.append(len(frame))
    if not rows:
        raise ValueError("No matching stage-one events were available")
    unit_pull = np.asarray(rows, float)
    stage_two_pull = np.average(
        unit_pull, axis=0, weights=np.asarray(counts, float)
    )
    stage_two_sem = _weighted_stage_two_sem(unit_pull, counts)
    return labels, unit_pull, stage_two_pull, stage_two_sem


def summarize_two_stage_dynamic_gain_fit(fitted, model_name):
    """Summarize tracking gain fit quality using complete-trial CV folds."""
    if fitted.get("schema") != "two-stage-dynamic-gain-v1":
        raise ValueError("Expected a two-stage dynamic gain result")
    if model_name not in fitted["fits"]:
        raise KeyError(
            f"Unknown model {model_name!r}; available: "
            + ", ".join(fitted["fits"])
        )
    events = _add_dynamic_geometry(fitted["events"]).reset_index(drop=True)
    stage_one_unit = fitted["config"].get("stage_one_unit", "day")
    unit_ids = events["day_id"].astype(str)
    if stage_one_unit == "block":
        unit_ids = unit_ids + "|block=" + events["block"].astype(str)
    weighting = fitted["config"].get("weighting", "saccade")
    folds = fitted["fold_scores"].loc[
        lambda frame: frame["model"].eq(model_name)
    ]
    rows = []
    for unit_id, unit_fit in fitted["unit_fits"][model_name].items():
        frame = events.loc[unit_ids.eq(str(unit_id))].reset_index(drop=True)
        if frame.empty:
            continue
        squared, nll, sample_weight = _predict_dynamic_linear_gain(
            frame, unit_fit, weighting
        )
        displacement = (
            frame[["end_x", "end_y"]].to_numpy(float)
            - frame[["start_x", "start_y"]].to_numpy(float)
        )
        mean_displacement = np.average(
            displacement, axis=0, weights=sample_weight
        )
        baseline_squared = np.sum(
            (displacement - mean_displacement[None, :]) ** 2, axis=1
        )
        tss = float(np.sum(sample_weight * baseline_squared))
        train_sse = float(np.sum(sample_weight * squared))
        train_weight = float(np.sum(sample_weight))
        unit_folds = folds.loc[folds["unit_id"].eq(unit_id)]
        cv_sse = float(unit_folds["squared_error_sum"].sum())
        cv_nll_sum = float(unit_folds["nll_sum"].sum())
        cv_weight = float(unit_folds["weight_sum"].sum())
        n_cv_saccades = int(unit_folds["n_saccades"].sum())
        complete_cv = n_cv_saccades == len(frame) and cv_weight > 0
        trial_key = frame["block"].astype(str) + "|" + frame["trial"].astype(str)
        trial_codes = pd.factorize(trial_key, sort=True)[0]
        n_folds = min(
            int(fitted["config"]["within_unit_folds"]),
            int(trial_codes.max() + 1),
        )
        assignments = trial_codes % n_folds
        cv_baseline_sse = 0.0
        for fold_number in unit_folds["fold"].astype(int):
            test_rows = assignments == (fold_number - 1)
            train_rows = ~test_rows
            baseline_mean = np.average(
                displacement[train_rows], axis=0,
                weights=sample_weight[train_rows],
            )
            fold_baseline_squared = np.sum(
                (displacement[test_rows] - baseline_mean[None, :]) ** 2,
                axis=1,
            )
            cv_baseline_sse += float(np.sum(
                sample_weight[test_rows] * fold_baseline_squared
            ))
        rows.append({
            "unit_id": str(unit_id),
            "day_id": str(frame["day_id"].iloc[0]),
            "block": (
                frame["block"].iloc[0]
                if stage_one_unit == "block" else np.nan
            ),
            "n_saccades": int(len(frame)),
            "n_cv_saccades": n_cv_saccades,
            "complete_cv_coverage": bool(complete_cv),
            "tss_2d": tss,
            "train_weight_sum": train_weight,
            "cv_weight_sum": cv_weight if complete_cv else np.nan,
            "train_sse_2d": train_sse,
            "cv_sse_2d": cv_sse if complete_cv else np.nan,
            "cv_baseline_sse_2d": (
                cv_baseline_sse if complete_cv else np.nan
            ),
            "train_r2_2d": (1 - train_sse / tss if tss > 0 else np.nan),
            "cv_r2_2d": (
                1 - cv_sse / cv_baseline_sse
                if complete_cv and cv_baseline_sse > 0 else np.nan
            ),
            "train_rmse_2d_deg": float(np.sqrt(train_sse / train_weight)),
            "cv_rmse_2d_deg": (
                float(np.sqrt(cv_sse / cv_weight)) if complete_cv else np.nan
            ),
            "train_nll_per_saccade": float(
                np.sum(sample_weight * nll) / train_weight
            ),
            "cv_nll_per_saccade": (
                cv_nll_sum / cv_weight if complete_cv else np.nan
            ),
        })
    units = pd.DataFrame(rows)
    if units.empty:
        raise ValueError("No fitted stage-one units were available")
    complete = units.loc[units["complete_cv_coverage"]].copy()
    train_sse = float(units["train_sse_2d"].sum())
    train_tss = float(units["tss_2d"].sum())
    train_weight = float(units["train_weight_sum"].sum())
    cv_sse = float(complete["cv_sse_2d"].sum())
    cv_baseline_sse = float(complete["cv_baseline_sse_2d"].sum())
    cv_weight = float(complete["cv_weight_sum"].sum())
    summary = pd.DataFrame([{
        "model": model_name,
        "inference_unit": stage_one_unit,
        "n_units": int(len(units)),
        "n_complete_cv_units": int(len(complete)),
        "n_saccades": int(units["n_saccades"].sum()),
        "train_r2_2d": (
            1 - train_sse / train_tss if train_tss > 0 else np.nan
        ),
        "cv_r2_2d": (
            1 - cv_sse / cv_baseline_sse
            if cv_baseline_sse > 0 and cv_weight > 0 else np.nan
        ),
        "train_rmse_2d_deg": float(np.sqrt(train_sse / train_weight)),
        "cv_rmse_2d_deg": (
            float(np.sqrt(cv_sse / cv_weight)) if cv_weight > 0 else np.nan
        ),
        "train_nll_per_saccade": float(np.average(
            units["train_nll_per_saccade"], weights=units["train_weight_sum"]
        )),
        "cv_nll_per_saccade": (
            float(np.average(
                complete["cv_nll_per_saccade"],
                weights=complete["cv_weight_sum"],
            )) if len(complete) else np.nan
        ),
    }])
    return {
        "summary": summary,
        "units": units,
        "definition": (
            "CV 2D R² = 1 - model SSE / SSE from the training-fold mean "
            "displacement; CV metrics use held-out complete-trial folds"
        ),
    }


def summarize_two_stage_nontracking_gain_fit(fitted, model_name):
    """Summarize in-sample and within-unit held-out endpoint fit quality.

    In-sample 2D R-squared uses within-unit displacement variation. Held-out
    R-squared compares model SSE with a fold-matched baseline that predicts the
    mean displacement learned from the remaining trials in the same unit.
    """
    if fitted.get("schema") != "two-stage-nontracking-gain-v1":
        raise ValueError("Expected a two-stage nontracking gain result")
    if model_name not in fitted["fits"]:
        raise KeyError(
            f"Unknown model {model_name!r}; available: "
            + ", ".join(fitted["fits"])
        )
    events = _add_nontracking_geometry(fitted["events"]).reset_index(drop=True)
    stage_one_unit = fitted["config"].get("stage_one_unit", "day")
    unit_ids = events["day_id"].astype(str)
    if stage_one_unit == "block":
        unit_ids = unit_ids + "|block=" + events["block"].astype(str)
    weighting = fitted["config"].get("weighting", "saccade")
    folds = fitted["fold_scores"].loc[
        lambda frame: frame["model"].eq(model_name)
    ]
    rows = []
    for unit_id, unit_fit in fitted["unit_fits"][model_name].items():
        frame = events.loc[unit_ids.eq(str(unit_id))].reset_index(drop=True)
        if frame.empty:
            continue
        squared, nll, sample_weight, _ = _predict_nontracking_gain(
            frame, unit_fit, weighting
        )
        displacement = (
            frame[["end_x", "end_y"]].to_numpy(float)
            - frame[["start_x", "start_y"]].to_numpy(float)
        )
        mean_displacement = np.average(
            displacement, axis=0, weights=sample_weight
        )
        baseline_squared = np.sum(
            (displacement - mean_displacement[None, :]) ** 2, axis=1
        )
        tss = float(np.sum(sample_weight * baseline_squared))
        train_sse = float(np.sum(sample_weight * squared))
        train_weight = float(np.sum(sample_weight))
        unit_folds = folds.loc[folds["unit_id"].eq(unit_id)]
        cv_sse = float(unit_folds["squared_error_sum"].sum())
        cv_nll_sum = float(unit_folds["nll_sum"].sum())
        cv_weight = float(unit_folds["weight_sum"].sum())
        n_cv_saccades = int(unit_folds["n_saccades"].sum())
        complete_cv = n_cv_saccades == len(frame) and cv_weight > 0
        trial_key = frame["block"].astype(str) + "|" + frame["trial"].astype(str)
        trial_codes = pd.factorize(trial_key, sort=True)[0]
        n_folds = min(
            int(fitted["config"]["within_unit_folds"]),
            int(trial_codes.max() + 1),
        )
        assignments = trial_codes % n_folds
        cv_baseline_sse = 0.0
        for fold_number in unit_folds["fold"].astype(int):
            test_rows = assignments == (fold_number - 1)
            train_rows = ~test_rows
            baseline_mean = np.average(
                displacement[train_rows], axis=0,
                weights=sample_weight[train_rows],
            )
            fold_baseline_squared = np.sum(
                (displacement[test_rows] - baseline_mean[None, :]) ** 2,
                axis=1,
            )
            cv_baseline_sse += float(np.sum(
                sample_weight[test_rows] * fold_baseline_squared
            ))
        rows.append({
            "unit_id": str(unit_id),
            "day_id": str(frame["day_id"].iloc[0]),
            "block": (
                frame["block"].iloc[0]
                if stage_one_unit == "block" else np.nan
            ),
            "n_saccades": int(len(frame)),
            "n_cv_saccades": n_cv_saccades,
            "complete_cv_coverage": bool(complete_cv),
            "tss_2d": tss,
            "train_weight_sum": train_weight,
            "cv_weight_sum": cv_weight if complete_cv else np.nan,
            "train_sse_2d": train_sse,
            "cv_sse_2d": cv_sse if complete_cv else np.nan,
            "cv_baseline_sse_2d": (
                cv_baseline_sse if complete_cv else np.nan
            ),
            "train_r2_2d": (1 - train_sse / tss if tss > 0 else np.nan),
            "cv_r2_2d": (
                1 - cv_sse / cv_baseline_sse
                if complete_cv and cv_baseline_sse > 0 else np.nan
            ),
            "train_rmse_2d_deg": float(np.sqrt(train_sse / train_weight)),
            "cv_rmse_2d_deg": (
                float(np.sqrt(cv_sse / cv_weight)) if complete_cv else np.nan
            ),
            "train_nll_per_saccade": float(
                np.sum(sample_weight * nll) / train_weight
            ),
            "cv_nll_per_saccade": (
                cv_nll_sum / cv_weight if complete_cv else np.nan
            ),
        })
    units = pd.DataFrame(rows)
    if units.empty:
        raise ValueError("No fitted stage-one units were available")
    complete = units.loc[units["complete_cv_coverage"]].copy()
    train_sse = float(units["train_sse_2d"].sum())
    train_tss = float(units["tss_2d"].sum())
    train_weight = float(units["train_weight_sum"].sum())
    cv_sse = float(complete["cv_sse_2d"].sum())
    cv_baseline_sse = float(complete["cv_baseline_sse_2d"].sum())
    cv_weight = float(complete["cv_weight_sum"].sum())
    summary = pd.DataFrame([{
        "model": model_name,
        "inference_unit": stage_one_unit,
        "n_units": int(len(units)),
        "n_complete_cv_units": int(len(complete)),
        "n_saccades": int(units["n_saccades"].sum()),
        "train_r2_2d": (
            1 - train_sse / train_tss if train_tss > 0 else np.nan
        ),
        "cv_r2_2d": (
            1 - cv_sse / cv_baseline_sse
            if cv_baseline_sse > 0 and cv_weight > 0 else np.nan
        ),
        "train_rmse_2d_deg": float(np.sqrt(train_sse / train_weight)),
        "cv_rmse_2d_deg": (
            float(np.sqrt(cv_sse / cv_weight)) if cv_weight > 0 else np.nan
        ),
        "train_nll_per_saccade": float(np.average(
            units["train_nll_per_saccade"], weights=units["train_weight_sum"]
        )),
        "cv_nll_per_saccade": (
            float(np.average(
                complete["cv_nll_per_saccade"],
                weights=complete["cv_weight_sum"],
            )) if len(complete) else np.nan
        ),
    }])
    return {
        "summary": summary,
        "units": units,
        "definition": (
            "CV 2D R² = 1 - model SSE / SSE from the training-fold mean "
            "displacement; CV metrics use held-out complete-trial folds"
        ),
    }


def two_stage_gain_prediction_table(
    fitted, model_name, *, prediction_mode="heldout", show_progress=True,
):
    """Return observed and predicted displacements for a gain model.

    Held-out mode reconstructs the original complete-trial folds and refits
    only the selected candidate. In-sample mode reuses the stored unit fits.
    """
    schema = fitted.get("schema")
    if schema not in {
        "two-stage-dynamic-gain-v1", "two-stage-nontracking-gain-v1",
    }:
        raise ValueError("Expected a two-stage tracking or nontracking gain fit")
    if model_name not in fitted["fits"]:
        raise KeyError(
            f"Unknown model {model_name!r}; available: "
            + ", ".join(fitted["fits"])
        )
    prediction_mode = str(prediction_mode).strip().lower().replace("_", "-")
    if prediction_mode not in {"heldout", "in-sample"}:
        raise ValueError("prediction_mode must be heldout or in_sample")
    nontracking = schema == "two-stage-nontracking-gain-v1"
    events = (
        _add_nontracking_geometry(fitted["events"])
        if nontracking else _add_dynamic_geometry(fitted["events"])
    ).reset_index(drop=True)
    stage_one_unit = fitted["config"].get("stage_one_unit", "day")
    unit_ids = events["day_id"].astype(str)
    if stage_one_unit == "block":
        unit_ids = unit_ids + "|block=" + events["block"].astype(str)
    weighting = fitted["config"].get("weighting", "saccade")
    specification = fitted["config"]["model_specifications"][model_name]
    within_unit_folds = int(fitted["config"]["within_unit_folds"])
    gain_bounds = fitted["config"].get("gain_bounds", (0.1, 2.5))

    def fit_fold(train, reference_fit):
        if nontracking:
            return _fit_nontracking_gain_one(
                train, form=specification["form"], weighting=weighting,
                basis_info=reference_fit["basis_info"],
                gain_bounds=gain_bounds,
                coherence_moderation=specification["coherence_moderation"],
                coherence_info=reference_fit.get("coherence_info"),
            )
        return _fit_dynamic_linear_gain_one(
            train, weighting=weighting,
            basis_info=reference_fit["basis_info"],
            gain_bounds=gain_bounds,
            active_attractors=specification["active_attractors"],
            coherence_moderation=specification["coherence_moderation"],
            coherence_info=reference_fit.get("coherence_info"),
            form=specification["form"],
        )

    def predict(frame, fit):
        if nontracking:
            _, _, sample_weight, prediction = _predict_nontracking_gain(
                frame, fit, weighting
            )
        else:
            _, _, sample_weight, prediction = _predict_dynamic_linear_gain(
                frame, fit, weighting, return_prediction=True
            )
        return sample_weight, prediction

    total = 0
    if prediction_mode == "heldout":
        for unit_id in fitted["unit_fits"][model_name]:
            frame = events.loc[unit_ids.eq(str(unit_id))]
            trial_key = frame["block"].astype(str) + "|" + frame["trial"].astype(str)
            total += min(within_unit_folds, int(pd.factorize(
                trial_key, sort=True
            )[0].max() + 1))
    else:
        total = len(fitted["unit_fits"][model_name])
    progress = tqdm(
        total=total, desc=f"{model_name} prediction folds", disable=not show_progress
    )
    chunks = []
    try:
        for unit_id, reference_fit in fitted["unit_fits"][model_name].items():
            frame = events.loc[unit_ids.eq(str(unit_id))].reset_index(drop=True)
            if frame.empty:
                continue
            displacement = (
                frame[["end_x", "end_y"]].to_numpy(float)
                - frame[["start_x", "start_y"]].to_numpy(float)
            )
            all_weight = _dynamic_sample_weights(frame, weighting)
            if prediction_mode == "in-sample":
                baseline = np.average(
                    displacement, axis=0, weights=all_weight
                )
                sample_weight, endpoint_prediction = predict(frame, reference_fit)
                fold_items = [(0, np.ones(len(frame), bool), sample_weight,
                               endpoint_prediction, baseline,
                               float(reference_fit["sigma_deg"]))]
            else:
                trial_key = (
                    frame["block"].astype(str) + "|"
                    + frame["trial"].astype(str)
                )
                trial_codes = pd.factorize(trial_key, sort=True)[0]
                n_folds = min(
                    within_unit_folds, int(trial_codes.max() + 1)
                )
                assignments = trial_codes % n_folds
                fold_items = []
                for fold in range(n_folds):
                    test_rows = assignments == fold
                    train_rows = ~test_rows
                    if not test_rows.any() or train_rows.sum() < 10:
                        progress.update(1)
                        continue
                    train = frame.loc[train_rows].reset_index(drop=True)
                    test = frame.loc[test_rows].reset_index(drop=True)
                    with threadpool_limits(limits=1):
                        fold_fit = fit_fold(train, reference_fit)
                    sample_weight, endpoint_prediction = predict(test, fold_fit)
                    baseline = np.average(
                        displacement[train_rows], axis=0,
                        weights=all_weight[train_rows],
                    )
                    fold_items.append((
                        fold + 1, test_rows, sample_weight,
                        endpoint_prediction, baseline,
                        float(fold_fit["sigma_deg"]),
                    ))
                    progress.update(1)
            for (fold, test_rows, sample_weight, endpoint_prediction,
                 baseline, residual_sigma) in fold_items:
                test = frame.loc[test_rows].reset_index(drop=True)
                observed = (
                    test[["end_x", "end_y"]].to_numpy(float)
                    - test[["start_x", "start_y"]].to_numpy(float)
                )
                predicted = (
                    endpoint_prediction
                    - test[["start_x", "start_y"]].to_numpy(float)
                )
                deterministic_amplitude = np.linalg.norm(predicted, axis=1)
                expected_amplitude = _rice_mean_amplitude(
                    predicted[:, 0], predicted[:, 1],
                    np.full(len(predicted), residual_sigma, dtype=float),
                )
                chunk_data = {
                    "unit_id": str(unit_id), "fold": int(fold),
                    "prediction_mode": prediction_mode,
                    "sample_weight": sample_weight,
                    "residual_sigma_deg": residual_sigma,
                    "observed_dx": observed[:, 0],
                    "observed_dy": observed[:, 1],
                    "predicted_dx": predicted[:, 0],
                    "predicted_dy": predicted[:, 1],
                    "baseline_dx": float(baseline[0]),
                    "baseline_dy": float(baseline[1]),
                    "observed_amplitude": np.linalg.norm(observed, axis=1),
                    "predicted_amplitude": deterministic_amplitude,
                    "predicted_expected_amplitude": expected_amplitude,
                    "endpoint_error_deg": np.linalg.norm(
                        observed - predicted, axis=1
                    ),
                    "predicted_end_x": endpoint_prediction[:, 0],
                    "predicted_end_y": endpoint_prediction[:, 1],
                }
                metadata_columns = (
                    "animal", "date", "day_id", "block", "trial",
                    "event_id", "range_event_id", "row", "start_index",
                    "end_index", "start_time_s", "end_time_s",
                    "transition_type", "start_state", "tracked_state",
                    "endpoint_state", "state_probability",
                    "endpoint_state_probability", "backgroundNoiseLvl",
                    "targetVisibility", "start_x", "start_y", "end_x",
                    "end_y", "tracked_x", "tracked_y", "other_x",
                    "other_y", "target1_x", "target1_y", "target2_x",
                    "target2_y", "reward_x", "reward_y", "center_x",
                    "center_y",
                )
                for column in metadata_columns:
                    if column in test.columns and column not in chunk_data:
                        chunk_data[column] = test[column].to_numpy()
                chunks.append(pd.DataFrame(chunk_data))
            if prediction_mode == "in-sample":
                progress.update(1)
    finally:
        progress.close()
    if not chunks:
        raise ValueError("No predictions could be generated")
    result = pd.concat(chunks, ignore_index=True)
    result.attrs.update({
        "model_name": model_name,
        "fit_schema": schema,
        "prediction_mode": prediction_mode,
    })
    return result


def plot_gain_endpoint_residual_distributions(
    predictions, *, bins=60, longitudinal_color="#009E73",
    transverse_color="#7B3294", magnitude_color="#D55E00",
    model_color="#222222", remove_top_right_spines=True,
    error_fitted=None, n_model_draws=200000, random_state=2026,
):
    """Plot gain-model residuals without assuming a tracked target.

    Vector residuals are rotated into axes parallel (longitudinal) and
    perpendicular (transverse) to the deterministic predicted displacement.
    The third panel shows their Euclidean magnitude.  Fitted reference curves
    average the event-specific Gaussian densities (Rayleigh for magnitude).
    Supplying ``error_fitted`` instead draws the reference from its fitted
    Gaussian-mixture or (possibly truncated) Student-t likelihood.
    """
    import matplotlib.pyplot as plt

    required = {
        "observed_dx", "observed_dy", "predicted_dx", "predicted_dy",
        "residual_sigma_deg",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            "predictions is missing columns: " + ", ".join(sorted(missing))
        )
    observed = predictions[["observed_dx", "observed_dy"]].to_numpy(float)
    predicted = predictions[["predicted_dx", "predicted_dy"]].to_numpy(float)
    sigma = predictions["residual_sigma_deg"].to_numpy(float)
    finite = (
        np.all(np.isfinite(observed), axis=1)
        & np.all(np.isfinite(predicted), axis=1)
        & np.isfinite(sigma) & (sigma > 0)
    )
    observed, predicted, sigma = observed[finite], predicted[finite], sigma[finite]
    if len(observed) < 2:
        raise ValueError("Too few finite predictions for residual plotting")
    residual = observed - predicted
    predicted_norm = np.linalg.norm(predicted, axis=1)
    direction = np.zeros_like(predicted)
    nonzero = predicted_norm > 1e-12
    direction[nonzero] = predicted[nonzero] / predicted_norm[nonzero, None]
    direction[~nonzero, 0] = 1.0
    perpendicular = np.c_[-direction[:, 1], direction[:, 0]]
    longitudinal = np.sum(residual * direction, axis=1)
    transverse = np.sum(residual * perpendicular, axis=1)
    magnitude = np.linalg.norm(residual, axis=1)
    signed_limit = max(
        float(np.quantile(np.abs(longitudinal), 0.995)),
        float(np.quantile(np.abs(transverse), 0.995)),
        4.0 * float(np.sqrt(np.mean(sigma ** 2))), 1e-6,
    )
    signed_grid = np.linspace(-signed_limit, signed_limit, 500)
    gaussian_density = np.mean(
        np.exp(-0.5 * (signed_grid[:, None] / sigma[None, :]) ** 2)
        / (np.sqrt(2.0 * np.pi) * sigma[None, :]), axis=1,
    )
    magnitude_limit = max(
        float(np.quantile(magnitude, 0.995)), signed_limit, 1e-6
    )
    magnitude_grid = np.linspace(0.0, magnitude_limit, 500)
    rayleigh_density = np.mean(
        magnitude_grid[:, None] / sigma[None, :] ** 2
        * np.exp(-0.5 * (
            magnitude_grid[:, None] / sigma[None, :]
        ) ** 2), axis=1,
    )
    model_longitudinal = model_magnitude = None
    model_label = "Fitted Gaussian"
    if error_fitted is not None:
        if int(n_model_draws) < 1000:
            raise ValueError("n_model_draws must be at least 1000")
        model_name = error_fitted.get("model_name")
        unit_fits = error_fitted.get("unit_fits", {}).get(model_name, {})
        if not unit_fits or "unit_id" not in predictions:
            raise ValueError(
                "error_fitted must contain unit fits matching prediction unit_id"
            )
        rng = np.random.default_rng(random_state)
        row_index = rng.integers(0, len(predictions), size=int(n_model_draws))
        selected_units = predictions["unit_id"].astype(str).to_numpy()[row_index]
        draw_sigma = np.empty(int(n_model_draws), float)
        draw_df = np.full(int(n_model_draws), np.nan)
        draw_radius = np.full(int(n_model_draws), np.inf)
        draw_tail_sigma = np.full(int(n_model_draws), np.nan)
        draw_tail_probability = np.zeros(int(n_model_draws), float)
        error_models = set()
        for unit_id in np.unique(selected_units):
            if unit_id not in unit_fits:
                raise KeyError(f"No error fit for unit {unit_id!r}")
            unit_fit = unit_fits[unit_id]
            selected = selected_units == unit_id
            error_model = unit_fit.get("error_model", "gaussian")
            error_models.add(error_model)
            if error_model == "gaussian_mixture":
                draw_sigma[selected] = float(unit_fit["sigma_core_deg"])
                draw_tail_sigma[selected] = float(unit_fit["sigma_tail_deg"])
                draw_tail_probability[selected] = float(
                    unit_fit["tail_probability"]
                )
            else:
                draw_sigma[selected] = float(unit_fit["sigma_deg"])
            if error_model in {"student_t", "truncated_student_t"}:
                draw_df[selected] = float(unit_fit["student_t_df"])
                radius = unit_fit.get("truncation_radius_deg")
                if radius is not None:
                    draw_radius[selected] = float(radius)
        if len(error_models) != 1:
            raise ValueError("Stage-one units use inconsistent error models")
        error_model = next(iter(error_models))
        if error_model == "gaussian_mixture":
            tail = rng.random(int(n_model_draws)) < draw_tail_probability
            selected_sigma = np.where(tail, draw_tail_sigma, draw_sigma)
            model_residual = (
                rng.normal(size=(int(n_model_draws), 2))
                * selected_sigma[:, None]
            )
            model_label = "Fitted Gaussian mixture"
        elif error_model in {"student_t", "truncated_student_t"}:
            scale = draw_sigma / np.sqrt(rng.chisquare(draw_df) / draw_df)
            model_residual = (
                rng.normal(size=(int(n_model_draws), 2)) * scale[:, None]
            )
            rejected = np.linalg.norm(model_residual, axis=1) >= draw_radius
            while np.any(rejected):
                current_df = draw_df[rejected]
                replacement_scale = draw_sigma[rejected] / np.sqrt(
                    rng.chisquare(current_df) / current_df
                )
                model_residual[rejected] = (
                    rng.normal(size=(int(rejected.sum()), 2))
                    * replacement_scale[:, None]
                )
                rejected = (
                    np.linalg.norm(model_residual, axis=1) >= draw_radius
                )
            model_label = (
                "Fitted truncated Student-t"
                if error_model == "truncated_student_t" else
                "Fitted Student-t"
            )
        else:
            model_residual = (
                rng.normal(size=(int(n_model_draws), 2))
                * draw_sigma[:, None]
            )
        model_longitudinal = model_residual[:, 0]
        model_magnitude = np.linalg.norm(model_residual, axis=1)
    figure, axes = plt.subplots(
        1, 3, figsize=(13.5, 4.1), constrained_layout=True
    )
    signed_specs = (
        (longitudinal, "Longitudinal residual", longitudinal_color),
        (transverse, "Transverse residual", transverse_color),
    )
    for axis, (values, title, color) in zip(axes[:2], signed_specs):
        axis.hist(
            values, bins=int(bins), range=(-signed_limit, signed_limit),
            density=True, color=color, alpha=0.52,
            label="Observed residuals",
        )
        if model_longitudinal is None:
            axis.plot(
                signed_grid, gaussian_density, color=model_color, ls="--",
                lw=2.2, label="Fitted Gaussian",
            )
        else:
            axis.hist(
                model_longitudinal, bins=int(bins),
                range=(-signed_limit, signed_limit), density=True,
                histtype="step", color=model_color, ls="--", lw=2.2,
                label=model_label,
            )
        axis.axvline(0, color="#777777", lw=1)
        axis.axvline(np.mean(values), color=color, lw=2)
        axis.set_xlim(-signed_limit, signed_limit)
        axis.set_xlabel("Endpoint residual (deg)")
        axis.set_ylabel("Density")
        axis.set_title(title)
    axes[2].hist(
        magnitude, bins=int(bins), range=(0, magnitude_limit), density=True,
        color=magnitude_color, alpha=0.52, label="Observed residual magnitude",
    )
    if model_magnitude is None:
        axes[2].plot(
            magnitude_grid, rayleigh_density, color=model_color, ls="--",
            lw=2.2, label="Fitted Gaussian magnitude",
        )
    else:
        axes[2].hist(
            model_magnitude, bins=int(bins), range=(0, magnitude_limit),
            density=True, histtype="step", color=model_color, ls="--",
            lw=2.2, label=model_label,
        )
    axes[2].set_xlim(0, magnitude_limit)
    axes[2].set_xlabel("Endpoint residual magnitude (deg)")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Residual magnitude")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    axes[2].legend(frameon=False)
    model_sd = float(np.sqrt(np.mean(sigma ** 2)))
    summary = pd.DataFrame([
        {
            "component": name, "n_saccades": int(len(values)),
            "observed_mean_deg": float(np.mean(values)),
            "observed_sd_deg": float(np.std(values, ddof=1)),
            "model_implied_sd_deg": (
                model_sd if name != "magnitude" else np.nan
            ),
            "observed_q025_deg": float(np.quantile(values, 0.025)),
            "observed_q975_deg": float(np.quantile(values, 0.975)),
        }
        for name, values in (
            ("longitudinal", longitudinal),
            ("transverse", transverse), ("magnitude", magnitude),
        )
    ])
    return figure, axes, {
        "summary": summary,
        "components": pd.DataFrame({
            "longitudinal_residual_deg": longitudinal,
            "transverse_residual_deg": transverse,
            "residual_magnitude_deg": magnitude,
            "predictive_sigma_deg": sigma,
        }),
        "definition": (
            "Residual axes are aligned to deterministic predicted displacement"
        ),
    }


def dynamic_gain_residuals_by_transition(
    fitted, model_name="constant_full", *, prediction_mode="in-sample",
    confidence=0.95, n_bootstrap=10000, random_state=2026,
    transition_order=("maintain", "switch", "loss", "ambiguous"),
):
    """Compare Gaussian endpoint residuals across tracking transitions.

    Stage-one day fits provide the predictions and residual scale. Summaries
    first average within day and transition, then give each day equal weight.
    A ``large residual`` exceeds the radial 95th percentile implied by the
    fitted isotropic bivariate Gaussian (2.448 fitted sigma values).
    """
    if fitted.get("schema") != "two-stage-dynamic-gain-v1":
        raise ValueError("Expected a two-stage tracking gain result")
    if model_name not in fitted.get("fits", {}):
        raise KeyError(f"Unknown model {model_name!r}")
    fit = fitted["fits"][model_name]
    if fit.get("error_model", "gaussian") != "gaussian":
        raise ValueError("This diagnostic expects a single-Gaussian model")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")
    predictions = two_stage_gain_prediction_table(
        fitted, model_name, prediction_mode=prediction_mode,
        show_progress=False,
    )
    if "transition_type" not in predictions:
        raise KeyError("Predictions do not contain transition_type")
    events = predictions.loc[
        predictions["transition_type"].isin(transition_order)
    ].copy()
    events["standardized_endpoint_error"] = (
        events["endpoint_error_deg"] / events["residual_sigma_deg"]
    )
    radial_threshold = float(np.sqrt(-2.0 * np.log(0.05)))
    events["large_gaussian_residual"] = (
        events["standardized_endpoint_error"] > radial_threshold
    ).astype(float)
    events["gaussian_radial_tail_probability"] = np.exp(
        -0.5 * events["standardized_endpoint_error"] ** 2
    )
    day_summary = events.groupby(
        ["day_id", "transition_type"], observed=True, sort=False
    ).agg(
        n_saccades=("endpoint_error_deg", "size"),
        mean_endpoint_error_deg=("endpoint_error_deg", "mean"),
        mean_standardized_error=("standardized_endpoint_error", "mean"),
        large_residual_fraction=("large_gaussian_residual", "mean"),
    ).reset_index()
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - float(confidence)) / 2.0
    metrics = (
        "mean_endpoint_error_deg", "mean_standardized_error",
        "large_residual_fraction",
    )
    summary_rows = []
    for transition in transition_order:
        selected = day_summary.loc[
            day_summary["transition_type"].eq(transition)
        ]
        if selected.empty:
            continue
        row = {
            "transition_type": transition,
            "n_days": int(selected["day_id"].nunique()),
            "n_saccades": int(selected["n_saccades"].sum()),
        }
        for metric in metrics:
            values = selected[metric].to_numpy(float)
            draws = np.mean(
                values[rng.integers(0, len(values), size=(
                    int(n_bootstrap), len(values)
                ))], axis=1,
            )
            row[metric] = float(np.mean(values))
            row[f"{metric}_ci_lower"] = float(np.quantile(draws, alpha))
            row[f"{metric}_ci_upper"] = float(np.quantile(draws, 1.0 - alpha))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    pairwise_rows = []
    available = summary["transition_type"].tolist()
    for first_index, first in enumerate(available):
        for second in available[first_index + 1:]:
            paired = day_summary.loc[
                day_summary["transition_type"].isin((first, second))
            ].pivot(index="day_id", columns="transition_type", values=list(metrics))
            paired = paired.dropna(subset=[
                (metric, first) for metric in metrics
            ] + [(metric, second) for metric in metrics])
            if paired.empty:
                continue
            row = {
                "transition_a": first, "transition_b": second,
                "n_paired_days": int(len(paired)),
            }
            indices = rng.integers(
                0, len(paired), size=(int(n_bootstrap), len(paired))
            )
            for metric in metrics:
                difference = (
                    paired[(metric, first)] - paired[(metric, second)]
                ).to_numpy(float)
                draws = difference[indices].mean(axis=1)
                row[f"delta_{metric}_a_minus_b"] = float(difference.mean())
                row[f"{metric}_ci_lower"] = float(np.quantile(draws, alpha))
                row[f"{metric}_ci_upper"] = float(np.quantile(
                    draws, 1.0 - alpha
                ))
            pairwise_rows.append(row)
    return {
        "events": events, "day_summary": day_summary,
        "summary": summary, "pairwise": pd.DataFrame(pairwise_rows),
        "config": {
            "model_name": model_name, "prediction_mode": prediction_mode,
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap),
            "random_state": random_state,
            "transition_order": tuple(transition_order),
            "large_residual_threshold_sigma": radial_threshold,
        },
    }


def plot_dynamic_gain_residuals_by_transition(
    results_by_animal, *, animal_colors=None, show_day_points=True,
    remove_top_right_spines=True,
):
    """Plot day-balanced Gaussian residual size by transition and animal."""
    import matplotlib.pyplot as plt

    if not isinstance(results_by_animal, dict) or not results_by_animal:
        raise ValueError("results_by_animal must be a non-empty dictionary")
    animals = list(results_by_animal)
    default_colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    colors = {
        animal: (
            animal_colors.get(animal, default_colors[index % len(default_colors)])
            if animal_colors else default_colors[index % len(default_colors)]
        )
        for index, animal in enumerate(animals)
    }
    transition_order = list(dict.fromkeys(
        transition
        for result in results_by_animal.values()
        for transition in result["config"]["transition_order"]
        if transition in set(result["summary"]["transition_type"])
    ))
    figure, axes = plt.subplots(
        1, 2, figsize=(10.0, 4.2), constrained_layout=True
    )
    offsets = np.linspace(-0.16, 0.16, len(animals)) if len(animals) > 1 else [0.0]
    panels = (
        ("mean_standardized_error", "Mean endpoint residual (fitted σ)"),
        ("large_residual_fraction", "Residuals above Gaussian 95th percentile (%)"),
    )
    for axis, (metric, ylabel) in zip(axes, panels):
        for animal, offset in zip(animals, offsets):
            result = results_by_animal[animal]
            summary = result["summary"].set_index("transition_type")
            day = result["day_summary"]
            available = [item for item in transition_order if item in summary.index]
            positions = np.asarray([
                transition_order.index(item) for item in available
            ], float) + offset
            values = summary.loc[available, metric].to_numpy(float)
            lower = summary.loc[
                available, f"{metric}_ci_lower"
            ].to_numpy(float)
            upper = summary.loc[
                available, f"{metric}_ci_upper"
            ].to_numpy(float)
            scale = 100.0 if metric == "large_residual_fraction" else 1.0
            axis.errorbar(
                positions, values * scale,
                yerr=np.vstack([(values - lower) * scale, (upper - values) * scale]),
                fmt="o", ms=7, capsize=3, lw=1.5,
                color=colors[animal], label=animal,
            )
            if show_day_points:
                for position, transition in zip(positions, available):
                    points = day.loc[
                        day["transition_type"].eq(transition), metric
                    ].to_numpy(float) * scale
                    jitter = np.linspace(-0.035, 0.035, len(points))
                    axis.scatter(
                        position + jitter, points, s=15,
                        color=colors[animal], alpha=0.22, zorder=1,
                    )
        axis.set_xticks(
            np.arange(len(transition_order)),
            [item.title() for item in transition_order],
        )
        axis.set_ylabel(ylabel)
        axis.axhline(
            5.0 if metric == "large_residual_fraction" else 0.0,
            color="#777777", lw=1, ls="--",
        )
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    return figure, axes


def observed_tracking_bias_by_transition(
    fitted, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
    transition_order=("maintain", "switch", "loss", "ambiguous"),
):
    """Summarize model-free reward-directed endpoint bias by transition.

    Bias is the observed endpoint error relative to the tracked target,
    projected onto the tracked-target-to-reward direction. Positive values
    point toward reward. The summary first averages within day and transition,
    then gives every day equal weight.
    """
    if fitted.get("schema") != "two-stage-dynamic-gain-v1":
        raise ValueError("Expected a two-stage tracking gain result")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")
    events = _add_dynamic_geometry(fitted["events"]).reset_index(drop=True)
    tracked = events[["tracked_x", "tracked_y"]].to_numpy(float)
    reward = events[["reward_x", "reward_y"]].to_numpy(float)
    endpoint = events[["end_x", "end_y"]].to_numpy(float)
    reward_vector = reward - tracked
    reward_distance = np.linalg.norm(reward_vector, axis=1)
    valid = np.isfinite(reward_distance) & (reward_distance > 1e-12)
    reward_direction = np.full_like(reward_vector, np.nan)
    reward_direction[valid] = (
        reward_vector[valid] / reward_distance[valid, None]
    )
    bias = np.sum((endpoint - tracked) * reward_direction, axis=1)
    selected = events[["day_id", "transition_type"]].copy()
    selected["observed_tracking_bias_deg"] = bias
    selected = selected.loc[
        valid & selected["transition_type"].isin(transition_order)
    ].reset_index(drop=True)
    day_summary = selected.groupby(
        ["day_id", "transition_type"], observed=True, sort=False
    ).agg(
        n_saccades=("observed_tracking_bias_deg", "size"),
        mean_tracking_bias_deg=("observed_tracking_bias_deg", "mean"),
    ).reset_index()
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - float(confidence)) / 2.0
    rows = []
    for transition in transition_order:
        current = day_summary.loc[
            day_summary["transition_type"].eq(transition)
        ]
        if current.empty:
            continue
        values = current["mean_tracking_bias_deg"].to_numpy(float)
        draws = np.mean(
            values[rng.integers(
                0, len(values), size=(int(n_bootstrap), len(values))
            )], axis=1,
        )
        rows.append({
            "transition_type": transition,
            "n_days": int(current["day_id"].nunique()),
            "n_saccades": int(current["n_saccades"].sum()),
            "mean_tracking_bias_deg": float(values.mean()),
            "ci_lower": float(np.quantile(draws, alpha)),
            "ci_upper": float(np.quantile(draws, 1.0 - alpha)),
        })
    return {
        "events": selected, "day_summary": day_summary,
        "summary": pd.DataFrame(rows),
        "config": {
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap), "random_state": random_state,
            "transition_order": tuple(transition_order),
            "definition": (
                "observed endpoint minus tracked target, projected toward reward"
            ),
        },
    }


def plot_observed_tracking_bias_by_transition(
    results_by_animal, *, animal_colors=None, show_day_points=True,
    remove_top_right_spines=True,
):
    """Plot model-free, day-balanced tracking bias by transition type."""
    import matplotlib.pyplot as plt

    if not isinstance(results_by_animal, dict) or not results_by_animal:
        raise ValueError("results_by_animal must be a non-empty dictionary")
    animals = list(results_by_animal)
    default_colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    colors = {
        animal: (
            animal_colors.get(animal, default_colors[index % len(default_colors)])
            if animal_colors else default_colors[index % len(default_colors)]
        )
        for index, animal in enumerate(animals)
    }
    transition_order = list(dict.fromkeys(
        transition
        for result in results_by_animal.values()
        for transition in result["config"]["transition_order"]
        if transition in set(result["summary"]["transition_type"])
    ))
    figure, axis = plt.subplots(
        figsize=(6.8, 4.5), constrained_layout=True
    )
    offsets = np.linspace(-0.14, 0.14, len(animals)) if len(animals) > 1 else [0.0]
    for animal, offset in zip(animals, offsets):
        result = results_by_animal[animal]
        summary = result["summary"].set_index("transition_type")
        day = result["day_summary"]
        available = [item for item in transition_order if item in summary.index]
        positions = np.asarray([
            transition_order.index(item) for item in available
        ], float) + offset
        values = summary.loc[available, "mean_tracking_bias_deg"].to_numpy(float)
        lower = summary.loc[available, "ci_lower"].to_numpy(float)
        upper = summary.loc[available, "ci_upper"].to_numpy(float)
        axis.errorbar(
            positions, values,
            yerr=np.vstack([values - lower, upper - values]),
            fmt="o", ms=7, capsize=3, lw=1.5,
            color=colors[animal], label=animal, zorder=3,
        )
        if show_day_points:
            for position, transition in zip(positions, available):
                points = day.loc[
                    day["transition_type"].eq(transition),
                    "mean_tracking_bias_deg",
                ].to_numpy(float)
                jitter = np.linspace(-0.035, 0.035, len(points))
                axis.scatter(
                    position + jitter, points, s=16,
                    color=colors[animal], alpha=0.24, zorder=2,
                )
    axis.axhline(0, color="black", lw=1, ls="--")
    axis.set_xticks(
        np.arange(len(transition_order)),
        [transition.title() for transition in transition_order],
    )
    axis.set_ylabel("Observed reward-directed tracking bias (deg)")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    if remove_top_right_spines:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    return figure, axis


def plot_gain_predictions_vs_observed(
    predictions, *, gridsize=35,
    amplitude_prediction="residual_adjusted",
    remove_top_right_spines=True,
):
    """Plot held-out or in-sample displacement calibration in three panels."""
    import matplotlib.pyplot as plt

    amplitude_prediction = str(amplitude_prediction).strip().lower()
    amplitude_aliases = {
        "residual_adjusted": "residual_adjusted",
        "adjusted": "residual_adjusted", "expected": "residual_adjusted",
        "deterministic": "deterministic", "mean_vector": "deterministic",
    }
    if amplitude_prediction not in amplitude_aliases:
        raise ValueError(
            "amplitude_prediction must be residual_adjusted or deterministic"
        )
    amplitude_prediction = amplitude_aliases[amplitude_prediction]
    required = {
        "observed_dx", "observed_dy", "predicted_dx", "predicted_dy",
        "observed_amplitude", "predicted_amplitude", "sample_weight",
        "baseline_dx", "baseline_dy", "prediction_mode",
    }
    if amplitude_prediction == "residual_adjusted":
        required.add("residual_sigma_deg")
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            "predictions is missing columns: " + ", ".join(sorted(missing))
        )
    plot_predictions = predictions.copy()
    amplitude_title = "Deterministic amplitude"
    if amplitude_prediction == "residual_adjusted":
        plot_predictions["_plotted_predicted_amplitude"] = (
            _rice_mean_amplitude(
                predictions["predicted_dx"].to_numpy(float),
                predictions["predicted_dy"].to_numpy(float),
                predictions["residual_sigma_deg"].to_numpy(float),
            )
        )
        predicted_amplitude_column = "_plotted_predicted_amplitude"
        amplitude_title = "Expected amplitude"
    else:
        predicted_amplitude_column = "predicted_amplitude"
    panels = (
        ("predicted_dx", "observed_dx", "Horizontal displacement"),
        ("predicted_dy", "observed_dy", "Vertical displacement"),
        (predicted_amplitude_column, "observed_amplitude", amplitude_title),
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(13.5, 4.3), constrained_layout=True
    )
    for axis, (predicted_name, observed_name, title) in zip(axes, panels):
        predicted = plot_predictions[predicted_name].to_numpy(float)
        observed = plot_predictions[observed_name].to_numpy(float)
        finite = np.isfinite(predicted) & np.isfinite(observed)
        lower = float(min(predicted[finite].min(), observed[finite].min()))
        upper = float(max(predicted[finite].max(), observed[finite].max()))
        padding = max(0.03 * (upper - lower), 1e-3)
        lower, upper = lower - padding, upper + padding
        axis.hexbin(
            predicted[finite], observed[finite], gridsize=int(gridsize),
            mincnt=1, bins="log", cmap="Blues",
        )
        axis.plot([lower, upper], [lower, upper], "--", color="0.25", lw=1.2)
        axis.set_xlim(lower, upper); axis.set_ylim(lower, upper)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("Predicted (deg)")
        axis.set_ylabel("Observed (deg)")
        axis.set_title(title)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    weight = predictions["sample_weight"].to_numpy(float)
    observed = predictions[["observed_dx", "observed_dy"]].to_numpy(float)
    predicted = predictions[["predicted_dx", "predicted_dy"]].to_numpy(float)
    baseline = predictions[["baseline_dx", "baseline_dy"]].to_numpy(float)
    sse = float(np.sum(weight * np.sum((observed - predicted) ** 2, axis=1)))
    baseline_sse = float(np.sum(
        weight * np.sum((observed - baseline) ** 2, axis=1)
    ))
    summary = pd.DataFrame([{
        "prediction_mode": predictions["prediction_mode"].iloc[0],
        "n_saccades": int(len(predictions)),
        "r2_2d": 1 - sse / baseline_sse if baseline_sse > 0 else np.nan,
        "rmse_2d_deg": float(np.sqrt(sse / weight.sum())),
    }])
    figure.suptitle(
        f"{summary.loc[0, 'prediction_mode']} predictions: "
        f"2D R²={summary.loc[0, 'r2_2d']:.3f}, "
        f"RMSE={summary.loc[0, 'rmse_2d_deg']:.3f}°"
    )
    return figure, axes, summary


def _rice_mean_amplitude(predicted_dx, predicted_dy, sigma_deg):
    """Expected 2D amplitude for an isotropic Gaussian residual model."""
    predicted_dx = np.asarray(predicted_dx, dtype=float)
    predicted_dy = np.asarray(predicted_dy, dtype=float)
    sigma_deg = np.broadcast_to(
        np.asarray(sigma_deg, dtype=float), predicted_dx.shape
    )
    deterministic = np.hypot(predicted_dx, predicted_dy)
    expected = deterministic.copy()
    positive = np.isfinite(sigma_deg) & (sigma_deg > 1e-10)
    z = np.zeros_like(deterministic)
    z[positive] = (
        deterministic[positive] ** 2 / (4.0 * sigma_deg[positive] ** 2)
    )
    expected[positive] = (
        sigma_deg[positive] * np.sqrt(np.pi / 2.0)
        * (
            (1.0 + 2.0 * z[positive]) * i0e(z[positive])
            + 2.0 * z[positive] * i1e(z[positive])
        )
    )
    expected[~np.isfinite(deterministic) | ~np.isfinite(sigma_deg)] = np.nan
    return expected


def gain_mean_prediction_comparison(
    predictions, *, confidence=0.90, n_bootstrap=2000,
    random_state=2026, cluster_column="unit_id",
    amplitude_prediction="residual_adjusted",
):
    """Compare observed and predicted mean movements with cluster intervals.

    Complete stage-one units are resampled as paired clusters, retaining the
    observed/predicted correspondence and the prediction-table sample weights.
    If only one unit is present, rows are resampled instead.
    """
    amplitude_prediction = str(amplitude_prediction).strip().lower()
    aliases = {
        "residual_adjusted": "residual_adjusted",
        "adjusted": "residual_adjusted", "expected": "residual_adjusted",
        "deterministic": "deterministic", "mean_vector": "deterministic",
    }
    if amplitude_prediction not in aliases:
        raise ValueError(
            "amplitude_prediction must be residual_adjusted or deterministic"
        )
    amplitude_prediction = aliases[amplitude_prediction]
    required = {
        "observed_dx", "observed_dy", "predicted_dx", "predicted_dy",
        "observed_amplitude", "predicted_amplitude", "sample_weight",
    }
    if amplitude_prediction == "residual_adjusted":
        required.add("residual_sigma_deg")
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            "predictions is missing columns: " + ", ".join(sorted(missing))
        )
    confidence = float(confidence)
    n_bootstrap = int(n_bootstrap)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_bootstrap < 20:
        raise ValueError("n_bootstrap must be at least 20")
    predicted_amplitude = predictions["predicted_amplitude"].to_numpy(float)
    if amplitude_prediction == "residual_adjusted":
        predicted_amplitude = _rice_mean_amplitude(
            predictions["predicted_dx"].to_numpy(float),
            predictions["predicted_dy"].to_numpy(float),
            predictions["residual_sigma_deg"].to_numpy(float),
        )
    values = np.column_stack((
        predictions["observed_dx"].to_numpy(float),
        predictions["predicted_dx"].to_numpy(float),
        predictions["observed_dy"].to_numpy(float),
        predictions["predicted_dy"].to_numpy(float),
        predictions["observed_amplitude"].to_numpy(float),
        predicted_amplitude,
    ))
    weights = predictions["sample_weight"].to_numpy(float)
    finite = (
        np.all(np.isfinite(values), axis=1)
        & np.isfinite(weights) & (weights > 0)
    )
    if finite.sum() < 2:
        raise ValueError("Fewer than two finite prediction rows are available")
    values, weights = values[finite], weights[finite]
    if cluster_column in predictions and predictions.loc[finite, cluster_column].nunique() > 1:
        clusters = predictions.loc[finite, cluster_column].astype(str).to_numpy()
        bootstrap_unit = cluster_column
    else:
        clusters = np.arange(finite.sum()).astype(str)
        bootstrap_unit = "prediction_row"
    cluster_levels, cluster_codes = np.unique(clusters, return_inverse=True)
    weighted_sums = np.zeros((len(cluster_levels), values.shape[1]), float)
    weight_sums = np.zeros(len(cluster_levels), float)
    for cluster_index in range(len(cluster_levels)):
        selected = cluster_codes == cluster_index
        weight_sums[cluster_index] = weights[selected].sum()
        weighted_sums[cluster_index] = np.sum(
            weights[selected, None] * values[selected], axis=0
        )
    point = weighted_sums.sum(axis=0) / weight_sums.sum()
    rng = np.random.default_rng(random_state)
    draws = np.empty((n_bootstrap, values.shape[1]), float)
    for draw in range(n_bootstrap):
        sampled = rng.integers(0, len(cluster_levels), len(cluster_levels))
        denominator = weight_sums[sampled].sum()
        draws[draw] = weighted_sums[sampled].sum(axis=0) / denominator
    alpha = (1.0 - confidence) / 2.0
    intervals = np.quantile(draws, [alpha, 1.0 - alpha], axis=0)
    mean_rows, difference_rows = [], []
    for variable_index, variable in enumerate(
        ("horizontal", "vertical", "amplitude")
    ):
        observed_index = 2 * variable_index
        predicted_index = observed_index + 1
        for source, column_index in (
            ("observed", observed_index), ("predicted", predicted_index)
        ):
            mean_rows.append({
                "variable": variable, "source": source,
                "mean_deg": float(point[column_index]),
                "ci_lower": float(intervals[0, column_index]),
                "ci_upper": float(intervals[1, column_index]),
            })
        difference_draws = (
            draws[:, predicted_index] - draws[:, observed_index]
        )
        difference_interval = np.quantile(
            difference_draws, [alpha, 1.0 - alpha]
        )
        difference_rows.append({
            "variable": variable,
            "predicted_minus_observed_deg": float(
                point[predicted_index] - point[observed_index]
            ),
            "ci_lower": float(difference_interval[0]),
            "ci_upper": float(difference_interval[1]),
        })
    return {
        "schema": "gain-mean-prediction-comparison-v1",
        "config": {
            "confidence": confidence, "n_bootstrap": n_bootstrap,
            "random_state": random_state, "bootstrap_unit": bootstrap_unit,
            "n_clusters": int(len(cluster_levels)),
            "n_saccades": int(finite.sum()),
            "amplitude_prediction": amplitude_prediction,
        },
        "means": pd.DataFrame(mean_rows),
        "differences": pd.DataFrame(difference_rows),
    }


def _draw_gain_mean_prediction_comparison(
    axis, comparison, *, observed_color, predicted_color,
    remove_top_right_spines, title=None,
):
    if comparison.get("schema") != "gain-mean-prediction-comparison-v1":
        raise ValueError("Expected a gain mean-prediction comparison result")
    table = comparison["means"]
    config = comparison["config"]
    variables = ("horizontal", "vertical", "amplitude")
    labels = ("Horizontal", "Vertical", "Amplitude")
    positions = np.arange(len(variables), dtype=float)
    for source, offset, color, label in (
        ("observed", -0.10, observed_color, "Observed"),
        ("predicted", 0.10, predicted_color, "Predicted"),
    ):
        selected = table.loc[table["source"].eq(source)].set_index("variable")
        means = selected.loc[list(variables), "mean_deg"].to_numpy(float)
        lower = selected.loc[list(variables), "ci_lower"].to_numpy(float)
        upper = selected.loc[list(variables), "ci_upper"].to_numpy(float)
        axis.errorbar(
            positions + offset, means,
            yerr=np.vstack((means - lower, upper - means)),
            fmt="o", color=color, ecolor=color, markersize=7,
            elinewidth=1.7, capsize=3, label=label,
        )
    axis.axhline(0, color="0.75", lw=1, zorder=0)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Mean movement (deg)")
    axis.legend(frameon=False)
    if title is None:
        title = (
            f"Means with {100 * config['confidence']:.0f}% paired "
            f"{config['bootstrap_unit']} bootstrap intervals"
        )
    axis.set_title(title)
    if remove_top_right_spines:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    return axis


def plot_gain_mean_prediction_comparison(
    comparison, *, observed_color="0.2", predicted_color="#0072B2",
    remove_top_right_spines=True,
):
    """Plot observed and predicted movement means and bootstrap intervals."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.3), constrained_layout=True)
    _draw_gain_mean_prediction_comparison(
        axis, comparison, observed_color=observed_color,
        predicted_color=predicted_color,
        remove_top_right_spines=remove_top_right_spines,
    )
    return figure, axis, comparison["differences"].copy()


def plot_animal_gain_mean_prediction_comparisons(
    comparisons, *, observed_color="0.2", predicted_color="#0072B2",
    remove_top_right_spines=True, sharey=False,
):
    """Plot one panel per movement variable, grouping selected animals."""
    import matplotlib.pyplot as plt

    if not isinstance(comparisons, dict) or not comparisons:
        raise ValueError("comparisons must be a nonempty animal-result mapping")
    animals = list(comparisons)
    config = comparisons[animals[0]]["config"]
    variables = ("horizontal", "vertical", "amplitude")
    amplitude_title = (
        "Expected amplitude"
        if config.get("amplitude_prediction") == "residual_adjusted"
        else "Deterministic amplitude"
    )
    titles = ("Horizontal displacement", "Vertical displacement", amplitude_title)
    figure, axes = plt.subplots(
        1, len(variables), figsize=(13.5, 4.3),
        sharey=bool(sharey), squeeze=False, constrained_layout=True,
    )
    axes = axes.reshape(-1)
    difference_tables = []
    positions = np.arange(len(animals), dtype=float)
    for animal in animals:
        comparison = comparisons[animal]
        differences = comparison["differences"].copy()
        differences.insert(0, "animal", animal)
        difference_tables.append(differences)
    for axis, variable, title in zip(axes, variables, titles):
        for source, offset, color, label in (
            ("observed", -0.10, observed_color, "Observed"),
            ("predicted", 0.10, predicted_color, "Predicted"),
        ):
            rows = []
            for animal in animals:
                table = comparisons[animal]["means"]
                selected = table.loc[
                    table["variable"].eq(variable)
                    & table["source"].eq(source)
                ]
                if len(selected) != 1:
                    raise ValueError(
                        f"Expected one {source} {variable} row for {animal}"
                    )
                rows.append(selected.iloc[0])
            means = np.asarray([row["mean_deg"] for row in rows], float)
            lower = np.asarray([row["ci_lower"] for row in rows], float)
            upper = np.asarray([row["ci_upper"] for row in rows], float)
            axis.errorbar(
                positions + offset, means,
                yerr=np.vstack((means - lower, upper - means)),
                fmt="o", color=color, ecolor=color, markersize=7,
                elinewidth=1.7, capsize=3, label=label,
            )
        axis.axhline(0, color="0.75", lw=1, zorder=0)
        axis.set_xticks(
            positions, [str(animal).capitalize() for animal in animals]
        )
        axis.set_title(title)
        axis.set_ylabel("Mean movement (deg)")
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    figure.suptitle(
        f"Means with {100 * config['confidence']:.0f}% paired "
        f"{config['bootstrap_unit']} bootstrap intervals"
    )
    return figure, axes, pd.concat(difference_tables, ignore_index=True)


def gain_prediction_correlations(
    predictions, *, confidence=0.90, n_bootstrap=2000,
    random_state=2026, cluster_column="unit_id",
    amplitude_prediction="residual_adjusted",
):
    """Estimate one weighted observed/predicted correlation per fitted unit.

    The summary is an equal-unit Fisher-z mean. Confidence intervals resample
    those first-stage unit correlations, while within-unit correlations use
    the prediction-table sample weights.
    """
    amplitude_prediction = str(amplitude_prediction).strip().lower()
    aliases = {
        "residual_adjusted": "residual_adjusted",
        "adjusted": "residual_adjusted", "expected": "residual_adjusted",
        "deterministic": "deterministic", "mean_vector": "deterministic",
    }
    if amplitude_prediction not in aliases:
        raise ValueError(
            "amplitude_prediction must be residual_adjusted or deterministic"
        )
    amplitude_prediction = aliases[amplitude_prediction]
    required = {
        "observed_dx", "predicted_dx", "observed_dy", "predicted_dy",
        "observed_amplitude", "predicted_amplitude", "sample_weight",
    }
    if amplitude_prediction == "residual_adjusted":
        required.add("residual_sigma_deg")
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            "predictions is missing columns: " + ", ".join(sorted(missing))
        )
    confidence = float(confidence)
    n_bootstrap = int(n_bootstrap)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_bootstrap < 20:
        raise ValueError("n_bootstrap must be at least 20")
    predicted_amplitude = predictions["predicted_amplitude"].to_numpy(float)
    if amplitude_prediction == "residual_adjusted":
        predicted_amplitude = _rice_mean_amplitude(
            predictions["predicted_dx"].to_numpy(float),
            predictions["predicted_dy"].to_numpy(float),
            predictions["residual_sigma_deg"].to_numpy(float),
        )
    values = np.column_stack((
        predictions["observed_dx"].to_numpy(float),
        predictions["predicted_dx"].to_numpy(float),
        predictions["observed_dy"].to_numpy(float),
        predictions["predicted_dy"].to_numpy(float),
        predictions["observed_amplitude"].to_numpy(float),
        predicted_amplitude,
    ))
    weights = predictions["sample_weight"].to_numpy(float)
    finite = (
        np.all(np.isfinite(values), axis=1)
        & np.isfinite(weights) & (weights > 0)
    )
    if finite.sum() < 3:
        raise ValueError("Fewer than three finite prediction rows are available")
    values, weights = values[finite], weights[finite]
    if cluster_column in predictions:
        clusters = predictions.loc[finite, cluster_column].astype(str).to_numpy()
        bootstrap_unit = cluster_column
    else:
        clusters = np.arange(finite.sum()).astype(str)
        bootstrap_unit = "prediction_row"
    cluster_levels, cluster_codes = np.unique(clusters, return_inverse=True)

    # Per-cluster sufficient statistics: weight, wx, wy, wx2, wy2, wxy.
    variables = ("horizontal", "vertical", "amplitude")
    statistics = np.zeros((len(cluster_levels), len(variables), 6))
    for cluster_index in range(len(cluster_levels)):
        selected = cluster_codes == cluster_index
        weight = weights[selected]
        for variable_index in range(len(variables)):
            observed = values[selected, 2 * variable_index]
            predicted = values[selected, 2 * variable_index + 1]
            statistics[cluster_index, variable_index] = (
                weight.sum(), np.sum(weight * observed),
                np.sum(weight * predicted), np.sum(weight * observed ** 2),
                np.sum(weight * predicted ** 2),
                np.sum(weight * observed * predicted),
            )

    def correlations_from_statistics(sufficient):
        weight = sufficient[..., 0]
        mean_observed = sufficient[..., 1] / weight
        mean_predicted = sufficient[..., 2] / weight
        variance_observed = (
            sufficient[..., 3] / weight - mean_observed ** 2
        )
        variance_predicted = (
            sufficient[..., 4] / weight - mean_predicted ** 2
        )
        covariance = (
            sufficient[..., 5] / weight - mean_observed * mean_predicted
        )
        denominator = np.sqrt(
            np.maximum(variance_observed, 0)
            * np.maximum(variance_predicted, 0)
        )
        return np.divide(
            covariance, denominator,
            out=np.full_like(covariance, np.nan), where=denominator > 0,
        )

    unit_correlations = correlations_from_statistics(statistics)
    unit_counts = np.bincount(
        cluster_codes, minlength=len(cluster_levels)
    ).astype(int)
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence) / 2.0
    rows, unit_rows = [], []
    for variable_index, variable in enumerate(variables):
        for unit_index, unit_id in enumerate(cluster_levels):
            unit_rows.append({
                "unit_id": str(unit_id), "variable": variable,
                "n_saccades": int(unit_counts[unit_index]),
                "pearson_r": float(unit_correlations[
                    unit_index, variable_index
                ]),
            })
        finite_units = unit_correlations[:, variable_index]
        finite_units = finite_units[np.isfinite(finite_units)]
        clipped = np.clip(finite_units, -1 + 1e-10, 1 - 1e-10)
        fisher_z = np.arctanh(clipped)
        point = (
            float(np.tanh(np.mean(fisher_z))) if fisher_z.size else np.nan
        )
        if fisher_z.size > 1:
            draws = np.empty(n_bootstrap, float)
            for draw in range(n_bootstrap):
                sampled = rng.integers(0, fisher_z.size, fisher_z.size)
                draws[draw] = np.tanh(np.mean(fisher_z[sampled]))
            interval = np.quantile(draws, [alpha, 1.0 - alpha])
        else:
            interval = (np.nan, np.nan)
        rows.append({
            "variable": variable,
            "pearson_r": point,
            "ci_lower": float(interval[0]),
            "ci_upper": float(interval[1]),
            "n_units": int(fisher_z.size),
        })
    return {
        "schema": "gain-prediction-correlations-v1",
        "config": {
            "confidence": confidence, "n_bootstrap": n_bootstrap,
            "random_state": random_state, "bootstrap_unit": bootstrap_unit,
            "n_clusters": int(len(cluster_levels)),
            "n_saccades": int(finite.sum()),
            "amplitude_prediction": amplitude_prediction,
            "summary_method": "equal-unit Fisher-z mean",
        },
        "correlations": pd.DataFrame(rows),
        "unit_correlations": pd.DataFrame(unit_rows),
    }


def _draw_gain_prediction_correlations(
    axis, result, *, color, remove_top_right_spines, title=None,
):
    if result.get("schema") != "gain-prediction-correlations-v1":
        raise ValueError("Expected a gain-prediction correlation result")
    variables = ("horizontal", "vertical", "amplitude")
    labels = ("Horizontal", "Vertical", "Amplitude")
    table = result["correlations"].set_index("variable").loc[list(variables)]
    correlation = table["pearson_r"].to_numpy(float)
    lower = table["ci_lower"].to_numpy(float)
    upper = table["ci_upper"].to_numpy(float)
    positions = np.arange(len(variables), dtype=float)
    axis.errorbar(
        positions, correlation,
        yerr=np.vstack((correlation - lower, upper - correlation)),
        fmt="o", color=color, ecolor=color, markersize=7,
        elinewidth=1.7, capsize=3,
    )
    axis.axhline(0, color="0.65", lw=1, ls="--", zorder=0)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Observed–predicted Pearson r")
    axis.set_ylim(-1.0, 1.0)
    if title is not None:
        axis.set_title(title)
    if remove_top_right_spines:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    return axis


def plot_animal_gain_prediction_correlations(
    results, *, animal_colors=None, remove_top_right_spines=True,
    sharey=True,
):
    """Plot unit correlations and Fisher-z summaries by animal and variable."""
    import matplotlib.pyplot as plt

    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a nonempty animal-result mapping")
    animals = list(results)
    config = results[animals[0]]["config"]
    default_colors = {
        "kaki": "#0072B2", "lychee": "#D55E00",
    }
    if animal_colors is not None:
        default_colors.update(dict(animal_colors))
    colors = [
        default_colors.get(animal, "#0072B2") for animal in animals
    ]
    variables = ("horizontal", "vertical", "amplitude")
    amplitude_title = (
        "Expected amplitude"
        if config.get("amplitude_prediction") == "residual_adjusted"
        else "Deterministic amplitude"
    )
    titles = ("Horizontal displacement", "Vertical displacement", amplitude_title)
    figure, axes = plt.subplots(
        1, len(variables), figsize=(13.5, 4.3),
        sharey=bool(sharey), squeeze=False, constrained_layout=True,
    )
    axes = axes.reshape(-1)
    tables = []
    for animal in animals:
        table = results[animal]["correlations"].copy()
        table.insert(0, "animal", animal)
        tables.append(table)
    positions = np.arange(len(animals), dtype=float)
    for axis, variable, title in zip(axes, variables, titles):
        rows = []
        for animal in animals:
            selected = results[animal]["correlations"].loc[
                lambda table: table["variable"].eq(variable)
            ]
            if len(selected) != 1:
                raise ValueError(
                    f"Expected one {variable} correlation row for {animal}"
                )
            rows.append(selected.iloc[0])
        correlation = np.asarray([row["pearson_r"] for row in rows], float)
        lower = np.asarray([row["ci_lower"] for row in rows], float)
        upper = np.asarray([row["ci_upper"] for row in rows], float)
        for animal_index, animal in enumerate(animals):
            units = results[animal]["unit_correlations"].loc[
                lambda table: table["variable"].eq(variable)
            ]
            unit_values = units["pearson_r"].to_numpy(float)
            unit_values = unit_values[np.isfinite(unit_values)]
            offsets = (
                np.linspace(-0.11, 0.11, len(unit_values))
                if len(unit_values) > 1 else np.zeros(len(unit_values))
            )
            axis.scatter(
                animal_index + offsets, unit_values, s=24,
                color="0.65", alpha=0.75, zorder=2,
                label=(
                    "First-stage units"
                    if axis is axes[0] and animal_index == 0 else None
                ),
            )
            if np.isfinite(correlation[animal_index]):
                yerr = None
                if np.isfinite(lower[animal_index]) and np.isfinite(
                    upper[animal_index]
                ):
                    yerr = [[max(correlation[animal_index] - lower[animal_index], 0)],
                            [max(upper[animal_index] - correlation[animal_index], 0)]]
                axis.errorbar(
                    [animal_index], [correlation[animal_index]], yerr=yerr,
                    fmt="o", color=colors[animal_index],
                    ecolor=colors[animal_index], markersize=8,
                    elinewidth=1.8, capsize=3, zorder=3,
                    label=(
                        "Fisher-z mean"
                        if axis is axes[0] and animal_index == 0 else None
                    ),
                )
        axis.axhline(0, color="0.45", lw=1, zorder=0)
        axis.set_xticks(
            positions, [str(animal).capitalize() for animal in animals]
        )
        axis.set_ylabel("Observed–predicted Pearson r")
        axis.set_ylim(-1.0, 1.0)
        axis.set_title(title)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    figure.suptitle(
        f"Within-{config['bootstrap_unit']} Pearson correlations; "
        f"Fisher-z mean with {100 * config['confidence']:.0f}% unit-bootstrap CI"
    )
    return figure, axes, pd.concat(tables, ignore_index=True)


def plot_gain_single_trial_predictions(
    tracking_predictions=None, nontracking_predictions=None, *,
    episode_type="all", day=None, block=None, trial=None,
    random_state=2026, confidence=0.90, show_attractors=True,
    amplitude_prediction="residual_adjusted",
    remove_top_right_spines=True,
):
    """Plot observed and gain-model-predicted saccades in one trial.

    ``episode_type`` selects saccades whose presaccadic state is tracking,
    nontracking, or either. When no complete day/block/trial selection is
    supplied, one matching trial is sampled reproducibly with ``random_state``.
    The plot uses the saccade-level data retained in the fitted gain artifacts;
    it does not reconstruct the intervening continuous gaze samples.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    amplitude_prediction = str(amplitude_prediction).strip().lower()
    amplitude_aliases = {
        "residual_adjusted": "residual_adjusted",
        "adjusted": "residual_adjusted", "expected": "residual_adjusted",
        "deterministic": "deterministic", "mean_vector": "deterministic",
    }
    if amplitude_prediction not in amplitude_aliases:
        raise ValueError(
            "amplitude_prediction must be residual_adjusted or deterministic"
        )
    amplitude_prediction = amplitude_aliases[amplitude_prediction]
    episode_type = str(episode_type).strip().lower().replace("-", "")
    aliases = {
        "tracking": "tracking", "tracked": "tracking",
        "nontracking": "nontracking", "untracked": "nontracking",
        "all": "all",
    }
    if episode_type not in aliases:
        raise ValueError("episode_type must be tracking, nontracking, or all")
    episode_type = aliases[episode_type]
    required = {
        "day_id", "block", "trial", "start_time_s", "end_time_s",
        "start_x", "start_y", "end_x", "end_y",
        "predicted_end_x", "predicted_end_y", "residual_sigma_deg",
    }

    def prepare(table, source):
        if table is None:
            return None
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(
                f"{source}_predictions is missing columns: "
                + ", ".join(sorted(missing))
                + ". Regenerate it with two_stage_gain_prediction_table "
                "after reloading attract_lm."
            )
        result = table.copy()
        if "start_state" in result:
            state = pd.to_numeric(result["start_state"], errors="coerce")
            if source == "tracking":
                result = result.loc[state.isin((1, 2))].copy()
            else:
                result = result.loc[state.eq(3)].copy()
        result["prediction_source"] = source
        return result

    pieces = []
    if episode_type in {"tracking", "all"}:
        prepared = prepare(tracking_predictions, "tracking")
        if prepared is None:
            raise ValueError(
                "tracking_predictions is required for this episode_type"
            )
        pieces.append(prepared)
    if episode_type in {"nontracking", "all"}:
        prepared = prepare(nontracking_predictions, "nontracking")
        if prepared is None:
            raise ValueError(
                "nontracking_predictions is required for this episode_type"
            )
        pieces.append(prepared)
    available = pd.concat(pieces, ignore_index=True, sort=False)
    if available.empty:
        raise ValueError(f"No {episode_type} saccades are available")
    if day is not None:
        requested = str(day).strip().lower()
        day_match = available["day_id"].astype(str).str.lower().eq(requested)
        day_match |= available["day_id"].astype(str).str.lower().str.endswith(
            "_" + requested
        )
        if "date" in available:
            day_match |= available["date"].astype(str).str.lower().eq(requested)
        available = available.loc[day_match].copy()
    if block is not None:
        available = available.loc[
            pd.to_numeric(available["block"], errors="coerce").eq(int(block))
        ].copy()
    if trial is not None:
        available = available.loc[
            pd.to_numeric(available["trial"], errors="coerce").eq(int(trial))
        ].copy()
    if available.empty:
        raise ValueError(
            "No saccades matched the requested episode/day/block/trial filters"
        )

    trial_keys = available[["day_id", "block", "trial"]].drop_duplicates()
    selected_key = trial_keys.iloc[
        int(np.random.default_rng(random_state).integers(len(trial_keys)))
    ]
    selected = available.loc[
        available["day_id"].astype(str).eq(str(selected_key["day_id"]))
        & available["block"].eq(selected_key["block"])
        & available["trial"].eq(selected_key["trial"])
    ].copy()
    deduplication_columns = [
        column for column in ("day_id", "block", "trial", "event_id")
        if column in selected
    ]
    if len(deduplication_columns) == 4:
        selected = selected.drop_duplicates(
            deduplication_columns, keep="first"
        )
    selected = selected.sort_values(
        ["start_time_s", "end_time_s"], kind="stable"
    ).reset_index(drop=True)
    if selected.empty:
        raise ValueError("The selected trial has no matching saccades")

    figure, axes = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": (1, 1, 0.8)},
    )
    source_colors = {"tracking": "#0072B2", "nontracking": "#D55E00"}
    interval_z = float(norm.ppf(0.5 + float(confidence) / 2.0))
    labels_used = set()
    for _, row in selected.iterrows():
        source = row["prediction_source"]
        color = source_colors[source]
        start_time = float(row["start_time_s"])
        end_time = float(row["end_time_s"])
        for axis, coordinate in zip(axes[:2], ("x", "y")):
            observed_label = (
                "Observed saccade" if "observed" not in labels_used else None
            )
            predicted_key = f"predicted_{source}"
            predicted_label = (
                f"{source.capitalize()}-model prediction"
                if predicted_key not in labels_used else None
            )
            axis.plot(
                [start_time, end_time],
                [row[f"start_{coordinate}"], row[f"end_{coordinate}"]],
                color="0.15", lw=1.5, alpha=0.75,
                label=observed_label,
            )
            axis.plot(
                [start_time, end_time],
                [row[f"start_{coordinate}"],
                 row[f"predicted_end_{coordinate}"]],
                color=color, lw=1.7, ls="--", alpha=0.9,
                label=predicted_label,
            )
            if np.isfinite(row["residual_sigma_deg"]):
                axis.errorbar(
                    [end_time], [row[f"predicted_end_{coordinate}"]],
                    yerr=[[interval_z * row["residual_sigma_deg"]],
                          [interval_z * row["residual_sigma_deg"]]],
                    fmt="none", ecolor=color, elinewidth=0.8,
                    capsize=1.5, alpha=0.18,
                )
        labels_used.update(("observed", f"predicted_{source}"))

    end_time = selected["end_time_s"].to_numpy(float)
    observed_amplitude = np.hypot(
        selected["end_x"].to_numpy(float)
        - selected["start_x"].to_numpy(float),
        selected["end_y"].to_numpy(float)
        - selected["start_y"].to_numpy(float),
    )
    deterministic_amplitude = np.hypot(
        selected["predicted_end_x"].to_numpy(float)
        - selected["start_x"].to_numpy(float),
        selected["predicted_end_y"].to_numpy(float)
        - selected["start_y"].to_numpy(float),
    )
    expected_amplitude = _rice_mean_amplitude(
        selected["predicted_end_x"].to_numpy(float)
        - selected["start_x"].to_numpy(float),
        selected["predicted_end_y"].to_numpy(float)
        - selected["start_y"].to_numpy(float),
        selected["residual_sigma_deg"].to_numpy(float),
    )
    predicted_amplitude = deterministic_amplitude
    if amplitude_prediction == "residual_adjusted":
        predicted_amplitude = expected_amplitude
    selected["predicted_deterministic_amplitude"] = deterministic_amplitude
    selected["predicted_expected_amplitude"] = expected_amplitude
    selected["plotted_predicted_amplitude"] = predicted_amplitude
    axes[2].plot(
        end_time, observed_amplitude, "o-", color="0.15", ms=4,
        lw=1.2, label="Observed amplitude",
    )
    for source, rows in selected.groupby("prediction_source", sort=False):
        indices = rows.index.to_numpy(int)
        axes[2].plot(
            end_time[indices], predicted_amplitude[indices], "x--",
            color=source_colors[source], ms=5, lw=1.3,
            label=(
                f"{source.capitalize()}-model expected amplitude"
                if amplitude_prediction == "residual_adjusted"
                else f"{source.capitalize()}-model deterministic amplitude"
            ),
        )

    if show_attractors:
        attractor_specs = (
            ("reward", "Reward", "#00A651", "*"),
            ("tracked", "Tracked target", "#56B4E9", "o"),
            ("other", "Untracked target", "#E69F00", "o"),
            ("target1", "Target 1", "#56B4E9", "o"),
            ("target2", "Target 2", "#E69F00", "o"),
            ("center", "Screen center", "#EC008C", "+"),
        )
        for name, label, color, marker in attractor_specs:
            columns = (f"{name}_x", f"{name}_y")
            if not set(columns).issubset(selected.columns):
                continue
            finite = selected[list(columns)].notna().all(axis=1)
            if not finite.any():
                continue
            time = selected.loc[finite, "start_time_s"].to_numpy(float)
            for axis, coordinate in zip(axes[:2], ("x", "y")):
                axis.scatter(
                    time, selected.loc[finite, f"{name}_{coordinate}"],
                    s=24 if marker != "*" else 42, marker=marker,
                    color=color, alpha=0.65, linewidths=0.8,
                    label=label if axis is axes[0] else None,
                    zorder=3,
                )

    axes[0].set_ylabel("x position (deg)")
    axes[1].set_ylabel("y position (deg)")
    axes[2].set_ylabel("Saccade amplitude (deg)")
    axes[2].set_xlabel("Time in trial (s)")
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    axes[2].legend(frameon=False, ncol=3, fontsize=8)
    for axis in axes:
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    animal = (
        str(selected["animal"].iloc[0]) if "animal" in selected else "animal"
    )
    date = str(selected["date"].iloc[0]) if "date" in selected else str(
        selected_key["day_id"]
    )
    figure.suptitle(
        f"{animal}, {date}, block {selected_key['block']}, "
        f"trial {selected_key['trial']} — {episode_type} episodes "
        f"({len(selected)} saccades)"
    )
    selected.attrs["selection"] = {
        "day_id": str(selected_key["day_id"]),
        "block": selected_key["block"], "trial": selected_key["trial"],
        "episode_type": episode_type,
        "amplitude_prediction": amplitude_prediction,
    }
    return figure, axes, selected


def gain_posterior_predictive_quantiles(
    predictions, *, n_simulations=500, confidence=0.90,
    random_state=2026, quantile_probabilities=None,
):
    """Compare observed outcomes with plug-in posterior-predictive draws.

    Each draw adds independent Gaussian x/y residuals using the ``sigma_deg``
    estimated for the fold that generated that row's conditional prediction.
    The resulting distribution therefore includes variation in the predicted
    means across saccades and the fitted residual variation. It intentionally
    does not add parameter uncertainty around the fitted fold coefficients.
    """
    required = {
        "observed_dx", "observed_dy", "predicted_dx", "predicted_dy",
        "residual_sigma_deg", "prediction_mode",
    }
    missing = required.difference(predictions.columns)
    if missing:
        legacy_hint = (
            " Rerun two_stage_gain_prediction_table with the reloaded "
            "attract_lm module."
            if "residual_sigma_deg" in missing else ""
        )
        raise ValueError(
            "predictions is missing columns: "
            + ", ".join(sorted(missing)) + legacy_hint
        )
    n_simulations = int(n_simulations)
    confidence = float(confidence)
    if n_simulations < 2:
        raise ValueError("n_simulations must be at least 2")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if quantile_probabilities is None:
        quantile_probabilities = np.linspace(0.01, 0.99, 99)
    probabilities = np.asarray(quantile_probabilities, dtype=float)
    if (probabilities.ndim != 1 or len(probabilities) < 2
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities <= 0) or np.any(probabilities >= 1)
            or np.any(np.diff(probabilities) <= 0)):
        raise ValueError(
            "quantile_probabilities must be a strictly increasing 1D array "
            "with values between 0 and 1"
        )

    observed_dx = predictions["observed_dx"].to_numpy(float)
    observed_dy = predictions["observed_dy"].to_numpy(float)
    predicted_dx = predictions["predicted_dx"].to_numpy(float)
    predicted_dy = predictions["predicted_dy"].to_numpy(float)
    residual_sigma = predictions["residual_sigma_deg"].to_numpy(float)
    finite = (
        np.isfinite(observed_dx) & np.isfinite(observed_dy)
        & np.isfinite(predicted_dx) & np.isfinite(predicted_dy)
        & np.isfinite(residual_sigma) & (residual_sigma >= 0)
    )
    if finite.sum() < 2:
        raise ValueError("Fewer than two finite prediction rows are available")
    observed_dx, observed_dy = observed_dx[finite], observed_dy[finite]
    predicted_dx, predicted_dy = predicted_dx[finite], predicted_dy[finite]
    residual_sigma = residual_sigma[finite]

    observed = {
        "horizontal": observed_dx,
        "vertical": observed_dy,
        "amplitude": np.hypot(observed_dx, observed_dy),
    }
    draw_quantiles = {
        name: np.empty((n_simulations, len(probabilities)), dtype=float)
        for name in observed
    }
    draw_sd = {
        name: np.empty(n_simulations, dtype=float) for name in observed
    }
    draw_width = {
        name: np.empty(n_simulations, dtype=float) for name in observed
    }
    alpha = (1.0 - confidence) / 2.0
    rng = np.random.default_rng(random_state)
    for draw in range(n_simulations):
        simulated_dx = predicted_dx + rng.normal(0.0, residual_sigma)
        simulated_dy = predicted_dy + rng.normal(0.0, residual_sigma)
        simulated = {
            "horizontal": simulated_dx,
            "vertical": simulated_dy,
            "amplitude": np.hypot(simulated_dx, simulated_dy),
        }
        for name, values in simulated.items():
            draw_quantiles[name][draw] = np.quantile(values, probabilities)
            draw_sd[name][draw] = np.std(values, ddof=1)
            limits = np.quantile(values, [alpha, 1.0 - alpha])
            draw_width[name][draw] = limits[1] - limits[0]

    quantile_rows = []
    dispersion_rows = []
    for name, values in observed.items():
        observed_quantiles = np.quantile(values, probabilities)
        quantile_interval = np.quantile(
            draw_quantiles[name], [alpha, 0.5, 1.0 - alpha], axis=0,
        )
        for probability, observed_value, lower, median, upper in zip(
            probabilities, observed_quantiles, *quantile_interval
        ):
            quantile_rows.append({
                "variable": name,
                "quantile_probability": probability,
                "observed": observed_value,
                "predictive_median": median,
                "ci_lower": lower,
                "ci_upper": upper,
            })
        observed_sd = float(np.std(values, ddof=1))
        observed_limits = np.quantile(values, [alpha, 1.0 - alpha])
        observed_width = float(observed_limits[1] - observed_limits[0])
        sd_interval = np.quantile(
            draw_sd[name], [alpha, 0.5, 1.0 - alpha]
        )
        width_interval = np.quantile(
            draw_width[name], [alpha, 0.5, 1.0 - alpha]
        )
        dispersion_rows.append({
            "variable": name,
            "observed_sd": observed_sd,
            "predictive_sd_median": float(sd_interval[1]),
            "predictive_sd_ci_lower": float(sd_interval[0]),
            "predictive_sd_ci_upper": float(sd_interval[2]),
            "sd_ratio_predicted_to_observed": (
                float(sd_interval[1] / observed_sd)
                if observed_sd > 0 else np.nan
            ),
            "observed_central_width": observed_width,
            "predictive_central_width_median": float(width_interval[1]),
            "predictive_central_width_ci_lower": float(width_interval[0]),
            "predictive_central_width_ci_upper": float(width_interval[2]),
            "central_width_ratio_predicted_to_observed": (
                float(width_interval[1] / observed_width)
                if observed_width > 0 else np.nan
            ),
        })
    return {
        "schema": "gain-posterior-predictive-quantiles-v1",
        "config": {
            "prediction_mode": str(predictions["prediction_mode"].iloc[0]),
            "n_observations": int(finite.sum()),
            "n_simulations": n_simulations,
            "confidence": confidence,
            "random_state": random_state,
            "parameter_uncertainty_included": False,
        },
        "quantiles": pd.DataFrame(quantile_rows),
        "dispersion": pd.DataFrame(dispersion_rows),
    }


def plot_gain_posterior_predictive_quantiles(
    predictive_check, *, remove_top_right_spines=True,
):
    """Plot observed and predictive distributions with central-range markers."""
    import matplotlib.pyplot as plt

    if predictive_check.get("schema") != (
        "gain-posterior-predictive-quantiles-v1"
    ):
        raise ValueError("Expected a gain posterior-predictive quantile result")
    quantiles = predictive_check["quantiles"]
    config = predictive_check["config"]
    panels = (
        ("horizontal", "Horizontal displacement", "Displacement (deg)"),
        ("vertical", "Vertical displacement", "Displacement (deg)"),
        ("amplitude", "Amplitude", "Amplitude (deg)"),
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(13.5, 4.3), constrained_layout=True
    )
    alpha = (1.0 - float(config["confidence"])) / 2.0
    for panel_index, (axis, (variable, title, ylabel)) in enumerate(
        zip(axes, panels)
    ):
        table = quantiles.loc[quantiles["variable"] == variable]
        probability = table["quantile_probability"].to_numpy(float)
        predictive = table["predictive_median"].to_numpy(float)
        observed = table["observed"].to_numpy(float)
        axis.plot(
            probability, predictive,
            color="#0072B2", lw=2.0,
            label="Predictive distribution" if panel_index == 0 else None,
        )
        axis.plot(
            probability, observed,
            color="0.15", lw=2.0,
            label="Observed distribution" if panel_index == 0 else None,
        )
        predictive_limits = np.interp(
            [alpha, 1.0 - alpha], probability, predictive
        )
        observed_limits = np.interp(
            [alpha, 1.0 - alpha], probability, observed
        )
        for x_position, limits, color, marker_label in (
            (
                1.025, predictive_limits, "#0072B2",
                f"Predictive central {100 * config['confidence']:.0f}%",
            ),
            (
                1.070, observed_limits, "0.15",
                f"Observed central {100 * config['confidence']:.0f}%",
            ),
        ):
            axis.plot(
                [x_position, x_position], limits, color=color, lw=2.0,
                solid_capstyle="butt",
                label=marker_label if panel_index == 0 else None,
            )
            axis.plot(
                [x_position], [limits[0]], marker="_", color=color,
                markersize=7, markeredgewidth=2.0,
            )
            axis.plot(
                [x_position], [limits[1]], marker="_", color=color,
                markersize=7, markeredgewidth=2.0,
            )
        axis.set_xlim(0.0, 1.10)
        axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axis.set_xlabel("Quantile")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    figure.suptitle(
        f"{config['prediction_mode']} predictive distributions "
        f"({config['n_observations']:,} saccades)"
    )
    return figure, axes, predictive_check["dispersion"].copy()


def plot_nontracking_gain_parameters(
    fitted, model_name, *, panels=("weights", "distance", "coherence", "gain"),
    strength_scale="relative", strength_style="points",
    strength_colors=None, show_strength_errorbars=True,
    remove_top_right_spines=True,
):
    """Plot symmetric-target nontracking gain estimates and unit variation.

    ``strength_scale='relative'`` plots normalized softmax weights at centered
    predictors. ``'pull_deg'`` plots each component's mean modeled displacement
    magnitude, gain * weight * distance, in degrees per saccade. The strength
    panel can use ``strength_style='points'`` or ``'bars'``; bars retain the
    gray stage-one unit points.
    """
    import matplotlib.pyplot as plt

    if fitted.get("schema") != "two-stage-nontracking-gain-v1":
        raise ValueError("Expected a two-stage nontracking gain result")
    if model_name not in fitted["fits"]:
        raise KeyError(
            f"Unknown model {model_name!r}; available: "
            + ", ".join(fitted["fits"])
        )
    strength_scale = str(strength_scale).strip().lower()
    if strength_scale not in {"relative", "pull_deg"}:
        raise ValueError("strength_scale must be relative or pull_deg")
    strength_style = str(strength_style).strip().lower()
    if strength_style not in {"points", "bars"}:
        raise ValueError("strength_style must be points or bars")
    strength_colors = {
        **GAIN_STRENGTH_COLORS,
        **({} if strength_colors is None else dict(strength_colors)),
    }
    panels = tuple(panels)
    allowed = {"weights", "distance", "coherence", "gain"}
    if not panels or len(set(panels)) != len(panels) or set(panels) - allowed:
        raise ValueError(
            "panels must contain unique values from weights, distance, "
            "coherence, and gain"
        )
    fit = fitted["fits"][model_name]
    specification = fitted["config"]["model_specifications"][model_name]
    summary = fitted["parameter_summary"].loc[
        lambda frame: frame["model"].eq(model_name)
    ].set_index("parameter")
    units = fitted["unit_parameters"].loc[
        lambda frame: frame["model"].eq(model_name)
    ].pivot(index="unit_id", columns="parameter", values="estimate")
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.5 * len(panels), 4.2),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    panel_axes = dict(zip(panels, axes))

    def points(axis, names, labels, estimates=None):
        if estimates is None:
            estimates = summary.reindex(names)["estimate"].to_numpy(float)
        for position, name in enumerate(names):
            values = (
                units[name].dropna().to_numpy(float)
                if name in units else np.array([], float)
            )
            axis.scatter(
                position + np.linspace(-0.10, 0.10, len(values)), values,
                s=23, color="#888888", alpha=0.6, zorder=2,
            )
        axis.plot(
            np.arange(len(names)), np.asarray(estimates, float), "o",
            color="#0072B2", ms=8, linestyle="none", zorder=3,
        )
        axis.set_xticks(
            np.arange(len(names)), labels, rotation=20, ha="right"
        )

    components = ("target1", "target2", "reward", "center")
    aggregate_logits = np.asarray([
        0.0, 0.0, summary.loc["alpha_reward", "estimate"],
        summary.loc["alpha_center", "estimate"],
    ], float)
    aggregate_weights = np.exp(aggregate_logits - aggregate_logits.max())
    aggregate_weights /= aggregate_weights.sum()
    unit_weights = []
    for _, row in units.iterrows():
        values = row.reindex(["alpha_reward", "alpha_center"]).to_numpy(float)
        if np.all(np.isfinite(values)):
            logits = np.r_[0.0, 0.0, values]
            probabilities = np.exp(logits - logits.max())
            unit_weights.append(probabilities / probabilities.sum())
    if "weights" in panel_axes:
        axis = panel_axes["weights"]
        if strength_scale == "pull_deg":
            (pull_components, unit_weights_array, aggregate_weights,
             aggregate_sem) = (
                _two_stage_gain_component_pull(
                    fitted, model_name, nontracking=True
                )
            )
            if tuple(pull_components) != components:
                raise ValueError("Unexpected nontracking attractor ordering")
        else:
            unit_weights_array = np.asarray(unit_weights)
            unit_counts = fitted["unit_scores"].loc[
                lambda frame: frame["model"].eq(model_name)
            ].drop_duplicates("unit_id").set_index("unit_id")["n_saccades"]
            aggregate_sem = _weighted_stage_two_sem(
                unit_weights_array, unit_counts.reindex(units.index).to_numpy(float)
            )
        for position in range(len(components)):
            values = (
                unit_weights_array[:, position]
                if len(unit_weights_array) else np.array([], float)
            )
            axis.scatter(
                position + np.linspace(-0.10, 0.10, len(values)), values,
                s=23, color="#888888", alpha=0.6, zorder=3,
            )
        if strength_style == "bars":
            axis.bar(
                np.arange(len(components)), aggregate_weights,
                color=[strength_colors[name] for name in components],
                alpha=0.8, zorder=1,
                yerr=(aggregate_sem if show_strength_errorbars else None),
                capsize=4, error_kw={"color": "black", "lw": 1.2},
            )
        else:
            axis.scatter(
                np.arange(len(components)), aggregate_weights,
                c=[strength_colors[name] for name in components],
                s=64, zorder=4,
            )
        axis.set_xticks(
            np.arange(len(components)), components, rotation=20, ha="right"
        )
        if strength_scale == "pull_deg":
            axis.set_ylabel("Model-attributed pull (deg per saccade)")
            axis.set_title("Absolute pull")
        else:
            axis.set_ylabel("Attractor weight at centered predictors")
            axis.set_title("Weights")

    if "distance" in panel_axes:
        axis = panel_axes["distance"]
        distance_names = (
            [
                "beta_linear_per_deg_target_shared",
                "beta_linear_per_deg_reward",
                "beta_linear_per_deg_center",
            ] if specification["form"] == "linear" else []
        )
        if distance_names:
            points(axis, distance_names, ("targets", "reward", "center"))
            axis.axhline(0, color="black", ls="--", lw=1)
            axis.set_ylabel("Log-weight change per degree")
        else:
            axis.text(
                0.5, 0.5, "Constant across distance", ha="center",
                va="center", transform=axis.transAxes,
            )
            axis.set_xticks([]); axis.set_yticks([])
        axis.set_title("Distance moderation")

    if "coherence" in panel_axes:
        axis = panel_axes["coherence"]
        coherence_names = (
            ["gamma_coherence_sd_reward", "gamma_coherence_sd_center"]
            if specification["coherence_moderation"] else []
        )
        if coherence_names:
            points(axis, coherence_names, ("reward", "center"))
            axis.axhline(0, color="black", ls="--", lw=1)
            axis.set_ylabel("Log-weight change per coherence SD")
        else:
            axis.text(
                0.5, 0.5, "No coherence moderation", ha="center",
                va="center", transform=axis.transAxes,
            )
            axis.set_xticks([]); axis.set_yticks([])
        axis.set_title("Coherence moderation vs targets")

    if "gain" in panel_axes:
        axis = panel_axes["gain"]
        points(axis, ["gain"], ["gain"], estimates=[fit["gain"]])
        axis.axhline(1, color="black", ls="--", lw=1)
        axis.set_ylabel("Movement gain")
        axis.set_title("Gain")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return figure, axes


def plot_dynamic_gain_parameters(
    fitted, model_name, *, panels=("weights", "distance", "coherence", "gain"),
    strength_scale="relative", strength_style="points",
    strength_colors=None, show_strength_errorbars=True,
    remove_top_right_spines=True, attractor_labels=None,
):
    """Plot stage-two gain-model parameters with stage-one units in gray.

    ``strength_scale='relative'`` plots normalized softmax weights at centered
    predictors. ``'pull_deg'`` plots each component's mean modeled displacement
    magnitude, gain * weight * distance, in degrees per saccade. The strength
    panel can use ``strength_style='points'`` or ``'bars'``; bars retain the
    gray stage-one unit points.
    """
    import matplotlib.pyplot as plt

    if fitted.get("schema") != "two-stage-dynamic-gain-v1":
        raise ValueError("Expected a two-stage dynamic gain result")
    if model_name not in fitted["fits"]:
        raise KeyError(
            f"Unknown model {model_name!r}; available: "
            + ", ".join(fitted["fits"])
        )
    strength_scale = str(strength_scale).strip().lower()
    if strength_scale not in {"relative", "pull_deg"}:
        raise ValueError("strength_scale must be relative or pull_deg")
    strength_style = str(strength_style).strip().lower()
    if strength_style not in {"points", "bars"}:
        raise ValueError("strength_style must be points or bars")
    strength_colors = {
        **GAIN_STRENGTH_COLORS,
        **({} if strength_colors is None else dict(strength_colors)),
    }
    attractor_labels = {
        **{name: name for name in _DYNAMIC_ATTRACTORS},
        **({} if attractor_labels is None else dict(attractor_labels)),
    }
    panels = tuple(panels)
    allowed = {"weights", "distance", "coherence", "gain"}
    if not panels or len(set(panels)) != len(panels) or set(panels) - allowed:
        raise ValueError(
            "panels must contain unique values from weights, distance, "
            "coherence, and gain"
        )
    fit = fitted["fits"][model_name]
    specification = fitted["config"]["model_specifications"][model_name]
    active = tuple(specification["active_attractors"])
    summary = fitted["parameter_summary"].loc[
        lambda frame: frame["model"].eq(model_name)
    ].set_index("parameter")
    units = fitted["unit_parameters"].loc[
        lambda frame: frame["model"].eq(model_name)
    ].pivot(index="unit_id", columns="parameter", values="estimate")
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.5 * len(panels), 4.2),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    panel_axes = dict(zip(panels, axes))

    def points(axis, names, labels, estimates=None):
        if estimates is None:
            estimates = summary.reindex(names)["estimate"].to_numpy(float)
        estimates = np.asarray(estimates, float)
        for position, name in enumerate(names):
            values = (
                units[name].dropna().to_numpy(float)
                if name in units else np.array([], float)
            )
            offsets = np.linspace(-0.10, 0.10, len(values))
            axis.scatter(
                position + offsets, values, s=23, color="#888888",
                alpha=0.6, zorder=2,
            )
        axis.plot(
            np.arange(len(names)), estimates, "o", color="#0072B2",
            ms=8, linestyle="none", zorder=3,
        )
        axis.set_xticks(
            np.arange(len(names)), labels, rotation=20, ha="right"
        )

    alpha_names = [f"alpha_{name}" for name in active[1:]]
    alpha = np.r_[
        0.0, summary.reindex(alpha_names)["estimate"].to_numpy(float)
    ]
    weight_estimate = np.exp(alpha - np.max(alpha))
    weight_estimate /= weight_estimate.sum()
    unit_weights = []
    for _, row in units.iterrows():
        values = row.reindex(alpha_names).to_numpy(float)
        if np.all(np.isfinite(values)):
            logits = np.r_[0.0, values]
            probabilities = np.exp(logits - np.max(logits))
            unit_weights.append(probabilities / probabilities.sum())
    if "weights" in panel_axes:
        axis = panel_axes["weights"]
        if strength_scale == "pull_deg":
            (pull_active, plotted_units, plotted_estimate,
             plotted_sem) = (
                _two_stage_gain_component_pull(
                    fitted, model_name, nontracking=False
                )
            )
            if tuple(pull_active) != active:
                raise ValueError("Unexpected tracking attractor ordering")
        else:
            plotted_units = np.asarray(unit_weights)
            plotted_estimate = weight_estimate
            unit_counts = fitted["unit_scores"].loc[
                lambda frame: frame["model"].eq(model_name)
            ].drop_duplicates("unit_id").set_index("unit_id")["n_saccades"]
            plotted_sem = _weighted_stage_two_sem(
                plotted_units, unit_counts.reindex(units.index).to_numpy(float)
            )
        for position in range(len(active)):
            values = (
                plotted_units[:, position]
                if len(plotted_units) else np.array([], float)
            )
            offsets = np.linspace(-0.10, 0.10, len(values))
            axis.scatter(
                position + offsets, values, s=23, color="#888888",
                alpha=0.6, zorder=3,
            )
        if strength_style == "bars":
            axis.bar(
                np.arange(len(active)), plotted_estimate,
                color=[strength_colors[name] for name in active],
                alpha=0.8, zorder=1,
                yerr=(plotted_sem if show_strength_errorbars else None),
                capsize=4, error_kw={"color": "black", "lw": 1.2},
            )
        else:
            axis.scatter(
                np.arange(len(active)), plotted_estimate,
                c=[strength_colors[name] for name in active],
                s=64, zorder=4,
            )
        axis.set_xticks(
            np.arange(len(active)),
            [attractor_labels.get(name, name) for name in active],
            rotation=20, ha="right"
        )
        if strength_scale == "pull_deg":
            axis.set_ylabel("Model-attributed pull (deg per saccade)")
            axis.set_title("Absolute pull")
        else:
            axis.set_ylabel("Attractor weight at centered predictors")
            axis.set_title("Weights")

    if "distance" in panel_axes:
        axis = panel_axes["distance"]
        distance_names = [
            f"beta_linear_per_deg_{name}" for name in active
        ] if specification["form"] == "linear" else []
        if distance_names:
            points(
                axis, distance_names,
                [attractor_labels.get(name, name) for name in active],
            )
            axis.axhline(0, color="black", ls="--", lw=1)
            axis.set_ylabel("Log-weight change per degree")
        else:
            axis.text(
                0.5, 0.5, "Constant across distance", ha="center",
                va="center", transform=axis.transAxes,
            )
            axis.set_xticks([]); axis.set_yticks([])
        axis.set_title("Distance moderation")

    if "coherence" in panel_axes:
        axis = panel_axes["coherence"]
        coherence_names = [
            f"gamma_coherence_sd_{name}" for name in active[1:]
        ] if specification["coherence_moderation"] else []
        if coherence_names:
            points(
                axis, coherence_names,
                [attractor_labels.get(name, name) for name in active[1:]],
            )
            axis.axhline(0, color="black", ls="--", lw=1)
            axis.set_ylabel("Log-weight change per coherence SD")
        else:
            axis.text(
                0.5, 0.5, "No coherence moderation", ha="center",
                va="center", transform=axis.transAxes,
            )
            axis.set_xticks([]); axis.set_yticks([])
        axis.set_title("Coherence moderation vs tracked")

    if "gain" in panel_axes:
        axis = panel_axes["gain"]
        points(axis, ["gain"], ["gain"], estimates=[fit["gain"]])
        axis.axhline(1, color="black", ls="--", lw=1)
        axis.set_ylabel("Movement gain")
        axis.set_title("Gain")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return figure, axes


def compare_two_stage_block_dynamic_attractor_models(
    fitted, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Backward-compatible alias for the general two-stage comparison."""
    return compare_two_stage_dynamic_attractor_models(
        fitted, confidence=confidence, n_bootstrap=n_bootstrap,
        random_state=random_state,
    )


def compare_two_stage_day_dynamic_attractor_models(
    fitted, *, confidence=0.95, n_bootstrap=10000, random_state=2026,
):
    """Compare day-unit two-stage candidates using paired day bootstrap."""
    if fitted.get("config", {}).get("stage_one_unit") != "day":
        raise ValueError("Expected a day-unit two-stage result")
    return compare_two_stage_dynamic_attractor_models(
        fitted, confidence=confidence, n_bootstrap=n_bootstrap,
        random_state=random_state,
    )


def dynamic_attractor_explorer_fit(fitted, model_name):
    """Build an interactive-fit view from pooled or two-stage estimates."""
    schema = fitted.get("schema")
    supported_schemas = {
        "pooled-dynamic-attractor-v1",
        "two-stage-dynamic-attractor-v1",
        "two-stage-block-dynamic-attractor-v1",
    }
    if schema not in supported_schemas:
        raise ValueError(
            "Expected a pooled or two-stage dynamic-attractor result"
        )
    specifications = fitted["config"]["model_specifications"]
    if model_name not in specifications:
        available = ", ".join(specifications)
        raise KeyError(
            f"Unknown model {model_name!r}; choose from {available}"
        )
    specification = specifications[model_name]
    active = tuple(specification["active_attractors"])
    form = specification["form"]
    if schema == "pooled-dynamic-attractor-v1":
        selected_fit = fitted["fits"][model_name]
        basis_info = selected_fit["basis_info"]
        parameters = selected_fit["parameters"][
            ["parameter", "estimate"]
        ].copy().reset_index(drop=True)
        coefficient_source = "single pooled fit across all eligible saccades"
        basis_reference = "all eligible saccades for the selected animal"
    else:
        events = _add_dynamic_geometry(fitted["events"]).reset_index(drop=True)
        distances = events[[
            f"dynamic_distance_{name}_deg" for name in active
        ]].to_numpy(float)
        sample_weight = _dynamic_sample_weights(
            events, fitted["config"].get("weighting", "saccade")
        )
        _, basis_info = _dynamic_distance_basis(
            distances, sample_weight, form
        )
        parameters = fitted["parameter_summary"].loc[
            lambda frame: frame["model"].eq(model_name),
            ["parameter", "estimate"],
        ].reset_index(drop=True)
        coefficient_source = "sample-weighted stage-two unit estimates"
        basis_reference = "all eligible saccades for the selected animal"
    return {
        "schema": "dynamic-attractor-explorer-fit-v1",
        "model_name": model_name, "form": form,
        "active_attractors": active, "parameters": parameters,
        "parameter_lookup": parameters.set_index("parameter")[
            "estimate"
        ].to_dict(),
        "basis_info": basis_info,
        "basis_reference": basis_reference,
        "coefficient_source": coefficient_source,
    }


def nontracking_dynamic_attractor_explorer_fit(fitted, model_name):
    """Build an explorer view with symmetric target-1/target-2 coefficients."""
    if model_name not in fitted.get("fits", {}):
        available = ", ".join(fitted.get("fits", {}))
        raise KeyError(f"Unknown model {model_name!r}; choose from {available}")
    fit = fitted["fits"][model_name]
    form = fit["form"]
    if form == "spline":
        raise ValueError("The interactive explorer does not support splines")
    components = ["target1", "target2", "reward"]
    if fit.get("include_center", True):
        components.append("center")
    source = {
        "target1": "target_shared", "target2": "target_shared",
        "reward": "reward", "center": "center",
    }
    lookup = fit["parameter_lookup"]
    rows = [{
        "parameter": f"alpha_{component}",
        "estimate": lookup[f"alpha_{source[component]}"],
    } for component in components]
    beta_label = {
        "constant": None, "linear": "linear_per_deg",
        "log": "log1p_distance", "saturating": "saturating",
    }[form]
    if beta_label is not None:
        rows.extend({
            "parameter": f"beta_{beta_label}_{component}",
            "estimate": lookup[f"beta_{beta_label}_{source[component]}"],
        } for component in components)
    basis = {"form": form}
    source_basis = fit["basis_info"]
    for key in ("center", "scale", "feature_center"):
        if all(key in source_basis[source[name]] for name in components):
            basis[key] = np.asarray([
                np.asarray(source_basis[source[name]][key]).reshape(-1)[0]
                for name in components
            ])
    parameters = pd.DataFrame(rows)
    model_type = fitted.get("config", {}).get("model_type", "pooled")
    return {
        "schema": "dynamic-attractor-explorer-fit-v1",
        "model_name": model_name, "form": form,
        "active_attractors": tuple(components), "parameters": parameters,
        "parameter_lookup": parameters.set_index("parameter")["estimate"].to_dict(),
        "basis_info": basis,
        "basis_reference": "all stable nontracking saccades",
        "coefficient_source": (
            "single pooled fit" if model_type == "pooled"
            else "sample-weighted stage-two estimates"
        ),
    }


def two_stage_dynamic_attractor_explorer_fit(fitted, model_name):
    """Backward-compatible alias for the general explorer-fit builder."""
    return dynamic_attractor_explorer_fit(fitted, model_name)


def plot_two_stage_dynamic_attractor_parameters(
    fitted, model_name, *, distance_style="points", weight_style="bars",
    bar_variability="sd", bar_show_points=True,
    panels=("distance", "weights", "comparison"),
    distance_attractors=None, distance_point_size=10,
    remove_top_right_spines=False,
):
    """Plot pooled or stage-two estimates with diagnostic estimates in gray."""
    import matplotlib.pyplot as plt

    schema = fitted.get("schema")
    if schema not in {
        "pooled-dynamic-attractor-v1", "two-stage-dynamic-attractor-v1",
    }:
        raise ValueError("Expected a pooled or two-stage dynamic-attractor result")
    is_pooled = schema == "pooled-dynamic-attractor-v1"
    unit_name = fitted.get("config", {}).get(
        "stage_one_unit", fitted.get("config", {}).get("comparison_unit", "unit")
    )
    specifications = fitted["config"]["model_specifications"]
    if model_name not in specifications:
        available = ", ".join(specifications)
        raise KeyError(
            f"Unknown model {model_name!r}; choose from {available}"
        )
    valid_styles = {"bars", "points", "boxplot"}
    if distance_style not in valid_styles or weight_style not in valid_styles:
        raise ValueError("plot styles must be 'bars', 'points', or 'boxplot'")
    if bar_variability not in {"sd", "sem", "none", None}:
        raise ValueError("bar_variability must be 'sd', 'sem', or 'none'")
    panels = tuple(panels)
    allowed_panels = {"distance", "weights", "comparison"}
    if not panels or len(set(panels)) != len(panels):
        raise ValueError("panels must be non-empty and unique")
    if set(panels).difference(allowed_panels):
        raise ValueError(
            "panels may contain only 'distance', 'weights', and 'comparison'"
        )

    specification = specifications[model_name]
    form = specification["form"]
    active = tuple(specification["active_attractors"])
    if distance_attractors is None:
        distance_names = list(active)
    else:
        distance_names = list(distance_attractors)
        unknown = set(distance_names).difference(active)
        if unknown:
            raise ValueError(
                "distance_attractors contains inactive attractors: "
                + ", ".join(sorted(unknown))
            )
    summary = fitted["parameter_summary"].loc[
        lambda frame: frame["model"].eq(model_name)
    ].set_index("parameter")
    units = fitted["unit_parameters"].loc[
        lambda frame: frame["model"].eq(model_name)
    ]
    unit_parameters = units.pivot(
        index="unit_id", columns="parameter", values="estimate"
    )
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.4 * len(panels), 4.2),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    panel_axes = dict(zip(panels, axes))

    def draw_parameter_panel(
        axis, estimates, unit_values, style, color, point_size=8,
    ):
        estimates = np.asarray(estimates, float)
        unit_values = np.asarray(unit_values, float)
        if unit_values.ndim != 2:
            unit_values = np.empty((0, len(estimates)))
        positions = np.arange(len(estimates))
        finite_columns = [
            values[np.isfinite(values)] for values in unit_values.T
        ]
        if style == "bars":
            variability = np.asarray([
                np.std(values, ddof=1) if len(values) > 1 else 0.0
                for values in finite_columns
            ])
            if bar_variability == "sem":
                variability = np.asarray([
                    value / np.sqrt(len(values)) if len(values) else 0.0
                    for value, values in zip(variability, finite_columns)
                ])
            yerr = None if bar_variability in {"none", None} else variability
            axis.bar(
                positions, estimates, color=color, yerr=yerr, capsize=3,
                error_kw={"ecolor": "#555555", "elinewidth": 1.1},
            )
            if bar_show_points:
                for position, values in enumerate(finite_columns):
                    offsets = np.linspace(-0.10, 0.10, len(values))
                    axis.scatter(
                        position + offsets, values, color="#777777",
                        edgecolor="white", linewidth=0.35, alpha=0.7,
                        s=22, zorder=3,
                    )
        elif style == "points":
            for position, (estimate, values) in enumerate(zip(
                estimates, finite_columns
            )):
                offsets = np.linspace(-0.10, 0.10, len(values))
                axis.scatter(
                    position + offsets, values, color="#888888", alpha=0.55,
                    s=0.375 * point_size ** 2, zorder=2,
                )
                axis.plot(
                    position, estimate, "o", color="#0072B2",
                    ms=point_size, zorder=3,
                )
        else:
            available = [
                values if len(values) else np.array([np.nan])
                for values in finite_columns
            ]
            boxes = axis.boxplot(
                available, positions=positions, widths=0.55,
                patch_artist=True, showfliers=True,
            )
            for box in boxes["boxes"]:
                box.set(facecolor="#DDDDDD", edgecolor="#666666")
            for element in ("whiskers", "caps", "medians"):
                for artist in boxes[element]:
                    artist.set(color="#666666")
            axis.plot(
                positions, estimates, "o", color="#0072B2", ms=7,
                linestyle="none", zorder=3,
            )

    basis_labels = {
        "constant": (), "linear": ("linear_per_deg",),
        "log": ("log1p_distance",),
        "saturating": ("saturating",),
        "spline": ("near_per_deg", "far_per_deg"),
    }[form]
    slope_names = [
        f"beta_{label}_{name}"
        for label in basis_labels for name in distance_names
    ]
    if "distance" in panel_axes:
        axis = panel_axes["distance"]
        if slope_names:
            estimates = summary.reindex(slope_names)["estimate"].to_numpy(float)
            values = unit_parameters.reindex(columns=slope_names).to_numpy(float)
            draw_parameter_panel(
                axis, estimates, values, distance_style, "#0072B2",
                point_size=distance_point_size,
            )
            labels = (
                distance_names if len(basis_labels) == 1 else
                [
                    f"{name}\n{label.replace('_per_deg', '')}"
                    for label in basis_labels for name in distance_names
                ]
            )
            axis.set_xticks(
                range(len(slope_names)), labels, rotation=20, ha="right"
            )
            ylabels = {
                "linear": "Log-weight change per degree",
                "log": "Log-weight change per log-distance unit",
                "saturating": "Log-weight change per saturating unit",
                "spline": "Log-weight change per degree",
            }
            axis.set_ylabel(ylabels[form])
            axis.axhline(0, color="black", ls="--", lw=1)
        else:
            axis.text(
                0.5, 0.5, "Constant across distance",
                ha="center", va="center", transform=axis.transAxes,
            )
            axis.set_xticks([]); axis.set_yticks([])
        axis.set_title("Distance moderation")

    alpha_names = [f"alpha_{name}" for name in active]
    alpha = summary.reindex(alpha_names)["estimate"].to_numpy(float)
    logits = np.r_[0.0, alpha]
    logits -= logits.max()
    typical_weights = np.exp(logits); typical_weights /= typical_weights.sum()
    unit_weight_rows = []
    for row in unit_parameters.reindex(columns=alpha_names).to_numpy(float):
        if not np.all(np.isfinite(row)):
            continue
        row_logits = np.r_[0.0, row]
        row_logits -= row_logits.max()
        probabilities = np.exp(row_logits)
        unit_weight_rows.append(probabilities / probabilities.sum())
    unit_weights = np.asarray(unit_weight_rows, float)
    if not len(unit_weights):
        unit_weights = np.empty((0, 1 + len(active)))
    if "weights" in panel_axes:
        axis = panel_axes["weights"]
        draw_parameter_panel(
            axis, typical_weights, unit_weights, weight_style, "#56B4E9",
        )
        axis.set_xticks(
            range(1 + len(active)), ("stay",) + active,
            rotation=20, ha="right",
        )
        axis.set_ylabel("Endpoint weight")
        axis.set_title("Weights at typical distances")

    if "comparison" in panel_axes:
        axis = panel_axes["comparison"]
        comparison = fitted["comparison"].sort_values(
            "weighted_nll_per_saccade"
        ).reset_index(drop=True)
        colors = [
            "#009E73" if name == model_name else "#BBBBBB"
            for name in comparison["model"]
        ]
        axis.bar(
            range(len(comparison)),
            comparison["weighted_nll_per_saccade"], color=colors,
        )
        labels = [
            name.replace("_no_center", "\nno center")
            for name in comparison["model"]
        ]
        axis.set_xticks(range(len(comparison)), labels, rotation=25, ha="right")
        axis.set_ylabel("Held-out NLL per saccade")
        axis.set_title(
            f"Held-out-{unit_name} prediction" if is_pooled
            else f"Within-{unit_name} prediction"
        )
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
    return figure, axes


def plot_dynamic_attractor_parameters(fitted, model_name, **kwargs):
    """Plot parameters from a pooled or two-stage dynamic-attractor fit."""
    return plot_two_stage_dynamic_attractor_parameters(
        fitted, model_name, **kwargs
    )


def plot_two_stage_block_dynamic_attractor_parameters(fitted, model_name, **kwargs):
    """Backward-compatible alias for two-stage parameter plotting."""
    return plot_two_stage_dynamic_attractor_parameters(
        fitted, model_name, **kwargs
    )


def plot_two_stage_day_dynamic_attractor_parameters(fitted, model_name, **kwargs):
    """Plot day-unit stage-one estimates and their stage-two aggregate."""
    if fitted.get("config", {}).get("stage_one_unit") != "day":
        raise ValueError("Expected a day-unit two-stage result")
    return plot_two_stage_dynamic_attractor_parameters(
        fitted, model_name, **kwargs
    )


def plot_dynamic_distance_form_comparison(comparison):
    import matplotlib.pyplot as plt

    table = comparison["comparison"].copy()
    daily = comparison["daily_cv"].copy()
    if "cv_mode" in daily:
        primary = "within-day" if "within-day" in set(daily["cv_mode"]) else daily["cv_mode"].iloc[0]
        daily = daily.loc[daily["cv_mode"] == primary].copy()
    order = table.sort_values("cv_nll_per_saccade")["distance_form"].tolist()
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    ordered = table.set_index("distance_form").loc[order]
    axes[0].bar(range(len(order)), ordered["cv_nll_per_saccade"], color="#009E73")
    axes[0].set_xticks(range(len(order)), order)
    axes[0].set_ylabel("Held-out NLL per saccade"); axes[0].set_title("Distance-form comparison")
    linear = daily.loc[daily["distance_form"] == "linear"].set_index("held_out_day")["nll_per_saccade"]
    for position, form in enumerate([value for value in order if value != "linear"]):
        values = daily.loc[daily["distance_form"] == form].set_index("held_out_day")["nll_per_saccade"]
        shared = linear.index.intersection(values.index)
        difference = values.loc[shared] - linear.loc[shared]
        offsets = np.linspace(-.08, .08, len(difference))
        axes[1].scatter(position + offsets, difference, alpha=.65, s=28)
        axes[1].plot(position, difference.mean(), "D", color="black", ms=6)
    non_linear_order = [value for value in order if value != "linear"]
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xticks(range(len(non_linear_order)), non_linear_order)
    axes[1].set_ylabel("Held-out NLL minus linear NLL")
    axes[1].set_title("Day-wise difference; negative beats linear")
    for axis in axes: axis.grid(axis="y", alpha=.2)
    return figure, axes


def _dynamic_distance_form_weights(
    events, fit, weighting="saccade", reward_distance=None,
):
    """Evaluate normalized endpoint weights, optionally overriding reward distance."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    active_attractors = tuple(fit.get(
        "active_attractors", _DYNAMIC_ATTRACTORS
    ))
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active_attractors
    ]].to_numpy(float, copy=True)
    if reward_distance is not None:
        distances[:, active_attractors.index("reward")] = float(reward_distance)
    sample_weight = _dynamic_sample_weights(events, weighting)
    features, _ = _dynamic_distance_basis(
        distances, sample_weight, fit["form"], info=fit["basis_info"]
    )
    parameters = fit["parameters"].set_index("parameter")["estimate"]
    logits_active = np.broadcast_to(np.asarray([
        parameters[f"alpha_{name}"] for name in active_attractors
    ]), (len(events), len(active_attractors))).copy()
    basis_labels = {
        "constant": (), "linear": ("linear_per_deg",),
        "log": ("log1p_distance",), "saturating": ("saturating",),
        "spline": ("near_per_deg", "far_per_deg"),
    }[fit["form"]]
    for basis_index, label in enumerate(basis_labels):
        coefficients = np.asarray([
            parameters[f"beta_{label}_{name}"]
            for name in active_attractors
        ])
        logits_active += features[:, :, basis_index] * coefficients[None, :]
    learning_form = fit.get("learning_form", "none")
    if learning_form != "none":
        experience = np.maximum(events["trial"].to_numpy(float) - 1.0, 0.0)
        learning = (
            experience / 10.0 if learning_form == "linear"
            else np.log1p(experience)
        )
        parameter_name = (
            "gamma_reward_per_10_trials" if learning_form == "linear"
            else "gamma_reward_log1p_experience"
        )
        logits_active[:, active_attractors.index("reward")] += (
            parameters[parameter_name] * learning
        )
    if fit.get("model_type", "pooled") != "pooled":
        contrast = _effect_design_for_fit(events, fit)
        logits_active += contrast @ np.asarray(fit["group_effect_parameters"])
    logits = np.c_[np.zeros(len(events)), logits_active]
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights, sample_weight, events


def plot_dynamic_reward_pull_vs_distance(
    comparison, *, model="saturating", n_bins=10, grid_points=150,
    confidence=0.95, n_bootstrap=2000, random_state=2026,
    return_details=False,
):
    """Compare full-model reward pull with model-assisted empirical estimates.

    The curve is a marginal partial prediction: reward distance is varied while
    the other observed predictors are retained and averaged. Empirical reward
    weights subtract the fitted non-reward endpoint contributions before
    projecting the residual displacement onto the reward vector. Intervals
    bootstrap days within each distance bin.
    """
    import matplotlib.pyplot as plt

    model = str(model).strip().lower()
    if model not in comparison["fits"]:
        available = ", ".join(comparison["fits"])
        raise ValueError(f"Unknown distance model {model!r}; choose from {available}")
    if int(n_bins) < 2 or int(grid_points) < 2:
        raise ValueError("n_bins and grid_points must both be at least 2")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")

    fit = comparison["fits"][model]
    active_attractors = tuple(fit.get(
        "active_attractors", _DYNAMIC_ATTRACTORS
    ))
    if "reward" not in active_attractors:
        raise ValueError("The selected model does not include reward")
    weighting = comparison.get("config", {}).get("weighting", "saccade")
    weights, sample_weight, events = _dynamic_distance_form_weights(
        comparison["events"], fit, weighting=weighting
    )
    origin = events[["start_x", "start_y"]].to_numpy(float)
    observed = events[["end_x", "end_y"]].to_numpy(float) - origin
    vectors = np.stack([
        events[[f"{name}_x", f"{name}_y"]].to_numpy(float) - origin
        for name in active_attractors
    ], axis=1)
    reward_index = active_attractors.index("reward")
    nonreward = np.ones(len(active_attractors), dtype=bool)
    nonreward[reward_index] = False
    nuisance_prediction = np.einsum(
        "nk,nkd->nd", weights[:, 1:][:, nonreward], vectors[:, nonreward]
    )
    reward_vector = vectors[:, reward_index]
    reward_norm_sq = np.sum(reward_vector ** 2, axis=1)
    empirical_weight = np.sum(
        (observed - nuisance_prediction) * reward_vector, axis=1
    ) / reward_norm_sq
    reward_distance = events[
        "dynamic_distance_reward_deg"
    ].to_numpy(float)
    finite = (
        np.isfinite(reward_distance) & np.isfinite(empirical_weight)
        & np.isfinite(sample_weight) & (sample_weight > 0)
        & (reward_norm_sq > 1e-10)
    )
    if finite.sum() < int(n_bins) * 2:
        raise ValueError("Too few finite events for the requested distance bins")
    events = events.loc[finite].reset_index(drop=True)
    reward_distance = reward_distance[finite]
    empirical_weight = empirical_weight[finite]
    sample_weight = sample_weight[finite]

    edges = np.unique(np.quantile(
        reward_distance, np.linspace(0, 1, int(n_bins) + 1)
    ))
    if len(edges) < 3:
        raise ValueError("Reward distance has too few distinct values to bin")
    bin_index = np.clip(
        np.digitize(reward_distance, edges[1:-1], right=False),
        0, len(edges) - 2,
    )
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - float(confidence)) / 2.0
    rows = []
    for index in range(len(edges) - 1):
        selected = bin_index == index
        if not selected.any():
            continue
        day_estimates = []
        for day in pd.unique(events.loc[selected, "day_id"]):
            day_rows = selected & events["day_id"].eq(day).to_numpy()
            day_estimates.append(np.average(
                empirical_weight[day_rows], weights=sample_weight[day_rows]
            ))
        day_estimates = np.asarray(day_estimates, float)
        estimate = float(np.mean(day_estimates))
        if len(day_estimates) > 1 and int(n_bootstrap) > 0:
            draws = day_estimates[rng.integers(
                0, len(day_estimates),
                size=(int(n_bootstrap), len(day_estimates)),
            )].mean(axis=1)
            lower, upper = np.quantile(draws, [alpha, 1 - alpha])
        else:
            lower = upper = np.nan
        rows.append({
            "distance_deg": float(np.average(
                reward_distance[selected], weights=sample_weight[selected]
            )),
            "empirical_reward_weight": estimate,
            "ci_lower": float(lower), "ci_upper": float(upper),
            "n_events": int(selected.sum()),
            "n_days": int(len(day_estimates)),
        })
    empirical = pd.DataFrame(rows)

    lower_grid, upper_grid = np.quantile(reward_distance, [0.01, 0.99])
    distance_grid = np.linspace(lower_grid, upper_grid, int(grid_points))
    model_weight = []
    for distance in distance_grid:
        grid_weights, grid_sample_weight, _ = _dynamic_distance_form_weights(
            comparison["events"], fit, weighting=weighting,
            reward_distance=distance,
        )
        model_weight.append(np.average(
            grid_weights[:, 1 + reward_index], weights=grid_sample_weight
        ))
    model_weight = np.asarray(model_weight)

    figure, axis = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    axis.plot(
        distance_grid, model_weight, color="#0072B2", lw=2.3,
        label=f"Full {model} model",
    )
    valid_interval = np.isfinite(empirical["ci_lower"])
    if valid_interval.any():
        interval = empirical.loc[valid_interval]
        axis.errorbar(
            interval["distance_deg"], interval["empirical_reward_weight"],
            yerr=np.vstack([
                interval["empirical_reward_weight"] - interval["ci_lower"],
                interval["ci_upper"] - interval["empirical_reward_weight"],
            ]),
            fmt="none", ecolor="#666666", elinewidth=1.2, capsize=3,
            zorder=2,
        )
    axis.scatter(
        empirical["distance_deg"], empirical["empirical_reward_weight"],
        color="#666666", edgecolor="white", linewidth=0.5, s=42,
        label=f"Model-assisted data ({confidence:.0%} day bootstrap CI)",
        zorder=3,
    )
    axis.set_xlabel("Reward distance from pre-saccadic gaze (deg)")
    axis.set_ylabel("Reward endpoint weight")
    axis.set_title("Reward pull as a function of distance")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if return_details:
        prediction = pd.DataFrame({
            "distance_deg": distance_grid,
            "predicted_reward_weight": model_weight,
            "ci_lower": np.nan, "ci_upper": np.nan,
        })
        return figure, axis, {
            "empirical": empirical, "prediction": prediction,
            "config": {
                "model": model, "model_type": "pooled",
                "confidence": float(confidence),
                "n_bootstrap": int(n_bootstrap),
                "random_state": random_state,
                "prediction_uncertainty": "none; pooled coefficients fixed",
                "empirical_uncertainty": "day bootstrap",
            },
        }
    return figure, axis, empirical


def plot_two_stage_dynamic_reward_pull_vs_distance(
    fitted, model_name, *, n_bins=10, grid_points=150,
    confidence=0.95, n_bootstrap=2000, random_state=2026,
):
    """Plot reward pull for pooled or unit-aggregated two-stage fits.

    Each stage-one fit supplies its own model-assisted empirical estimates and
    partial-prediction curve. Stage two averages them by their contributing
    saccade counts. Intervals resample the fitted stage-one units, which may be
    days or blocks depending on ``fitted['config']['stage_one_unit']``.
    """
    import matplotlib.pyplot as plt

    schema = fitted.get("schema")
    if schema not in {
        "pooled-dynamic-attractor-v1",
        "two-stage-dynamic-attractor-v1",
        "two-stage-block-dynamic-attractor-v1",
    }:
        raise ValueError(
            "Expected a pooled or two-stage dynamic-attractor result"
        )
    if model_name not in fitted["fits"]:
        available = ", ".join(fitted["fits"])
        raise KeyError(
            f"Unknown model {model_name!r}; choose from {available}"
        )
    if int(n_bins) < 2 or int(grid_points) < 2:
        raise ValueError("n_bins and grid_points must both be at least 2")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between 0 and 1")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")
    is_pooled = schema == "pooled-dynamic-attractor-v1"
    if schema == "two-stage-block-dynamic-attractor-v1":
        unit_name = "block"
    else:
        unit_name = fitted["config"].get(
            "stage_one_unit",
            fitted["config"].get(
                "comparison_unit", "day" if is_pooled else "unit"
            ),
        )
    if isinstance(unit_name, (tuple, list)):
        unit_name = "block" if "block" in unit_name else "day"
    unit_name = str(unit_name).strip().lower()
    if unit_name not in {"day", "block"}:
        raise ValueError("stage_one_unit must be day or block")
    weighting = fitted["config"].get("weighting", "saccade")
    events = _add_dynamic_geometry(fitted["events"]).reset_index(drop=True)
    unit_ids = events["day_id"].astype(str)
    if unit_name == "block":
        unit_ids += "|block=" + events["block"].astype(str)
    events["_two_stage_unit_id"] = unit_ids
    if is_pooled:
        pooled_fit = fitted["fits"][model_name]
        fitted_units = {
            unit_id: pooled_fit for unit_id in pd.unique(unit_ids)
        }
    else:
        fitted_units = fitted["fits"][model_name]
    available_events = events.loc[
        events["_two_stage_unit_id"].isin(fitted_units)
    ].copy()
    reward_distance = available_events[
        "dynamic_distance_reward_deg"
    ].to_numpy(float)
    finite_distance = np.isfinite(reward_distance)
    available_events = available_events.loc[finite_distance].reset_index(drop=True)
    reward_distance = reward_distance[finite_distance]
    if len(available_events) < int(n_bins) * 2:
        raise ValueError("Too few finite events for the requested distance bins")
    edges = np.unique(np.quantile(
        reward_distance, np.linspace(0, 1, int(n_bins) + 1)
    ))
    if len(edges) < 3:
        raise ValueError("Reward distance has too few distinct values to bin")
    lower_grid, upper_grid = np.quantile(reward_distance, [0.01, 0.99])
    distance_grid = np.linspace(lower_grid, upper_grid, int(grid_points))
    unit_rows = []
    unit_curves = []
    curve_unit_ids = []
    curve_weights = []

    for unit_id, fit in fitted_units.items():
        unit_events = available_events.loc[
            available_events["_two_stage_unit_id"].eq(unit_id)
        ].reset_index(drop=True)
        if unit_events.empty:
            continue
        active = tuple(fit.get("active_attractors", _DYNAMIC_ATTRACTORS))
        if "reward" not in active:
            raise ValueError("The selected model does not include reward")
        weights, sample_weight, unit_events = _dynamic_distance_form_weights(
            unit_events, fit, weighting=weighting
        )
        origin = unit_events[["start_x", "start_y"]].to_numpy(float)
        observed = unit_events[["end_x", "end_y"]].to_numpy(float) - origin
        vectors = np.stack([
            unit_events[[f"{name}_x", f"{name}_y"]].to_numpy(float) - origin
            for name in active
        ], axis=1)
        reward_index = active.index("reward")
        nonreward = np.ones(len(active), dtype=bool)
        nonreward[reward_index] = False
        nuisance_prediction = np.einsum(
            "nk,nkd->nd",
            weights[:, 1:][:, nonreward], vectors[:, nonreward],
        )
        reward_vector = vectors[:, reward_index]
        reward_norm_sq = np.sum(reward_vector ** 2, axis=1)
        empirical_weight = np.sum(
            (observed - nuisance_prediction) * reward_vector, axis=1
        ) / reward_norm_sq
        distance = unit_events[
            "dynamic_distance_reward_deg"
        ].to_numpy(float)
        finite = (
            np.isfinite(distance) & np.isfinite(empirical_weight)
            & np.isfinite(sample_weight) & (sample_weight > 0)
            & (reward_norm_sq > 1e-10)
        )
        distance = distance[finite]
        empirical_weight = empirical_weight[finite]
        sample_weight = sample_weight[finite]
        bin_index = np.clip(
            np.digitize(distance, edges[1:-1], right=False),
            0, len(edges) - 2,
        )
        for index in range(len(edges) - 1):
            selected = bin_index == index
            if not selected.any():
                continue
            unit_rows.append({
                "unit_id": unit_id, "unit_type": unit_name,
                "bin": int(index),
                "distance_deg": float(np.average(
                    distance[selected], weights=sample_weight[selected]
                )),
                "empirical_reward_weight": float(np.average(
                    empirical_weight[selected], weights=sample_weight[selected]
                )),
                "n_events": int(selected.sum()),
                "weight_sum": float(sample_weight[selected].sum()),
            })
        curve = []
        for grid_distance in distance_grid:
            grid_weights, grid_sample_weight, _ = (
                _dynamic_distance_form_weights(
                    unit_events, fit, weighting=weighting,
                    reward_distance=grid_distance,
                )
            )
            curve.append(float(np.average(
                grid_weights[:, 1 + reward_index],
                weights=grid_sample_weight,
            )))
        unit_curves.append(curve)
        curve_unit_ids.append(unit_id)
        curve_weights.append(len(unit_events))

    unit_empirical = pd.DataFrame(unit_rows)
    if unit_empirical.empty or len(unit_curves) < 2:
        raise ValueError(
            f"At least two fitted {unit_name}s are required for uncertainty"
        )
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - float(confidence)) / 2.0
    empirical_rows = []
    for index, group in unit_empirical.groupby("bin", sort=True):
        values = group["empirical_reward_weight"].to_numpy(float)
        weights = group["weight_sum"].to_numpy(float)
        distances = group["distance_deg"].to_numpy(float)
        estimate = float(np.average(values, weights=weights))
        draw_indices = rng.integers(
            0, len(group), size=(int(n_bootstrap), len(group))
        )
        draw_weights = weights[draw_indices]
        draws = np.sum(
            values[draw_indices] * draw_weights, axis=1
        ) / np.sum(draw_weights, axis=1)
        lower, upper = np.quantile(draws, [alpha, 1 - alpha])
        empirical_rows.append({
            "bin": int(index),
            "distance_deg": float(np.average(distances, weights=weights)),
            "empirical_reward_weight": estimate,
            "ci_lower": float(lower), "ci_upper": float(upper),
            "n_events": int(group["n_events"].sum()),
            "n_units": int(len(group)), "unit_type": unit_name,
        })
    empirical = pd.DataFrame(empirical_rows)

    unit_curves = np.asarray(unit_curves, float)
    curve_weights = np.asarray(curve_weights, float)
    model_weight = np.average(unit_curves, axis=0, weights=curve_weights)
    curve_indices = rng.integers(
        0, len(unit_curves),
        size=(int(n_bootstrap), len(unit_curves)),
    )
    sampled_weights = curve_weights[curve_indices]
    curve_draws = np.sum(
        unit_curves[curve_indices] * sampled_weights[:, :, None], axis=1
    ) / np.sum(sampled_weights, axis=1)[:, None]
    prediction_lower, prediction_upper = np.quantile(
        curve_draws, [alpha, 1 - alpha], axis=0
    )
    prediction = pd.DataFrame({
        "distance_deg": distance_grid,
        "predicted_reward_weight": model_weight,
        "ci_lower": prediction_lower, "ci_upper": prediction_upper,
        "n_units": len(unit_curves), "unit_type": unit_name,
    })

    figure, axis = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    axis.fill_between(
        distance_grid, prediction_lower, prediction_upper,
        color="#0072B2", alpha=.18, linewidth=0,
        label=(
            f"{confidence:.0%} {unit_name} bootstrap interval "
            "(pooled coefficients fixed)"
            if is_pooled else
            f"{confidence:.0%} {unit_name} bootstrap CI"
        ),
    )
    axis.plot(
        distance_grid, model_weight, color="#0072B2", lw=2.3,
        label=f"{model_name} model",
    )
    axis.errorbar(
        empirical["distance_deg"], empirical["empirical_reward_weight"],
        yerr=np.vstack([
            empirical["empirical_reward_weight"] - empirical["ci_lower"],
            empirical["ci_upper"] - empirical["empirical_reward_weight"],
        ]),
        fmt="none", ecolor="#666666", elinewidth=1.2, capsize=3,
        zorder=2,
    )
    axis.scatter(
        empirical["distance_deg"], empirical["empirical_reward_weight"],
        color="#666666", edgecolor="white", linewidth=.5, s=42,
        label="Model-assisted data", zorder=3,
    )
    axis.set_xlabel("Reward distance from pre-saccadic gaze (deg)")
    axis.set_ylabel("Reward endpoint weight")
    axis.set_title("Reward pull as a function of distance")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    return figure, axis, {
        "empirical": empirical, "prediction": prediction,
        "unit_empirical": unit_empirical,
        "unit_predictions": pd.DataFrame(
            unit_curves, index=curve_unit_ids, columns=distance_grid
        ),
        "config": {
            "model": model_name, "unit_type": unit_name,
            "model_type": "pooled" if is_pooled else "two-stage",
            "prediction_uncertainty": (
                f"{unit_name} resampling with pooled coefficients fixed"
                if is_pooled else f"{unit_name} coefficient resampling"
            ),
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap),
            "random_state": random_state,
            "stage_two_weighting": "contributing saccade count",
        },
    }


def plot_fitted_dynamic_reward_pull_vs_distance(
    fitted, model_name, *, n_bins=10, grid_points=150,
    confidence=0.95, n_bootstrap=2000, random_state=2026,
):
    """Dispatch the reward-distance plot for pooled or two-stage fits."""
    kwargs = {
        "n_bins": n_bins, "grid_points": grid_points,
        "confidence": confidence, "n_bootstrap": n_bootstrap,
        "random_state": random_state,
    }
    if fitted.get("schema") == "pooled-dynamic-attractor-v1":
        return plot_dynamic_reward_pull_vs_distance(
            fitted, model=model_name, return_details=True, **kwargs
        )
    return plot_two_stage_dynamic_reward_pull_vs_distance(
        fitted, model_name, **kwargs
    )


def plot_dynamic_distance_form_parameters(comparison, model="log"):
    """Plot full-data and held-out-fold parameter estimates for one distance form."""
    import matplotlib.pyplot as plt

    model = str(model).strip().lower()
    if model not in comparison["fits"]:
        available = ", ".join(comparison["fits"])
        raise ValueError(f"Unknown distance model {model!r}; choose from {available}")
    parameters = comparison["fits"][model]["parameters"].copy()
    folds = comparison["fold_parameters"]
    folds = folds.loc[folds["distance_form"] == model].copy()
    alpha_names = parameters.loc[
        parameters["parameter"].str.startswith("alpha_"), "parameter"
    ].tolist()
    distance_names = parameters.loc[
        ~parameters["parameter"].str.startswith("alpha_"), "parameter"
    ].tolist()
    # The other-target baseline remains visible in the probability panel, but
    # its distance slope is not useful when its fitted probability is near zero.
    distance_names = [
        name for name in distance_names if not name.endswith("_other")
    ]
    if model == "spline":
        available = set(distance_names)
        distance_names = [
            name
            for attractor in ("tracked", "reward", "center")
            for name in (
                f"beta_near_per_deg_{attractor}",
                f"beta_far_per_deg_{attractor}",
            )
            if name in available
        ]
    n_panels = 1 + bool(distance_names)
    figure, axes = plt.subplots(
        1, n_panels, figsize=(6.2 * n_panels, 4.5),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    full_lookup = parameters.set_index("parameter")["estimate"]

    # At centered distance features, stay has reference logit zero and the
    # four alpha values are transformed jointly into endpoint probabilities.
    full_logits = np.r_[0.0, [full_lookup.loc[name] for name in alpha_names]]
    full_logits -= np.max(full_logits)
    full_probabilities = np.exp(full_logits); full_probabilities /= full_probabilities.sum()
    fold_probabilities = []
    for _, group in folds.groupby("held_out_day", sort=False):
        lookup = group.set_index("parameter")["estimate"]
        if not all(name in lookup.index for name in alpha_names):
            continue
        logits = np.r_[0.0, [lookup.loc[name] for name in alpha_names]]
        logits -= np.max(logits)
        probabilities = np.exp(logits); probabilities /= probabilities.sum()
        fold_probabilities.append(probabilities)
    fold_probabilities = np.asarray(fold_probabilities, float)
    probability_labels = ["stay"] + [name.replace("alpha_", "") for name in alpha_names]
    for position, probability in enumerate(full_probabilities):
        if len(fold_probabilities):
            values = fold_probabilities[:, position]
            offsets = np.linspace(-.10, .10, len(values))
            axes[0].scatter(position + offsets, values, color="#777777", alpha=.55, s=26)
        axes[0].plot(position, probability, "o", color="#0072B2", ms=8)
    axes[0].set_xticks(range(len(probability_labels)), probability_labels, rotation=25, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Endpoint weight probability")
    axes[0].set_title("Weights at centered distances")
    axes[0].grid(axis="y", alpha=.2)

    if distance_names:
        axis = axes[1]
        for position, name in enumerate(distance_names):
            values = folds.loc[folds["parameter"] == name, "estimate"].to_numpy(float)
            offsets = np.linspace(-.10, .10, len(values)) if len(values) else np.array([])
            axis.scatter(position + offsets, values, color="#777777", alpha=.55, s=26)
            axis.plot(position, full_lookup.loc[name], "o", color="#0072B2", ms=8)
        labels = []
        for name in distance_names:
            label = name
            label = label.replace("beta_", "").replace("_per_deg", "")
            label = label.replace("log1p_distance_", "log ")
            label = label.replace("saturating_", "sat ")
            label = label.replace("near_", "near ").replace("far_", "far ")
            labels.append(label)
        axis.axhline(0, color="black", ls="--", lw=1)
        axis.set_xticks(range(len(distance_names)), labels, rotation=28, ha="right")
        axis.set_ylabel("Log-weight coefficient"); axis.set_title("Distance effects")
        axis.grid(axis="y", alpha=.2)
    figure.suptitle(
        f"Dynamic distance parameters: {model}\n"
        "blue = all data; gray = held-out-day training fits"
    )
    return figure, axes


def fit_dynamic_reward_learning_comparison(
    events, *, distance_forms=("log", "spline"),
    learning_forms=("none", "linear", "log"), weighting="saccade",
    distance_comparison=None, n_jobs=12,
):
    """Compare reward-weight learning terms for log and spline distance models."""
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    n_jobs = int(n_jobs)
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    days = pd.unique(events["day_id"])
    if len(days) >= 2:
        labels = events["day_id"].to_numpy(); units = list(days)
        cv_method = "leave-one-day-out"
    else:
        n_groups = len(np.unique(_event_clusters(events)))
        labels = _group_folds(events, min(5, n_groups), 1)
        units = list(np.unique(labels)); cv_method = "held-out-trial-folds"
    fits, comparison_rows, daily_rows, fold_rows = {}, [], [], []

    def fit_one_fold(unit, distance_form, learning_form):
        selected = labels == unit
        train = events.loc[~selected].reset_index(drop=True)
        test = events.loc[selected].reset_index(drop=True)
        with threadpool_limits(limits=1):
            fold_fit = _fit_dynamic_distance_form_one(
                train, distance_form, weighting, learning_form=learning_form
            )
        squared, nll, weight = _predict_dynamic_distance_form(
            test, fold_fit, weighting
        )
        return {
            "unit": unit, "fit": fold_fit, "n_test": len(test),
            "mse": float(np.average(squared, weights=weight)),
            "nll": float(np.average(nll, weights=weight)),
        }

    for distance_form in distance_forms:
        for learning_form in learning_forms:
            model_name = f"{distance_form}_{learning_form}"
            if learning_form == "none" and distance_comparison is not None:
                if distance_form not in distance_comparison.get("fits", {}):
                    raise ValueError(
                        f"distance_comparison has no {distance_form!r} fit"
                    )
                fit = distance_comparison["fits"][distance_form]
                fits[model_name] = fit
                reused_daily = distance_comparison["daily_cv"].loc[
                    distance_comparison["daily_cv"]["distance_form"] == distance_form
                ]
                for row in reused_daily.itertuples(index=False):
                    daily_rows.append({
                        "model": model_name, "distance_form": distance_form,
                        "learning_form": learning_form,
                        "held_out_day": row.held_out_day,
                        "n_saccades": row.n_saccades,
                        "rmse_2d_deg": row.rmse_2d_deg,
                        "nll_per_saccade": row.nll_per_saccade,
                    })
                reused_folds = distance_comparison["fold_parameters"].loc[
                    distance_comparison["fold_parameters"]["distance_form"] == distance_form
                ]
                for row in reused_folds.itertuples(index=False):
                    fold_rows.append({
                        "model": model_name, "distance_form": distance_form,
                        "learning_form": learning_form,
                        "held_out_day": row.held_out_day,
                        "parameter": row.parameter, "estimate": row.estimate,
                        "converged": row.converged,
                    })
                previous = distance_comparison["comparison"].loc[
                    distance_comparison["comparison"]["distance_form"] == distance_form
                ].iloc[0]
                comparison_rows.append({
                    "model": model_name, "distance_form": distance_form,
                    "learning_form": learning_form,
                    "n_parameters": fit["n_parameters"], "n_days": len(days),
                    "n_saccades": len(events),
                    "reward_learning_coefficient": np.nan,
                    "train_rmse_2d_deg": previous.train_rmse_2d_deg,
                    "cv_rmse_2d_deg": previous.cv_rmse_2d_deg,
                    "cv_nll_per_saccade": previous.cv_nll_per_saccade,
                    "converged": previous.converged,
                })
                continue
            fit = _fit_dynamic_distance_form_one(
                events, distance_form, weighting, learning_form=learning_form
            )
            fits[model_name] = fit
            fold_mse, fold_nll = [], []
            if int(n_jobs) == 1:
                fold_results = [
                    fit_one_fold(unit, distance_form, learning_form)
                    for unit in units
                ]
            else:
                from joblib import Parallel, delayed
                workers = min(n_jobs, len(units)) if n_jobs > 0 else n_jobs
                fold_results = Parallel(n_jobs=workers, prefer="threads")(
                    delayed(fit_one_fold)(unit, distance_form, learning_form)
                    for unit in units
                )
            for fold_result in fold_results:
                unit = fold_result["unit"]
                fold_fit = fold_result["fit"]
                mse = fold_result["mse"]
                nll_mean = fold_result["nll"]
                fold_mse.append(mse); fold_nll.append(nll_mean)
                held_out = (
                    str(unit) if cv_method == "leave-one-day-out"
                    else f"fold_{int(unit)}"
                )
                daily_rows.append({
                    "model": model_name, "distance_form": distance_form,
                    "learning_form": learning_form, "held_out_day": held_out,
                    "n_saccades": fold_result["n_test"], "rmse_2d_deg": np.sqrt(mse),
                    "nll_per_saccade": nll_mean,
                })
                for row in fold_fit["parameters"].itertuples(index=False):
                    fold_rows.append({
                        "model": model_name, "distance_form": distance_form,
                        "learning_form": learning_form, "held_out_day": held_out,
                        "parameter": row.parameter, "estimate": row.estimate,
                        "converged": fold_fit["converged"],
                    })
            gamma_name = {
                "none": None, "linear": "gamma_reward_per_10_trials",
                "log": "gamma_reward_log1p_experience",
            }[learning_form]
            gamma = (
                np.nan if gamma_name is None
                else fit["parameter_lookup"][gamma_name]
            )
            comparison_rows.append({
                "model": model_name, "distance_form": distance_form,
                "learning_form": learning_form,
                "n_parameters": fit["n_parameters"], "n_days": len(days),
                "n_saccades": len(events), "reward_learning_coefficient": gamma,
                "train_rmse_2d_deg": fit["rmse_2d_deg"],
                "cv_rmse_2d_deg": float(np.sqrt(np.mean(fold_mse))),
                "cv_nll_per_saccade": float(np.mean(fold_nll)),
                "converged": fit["converged"],
            })
    return {
        "schema": "dynamic-reward-learning-comparison-v1", "events": events,
        "fits": fits,
        "comparison": pd.DataFrame(comparison_rows).sort_values("cv_nll_per_saccade"),
        "daily_cv": pd.DataFrame(daily_rows), "fold_parameters": pd.DataFrame(fold_rows),
        "config": {"weighting": weighting, "cv": cv_method,
                   "distance_forms": tuple(distance_forms),
                   "learning_forms": tuple(learning_forms),
                   "reused_no_learning_fits": distance_comparison is not None,
                   "n_jobs": int(n_jobs)},
    }


def plot_dynamic_reward_learning_comparison(comparison):
    import matplotlib.pyplot as plt

    table = comparison["comparison"].copy()
    daily = comparison["daily_cv"].copy()
    order = [
        f"{distance}_{learning}"
        for distance in ("log", "spline")
        for learning in ("none", "linear", "log")
        if f"{distance}_{learning}" in set(table["model"])
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
    ordered = table.set_index("model").loc[order]
    axes[0].bar(range(len(order)), ordered["cv_nll_per_saccade"], color="#009E73")
    axes[0].set_xticks(range(len(order)), [name.replace("_", "\n", 1) for name in order])
    axes[0].set_ylabel("Held-out NLL per saccade")
    axes[0].set_title("Reward-learning comparison")
    position = 0; labels = []
    for distance_form in ("log", "spline"):
        baseline = daily.loc[
            (daily["distance_form"] == distance_form)
            & (daily["learning_form"] == "none")
        ].set_index("held_out_day")["nll_per_saccade"]
        for learning_form in ("linear", "log"):
            values = daily.loc[
                (daily["distance_form"] == distance_form)
                & (daily["learning_form"] == learning_form)
            ].set_index("held_out_day")["nll_per_saccade"]
            shared = baseline.index.intersection(values.index)
            difference = values.loc[shared] - baseline.loc[shared]
            offsets = np.linspace(-.08, .08, len(difference))
            axes[1].scatter(position + offsets, difference, alpha=.65, s=28)
            axes[1].plot(position, difference.mean(), "D", color="black", ms=6)
            labels.append(f"{distance_form}\n{learning_form}")
            position += 1
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_ylabel("Held-out NLL minus no-learning model")
    axes[1].set_title("Negative values favor learning")
    for axis in axes: axis.grid(axis="y", alpha=.2)
    return figure, axes


def plot_dynamic_reward_learning_parameters(comparison, model="spline_linear"):
    """Plot baseline probabilities, distance slopes, and reward learning."""
    import matplotlib.pyplot as plt

    model = str(model).strip().lower()
    if model not in comparison["fits"]:
        available = ", ".join(comparison["fits"])
        raise ValueError(f"Unknown learning model {model!r}; choose from {available}")
    fit = comparison["fits"][model]
    parameters = fit["parameters"].copy()
    lookup = parameters.set_index("parameter")["estimate"]
    folds = comparison["fold_parameters"].loc[
        comparison["fold_parameters"]["model"] == model
    ].copy()
    alpha_names = [f"alpha_{name}" for name in _DYNAMIC_ATTRACTORS]
    learning_names = parameters.loc[
        parameters["parameter"].str.startswith("gamma_"), "parameter"
    ].tolist()
    distance_names = parameters.loc[
        parameters["parameter"].str.startswith("beta_"), "parameter"
    ].tolist()
    distance_names = [name for name in distance_names if not name.endswith("_other")]
    if fit["form"] == "spline":
        available = set(distance_names)
        distance_names = [
            name
            for attractor in ("tracked", "reward", "center")
            for name in (
                f"beta_near_per_deg_{attractor}",
                f"beta_far_per_deg_{attractor}",
            )
            if name in available
        ]
    n_panels = 2 + bool(learning_names)
    figure, axes = plt.subplots(
        1, n_panels, figsize=(5.3 * n_panels, 4.5),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()

    full_logits = np.r_[0.0, [lookup.loc[name] for name in alpha_names]]
    full_logits -= full_logits.max(); full_probability = np.exp(full_logits)
    full_probability /= full_probability.sum()
    fold_probability = []
    for _, group in folds.groupby("held_out_day", sort=False):
        fold_lookup = group.set_index("parameter")["estimate"]
        if not all(name in fold_lookup.index for name in alpha_names):
            continue
        logits = np.r_[0.0, [fold_lookup.loc[name] for name in alpha_names]]
        logits -= logits.max(); probability = np.exp(logits)
        fold_probability.append(probability / probability.sum())
    fold_probability = np.asarray(fold_probability, float)
    labels = ["stay"] + list(_DYNAMIC_ATTRACTORS)
    for position, probability in enumerate(full_probability):
        if len(fold_probability):
            values = fold_probability[:, position]
            axes[0].scatter(
                position + np.linspace(-.10, .10, len(values)), values,
                color="#777777", alpha=.55, s=26,
            )
        axes[0].plot(position, probability, "o", color="#0072B2", ms=8)
    axes[0].set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Endpoint weight probability")
    axes[0].set_title("Weights at centered distances"); axes[0].grid(axis="y", alpha=.2)

    for position, name in enumerate(distance_names):
        values = folds.loc[folds["parameter"] == name, "estimate"].to_numpy(float)
        axes[1].scatter(
            position + np.linspace(-.10, .10, len(values)), values,
            color="#777777", alpha=.55, s=26,
        )
        axes[1].plot(position, lookup.loc[name], "o", color="#0072B2", ms=8)
    distance_labels = [
        name.replace("beta_", "").replace("_per_deg", "")
        .replace("log1p_distance_", "log ")
        .replace("near_", "near ").replace("far_", "far ")
        for name in distance_names
    ]
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xticks(range(len(distance_names)), distance_labels, rotation=28, ha="right")
    axes[1].set_ylabel("Log-weight coefficient"); axes[1].set_title("Distance effects")
    axes[1].grid(axis="y", alpha=.2)

    if learning_names:
        name = learning_names[0]
        values = folds.loc[folds["parameter"] == name, "estimate"].to_numpy(float)
        axes[2].scatter(
            np.linspace(-.10, .10, len(values)), values,
            color="#777777", alpha=.55, s=26,
        )
        axes[2].plot(0, lookup.loc[name], "o", color="#0072B2", ms=8)
        axes[2].axhline(0, color="black", ls="--", lw=1)
        axes[2].set_xticks([0], [fit["learning_form"]])
        ylabel = (
            "Reward log-weight change per 10 trials"
            if fit["learning_form"] == "linear"
            else "Reward log-weight per log1p experience"
        )
        axes[2].set_ylabel(ylabel); axes[2].set_title("Reward learning")
        axes[2].grid(axis="y", alpha=.2)
    figure.suptitle(
        f"Dynamic reward-learning parameters: {model}\n"
        "blue = all data; gray = held-out-day training fits"
    )
    return figure, axes


def _dynamic_distance_form_mean_prediction(events, fit):
    """Return endpoint means for a fitted alternative distance/learning model."""
    events = _add_dynamic_geometry(events).reset_index(drop=True)
    locations = np.stack([
        events[["start_x", "start_y"]].to_numpy(float),
        *[events[[f"{name}_x", f"{name}_y"]].to_numpy(float) for name in _DYNAMIC_ATTRACTORS],
    ], axis=1)
    distances = events[[f"dynamic_distance_{name}_deg" for name in _DYNAMIC_ATTRACTORS]].to_numpy(float)
    sample_weight = np.ones(len(events), float)
    features, _ = _dynamic_distance_basis(
        distances, sample_weight, fit["form"], info=fit["basis_info"]
    )
    n_attractors = len(_DYNAMIC_ATTRACTORS); n_basis = features.shape[2]
    parameters = fit["parameters"]["estimate"].to_numpy(float)
    distance_stop = n_attractors + n_basis * n_attractors
    logits_active = np.broadcast_to(
        parameters[:n_attractors], (len(events), n_attractors)
    ).copy()
    coefficients = parameters[n_attractors:distance_stop].reshape(
        n_basis, n_attractors
    )
    for basis_index in range(n_basis):
        logits_active += features[:, :, basis_index] * coefficients[basis_index][None, :]
    learning_form = fit.get("learning_form", "none")
    if learning_form != "none":
        experience = np.maximum(events["trial"].to_numpy(float) - 1.0, 0.0)
        predictor = experience / 10.0 if learning_form == "linear" else np.log1p(experience)
        logits_active[:, _DYNAMIC_ATTRACTORS.index("reward")] += (
            parameters[distance_stop] * predictor
        )
    logits = np.c_[np.zeros(len(events)), logits_active]
    logits -= logits.max(axis=1, keepdims=True); weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("nk,nkd->nd", weights, locations)


def recover_dynamic_spline_learning_models(
    comparison, *, n_parameter_sets=16, repetitions_per_set=2,
    learning_change_range=(-2.0, 2.0), test_fraction=.25,
    seed=1, n_jobs=12,
):
    """Recover linear versus log reward learning in the spline distance model."""
    if not isinstance(n_jobs, (int, np.integer)) or int(n_jobs) == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    n_jobs = int(n_jobs)
    required = {"spline_linear", "spline_log"}
    missing = required.difference(comparison["fits"])
    if missing:
        raise ValueError(f"Comparison is missing fitted models: {sorted(missing)}")
    events = _add_dynamic_geometry(comparison["events"]).reset_index(drop=True)
    days = np.asarray(pd.unique(events["day_id"]), object)
    if len(days) < 2:
        raise ValueError("Model recovery requires at least two days")
    if not 0 < float(test_fraction) < 1:
        raise ValueError("test_fraction must lie between zero and one")
    low, high = map(float, learning_change_range)
    if not np.isfinite(low + high) or low >= high:
        raise ValueError("learning_change_range must be a finite increasing pair")
    rng = np.random.default_rng(seed)
    # Stratified midpoints cover the requested effect range without clustering.
    total_changes = np.linspace(low, high, int(n_parameter_sets) + 2)[1:-1]
    rng.shuffle(total_changes)
    jobs = [
        (generator, set_index, repetition, total_change)
        for generator in ("linear", "log")
        for set_index, total_change in enumerate(total_changes)
        for repetition in range(int(repetitions_per_set))
    ]
    child_seeds = np.random.SeedSequence(seed + 104729).spawn(len(jobs))

    def run_one(job_index, generator, set_index, repetition, total_change):
        local_rng = np.random.default_rng(child_seeds[job_index])
        shuffled_days = local_rng.permutation(days)
        n_test = min(max(1, int(np.ceil(len(days) * test_fraction))), len(days) - 1)
        test_days = set(shuffled_days[:n_test])
        selected = events["day_id"].isin(test_days).to_numpy()
        generator_fit = comparison["fits"][f"spline_{generator}"]
        simulated_fit = dict(generator_fit)
        simulated_parameters = generator_fit["parameters"].copy()
        experience = np.maximum(events["trial"].to_numpy(float) - 1.0, 0.0)
        reference_experience = max(float(np.quantile(experience, .90)), 1.0)
        reference_predictor = (
            reference_experience / 10.0 if generator == "linear"
            else np.log1p(reference_experience)
        )
        gamma_name = (
            "gamma_reward_per_10_trials" if generator == "linear"
            else "gamma_reward_log1p_experience"
        )
        simulated_parameters.loc[
            simulated_parameters["parameter"] == gamma_name, "estimate"
        ] = total_change / reference_predictor
        simulated_fit["parameters"] = simulated_parameters
        mean_endpoint = _dynamic_distance_form_mean_prediction(events, simulated_fit)
        simulated = events.copy()
        endpoint = mean_endpoint + local_rng.normal(
            0.0, generator_fit["sigma_deg"], size=mean_endpoint.shape
        )
        simulated["dx"] = endpoint[:, 0] - simulated["start_x"].to_numpy(float)
        simulated["dy"] = endpoint[:, 1] - simulated["start_y"].to_numpy(float)
        train = simulated.loc[~selected].reset_index(drop=True)
        test = simulated.loc[selected].reset_index(drop=True)
        candidate_nll, candidate_gamma = {}, {}
        for candidate in ("linear", "log"):
            candidate_fit = _fit_dynamic_distance_form_one(
                train, "spline", comparison["config"]["weighting"],
                learning_form=candidate,
            )
            _, nll, weight = _predict_dynamic_distance_form(
                test, candidate_fit, comparison["config"]["weighting"]
            )
            candidate_nll[candidate] = float(np.average(nll, weights=weight))
            candidate_name = (
                "gamma_reward_per_10_trials" if candidate == "linear"
                else "gamma_reward_log1p_experience"
            )
            candidate_gamma[candidate] = candidate_fit["parameter_lookup"][candidate_name]
        selected_model = min(candidate_nll, key=candidate_nll.get)
        return {
            "generating_model": generator, "parameter_set": set_index + 1,
            "repetition": repetition + 1,
            "generating_total_log_odds_change": total_change,
            "selected_model": selected_model,
            "correct": selected_model == generator,
            "linear_nll": candidate_nll["linear"], "log_nll": candidate_nll["log"],
            "log_minus_linear_nll": candidate_nll["log"] - candidate_nll["linear"],
            "recovered_linear_gamma": candidate_gamma["linear"],
            "recovered_log_gamma": candidate_gamma["log"],
            "n_train_saccades": len(train), "n_test_saccades": len(test),
        }

    if int(n_jobs) == 1:
        rows = [
            run_one(index, *job) for index, job in enumerate(jobs)
        ]
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(run_one)(index, *job) for index, job in enumerate(jobs)
        )
    results = pd.DataFrame(rows)
    summary = (
        results.groupby("generating_model", as_index=False)
        .agg(n=("correct", "size"), proportion_correct=("correct", "mean"),
             mean_log_minus_linear_nll=("log_minus_linear_nll", "mean"))
    )
    confusion = pd.crosstab(
        results["generating_model"], results["selected_model"], normalize="index"
    ).reindex(index=["linear", "log"], columns=["linear", "log"], fill_value=0)
    return {
        "schema": "dynamic-spline-learning-model-recovery-v1",
        "results": results, "summary": summary, "confusion": confusion,
        "config": {"n_parameter_sets": int(n_parameter_sets),
                   "repetitions_per_set": int(repetitions_per_set),
                   "learning_change_range": (low, high),
                   "test_fraction": float(test_fraction), "seed": int(seed)},
    }


def plot_dynamic_spline_learning_model_recovery(recovery):
    import matplotlib.pyplot as plt

    results = recovery["results"]
    confusion = recovery["confusion"]
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), constrained_layout=True)
    image = axes[0].imshow(confusion.to_numpy(float), vmin=0, vmax=1, cmap="Blues")
    axes[0].set_xticks([0, 1], ["linear", "log"])
    axes[0].set_yticks([0, 1], ["linear", "log"])
    axes[0].set_xlabel("Selected model"); axes[0].set_ylabel("Generating model")
    axes[0].set_title("Model-recovery proportions")
    for row in range(2):
        for column in range(2):
            value = confusion.iloc[row, column]
            axes[0].text(column, row, f"{value:.2f}", ha="center", va="center",
                         color="white" if value > .5 else "black")
    figure.colorbar(image, ax=axes[0], label="Selection proportion")
    colors = {"linear": "#0072B2", "log": "#D55E00"}
    for generator, group in results.groupby("generating_model", sort=False):
        axes[1].scatter(
            group["generating_total_log_odds_change"],
            group["log_minus_linear_nll"],
            label=f"generated by {generator}", color=colors[generator], alpha=.6, s=28,
        )
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xlabel("Generating beginning-to-late log-odds change")
    axes[1].set_ylabel("Held-out log-model NLL minus linear-model NLL")
    axes[1].set_title("Positive selects linear; negative selects log")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=.2)
    return figure, axes


# ---------------------------------------------------------------------------
# Saccade-timing (discrete-time hazard) models

_TIMING_GEOMETRY = (
    "tracked_distance_deg", "other_distance_deg",
    "reward_distance_deg", "center_distance_deg",
)
_TIMING_SENSORY = ("target_visibility", "tracked_speed_deg_s")


from hazard_lm import (
    _effect_design_for_fit,
    _effect_group_columns,
    _effect_group_series,
    _fit_saccade_timing_one,
    _predict_saccade_timing,
    _random_effect_scales,
    _resolve_effect_structure,
    effect_group_offset_table,
)


def build_saccade_timing_risk_set(
    prepared, *, all_events=None, animal=None, date=None,
    state_estimate="smoothed", sensorimotor_latency_ms=150.0,
    sensorimotor_latency_spread_ms=0.0,
    sensorimotor_latency_offset_ms=0.0,
    sensorimotor_latency_spread_weighting="uniform",
    state_stability_ms=0.0, min_state_probability=0.5,
    event_types=("maintain",),
    detector="remodnav", remodnav_settings=None, legacy_settings=None,
):
    """Build one row per observable, stable-tracking saccade-risk bin.

    Each run begins after a detected saccade (or at the first usable sample) and
    is censored by missing data, a hard-state change, or a non-requested
    saccade.  The last bin before a requested saccade has ``event=1``.
    Spatial/sensory covariates are evaluated at the sensorimotor lag. A
    positive spread replaces the single lagged target sample with a uniform or
    Gaussian-weighted average over the requested +/- window. The window is
    clipped at the current risk time, so it never uses future geometry.
    """
    if all_events is None:
        all_events = detect_attractor_saccades(
            prepared, state_estimate=state_estimate,
            sensorimotor_latency_ms=sensorimotor_latency_ms,
            min_state_probability=min_state_probability,
            detector=detector, remodnav_settings=remodnav_settings,
            legacy_settings=legacy_settings,
        )
    actual_detector = (str(all_events["saccade_detector"].iloc[0])
        if len(all_events) and "saccade_detector" in all_events else "external-unspecified")
    actual_signature = (str(all_events["saccade_detector_signature"].iloc[0])
        if len(all_events) and "saccade_detector_signature" in all_events else None)
    support = prepared.get("saccade_detection_support", {})
    if actual_detector == "remodnav" and support.get("signature") != actual_signature:
        raise ValueError("REMoDNaV timing exposure requires matching native support metadata. Rebuild native saccade events and the timing risk set together.")
    data = prepared["data"]
    state, confidence, _ = _state_arrays(prepared, state_estimate)
    fitted_latency_ms = _resolve_prepared_latency_ms(
        prepared, sensorimotor_latency_ms
    )
    latency_offset_ms = float(sensorimotor_latency_offset_ms)
    if not np.isfinite(latency_offset_ms):
        raise ValueError("sensorimotor_latency_offset_ms must be finite")
    latency_s = (fitted_latency_ms + latency_offset_ms) / 1000.0
    if latency_s < 0:
        raise ValueError("The fitted/numeric latency plus offset must be nonnegative")
    latency_spread_s = float(sensorimotor_latency_spread_ms) / 1000.0
    if not np.isfinite(latency_spread_s) or latency_spread_s < 0:
        raise ValueError("sensorimotor_latency_spread_ms must be nonnegative")
    spread_weighting = str(sensorimotor_latency_spread_weighting).strip().lower()
    if spread_weighting not in {"uniform", "gaussian"}:
        raise ValueError(
            "sensorimotor_latency_spread_weighting must be 'uniform' or 'gaussian'"
        )
    stability_s = float(state_stability_ms) / 1000.0
    if not np.isfinite(stability_s) or stability_s < 0:
        raise ValueError("state_stability_ms must be nonnegative")
    event_types = set(event_types)
    records = []
    episode_id = 0
    for row in range(len(data["trial_idx"])):
        trial = int(data["trial_idx"][row])
        time = np.asarray(data["t_rel"][row], float)
        gaze = np.asarray(data["gaze"][row], float)
        t1 = np.asarray(data["x1"][row], float)
        t2 = np.asarray(data["x2"][row], float)
        reward = np.asarray(data["reward_center"][row], float)
        if reward.ndim > 1:
            reward = reward[0]
        usable = (
            np.isfinite(time) & np.all(np.isfinite(gaze), axis=1)
            & np.all(np.isfinite(t1), axis=1) & np.all(np.isfinite(t2), axis=1)
            & np.asarray(data["gaze_available"][row], bool)
            & np.asarray(data["target_available"][row], bool)
            & np.isin(state[row], (1, 2))
            & (confidence[row] >= float(min_state_probability))
        )
        if stability_s > 0:
            stable = np.zeros(len(time), bool)
            state_eligible = (
                np.isfinite(time) & np.isin(state[row], (1, 2))
                & (confidence[row] >= float(min_state_probability))
            )
            run_start = 0
            for idx in range(len(time)):
                if not state_eligible[idx]:
                    run_start = idx + 1
                    continue
                if (
                    idx == 0 or not state_eligible[idx - 1]
                    or state[row, idx] != state[row, idx - 1]
                ):
                    run_start = idx
                stable[idx] = (
                    np.isfinite(time[run_start])
                    and time[idx] - time[run_start] >= stability_s - 1e-9
                )
            usable &= stable
        finite = np.flatnonzero(np.isfinite(time))
        if finite.size < 2:
            continue
        dt_all = np.diff(time[finite])
        typical_dt = float(np.nanmedian(dt_all[dt_all > 0])) if np.any(dt_all > 0) else 1 / 30
        if actual_detector == "remodnav":
            # Only include complete coarse exposure bins inside classified,
            # boundary-guarded native intervals, never blink/short-run gaps.
            observable = np.zeros(len(time), bool)
            for start, stop in support["intervals_by_trial"].get(trial, ()):
                observable |= (time >= start) & (time+typical_dt <= stop+1e-9)
            usable &= observable
        trial_events = all_events.loc[
            (all_events["row"] == row)
            & (all_events["block"] == prepared["block"])
        ].sort_values("start_time_s")
        boundaries = trial_events.to_dict("records")
        interval_start = float(time[finite[0]])
        intervals = []
        for event in boundaries:
            intervals.append((interval_start, float(event["start_time_s"]), event))
            interval_start = max(float(event["end_time_s"]), interval_start)
        intervals.append((interval_start, float(time[finite[-1]]), None))
        for start, stop, endpoint_event in intervals:
            indices = np.flatnonzero(usable & (time >= start) & (time <= stop))
            if not indices.size:
                continue
            # Missing bins and hard-state changes split the risk interval.
            split = np.r_[0, np.flatnonzero(
                (np.diff(indices) != 1)
                | (state[row, indices[1:]] != state[row, indices[:-1]])
                | (np.diff(time[indices]) > 1.75 * typical_dt)
            ) + 1, len(indices)]
            for part_no, (a, b) in enumerate(zip(split[:-1], split[1:])):
                part = indices[a:b]
                if not part.size:
                    continue
                episode_id += 1
                event_here = bool(
                    endpoint_event is not None
                    and endpoint_event["transition_type"] in event_types
                    and part_no == len(split) - 2
                    and stop - time[part[-1]] <= 1.75 * typical_dt
                )
                origin_time = float(time[part[0]])
                for position, idx in enumerate(part):
                    plan_time = time[idx] - latency_s
                    lag_candidates = finite[time[finite] <= plan_time]
                    if not lag_candidates.size:
                        continue
                    lag = int(lag_candidates[-1])
                    tracked_state = int(state[row, idx])
                    if latency_spread_s == 0:
                        planning_window = np.asarray([lag], int)
                    else:
                        window_start = plan_time - latency_spread_s
                        window_stop = min(plan_time + latency_spread_s, float(time[idx]))
                        planning_window = finite[
                            (time[finite] >= window_start)
                            & (time[finite] <= window_stop)
                        ]
                        finite_targets = (
                            np.all(np.isfinite(t1[planning_window]), axis=1)
                            & np.all(np.isfinite(t2[planning_window]), axis=1)
                        )
                        planning_window = planning_window[finite_targets]
                        if not planning_window.size:
                            planning_window = np.asarray([lag], int)
                    target1_window = t1[planning_window]
                    target2_window = t2[planning_window]
                    if latency_spread_s > 0 and spread_weighting == "gaussian":
                        gaussian_sd_s = latency_spread_s / 2.0
                        target_weights = np.exp(-0.5 * (
                            (time[planning_window] - plan_time) / gaussian_sd_s
                        ) ** 2)
                        target_weights /= target_weights.sum()
                        target1 = np.average(
                            target1_window, axis=0, weights=target_weights
                        )
                        target2 = np.average(
                            target2_window, axis=0, weights=target_weights
                        )
                    else:
                        target1 = np.mean(target1_window, axis=0)
                        target2 = np.mean(target2_window, axis=0)
                    tracked = target1 if tracked_state == 1 else target2
                    other = target2 if tracked_state == 1 else target1
                    if lag > finite[0]:
                        prev = int(finite[np.searchsorted(finite, lag) - 1])
                        delta_t = time[lag] - time[prev]
                        tracked_prev = t1[prev] if tracked_state == 1 else t2[prev]
                        speed = (np.linalg.norm(tracked - tracked_prev) / delta_t
                                 if delta_t > 0 else np.nan)
                    else:
                        speed = 0.0
                    exposure = typical_dt
                    if position + 1 < len(part):
                        exposure = max(float(time[part[position + 1]] - time[idx]), 1e-4)
                    records.append({
                        "animal": animal, "date": date,
                        "day_id": f"{animal}_{date}" if animal is not None else str(date),
                        "block": int(prepared["block"]), "trial": trial,
                        "episode_id_local": episode_id, "time_s": float(time[idx]),
                        "elapsed_s": max(float(time[idx] - origin_time), typical_dt / 2),
                        "exposure_s": exposure,
                        "event": int(event_here and position == len(part) - 1),
                        "censored": int((not event_here) and position == len(part) - 1),
                        "tracked_state": tracked_state,
                        "sensorimotor_latency_ms": float(latency_s * 1000.0),
                        "sensorimotor_latency_base_ms": float(fitted_latency_ms),
                        "sensorimotor_latency_offset_ms": latency_offset_ms,
                        "sensorimotor_latency_spread_ms": float(
                            latency_spread_s * 1000.0
                        ),
                        "sensorimotor_latency_spread_weighting": (
                            "point" if latency_spread_s == 0 else spread_weighting
                        ),
                        "state_stability_ms": float(stability_s * 1000.0),
                        "tracked_distance_deg": float(np.linalg.norm(tracked - gaze[idx])),
                        "tracking_error_deg": float(np.linalg.norm(tracked - gaze[idx])),
                        "tracked_target_reward_distance_deg": float(
                            np.linalg.norm(tracked - reward)
                        ),
                        "other_distance_deg": float(np.linalg.norm(other - gaze[idx])),
                        "reward_distance_deg": float(np.linalg.norm(reward - gaze[idx])),
                        "center_distance_deg": float(np.linalg.norm(gaze[idx])),
                        "gaze_x": float(gaze[idx, 0]), "gaze_y": float(gaze[idx, 1]),
                        "tracked_dx": float(tracked[0] - gaze[idx, 0]),
                        "tracked_dy": float(tracked[1] - gaze[idx, 1]),
                        "other_dx": float(other[0] - gaze[idx, 0]),
                        "other_dy": float(other[1] - gaze[idx, 1]),
                        "reward_dx": float(reward[0] - gaze[idx, 0]),
                        "reward_dy": float(reward[1] - gaze[idx, 1]),
                        "center_dx": float(-gaze[idx, 0]),
                        "center_dy": float(-gaze[idx, 1]),
                        "target_visibility": float(data["visibility"][row]),
                        "tracked_speed_deg_s": float(speed),
                    })
    risk = pd.DataFrame.from_records(records)
    if risk.empty:
        raise ValueError("No observable stable-tracking bins were available")
    prefix = f"{animal}_{date}_b{int(prepared['block']):02d}"
    risk["episode_id"] = prefix + "_e" + risk["episode_id_local"].astype(str)
    risk["saccade_detector"] = actual_detector
    risk["saccade_detector_signature"] = actual_signature
    risk.attrs["saccade_detector_config"] = all_events.attrs.get("saccade_detector_config")
    return risk.drop(columns="episode_id_local")


def build_saccade_timing_risk_set_day(prepared_day, *, all_events=None, **kwargs):
    """Build and concatenate timing risk sets for every usable day block."""
    tables = []
    for prepared in prepared_day["blocks"]:
        block_events = None
        if all_events is not None:
            block_events = all_events.loc[
                all_events["block"] == prepared["block"]
            ].copy()
        tables.append(build_saccade_timing_risk_set(
            prepared, all_events=block_events,
            animal=prepared_day["animal"], date=prepared_day["date"], **kwargs,
        ))
    return pd.concat(tables, ignore_index=True)


def summarize_saccade_timing_risk_set(risk_set, *, n_bins=24):
    """Return empirical fixation durations and exposure-corrected hazard."""
    risk = risk_set.copy()
    episodes = risk.groupby("episode_id", as_index=False).agg(
        duration_s=("elapsed_s", "max"), event=("event", "max"),
        day_id=("day_id", "first"), block=("block", "first"),
        trial=("trial", "first"), n_bins=("event", "size"),
    )
    upper = float(np.nanquantile(risk["elapsed_s"], .99))
    edges = np.linspace(0, upper, int(n_bins) + 1)
    risk["elapsed_bin"] = pd.cut(risk["elapsed_s"], edges, include_lowest=True)
    hazard = risk.groupby("elapsed_bin", observed=True).agg(
        events=("event", "sum"), exposure_s=("exposure_s", "sum"),
        n_risk_bins=("event", "size"),
    ).reset_index()
    hazard["elapsed_mid_s"] = hazard["elapsed_bin"].map(lambda x: x.mid).astype(float)
    hazard["hazard_per_s"] = hazard["events"] / hazard["exposure_s"]
    return {"episodes": episodes, "hazard": hazard}


def plot_saccade_timing_empirical(risk_set, *, n_bins=24):
    import matplotlib.pyplot as plt
    summary = summarize_saccade_timing_risk_set(risk_set, n_bins=n_bins)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), constrained_layout=True)
    observed = summary["episodes"].loc[summary["episodes"]["event"] == 1, "duration_s"]
    axes[0].hist(observed, bins=n_bins, color="#4C78A8", alpha=.8)
    axes[0].set(xlabel="Inter-saccade duration (s)", ylabel="Event count",
                title="Observed timing distribution")
    h = summary["hazard"]
    axes[1].plot(h["elapsed_mid_s"], h["hazard_per_s"], marker="o", color="#D55E00")
    axes[1].set(xlabel="Time since risk-interval onset (s)", ylabel="Saccade rate (s$^{-1}$)",
                title="Empirical discrete-time hazard")
    for axis in axes: axis.grid(alpha=.2)
    return figure, axes, summary


def fit_saccade_timing_models(
    prepared_range, *, n_jobs=12, ridge=1e-3,
    refractory_bounds_s=(.02, .15), maxiter=300,
    baselines=("constant", "gamma", "loglogistic"),
    model_type="pooled", effect_group="day_id", cv_mode="both",
    within_day_folds=5, random_effect_sd=0.5,
    predictor_sets=None,
):
    """Fit/CV points 3--5: baselines, geometry, then sensory covariates."""
    risk = (
        prepared_range.get("timing_risk_set", prepared_range.get("risk_set"))
        if isinstance(prepared_range, dict) else prepared_range
    )
    if risk is None:
        raise ValueError("Re-run prepare_dynamic_attractor_range with build_timing_risk_set=True")
    risk = risk.copy()
    if isinstance(baselines, str):
        baselines = (baselines,)
    baselines = tuple(
        {"exponential_decay": "exp_decay", "decay": "exp_decay",
         "lognorm": "lognormal", "log_normal": "lognormal"}.get(
            str(value).strip().lower().replace("-", "_"),
            str(value).strip().lower().replace("-", "_"),
        ) for value in baselines
    )
    invalid = set(baselines).difference(
        {"constant", "exp_decay", "gamma", "loglogistic", "lognormal", "weibull", "spline"}
    )
    if invalid:
        raise ValueError(f"Unknown timing baselines: {sorted(invalid)}")
    if predictor_sets is None:
        predictor_sets = {
            "baseline": (), "geometry": _TIMING_GEOMETRY,
            "geometry_sensory": _TIMING_GEOMETRY + _TIMING_SENSORY,
        }
    predictor_sets = {
        str(name): tuple(values) for name, values in predictor_sets.items()
    }
    specifications = [
        (f"{baseline}_{name}", baseline, predictors)
        for baseline in baselines
        for name, predictors in predictor_sets.items()
    ]
    baseline_for_model = {
        name: baseline for name, baseline, _ in specifications
    }
    day_values = _effect_group_series(risk, effect_group, primary=True)
    days = list(pd.unique(day_values))
    _, effective_model_type, _, _, _ = _resolve_effect_structure(
        risk, model_type, effect_group
    )
    cv_mode = str(cv_mode).strip().lower().replace("_", "-")
    if cv_mode not in {"within-day", "leave-one-day-out", "both"}:
        raise ValueError("cv_mode must be within-day, leave-one-day-out, or both")
    splits = []
    if cv_mode in {"within-day", "both"}:
        fold_assignment = np.full(len(risk), -1, int)
        for day_index, day in enumerate(days):
            selected = day_values.astype(str).to_numpy() == str(day)
            episode_codes = pd.factorize(risk.loc[selected, "episode_id"])[0]
            n_fold = min(int(within_day_folds), max(int(episode_codes.max()) + 1, 2))
            fold_assignment[np.flatnonzero(selected)] = episode_codes % n_fold
        for fold in sorted(np.unique(fold_assignment[fold_assignment >= 0])):
            test = fold_assignment == fold
            splits.append(("within-day", f"fold_{fold+1}", ~test, test))
    if cv_mode in {"leave-one-day-out", "both"} and len(days) >= 2:
        values = day_values.astype(str).to_numpy()
        for day in days:
            test = values == str(day)
            splits.append(("leave-one-day-out", str(day), ~test, test))

    def fit_fold(name, baseline, predictors, split):
        validation, held_out, train_rows, test_rows = split
        train = risk.loc[train_rows]
        test = risk.loc[test_rows]
        model = _fit_saccade_timing_one(
            train, baseline=baseline, predictors=predictors, ridge=ridge,
            refractory_bounds_s=refractory_bounds_s, maxiter=maxiter,
            model_type=effective_model_type, effect_group=effect_group,
            random_effect_sd=random_effect_sd,
        )
        index, probability = _predict_saccade_timing(model, test)
        y = test.loc[index, "event"].to_numpy(float)
        probability = np.clip(probability, 1e-12, 1 - 1e-12)
        nll = float(-np.sum(y*np.log(probability) + (1-y)*np.log1p(-probability)))
        return {"model": name, "cv_mode": validation, "held_out": held_out, "n_rows": len(y),
                "n_events": int(y.sum()), "nll": nll,
                "nll_per_event": nll / max(y.sum(), 1),
                "brier": float(np.mean((y-probability)**2)),
                "converged": model["converged"]}

    tasks = [(name, base, predictors, split) for name, base, predictors in specifications for split in splits]
    folds = Parallel(n_jobs=int(n_jobs), prefer="threads")(
        delayed(fit_fold)(*task) for task in tasks
    )
    cv = pd.DataFrame(folds)
    fits = {}
    parameter_rows = []
    for name, baseline, predictors in specifications:
        fit = _fit_saccade_timing_one(
            risk, baseline=baseline, predictors=predictors, ridge=ridge,
            refractory_bounds_s=refractory_bounds_s, maxiter=maxiter,
            model_type=effective_model_type, effect_group=effect_group,
            random_effect_sd=random_effect_sd,
        )
        fits[name] = fit
        if baseline == "spline":
            offset = 4 + len(fit["spline_spec"]["knots"])
        else:
            offset = {
                "weibull": 3, "constant": 2, "exp_decay": 3,
                "gamma": 3, "loglogistic": 3, "lognormal": 3,
            }[baseline]
        if baseline == "weibull":
            parameter_rows.extend([
                {"model": name, "parameter": "weibull_shape", "estimate": fit["parameters"][1] + 1},
                {"model": name, "parameter": "refractory_s", "estimate": fit["parameters"][2]},
            ])
        elif baseline == "constant":
            parameter_rows.extend([
                {"model": name, "parameter": "refractory_s", "estimate": fit["parameters"][1]},
                {"model": name, "parameter": "plateau_rate_per_s", "estimate": np.exp(fit["parameters"][0])},
            ])
        elif baseline == "gamma":
            parameter_rows.extend([
                {"model": name, "parameter": "gamma_shape", "estimate": 1 + np.exp(fit["parameters"][0])},
                {"model": name, "parameter": "gamma_scale_s", "estimate": np.exp(fit["parameters"][1])},
                {"model": name, "parameter": "refractory_s", "estimate": fit["parameters"][2]},
            ])
        elif baseline == "loglogistic":
            parameter_rows.extend([
                {"model": name, "parameter": "loglogistic_shape", "estimate": 1 + np.exp(fit["parameters"][0])},
                {"model": name, "parameter": "loglogistic_scale_s", "estimate": np.exp(fit["parameters"][1])},
                {"model": name, "parameter": "refractory_s", "estimate": fit["parameters"][2]},
            ])
        elif baseline == "exp_decay":
            parameter_rows.extend([
                {"model": name, "parameter": "plateau_rate_per_s", "estimate": np.exp(fit["parameters"][0])},
                {"model": name, "parameter": "early_excess_rate_per_s", "estimate": np.exp(fit["parameters"][1])},
                {"model": name, "parameter": "decay_tau_s", "estimate": np.exp(fit["parameters"][2])},
            ])
        elif baseline == "lognormal":
            parameter_rows.extend([
                {"model": name, "parameter": "lognormal_median_s", "estimate": np.exp(fit["parameters"][0])},
                {"model": name, "parameter": "lognormal_sigma_log_s", "estimate": np.exp(fit["parameters"][1])},
                {"model": name, "parameter": "refractory_s", "estimate": fit["parameters"][2]},
            ])
        for predictor, estimate in zip(predictors, fit["parameters"][offset:]):
            parameter_rows.append({"model": name, "parameter": predictor,
                                   "estimate": float(estimate), "units": "log-rate per SD"})
    comparison_all = cv.groupby(["model", "cv_mode"], as_index=False).agg(
        cv_nll=("nll", "sum"), n_rows=("n_rows", "sum"), n_events=("n_events", "sum"),
        cv_brier=("brier", "mean"), all_folds_converged=("converged", "all"),
    )
    comparison_all["cv_nll_per_event"] = comparison_all["cv_nll"] / comparison_all["n_events"].clip(lower=1)
    primary_mode = "within-day" if "within-day" in set(comparison_all["cv_mode"]) else "leave-one-day-out"
    comparison = comparison_all.loc[comparison_all["cv_mode"] == primary_mode].copy()
    baseline_nll = comparison.set_index("model")["cv_nll"]
    comparison["nll_improvement_vs_matching_baseline"] = [
        baseline_nll.get(
            f"{baseline_for_model[name]}_baseline", np.nan
        ) - value
        for name, value in zip(comparison["model"], comparison["cv_nll"])
    ]
    return {"schema": "saccade-timing-model-comparison-v1", "risk_set": risk,
            "fits": fits, "cv_folds": cv, "comparison": comparison,
            "comparison_all": comparison_all,
            "parameters": pd.DataFrame(parameter_rows),
            "config": {"baselines": baselines, "n_jobs": int(n_jobs),
                       "model_type_requested": str(model_type).lower(),
                       "model_type": effective_model_type,
                       "effect_group": effect_group, "cv_mode": cv_mode,
                       "primary_cv_mode": primary_mode,
                       "random_effect_sd": tuple(np.asarray(
                           random_effect_sd, float
                       ).reshape(-1))}}


def plot_saccade_timing_model_comparison(result):
    import matplotlib.pyplot as plt
    table = result["comparison"].sort_values("cv_nll_per_event")
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].barh(table["model"], table["cv_nll_per_event"], color="#4C78A8")
    axes[0].invert_yaxis(); axes[0].set_xlabel("Held-out NLL per saccade")
    axes[0].set_title("Timing-model predictive fit")
    parameters = result["parameters"]
    slopes = parameters.loc[
        parameters.get("units", pd.Series(index=parameters.index, dtype=object))
        == "log-rate per SD"
    ]
    for model, group in slopes.groupby("model"):
        axes[1].plot(group["parameter"], group["estimate"], marker="o", label=model)
    axes[1].axhline(0, color="black", lw=1); axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_ylabel("Log saccade-rate effect per predictor SD")
    axes[1].set_title("Independent timing effects"); axes[1].legend(frameon=False, fontsize=8)
    for axis in axes: axis.grid(alpha=.2)
    return figure, axes


def plot_saccade_timing_baselines(result, *, n_points=250):
    """Overlay the fitted baseline hazards on the empirical hazard."""
    import matplotlib.pyplot as plt
    risk = result["risk_set"]
    empirical = summarize_saccade_timing_risk_set(risk)["hazard"]
    upper = float(np.nanquantile(risk["elapsed_s"], .99))
    grid = pd.DataFrame({"elapsed_s": np.linspace(.001, upper, int(n_points)),
                         "exposure_s": np.full(int(n_points), 1 / 30)})
    figure, axis = plt.subplots(figsize=(5.4, 4.3), constrained_layout=True)
    axis.scatter(empirical["elapsed_mid_s"], empirical["hazard_per_s"],
                 s=28, color="black", alpha=.65, label="empirical")
    baseline_names = [
        name for name in result["fits"] if name.endswith("_baseline")
    ]
    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    for name, color in zip(baseline_names, palette):
        _, probability = _predict_saccade_timing(result["fits"][name], grid)
        rate = -np.log1p(-np.clip(probability, 0, 1-1e-12)) / grid["exposure_s"].to_numpy()
        axis.plot(grid["elapsed_s"], rate, lw=2.2, color=color,
                  label=name.replace("_baseline", ""))
    axis.set(xlabel="Time since risk-interval onset (s)",
             ylabel="Saccade rate (s$^{-1}$)", title="Baseline hazard fit")
    axis.grid(alpha=.2); axis.legend(frameon=False)
    return figure, axis


def plot_saccade_timing_fitted_rate(result, model=None, *, n_bins=24):
    """Compare observed rates with full-model fitted rates.

    Unlike ``plot_saccade_timing_baselines``, predictions here include every
    coefficient in the selected model: baseline, geometry, sensory terms, and
    fixed/random group offsets when present.
    """
    import matplotlib.pyplot as plt

    if model is None:
        comparison = result["comparison"].sort_values("cv_nll_per_event")
        model = str(comparison.iloc[0]["model"])
    if model not in result["fits"]:
        raise ValueError(
            f"Unknown timing model {model!r}; choose from {list(result['fits'])}"
        )
    risk = result["risk_set"]
    index, probability = _predict_saccade_timing(result["fits"][model], risk)
    fitted = risk.loc[index].copy()
    fitted["predicted_events"] = probability
    upper = float(np.nanquantile(fitted["elapsed_s"], .99))
    edges = np.linspace(0, upper, int(n_bins) + 1)
    fitted["elapsed_bin"] = pd.cut(
        fitted["elapsed_s"], edges, include_lowest=True
    )
    rates = fitted.groupby("elapsed_bin", observed=True).agg(
        elapsed_s=("elapsed_s", "mean"),
        observed_events=("event", "sum"),
        predicted_events=("predicted_events", "sum"),
        exposure_s=("exposure_s", "sum"),
        n_risk_bins=("event", "size"),
    ).reset_index(drop=True)
    rates["observed_rate_per_s"] = rates["observed_events"] / rates["exposure_s"]
    rates["fitted_rate_per_s"] = rates["predicted_events"] / rates["exposure_s"]

    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.25), constrained_layout=True)
    axes[0].plot(
        rates["elapsed_s"], rates["observed_rate_per_s"], "o-",
        color="black", label="observed",
    )
    axes[0].plot(
        rates["elapsed_s"], rates["fitted_rate_per_s"], "o-",
        color="#0072B2", label="full fitted model",
    )
    axes[0].set(
        xlabel="Time since risk-interval onset (s)",
        ylabel="Saccade rate (s$^{-1}$)",
        title="Observed and fitted rate over time",
    )
    axes[0].legend(frameon=False)

    observed = rates["observed_rate_per_s"].to_numpy(float)
    predicted = rates["fitted_rate_per_s"].to_numpy(float)
    finite = np.isfinite(observed) & np.isfinite(predicted)
    limit = max(float(np.nanmax(np.r_[observed[finite], predicted[finite]])), 1e-6)
    axes[1].scatter(observed[finite], predicted[finite], s=42, color="#0072B2")
    axes[1].plot([0, limit], [0, limit], "k--", lw=1)
    axes[1].set(
        xlim=(0, limit * 1.04), ylim=(0, limit * 1.04),
        xlabel="Observed rate (s$^{-1}$)",
        ylabel="Fitted rate (s$^{-1}$)",
        title="Rate calibration across time bins",
    )
    axes[1].set_aspect("equal", adjustable="box")
    for axis in axes:
        axis.grid(alpha=.2)
    figure.suptitle(f"Full timing-model check: {model}")
    return figure, axes, rates
