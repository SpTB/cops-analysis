"""Post-hoc transition models for held-out three-state SM3 probabilities.

The module leaves the fitted SM3 model unchanged.  It converts its held-out
state probabilities into discrete-time risk sets for target switching,
tracking loss, and target acquisition, then fits exposure-corrected hazard
models.  All geometry predictors are evaluated before the possible transition.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.interpolate import BSpline
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import norm, t as student_t
from tqdm.auto import tqdm

import hazard_lm
import batch_sm
import rewlearn
import sessionio
import sm_prediction_data


DEFAULT_TRACKED_PREDICTORS = (
    "focal_target_reward_distance_deg",
    "other_target_reward_distance_deg",
    "lagged_tracking_error_deg",
    "other_gaze_distance_deg",
    "target_visibility",
    "trial_time_s",
    "trial_progress",
    "reward_history_ewm",
)

DEFAULT_ACQUISITION_PREDICTORS = (
    "focal_target_reward_distance_deg",
    "other_target_reward_distance_deg",
    "target_visibility",
    "trial_time_s",
    "trial_progress",
    "reward_history_ewm",
)

TRANSITION_GATE_ARTIFACT_SCHEMA = "sm3-transition-gate-artifact-v1"


def animal_table(tables):
    """Combine per-animal data frames and add a reliable animal column."""
    return pd.concat(
        [table.assign(animal=animal) for animal, table in tables.items()],
        ignore_index=True,
    )


def _selected_plot_animals(results, animals):
    available = tuple(results)
    selected = available if animals is None else (
        (animals,) if isinstance(animals, str) else tuple(animals)
    )
    unknown = set(selected).difference(available)
    if not selected or unknown:
        raise ValueError(
            f"animals must select from {available}; got {animals!r}"
        )
    return selected


def _is_axis_reference_line(axis, line):
    """Identify axvline/axhline guides rather than plotted data series."""
    label = line.get_label()
    return (
        (not label or label.startswith("_"))
        and line.get_transform() is not axis.transData
    )


def _style_animal_artists(axis, animal_index, animal, n_animals):
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.patches import Rectangle

    for container in axis.containers:
        label = container.get_label()
        if label and not label.startswith("_"):
            container.set_label(f"{label} — {animal}")
    for line in axis.lines:
        if _is_axis_reference_line(axis, line):
            continue
        label = line.get_label()
        if label and not label.startswith("_"):
            line.set_label(f"{label} — {animal}")
        if animal_index:
            line.set_linestyle("--" if line.get_linestyle() == "-" else ":")
            if line.get_marker() not in (None, "None", ""):
                line.set_markerfacecolor("none")
    for collection in axis.collections:
        label = collection.get_label()
        if label and not label.startswith("_"):
            collection.set_label(f"{label} — {animal}")
        if animal_index and isinstance(collection, PathCollection):
            collection.set_facecolor("none")
        elif animal_index and isinstance(collection, PolyCollection):
            collection.set_hatch("///")
            collection.set_alpha(0.12)
        elif animal_index and isinstance(collection, LineCollection):
            collection.set_linestyle("--")
    for patch in axis.patches:
        label = patch.get_label()
        if label and not label.startswith("_"):
            patch.set_label(f"{label} — {animal}")
        if isinstance(patch, Rectangle) and patch is not axis.patch:
            old_width = patch.get_width()
            patch.set_x(patch.get_x() + animal_index * old_width / n_animals)
            patch.set_width(old_width / n_animals)
            if animal_index:
                patch.set_hatch("///")


def _move_axis_artists(source, target):
    for artist_type, artists in (
        ("line", source.lines),
        ("collection", source.collections),
        ("patch", source.patches),
    ):
        for artist in list(artists):
            if (
                artist is source.patch
                or (artist_type == "line" and _is_axis_reference_line(source, artist))
            ):
                continue
            uses_source_data = artist.get_transform() == source.transData
            uses_source_offsets = (
                hasattr(artist, "get_offset_transform")
                and artist.get_offset_transform() == source.transData
            )
            artist.remove()
            if uses_source_data:
                artist.set_transform(target.transData)
            if uses_source_offsets:
                artist.set_offset_transform(target.transData)
            artist.set_clip_path(target.patch)
            if artist_type == "collection":
                target.add_collection(artist)
            elif artist_type == "line":
                target.add_line(artist)
            else:
                target.add_patch(artist)
    for container in list(source.containers):
        source.containers.remove(container)
        target.add_container(container)


def _shift_axis_data_y(axis, offset):
    """Shift plotted data artists vertically without moving axis guides."""
    from matplotlib.collections import LineCollection, PathCollection

    if not offset:
        return
    for line in axis.lines:
        if not _is_axis_reference_line(axis, line):
            line.set_ydata(np.asarray(line.get_ydata(), float) + offset)
    for collection in axis.collections:
        if isinstance(collection, PathCollection):
            positions = np.asarray(collection.get_offsets(), float).copy()
            if positions.size:
                positions[:, 1] += offset
                collection.set_offsets(positions)
        elif isinstance(collection, LineCollection):
            segments = [np.asarray(segment, float).copy()
                        for segment in collection.get_segments()]
            for segment in segments:
                segment[:, 1] += offset
            collection.set_segments(segments)


def plot_selected_animals(
    plotter, primary_results, *other_results, animals=None, layout="overlay",
    overlay_y_separation=0.0, **kwargs,
):
    """Run a result plotter for selected animals, overlaid or separately.

    Every result argument may be a dictionary keyed by animal. The returned
    summary table always combines animals; with ``layout='separate'``, figure
    and axes outputs are dictionaries keyed by animal.
    """
    import matplotlib.pyplot as plt

    selected = _selected_plot_animals(primary_results, animals)
    layout = str(layout).strip().lower()
    if layout not in {"overlay", "separate"}:
        raise ValueError("layout must be 'overlay' or 'separate'")
    overlay_y_separation = float(overlay_y_separation)
    if not np.isfinite(overlay_y_separation) or overlay_y_separation < 0:
        raise ValueError("overlay_y_separation must be finite and nonnegative")
    outputs = []
    for animal in selected:
        args = [
            result[animal] if isinstance(result, dict) else result
            for result in other_results
        ]
        outputs.append(plotter(primary_results[animal], *args, **kwargs))
    combined_table = animal_table({
        animal: output[-1] for animal, output in zip(selected, outputs)
    })
    if layout == "separate" and len(selected) > 1:
        for animal, output in zip(selected, outputs):
            old_title = (
                output[0]._suptitle.get_text() if output[0]._suptitle else ""
            )
            output[0].suptitle(f"{animal} — {old_title}" if old_title else animal)
        separated = tuple(
            {animal: output[position] for animal, output in zip(selected, outputs)}
            for position in range(len(outputs[0]) - 1)
        )
        return (*separated, combined_table)

    target = outputs[0]
    target_figure = target[0]
    target_axes = list(target_figure.axes)
    axis_had_legend = [axis.get_legend() is not None for axis in target_axes]
    figure_had_legend = bool(target_figure.legends)
    for index, (animal, output) in enumerate(zip(selected, outputs)):
        figure = output[0]
        for source_axis, target_axis in zip(list(figure.axes), target_axes):
            _style_animal_artists(source_axis, index, animal, len(selected))
            if layout == "overlay" and len(selected) > 1:
                centered_index = index - (len(selected) - 1) / 2.0
                _shift_axis_data_y(
                    source_axis, centered_index * overlay_y_separation,
                )
            if index:
                source_xlim, source_ylim = source_axis.get_xlim(), source_axis.get_ylim()
                target_xlim, target_ylim = target_axis.get_xlim(), target_axis.get_ylim()
                _move_axis_artists(source_axis, target_axis)
                target_axis.set_xlim(
                    min(target_xlim[0], source_xlim[0]),
                    max(target_xlim[1], source_xlim[1]),
                )
                target_axis.set_ylim(
                    min(target_ylim[0], source_ylim[0]),
                    max(target_ylim[1], source_ylim[1]),
                )
        if index:
            plt.close(figure)
    for axis, had_legend in zip(target_axes, axis_had_legend):
        if had_legend:
            axis.legend(frameon=False)
    if figure_had_legend:
        for legend in list(target_figure.legends):
            legend.remove()
        handles, labels = target_axes[0].get_legend_handles_labels()
        target_figure.legend(
            handles, labels, frameon=False, loc="upper center", ncol=len(labels)
        )
    return (*target[:-1], combined_table)


def _trial_reward_history(ex_path, tau_trials=20.0):
    """Return causal trial-level reward history and within-trial event times."""
    # ``build_reward_tables`` expects scipy's MATLAB-struct objects (attribute
    # access), not the dictionaries returned by ``simplify_cells=True``.
    ex = rewlearn.load_ex(Path(ex_path).expanduser().resolve())
    trial_table, event_table = rewlearn.build_reward_tables(ex)
    trial_table = trial_table.sort_values("trial").copy()
    counts = trial_table["n_reward_events_post_stim"].to_numpy(float)
    decay = np.exp(-1.0 / float(tau_trials))
    history = np.zeros(len(counts), float)
    for index in range(1, len(counts)):
        history[index] = decay * (history[index - 1] + counts[index - 1])
    trial_table["reward_history_ewm"] = history
    event_times = {
        int(trial): np.sort(group["reward_time_stim_sec"].dropna().to_numpy(float))
        for trial, group in event_table.groupby("trial")
    }
    return trial_table.set_index("trial"), event_times


def _typical_dt(time):
    delta = np.diff(time[np.isfinite(time)])
    delta = delta[(delta > 0) & np.isfinite(delta)]
    return float(np.median(delta)) if delta.size else 1.0 / 30.0


def _speed(position, time, index):
    if index < 1 or not np.all(np.isfinite(position[index - 1:index + 1])):
        return 0.0
    dt = float(time[index] - time[index - 1])
    return float(np.linalg.norm(position[index] - position[index - 1]) / dt) if dt > 0 else np.nan


def _state_reset_ewm(values, time, state, usable, tau_s):
    """Exponentially weighted mean, reset at gaps and hard-state changes."""
    values = np.asarray(values, float)
    result = np.full(values.shape, np.nan, float)
    numerator = denominator = 0.0
    previous = -1
    previous_state = np.nan
    for index in range(len(values)):
        valid = bool(usable[index] and np.isfinite(values[index]))
        contiguous = (
            valid and previous == index - 1
            and state[index] == previous_state
            and np.isfinite(time[index]) and np.isfinite(time[previous])
        )
        if not contiguous:
            numerator = denominator = 0.0
        elif previous >= 0:
            decay = np.exp(-max(float(time[index] - time[previous]), 0.0) / tau_s)
            numerator *= decay
            denominator *= decay
        if valid:
            numerator += values[index]
            denominator += 1.0
            result[index] = numerator / denominator
            previous = index
            previous_state = state[index]
        else:
            previous = -1
            previous_state = np.nan
    return result


def build_transition_risk_set(
    prepared, *, animal=None, date=None, state_estimate="smoothed",
    lag_ms="fitted", error_tau_ms=300.0, min_state_probability=0.5,
    destination_stability_ms=100.0, reward_history_tau_trials=20.0,
    latency_spread_s=0.0, latency_spread_weighting="uniform",
):
    """Build one row per observable state-transition risk interval.

    An event is accepted only when the destination state remains dominant for
    ``destination_stability_ms``.  Missing/low-confidence samples censor the
    current bout. Sample-level predictors are averaged within
    ``lag_ms / 1000 +/- latency_spread_s`` before the possible transition.
    A zero spread reproduces the original single-sample behavior. Positive
    spreads can use uniform or Gaussian averaging; the Gaussian standard
    deviation is half the requested spread.
    """
    data = prepared["data"]
    resolved_lag_ms = sm_prediction_data.resolve_prepared_latency_ms(prepared, lag_ms)
    latency_spread_s = float(latency_spread_s)
    if not np.isfinite(latency_spread_s) or latency_spread_s < 0:
        raise ValueError("latency_spread_s must be finite and nonnegative")
    spread_weighting = str(latency_spread_weighting).strip().lower()
    if spread_weighting not in {"uniform", "gaussian"}:
        raise ValueError(
            "latency_spread_weighting must be 'uniform' or 'gaussian'"
        )
    error_tau_s = float(error_tau_ms) / 1000.0
    if not np.isfinite(error_tau_s) or error_tau_s <= 0:
        raise ValueError("error_tau_ms must be finite and greater than zero")
    state, confidence, is_three_state = sm_prediction_data.state_arrays(
        prepared, state_estimate
    )
    if not is_three_state:
        raise ValueError("Transition analysis requires SM3 non-tracking probabilities")
    trial_rewards, event_times = _trial_reward_history(
        prepared["ex_path"], tau_trials=reward_history_tau_trials
    )
    records = []
    bout_number = 0
    for row, trial_value in enumerate(data["trial_idx"]):
        trial = int(trial_value)
        time = np.asarray(data["t_rel"][row], float)
        gaze = np.asarray(data["gaze"][row], float)
        t1 = np.asarray(data["x1"][row], float)
        t2 = np.asarray(data["x2"][row], float)
        reward = np.asarray(data["reward_center"][row], float)
        if reward.ndim > 1:
            reward = reward[0]
        dt = _typical_dt(time)
        stable_steps = max(1, int(np.ceil(destination_stability_ms / 1000.0 / dt)))
        usable = (
            np.isfinite(time) & np.all(np.isfinite(gaze), axis=1)
            & np.all(np.isfinite(t1), axis=1) & np.all(np.isfinite(t2), axis=1)
            & np.asarray(data["gaze_available"][row], bool)
            & np.asarray(data["target_available"][row], bool)
            & np.isin(state[row], (1, 2, 3))
            & (confidence[row] >= float(min_state_probability))
        )
        error1 = np.linalg.norm(gaze - t1, axis=1)
        error2 = np.linalg.norm(gaze - t2, axis=1)
        d1_reward_series = np.linalg.norm(t1 - reward, axis=1)
        d2_reward_series = np.linalg.norm(t2 - reward, axis=1)
        target_sep_series = np.linalg.norm(t1 - t2, axis=1)
        speed1_series = np.asarray([
            _speed(t1, time, index) for index in range(len(time))
        ])
        speed2_series = np.asarray([
            _speed(t2, time, index) for index in range(len(time))
        ])
        state_error = np.where(state[row] == 1, error1,
                               np.where(state[row] == 2, error2, np.nan))
        accumulated_error = _state_reset_ewm(
            state_error, time, state[row], usable & np.isin(state[row], (1, 2)),
            error_tau_s,
        )
        indices = np.flatnonzero(usable)
        if indices.size < 2:
            continue
        split = np.r_[0, np.flatnonzero(
            (np.diff(indices) != 1) | (np.diff(time[indices]) > 1.75 * dt)
        ) + 1, len(indices)]
        trial_numbers = np.asarray(data["trial_idx"], float)
        trial_min = float(np.nanmin(trial_numbers))
        trial_span = float(np.nanmax(trial_numbers) - trial_min)
        trial_position = (trial - trial_min) / trial_span if trial_span > 0 else 0.0
        history = float(trial_rewards.loc[trial, "reward_history_ewm"]) if trial in trial_rewards.index else np.nan
        reward_times = event_times.get(trial, np.empty(0))
        for start, stop in zip(split[:-1], split[1:]):
            segment = indices[start:stop]
            if len(segment) < 2:
                continue
            # Split each observable segment into hard-state bouts.
            state_split = np.r_[0, np.flatnonzero(
                state[row, segment[1:]] != state[row, segment[:-1]]
            ) + 1, len(segment)]
            for bout_index, (a, b) in enumerate(zip(state_split[:-1], state_split[1:])):
                bout = segment[a:b]
                if not len(bout):
                    continue
                current = int(state[row, bout[0]])
                next_state = np.nan
                destination_stable = False
                if bout_index + 1 < len(state_split) - 1:
                    next_bout = segment[state_split[bout_index + 1]:state_split[bout_index + 2]]
                    next_state = int(state[row, next_bout[0]])
                    destination_stable = len(next_bout) >= stable_steps
                bout_number += 1
                origin_time = float(time[bout[0]])
                for position, idx in enumerate(bout):
                    is_last = position == len(bout) - 1
                    event_state = next_state if is_last and destination_stable else current
                    lag_time = float(time[idx]) - resolved_lag_ms / 1000.0
                    lag_candidates = indices[time[indices] <= lag_time]
                    if not lag_candidates.size:
                        continue
                    lag = int(lag_candidates[-1])
                    # Error history must belong to the current tracked bout;
                    # otherwise a previous state would leak into this risk row.
                    if current in (1, 2) and state[row, lag] != current:
                        continue
                    if latency_spread_s == 0:
                        lag_window = np.asarray([lag], int)
                    else:
                        window_start = lag_time - latency_spread_s
                        # Never use samples later than the risk-set row itself,
                        # even when the requested window is wider than the lag.
                        window_stop = min(
                            lag_time + latency_spread_s, float(time[idx])
                        )
                        lag_window = indices[
                            (time[indices] >= window_start)
                            & (time[indices] <= window_stop)
                            & (
                                (current == 3)
                                | (state[row, indices] == current)
                            )
                        ]
                        if not lag_window.size:
                            continue
                    if latency_spread_s > 0 and spread_weighting == "gaussian":
                        gaussian_sd_s = latency_spread_s / 2.0
                        lag_weights = np.exp(-0.5 * (
                            (time[lag_window] - lag_time) / gaussian_sd_s
                        ) ** 2)
                        lag_weights /= lag_weights.sum()
                    else:
                        gaussian_sd_s = np.nan
                        lag_weights = None

                    def window_mean(values):
                        selected = np.asarray(values, float)[lag_window]
                        return float(
                            np.mean(selected) if lag_weights is None
                            else np.average(selected, weights=lag_weights)
                        )

                    d1_reward = window_mean(d1_reward_series)
                    d2_reward = window_mean(d2_reward_series)
                    target_sep = window_mean(target_sep_series)
                    d1_gaze = window_mean(error1)
                    d2_gaze = window_mean(error2)
                    speed1 = window_mean(speed1_series)
                    speed2 = window_mean(speed2_series)
                    if current == 1:
                        tracked_error, other_gaze = d1_gaze, d2_gaze
                        reward_advantage = d1_reward - d2_reward
                        tracked_reward, other_reward = d1_reward, d2_reward
                        tracked_speed, other_speed = speed1, speed2
                    elif current == 2:
                        tracked_error, other_gaze = d2_gaze, d1_gaze
                        reward_advantage = d2_reward - d1_reward
                        tracked_reward, other_reward = d2_reward, d1_reward
                        tracked_speed, other_speed = speed2, speed1
                    else:
                        tracked_error = np.nan
                        other_gaze = np.nan
                        reward_advantage = np.nan
                        tracked_reward = np.nan
                        other_reward = np.nan
                        tracked_speed = np.nan
                        other_speed = np.nan
                    acquired_closer = np.nan
                    if current == 3 and event_state in (1, 2):
                        acquired_closer = float(
                            (event_state == 1 and d1_reward < d2_reward)
                            or (event_state == 2 and d2_reward < d1_reward)
                        )
                    records.append({
                        "animal": animal, "date": date,
                        "day_id": f"{animal}_{date}", "block": int(prepared["block"]),
                        "trial": trial, "bout_id_local": bout_number,
                        "time_s": float(time[idx]),
                        "trial_time_s": float(time[idx]),
                        "trial_progress": float(trial_position),
                        "elapsed_s": max(float(time[idx] - origin_time), dt / 2),
                        "exposure_s": dt,
                        "current_state": current, "next_state": event_state,
                        "switch_event": int(current in (1, 2) and event_state in (1, 2) and event_state != current),
                        "loss_event": int(current in (1, 2) and event_state == 3),
                        "acquire_event": int(current == 3 and event_state in (1, 2)),
                        "acquired_closer": acquired_closer,
                        "reward_advantage_other_deg": reward_advantage,
                        "nearest_target_reward_distance_deg": min(d1_reward, d2_reward),
                        "farther_target_reward_distance_deg": max(d1_reward, d2_reward),
                        "target_left_reward_distance_deg": d1_reward,
                        "target_right_reward_distance_deg": d2_reward,
                        "tracked_target_reward_distance_deg": tracked_reward,
                        "focal_target_reward_distance_deg": tracked_reward,
                        "other_target_reward_distance_deg": other_reward,
                        "target_separation_deg": target_sep,
                        "lagged_tracking_error_deg": tracked_error,
                        "accumulated_tracking_error_deg": (
                            window_mean(accumulated_error)
                            if current in (1, 2) else np.nan
                        ),
                        "other_gaze_distance_deg": other_gaze,
                        "nearest_target_gaze_distance_deg": min(d1_gaze, d2_gaze),
                        "target_left_gaze_distance_deg": d1_gaze,
                        "target_right_gaze_distance_deg": d2_gaze,
                        "reward_distance_gap_deg": abs(d1_reward - d2_reward),
                        "tracked_speed_deg_s": tracked_speed,
                        "focal_target_speed_deg_s": tracked_speed,
                        "other_target_speed_deg_s": other_speed,
                        "target_left_speed_deg_s": speed1,
                        "target_right_speed_deg_s": speed2,
                        "mean_target_speed_deg_s": np.nanmean([speed1, speed2]),
                        "target_visibility": float(data["visibility"][row]),
                        "reward_history_ewm": history,
                        "rewards_so_far_trial": int(np.sum(reward_times < time[lag])),
                        "reward_advantage_x_history": reward_advantage * history,
                        "focal_reward_distance_x_history": tracked_reward * history,
                        "other_reward_distance_x_history": other_reward * history,
                        "sensorimotor_lag_ms": resolved_lag_ms,
                        "latency_spread_s": latency_spread_s,
                        "latency_spread_weighting": (
                            "point" if latency_spread_s == 0 else spread_weighting
                        ),
                        "latency_gaussian_sd_s": (
                            float(gaussian_sd_s)
                            if np.isfinite(gaussian_sd_s) else np.nan
                        ),
                        "latency_window_n_samples": int(len(lag_window)),
                        "error_tau_ms": float(error_tau_ms),
                    })
    risk = pd.DataFrame.from_records(records)
    if risk.empty:
        raise ValueError("No usable SM3 transition-risk rows were found")
    prefix = f"{animal}_{date}_b{int(prepared['block']):02d}"
    risk["bout_id"] = prefix + "_q" + risk.pop("bout_id_local").astype(str)
    return risk


def build_transition_risk_set_day(prepared_day, **kwargs):
    tables = [build_transition_risk_set(
        block, animal=prepared_day["animal"], date=prepared_day["date"], **kwargs
    ) for block in prepared_day["blocks"]]
    return pd.concat(tables, ignore_index=True)


def build_tracking_occupancy_table(prepared, *, animal=None, date=None,
                                   state_estimate="smoothed"):
    """Build aligned soft SM3 tracking probabilities and reward proximity."""
    data=prepared["data"];probabilities=prepared["probabilities"]
    prefix=str(state_estimate).strip().lower()
    names=[f"{prefix}_pTLeft",f"{prefix}_pTRight",f"{prefix}_pNonTracking"]
    missing=[name for name in names if name not in probabilities]
    if missing: raise ValueError(f"SM3 predictions lack: {missing}")
    p_left=np.asarray(probabilities[names[0]],float)
    p_right=np.asarray(probabilities[names[1]],float)
    p_n=np.asarray(probabilities[names[2]],float)
    records=[];trial_numbers=np.asarray(data["trial_idx"],float)
    trial_min=np.nanmin(trial_numbers);trial_span=np.nanmax(trial_numbers)-trial_min
    for row,trial_value in enumerate(trial_numbers):
        t1=np.asarray(data["x1"][row],float);t2=np.asarray(data["x2"][row],float)
        reward=np.asarray(data["reward_center"][row],float)
        if reward.ndim==1: reward=np.broadcast_to(reward,t1.shape)
        time=np.asarray(data["t_rel"][row],float)
        dmin=np.minimum(np.linalg.norm(t1-reward,axis=1),
                        np.linalg.norm(t2-reward,axis=1))
        ptrack=p_left[row]+p_right[row]
        valid=(np.isfinite(time)&np.isfinite(dmin)&np.isfinite(ptrack)
               &np.isfinite(p_n[row])&np.all(np.isfinite(t1),axis=1)
               &np.all(np.isfinite(t2),axis=1)
               &np.asarray(data["target_available"][row],bool))
        if not np.any(valid): continue
        n=np.sum(valid);trial=int(trial_value)
        records.append(pd.DataFrame({
            "animal":animal,"date":date,
            "day_id":f"{animal}_{date}","block":int(prepared["block"]),
            "trial":trial,"trial_time_s":time[valid],
            "trial_progress":((trial-trial_min)/trial_span if trial_span>0 else 0.),
            "target_visibility":float(data["visibility"][row]),
            "nearest_target_reward_distance_deg":dmin[valid],
            "tracking_probability":np.clip(ptrack[valid],0,1),
            "nontracking_probability":np.clip(p_n[row,valid],0,1),
        }))
    return pd.concat(records,ignore_index=True) if records else pd.DataFrame()


def build_tracking_occupancy_table_day(prepared_day, **kwargs):
    tables=[build_tracking_occupancy_table(
        block,animal=prepared_day["animal"],date=prepared_day["date"],**kwargs
    ) for block in prepared_day["blocks"]]
    tables=[table for table in tables if not table.empty]
    return pd.concat(tables,ignore_index=True) if tables else pd.DataFrame()


def prepare_transition_range(
    data_root, prediction_root, animal, date_from="Jul02", date_to=None, *,
    model="sm3", session=None, modeling_output_root=None,
    save_modeling_exports=True, include_pre_trials=True,
    background_noise_gt=0.0,
    fail_fast=False, **risk_options,
):
    """Load held-out SM3 predictions and build transition risk sets by day.

    ``background_noise_gt=0`` retains strictly positive-background trials;
    use ``None`` to disable the background filter.
    """
    aliases = {"ka": "kaki", "kaki": "kaki", "ly": "lychee", "lychee": "lychee"}
    animal_name = aliases.get(str(animal).strip().lower())
    if animal_name is None:
        raise ValueError("animal must be ka/kaki or ly/lychee")
    date_from, date_to = sm_prediction_data.resolve_date_range(date_from, date_to)
    jobs = batch_sm.discover_sm_days(
        data_root, animals=(animal_name,), date_from=date_from, date_to=date_to
    )
    tables, occupancy_tables, report = [], [], []
    for number, job in jobs.iterrows():
        date = str(job.date)
        print(f"[transitions {number + 1}/{len(jobs)}] {animal_name} {date}")
        try:
            predictions = sm_prediction_data.find_state_predictions(
                prediction_root, animal_name, date, model=model
            )
            if session is None:
                prepared = sm_prediction_data.prepare_state_day(
                    data_root, animal_name, date, predictions,
                    save_modeling_exports=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )
                risk = build_transition_risk_set_day(prepared, **risk_options)
                occupancy = build_tracking_occupancy_table_day(
                    prepared,state_estimate=risk_options.get("state_estimate","smoothed")
                )
            else:
                if len(jobs) != 1:
                    raise ValueError("session can only be used with a single selected day")
                ex_path = sessionio.select_session_file(data_root, animal_name, date, int(session))
                prepared = sm_prediction_data.prepare_state_data(
                    ex_path, predictions, block=int(session),
                    save_modeling_export=save_modeling_exports,
                    modeling_output_root=modeling_output_root,
                    include_pre_trials=include_pre_trials,
                    background_noise_gt=background_noise_gt,
                )
                risk = build_transition_risk_set(
                    prepared, animal=animal_name, date=date, **risk_options
                )
                occupancy = build_tracking_occupancy_table(
                    prepared,animal=animal_name,date=date,
                    state_estimate=risk_options.get("state_estimate","smoothed"),
                )
            tables.append(risk)
            if not occupancy.empty: occupancy_tables.append(occupancy)
            report.append({"date": date, "status": "loaded", "n_rows": len(risk), "error": ""})
        except Exception as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            report.append({"date": date, "status": "failed", "n_rows": 0, "error": f"{type(exc).__name__}: {exc}"})
            if fail_fast:
                raise
    if not tables:
        details = "; ".join(
            f"{row['date']}: {row['error']}" for row in report
            if row.get("status") == "failed"
        )
        raise ValueError(
            "No days produced a usable transition risk set"
            + (f". Failures: {details}" if details else "")
        )
    return {
        "schema": "sm3-transition-range-v3", "animal": animal_name,
        "date_from": str(date_from), "date_to": str(date_to),
        "background_noise_gt": background_noise_gt,
        "risk_set": pd.concat(tables, ignore_index=True),
        "occupancy": (pd.concat(occupancy_tables,ignore_index=True)
                      if occupancy_tables else pd.DataFrame()),
        "report": pd.DataFrame(report),
        "reward_history_definition": (
            "Causal exponentially decayed count of prior-trial reward emissions; "
            f"tau={risk_options.get('reward_history_tau_trials', 20.0):g} trials"
        ),
        "lag_definition": (
            "SM3 fitted sensorimotor latency per block" if isinstance(
                risk_options.get("lag_ms", "fitted"), str
            ) else f"Fixed {float(risk_options['lag_ms']):g} ms"
        ),
        "latency_spread_s": float(risk_options.get("latency_spread_s", 0.0)),
        "latency_spread_weighting": (
            "point" if float(risk_options.get("latency_spread_s", 0.0)) == 0
            else str(risk_options.get(
                "latency_spread_weighting", "uniform"
            )).strip().lower()
        ),
        "error_tau_ms": float(risk_options.get("error_tau_ms", 300.0)),
    }


def build_acquisition_candidate_risk_set(risk):
    """Expand each nontracking interval into one cause-specific row per target.

    The focal target is a candidate known at the current time, not the target
    selected by a future acquisition.  At an acquisition, only the row for the
    actual destination receives an event.  The two no-event rows otherwise
    contribute the joint survival term for the competing target hazards.
    """
    required = {
        "current_state", "next_state", "acquire_event", "reward_history_ewm",
        "target_left_reward_distance_deg", "target_right_reward_distance_deg",
        "target_left_gaze_distance_deg", "target_right_gaze_distance_deg",
        "target_left_speed_deg_s", "target_right_speed_deg_s",
    }
    missing = required.difference(risk.columns)
    if missing:
        raise ValueError(
            "The transition risk set lacks candidate-target geometry. Re-run "
            "prepare_transition_range; missing: " + ", ".join(sorted(missing))
        )
    base = risk.loc[risk.current_state.eq(3)].copy().reset_index(drop=True)
    base["acquisition_risk_row_id"] = np.arange(len(base), dtype=int)
    candidates = []
    for state, focal, other in ((1, "left", "right"), (2, "right", "left")):
        table = base.copy()
        table["candidate_target_state"] = state
        table["candidate_target"] = focal
        table["candidate_acquire_event"] = (
            table["acquire_event"].eq(1) & table["next_state"].eq(state)
        ).astype(int)
        table["focal_target_reward_distance_deg"] = table[
            f"target_{focal}_reward_distance_deg"
        ]
        table["tracked_target_reward_distance_deg"] = table[
            "focal_target_reward_distance_deg"
        ]
        table["other_target_reward_distance_deg"] = table[
            f"target_{other}_reward_distance_deg"
        ]
        table["focal_target_gaze_distance_deg"] = table[
            f"target_{focal}_gaze_distance_deg"
        ]
        table["other_target_gaze_distance_deg"] = table[
            f"target_{other}_gaze_distance_deg"
        ]
        table["focal_target_speed_deg_s"] = table[f"target_{focal}_speed_deg_s"]
        table["other_target_speed_deg_s"] = table[f"target_{other}_speed_deg_s"]
        table["focal_reward_distance_x_history"] = (
            table["focal_target_reward_distance_deg"] * table["reward_history_ewm"]
        )
        table["other_reward_distance_x_history"] = (
            table["other_target_reward_distance_deg"] * table["reward_history_ewm"]
        )
        candidates.append(table)
    return pd.concat(candidates, ignore_index=True)


def _collapse_acquisition_candidate_predictions(table):
    """Combine candidate probabilities without counting exposure twice."""
    table = table.copy()
    clipped = np.clip(table["predicted_probability"], 0, 1 - 1e-12)
    table["predicted_cumulative_hazard"] = -np.log1p(-clipped)
    collapsed = table.groupby(
        "acquisition_risk_row_id", as_index=False, sort=False
    ).agg(
        plot_group=("plot_group", "first"),
        elapsed_s=("elapsed_s", "first"),
        exposure_s=("exposure_s", "first"),
        event=("event", "sum"),
        predicted_cumulative_hazard=("predicted_cumulative_hazard", "sum"),
    )
    collapsed["predicted_probability"] = -np.expm1(
        -collapsed.pop("predicted_cumulative_hazard")
    )
    return collapsed


def _transition_process_specifications(
    risk, acquisition_risk, tracked_predictors, acquisition_predictors,
):
    """Return the process-specific risk tables, outcomes, and predictors."""
    return {
        "switch": (
            risk.loc[risk.current_state.isin([1, 2])].copy(),
            "switch_event", tuple(tracked_predictors),
        ),
        "loss": (
            risk.loc[risk.current_state.isin([1, 2])].copy(),
            "loss_event", tuple(tracked_predictors),
        ),
        "acquisition": (
            acquisition_risk, "candidate_acquire_event",
            tuple(acquisition_predictors),
        ),
    }


def fit_transition_models(
    prepared_range, *, baseline="loglogistic", model_type="pooled",
    effect_group="day_id", n_jobs=3, ridge=1e-3, maxiter=300,
    random_effect_sd=0.5,
    tracked_predictors=DEFAULT_TRACKED_PREDICTORS,
    acquisition_predictors=DEFAULT_ACQUISITION_PREDICTORS,
    processes=None, existing_result=None, warm_start_result=None,
    estimate_hessian_uncertainty=False, predictor_scaling=None,
):
    """Fit selected transition hazards, optionally merging with prior fits.

    A partial refit requires ``existing_result`` from a previous complete fit.
    Preserved fits are returned unchanged, so all downstream tables and plots
    continue to receive one complete transition-model result.
    """
    def normalize_baseline(value):
        value = str(value).strip().lower().replace("-", "_")
        if value in {"exponential_decay", "decay"}:
            value = "exp_decay"
        if value in {"lognorm", "log_normal"}:
            value = "lognormal"
        return value

    process_names = ("switch", "loss", "acquisition")
    requested = process_names if processes is None else (
        (processes,) if isinstance(processes, str) else tuple(processes)
    )
    unknown = set(requested).difference(process_names)
    if not requested or unknown or len(set(requested)) != len(requested):
        raise ValueError(
            f"processes must contain unique values from {process_names}; "
            f"got {processes!r}"
        )
    partial = set(requested) != set(process_names)
    if partial and existing_result is None:
        raise ValueError(
            "A partial transition-model refit requires existing_result from "
            "a previous complete fit."
        )
    if isinstance(baseline, dict):
        missing = set(process_names).difference(baseline)
        extra = set(baseline).difference(process_names)
        if missing or extra:
            raise ValueError(
                "A baseline dictionary must contain exactly switch, loss, "
                f"and acquisition; missing={sorted(missing)}, extra={sorted(extra)}"
            )
        baselines = {
            name: normalize_baseline(baseline[name]) for name in process_names
        }
    else:
        common_baseline = normalize_baseline(baseline)
        baselines = {name: common_baseline for name in process_names}
    risk = prepared_range["risk_set"].copy()
    if partial:
        if not isinstance(existing_result, dict):
            raise ValueError(
                "existing_result must be a transition-model result mapping."
            )
        existing_fits = existing_result.get("fits", {})
        missing_fits = set(process_names).difference(existing_fits)
        if missing_fits:
            raise ValueError(
                "existing_result is incomplete; missing fits: "
                + ", ".join(sorted(missing_fits))
            )
        old_risk = existing_result.get("risk_set")
        if not isinstance(old_risk, pd.DataFrame):
            raise ValueError(
                "existing_result has no compatible transition risk set; "
                "refit all processes."
            )
        identity_columns = [
            column for column in (
                "animal", "day_id", "block", "trial", "bout_id",
                "time_s", "elapsed_s", "current_state",
            )
            if column in risk.columns and column in old_risk.columns
        ]
        same_risk = (
            len(old_risk) == len(risk)
            and old_risk[identity_columns].reset_index(drop=True).equals(
                risk[identity_columns].reset_index(drop=True)
            )
        )
        if not same_risk:
            raise ValueError(
                "existing_result was fitted on a different transition risk set; "
                "refit all processes instead of merging."
            )
        old_model_type = existing_result.get("model_type")
        if old_model_type is None:
            fitted_model_types = {
                fit.get("model_type") for fit in existing_fits.values()
                if isinstance(fit, dict) and fit.get("model_type") is not None
            }
            if len(fitted_model_types) == 1:
                old_model_type = fitted_model_types.pop()
        if old_model_type is not None and old_model_type != model_type:
            raise ValueError(
                "model_type differs from existing_result; refit all processes."
            )
        old_effect_group = existing_result.get("effect_group")
        if old_effect_group is not None and old_effect_group != effect_group:
            raise ValueError(
                "effect_group differs from existing_result; refit all processes."
            )
        old_random_sd = existing_result.get("random_effect_sd")
        if old_random_sd is not None and not np.array_equal(
            np.asarray(old_random_sd, dtype=float),
            np.asarray(random_effect_sd, dtype=float),
        ):
            raise ValueError(
                "random_effect_sd differs from existing_result; refit all processes."
            )
        old_ridge = existing_result.get("ridge")
        if old_ridge is not None and float(old_ridge) != float(ridge):
            raise ValueError(
                "ridge differs from existing_result; refit all processes."
            )
    cached_acquisition_risk = (
        existing_result.get("acquisition_risk_set")
        if (
            existing_result is not None
            and existing_result.get("schema") == "sm3-transition-models-v3"
        ) else None
    )
    acquisition_risk = (
        cached_acquisition_risk.copy()
        if isinstance(cached_acquisition_risk, pd.DataFrame)
        else build_acquisition_candidate_risk_set(risk)
    )
    specifications = _transition_process_specifications(
        risk, acquisition_risk, tracked_predictors, acquisition_predictors,
    )
    def fit_one(name, table, outcome, predictors):
        table["event"] = table[outcome]
        warm_source = warm_start_result
        if warm_source is None and (
            existing_result is not None
            and existing_result.get("schema") == "sm3-transition-models-v3"
        ):
            warm_source = existing_result
        initial_fit = (
            warm_source.get("fits", {}).get(name)
            if isinstance(warm_source, dict) else None
        )
        fit = hazard_lm.fit_discrete_time_hazard(
            table, baseline=baselines[name], predictors=predictors, ridge=ridge,
            maxiter=maxiter, model_type=model_type, effect_group=effect_group,
            random_effect_sd=random_effect_sd, refractory_bounds_s=(0.0, 0.0),
            initial_fit=initial_fit,
            estimate_hessian_uncertainty=estimate_hessian_uncertainty,
            predictor_center=(
                predictor_scaling[name]["center"]
                if predictor_scaling is not None else None
            ),
            predictor_scale=(
                predictor_scaling[name]["scale"]
                if predictor_scaling is not None else None
            ),
        )
        return name, fit
    fitted = Parallel(n_jobs=min(int(n_jobs), len(requested)))(
        delayed(fit_one)(name, *spec)
        for name, spec in specifications.items() if name in requested
    )
    merged_fits = (
        dict(existing_result["fits"]) if existing_result is not None else {}
    )
    merged_fits.update(dict(fitted))
    merged_baselines = (
        dict(existing_result.get("baseline", {}))
        if existing_result is not None else {}
    )
    merged_baselines.update({name: baselines[name] for name in requested})
    return {
        "schema": "sm3-transition-models-v3",
        "risk_set": risk,
        "acquisition_risk_set": acquisition_risk,
        "fits": merged_fits,
        "baseline": merged_baselines,
        "model_type": model_type,
        "effect_group": effect_group,
        "random_effect_sd": random_effect_sd,
        "ridge": float(ridge),
        "hessian_uncertainty": bool(estimate_hessian_uncertainty),
        "last_refit_processes": requested,
    }


def fit_transition_models_by_animal(
    prepared_ranges, *, baseline="loglogistic", model_type="pooled",
    effect_group="day_id", n_jobs=6, ridge=1e-3, maxiter=300,
    random_effect_sd=0.5,
    tracked_predictors=DEFAULT_TRACKED_PREDICTORS,
    acquisition_predictors=DEFAULT_ACQUISITION_PREDICTORS,
    processes=None, existing_results=None, warm_start_results=None,
    show_progress=True, estimate_hessian_uncertainty=False,
):
    """Fit every requested animal/process pair in one shared worker pool.

    The returned mapping has the same complete per-animal result structure as
    repeated calls to :func:`fit_transition_models`.  Partial fits reuse the
    previous coefficients as optimizer starting values and preserve all fits
    for processes that were not requested.
    """
    process_names = ("switch", "loss", "acquisition")
    requested = process_names if processes is None else (
        (processes,) if isinstance(processes, str) else tuple(processes)
    )
    unknown = set(requested).difference(process_names)
    if not requested or unknown or len(set(requested)) != len(requested):
        raise ValueError(
            f"processes must contain unique values from {process_names}; "
            f"got {processes!r}"
        )
    partial = set(requested) != set(process_names)
    animals = tuple(prepared_ranges)
    if not animals:
        raise ValueError("prepared_ranges must contain at least one animal")
    if partial:
        if existing_results is None:
            raise ValueError(
                "A partial multi-animal refit requires existing_results."
            )
        missing_animals = set(animals).difference(existing_results)
        if missing_animals:
            raise ValueError(
                "existing_results is missing animals: "
                + ", ".join(sorted(missing_animals))
            )

    contexts = {}
    for animal in animals:
        prepared = prepared_ranges[animal]
        risk = prepared["risk_set"].copy()
        acquisition_risk = build_acquisition_candidate_risk_set(risk)
        if partial:
            seed = existing_results[animal]
        else:
            seed = {
                "schema": "sm3-transition-models-v3",
                "risk_set": risk,
                "acquisition_risk_set": acquisition_risk,
                "fits": {name: None for name in process_names},
                "baseline": {},
                "model_type": model_type,
                "effect_group": effect_group,
                "random_effect_sd": random_effect_sd,
                "ridge": float(ridge),
                "hessian_uncertainty": bool(estimate_hessian_uncertainty),
            }
        contexts[animal] = (prepared, risk, acquisition_risk, seed)

    def fit_pair(animal, process):
        prepared, _, _, seed = contexts[animal]
        warm_start_result = (
            warm_start_results.get(animal)
            if isinstance(warm_start_results, dict) else None
        )
        result = fit_transition_models(
            prepared, baseline=baseline, model_type=model_type,
            effect_group=effect_group, n_jobs=1, ridge=ridge,
            maxiter=maxiter, random_effect_sd=random_effect_sd,
            tracked_predictors=tracked_predictors,
            acquisition_predictors=acquisition_predictors,
            processes=(process,), existing_result=seed,
            warm_start_result=warm_start_result,
            estimate_hessian_uncertainty=estimate_hessian_uncertainty,
        )
        return animal, process, result["fits"][process], result["baseline"][process]

    tasks = [(animal, process) for animal in animals for process in requested]
    fitted_iterator = Parallel(
        n_jobs=min(max(int(n_jobs), 1), len(tasks)), prefer="threads",
        return_as="generator_unordered",
    )(
        delayed(fit_pair)(animal, process) for animal, process in tasks
    )
    fitted = list(tqdm(
        fitted_iterator, total=len(tasks), desc="Transition models",
        unit="fit", disable=not show_progress,
    ))

    output = {}
    for animal in animals:
        _, risk, acquisition_risk, seed = contexts[animal]
        fits = dict(seed["fits"]) if partial else {}
        baselines = dict(seed.get("baseline", {})) if partial else {}
        for fitted_animal, process, fit, process_baseline in fitted:
            if fitted_animal == animal:
                fits[process] = fit
                baselines[process] = process_baseline
        output[animal] = {
            "schema": "sm3-transition-models-v3",
            "risk_set": risk,
            "acquisition_risk_set": acquisition_risk,
            "fits": fits,
            "baseline": baselines,
            "model_type": model_type,
            "effect_group": effect_group,
            "random_effect_sd": random_effect_sd,
            "ridge": float(ridge),
            "hessian_uncertainty": bool(estimate_hessian_uncertainty),
            "last_refit_processes": requested,
        }
    return output


def transition_model_fingerprint(result):
    """Return a stable fingerprint of the risk rows stored with a fit."""
    if result.get("schema") != "sm3-transition-models-v3":
        raise ValueError("Expected an sm3-transition-models-v3 result")
    digest = hashlib.sha256()
    for name in ("risk_set", "acquisition_risk_set"):
        table = result.get(name)
        if not isinstance(table, pd.DataFrame):
            raise ValueError(f"Transition result has no DataFrame {name!r}")
        identity = [
            column for column in (
                "animal", "day_id", "block", "trial", "bout_id",
                "candidate_target", "time_s", "elapsed_s", "exposure_s",
                "current_state", "switch_event", "loss_event",
                "candidate_acquire_event",
            )
            if column in table.columns
        ]
        digest.update(name.encode("utf-8"))
        digest.update(str(table.shape).encode("ascii"))
        digest.update("\x1f".join(identity).encode("utf-8"))
        if identity:
            hashed = pd.util.hash_pandas_object(
                table.loc[:, identity], index=False,
            ).to_numpy(dtype=np.uint64, copy=False)
            digest.update(hashed.tobytes())
    return digest.hexdigest()


def validate_transition_model_result(result):
    """Validate a complete transition fit and return prediction diagnostics."""
    if result.get("schema") != "sm3-transition-models-v3":
        raise ValueError("Expected an sm3-transition-models-v3 result")
    risk = result.get("risk_set")
    acquisition = result.get("acquisition_risk_set")
    if not isinstance(risk, pd.DataFrame) or not isinstance(
        acquisition, pd.DataFrame
    ):
        raise ValueError("The transition result must retain both risk sets")
    specifications = {
        "switch": (risk.loc[risk.current_state.isin([1, 2])].copy(), "switch_event"),
        "loss": (risk.loc[risk.current_state.isin([1, 2])].copy(), "loss_event"),
        "acquisition": (acquisition.copy(), "candidate_acquire_event"),
    }
    fits = result.get("fits", {})
    if set(fits) != set(specifications):
        raise ValueError(
            "Transition result must contain switch, loss, and acquisition fits"
        )
    rows = []
    for process, (table, outcome) in specifications.items():
        fit = fits[process]
        if not isinstance(fit, dict):
            raise ValueError(f"The {process} fit is absent")
        table["event"] = table[outcome]
        _, probability = hazard_lm.predict_discrete_time_hazard(fit, table)
        probability = np.asarray(probability, float)
        valid = (
            probability.size > 0
            and np.all(np.isfinite(probability))
            and np.all((probability >= 0.0) & (probability <= 1.0))
        )
        if not valid:
            raise ValueError(f"The {process} fit produced invalid probabilities")
        rows.append({
            "process": process,
            "converged": bool(fit.get("converged", False)),
            "n_events": int(fit.get("n_events", table[outcome].sum())),
            "n_risk_rows": int(fit.get("n_rows", len(probability))),
            "mean_probability": float(np.mean(probability)),
            "maximum_probability": float(np.max(probability)),
            "train_nll": float(fit.get("train_nll", np.nan)),
        })
    return pd.DataFrame(rows)


def save_transition_gate_artifact(
    result, path, *, animal, configuration, report=None,
    overwrite=False, compress=3,
):
    """Atomically save one animal's complete transition gate for reuse."""
    diagnostics = validate_transition_model_result(result)
    unconverged = diagnostics.loc[~diagnostics["converged"], "process"].tolist()
    if unconverged:
        raise RuntimeError(
            "Refusing to save unconverged transition fits: "
            + ", ".join(unconverged)
        )
    path = Path(path).expanduser().resolve()
    if path.suffix.casefold() != ".joblib":
        raise ValueError("Transition artifacts must use a .joblib extension")
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Artifact already exists: {path}. Set overwrite=True explicitly."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "schema": TRANSITION_GATE_ARTIFACT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "animal": str(animal),
        "configuration": dict(configuration),
        "risk_fingerprint": transition_model_fingerprint(result),
        "model_result": result,
        "fit_diagnostics": diagnostics,
        "preparation_report": report,
    }
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(artifact, temporary, compress=int(compress))
    temporary.replace(path)
    return path


def load_transition_gate_artifact(
    path, *, expected_animal=None, expected_configuration=None,
    validate=True,
):
    """Load and verify a transition-gate artifact written by this module."""
    path = Path(path).expanduser().resolve()
    artifact = joblib.load(path)
    if artifact.get("schema") != TRANSITION_GATE_ARTIFACT_SCHEMA:
        raise TypeError(f"Not a {TRANSITION_GATE_ARTIFACT_SCHEMA} artifact: {path}")
    if (
        expected_animal is not None
        and artifact.get("animal") != str(expected_animal)
    ):
        raise ValueError(
            f"Artifact animal {artifact.get('animal')!r} does not match "
            f"{expected_animal!r}"
        )
    if (
        expected_configuration is not None
        and artifact.get("configuration") != dict(expected_configuration)
    ):
        raise ValueError(
            "The saved transition artifact configuration does not match the "
            "current notebook settings"
        )
    result = artifact.get("model_result")
    fingerprint = transition_model_fingerprint(result)
    if fingerprint != artifact.get("risk_fingerprint"):
        raise ValueError("The saved transition risk-set fingerprint is invalid")
    if validate:
        artifact["fit_diagnostics"] = validate_transition_model_result(result)
    artifact["path"] = path
    return artifact


def _common_transition_predictor_scaling(
    risk, tracked_predictors, acquisition_predictors,
):
    """Calculate one predictor scaling per animal for all stage-one days."""
    acquisition_risk = build_acquisition_candidate_risk_set(risk)
    specifications = _transition_process_specifications(
        risk, acquisition_risk, tracked_predictors, acquisition_predictors,
    )
    scaling = {}
    for process, (table, outcome, predictors) in specifications.items():
        clean = table.dropna(
            subset=["elapsed_s", "exposure_s", outcome, *predictors]
        )
        if clean.empty:
            raise ValueError(
                f"No complete rows are available to scale {process} predictors"
            )
        values = clean.loc[:, predictors].to_numpy(float)
        center = np.mean(values, axis=0)
        scale = np.std(values, axis=0)
        scale[scale < 1e-8] = 1.0
        scaling[process] = {"center": center, "scale": scale}
    return scaling


def _two_stage_meta_analysis(
    unit_parameters, *, confidence=0.95, unit_column="day_id",
    unit_label="day",
):
    """Combine independent stage-one coefficients using REML random effects."""
    confidence = float(confidence)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    rows = []
    grouping = ["process", "predictor"]
    for (process, predictor), group in unit_parameters.groupby(
        grouping, sort=False,
    ):
        valid = group.loc[
            group["eligible"]
            & np.isfinite(group["estimate_per_sd"])
            & np.isfinite(group["standard_error"])
            & group["standard_error"].gt(0)
        ].copy()
        n_units = len(valid)
        template = group.iloc[0]
        row = {
            "process": process,
            "predictor": predictor,
            "predictor_label": template["predictor_label"],
            "predictor_group": template["predictor_group"],
            "predictor_order": int(template["predictor_order"]),
            "n_units": int(n_units),
            "n_units_total": int(group[unit_column].nunique()),
            "confidence": confidence,
            "estimate_per_sd": np.nan,
            "standard_error": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "tau_between_units": np.nan,
            "method": (
                "REML random-effects meta-analysis with modified "
                "Hartung-Knapp interval"
            ),
        }
        row[f"n_{unit_label}s"] = row["n_units"]
        row[f"n_{unit_label}s_total"] = row["n_units_total"]
        row[f"tau_between_{unit_label}s"] = np.nan
        if n_units >= 2:
            estimates = valid["estimate_per_sd"].to_numpy(float)
            variances = np.square(valid["standard_error"].to_numpy(float))

            def restricted_nll(tau_squared):
                total_variance = variances + float(tau_squared)
                weights = 1.0 / total_variance
                mean = np.sum(weights * estimates) / np.sum(weights)
                return 0.5 * (
                    np.sum(np.log(total_variance))
                    + np.log(np.sum(weights))
                    + np.sum(weights * np.square(estimates - mean))
                )

            upper = max(
                1e-6,
                10.0 * float(np.var(estimates, ddof=1)),
                10.0 * float(np.max(variances)),
            )
            optimized = minimize_scalar(
                restricted_nll, bounds=(0.0, upper), method="bounded",
                options={"xatol": 1e-10},
            )
            tau_squared = max(float(optimized.x), 0.0)
            weights = 1.0 / (variances + tau_squared)
            mean = float(np.sum(weights * estimates) / np.sum(weights))
            q_scaled = float(
                np.sum(weights * np.square(estimates - mean)) / (n_units - 1)
            )
            mean_variance = max(1.0, q_scaled) / float(np.sum(weights))
            standard_error = float(np.sqrt(mean_variance))
            critical_value = float(
                student_t.ppf(0.5 + confidence / 2.0, df=n_units - 1)
            )
            row.update(
                estimate_per_sd=mean,
                standard_error=standard_error,
                ci_lower=mean - critical_value * standard_error,
                ci_upper=mean + critical_value * standard_error,
                tau_between_units=float(np.sqrt(tau_squared)),
            )
            row[f"tau_between_{unit_label}s"] = float(np.sqrt(tau_squared))
        rows.append(row)
    return pd.DataFrame(rows)


def fit_two_stage_transition_models_by_animal(
    prepared_ranges, *, baseline="loglogistic", n_jobs=6, ridge=1e-3,
    maxiter=300, block_random_effect_sd=0.5,
    tracked_predictors=DEFAULT_TRACKED_PREDICTORS,
    acquisition_predictors=DEFAULT_ACQUISITION_PREDICTORS,
    min_events_per_day=5, confidence=0.95, warm_start_results=None,
    show_progress=True, stage1_block_effect="random", inference_unit="day",
    min_events_per_unit=None,
):
    """Fit transition models by day or block, then combine coefficients.

    Day-level stage one uses either random block intercepts or a linear numeric
    block covariate. Block-level stage one fits each block as a pooled model.
    All fits use common animal-level predictor scaling. Stage two treats the
    selected inference units as independent and combines their Hessian-based
    coefficient estimates by REML meta-analysis.
    """
    inference_unit = str(inference_unit).strip().lower()
    if inference_unit not in {"day", "block"}:
        raise ValueError("inference_unit must be 'day' or 'block'")
    if min_events_per_unit is None:
        min_events_per_unit = min_events_per_day
    min_events_per_unit = int(min_events_per_unit)
    if min_events_per_unit < 1:
        raise ValueError("min_events_per_unit must be at least 1")
    stage1_block_effect = str(stage1_block_effect).strip().lower()
    if stage1_block_effect not in {"random", "linear", "none"}:
        raise ValueError(
            "stage1_block_effect must be 'random', 'linear', or 'none'"
        )
    if inference_unit == "day" and stage1_block_effect == "none":
        raise ValueError("day-level fits require a random or linear block effect")
    if inference_unit == "block" and stage1_block_effect != "none":
        raise ValueError("block-level fits require stage1_block_effect='none'")
    process_names = ("switch", "loss", "acquisition")

    def normalize_baseline(value):
        value = str(value).strip().lower().replace("-", "_")
        if value in {"exponential_decay", "decay"}:
            value = "exp_decay"
        if value in {"lognorm", "log_normal"}:
            value = "lognormal"
        return value

    if isinstance(baseline, dict):
        if set(baseline) != set(process_names):
            raise ValueError(
                "baseline must contain exactly switch, loss, and acquisition"
            )
        baselines = {
            process: normalize_baseline(baseline[process])
            for process in process_names
        }
    else:
        baselines = {
            process: normalize_baseline(baseline) for process in process_names
        }
    contexts = {}
    tasks = []
    for animal, prepared in prepared_ranges.items():
        risk = prepared["risk_set"].copy()
        if "day_id" not in risk:
            raise ValueError(f"{animal}: risk set has no day_id column")
        scaling = _common_transition_predictor_scaling(
            risk, tracked_predictors, acquisition_predictors,
        )
        contexts[animal] = {"risk": risk, "scaling": scaling}
        if inference_unit == "day":
            tasks.extend(
                (animal, str(day_id), None, str(day_id))
                for day_id in pd.unique(risk["day_id"].astype(str))
            )
        else:
            if "block" not in risk:
                raise ValueError(f"{animal}: risk set has no block column")
            units = risk.loc[:, ["day_id", "block"]].drop_duplicates()
            tasks.extend(
                (
                    animal, str(row.day_id), row.block,
                    f"{row.day_id}::block={row.block}",
                )
                for row in units.itertuples(index=False)
            )
    if not tasks:
        raise ValueError("No animal-days are available for two-stage fitting")

    def fit_unit(animal, day_id, block, unit_id):
        context = contexts[animal]
        day_mask = context["risk"]["day_id"].astype(str).eq(day_id)
        unit_mask = day_mask
        if inference_unit == "block":
            unit_mask &= context["risk"]["block"].astype(str).eq(str(block))
        unit_risk = context["risk"].loc[unit_mask].copy()
        acquisition_risk = build_acquisition_candidate_risk_set(unit_risk)
        specifications = _transition_process_specifications(
            unit_risk, acquisition_risk,
            tracked_predictors, acquisition_predictors,
        )
        warm_start = (
            warm_start_results.get(animal)
            if isinstance(warm_start_results, dict) else None
        )
        fits = {}
        parameter_tables = []
        for process, (table, outcome, predictors) in specifications.items():
            fit_predictors = tuple(predictors)
            fit_center = context["scaling"][process]["center"]
            fit_scale = context["scaling"][process]["scale"]
            if stage1_block_effect == "linear":
                table = table.copy()
                table["_two_stage_block_linear"] = pd.to_numeric(
                    table["block"], errors="coerce",
                )
                fit_predictors = (*fit_predictors, "_two_stage_block_linear")
            clean = table.dropna(
                subset=["elapsed_s", "exposure_s", outcome, *fit_predictors]
            ).copy()
            if stage1_block_effect == "linear":
                block_values = clean["_two_stage_block_linear"].to_numpy(float)
                block_center = (
                    float(np.mean(block_values)) if len(block_values) else 0.0
                )
                block_scale = (
                    float(np.std(block_values)) if len(block_values) else 1.0
                )
                if block_scale < 1e-8:
                    block_scale = 1.0
                fit_center = np.r_[fit_center, block_center]
                fit_scale = np.r_[fit_scale, block_scale]
            n_events = int(clean[outcome].sum())
            fit_error = None
            fit = None
            if n_events >= min_events_per_unit:
                clean["event"] = clean[outcome]
                initial_fit = (
                    warm_start.get("fits", {}).get(process)
                    if isinstance(warm_start, dict) else None
                )
                try:
                    fit = hazard_lm.fit_discrete_time_hazard(
                        clean, baseline=baselines[process],
                        predictors=fit_predictors, ridge=ridge, maxiter=maxiter,
                        model_type=(
                            "random" if stage1_block_effect == "random"
                            else "pooled"
                        ),
                        effect_group="block",
                        random_effect_sd=float(block_random_effect_sd),
                        refractory_bounds_s=(0.0, 0.0),
                        initial_fit=initial_fit,
                        estimate_hessian_uncertainty=True,
                        predictor_center=fit_center,
                        predictor_scale=fit_scale,
                    )
                except Exception as exc:
                    fit_error = f"{type(exc).__name__}: {exc}"
            fits[process] = fit
            if fit is not None:
                process_table = transition_parameter_table(
                    {"fits": {process: fit}}, confidence=confidence,
                )
                process_table = process_table.loc[
                    process_table["predictor"].isin(predictors)
                ].copy()
                converged = bool(fit["converged"])
            else:
                process_table = pd.DataFrame({
                    "process": process,
                    "predictor": predictors,
                    "predictor_label": [
                        transition_predictor_label(name) for name in predictors
                    ],
                    "predictor_group": [
                        transition_predictor_group(name) for name in predictors
                    ],
                    "predictor_order": np.arange(len(predictors)),
                    "estimate_per_sd": np.nan,
                    "standard_error": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "confidence": float(confidence),
                    "uncertainty_method": None,
                })
                converged = False
            process_table["day_id"] = day_id
            process_table["unit_id"] = unit_id
            if inference_unit == "block":
                process_table["block"] = block
            process_table["n_events"] = n_events
            process_table["n_rows"] = len(clean)
            process_table["converged"] = converged
            process_table["fit_error"] = fit_error
            process_table["eligible"] = (
                converged
                & (n_events >= min_events_per_unit)
                & np.isfinite(process_table["standard_error"])
                & process_table["standard_error"].gt(0)
            )
            parameter_tables.append(process_table)
        model = {
            "schema": f"sm3-transition-two-stage-{inference_unit}-v1",
            "unit_id": unit_id,
            "day_id": day_id,
            "block": block,
            "fits": fits,
            "baseline": baselines,
            "risk_set": unit_risk,
            "acquisition_risk_set": acquisition_risk,
        }
        return animal, unit_id, model, pd.concat(
            parameter_tables, ignore_index=True,
        )

    fitted_iterator = Parallel(
        n_jobs=min(max(int(n_jobs), 1), len(tasks)), prefer="threads",
        return_as="generator_unordered",
    )(
        delayed(fit_unit)(animal, day_id, block, unit_id)
        for animal, day_id, block, unit_id in tasks
    )
    fitted = list(tqdm(
        fitted_iterator, total=len(tasks),
        desc=f"Two-stage {inference_unit} models",
        unit=inference_unit, disable=not show_progress,
    ))

    output = {}
    for animal in prepared_ranges:
        unit_models = {
            unit_id: model for fitted_animal, unit_id, model, _ in fitted
            if fitted_animal == animal
        }
        unit_tables = [
            table for fitted_animal, _, _, table in fitted
            if fitted_animal == animal
        ]
        unit_parameters = pd.concat(unit_tables, ignore_index=True)
        summary = _two_stage_meta_analysis(
            unit_parameters, confidence=confidence, unit_column="unit_id",
            unit_label=inference_unit,
        )
        output[animal] = {
            "schema": "sm3-transition-two-stage-v1",
            "unit_models": unit_models,
            "unit_parameters": unit_parameters,
            "summary": summary,
            "inference_unit": inference_unit,
            "predictor_scaling": contexts[animal]["scaling"],
            "stage1_model_type": (
                "random" if stage1_block_effect == "random" else "pooled"
            ),
            "stage1_block_effect": stage1_block_effect,
            "stage1_effect_group": (
                "block" if stage1_block_effect == "random" else None
            ),
            "block_random_effect_sd": (
                float(block_random_effect_sd)
                if stage1_block_effect == "random" else None
            ),
            "min_events_per_unit": min_events_per_unit,
            "confidence": float(confidence),
        }
        if inference_unit == "day":
            output[animal]["day_models"] = unit_models
            output[animal]["daily_parameters"] = unit_parameters
            output[animal]["min_events_per_day"] = min_events_per_unit
        else:
            output[animal]["block_models"] = unit_models
            output[animal]["block_parameters"] = unit_parameters
            output[animal]["min_events_per_block"] = min_events_per_unit
    return output


def fit_two_stage_transition_models_by_block(
    prepared_ranges, *, min_events_per_block=5, **kwargs,
):
    """Fit each block separately and combine coefficients across blocks."""
    return fit_two_stage_transition_models_by_animal(
        prepared_ranges, inference_unit="block", stage1_block_effect="none",
        min_events_per_unit=min_events_per_block, **kwargs,
    )


def _bootstrap_transition_days(prepared_range, rng, cluster_column="day_id"):
    """Resample whole days and give repeated draws unique group identities."""
    risk = prepared_range["risk_set"]
    if cluster_column not in risk:
        raise ValueError(f"Bootstrap cluster column is absent: {cluster_column}")
    clusters = tuple(pd.unique(risk[cluster_column].astype(str)))
    if len(clusters) < 2:
        raise ValueError(
            f"Day bootstrap requires at least two {cluster_column} values; "
            f"found {len(clusters)}"
        )
    sampled = rng.choice(clusters, size=len(clusters), replace=True)
    pieces = []
    cluster_text = risk[cluster_column].astype(str)
    for draw_index, source_cluster in enumerate(sampled):
        piece = risk.loc[cluster_text.eq(source_cluster)].copy()
        piece[cluster_column] = (
            f"{source_cluster}__bootstrap_draw_{draw_index:03d}"
        )
        pieces.append(piece)
    output = dict(prepared_range)
    output["risk_set"] = pd.concat(pieces, ignore_index=True)
    return output


def bootstrap_transition_parameters_by_animal(
    prepared_ranges, fitted_results, *, n_bootstrap=50,
    cluster_column="day_id", n_jobs=12, random_state=20260910,
    maxiter=300, cache_dir=None, show_progress=True, replicate_jobs=1,
):
    """Day-cluster bootstrap coefficients for all animals and processes.

    Each completed replicate is optionally cached as a CSV. Re-running with
    the same model/data signature resumes from those files. The original fits
    warm-start baseline and shared predictor coefficients; changed bootstrap
    group structures are initialized independently. By default replicates are
    sequential and the worker pool is used within each replicate, matching the
    original animal-by-process fit and avoiding competing optimizer batches.
    """
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least 2")
    animals = tuple(prepared_ranges)
    if set(animals) != set(fitted_results):
        raise ValueError("prepared_ranges and fitted_results must have the same animals")

    reference = fitted_results[animals[0]]
    configuration_names = (
        "model_type", "effect_group", "random_effect_sd", "ridge",
    )
    for animal in animals[1:]:
        candidate = fitted_results[animal]
        for name in configuration_names:
            if repr(candidate.get(name)) != repr(reference.get(name)):
                raise ValueError(
                    f"All animals must share {name} for a joint bootstrap"
                )
        if candidate.get("baseline") != reference.get("baseline"):
            raise ValueError("All animals must share transition baselines")

    tracked_predictors = tuple(reference["fits"]["switch"]["predictors"])
    if tuple(reference["fits"]["loss"]["predictors"]) != tracked_predictors:
        raise ValueError("Switch and loss must share predictors for bootstrapping")
    acquisition_predictors = tuple(
        reference["fits"]["acquisition"]["predictors"]
    )
    signature_parts = [
        "sm3-transition-day-bootstrap-v2",
        tuple(sorted(animals)), reference.get("baseline"),
        tuple((name, repr(reference.get(name))) for name in configuration_names),
        tracked_predictors, acquisition_predictors, cluster_column,
        int(random_state), int(maxiter),
    ]
    for animal in animals:
        risk = prepared_ranges[animal]["risk_set"]
        counts = risk[cluster_column].astype(str).value_counts().sort_index()
        data_columns = sorted(set(
            [
                cluster_column, "current_state", "next_state", "elapsed_s",
                "exposure_s", "switch_event", "loss_event", "acquire_event",
                "target_left_reward_distance_deg",
                "target_right_reward_distance_deg",
            ]
            + list(tracked_predictors) + list(acquisition_predictors)
        ).intersection(risk.columns))
        sample_size = min(len(risk), 8192)
        sample_indices = np.unique(np.linspace(
            0, max(len(risk) - 1, 0), num=sample_size, dtype=int,
        ))
        sampled = risk.iloc[sample_indices].loc[:, data_columns]
        data_digest = hashlib.sha256(
            pd.util.hash_pandas_object(
                sampled, index=True,
            ).to_numpy(dtype=np.uint64).tobytes()
        ).hexdigest()[:16]
        event_totals = tuple(
            (column, int(risk[column].sum()))
            for column in ("switch_event", "loss_event", "acquire_event")
            if column in risk
        )
        signature_parts.append(
            (
                animal, len(risk), tuple(counts.items()), event_totals,
                tuple(data_columns), sample_size, data_digest,
            )
        )
    fingerprint = hashlib.sha256(
        repr(tuple(signature_parts)).encode("utf-8")
    ).hexdigest()[:12]

    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir).expanduser().resolve()
        cache_path.mkdir(parents=True, exist_ok=True)

    def replicate_path(index):
        return (
            cache_path / f"transition_bootstrap_{fingerprint}_{index:04d}.csv"
            if cache_path is not None else None
        )

    completed, missing = [], []
    for bootstrap_index in range(n_bootstrap):
        path = replicate_path(bootstrap_index)
        if path is not None and path.is_file():
            cached = pd.read_csv(path)
            required = {
                "bootstrap", "animal", "process", "predictor",
                "estimate_per_sd", "converged",
            }
            if required.issubset(cached.columns):
                completed.append(cached)
                continue
        missing.append(bootstrap_index)

    replicate_jobs = int(replicate_jobs)
    if replicate_jobs < 1:
        raise ValueError("replicate_jobs must be at least 1")
    replicate_workers = min(
        replicate_jobs, max(int(n_jobs), 1), max(len(missing), 1),
    )
    fit_workers = max(int(n_jobs) // replicate_workers, 1)

    def fit_replicate(bootstrap_index):
        resampled = {}
        for animal_index, animal in enumerate(animals):
            resampled[animal] = _bootstrap_transition_days(
                prepared_ranges[animal],
                np.random.default_rng([
                    int(random_state), bootstrap_index, animal_index,
                ]),
                cluster_column=cluster_column,
            )
        models = fit_transition_models_by_animal(
            resampled, baseline=reference["baseline"],
            model_type=reference["model_type"],
            effect_group=reference["effect_group"], n_jobs=fit_workers,
            ridge=reference["ridge"], maxiter=maxiter,
            random_effect_sd=reference["random_effect_sd"],
            tracked_predictors=tracked_predictors,
            acquisition_predictors=acquisition_predictors,
            warm_start_results=fitted_results,
            show_progress=False,
        )
        table = animal_table({
            animal: transition_parameter_table(model)
            for animal, model in models.items()
        })
        table["bootstrap"] = bootstrap_index
        convergence = {
            (animal, process): bool(fit["converged"])
            for animal, model in models.items()
            for process, fit in model["fits"].items()
        }
        table["converged"] = [
            convergence[(animal, process)]
            for animal, process in zip(table["animal"], table["process"])
        ]
        path = replicate_path(bootstrap_index)
        if path is not None:
            table.to_csv(path, index=False)
        return table

    if missing:
        fitted_iterator = Parallel(
            n_jobs=replicate_workers, prefer="threads",
            return_as="generator_unordered",
        )(delayed(fit_replicate)(index) for index in missing)
        completed.extend(tqdm(
            fitted_iterator, total=n_bootstrap, initial=len(completed),
            desc="Day bootstrap", unit="replicate",
            disable=not show_progress,
        ))
    elif show_progress:
        tqdm(
            total=n_bootstrap, initial=n_bootstrap, desc="Day bootstrap",
            unit="replicate",
        ).close()
    output = pd.concat(completed, ignore_index=True)
    output = output.sort_values(
        ["bootstrap", "animal", "process", "predictor"],
        kind="stable",
    ).reset_index(drop=True)
    output.attrs.update(
        n_bootstrap=n_bootstrap, cluster_column=cluster_column,
        random_state=int(random_state), cache_fingerprint=fingerprint,
    )
    return output


def _reward_distance_spline_spec(values, df=5, degree=3):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size < 20:
        raise ValueError("Too few finite reward-distance observations for a spline")
    degree = int(degree); df = int(df)
    if degree != 3:
        raise ValueError("Only cubic reward-distance splines are currently supported")
    if df < degree + 1:
        raise ValueError("spline_df must be at least 4")
    lo, hi = np.quantile(values, [.01, .99])
    if not np.isfinite(lo + hi) or hi <= lo:
        raise ValueError("Reward distance has no usable range")
    n_internal = df - degree
    inner = np.quantile(values, np.linspace(0, 1, n_internal + 2)[1:-1])
    knots = np.r_[np.repeat(lo, degree + 1), inner,
                  np.repeat(hi, degree + 1)]
    return {"degree": degree, "df": df, "lo": float(lo), "hi": float(hi),
            "knots": np.asarray(knots, float)}


def _reward_distance_spline_basis(values, specification):
    values = np.asarray(values, float)
    clipped = np.clip(values, specification["lo"], specification["hi"])
    basis = BSpline.design_matrix(
        clipped, specification["knots"], specification["degree"],
        extrapolate=False,
    ).toarray()
    # Drop one partition-of-unity column because the hazard baseline supplies
    # the intercept. The remaining columns have exactly spline_df degrees.
    return basis[:, 1:]


def _augment_reward_distance_spline(table, distance_column, specification=None,
                                    df=5):
    output = table.copy()
    if specification is None:
        specification = _reward_distance_spline_spec(output[distance_column], df=df)
    basis = _reward_distance_spline_basis(output[distance_column], specification)
    names = tuple(f"{distance_column}__spline_{index + 1}" for index in range(basis.shape[1]))
    for index, name in enumerate(names):
        output[name] = basis[:, index]
    return output, specification, names


def _hazard_fit_nll(fit, table):
    indices, probability = hazard_lm.predict_discrete_time_hazard(fit, table)
    y = table.loc[indices, "event"].to_numpy(float)
    probability = np.clip(probability, 1e-300, 1 - 1e-12)
    return float(-np.sum(y * np.log(probability) + (1 - y) * np.log1p(-probability)))


def _summarize_occupancy_curves(curves, value_column, min_coverage_fraction=.70,
                                unit_weighting="equal"):
    groups=list(curves.groupby("unit_id"));total=len(groups)
    lo=min(g.distance_deg.min() for _,g in groups)
    hi=max(g.distance_deg.max() for _,g in groups)
    grid=np.linspace(lo,hi,250);rows=[]
    for unit_id,group in groups:
        group=group.sort_values("distance_deg")
        use=(grid>=group.distance_deg.min())&(grid<=group.distance_deg.max())
        weight=(float(group.n_observations.iloc[0])
                if unit_weighting=="observations" else 1.)
        rows.extend({"unit_id":unit_id,"distance_deg":x,"value":y,"weight":weight}
                    for x,y in zip(grid[use],np.interp(
                        grid[use],group.distance_deg,group[value_column])))
    aligned=pd.DataFrame(rows);summary=[]
    minimum=max(1,int(np.ceil(float(min_coverage_fraction)*total)))
    for distance,group in aligned.groupby("distance_deg",sort=True):
        if len(group)<minimum: continue
        value=group.value.to_numpy(float);weight=group.weight.to_numpy(float)
        mean=np.average(value,weights=weight)
        neff=weight.sum()**2/np.sum(weight**2)
        denominator=weight.sum()-np.sum(weight**2)/weight.sum()
        variance=(np.sum(weight*(value-mean)**2)/denominator
                  if len(value)>1 and denominator>0 else np.nan)
        sem=np.sqrt(variance)/np.sqrt(neff) if neff>0 else np.nan
        summary.append({"distance_deg":distance,"mean":mean,"sem":sem,
                        "ci95":1.96*sem,"n_units":len(group),
                        "coverage_fraction":len(group)/total})
    return aligned,pd.DataFrame(summary)


def fit_tracking_probability_distance(
    prepared_range, *, spline_df=5, distance_bin_width_deg=.25,
    min_coverage_fraction=.70, unit_weighting="equal", ridge=1e-3,
):
    """Fit session-specific adjusted tracking-probability splines.

    The outcome is held-out SM3 p(T1)+p(T2). Models use fractional-binomial
    likelihood on session-by-distance bins and adjust for visibility, trial
    time, and trial progress. Session curves are the inferential units.
    """
    occupancy=prepared_range.get("occupancy",pd.DataFrame()).copy()
    if occupancy.empty:
        raise ValueError("Re-run prepare_transition_range to create the occupancy table")
    if unit_weighting not in {"equal","observations"}:
        raise ValueError("unit_weighting must be equal or observations")
    width=float(distance_bin_width_deg)
    occupancy["unit_id"]=(occupancy.day_id.astype(str)+"_b"+
                           occupancy.block.astype(int).astype(str))
    occupancy["distance_bin"]=(np.floor(
        occupancy.nearest_target_reward_distance_deg/width)*width+width/2)
    binned=(occupancy.groupby(["unit_id","distance_bin"],observed=True)
            .agg(tracking_probability=("tracking_probability","mean"),
                 target_visibility=("target_visibility","mean"),
                 trial_time_s=("trial_time_s","mean"),
                 trial_progress=("trial_progress","mean"),
                 n_observations=("tracking_probability","size"))
            .reset_index().rename(columns={"distance_bin":"distance_deg"}))
    global_spec=_reward_distance_spline_spec(
        occupancy.nearest_target_reward_distance_deg,spline_df
    )
    controls=("target_visibility","trial_time_s","trial_progress")
    fitted=[];curve_rows=[]
    for unit_id,table in binned.groupby("unit_id",sort=False):
        table=table.copy();basis=_reward_distance_spline_basis(
            table.distance_deg,global_spec)
        raw=table.loc[:,controls].to_numpy(float)
        center=np.mean(raw,axis=0);scale=np.std(raw,axis=0);scale[scale<1e-8]=1
        design=np.column_stack([np.ones(len(table)),basis,(raw-center)/scale])
        y=np.clip(table.tracking_probability.to_numpy(float),1e-6,1-1e-6)
        weight=table.n_observations.to_numpy(float)
        def objective(beta):
            eta=design@beta
            loglik=weight*(y*(-np.logaddexp(0,-eta))+(1-y)*(-np.logaddexp(0,eta)))
            return float(-np.sum(loglik)+.5*float(ridge)*np.sum(beta[1:]**2))
        result=minimize(objective,np.r_[np.log(np.mean(y)/(1-np.mean(y))),
                                        np.zeros(design.shape[1]-1)],method="L-BFGS-B")
        lo=table.distance_deg.min();hi=table.distance_deg.max()
        grid=np.linspace(lo,hi,200);grid_basis=_reward_distance_spline_basis(grid,global_spec)
        grid_design=np.column_stack([np.ones(len(grid)),grid_basis,
                                     np.zeros((len(grid),len(controls)))])
        prediction=expit(grid_design@result.x)
        nobs=int(weight.sum())
        curve_rows.extend({"unit_id":unit_id,"distance_deg":x,
                           "adjusted_probability":p,"n_observations":nobs}
                          for x,p in zip(grid,prediction))
        fitted.append({"unit_id":unit_id,"converged":bool(result.success),
                       "n_bins":len(table),"n_observations":nobs,
                       "parameters":result.x})
    adjusted_curves=pd.DataFrame(curve_rows)
    aligned,summary=_summarize_occupancy_curves(
        adjusted_curves,"adjusted_probability",min_coverage_fraction,unit_weighting
    )
    return {"schema":"sm3-tracking-probability-distance-v1",
            "occupancy":occupancy,"empirical_bins":binned,
            "session_fits":pd.DataFrame(fitted),
            "adjusted_curves":adjusted_curves,"aligned_curves":aligned,
            "summary":summary,"spline_spec":global_spec,
            "unit_weighting":unit_weighting,
            "min_coverage_fraction":float(min_coverage_fraction)}


def _tracking_occupancy_bins(occupancy, bin_sec=.10):
    """Aggregate aligned soft states into trial-contained temporal bins."""
    table=occupancy.copy();width=float(bin_sec)
    if not np.isfinite(width) or width<=0: raise ValueError("bin_sec must be positive")
    table["unit_id"]=(table.day_id.astype(str)+"_b"+
                       table.block.astype(int).astype(str))
    table["trial_id"]=(table.unit_id+"_t"+table.trial.astype(int).astype(str))
    table["time_bin"] = np.floor(table.trial_time_s/width).astype(int)
    controls=["target_visibility","trial_time_s","trial_progress"]
    return (table.groupby(["day_id","block","unit_id","trial","trial_id","time_bin"],
                          observed=True)
            .agg(tracking_success=("tracking_probability","sum"),
                 n_steps=("tracking_probability","size"),
                 nearest_target_reward_distance_deg=(
                     "nearest_target_reward_distance_deg","mean"),
                 **{name:(name,"mean") for name in controls})
            .reset_index())


def _fit_tracking_occupancy_one(
    train, distance_form, *, model_type="pooled", effect_group="day_id",
    spline_df=5, ridge=1e-3, random_effect_sd=.5, maxiter=300,
):
    form=str(distance_form).lower()
    if form not in {"null","linear","spline"}:
        raise ValueError("distance_form must be null, linear, or spline")
    distance="nearest_target_reward_distance_deg"
    controls=("target_visibility","trial_time_s","trial_progress")
    clean=train.dropna(subset=[distance,*controls,"tracking_success","n_steps"]).copy()
    spline_spec=None
    if form=="null": distance_design=np.empty((len(clean),0));distance_names=()
    elif form=="linear":
        distance_design=clean[[distance]].to_numpy(float);distance_names=(distance,)
    else:
        spline_spec=_reward_distance_spline_spec(clean[distance],df=spline_df)
        distance_design=_reward_distance_spline_basis(clean[distance],spline_spec)
        distance_names=tuple(f"distance_spline_{i+1}" for i in range(distance_design.shape[1]))
    raw=np.column_stack([distance_design,clean.loc[:,controls].to_numpy(float)])
    center=np.mean(raw,axis=0);scale=np.std(raw,axis=0);scale[scale<1e-8]=1
    x=(raw-center)/scale
    requested,effective,group_design,effect_spec,group_labels=(
        hazard_lm.resolve_effect_structure(clean,model_type,effect_group)
    )
    ng=group_design.shape[1] if effective!="pooled" else 0
    design=np.column_stack([np.ones(len(clean)),x,group_design if ng else np.empty((len(clean),0))])
    y=clean.tracking_success.to_numpy(float)
    n=clean.n_steps.to_numpy(float)
    initial_p=np.clip(y.sum()/n.sum(),1e-5,1-1e-5)
    initial=np.r_[np.log(initial_p/(1-initial_p)),np.zeros(design.shape[1]-1)]
    fixed_stop=1+x.shape[1]
    def objective(beta):
        eta=design@beta
        loglik=y*(-np.logaddexp(0,-eta))+(n-y)*(-np.logaddexp(0,eta))
        penalty=.5*float(ridge)*np.sum(beta[1:fixed_stop]**2)
        if effective=="random" and ng:
            scales=hazard_lm.random_effect_scales(effect_spec,random_effect_sd)
            penalty+=.5*np.sum((beta[-ng:]/scales)**2)
        return float(-np.sum(loglik)+penalty)
    with hazard_lm.threadpool_limits(limits=1):
        result=minimize(objective,initial,method="L-BFGS-B",
                        options={"maxiter":int(maxiter),"ftol":1e-10})
    return {"distance_form":form,"parameters":result.x,
            "distance_names":distance_names,"controls":controls,
            "predictor_center":center,"predictor_scale":scale,
            "spline_spec":spline_spec,"model_type_requested":requested,
            "model_type":effective,"effect_group":effect_group,
            "effect_design_spec":effect_spec,"effect_groups":group_labels,
            "n_group_parameters":ng,"converged":bool(result.success),
            "message":str(result.message),"train_nll":float(objective(result.x)),
            "n_bins":len(clean),"n_steps":int(n.sum())}


def _predict_tracking_occupancy(fit, table):
    distance="nearest_target_reward_distance_deg";controls=fit["controls"]
    clean=table.dropna(subset=[distance,*controls]).copy();form=fit["distance_form"]
    if form=="null": dd=np.empty((len(clean),0))
    elif form=="linear": dd=clean[[distance]].to_numpy(float)
    else: dd=_reward_distance_spline_basis(clean[distance],fit["spline_spec"])
    raw=np.column_stack([dd,clean.loc[:,controls].to_numpy(float)])
    x=(raw-fit["predictor_center"])/fit["predictor_scale"]
    if fit["model_type"]=="pooled": gd=np.empty((len(clean),0))
    else: gd=hazard_lm.effect_design_from_spec(clean,fit["effect_design_spec"])
    design=np.column_stack([np.ones(len(clean)),x,gd])
    return clean.index.to_numpy(),expit(design@fit["parameters"])


def fit_tracking_probability_model_comparison(
    prepared_range, *, n_folds=5, seed=1, bin_sec=.10, spline_df=5,
    model_type="pooled", effect_group=("day_id","block"),
    ridge=1e-3, random_effect_sd=(.5,.5), maxiter=300, n_jobs=12,
):
    """Trial-grouped CV comparison of null, linear, and spline occupancy models."""
    occupancy=prepared_range.get("occupancy",pd.DataFrame())
    if occupancy.empty: raise ValueError(
        "Re-run prepare_transition_range after reloading switch_lm"
    )
    bins=_tracking_occupancy_bins(occupancy,bin_sec)
    rng=np.random.default_rng(seed);fold_lookup={}
    for _,group in bins[["unit_id","trial_id"]].drop_duplicates().groupby("unit_id"):
        trials=group.trial_id.to_numpy().copy();rng.shuffle(trials)
        for index,trial in enumerate(trials): fold_lookup[trial]=index%int(n_folds)+1
    bins["fold"]=bins.trial_id.map(fold_lookup).astype(int)
    forms=("null","linear","spline")
    def task(form,fold):
        train=bins.loc[bins.fold!=fold];test=bins.loc[bins.fold==fold]
        fit=_fit_tracking_occupancy_one(
            train,form,model_type=model_type,effect_group=effect_group,
            spline_df=spline_df,ridge=ridge,random_effect_sd=random_effect_sd,
            maxiter=maxiter)
        indices,prediction=_predict_tracking_occupancy(fit,test)
        selected=test.loc[indices].copy();selected["prediction"]=prediction
        selected["distance_form"]=form;selected["cv_fold"]=fold
        return form,fold,fit,selected
    tasks=[(form,fold) for form in forms for fold in range(1,int(n_folds)+1)]
    fitted=Parallel(n_jobs=min(int(n_jobs),len(tasks)),prefer="threads")(
        delayed(task)(form,fold) for form,fold in tasks)
    predictions=pd.concat([item[3] for item in fitted],ignore_index=True)
    rows=[]
    for form,group in predictions.groupby("distance_form",sort=False):
        y=group.tracking_success.to_numpy(float);n=group.n_steps.to_numpy(float)
        p=np.clip(group.prediction.to_numpy(float),1e-12,1-1e-12)
        nll=-np.sum(y*np.log(p)+(n-y)*np.log1p(-p))
        observed=y/n;brier=np.sum(n*(observed-p)**2)/np.sum(n)
        rows.append({"distance_form":form,"cv_nll_per_step":nll/np.sum(n),
                     "cv_brier":brier,"n_steps":int(np.sum(n)),
                     "folds_converged":sum(item[2]["converged"] for item in fitted
                                           if item[0]==form),
                     "n_folds":int(n_folds)})
    comparison=pd.DataFrame(rows);null=float(comparison.loc[
        comparison.distance_form=="null","cv_nll_per_step"].iloc[0])
    comparison["cv_nll_improvement_vs_null"]=null-comparison.cv_nll_per_step
    full={form:_fit_tracking_occupancy_one(
        bins,form,model_type=model_type,effect_group=effect_group,
        spline_df=spline_df,ridge=ridge,random_effect_sd=random_effect_sd,maxiter=maxiter)
          for form in forms}
    return {"schema":"sm3-tracking-occupancy-comparison-v1","bins":bins,
            "cv_predictions":predictions,"comparison":comparison,
            "fold_fits":{form:[item[2] for item in fitted if item[0]==form]
                         for form in forms},"full_fits":full,
            "model_type":model_type,"effect_group":effect_group,
            "n_folds":int(n_folds),"bin_sec":float(bin_sec)}


def plot_tracking_probability_model_comparison(result,*,n_distance_bins=20):
    """Plot held-out occupancy curves and predictive model-comparison metrics."""
    import matplotlib.pyplot as plt
    predictions=result["cv_predictions"].copy();forms=("null","linear","spline")
    labels={"null":"No distance","linear":"Linear","spline":"Spline"}
    colors={"null":"#999999","linear":"#D55E00","spline":"#0072B2"}
    figure,axes=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
    edges=np.quantile(predictions.nearest_target_reward_distance_deg,
                      np.linspace(0,1,int(n_distance_bins)+1));edges=np.unique(edges)
    predictions["distance_bin"]=pd.cut(
        predictions.nearest_target_reward_distance_deg,edges,include_lowest=True)
    empirical=(predictions.loc[predictions.distance_form=="null"]
        .groupby("distance_bin",observed=True).agg(
            distance=("nearest_target_reward_distance_deg","mean"),
            success=("tracking_success","sum"),n=("n_steps","sum")).reset_index())
    axes[0].scatter(empirical.distance,empirical.success/empirical.n,
                    color="black",s=22,label="Observed soft occupancy",zorder=4)
    for form in forms:
        curve=(predictions.loc[predictions.distance_form==form]
            .groupby("distance_bin",observed=True).apply(lambda g:pd.Series({
                "distance":np.average(g.nearest_target_reward_distance_deg,weights=g.n_steps),
                "prediction":np.average(g.prediction,weights=g.n_steps)}),
                include_groups=False).reset_index())
        axes[0].plot(curve.distance,curve.prediction,"o-",ms=3,lw=2,
                     color=colors[form],label=labels[form])
    axes[0].set(xlabel="Nearest target → reward distance (deg)",ylabel="P(tracking)",
                ylim=(0,1),title="Held-out tracking occupancy")
    axes[0].legend(frameon=False);axes[0].grid(alpha=.2)
    comparison=result["comparison"].set_index("distance_form").loc[list(forms)]
    axes[1].bar(range(3),comparison.cv_nll_improvement_vs_null,
                color=[colors[x] for x in forms]);axes[1].axhline(0,color="k",lw=1)
    axes[1].set_xticks(range(3),[labels[x] for x in forms],rotation=20)
    axes[1].set_ylabel("Held-out NLL improvement / step")
    axes[1].set_title("Log-score improvement vs no distance")
    axes[2].bar(range(3),comparison.cv_brier,color=[colors[x] for x in forms])
    axes[2].set_xticks(range(3),[labels[x] for x in forms],rotation=20)
    axes[2].set_ylabel("Held-out Brier score");axes[2].set_title("Lower is better")
    return figure,axes,comparison.reset_index()


def plot_tracking_probability_distance(result, *, show_sessions=True):
    """Plot empirical soft SM3 occupancy and adjusted session spline mean."""
    import matplotlib.pyplot as plt
    figure,axis=plt.subplots(figsize=(7.5,4.8),constrained_layout=True)
    if show_sessions:
        for _,curve in result["adjusted_curves"].groupby("unit_id"):
            axis.plot(curve.distance_deg,curve.adjusted_probability,
                      color="#0072B2",alpha=.09,lw=.7)
    summary=result["summary"]
    axis.plot(summary.distance_deg,summary["mean"],color="#0072B2",lw=2.4,
              label="Adjusted spline")
    axis.fill_between(summary.distance_deg,
                      summary["mean"]-summary.ci95,
                      summary["mean"]+summary.ci95,
                      color="#0072B2",alpha=.20)
    empirical=result["empirical_bins"]
    pooled=(empirical.groupby("distance_deg",observed=True)
            .apply(lambda g: pd.Series({
                "probability":np.average(g.tracking_probability,weights=g.n_observations),
                "n":g.n_observations.sum()}),include_groups=False).reset_index())
    axis.scatter(pooled.distance_deg,pooled.probability,s=18,color="black",alpha=.55,
                 label="Empirical soft occupancy")
    axis.set(xlim=(0,None),ylim=(0,1),xlabel="Nearest target → reward distance (deg)",
             ylabel="P(tracking) = 1 − P(nontracking)",
             title="SM3 attentional engagement by reward proximity")
    axis.grid(alpha=.2);axis.legend(frameon=False)
    coverage=axis.twinx();coverage.plot(summary.distance_deg,
        100*summary.coverage_fraction,color=".45",ls="--",lw=1.1)
    coverage.set_ylabel("Sessions contributing (%)",color=".4")
    coverage.tick_params(axis="y",colors=".4");coverage.set_ylim(0,105)
    return figure,axis,coverage,pooled


def fit_engagement_reward_distance_splines(
    prepared_range, *, spline_df=5, baseline=None, model_type="pooled",
    effect_group="day_id", n_jobs=2, ridge=1e-3, maxiter=300,
    random_effect_sd=0.5,
):
    """Compare linear and cubic-spline reward-distance engagement models.

    Acquisition uses a candidate target's reward distance in a competing-risk
    table; loss uses the currently tracked target. Both also control for the
    other target's absolute reward distance and use identical nuisance terms.
    """
    risk = prepared_range["risk_set"].copy()
    acquisition_risk = build_acquisition_candidate_risk_set(risk)
    if baseline is None:
        baseline = {"acquisition": "loglogistic", "loss": "weibull"}
    elif isinstance(baseline, str):
        baseline = {"acquisition": baseline, "loss": baseline}
    else:
        baseline = dict(baseline)

    acquisition_controls = tuple(
        name for name in DEFAULT_ACQUISITION_PREDICTORS
        if name != "focal_target_reward_distance_deg"
    )
    loss_controls = tuple(
        name for name in DEFAULT_TRACKED_PREDICTORS
        if name != "focal_target_reward_distance_deg"
    )
    specifications = {
        "acquisition": {
            "table": acquisition_risk, "outcome": "candidate_acquire_event",
            "distance": "focal_target_reward_distance_deg",
            "controls": acquisition_controls,
        },
        "loss": {
            "table": risk.loc[risk.current_state.isin([1, 2])].copy(),
            "outcome": "loss_event",
            "distance": "focal_target_reward_distance_deg",
            "controls": loss_controls,
        },
    }

    def fit_process(process, specification):
        table = specification["table"].copy()
        table["event"] = table[specification["outcome"]].astype(int)
        augmented, spline_spec, spline_names = _augment_reward_distance_spline(
            table, specification["distance"], df=spline_df
        )
        common = dict(
            baseline=baseline[process], ridge=ridge, maxiter=maxiter,
            model_type=model_type, effect_group=effect_group,
            random_effect_sd=random_effect_sd, refractory_bounds_s=(0.0, 0.0),
        )
        linear = hazard_lm.fit_discrete_time_hazard(
            table, predictors=(specification["distance"], *specification["controls"]),
            **common,
        )
        spline = hazard_lm.fit_discrete_time_hazard(
            augmented, predictors=(*spline_names, *specification["controls"]),
            **common,
        )
        linear_nll = _hazard_fit_nll(linear, table)
        spline_nll = _hazard_fit_nll(spline, augmented)
        linear_k = len(linear["parameters"])
        spline_k = len(spline["parameters"])
        comparison = pd.DataFrame([
            {"process": process, "distance_form": "linear", "n_rows": linear["n_rows"],
             "n_events": linear["n_events"], "n_parameters": linear_k,
             "train_nll": linear_nll, "aic": 2 * linear_nll + 2 * linear_k},
            {"process": process, "distance_form": "spline", "n_rows": spline["n_rows"],
             "n_events": spline["n_events"], "n_parameters": spline_k,
             "train_nll": spline_nll, "aic": 2 * spline_nll + 2 * spline_k},
        ])
        return process, {
            "linear": linear, "spline": spline, "risk": augmented,
            "distance_column": specification["distance"],
            "spline_spec": spline_spec, "spline_names": spline_names,
            "comparison": comparison,
        }

    fitted = Parallel(n_jobs=min(int(n_jobs), 2))(
        delayed(fit_process)(process, specification)
        for process, specification in specifications.items()
    )
    processes = dict(fitted)
    comparison = pd.concat(
        [value["comparison"] for value in processes.values()], ignore_index=True
    )
    comparison["delta_aic_vs_linear"] = comparison.groupby("process")["aic"].transform(
        lambda values: values - values.iloc[0]
    )
    return {
        "schema": "sm3-engagement-reward-distance-spline-v2",
        "processes": processes, "comparison": comparison,
        "spline_df": int(spline_df), "model_type": model_type,
        "baseline": baseline,
    }


def _timing_baseline_size(fit):
    return {
        "constant": 2, "exp_decay": 3, "gamma": 3,
        "loglogistic": 3, "lognormal": 3, "weibull": 3,
        "spline": len(fit["parameters"]) - len(fit["predictors"]),
    }[fit["baseline"]]


def _reward_distance_effect(fit, item, form, distance_values):
    """Return the distance-only contribution to log hazard."""
    distance_values = np.asarray(distance_values, float).reshape(-1)
    baseline_size = _timing_baseline_size(fit)
    beta = np.asarray(fit["parameters"], float)[
        baseline_size:baseline_size + len(fit["predictors"])
    ]
    center = np.asarray(fit["predictor_center"], float)
    scale = np.asarray(fit["predictor_scale"], float)
    if form == "linear":
        return ((distance_values - center[0]) / scale[0]) * beta[0]
    basis = _reward_distance_spline_basis(distance_values, item["spline_spec"])
    count = len(item["spline_names"])
    standardized = (basis - center[:count]) / scale[:count]
    return standardized @ beta[:count]


def _engagement_marginal_rate_curve(item, form, grid):
    """Marginalize a fitted hazard over the observed nuisance/risk rows."""
    table=item["risk"];distance=item["distance_column"]
    indices,observed_probability=hazard_lm.predict_discrete_time_hazard(
        item[form],table
    )
    prediction_rows=table.loc[indices]
    exposure=prediction_rows["exposure_s"].sum()
    observed_cumulative=-np.log1p(-np.clip(observed_probability,0,1-1e-12))
    observed_effect=_reward_distance_effect(
        item[form],item,form,prediction_rows[distance]
    )
    grid_effect=_reward_distance_effect(item[form],item,form,grid)
    rates=[]
    for effect in grid_effect:
        cumulative=observed_cumulative*np.exp(
            np.clip(effect-observed_effect,-40,30)
        )
        rates.append(float(np.sum(-np.expm1(-cumulative))/exposure))
    return np.asarray(rates,float)


def plot_engagement_reward_distance_splines(result, *, n_points=100, n_bins=12):
    """Plot marginal linear/spline rates and exposure-corrected empirical rates."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    curve_rows = []
    for axis, process in zip(axes, ("acquisition", "loss")):
        item = result["processes"][process]
        table = item["risk"].copy()
        distance = item["distance_column"]
        finite = table[distance].dropna().to_numpy(float)
        lo, hi = np.quantile(finite, [.01, .99])
        grid = np.linspace(lo, hi, int(n_points))
        for form, color in (("linear", "#777777"), ("spline", "#0072B2")):
            rates=_engagement_marginal_rate_curve(item,form,grid)
            for value,rate in zip(grid,rates):
                curve_rows.append({"process": process, "distance_form": form,
                                   "distance_deg": value, "rate_per_s": rate})
            axis.plot(grid, rates, lw=2.2, color=color,
                      ls="--" if form == "linear" else "-", label=form)

        bins = pd.qcut(table[distance], q=int(n_bins), duplicates="drop")
        empirical = table.assign(_bin=bins).groupby("_bin", observed=True).agg(
            distance_deg=(distance, "mean"), events=("event", "sum"),
            exposure_s=("exposure_s", "sum"),
        )
        empirical["rate_per_s"] = empirical.events / empirical.exposure_s
        empirical["se"] = np.sqrt(empirical.events.clip(lower=1)) / empirical.exposure_s
        axis.errorbar(empirical.distance_deg, empirical.rate_per_s,
                      yerr=1.96 * empirical.se, fmt="o", color="black",
                      ms=4, capsize=2, label="empirical bins")
        axis.set_xlabel(
            "Candidate target → reward distance (deg)" if process == "acquisition"
            else "Tracked target → reward distance (deg)"
        )
        axis.set_ylabel(f"{process.capitalize()} rate (s$^{{-1}}$)")
        axis.set_title(process.capitalize()); axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    return figure, axes, pd.DataFrame(curve_rows)


def fit_naive_engagement_reward_distance(prepared_range, **kwargs):
    """Fit exposure-only adjusted acquisition/loss distance splines.

    These constant-baseline models retain the same covariates as the full
    models but intentionally omit elapsed-bout-time hazard structure.
    """
    kwargs=dict(kwargs);kwargs["baseline"]="constant"
    return fit_engagement_reward_distance_splines(prepared_range,**kwargs)


def plot_engagement_naive_vs_hazard(full_result,naive_result,*,n_points=120,
                                    n_bins=12):
    """Compare exposure-only adjusted curves with full timing-hazard curves."""
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    rows=[]
    for axis,process in zip(axes,("acquisition","loss")):
        full=full_result["processes"][process]
        naive=naive_result["processes"][process]
        distance=full["distance_column"];table=full["risk"]
        finite=table[distance].dropna().to_numpy(float)
        lo,hi=np.quantile(finite,[.01,.99]);grid=np.linspace(lo,hi,int(n_points))
        full_rate=_engagement_marginal_rate_curve(full,"spline",grid)
        naive_rate=_engagement_marginal_rate_curve(naive,"spline",grid)
        axis.plot(grid,full_rate,color="#0072B2",lw=2.4,
                  label=f"Full {full['spline']['baseline']} hazard")
        axis.plot(grid,naive_rate,color="#D55E00",lw=2.2,ls="--",
                  label="Exposure-only adjusted")
        for model_name,values in (("full_hazard",full_rate),("exposure_only",naive_rate)):
            rows.extend({"process":process,"model":model_name,
                         "distance_deg":x,"rate_per_s":y}
                        for x,y in zip(grid,values))
        bins=pd.qcut(table[distance],q=int(n_bins),duplicates="drop")
        empirical=table.assign(_bin=bins).groupby("_bin",observed=True).agg(
            distance_deg=(distance,"mean"),events=("event","sum"),
            exposure_s=("exposure_s","sum"))
        empirical["rate_per_s"]=empirical.events/empirical.exposure_s
        empirical["se"]=np.sqrt(empirical.events.clip(lower=1))/empirical.exposure_s
        axis.errorbar(empirical.distance_deg,empirical.rate_per_s,
                      yerr=1.96*empirical.se,fmt="o",color="black",ms=4,
                      capsize=2,label="Raw exposure bins")
        axis.set_xlabel("Candidate target → reward distance (deg)" if process=="acquisition"
                        else "Tracked target → reward distance (deg)")
        axis.set_ylabel(f"{process.capitalize()} rate (s$^{{-1}}$)")
        axis.set_title(process.capitalize());axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    return figure,axes,pd.DataFrame(rows)


def plot_engagement_reward_distance_effects(result, *, n_points=200,
                                            reference_distance_deg=None):
    """Plot the fitted distance effect as a hazard ratio, without nuisance terms.

    Hazard ratios are relative to the median observed distance by default.
    This is the most direct visualization of the estimated spline shape.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    output = []
    for axis, process in zip(axes, ("acquisition", "loss")):
        item = result["processes"][process]
        table = item["risk"]
        distance = item["distance_column"]
        finite = table[distance].dropna().to_numpy(float)
        lo, hi = np.quantile(finite, [.01, .99])
        grid = np.linspace(lo, hi, int(n_points))
        reference = (
            float(np.median(finite)) if reference_distance_deg is None
            else float(reference_distance_deg)
        )
        for form, color, style in (
            ("linear", "#777777", "--"), ("spline", "#0072B2", "-"),
        ):
            effect = _reward_distance_effect(item[form], item, form, grid)
            reference_effect = _reward_distance_effect(
                item[form], item, form, [reference]
            )[0]
            hazard_ratio = np.exp(np.clip(effect - reference_effect, -40, 30))
            axis.plot(grid, hazard_ratio, color=color, ls=style, lw=2.2,
                      label=form)
            output.extend({
                "process": process, "distance_form": form,
                "distance_deg": value, "reference_distance_deg": reference,
                "hazard_ratio": ratio,
            } for value, ratio in zip(grid, hazard_ratio))
        axis.axhline(1, color="black", lw=1, alpha=.55)
        axis.axvline(reference, color="black", lw=1, ls=":", alpha=.55)
        axis.set_xlabel(
            "Candidate target → reward distance (deg)" if process == "acquisition"
            else "Tracked target → reward distance (deg)"
        )
        axis.set_ylabel(f"{process.capitalize()} hazard ratio")
        axis.set_title(f"{process.capitalize()} (reference={reference:.2f}°)")
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    return figure, axes, pd.DataFrame(output)


TRANSITION_PREDICTOR_GROUPS = (
    "Reward-peak related",
    "Gaze related",
    "Other",
)


TRANSITION_PREDICTOR_ALIASES = {
    "focal_target_reward_distance_deg": "Tracked<->RewPeak",
    "other_target_reward_distance_deg": "Untracked<->RewPeak",
    "lagged_tracking_error_deg": "lag_track_err",
    "accumulated_tracking_error_deg": "acc_track_err",
    "other_gaze_distance_deg": "untracked<->gaze",
    "target_visibility": "coherence",
    "trial_time_s": "trial_time",
    "reward_history_ewm": "reward_history",
}


def transition_predictor_label(predictor):
    """Return a compact display label without changing the fitted predictor."""
    predictor = str(predictor)
    return TRANSITION_PREDICTOR_ALIASES.get(predictor, predictor)


def transition_predictor_group(predictor):
    """Assign a transition regressor to its semantic plot section."""
    predictor = str(predictor)
    if predictor in {
        "focal_target_reward_distance_deg",
        "other_target_reward_distance_deg",
    }:
        return "Reward-peak related"
    if "error_deg" in predictor or "gaze_distance_deg" in predictor:
        return "Gaze related"
    return "Other"


def transition_parameter_table(result, *, confidence=0.95):
    """Return transition coefficients and optional approximate Hessian intervals."""
    confidence = float(confidence)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    critical_value = float(norm.ppf(0.5 + confidence / 2.0))
    rows = []
    for process, fit in result["fits"].items():
        baseline_size = {"constant": 2, "exp_decay": 3,
                         "gamma": 3, "loglogistic": 3,
                         "lognormal": 3,
                         "weibull": 3, "spline": len(fit["parameters"]) - len(fit["predictors"])}[fit["baseline"]]
        beta = fit["parameters"][baseline_size:baseline_size + len(fit["predictors"])]
        standard_errors = fit.get("predictor_standard_error")
        if standard_errors is None or len(standard_errors) != len(fit["predictors"]):
            standard_errors = np.full(len(fit["predictors"]), np.nan)
        else:
            standard_errors = np.asarray(standard_errors, float)
        for index, (name, value, standard_error) in enumerate(zip(
            fit["predictors"], beta, standard_errors,
        )):
            value = float(value)
            standard_error = float(standard_error)
            has_uncertainty = np.isfinite(standard_error)
            rows.append({
                "process": process,
                "predictor": name,
                "predictor_label": transition_predictor_label(name),
                "predictor_group": transition_predictor_group(name),
                "predictor_order": index,
                "estimate_per_sd": value,
                "standard_error": standard_error,
                "ci_lower": (
                    value - critical_value * standard_error
                    if has_uncertainty else np.nan
                ),
                "ci_upper": (
                    value + critical_value * standard_error
                    if has_uncertainty else np.nan
                ),
                "confidence": confidence,
                "uncertainty_method": (
                    fit.get("hessian_uncertainty_method")
                    if has_uncertainty else None
                ),
            })
    return pd.DataFrame(rows)


def transition_baseline_table(result):
    """Return interpretable baseline-hazard parameters for each process."""
    rows = []
    for process, fit in result["fits"].items():
        parameters = np.asarray(fit["parameters"], float)
        baseline = fit["baseline"]
        row = {"process": process, "baseline": baseline}
        if baseline == "exp_decay":
            row.update(
                plateau_rate_per_s=float(np.exp(parameters[0])),
                early_excess_rate_per_s=float(np.exp(parameters[1])),
                initial_rate_per_s=float(np.exp(parameters[0]) + np.exp(parameters[1])),
                decay_tau_s=float(np.exp(parameters[2])),
            )
        elif baseline == "constant":
            row.update(
                plateau_rate_per_s=float(np.exp(parameters[0])),
                refractory_s=float(parameters[1]),
            )
        elif baseline == "weibull":
            shape = float(parameters[1] + 1.0)
            rate_coefficient = float(np.exp(parameters[0]))
            scale = (
                float((shape / rate_coefficient) ** (1.0 / shape))
                if shape > 0 else np.nan
            )
            row.update(
                shape=shape,
                scale_s=scale,
                refractory_s=float(parameters[2]),
            )
        elif baseline == "loglogistic":
            row.update(
                shape=float(1 + np.exp(parameters[0])),
                scale_s=float(np.exp(parameters[1])),
                refractory_s=float(parameters[2]),
            )
        elif baseline == "lognormal":
            row.update(
                median_s=float(np.exp(parameters[0])),
                sigma_log_s=float(np.exp(parameters[1])),
                refractory_s=float(parameters[2]),
            )
        elif baseline == "gamma":
            row.update(
                shape=float(1 + np.exp(parameters[0])),
                scale_s=float(np.exp(parameters[1])),
                refractory_s=float(parameters[2]),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_transition_parameters(result, *, confidence=0.95):
    """Plot coefficients, adding approximate Hessian intervals when available."""
    import matplotlib.pyplot as plt
    table = transition_parameter_table(result, confidence=confidence)
    processes = table.process.unique()
    maximum_rows = table.groupby("process").size().max() + len(TRANSITION_PREDICTOR_GROUPS)
    figure, axes = plt.subplots(
        1, len(processes),
        figsize=(4.8 * len(processes), max(5, 0.38 * maximum_rows)),
        squeeze=False,
    )
    colors = {
        "Reward-peak related": "#D55E00",
        "Gaze related": "#0072B2",
        "Other": "#666666",
    }
    for axis, process in zip(axes.ravel(), processes):
        selected = table.loc[table.process.eq(process)].copy()
        has_uncertainty = np.isfinite(selected["standard_error"]).any()
        uncertainty_labeled = False
        axis.axvline(0, color="0.25", lw=1)
        tick_positions, tick_labels, header_colors = [], [], {}
        cursor = 0
        for group_index, group_name in enumerate(TRANSITION_PREDICTOR_GROUPS):
            group = selected.loc[selected.predictor_group.eq(group_name)].sort_values(
                "predictor_order"
            )
            if group.empty:
                continue
            header_colors[cursor] = colors[group_name]
            tick_positions.append(cursor)
            tick_labels.append(group_name.upper())
            cursor += 1
            positions = np.arange(cursor, cursor + len(group))
            finite_interval = (
                np.isfinite(group["ci_lower"])
                & np.isfinite(group["ci_upper"])
            ).to_numpy()
            if finite_interval.any():
                axis.hlines(
                    positions[finite_interval],
                    group.loc[finite_interval, "ci_lower"],
                    group.loc[finite_interval, "ci_upper"],
                    color=colors[group_name], lw=2, alpha=0.65, zorder=2,
                    label=(
                        f"{confidence:.0%} approximate Hessian CI"
                        if not uncertainty_labeled else None
                    ),
                )
                uncertainty_labeled = True
            axis.scatter(
                group.estimate_per_sd, positions,
                color=colors[group_name], zorder=3,
            )
            tick_positions.extend(positions)
            tick_labels.extend(group.predictor_label)
            cursor += len(group)
            if group_index < len(TRANSITION_PREDICTOR_GROUPS) - 1:
                axis.axhline(cursor - 0.5, color="0.85", lw=0.8)
        axis.set_yticks(tick_positions, tick_labels)
        for position, label in zip(tick_positions, axis.get_yticklabels()):
            if position in header_colors:
                label.set_fontweight("bold")
                label.set_color(header_colors[position])
                label.set_fontsize(max(
                    8.5, 0.72 * float(plt.rcParams["font.size"]),
                ))
        axis.set_ylim(cursor - 0.25, -0.75)
        axis.set_title(process.replace("_", " "))
        axis.set_xlabel("log-hazard coefficient\n(per 1 SD predictor)")
        axis.grid(axis="x", alpha=.2)
        if has_uncertainty:
            axis.legend(frameon=False, fontsize=8, loc="best")
    figure.tight_layout()
    return figure, axes, table


def plot_two_stage_transition_parameters(
    result, *, confidence=None, show_sample_sizes=True, show_legend=True,
    predictor_labels=None, group_labels=None, predictor_groups=None,
    show_group_labels=True, shared_predictor_labels=False,
):
    """Plot two-stage coefficients and meta-analytic intervals.

    ``predictor_groups`` can select any subset of the semantic groups in
    ``TRANSITION_PREDICTOR_GROUPS``. With ``shared_predictor_labels=True``, all
    panels use one common predictor-row template and labels appear only on the
    first panel. This keeps processes with different fitted predictors aligned.
    """
    import matplotlib.pyplot as plt

    inference_unit = result.get("inference_unit", "day")
    stored_confidence = float(result["confidence"])
    confidence = (
        stored_confidence if confidence is None else float(confidence)
    )
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    if np.isclose(confidence, stored_confidence):
        table = result["summary"].copy()
    else:
        unit_parameters = result.get("unit_parameters")
        if unit_parameters is None:
            unit_parameters = result.get("daily_parameters")
        if unit_parameters is None:
            raise ValueError(
                "Changing confidence requires stored stage-one parameters"
            )
        unit_column = (
            "unit_id" if "unit_id" in unit_parameters else "day_id"
        )
        table = _two_stage_meta_analysis(
            unit_parameters, confidence=confidence,
            unit_column=unit_column, unit_label=inference_unit,
        )
    if predictor_labels:
        table["predictor_label"] = table["predictor"].map(
            predictor_labels
        ).fillna(table["predictor_label"])
    group_labels = {} if group_labels is None else dict(group_labels)
    predictor_groups = (
        TRANSITION_PREDICTOR_GROUPS
        if predictor_groups is None else tuple(predictor_groups)
    )
    if (
        not predictor_groups or len(set(predictor_groups)) != len(predictor_groups)
        or set(predictor_groups).difference(TRANSITION_PREDICTOR_GROUPS)
    ):
        raise ValueError(
            "predictor_groups must contain unique values selected from "
            f"{TRANSITION_PREDICTOR_GROUPS}"
        )
    table = table.loc[table["predictor_group"].isin(predictor_groups)].copy()
    if table.empty:
        raise ValueError("No predictors remain after filtering predictor_groups")
    processes = table.process.unique()
    predictor_rank = {
        predictor: index for index, predictor in enumerate(dict.fromkeys(
            DEFAULT_TRACKED_PREDICTORS + DEFAULT_ACQUISITION_PREDICTORS
        ))
    }
    common_positions = {}
    common_tick_positions, common_tick_labels, common_header_colors = [], [], {}
    common_cursor = 0
    if shared_predictor_labels:
        for group_index, group_name in enumerate(predictor_groups):
            group_predictors = table.loc[
                table["predictor_group"].eq(group_name), "predictor"
            ].drop_duplicates().tolist()
            group_predictors.sort(
                key=lambda name: predictor_rank.get(name, len(predictor_rank))
            )
            if not group_predictors:
                continue
            if show_group_labels:
                common_header_colors[common_cursor] = group_name
                common_tick_positions.append(common_cursor)
                common_tick_labels.append(
                    group_labels.get(group_name, group_name).upper()
                )
                common_cursor += 1
            for predictor in group_predictors:
                common_positions[predictor] = common_cursor
                label = table.loc[
                    table["predictor"].eq(predictor), "predictor_label"
                ].iloc[0]
                common_tick_positions.append(common_cursor)
                common_tick_labels.append(label)
                common_cursor += 1
            if group_index < len(predictor_groups) - 1:
                common_cursor += 0.25
        maximum_rows = common_cursor
    else:
        maximum_rows = table.groupby("process").size().max() + (
            len(predictor_groups) if show_group_labels else 0
        )
    figure, axes = plt.subplots(
        1, len(processes),
        figsize=(4.8 * len(processes), max(5, 0.38 * maximum_rows)),
        squeeze=False, sharey=bool(shared_predictor_labels),
    )
    colors = {
        "Reward-peak related": "#D55E00",
        "Gaze related": "#0072B2",
        "Other": "#666666",
    }
    count_column = "n_units" if "n_units" in table else "n_days"
    for axis_index, (axis, process) in enumerate(zip(axes.ravel(), processes)):
        selected = table.loc[table.process.eq(process)].copy()
        axis.axvline(0, color="0.25", lw=1)
        tick_positions, tick_labels, header_colors = [], [], {}
        cursor = 0
        interval_labeled = False
        for group_index, group_name in enumerate(predictor_groups):
            group = selected.loc[
                selected.predictor_group.eq(group_name)
            ].sort_values("predictor_order")
            if group.empty:
                continue
            if shared_predictor_labels:
                positions = group["predictor"].map(common_positions).to_numpy(float)
            else:
                if show_group_labels:
                    header_colors[cursor] = colors[group_name]
                    tick_positions.append(cursor)
                    tick_labels.append(
                        group_labels.get(group_name, group_name).upper()
                    )
                    cursor += 1
                positions = np.arange(cursor, cursor + len(group))
            finite = (
                np.isfinite(group["estimate_per_sd"])
                & np.isfinite(group["ci_lower"])
                & np.isfinite(group["ci_upper"])
            ).to_numpy()
            if finite.any():
                axis.hlines(
                    positions[finite],
                    group.loc[finite, "ci_lower"],
                    group.loc[finite, "ci_upper"],
                    color=colors[group_name], lw=2, alpha=0.65, zorder=2,
                    label=(
                        f"{confidence:.0%} two-stage CI"
                        if not interval_labeled else None
                    ),
                )
                axis.scatter(
                    group.loc[finite, "estimate_per_sd"], positions[finite],
                    color=colors[group_name], zorder=3,
                )
                interval_labeled = True
            if not shared_predictor_labels:
                tick_positions.extend(positions)
                if show_sample_sizes:
                    tick_labels.extend([
                        f"{label} (n={n_units})"
                        for label, n_units in zip(
                            group.predictor_label, group[count_column]
                        )
                    ])
                else:
                    tick_labels.extend(group.predictor_label)
                cursor += len(group)
                if group_index < len(predictor_groups) - 1:
                    axis.axhline(cursor - 0.5, color="0.85", lw=0.8)
        if shared_predictor_labels:
            axis.set_yticks(common_tick_positions)
            if axis_index == 0:
                axis.set_yticklabels(common_tick_labels)
                for position, label in zip(
                    common_tick_positions, axis.get_yticklabels()
                ):
                    group_name = common_header_colors.get(position)
                    if group_name is not None:
                        label.set_fontweight("bold")
                        label.set_color(colors[group_name])
                        label.set_fontsize(float(plt.rcParams["font.size"]))
            else:
                axis.tick_params(axis="y", labelleft=False)
            axis.set_ylim(common_cursor - 0.25, -0.75)
        else:
            axis.set_yticks(tick_positions, tick_labels)
            for position, label in zip(tick_positions, axis.get_yticklabels()):
                if position in header_colors:
                    label.set_fontweight("bold")
                    label.set_color(header_colors[position])
                    label.set_fontsize(float(plt.rcParams["font.size"]))
            axis.set_ylim(cursor - 0.25, -0.75)
        axis.set_title(process.replace("_", " "))
        axis.set_xlabel(
            f"across-{inference_unit} log-hazard coefficient\n"
            "(per animal-level SD)"
        )
        axis.grid(axis="x", alpha=0.2)
        if interval_labeled and show_legend:
            axis.legend(frameon=False, fontsize=8, loc="best")
    figure.tight_layout()
    return figure, axes, table


def transition_bootstrap_parameter_table(
    result, bootstrap_parameters, *, confidence=0.95,
):
    """Combine fitted coefficients with percentile bootstrap intervals."""
    confidence = float(confidence)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    required = {
        "process", "predictor", "estimate_per_sd", "bootstrap", "converged",
    }
    missing = required.difference(bootstrap_parameters.columns)
    if missing:
        raise ValueError(
            "bootstrap_parameters is missing columns: "
            + ", ".join(sorted(missing))
        )
    converged = bootstrap_parameters["converged"]
    if converged.dtype != bool:
        converged = converged.astype(str).str.lower().eq("true")
    valid = bootstrap_parameters.loc[converged].copy()
    if valid.empty:
        raise ValueError("No converged bootstrap fits are available")
    alpha = (1.0 - confidence) / 2.0
    intervals = valid.groupby(
        ["process", "predictor"], as_index=False, sort=False,
    ).agg(
        bootstrap_median=("estimate_per_sd", "median"),
        ci_lower=("estimate_per_sd", lambda values: values.quantile(alpha)),
        ci_upper=("estimate_per_sd", lambda values: values.quantile(1.0 - alpha)),
        n_bootstrap=("bootstrap", "nunique"),
    )
    original = transition_parameter_table(result, confidence=confidence).rename(
        columns={
            "ci_lower": "hessian_ci_lower",
            "ci_upper": "hessian_ci_upper",
            "confidence": "hessian_confidence",
            "uncertainty_method": "hessian_uncertainty_method",
        }
    )
    return original.merge(
        intervals, on=["process", "predictor"], how="left", validate="one_to_one",
    )


def plot_transition_parameter_bootstrap(
    result, bootstrap_parameters, *, confidence=0.95,
):
    """Plot original coefficients with day-bootstrap percentile intervals."""
    import matplotlib.pyplot as plt

    table = transition_bootstrap_parameter_table(
        result, bootstrap_parameters, confidence=confidence,
    )
    processes = table.process.unique()
    maximum_rows = table.groupby("process").size().max() + len(
        TRANSITION_PREDICTOR_GROUPS
    )
    figure, axes = plt.subplots(
        1, len(processes),
        figsize=(4.8 * len(processes), max(5, 0.38 * maximum_rows)),
        squeeze=False,
    )
    colors = {
        "Reward-peak related": "#D55E00",
        "Gaze related": "#0072B2",
        "Other": "#666666",
    }
    for axis, process in zip(axes.ravel(), processes):
        selected = table.loc[table.process.eq(process)].copy()
        axis.axvline(0, color="0.25", lw=1)
        tick_positions, tick_labels, header_colors = [], [], {}
        cursor = 0
        for group_index, group_name in enumerate(TRANSITION_PREDICTOR_GROUPS):
            group = selected.loc[selected.predictor_group.eq(group_name)].sort_values(
                "predictor_order"
            )
            if group.empty:
                continue
            header_colors[cursor] = colors[group_name]
            tick_positions.append(cursor)
            tick_labels.append(group_name.upper())
            cursor += 1
            positions = np.arange(cursor, cursor + len(group))
            finite_interval = np.isfinite(group.ci_lower) & np.isfinite(group.ci_upper)
            axis.hlines(
                positions[finite_interval],
                group.loc[finite_interval, "ci_lower"],
                group.loc[finite_interval, "ci_upper"],
                color=colors[group_name], lw=2, alpha=0.65,
            )
            axis.scatter(
                group.estimate_per_sd, positions, color=colors[group_name],
                zorder=3, label=(
                    f"estimate + {confidence:.0%} day-bootstrap CI"
                    if cursor == 1 else None
                ),
            )
            tick_positions.extend(positions)
            tick_labels.extend(group.predictor_label)
            cursor += len(group)
            if group_index < len(TRANSITION_PREDICTOR_GROUPS) - 1:
                axis.axhline(cursor - 0.5, color="0.85", lw=0.8)
        axis.set_yticks(tick_positions, tick_labels)
        for position, label in zip(tick_positions, axis.get_yticklabels()):
            if position in header_colors:
                label.set_fontweight("bold")
                label.set_color(header_colors[position])
                label.set_fontsize(8.5)
        axis.set_ylim(cursor - 0.25, -0.75)
        axis.set_title(process.replace("_", " "))
        axis.set_xlabel("log-hazard coefficient\n(per 1 SD predictor)")
        axis.grid(axis="x", alpha=.2)
    figure.tight_layout()
    return figure, axes, table


def transition_group_effect_table(result):
    """Return sum-coded day/group intercept effects for each hazard model."""
    rows = []
    for process, fit in result["fits"].items():
        model_type = fit.get("model_type", "pooled")
        offsets = hazard_lm.effect_group_offset_table(fit)
        if model_type == "pooled" or offsets.empty:
            continue
        for record in offsets.to_dict("records"):
            effect = float(record["group_offset"])
            rows.append({
            "process": process,
            **record,
            "effect_group": str(fit.get("effect_group", "day_id")),
            "model_type": model_type,
            "log_hazard_offset": effect,
            "hazard_ratio": float(np.exp(effect)),
            })
    return pd.DataFrame(rows)


def plot_transition_group_effects(result, *, scale="hazard_ratio"):
    """Plot fixed/random group intercepts for switch, loss, and acquisition."""
    import matplotlib.pyplot as plt

    scale = str(scale).strip().lower()
    if scale not in {"hazard_ratio", "log_hazard"}:
        raise ValueError("scale must be 'hazard_ratio' or 'log_hazard'")
    table = transition_group_effect_table(result)
    if table.empty:
        raise ValueError(
            "This fit has no day/group effects. Fit with model_type='fixed' "
            "or model_type='random' using more than one day."
        )
    value = "hazard_ratio" if scale == "hazard_ratio" else "log_hazard_offset"
    processes = table["process"].unique()
    figure, axes = plt.subplots(
        1, len(processes), figsize=(4.5 * len(processes), 4.5),
        sharey=True, squeeze=False,
    )
    colors = {"switch": "#0072B2", "loss": "#D55E00", "acquisition": "#009E73"}
    for axis, process in zip(axes.ravel(), processes):
        selected = table.loc[table.process.eq(process)].copy()
        axis.plot(
            selected["group"], selected[value], marker="o", lw=1.8,
            color=colors.get(process, "#333333"),
        )
        axis.axhline(1.0 if scale == "hazard_ratio" else 0.0,
                     color="0.25", ls="--", lw=1)
        axis.tick_params(axis="x", rotation=60)
        axis.set_title(process)
        axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel(
        "Group hazard ratio" if scale == "hazard_ratio"
        else "Group log-hazard offset"
    )
    figure.suptitle(
        f"{table['model_type'].iloc[0].capitalize()} effects by "
        f"{table['effect_group'].iloc[0]}"
    )
    figure.tight_layout()
    return figure, axes, table


def transition_block_effect_table(result):
    """Extract block-within-parent deviations from nested hazard fits."""
    rows = []
    for process, fit in result["fits"].items():
        spec = fit.get("effect_design_spec")
        if fit.get("model_type", "pooled") == "pooled" or not spec:
            continue
        columns = tuple(spec["columns"])
        if len(columns) < 2:
            continue
        parameters = np.asarray(fit.get("group_effect_parameters", []), float)
        parent_count = max(len(spec["parent_groups"]) - 1, 0)
        cursor = parent_count
        # The requested day/block hierarchy is the first nested level. The
        # same extraction remains valid if a deeper hierarchy is later added.
        level = spec["nested_levels"][0]
        parent_column = level["parent_columns"][-1]
        child_column = level["column"]
        for parent_key, children in level["groups"]:
            n_free = max(len(children) - 1, 0)
            free = parameters[cursor:cursor + n_free]
            cursor += n_free
            effects = (
                np.r_[free, -np.sum(free)] if len(children) > 1
                else np.zeros(1)
            )
            parent_value = str(parent_key).split("::")[-1]
            for child, effect in zip(children, effects):
                rows.append({
                    "process": process,
                    parent_column: parent_value,
                    child_column: child,
                    "parent_group": parent_value,
                    "block_group": child,
                    "model_type": fit.get("model_type"),
                    "log_hazard_deviation": float(effect),
                    "hazard_ratio_within_parent": float(np.exp(effect)),
                })
    return pd.DataFrame(rows)


def plot_transition_block_effects(
    result, *, scale="hazard_ratio", average_across_days=False,
):
    """Plot raw or across-day mean block deviations within each day."""
    import matplotlib.pyplot as plt

    scale = str(scale).strip().lower()
    if scale not in {"hazard_ratio", "log_hazard"}:
        raise ValueError("scale must be 'hazard_ratio' or 'log_hazard'")
    table = transition_block_effect_table(result)
    if table.empty:
        raise ValueError(
            "No nested block effects are available. Use model_type='fixed' "
            "or 'random' with effect_group=('day_id', 'block')."
        )
    value = (
        "hazard_ratio_within_parent" if scale == "hazard_ratio"
        else "log_hazard_deviation"
    )
    table["block_numeric"] = pd.to_numeric(table["block_group"], errors="coerce")
    if table["block_numeric"].isna().any():
        ordered = {value: index + 1 for index, value in enumerate(
            pd.unique(table["block_group"])
        )}
        table["block_numeric"] = table["block_group"].map(ordered).astype(float)
    if average_across_days:
        plotted = table.groupby(
            ["process", "block_group", "block_numeric"], as_index=False,
            sort=True,
        ).agg(
            mean_log_hazard_deviation=("log_hazard_deviation", "mean"),
            sd_log_hazard_deviation=("log_hazard_deviation", "std"),
            n_days=("parent_group", "nunique"),
        )
        plotted["se_log_hazard_deviation"] = (
            plotted["sd_log_hazard_deviation"]
            / np.sqrt(plotted["n_days"].clip(lower=1))
        )
        plotted["mean_hazard_ratio_within_parent"] = np.exp(
            plotted["mean_log_hazard_deviation"]
        )
        plotted["lower_hazard_ratio"] = np.exp(
            plotted["mean_log_hazard_deviation"]
            - 1.96 * plotted["se_log_hazard_deviation"]
        )
        plotted["upper_hazard_ratio"] = np.exp(
            plotted["mean_log_hazard_deviation"]
            + 1.96 * plotted["se_log_hazard_deviation"]
        )
    else:
        plotted = table
    processes = plotted.process.unique()
    figure, axes = plt.subplots(
        1, len(processes), figsize=(4.8 * len(processes), 4.6),
        sharey=True, squeeze=False,
    )
    palette = plt.get_cmap("tab10")
    for axis, process in zip(axes.ravel(), processes):
        selected = plotted.loc[plotted.process.eq(process)]
        if average_across_days:
            selected = selected.sort_values("block_numeric")
            if scale == "hazard_ratio":
                y = selected["mean_hazard_ratio_within_parent"].to_numpy(float)
                lower = selected["lower_hazard_ratio"].to_numpy(float)
                upper = selected["upper_hazard_ratio"].to_numpy(float)
                yerr = np.vstack([y - lower, upper - y])
            else:
                y = selected["mean_log_hazard_deviation"].to_numpy(float)
                yerr = 1.96 * selected["se_log_hazard_deviation"].to_numpy(float)
            axis.errorbar(
                selected["block_numeric"], y, yerr=yerr,
                marker="o", lw=1.8, color="#0072B2", capsize=3,
            )
        else:
            for day_index, (day, group) in enumerate(
                selected.groupby("parent_group", sort=False)
            ):
                group = group.sort_values("block_numeric")
                axis.plot(
                    group["block_numeric"], group[value], marker="o", lw=1.4,
                    color=palette(day_index % 10), label=str(day),
                )
        axis.axhline(1.0 if scale == "hazard_ratio" else 0.0,
                     color="0.25", ls="--", lw=1)
        block_ticks = sorted(pd.unique(selected["block_numeric"]))
        axis.set_xticks(block_ticks)
        axis.set_xticklabels([
            str(int(value)) if float(value).is_integer() else str(value)
            for value in block_ticks
        ])
        axis.set_xlabel("Block")
        axis.set_title(process)
        axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel(
        "Block hazard ratio within day" if scale == "hazard_ratio"
        else "Block log-hazard deviation within day"
    )
    handles, labels = axes[-1, -1].get_legend_handles_labels()
    if handles and not average_across_days:
        figure.legend(handles, labels, title="Day", frameon=False,
                      loc="center left", bbox_to_anchor=(1.0, .5))
    figure.suptitle(
        "Mean block-within-day transition effects across days"
        if average_across_days else "Block-within-day transition effects"
    )
    figure.tight_layout(rect=(0, 0, .92 if not average_across_days else 1, .95))
    return figure, axes, plotted


def transition_prediction_table(
    result, *, partition="all", day=None, n_elapsed_bins=12,
):
    """Aggregate observed and fitted hazards over elapsed state-bout time."""
    partition = str(partition).strip().lower()
    if partition not in {"all", "day", "block"}:
        raise ValueError("partition must be 'all', 'day', or 'block'")
    risk = result["risk_set"].copy()
    if day is not None:
        requested = str(day).strip().lower()
        try:
            requested_normalized = sessionio.normalize_date(day).lower()
        except (TypeError, ValueError):
            requested_normalized = requested
        day_text = risk["day_id"].astype(str).str.lower()
        selected = day_text.eq(requested) | day_text.str.endswith(requested)
        # Also accept a bare normalized date contained in animal_date.
        selected |= day_text.str.contains(requested, regex=False)
        selected |= day_text.str.contains(requested_normalized, regex=False)
        if not selected.any():
            available = ", ".join(map(str, pd.unique(risk["day_id"])))
            raise ValueError(f"No day matched {day!r}. Available: {available}")
        risk = risk.loc[selected].copy()
    if partition == "all":
        risk["plot_group"] = "all data"
    elif partition == "day":
        risk["plot_group"] = risk["day_id"].astype(str)
    else:
        risk["plot_group"] = (
            risk["day_id"].astype(str) + " / block "
            + risk["block"].astype(str)
        )
    specifications = {
        "switch": (
            risk.loc[risk.current_state.isin([1, 2])].copy(), "switch_event",
        ),
        "loss": (
            risk.loc[risk.current_state.isin([1, 2])].copy(), "loss_event",
        ),
        "acquisition": (
            build_acquisition_candidate_risk_set(risk),
            "candidate_acquire_event",
        ),
    }
    rows = []
    for process, (table, outcome) in specifications.items():
        table["event"] = table[outcome]
        indices, probability = hazard_lm.predict_discrete_time_hazard(
            result["fits"][process], table
        )
        table = table.loc[indices].copy()
        table["predicted_probability"] = probability
        if process == "acquisition":
            table = _collapse_acquisition_candidate_predictions(table)
        if table.empty:
            continue
        upper = float(np.nanquantile(table["elapsed_s"], .99))
        if not np.isfinite(upper) or upper <= 0:
            continue
        edges = np.linspace(0, upper, int(n_elapsed_bins) + 1)
        table["elapsed_bin"] = pd.cut(
            table["elapsed_s"], edges, include_lowest=True
        )
        grouped = table.groupby(
            ["plot_group", "elapsed_bin"], observed=True, sort=False
        )
        summary = grouped.agg(
            elapsed_s=("elapsed_s", "mean"),
            exposure_s=("exposure_s", "sum"),
            observed_events=("event", "sum"),
            predicted_events=("predicted_probability", "sum"),
            n_risk_rows=("event", "size"),
        ).reset_index()
        summary["observed_hazard_per_s"] = (
            summary["observed_events"] / summary["exposure_s"]
        )
        summary["predicted_hazard_per_s"] = (
            summary["predicted_events"] / summary["exposure_s"]
        )
        # Approximate Poisson uncertainty is useful as a visual sampling-error
        # guide; it is not a substitute for cluster bootstrap inference.
        summary["observed_hazard_se"] = (
            np.sqrt(summary["observed_events"]) / summary["exposure_s"]
        )
        summary["process"] = process
        rows.append(summary.drop(columns="elapsed_bin"))
    if not rows:
        raise ValueError("No prediction-check rows remained after filtering")
    return pd.concat(rows, ignore_index=True)


def plot_transition_predictions(
    result, *, partition="all", day=None, n_elapsed_bins=12,
):
    """Plot empirical versus fitted transition hazards by day or block."""
    import matplotlib.pyplot as plt

    table = transition_prediction_table(
        result, partition=partition, day=day,
        n_elapsed_bins=n_elapsed_bins,
    )
    processes = ("switch", "loss", "acquisition")
    groups = list(pd.unique(table["plot_group"]))
    figure, axes = plt.subplots(
        len(groups), 3, figsize=(14.5, max(3.4 * len(groups), 4.2)),
        sharex="col", sharey="col", squeeze=False,
    )
    legend_handles = None
    for row_index, group_name in enumerate(groups):
        for column_index, process in enumerate(processes):
            axis = axes[row_index, column_index]
            selected = table.loc[
                table.process.eq(process) & table.plot_group.eq(group_name)
            ].sort_values("elapsed_s")
            observed = axis.errorbar(
                selected.elapsed_s, selected.observed_hazard_per_s,
                yerr=1.96 * selected.observed_hazard_se,
                color="#0072B2", marker="o", ms=3.5, lw=1.2,
                alpha=.85, label="Observed",
            )
            predicted, = axis.plot(
                selected.elapsed_s, selected.predicted_hazard_per_s,
                color="#D55E00", ls="--", lw=2, label="Fitted",
            )
            if legend_handles is None:
                legend_handles = [observed, predicted]
            if row_index == 0:
                axis.set_title(process)
            if row_index == len(groups) - 1:
                axis.set_xlabel("Time in current state bout (s)")
            if column_index == 0:
                axis.set_ylabel(
                    f"{group_name}\nTransition hazard (events/s)"
                )
            axis.grid(alpha=.2)
    title = f"Observed versus fitted transition hazards — {partition}"
    if day is not None:
        title += f"; {day}"
    figure.suptitle(title)
    if legend_handles:
        figure.legend(
            legend_handles, ["Observed", "Fitted"], frameon=False,
            loc="upper center", bbox_to_anchor=(.5, .955), ncol=2,
        )
    figure.tight_layout(rect=(0, 0, 1, .90))
    return figure, axes, table


def two_stage_block_prediction_table(
    result, *, n_elapsed_bins=12, confidence=0.95,
    n_bootstrap=1000, random_state=2026,
):
    """Pool observed and fitted hazards from separate block-level models.

    Prediction intervals resample complete contributing blocks and therefore
    describe uncertainty in the pooled fitted curve across block units. The
    stage-one fits are evaluated on their same blocks used to estimate them.
    """
    if result.get("inference_unit") != "block":
        raise ValueError("result must use block as its inference unit")
    confidence = float(confidence)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    n_elapsed_bins = int(n_elapsed_bins)
    n_bootstrap = int(n_bootstrap)
    if n_elapsed_bins < 2:
        raise ValueError("n_elapsed_bins must be at least 2")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1")

    process_rows = {name: [] for name in ("switch", "loss", "acquisition")}
    for unit_id, model in result["block_models"].items():
        risk = model["risk_set"]
        specifications = {
            "switch": (
                risk.loc[risk.current_state.isin([1, 2])].copy(),
                "switch_event",
            ),
            "loss": (
                risk.loc[risk.current_state.isin([1, 2])].copy(),
                "loss_event",
            ),
            "acquisition": (
                model["acquisition_risk_set"].copy(),
                "candidate_acquire_event",
            ),
        }
        for process, (table, outcome) in specifications.items():
            fit = model["fits"].get(process)
            if fit is None or not fit.get("converged", False):
                continue
            table["event"] = table[outcome]
            table["plot_group"] = str(unit_id)
            indices, probability = hazard_lm.predict_discrete_time_hazard(
                fit, table,
            )
            table = table.loc[indices].copy()
            table["predicted_probability"] = probability
            if process == "acquisition":
                table = _collapse_acquisition_candidate_predictions(table)
            if table.empty:
                continue
            table["unit_id"] = str(unit_id)
            process_rows[process].append(table.loc[:, [
                "unit_id", "elapsed_s", "exposure_s", "event",
                "predicted_probability",
            ]])

    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence) / 2.0
    rows = []
    for process, pieces in process_rows.items():
        if not pieces:
            continue
        predictions = pd.concat(pieces, ignore_index=True)
        upper = float(np.nanquantile(predictions["elapsed_s"], 0.99))
        if not np.isfinite(upper) or upper <= 0:
            continue
        predictions["elapsed_bin"] = pd.cut(
            predictions["elapsed_s"],
            np.linspace(0, upper, n_elapsed_bins + 1),
            include_lowest=True,
        )
        by_block = predictions.groupby(
            ["unit_id", "elapsed_bin"], observed=True, sort=False,
        ).agg(
            elapsed_s=("elapsed_s", "mean"),
            exposure_s=("exposure_s", "sum"),
            observed_events=("event", "sum"),
            predicted_events=("predicted_probability", "sum"),
            n_risk_rows=("event", "size"),
        ).reset_index()
        for _, group in by_block.groupby(
            "elapsed_bin", observed=True, sort=False,
        ):
            exposure = group["exposure_s"].to_numpy(float)
            predicted_events = group["predicted_events"].to_numpy(float)
            total_exposure = float(np.sum(exposure))
            if total_exposure <= 0:
                continue
            observed_events = float(np.sum(group["observed_events"]))
            draw_indices = rng.integers(
                0, len(group), size=(n_bootstrap, len(group)),
            )
            draw_exposure = np.sum(exposure[draw_indices], axis=1)
            draw_prediction = np.divide(
                np.sum(predicted_events[draw_indices], axis=1),
                draw_exposure,
                out=np.full(n_bootstrap, np.nan), where=draw_exposure > 0,
            )
            finite_draws = draw_prediction[np.isfinite(draw_prediction)]
            rows.append({
                "process": process,
                "elapsed_s": float(np.average(
                    group["elapsed_s"], weights=exposure,
                )),
                "exposure_s": total_exposure,
                "observed_events": observed_events,
                "predicted_events": float(np.sum(predicted_events)),
                "observed_hazard_per_s": observed_events / total_exposure,
                "observed_hazard_se": (
                    np.sqrt(observed_events) / total_exposure
                ),
                "predicted_hazard_per_s": (
                    float(np.sum(predicted_events)) / total_exposure
                ),
                "prediction_ci_lower": float(np.quantile(
                    finite_draws, alpha,
                )),
                "prediction_ci_upper": float(np.quantile(
                    finite_draws, 1.0 - alpha,
                )),
                "n_blocks": int(len(group)),
                "confidence": confidence,
                "n_bootstrap": n_bootstrap,
            })
    if not rows:
        raise ValueError("No eligible block-model predictions were available")
    return pd.DataFrame(rows)


def plot_two_stage_block_predictions(
    result, *, n_elapsed_bins=12, confidence=0.95,
    n_bootstrap=1000, random_state=2026,
):
    """Plot observed hazards and block-bootstrap fitted prediction bands."""
    import matplotlib.pyplot as plt

    table = two_stage_block_prediction_table(
        result, n_elapsed_bins=n_elapsed_bins, confidence=confidence,
        n_bootstrap=n_bootstrap, random_state=random_state,
    )
    processes = ("switch", "loss", "acquisition")
    figure, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.2), sharex="col", sharey="col",
        squeeze=False,
    )
    legend_handles = None
    for axis, process in zip(axes.ravel(), processes):
        selected = table.loc[table.process.eq(process)].sort_values("elapsed_s")
        observed = axis.errorbar(
            selected.elapsed_s, selected.observed_hazard_per_s,
            yerr=1.96 * selected.observed_hazard_se,
            color="#0072B2", marker="o", ms=3.5, lw=1.2,
            alpha=0.85, label="Observed",
        )
        band = axis.fill_between(
            selected.elapsed_s, selected.prediction_ci_lower,
            selected.prediction_ci_upper, color="#D55E00", alpha=0.18,
            linewidth=0, label=f"{confidence:.0%} block-bootstrap interval",
        )
        predicted, = axis.plot(
            selected.elapsed_s, selected.predicted_hazard_per_s,
            color="#D55E00", ls="--", lw=2, label="Fitted",
        )
        if legend_handles is None:
            legend_handles = [observed, predicted, band]
        axis.set_title(process)
        axis.set_xlabel("Time in current state bout (s)")
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Transition hazard (events/s)")
    figure.suptitle(
        "Observed versus fitted hazards from block-unit stage-1 models"
    )
    figure.legend(
        legend_handles,
        ["Observed", "Fitted", f"{confidence:.0%} prediction interval"],
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncol=3,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    return figure, axes, table


def two_stage_block_reward_distance_prediction_table(
    result, *, n_distance_bins=10, confidence=0.95,
    n_bootstrap=1000, random_state=2026,
):
    """Pool block-model calibration curves over focal reward distance.

    For switch and loss, focal denotes the currently tracked target. For
    acquisition, each candidate target supplies a cause-specific risk row and
    focal denotes the target that would become tracked if that event occurred.
    """
    if result.get("inference_unit") != "block":
        raise ValueError("result must use block as its inference unit")
    n_distance_bins = int(n_distance_bins)
    n_bootstrap = int(n_bootstrap)
    confidence = float(confidence)
    if n_distance_bins < 2:
        raise ValueError("n_distance_bins must be at least 2")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")

    process_rows = {name: [] for name in ("switch", "loss", "acquisition")}
    for unit_id, model in result["block_models"].items():
        risk = model["risk_set"]
        specifications = {
            "switch": (
                risk.loc[risk.current_state.isin([1, 2])].copy(),
                "switch_event",
            ),
            "loss": (
                risk.loc[risk.current_state.isin([1, 2])].copy(),
                "loss_event",
            ),
            "acquisition": (
                model["acquisition_risk_set"].copy(),
                "candidate_acquire_event",
            ),
        }
        for process, (table, outcome) in specifications.items():
            fit = model["fits"].get(process)
            if fit is None or not fit.get("converged", False):
                continue
            table["event"] = table[outcome]
            indices, probability = hazard_lm.predict_discrete_time_hazard(
                fit, table,
            )
            table = table.loc[indices].copy()
            table["predicted_probability"] = probability
            table["unit_id"] = str(unit_id)
            process_rows[process].append(table.loc[:, [
                "unit_id", "focal_target_reward_distance_deg",
                "exposure_s", "event", "predicted_probability",
            ]])

    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence) / 2.0
    rows = []
    for process, pieces in process_rows.items():
        if not pieces:
            continue
        predictions = pd.concat(pieces, ignore_index=True).dropna(
            subset=["focal_target_reward_distance_deg", "exposure_s"]
        )
        distance = predictions[
            "focal_target_reward_distance_deg"
        ].to_numpy(float)
        edges = np.unique(np.nanquantile(
            distance, np.linspace(0, 1, n_distance_bins + 1),
        ))
        if len(edges) < 3:
            continue
        edge_padding = max(
            np.finfo(float).eps,
            1e-9 * max(1.0, float(edges[-1] - edges[0])),
        )
        edges[0] -= edge_padding
        edges[-1] += edge_padding
        predictions["distance_bin"] = pd.cut(
            predictions["focal_target_reward_distance_deg"], edges,
            include_lowest=True,
        )
        by_block = predictions.groupby(
            ["unit_id", "distance_bin"], observed=True, sort=False,
        ).agg(
            distance_deg=("focal_target_reward_distance_deg", "mean"),
            exposure_s=("exposure_s", "sum"),
            observed_events=("event", "sum"),
            predicted_events=("predicted_probability", "sum"),
            n_risk_rows=("event", "size"),
        ).reset_index()
        for _, group in by_block.groupby(
            "distance_bin", observed=True, sort=False,
        ):
            exposure = group["exposure_s"].to_numpy(float)
            predicted_events = group["predicted_events"].to_numpy(float)
            total_exposure = float(np.sum(exposure))
            if total_exposure <= 0:
                continue
            observed_events = float(np.sum(group["observed_events"]))
            draw_indices = rng.integers(
                0, len(group), size=(n_bootstrap, len(group)),
            )
            draw_exposure = np.sum(exposure[draw_indices], axis=1)
            draw_prediction = np.divide(
                np.sum(predicted_events[draw_indices], axis=1),
                draw_exposure,
                out=np.full(n_bootstrap, np.nan), where=draw_exposure > 0,
            )
            finite_draws = draw_prediction[np.isfinite(draw_prediction)]
            rows.append({
                "process": process,
                "distance_deg": float(np.average(
                    group["distance_deg"], weights=exposure,
                )),
                "exposure_s": total_exposure,
                "observed_events": observed_events,
                "predicted_events": float(np.sum(predicted_events)),
                "observed_hazard_per_s": observed_events / total_exposure,
                "observed_hazard_se": (
                    np.sqrt(observed_events) / total_exposure
                ),
                "predicted_hazard_per_s": (
                    float(np.sum(predicted_events)) / total_exposure
                ),
                "prediction_ci_lower": float(np.quantile(
                    finite_draws, alpha,
                )),
                "prediction_ci_upper": float(np.quantile(
                    finite_draws, 1.0 - alpha,
                )),
                "n_blocks": int(len(group)),
                "confidence": confidence,
                "n_bootstrap": n_bootstrap,
            })
    if not rows:
        raise ValueError(
            "No eligible block-model reward-distance predictions were available"
        )
    return pd.DataFrame(rows)


def plot_two_stage_block_reward_distance_predictions(
    result, *, n_distance_bins=10, confidence=0.95,
    n_bootstrap=1000, random_state=2026,
):
    """Plot observed and fitted rates over focal reward distance."""
    import matplotlib.pyplot as plt

    table = two_stage_block_reward_distance_prediction_table(
        result, n_distance_bins=n_distance_bins, confidence=confidence,
        n_bootstrap=n_bootstrap, random_state=random_state,
    )
    processes = ("switch", "loss", "acquisition")
    figure, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.2), sharex=False, sharey="col",
        squeeze=False,
    )
    legend_handles = None
    for axis, process in zip(axes.ravel(), processes):
        selected = table.loc[table.process.eq(process)].sort_values(
            "distance_deg"
        )
        observed = axis.errorbar(
            selected.distance_deg, selected.observed_hazard_per_s,
            yerr=1.96 * selected.observed_hazard_se,
            color="#0072B2", marker="o", ms=3.5, lw=1.2,
            alpha=0.85, label="Observed",
        )
        band = axis.fill_between(
            selected.distance_deg, selected.prediction_ci_lower,
            selected.prediction_ci_upper, color="#D55E00", alpha=0.18,
            linewidth=0, label=f"{confidence:.0%} block-bootstrap interval",
        )
        predicted, = axis.plot(
            selected.distance_deg, selected.predicted_hazard_per_s,
            color="#D55E00", ls="--", lw=2, label="Fitted",
        )
        if legend_handles is None:
            legend_handles = [observed, predicted, band]
        axis.set_title(process)
        axis.set_xlabel("Focal target <-> reward peak (deg)")
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Transition hazard (events/s)")
    figure.suptitle(
        "Observed versus fitted transition rates by reward distance"
    )
    figure.legend(
        legend_handles,
        ["Observed", "Fitted", f"{confidence:.0%} prediction interval"],
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncol=3,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    return figure, axes, table


def two_stage_block_reward_distance_partial_effect_table(
    result, *, n_points=60, distance_quantiles=(0.01, 0.99),
    confidence=0.95, n_bootstrap=1000, random_state=2026,
):
    """Standardize block predictions while varying only focal distance."""
    if result.get("inference_unit") != "block":
        raise ValueError("result must use block as its inference unit")
    n_points = int(n_points)
    n_bootstrap = int(n_bootstrap)
    confidence = float(confidence)
    quantiles = tuple(map(float, distance_quantiles))
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    if len(quantiles) != 2 or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("distance_quantiles must contain two increasing values")

    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence) / 2.0
    rows = []
    for process in ("switch", "loss", "acquisition"):
        payloads = []
        all_distances = []
        for unit_id, model in result["block_models"].items():
            risk = model["risk_set"]
            if process == "switch":
                table = risk.loc[risk.current_state.isin([1, 2])].copy()
            elif process == "loss":
                table = risk.loc[risk.current_state.isin([1, 2])].copy()
            else:
                table = model["acquisition_risk_set"].copy()
            fit = model["fits"].get(process)
            if fit is None or not fit.get("converged", False):
                continue
            predictor = "focal_target_reward_distance_deg"
            if predictor not in fit["predictors"]:
                continue
            indices, probability = hazard_lm.predict_discrete_time_hazard(
                fit, table,
            )
            clean = table.loc[indices]
            distances = clean[predictor].to_numpy(float)
            exposure = clean["exposure_s"].to_numpy(float)
            valid = (
                np.isfinite(distances) & np.isfinite(exposure)
                & (exposure > 0) & np.isfinite(probability)
            )
            if not valid.any():
                continue
            distances = distances[valid]
            exposure = exposure[valid]
            cumulative = -np.log1p(-np.clip(
                np.asarray(probability, float)[valid], 0, 1 - 1e-12,
            ))
            predictor_index = fit["predictors"].index(predictor)
            group_size = len(fit.get("group_effect_parameters", ()))
            baseline_size = (
                len(fit["parameters"]) - len(fit["predictors"]) - group_size
            )
            beta = float(fit["parameters"][
                baseline_size + predictor_index
            ])
            scale = float(fit["predictor_scale"][predictor_index])
            payloads.append({
                "unit_id": str(unit_id), "distance": distances,
                "cumulative": cumulative, "exposure_s": float(np.sum(exposure)),
                "beta_per_unit": beta / scale,
            })
            all_distances.append(distances)
        if not payloads:
            continue
        observed_distance = np.concatenate(all_distances)
        lower, upper = np.quantile(observed_distance, quantiles)
        if not np.isfinite(lower + upper) or upper <= lower:
            continue
        grid = np.linspace(float(lower), float(upper), n_points)
        block_prediction = np.empty((len(payloads), n_points), float)
        exposure = np.asarray([
            payload["exposure_s"] for payload in payloads
        ], float)
        for block_index, payload in enumerate(payloads):
            for grid_index, distance_value in enumerate(grid):
                multiplier = np.exp(np.clip(
                    payload["beta_per_unit"]
                    * (distance_value - payload["distance"]),
                    -40, 30,
                ))
                block_prediction[block_index, grid_index] = np.sum(
                    -np.expm1(-payload["cumulative"] * multiplier)
                )
        draw_indices = rng.integers(
            0, len(payloads), size=(n_bootstrap, len(payloads)),
        )
        draw_exposure = np.sum(exposure[draw_indices], axis=1)
        for grid_index, distance_value in enumerate(grid):
            predicted_events = block_prediction[:, grid_index]
            pooled = float(np.sum(predicted_events) / np.sum(exposure))
            draws = np.divide(
                np.sum(predicted_events[draw_indices], axis=1),
                draw_exposure,
                out=np.full(n_bootstrap, np.nan), where=draw_exposure > 0,
            )
            draws = draws[np.isfinite(draws)]
            rows.append({
                "process": process,
                "distance_deg": float(distance_value),
                "predicted_hazard_per_s": pooled,
                "prediction_ci_lower": float(np.quantile(draws, alpha)),
                "prediction_ci_upper": float(np.quantile(draws, 1.0 - alpha)),
                "n_blocks": int(len(payloads)),
                "confidence": confidence,
                "n_bootstrap": n_bootstrap,
                "distance_quantile_lower": quantiles[0],
                "distance_quantile_upper": quantiles[1],
            })
    if not rows:
        raise ValueError("No eligible focal-distance partial effects were available")
    return pd.DataFrame(rows)


def plot_two_stage_block_reward_distance_partial_effects(
    result, *, n_points=60, distance_quantiles=(0.01, 0.99),
    confidence=0.95, n_bootstrap=1000, random_state=2026,
):
    """Plot standardized focal-distance effects from block-level models."""
    import matplotlib.pyplot as plt

    table = two_stage_block_reward_distance_partial_effect_table(
        result, n_points=n_points, distance_quantiles=distance_quantiles,
        confidence=confidence, n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    processes = ("switch", "loss", "acquisition")
    figure, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.2), sharex=False, sharey="col",
        squeeze=False,
    )
    legend_handles = None
    for axis, process in zip(axes.ravel(), processes):
        selected = table.loc[table.process.eq(process)].sort_values(
            "distance_deg"
        )
        band = axis.fill_between(
            selected.distance_deg, selected.prediction_ci_lower,
            selected.prediction_ci_upper, color="#D55E00", alpha=0.18,
            linewidth=0,
        )
        line, = axis.plot(
            selected.distance_deg, selected.predicted_hazard_per_s,
            color="#D55E00", lw=2,
        )
        if legend_handles is None:
            legend_handles = [line, band]
        axis.set_title(process)
        axis.set_xlabel("Focal target <-> reward peak (deg)")
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Standardized predicted hazard (events/s)")
    figure.suptitle(
        "Partial effect of focal target–reward distance"
    )
    figure.legend(
        legend_handles,
        ["Standardized prediction", f"{confidence:.0%} block-bootstrap interval"],
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncol=2,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    return figure, axes, table


def two_stage_block_reward_distance_assisted_data_table(
    result, *, n_distance_bins=10, confidence=0.95,
    n_bootstrap=1000, random_state=2026,
):
    """Create raw and model-assisted empirical focal-distance rates."""
    if result.get("inference_unit") != "block":
        raise ValueError("result must use block as its inference unit")
    n_distance_bins = int(n_distance_bins)
    n_bootstrap = int(n_bootstrap)
    confidence = float(confidence)
    if n_distance_bins < 2 or n_bootstrap < 1:
        raise ValueError("bins must be >=2 and bootstraps must be >=1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")

    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence) / 2.0
    rows = []
    for process in ("switch", "loss", "acquisition"):
        payloads = []
        for unit_id, model in result["block_models"].items():
            risk = model["risk_set"]
            if process in {"switch", "loss"}:
                table = risk.loc[risk.current_state.isin([1, 2])].copy()
                outcome = f"{process}_event"
            else:
                table = model["acquisition_risk_set"].copy()
                outcome = "candidate_acquire_event"
            fit = model["fits"].get(process)
            predictor = "focal_target_reward_distance_deg"
            if (
                fit is None or not fit.get("converged", False)
                or predictor not in fit["predictors"]
            ):
                continue
            indices, probability = hazard_lm.predict_discrete_time_hazard(
                fit, table,
            )
            clean = table.loc[indices]
            distance = clean[predictor].to_numpy(float)
            exposure = clean["exposure_s"].to_numpy(float)
            event = clean[outcome].to_numpy(float)
            probability = np.asarray(probability, float)
            valid = (
                np.isfinite(distance) & np.isfinite(exposure)
                & (exposure > 0) & np.isfinite(event)
                & np.isfinite(probability)
            )
            if not valid.any():
                continue
            distance = distance[valid]
            exposure = exposure[valid]
            event = event[valid]
            probability = np.clip(probability[valid], 0, 1 - 1e-12)
            predictor_index = fit["predictors"].index(predictor)
            group_size = len(fit.get("group_effect_parameters", ()))
            baseline_size = (
                len(fit["parameters"]) - len(fit["predictors"]) - group_size
            )
            payloads.append({
                "unit_id": str(unit_id), "distance": distance,
                "exposure": exposure, "event": event,
                "probability": probability,
                "cumulative": -np.log1p(-probability),
                "beta_per_unit": float(fit["parameters"][
                    baseline_size + predictor_index
                ]) / float(fit["predictor_scale"][predictor_index]),
            })
        if not payloads:
            continue
        all_distance = np.concatenate([
            payload["distance"] for payload in payloads
        ])
        edges = np.unique(np.nanquantile(
            all_distance, np.linspace(0, 1, n_distance_bins + 1),
        ))
        if len(edges) < 3:
            continue
        n_bins = len(edges) - 1
        n_blocks = len(payloads)
        observed = np.zeros((n_blocks, n_bins), float)
        expected = np.zeros((n_blocks, n_bins), float)
        bin_exposure = np.zeros((n_blocks, n_bins), float)
        distance_exposure = np.zeros((n_blocks, n_bins), float)
        for block_index, payload in enumerate(payloads):
            bin_index = np.clip(
                np.digitize(payload["distance"], edges[1:-1]),
                0, n_bins - 1,
            )
            for bin_number in range(n_bins):
                selected = bin_index == bin_number
                if not selected.any():
                    continue
                observed[block_index, bin_number] = np.sum(
                    payload["event"][selected]
                )
                expected[block_index, bin_number] = np.sum(
                    payload["probability"][selected]
                )
                bin_exposure[block_index, bin_number] = np.sum(
                    payload["exposure"][selected]
                )
                distance_exposure[block_index, bin_number] = np.sum(
                    payload["distance"][selected]
                    * payload["exposure"][selected]
                )
        total_bin_exposure = np.sum(bin_exposure, axis=0)
        x_values = np.divide(
            np.sum(distance_exposure, axis=0), total_bin_exposure,
            out=np.full(n_bins, np.nan), where=total_bin_exposure > 0,
        )
        reference_exposure = np.asarray([
            np.sum(payload["exposure"]) for payload in payloads
        ], float)
        counterfactual = np.empty((n_blocks, n_bins), float)
        for block_index, payload in enumerate(payloads):
            for bin_number, distance_value in enumerate(x_values):
                multiplier = np.exp(np.clip(
                    payload["beta_per_unit"]
                    * (distance_value - payload["distance"]),
                    -40, 30,
                ))
                counterfactual[block_index, bin_number] = np.sum(
                    -np.expm1(-payload["cumulative"] * multiplier)
                )

        draw_indices = rng.integers(
            0, n_blocks, size=(n_bootstrap, n_blocks),
        )
        draw_reference_exposure = np.sum(
            reference_exposure[draw_indices], axis=1,
        )
        for bin_number, distance_value in enumerate(x_values):
            if not np.isfinite(distance_value):
                continue
            total_observed = float(np.sum(observed[:, bin_number]))
            total_expected = float(np.sum(expected[:, bin_number]))
            total_exposure = float(total_bin_exposure[bin_number])
            partial_rate = float(
                np.sum(counterfactual[:, bin_number])
                / np.sum(reference_exposure)
            )
            adjusted_rate = (
                total_observed / total_expected * partial_rate
                if total_expected > 0 else np.nan
            )
            draw_observed = np.sum(
                observed[draw_indices, bin_number], axis=1,
            )
            draw_expected = np.sum(
                expected[draw_indices, bin_number], axis=1,
            )
            draw_bin_exposure = np.sum(
                bin_exposure[draw_indices, bin_number], axis=1,
            )
            draw_partial = np.divide(
                np.sum(counterfactual[draw_indices, bin_number], axis=1),
                draw_reference_exposure,
                out=np.full(n_bootstrap, np.nan),
                where=draw_reference_exposure > 0,
            )
            draw_adjusted = np.divide(
                draw_observed, draw_expected,
                out=np.full(n_bootstrap, np.nan), where=draw_expected > 0,
            ) * draw_partial
            draw_raw = np.divide(
                draw_observed, draw_bin_exposure,
                out=np.full(n_bootstrap, np.nan), where=draw_bin_exposure > 0,
            )
            draw_adjusted = draw_adjusted[np.isfinite(draw_adjusted)]
            draw_raw = draw_raw[np.isfinite(draw_raw)]
            rows.append({
                "process": process,
                "distance_deg": float(distance_value),
                "raw_observed_hazard_per_s": total_observed / total_exposure,
                "raw_ci_lower": float(np.quantile(draw_raw, alpha)),
                "raw_ci_upper": float(np.quantile(draw_raw, 1 - alpha)),
                "adjusted_observed_hazard_per_s": adjusted_rate,
                "adjusted_ci_lower": float(np.quantile(
                    draw_adjusted, alpha,
                )),
                "adjusted_ci_upper": float(np.quantile(
                    draw_adjusted, 1 - alpha,
                )),
                "partial_prediction_per_s": partial_rate,
                "observed_events": total_observed,
                "expected_events": total_expected,
                "n_blocks": int(np.sum(bin_exposure[:, bin_number] > 0)),
                "confidence": confidence,
                "n_bootstrap": n_bootstrap,
            })
    if not rows:
        raise ValueError("No model-assisted focal-distance data were available")
    return pd.DataFrame(rows)


def plot_two_stage_block_reward_distance_assisted_partial_effects(
    result, *, n_distance_bins=10, n_points=60,
    distance_quantiles=(0.01, 0.99), confidence=0.95,
    n_bootstrap=1000, random_state=2026, show_raw=True,
    adjusted_color="#0072B2", show_titles=True, show_legend=True,
    remove_top_right_spines=False, middle_xlabel_only=False,
):
    """Compare raw and assisted empirical rates with the partial effect."""
    import matplotlib.pyplot as plt

    curve = two_stage_block_reward_distance_partial_effect_table(
        result, n_points=n_points, distance_quantiles=distance_quantiles,
        confidence=confidence, n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    points = two_stage_block_reward_distance_assisted_data_table(
        result, n_distance_bins=n_distance_bins, confidence=confidence,
        n_bootstrap=n_bootstrap, random_state=random_state,
    )
    processes = ("switch", "loss", "acquisition")
    figure, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.2), sharex=False, sharey="col",
        squeeze=False,
    )
    legend_handles = None
    for axis, process in zip(axes.ravel(), processes):
        selected_curve = curve.loc[curve.process.eq(process)].sort_values(
            "distance_deg"
        )
        selected_points = points.loc[points.process.eq(process)].sort_values(
            "distance_deg"
        )
        band = axis.fill_between(
            selected_curve.distance_deg, selected_curve.prediction_ci_lower,
            selected_curve.prediction_ci_upper,
            color="#D55E00", alpha=0.18, linewidth=0,
        )
        line, = axis.plot(
            selected_curve.distance_deg,
            selected_curve.predicted_hazard_per_s,
            color="#D55E00", lw=2,
        )
        raw = None
        if show_raw:
            raw = axis.errorbar(
                selected_points.distance_deg,
                selected_points.raw_observed_hazard_per_s,
                yerr=np.vstack([
                    np.maximum(
                        selected_points.raw_observed_hazard_per_s
                        - selected_points.raw_ci_lower, 0,
                    ),
                    np.maximum(
                        selected_points.raw_ci_upper
                        - selected_points.raw_observed_hazard_per_s, 0,
                    ),
                ]),
                color="0.55", marker="o", markerfacecolor="none",
                ms=4, lw=1, alpha=0.7,
            )
        adjusted = axis.errorbar(
            selected_points.distance_deg,
            selected_points.adjusted_observed_hazard_per_s,
            yerr=np.vstack([
                np.maximum(
                    selected_points.adjusted_observed_hazard_per_s
                    - selected_points.adjusted_ci_lower, 0,
                ),
                np.maximum(
                    selected_points.adjusted_ci_upper
                    - selected_points.adjusted_observed_hazard_per_s, 0,
                ),
            ]),
            color=adjusted_color, marker="o", ms=4, lw=1.2,
        )
        if legend_handles is None:
            legend_handles = ([raw] if raw is not None else []) + [
                adjusted, line, band,
            ]
        if show_titles:
            axis.set_title(process)
        if not middle_xlabel_only or process == "loss":
            axis.set_xlabel("Focal target <-> reward peak (deg)")
        if remove_top_right_spines:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Transition hazard (events/s)")
    if show_titles:
        figure.suptitle(
            "Empirical comparison with the focal-distance partial effect"
        )
    if show_legend:
        legend_labels = (
            (["Raw empirical"] if show_raw else [])
            + [
                "Model-assisted empirical", "Standardized prediction",
                f"{confidence:.0%} block-bootstrap interval",
            ]
        )
        figure.legend(
            legend_handles, legend_labels, frameon=False, loc="upper center",
            bbox_to_anchor=(0.5, 0.955), ncol=len(legend_labels),
        )
    top = 0.88 if (show_titles or show_legend) else 1
    figure.tight_layout(rect=(0, 0, 1, top))
    combined = pd.concat([
        points.assign(table_kind="empirical_points"),
        curve.assign(table_kind="partial_curve"),
    ], ignore_index=True, sort=False)
    return figure, axes, combined


def summarize_transition_data(prepared_range):
    risk = prepared_range["risk_set"]
    return pd.DataFrame({
        "risk_process": ["tracked", "tracked", "nontracking"],
        "event": ["switch", "loss", "acquisition"],
        "n_risk_rows": [risk.current_state.isin([1, 2]).sum()] * 2 + [risk.current_state.eq(3).sum()],
        "n_events": [risk.switch_event.sum(), risk.loss_event.sum(), risk.acquire_event.sum()],
        "exposure_s": [risk.loc[risk.current_state.isin([1, 2]), "exposure_s"].sum()] * 2
                      + [risk.loc[risk.current_state.eq(3), "exposure_s"].sum()],
    })
