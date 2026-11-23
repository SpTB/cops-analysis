"""Simulation utilities for VL2 experimental-design and recovery analyses."""

from __future__ import annotations

import os
import pathlib
import threading

import numpy as np
import vlrate
import vltransition_likelihood as transition_likelihood
import pandas as pd
from scipy.special import expit, log_ndtr, logsumexp


STATE_NAMES = ("TLeft", "TRight", "NonTracking")
TLEFT, TRIGHT, NONTRACKING = range(3)

# Subjective task-rule uncertainty bounds used by the Bayesian change-point
# simulator and, later, as optimizer bounds.  Ten trials already makes the
# nominal 55--65 window very broad; five degrees makes the logistic minimum-
# shift rule only weakly informative across the task's 5--10 degree annulus.
CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS = (0.0, 10.0)
CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG = (0.0, 5.0)

_PORTABLE_JOBLIB_LOCK = threading.RLock()


def load_joblib_portable(path, **kwargs):
    """Load a joblib artifact containing paths saved on another OS.

    Python refuses to instantiate ``pathlib.WindowsPath`` on Linux even when
    that path is merely metadata inside an otherwise portable artifact.  While
    unpickling under WSL, map that class to ``PureWindowsPath`` so its original
    spelling and semantics are retained without pretending it is a usable
    local filesystem path.  The temporary module-level substitution is locked
    and always restored.
    """
    import joblib

    if os.name == "nt":
        return joblib.load(path, **kwargs)
    with _PORTABLE_JOBLIB_LOCK:
        original = pathlib.WindowsPath
        pathlib.WindowsPath = pathlib.PureWindowsPath
        try:
            return joblib.load(path, **kwargs)
        finally:
            pathlib.WindowsPath = original


def _spatial_prior(grid, *, prior_type="gaussian", prior_sd_deg=12.0):
    """Return a normalized spatial prior on a flattened 2-D grid."""
    grid = np.asarray(grid, dtype=float)
    kind = str(prior_type).strip().lower().replace("_", "-")
    if kind in {"uniform", "flat", "uniform-square", "flat-square"}:
        prior = np.ones(len(grid), dtype=float)
        kind = "uniform"
    elif kind in {"gaussian", "broad-gaussian"}:
        sd = float(prior_sd_deg)
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("prior_sd_deg must be positive for Gaussian prior")
        prior = np.exp(-0.5*np.sum((grid/sd)**2, axis=1))
        kind = "gaussian"
    else:
        raise ValueError("prior_type must be 'uniform' or 'gaussian'")
    prior /= np.sum(prior)
    return prior, kind


def load_sm3_condition_profile(
    fit_path, *, dynamic_threshold_points=250.0,
    control_threshold_points=325.0,
):
    """Extract a simulation-ready condition profile from one SM3 artifact.

    Dynamic-background parameters are medians across fitted blocks.  The
    no-background control row is summarized across its held-out fold fits.
    This preserves the empirical ordering across visibility conditions while
    retaining the task's distinct reward threshold for control trials.
    """
    saved = load_joblib_portable(fit_path)
    table = pd.DataFrame(saved["independent"]["parameter_table"]).copy()
    columns = (
        "sensory_sd_typical_speed", "switch_rate_per_s",
        "acquisition_rate_per_s", "loss_rate_per_s", "beta_velocity",
        "sigma_motor",
    )
    missing = set(columns).difference(table.columns)
    if missing:
        raise KeyError(
            "SM3 parameter table is missing: "
            + ", ".join(sorted(missing))
        )
    dynamic = table.groupby(
        ["backgroundNoiseLvl", "targetVisibility"], as_index=False,
        sort=True,
    )[list(columns)].median()

    control_rows = []
    no_background = saved.get("no_background", {})
    for condition in no_background.get("condition_results", ()): 
        background, visibility = map(float, condition["condition_pair"])
        sensory_fit = condition.get("one_target_sensory_fit", {})
        sensory = sensory_fit.get(
            "sensory_sd_typical_speed",
            sensory_fit.get("sensory_sd_zero_speed", np.nan),
        )
        for fold in condition["model"].get("fold_results", ()):
            for fit in fold.get("condition_fits", ()):
                control_rows.append({
                    "backgroundNoiseLvl": background,
                    "targetVisibility": visibility,
                    "sensory_sd_typical_speed": float(sensory),
                    **{
                        name: float(fit[name]) for name in columns[1:]
                    },
                })
    if control_rows:
        control = pd.DataFrame(control_rows).groupby(
            ["backgroundNoiseLvl", "targetVisibility"], as_index=False,
            sort=True,
        )[list(columns)].median()
        dynamic = pd.concat([dynamic, control], ignore_index=True)

    profile = dynamic.rename(columns={
        "backgroundNoiseLvl": "background_noise_lvl",
        "targetVisibility": "target_visibility",
        "sensory_sd_typical_speed": "sensory_sd_typical_speed_deg",
        "sigma_motor": "sigma_motor_deg",
    })
    profile["is_control"] = profile["background_noise_lvl"].eq(-1.0)
    profile["reward_threshold_points"] = np.where(
        profile["is_control"], float(control_threshold_points),
        float(dynamic_threshold_points),
    )
    profile["condition_label"] = [
        (
            "control: no background"
            if control else f"dynamic: visibility {visibility:g}"
        )
        for control, visibility in zip(
            profile["is_control"], profile["target_visibility"]
        )
    ]
    profile = profile.sort_values(
        ["is_control", "target_visibility"], ascending=[False, False]
    ).reset_index(drop=True)
    profile.insert(0, "condition_index", np.arange(len(profile), dtype=int))
    profile.attrs.update({
        "source_path": str(fit_path),
        "animal": saved.get("animal"), "date": saved.get("date"),
    })
    return profile


def _condition_profile_frame(condition_profile):
    if condition_profile is None:
        return None
    profile = pd.DataFrame(condition_profile).copy()
    required = {"background_noise_lvl", "target_visibility"}
    missing = required.difference(profile.columns)
    if missing:
        raise KeyError(
            "condition profile is missing: " + ", ".join(sorted(missing))
        )
    if profile.empty:
        raise ValueError("condition profile cannot be empty")
    duplicates = profile.duplicated(list(required), keep=False)
    if duplicates.any():
        raise ValueError("condition profile contains duplicate condition pairs")
    return profile.reset_index(drop=True)


def _balanced_condition_indices(n_trials, n_conditions, rng):
    """Return a shuffled schedule with condition counts differing by <= 1."""
    n_trials, n_conditions = int(n_trials), int(n_conditions)
    if n_trials <= 0 or n_conditions <= 0:
        raise ValueError("n_trials and n_conditions must be positive")
    quotient, remainder = divmod(n_trials, n_conditions)
    indices = np.tile(np.arange(n_conditions, dtype=int), quotient)
    if remainder:
        indices = np.r_[
            indices, rng.choice(n_conditions, size=remainder, replace=False)
        ]
    return rng.permutation(indices)


def _schedule_condition_profile(n_trials, condition_profile, rng):
    profile = _condition_profile_frame(condition_profile)
    if profile is None:
        return None
    indices = _balanced_condition_indices(n_trials, len(profile), rng)
    return profile, indices


def _trial_condition_parameters(schedule, condition_profile, defaults):
    """Resolve scalar defaults or profile columns to trial-length arrays."""
    n_trials = len(schedule["trial_reward_center_deg"])
    profile = _condition_profile_frame(condition_profile)
    resolved = {
        key: np.full(n_trials, float(value), dtype=float)
        for key, value in defaults.items()
    }
    if profile is None:
        return resolved
    background = np.asarray(schedule["background_noise_lvl"], dtype=float)
    visibility = np.asarray(schedule["target_visibility"], dtype=float)
    matched = np.zeros(n_trials, dtype=bool)
    for _, row in profile.iterrows():
        use = (
            np.isclose(background, float(row["background_noise_lvl"]))
            &np.isclose(visibility, float(row["target_visibility"]))
        )
        matched |= use
        for key in resolved:
            if key in profile.columns and np.isfinite(float(row[key])):
                resolved[key][use] = float(row[key])
    if not np.all(matched):
        missing = sorted(set(zip(background[~matched], visibility[~matched])))
        raise ValueError(f"condition profile does not cover scheduled pairs: {missing}")
    return resolved


def _environment_kwargs_with_conditions(environment_kwargs, condition_profile):
    kwargs = {} if environment_kwargs is None else dict(environment_kwargs)
    if condition_profile is not None:
        profile = _condition_profile_frame(condition_profile)
        kwargs["trial_conditions"] = profile.to_dict("records")
    return kwargs


def cops_task_geometry(
    *, monitor_width_cm=47.0, viewing_distance_cm=58.0,
    screen_width_px=1920, texture_size_px=320,
    displayed_texture_size_px=1080, target_radius_texture_px=25.0,
    hidden_boundary_fraction=0.2, radius_reference_monitor_width_cm=38.5,
    radius_reference_viewing_distance_cm=58.0,
    radius_reference_screen_width_px=1920,
):
    """Return the normalized-to-degree geometry used by the CoPs task."""
    values = np.asarray([
        monitor_width_cm, viewing_distance_cm, screen_width_px,
        texture_size_px, displayed_texture_size_px,
        target_radius_texture_px,
    ], dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("all geometry dimensions must be positive and finite")
    display_scale = float(displayed_texture_size_px)/float(texture_size_px)
    degrees_per_pixel = np.degrees(np.arctan(
        (float(monitor_width_cm)/2)/float(viewing_distance_cm)
    ))/(float(screen_width_px)/2)
    reference_degrees_per_pixel = np.degrees(np.arctan(
        (float(radius_reference_monitor_width_cm)/2)
        /float(radius_reference_viewing_distance_cm)
    ))/(float(radius_reference_screen_width_px)/2)
    target_radius_deg = (
        float(target_radius_texture_px)*display_scale*reference_degrees_per_pixel
    )
    resolved_target_radius_texture_px = (
        target_radius_deg/degrees_per_pixel/display_scale
    )
    usable_half_range_px = (
        float(texture_size_px)/2-resolved_target_radius_texture_px
    )
    if usable_half_range_px <= 0:
        raise ValueError("target radius leaves no usable texture area")
    normalized_unit_deg = usable_half_range_px*display_scale*degrees_per_pixel
    boundary_normalized = 1+(
        2*resolved_target_radius_texture_px*float(hidden_boundary_fraction)
        /usable_half_range_px
    )
    return {
        "monitor_width_cm": float(monitor_width_cm),
        "viewing_distance_cm": float(viewing_distance_cm),
        "screen_width_px": int(screen_width_px),
        "texture_size_px": int(texture_size_px),
        "displayed_texture_size_px": int(displayed_texture_size_px),
        "target_radius_reference_texture_px": float(target_radius_texture_px),
        "target_radius_texture_px": resolved_target_radius_texture_px,
        "target_radius_deg": target_radius_deg,
        "hidden_boundary_fraction": float(hidden_boundary_fraction),
        "display_scale": display_scale,
        "degrees_per_pixel": degrees_per_pixel,
        "normalized_unit_deg": normalized_unit_deg,
        "boundary_normalized": boundary_normalized,
        "boundary_deg": boundary_normalized*normalized_unit_deg,
    }


def sample_reward_centers(
    n_blocks, *, min_radius_deg=5.0, max_radius_deg=10.0,
    min_shift_deg=5.0, seed=2027, max_attempts=100_000,
    repeat_policy="none",
):
    """Sample reward centers uniformly by area in an annulus.

    Consecutive centers must differ by ``min_shift_deg``. The inner-radius and
    shift constraints are explicit simulation assumptions: the checked runtime
    passes only its 10-degree outer radius, although ``drawRewPeak`` supports
    an inner radius.
    """
    n_blocks = int(n_blocks)
    if repeat_policy not in ("none", "once_any", "once_first"):
        raise ValueError("repeat_policy must be none, once_any, or once_first")
    if repeat_policy != "none" and n_blocks < 3:
        raise ValueError("A nonconsecutive center return needs at least three blocks")
    min_radius_deg = float(min_radius_deg)
    max_radius_deg = float(max_radius_deg)
    min_shift_deg = float(min_shift_deg)
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive")
    if not 0 <= min_radius_deg < max_radius_deg:
        raise ValueError("reward radii must satisfy 0 <= min < max")
    if not 0 <= min_shift_deg <= 2*max_radius_deg:
        raise ValueError("min_shift_deg is infeasible")
    rng = np.random.default_rng(seed)
    centers = np.empty((n_blocks, 2), dtype=float)
    for block in range(n_blocks):
        for _ in range(int(max_attempts)):
            radius = np.sqrt(rng.uniform(min_radius_deg**2, max_radius_deg**2))
            angle = rng.uniform(0, 2*np.pi)
            candidate = radius*np.asarray([np.cos(angle), np.sin(angle)])
            if block == 0 or np.linalg.norm(candidate-centers[block-1]) >= min_shift_deg:
                centers[block] = candidate
                break
        else:
            raise RuntimeError("could not sample a reward center satisfying the shift")
    if repeat_policy != "none":
        # Replace exactly one later block, retaining the minimum shift on both
        # sides of the return. Other blocks keep their newly sampled centers.
        for attempt in range(min(int(max_attempts), 1000)):
            candidates = []
            for destination in range(2, n_blocks):
                sources = (0,) if repeat_policy == "once_first" else range(destination-1)
                for source in sources:
                    center = centers[source]
                    if np.linalg.norm(center-centers[destination-1]) < min_shift_deg:
                        continue
                    if (destination+1 < n_blocks and
                            np.linalg.norm(center-centers[destination+1]) < min_shift_deg):
                        continue
                    candidates.append((source, destination))
            if candidates:
                break
            centers = sample_reward_centers(
                n_blocks, min_radius_deg=min_radius_deg,
                max_radius_deg=max_radius_deg, min_shift_deg=min_shift_deg,
                seed=seed+attempt+1, max_attempts=max_attempts,
            )
        else:
            raise RuntimeError("No center return satisfies the minimum shift constraint")
        source, destination = candidates[int(rng.integers(len(candidates)))]
        centers[destination] = centers[source]
    return centers


def _simulate_rejecting_random_walks(
    initial, n_intervals, rng, *, step_sigma, step_cap_sigma,
    boundary, reject_max_attempts,
):
    """Vectorized equivalent of Gaussian/reject mode in ``sim_targ_pos``."""
    initial = np.asarray(initial, dtype=float)
    paths = np.empty((initial.shape[0], n_intervals+1, 2, 2), dtype=float)
    paths[:, 0] = np.clip(initial, -boundary, boundary)
    cap = float(step_cap_sigma)*float(step_sigma)
    for time_index in range(1, n_intervals+1):
        previous = paths[:, time_index-1]
        current = np.empty_like(previous)
        for target in range(2):
            for axis in range(2):
                pending = np.ones(initial.shape[0], dtype=bool)
                for _ in range(int(reject_max_attempts)):
                    count = int(pending.sum())
                    if count == 0:
                        break
                    delta = np.clip(rng.normal(0, step_sigma, count), -cap, cap)
                    candidate = previous[pending, target, axis]+delta
                    accepted = (candidate >= -boundary) & (candidate <= boundary)
                    indices = np.flatnonzero(pending)
                    current[indices[accepted], target, axis] = candidate[accepted]
                    pending[indices[accepted]] = False
                if np.any(pending):
                    delta = np.clip(
                        rng.normal(0, step_sigma, int(pending.sum())), -cap, cap
                    )
                    current[pending, target, axis] = np.clip(
                        previous[pending, target, axis]+delta, -boundary, boundary
                    )
        paths[:, time_index] = current
    return paths


def _reward_updates_per_state_step(n_intervals, state_dt, reward_update_hz):
    """Map the task's fast eye/reward clock onto slower target-state steps."""
    reward_update_hz = float(reward_update_hz)
    if not np.isfinite(reward_update_hz) or reward_update_hz <= 0:
        raise ValueError("reward_update_hz must be positive and finite")
    duration = int(n_intervals)*float(state_dt)
    n_updates = int(round(duration*reward_update_hz))
    update_times = np.arange(n_updates, dtype=float)/reward_update_hz
    step_index = np.minimum(
        np.floor(update_times/float(state_dt)).astype(int), int(n_intervals)-1
    )
    return np.bincount(step_index, minlength=int(n_intervals)), update_times


def _integrate_task_rewards(
    states, target_points, *, state_dt, reward_update_hz,
    reward_threshold_points, reward_duration_sec,
    earned_points_per_step=None,
):
    """Integrate points at eye-sample rate while states/targets update slowly."""
    states = np.asarray(states, dtype=np.int8)
    target_points = np.asarray(target_points, dtype=float)
    n_trials, n_samples = states.shape
    n_intervals = n_samples-1
    counts, update_times = _reward_updates_per_state_step(
        n_intervals, state_dt, reward_update_hz
    )
    point_increment = np.zeros((n_trials, n_intervals), dtype=float)
    reward_event_count = np.zeros((n_trials, n_intervals), dtype=np.int16)
    reward_accumulator = np.zeros((n_trials, n_intervals+1), dtype=float)
    reward_event_times = []
    threshold = np.asarray(reward_threshold_points, dtype=float)
    if threshold.ndim == 0:
        threshold = np.full(n_trials, float(threshold), dtype=float)
    if threshold.shape != (n_trials,) or np.any(
        ~np.isfinite(threshold) | (threshold <= 0)
    ):
        raise ValueError(
            "reward_threshold_points must be positive scalar or trial vector"
        )
    duration = float(reward_duration_sec)
    if earned_points_per_step is not None:
        earned_points_per_step = np.asarray(earned_points_per_step, dtype=float)
        if earned_points_per_step.shape != (n_trials, n_intervals):
            raise ValueError(
                "earned_points_per_step must have shape "
                f"{(n_trials, n_intervals)}"
            )
    for trial in range(n_trials):
        accumulated = 0.0
        reward_on_until = -np.inf
        sample_cursor = 0
        trial_events = []
        for step, n_updates in enumerate(counts):
            current = int(states[trial, step])
            if earned_points_per_step is None:
                earned = (
                    float(target_points[trial, step, current])
                    if current in (TLEFT, TRIGHT) else 0.0
                )
            else:
                earned = float(earned_points_per_step[trial, step])
            for _ in range(int(n_updates)):
                sample_time = float(update_times[sample_cursor])
                sample_cursor += 1
                accumulated += earned
                point_increment[trial, step] += earned
                if (
                    accumulated > threshold[trial]
                    and sample_time >= reward_on_until
                ):
                    reward_event_count[trial, step] += 1
                    trial_events.append(sample_time)
                    accumulated = 0.0
                    reward_on_until = sample_time+duration
            reward_accumulator[trial, step+1] = accumulated
        reward_event_times.append(np.asarray(trial_events, dtype=float))
    return {
        "point_increment": point_increment,
        "reward_event": reward_event_count > 0,
        "reward_event_count": reward_event_count,
        "reward_event_times_sec": reward_event_times,
        "reward_accumulator": reward_accumulator,
        "reward_updates_per_state_step": counts,
        "n_reward_updates_per_trial": int(counts.sum()),
    }


def _simulate_reward_evaluation_error(
    states, target_position_deg, reward_center_deg, *,
    reward_sigma_deg, reward_point_scalar, closeness_radius_deg,
    sensory_sd_deg, sigma_motor_deg, dt, correlation_time_sec=0.1,
    seed=2028,
):
    """Generate a reward-only gaze proxy around the currently tracked target.

    This is deliberately lighter than simulating raw eye traces or saccades.
    At every target/state step it samples a temporally correlated 2-D tracking
    error with the SM3 marginal emission variance, then evaluates the exact
    task reward equation at that proxy gaze position.
    """
    states = np.asarray(states, dtype=np.int8)
    targets = np.asarray(target_position_deg, dtype=float)
    centers = np.asarray(reward_center_deg, dtype=float)
    n_trials, n_samples = states.shape
    n_intervals = n_samples-1
    if targets.shape[:3] != (n_trials, n_samples, 2):
        raise ValueError("target positions are not aligned to states")
    if centers.shape != (n_trials, 2):
        raise ValueError("reward centers must have shape (trial, 2)")
    sensory_sd_deg = np.asarray(sensory_sd_deg, dtype=float)
    sigma_motor_deg = np.asarray(sigma_motor_deg, dtype=float)
    if sensory_sd_deg.ndim == 0:
        sensory_sd_deg = np.full(n_trials, float(sensory_sd_deg))
    if sigma_motor_deg.ndim == 0:
        sigma_motor_deg = np.full(n_trials, float(sigma_motor_deg))
    if sensory_sd_deg.shape != (n_trials,) or sigma_motor_deg.shape != (n_trials,):
        raise ValueError("tracking-error SDs must be scalar or trial vectors")
    total_sd = np.hypot(sensory_sd_deg, sigma_motor_deg)
    if np.any(total_sd < 0) or np.any(~np.isfinite(total_sd)):
        raise ValueError("tracking-error SDs must be finite and nonnegative")
    radius = float(closeness_radius_deg)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("closeness_radius_deg must be positive and finite")
    tau = float(correlation_time_sec)
    rho = 0.0 if tau <= 0 else float(np.exp(-float(dt)/tau))
    innovation_sd = total_sd*np.sqrt(max(1.0-rho*rho, 0.0))
    rng = np.random.default_rng(seed)
    error = np.zeros((n_trials, n_intervals, 2), dtype=float)
    if np.any(total_sd > 0):
        error[:, 0] = rng.normal(size=(n_trials, 2))*total_sd[:, None]
        for step in range(1, n_intervals):
            error[:, step] = (
                rho*error[:, step-1]
                + rng.normal(size=(n_trials, 2))*innovation_sd[:, None]
            )

    rows = np.arange(n_trials)[:, None]
    steps = np.arange(n_intervals)[None, :]
    tracked_index = np.clip(states[:, :-1], TLEFT, TRIGHT)
    tracked_position = targets[rows, steps, tracked_index]
    evaluation_position = tracked_position+error
    distance_to_targets = np.linalg.norm(
        evaluation_position[:, :, None, :]-targets[:, :-1], axis=-1
    )
    closeness = np.clip(
        1.0-np.min(distance_to_targets, axis=2)/radius, 0.0, 1.0
    )
    reward_distance = np.linalg.norm(
        evaluation_position-centers[:, None, :], axis=2
    )
    reward_field = np.exp(
        -0.5*(reward_distance/float(reward_sigma_deg))**2
    )
    gaussian_points = 1.0+(float(reward_point_scalar)-1.0)*reward_field
    tracking = states[:, :-1] != NONTRACKING
    points = np.where(tracking, closeness*gaussian_points, 0.0)
    evaluation_position[~tracking] = np.nan
    error[~tracking] = np.nan
    closeness[~tracking] = np.nan
    return {
        "earned_points_per_reward_update": points,
        "reward_evaluation_position_deg": evaluation_position,
        "tracking_error_xy_deg": error,
        "tracking_error_distance_deg": np.linalg.norm(error, axis=2),
        "closeness": closeness,
        "reward_field_at_evaluation_position": reward_field,
        "sensory_sd_deg": sensory_sd_deg,
        "sigma_motor_deg": sigma_motor_deg,
        "total_tracking_error_sd_per_axis_deg": total_sd,
        "tracking_error_correlation_time_sec": tau,
        "tracking_error_ar1": rho,
        "closeness_radius_deg": radius,
    }


def simulate_task_environment(
    state_simulation, *, n_reward_blocks=None,
    reward_block_length_range=(55, 65), start_radius_normalized=0.5,
    reward_block_length_ranges=None, reward_block_range_probabilities=None,
    reward_block_regime_order="random", reward_block_regime_start=0,
    step_size_multiplier=0.4, step_noise_sigma=0.07,
    step_noise_cap_sigma=3.5, boundary_mode="reject",
    boundary_reject_max_attempts=50, reward_min_radius_deg=5.0,
    reward_max_radius_deg=10.0, reward_min_shift_deg=5.0,
    reward_center_repeat_policy="none",
    reward_sigma_deg=3.5, reward_point_scalar=2.25,
    reward_threshold_points=250.0, reward_duration_sec=0.25,
    reward_update_hz=500.0, closeness_radius_multiplier=2.5,
    seed=2027, geometry=None, canonicalize_start_left=True,
    integrate_rewards=True, trial_conditions=None,
):
    """Add task-faithful targets, reward fields, and releases to a state run.

    Since gaze is intentionally omitted, points are evaluated at the currently
    tracked target (perfect target-centered gaze); NonTracking earns no points.
    """
    if str(boundary_mode).lower() != "reject":
        raise NotImplementedError("only the task's reject boundary mode is supported")
    states = np.asarray(state_simulation["states"], dtype=np.int8)
    if states.ndim != 2 or states.shape[1] < 2:
        raise ValueError("state_simulation must contain trial-by-time states")
    n_trials, n_samples = states.shape
    n_intervals = n_samples-1
    dt = float(state_simulation["parameters"]["dt"])
    geometry = cops_task_geometry() if geometry is None else dict(geometry)
    rng = np.random.default_rng(seed)

    scheduled_conditions = _schedule_condition_profile(
        n_trials, trial_conditions, rng
    )
    if scheduled_conditions is None:
        condition_profile = None
        condition_index = np.zeros(n_trials, dtype=int)
        background_noise_lvl = np.full(n_trials, np.nan)
        target_visibility = np.full(n_trials, np.nan)
        trial_reward_threshold = np.full(
            n_trials, float(reward_threshold_points), dtype=float
        )
        condition_label = np.full(n_trials, "unspecified", dtype=object)
    else:
        condition_profile, condition_index = scheduled_conditions
        selected = condition_profile.iloc[condition_index]
        background_noise_lvl = selected["background_noise_lvl"].to_numpy(
            dtype=float
        )
        target_visibility = selected["target_visibility"].to_numpy(dtype=float)
        if "reward_threshold_points" in selected:
            trial_reward_threshold = selected[
                "reward_threshold_points"
            ].to_numpy(dtype=float)
        else:
            trial_reward_threshold = np.full(
                n_trials, float(reward_threshold_points), dtype=float
            )
        condition_label = (
            selected["condition_label"].astype(str).to_numpy()
            if "condition_label" in selected
            else np.asarray([
                f"bg={background:g}, visibility={visibility:g}"
                for background, visibility in zip(
                    background_noise_lvl, target_visibility
                )
            ])
        )

    start_angle = rng.uniform(0, 2*np.pi, n_trials)
    target1 = float(start_radius_normalized)*np.column_stack((
        np.cos(start_angle), np.sin(start_angle)
    ))
    initial = np.stack((target1, -target1), axis=1)
    step_sigma = float(step_size_multiplier)*float(step_noise_sigma)
    target_position_normalized = _simulate_rejecting_random_walks(
        initial, n_intervals, rng, step_sigma=step_sigma,
        step_cap_sigma=step_noise_cap_sigma,
        boundary=float(geometry["boundary_normalized"]),
        reject_max_attempts=boundary_reject_max_attempts,
    )
    # The task's raw target IDs follow the random angle.  The fitted HMM uses
    # start-canonical identities, so keep target 0 as the one initially left
    # (breaking an exact horizontal tie by vertical position) for state/target
    # alignment without ever swapping identities later in the trial.
    order_swapped = np.zeros(n_trials, dtype=bool)
    if canonicalize_start_left:
        start = target_position_normalized[:, 0]
        order_swapped = ((start[:, 0, 0] > start[:, 1, 0]) |
                         ((start[:, 0, 0] == start[:, 1, 0]) &
                          (start[:, 0, 1] > start[:, 1, 1])))
        target_position_normalized[order_swapped] = (
            target_position_normalized[order_swapped, :, ::-1, :]
        )
    target_position_deg = target_position_normalized*geometry["normalized_unit_deg"]

    reward_block_regime_index = None
    normalized_block_ranges = None
    normalized_block_probabilities = None
    regime_order = str(reward_block_regime_order).strip().lower()
    if regime_order not in {"random", "alternating"}:
        raise ValueError("reward_block_regime_order must be 'random' or 'alternating'")
    if regime_order == "alternating" and reward_block_length_ranges is None:
        raise ValueError("alternating regimes require reward_block_length_ranges")
    if reward_block_length_ranges is not None:
        normalized_block_ranges = np.asarray(
            reward_block_length_ranges, dtype=int
        )
        if (
            normalized_block_ranges.ndim != 2
            or normalized_block_ranges.shape[1] != 2
            or len(normalized_block_ranges) == 0
            or np.any(normalized_block_ranges[:, 0] <= 0)
            or np.any(
                normalized_block_ranges[:, 1]
                < normalized_block_ranges[:, 0]
            )
        ):
            raise ValueError(
                "reward_block_length_ranges must be positive (min, max) pairs"
            )
        if regime_order == "alternating":
            if reward_block_range_probabilities is not None:
                raise ValueError("alternating regimes do not use range probabilities")
            if (int(reward_block_regime_start) != reward_block_regime_start
                    or not 0 <= int(reward_block_regime_start) < len(normalized_block_ranges)):
                raise ValueError("reward_block_regime_start must index reward_block_length_ranges")
        elif reward_block_range_probabilities is None:
            normalized_block_probabilities = np.full(
                len(normalized_block_ranges),
                1.0 / len(normalized_block_ranges),
                dtype=float,
            )
        else:
            normalized_block_probabilities = np.asarray(
                reward_block_range_probabilities, dtype=float
            )
            if (
                normalized_block_probabilities.shape
                != (len(normalized_block_ranges),)
                or np.any(~np.isfinite(normalized_block_probabilities))
                or np.any(normalized_block_probabilities < 0)
                or np.sum(normalized_block_probabilities) <= 0
            ):
                raise ValueError(
                    "reward_block_range_probabilities must be nonnegative, "
                    "finite, and match reward_block_length_ranges"
                )
            normalized_block_probabilities = (
                normalized_block_probabilities
                / np.sum(normalized_block_probabilities)
            )
        block_start = []
        block_regimes = []
        next_start = 0
        while next_start < n_trials:
            block_start.append(next_start)
            if regime_order == "alternating":
                regime = (int(reward_block_regime_start)+len(block_regimes)) % len(normalized_block_ranges)
            else:
                regime = int(rng.choice(
                    len(normalized_block_ranges),
                    p=normalized_block_probabilities,
                ))
            block_regimes.append(regime)
            minimum, maximum = normalized_block_ranges[regime]
            next_start += int(rng.integers(minimum, maximum + 1))
        block_start = np.asarray(block_start, dtype=int)
        reward_block_regime_index = np.asarray(block_regimes, dtype=int)
        block_index = (
            np.searchsorted(block_start, np.arange(n_trials), side="right") - 1
        )
        n_reward_blocks = len(block_start)
    elif reward_block_length_range is not None:
        minimum, maximum = map(int, reward_block_length_range)
        if minimum <= 0 or maximum < minimum:
            raise ValueError("reward_block_length_range must contain positive min <= max")
        fewest_blocks = int(np.ceil(n_trials/maximum))
        most_blocks = int(np.floor(n_trials/minimum))
        if fewest_blocks <= most_blocks:
            n_reward_blocks = int(np.clip(
                round(n_trials/((minimum+maximum)/2)),
                fewest_blocks, most_blocks,
            ))
            remaining = n_trials
            block_lengths = []
            for block in range(n_reward_blocks):
                blocks_after = n_reward_blocks-block-1
                low = max(minimum, remaining-blocks_after*maximum)
                high = min(maximum, remaining-blocks_after*minimum)
                length = remaining if blocks_after == 0 else int(rng.integers(low, high+1))
                block_lengths.append(length)
                remaining -= length
            block_lengths = np.asarray(block_lengths, dtype=int)
            block_start = np.r_[0, np.cumsum(block_lengths)[:-1]]
        else:
            # Some fixed budgets cannot be tiled exactly by complete blocks.
            # In that case only the final block is right-censored.
            block_start = [0]
            while True:
                next_start = block_start[-1]+int(rng.integers(minimum, maximum+1))
                if next_start >= n_trials:
                    break
                block_start.append(next_start)
            block_start = np.asarray(block_start, dtype=int)
        block_index = np.searchsorted(block_start, np.arange(n_trials), side="right")-1
        n_reward_blocks = len(block_start)
        reward_block_regime_index = np.zeros(n_reward_blocks, dtype=int)
    else:
        n_reward_blocks = int(n_reward_blocks)
        if n_reward_blocks <= 0:
            raise ValueError("n_reward_blocks must be positive")
        block_start = np.floor(
            np.arange(n_reward_blocks, dtype=float)*n_trials/n_reward_blocks
        ).astype(int)
        block_index = np.searchsorted(block_start, np.arange(n_trials), side="right")-1
        reward_block_regime_index = np.zeros(n_reward_blocks, dtype=int)
    block_lengths = np.diff(np.r_[block_start, n_trials])
    reward_centers_deg = sample_reward_centers(
        n_reward_blocks, min_radius_deg=reward_min_radius_deg,
        max_radius_deg=reward_max_radius_deg,
        min_shift_deg=reward_min_shift_deg, seed=seed+1,
        repeat_policy=reward_center_repeat_policy,
    )
    trial_center = reward_centers_deg[block_index]
    displacement = target_position_deg-trial_center[:, None, None, :]
    distance_deg = np.linalg.norm(displacement, axis=-1)
    reward_field = np.exp(-0.5*(distance_deg/float(reward_sigma_deg))**2)
    target_points = 1+(float(reward_point_scalar)-1)*reward_field

    if integrate_rewards:
        rewards = _integrate_task_rewards(
            states, target_points, state_dt=dt,
            reward_update_hz=reward_update_hz,
            reward_threshold_points=trial_reward_threshold,
            reward_duration_sec=reward_duration_sec,
        )
    else:
        reward_counts, _ = _reward_updates_per_state_step(
            n_intervals, dt, reward_update_hz
        )
        rewards = {
            "point_increment": np.zeros((n_trials, n_intervals)),
            "reward_event": np.zeros((n_trials, n_intervals), dtype=bool),
            "reward_event_count": np.zeros((n_trials, n_intervals), dtype=np.int16),
            "reward_event_times_sec": [np.empty(0) for _ in range(n_trials)],
            "reward_accumulator": np.zeros((n_trials, n_intervals+1)),
            "reward_updates_per_state_step": reward_counts,
            "n_reward_updates_per_trial": int(reward_counts.sum()),
        }

    return {
        "schema": "vl2-task-environment-simulation-v1",
        "target_position_normalized": target_position_normalized,
        "target_position_deg": target_position_deg,
        "target_start_angle_rad": start_angle,
        "target_order_swapped_at_start": order_swapped,
        "condition_index": condition_index,
        "condition_label": condition_label,
        "background_noise_lvl": background_noise_lvl,
        "target_visibility": target_visibility,
        "coherence": np.ones(n_trials, dtype=float),
        "trial_reward_threshold_points": trial_reward_threshold,
        "reward_centers_deg": reward_centers_deg,
        "reward_block_index": block_index,
        "reward_block_start_trial_zero_based": block_start,
        "reward_block_lengths": block_lengths,
        "reward_block_regime_index": reward_block_regime_index,
        "trial_reward_center_deg": trial_center,
        "target_reward_distance_deg": distance_deg,
        "target_reward_field": reward_field,
        "target_points_per_step": target_points,
        **rewards,
        "geometry": geometry,
        "parameters": {
            "n_reward_blocks": n_reward_blocks,
            "reward_block_length_range": (
                None if (
                    reward_block_length_range is None
                    or normalized_block_ranges is not None
                )
                else tuple(map(int, reward_block_length_range))
            ),
            "reward_block_length_ranges": (
                None if normalized_block_ranges is None
                else tuple(
                    tuple(map(int, bounds))
                    for bounds in normalized_block_ranges
                )
            ),
            "reward_block_range_probabilities": (
                None if normalized_block_probabilities is None
                else tuple(map(float, normalized_block_probabilities))
            ),
            "reward_block_regime_order": regime_order,
            "reward_block_regime_start": int(reward_block_regime_start),
            "start_radius_normalized": float(start_radius_normalized),
            "start_radius_deg": float(start_radius_normalized)*geometry["normalized_unit_deg"],
            "step_size_multiplier": float(step_size_multiplier),
            "step_noise_sigma": float(step_noise_sigma),
            "effective_step_sigma_normalized": step_sigma,
            "effective_step_sigma_deg": step_sigma*geometry["normalized_unit_deg"],
            "step_noise_cap_sigma": float(step_noise_cap_sigma),
            "boundary_mode": "reject",
            "boundary_reject_max_attempts": int(boundary_reject_max_attempts),
            "reward_min_radius_deg": float(reward_min_radius_deg),
            "reward_max_radius_deg": float(reward_max_radius_deg),
            "reward_min_shift_deg": float(reward_min_shift_deg),
            "reward_center_repeat_policy": reward_center_repeat_policy,
            "reward_sigma_deg": float(reward_sigma_deg),
            "reward_point_scalar": float(reward_point_scalar),
            "reward_threshold_points": float(reward_threshold_points),
            "reward_duration_sec": float(reward_duration_sec),
            "reward_update_hz": float(reward_update_hz),
            "closeness_radius_multiplier": float(closeness_radius_multiplier),
            "canonicalize_start_left": bool(canonicalize_start_left),
            "trial_conditions": (
                None if condition_profile is None
                else condition_profile.to_dict("records")
            ),
            "seed": int(seed),
        },
    }


def summarize_task_environment(environment):
    """Return compact checks of target and reward-center constraints."""
    positions = np.asarray(environment["target_position_normalized"])
    centers = np.asarray(environment["reward_centers_deg"])
    starts = positions[:, 0]
    start_radius = np.linalg.norm(starts, axis=-1)
    steps = np.diff(positions, axis=1)
    center_radius = np.linalg.norm(centers, axis=1)
    center_shift = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    return pd.Series({
        "n_reward_blocks": int(len(centers)),
        "reward_block_length_min_trials": int(np.min(environment["reward_block_lengths"])),
        "reward_block_length_max_trials": int(np.max(environment["reward_block_lengths"])),
        "start_radius_norm_mean": float(start_radius.mean()),
        "start_radius_norm_max_abs_error": float(np.max(np.abs(
            start_radius-environment["parameters"]["start_radius_normalized"]
        ))),
        "start_opposition_max_error": float(np.max(np.linalg.norm(
            starts[:, 0]+starts[:, 1], axis=1
        ))),
        "step_component_sd_norm": float(steps.reshape(-1).std()),
        "max_abs_position_norm": float(np.max(np.abs(positions))),
        "reward_center_radius_min_deg": float(center_radius.min()),
        "reward_center_radius_max_deg": float(center_radius.max()),
        "reward_center_shift_min_deg": (
            float(center_shift.min()) if len(center_shift) else np.nan
        ),
        "n_reward_events": int(np.asarray(
            environment.get("reward_event_count", environment["reward_event"])
        ).sum()),
    }, name="value")


def plot_task_environment(environment, state_simulation, *, trial=1):
    """Plot target dynamics, reward-center constraints, and reward timing."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    trial_index = int(trial)-1
    positions = np.asarray(environment["target_position_deg"])
    if not 0 <= trial_index < positions.shape[0]:
        raise ValueError("trial is outside the simulated range")
    centers = np.asarray(environment["reward_centers_deg"])
    center = np.asarray(environment["trial_reward_center_deg"])[trial_index]
    parameters = environment["parameters"]
    boundary = float(environment["geometry"]["boundary_deg"])
    time = np.asarray(state_simulation["time_sec"])
    colors = ("#E68613", "#3572B0")

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 9), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(centers[:, 0], centers[:, 1], "-o", color="#6A3D9A")
    for index, point in enumerate(centers, 1):
        ax.text(point[0], point[1], f" {index}", va="bottom")
    for radius, style in ((parameters["reward_min_radius_deg"], "--"),
                          (parameters["reward_max_radius_deg"], "-")):
        ax.add_patch(Circle((0, 0), radius, fill=False, ls=style, color="0.35"))
    ax.axhline(0, color="0.85", lw=.8)
    ax.axvline(0, color="0.85", lw=.8)
    ax.set(aspect="equal", xlabel="horizontal (deg)", ylabel="vertical (deg)",
           title="Reward centers and consecutive switches")

    ax = axes[0, 1]
    for target in range(2):
        ax.plot(*positions[trial_index, :, target].T, color=colors[target], lw=1,
                label=f"target {target+1}")
        ax.scatter(*positions[trial_index, 0, target], color=colors[target], s=42,
                   edgecolor="black", zorder=4)
    ax.scatter(*center, marker="+", s=120, lw=2, color="green", label="reward center")
    ax.add_patch(Circle(center, parameters["reward_sigma_deg"], fill=False,
                        ls="--", color="green", alpha=.8))
    ax.add_patch(Rectangle((-boundary, -boundary), 2*boundary, 2*boundary,
                           fill=False, ls=":", color="black"))
    ax.set(aspect="equal", xlabel="horizontal (deg)", ylabel="vertical (deg)",
           title=f"Task random walks: trial {trial}")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    steps = np.diff(np.asarray(environment["target_position_normalized"]), axis=1)
    ax.hist(steps.reshape(-1), bins=70, density=True, color="0.4", alpha=.75)
    sigma = parameters["effective_step_sigma_normalized"]
    grid = np.linspace(-3.5*sigma, 3.5*sigma, 300)
    density = np.exp(-.5*(grid/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    ax.plot(grid, density, color="#C44E52", lw=2, label="untruncated Gaussian")
    ax.axvline(-3.5*sigma, color="#C44E52", ls=":")
    ax.axvline(3.5*sigma, color="#C44E52", ls=":")
    ax.set(xlabel="one-axis step (normalized units)", ylabel="density",
           title="Movement increments")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    points = np.asarray(environment["target_points_per_step"])[trial_index]
    ax.plot(time, points[:, 0], color=colors[0], lw=1,
            label="T1 points / reward update")
    ax.plot(time, points[:, 1], color=colors[1], lw=1,
            label="T2 points / reward update")
    event_times = environment.get("reward_event_times_sec")
    if event_times is None:
        event_times = time[np.flatnonzero(
            np.asarray(environment["reward_event"])[trial_index]
        )]
    else:
        event_times = event_times[trial_index]
    for event_time in event_times:
        ax.axvline(event_time, color="green", lw=1, alpha=.7)
    has_releases = len(event_times) > 0
    ax.set(xlabel="time in trial (s)", ylabel="potential points / reward update",
           title=("Reward field along target paths; green = release"
                  if has_releases else
                  "Potential reward field along target paths (no releases simulated)"))
    ax.legend(frameon=False, fontsize=8)
    return figure, axes


def no_learning_transition_matrix(
    dt,
    acquisition_rate_per_s,
    loss_rate_per_s,
    switch_rate_per_s,
    left_probability_on_acquisition=0.5,
):
    """Return the VL2 three-state transition matrix for constant hazards.

    Loss and target switching are competing risks while tracking. Acquisition
    is a total hazard for leaving NonTracking and is split between the targets.
    Rows and columns follow ``STATE_NAMES``.
    """
    dt = float(dt)
    acquisition = float(acquisition_rate_per_s)
    loss = float(loss_rate_per_s)
    switch = float(switch_rate_per_s)
    left_on_acquisition = float(left_probability_on_acquisition)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    rates = np.asarray([acquisition, loss, switch])
    if np.any(~np.isfinite(rates)) or np.any(rates < 0):
        raise ValueError("all hazards must be finite and nonnegative")
    if not 0 <= left_on_acquisition <= 1:
        raise ValueError("left_probability_on_acquisition must lie in [0, 1]")

    tracked_total = loss + switch
    tracked_leave = 1.0-np.exp(-tracked_total*dt)
    if tracked_total > 0:
        p_loss = tracked_leave*loss/tracked_total
        p_switch = tracked_leave*switch/tracked_total
    else:
        p_loss = p_switch = 0.0
    p_tracked_stay = 1.0-tracked_leave

    p_acquire = 1.0-np.exp(-acquisition*dt)
    transition = np.asarray([
        [p_tracked_stay, p_switch, p_loss],
        [p_switch, p_tracked_stay, p_loss],
        [
            p_acquire*left_on_acquisition,
            p_acquire*(1.0-left_on_acquisition),
            1.0-p_acquire,
        ],
    ])
    if not np.allclose(transition.sum(axis=1), 1.0, atol=1e-12):
        raise RuntimeError("transition matrix rows do not sum to one")
    return transition


def _stationary_distribution(transition):
    values, vectors = np.linalg.eig(np.asarray(transition, dtype=float).T)
    index = int(np.argmin(np.abs(values-1.0)))
    stationary = np.real(vectors[:, index])
    if np.sum(stationary) < 0:
        stationary = -stationary
    stationary = np.maximum(stationary, 0.0)
    return stationary/stationary.sum()


def simulate_no_learning_baseline(
    *,
    n_trials,
    trial_duration_sec,
    dt,
    acquisition_rate_per_s,
    loss_rate_per_s,
    switch_rate_per_s,
    initial_tracking_probability=0.99,
    initial_left_probability_given_tracking=0.5,
    seed=2026,
    target_visibility=0.8,
    condition_profile=None,
):
    """Simulate independent VL2 trials with constant, value-free hazards."""
    n_trials = int(n_trials)
    trial_duration_sec = float(trial_duration_sec)
    dt = float(dt)
    if n_trials <= 0 or trial_duration_sec <= 0:
        raise ValueError("n_trials and trial_duration_sec must be positive")
    n_intervals = int(round(trial_duration_sec/dt))
    if n_intervals <= 0 or not np.isclose(n_intervals*dt, trial_duration_sec):
        raise ValueError("trial_duration_sec must be an integer multiple of dt")
    tracking = float(initial_tracking_probability)
    initial_left = float(initial_left_probability_given_tracking)
    if not 0 <= tracking <= 1 or not 0 <= initial_left <= 1:
        raise ValueError("initial probabilities must lie in [0, 1]")

    profile = _condition_profile_frame(condition_profile)
    if profile is None:
        condition_index = np.zeros(n_trials, dtype=int)
        trial_background = np.full(n_trials, np.nan)
        trial_visibility = np.full(n_trials, float(target_visibility))
        trial_acquisition = np.full(n_trials, float(acquisition_rate_per_s))
        trial_loss = np.full(n_trials, float(loss_rate_per_s))
        trial_switch = np.full(n_trials, float(switch_rate_per_s))
    else:
        condition_index = _balanced_condition_indices(
            n_trials, len(profile), np.random.default_rng(seed+7919)
        )
        selected = profile.iloc[condition_index]
        trial_background = selected["background_noise_lvl"].to_numpy(float)
        trial_visibility = selected["target_visibility"].to_numpy(float)
        trial_acquisition = selected["acquisition_rate_per_s"].to_numpy(float)
        trial_loss = selected["loss_rate_per_s"].to_numpy(float)
        trial_switch = selected["switch_rate_per_s"].to_numpy(float)
    transition_by_trial = np.stack([
        no_learning_transition_matrix(
            dt, trial_acquisition[trial], trial_loss[trial],
            trial_switch[trial], left_probability_on_acquisition=initial_left,
        )
        for trial in range(n_trials)
    ])
    transition = np.mean(transition_by_trial, axis=0)
    initial = np.asarray([
        tracking*initial_left,
        tracking*(1.0-initial_left),
        1.0-tracking,
    ])
    rng = np.random.default_rng(seed)
    states = np.empty((n_trials, n_intervals+1), dtype=np.int8)
    states[:, 0] = rng.choice(3, size=n_trials, p=initial)
    cumulative = np.cumsum(transition_by_trial, axis=2)
    for time_index in range(1, n_intervals+1):
        previous = states[:, time_index-1]
        draws = rng.random(n_trials)
        probabilities = cumulative[np.arange(n_trials), previous]
        states[:, time_index] = np.sum(
            draws[:, None] > probabilities, axis=1
        ).astype(np.int8)

    return {
        "schema": "vl2-no-learning-baseline-simulation-v1",
        "state_names": STATE_NAMES,
        "states": states,
        "time_sec": np.arange(n_intervals+1, dtype=float)*dt,
        "transition_matrix": transition,
        "transition_matrix_by_trial": transition_by_trial,
        "condition_index": condition_index,
        "background_noise_lvl": trial_background,
        "target_visibility": trial_visibility,
        "initial_state_probability": initial,
        "stationary_state_probability": _stationary_distribution(transition),
        "parameters": {
            "n_trials": n_trials,
            "trial_duration_sec": trial_duration_sec,
            "dt": dt,
            "target_visibility": float(np.mean(trial_visibility)),
            "acquisition_rate_per_s": float(np.mean(trial_acquisition)),
            "loss_rate_per_s": float(np.mean(trial_loss)),
            "switch_rate_per_s": float(np.mean(trial_switch)),
            "trial_acquisition_rate_per_s": trial_acquisition,
            "trial_loss_rate_per_s": trial_loss,
            "trial_switch_rate_per_s": trial_switch,
            "condition_profile": (
                None if profile is None else profile.to_dict("records")
            ),
            "initial_tracking_probability": tracking,
            "initial_left_probability_given_tracking": initial_left,
            "seed": int(seed),
        },
    }


def summarize_no_learning_baseline(simulation):
    """Summarize occupancy, transition probabilities, and recovered hazards."""
    states = np.asarray(simulation["states"], dtype=int)
    dt = float(simulation["parameters"]["dt"])
    origins = states[:, :-1].ravel()
    destinations = states[:, 1:].ravel()
    counts = np.zeros((3, 3), dtype=np.int64)
    np.add.at(counts, (origins, destinations), 1)
    row_total = counts.sum(axis=1)
    observed_transition = np.divide(
        counts, row_total[:, None],
        out=np.zeros_like(counts, dtype=float),
        where=row_total[:, None] > 0,
    )

    p_stay_tracking = (
        counts[TLEFT, TLEFT]+counts[TRIGHT, TRIGHT]
    )/(row_total[TLEFT]+row_total[TRIGHT])
    tracked_total_rate = -np.log(max(p_stay_tracking, np.finfo(float).tiny))/dt
    n_loss = counts[TLEFT, NONTRACKING]+counts[TRIGHT, NONTRACKING]
    n_switch = counts[TLEFT, TRIGHT]+counts[TRIGHT, TLEFT]
    n_tracked_events = n_loss+n_switch
    if n_tracked_events:
        recovered_loss = tracked_total_rate*n_loss/n_tracked_events
        recovered_switch = tracked_total_rate*n_switch/n_tracked_events
    else:
        recovered_loss = recovered_switch = 0.0
    recovered_acquisition = -np.log(max(
        observed_transition[NONTRACKING, NONTRACKING],
        np.finfo(float).tiny,
    ))/dt

    expected = np.asarray(simulation["stationary_state_probability"])
    observed = np.bincount(origins, minlength=3)/len(origins)
    occupancy = pd.DataFrame({
        "state": STATE_NAMES,
        "expected_stationary": expected,
        "simulated": observed,
    })
    parameters = simulation["parameters"]
    rates = pd.DataFrame({
        "transition_family": ("acquisition", "loss", "switch"),
        "generating_rate_per_s": (
            parameters["acquisition_rate_per_s"],
            parameters["loss_rate_per_s"],
            parameters["switch_rate_per_s"],
        ),
        "recovered_rate_per_s": (
            recovered_acquisition, recovered_loss, recovered_switch,
        ),
    })
    transition_table = pd.DataFrame(
        observed_transition, index=STATE_NAMES, columns=STATE_NAMES
    )
    transition_table.index.name = "from_state"
    return {
        "occupancy": occupancy,
        "rates": rates,
        "transition_counts": counts,
        "transition_matrix_observed": transition_table,
        "n_transitions": int(len(origins)),
    }


def plot_no_learning_baseline(simulation, summary=None, *, trial=1, seconds=10):
    """Plot transition probabilities, validation summaries, and one trial."""
    import matplotlib.pyplot as plt

    if summary is None:
        summary = summarize_no_learning_baseline(simulation)
    transition = np.asarray(simulation["transition_matrix"])
    occupancy = summary["occupancy"]
    rates = summary["rates"]
    trial_index = int(trial)-1
    if not 0 <= trial_index < simulation["states"].shape[0]:
        raise ValueError("trial is outside the simulated range")

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    image = axes[0, 0].imshow(transition, cmap="Blues", vmin=0, vmax=1)
    for row in range(3):
        for column in range(3):
            axes[0, 0].text(
                column, row, f"{transition[row, column]:.3f}",
                ha="center", va="center",
                color="white" if transition[row, column] > .55 else "black",
            )
    axes[0, 0].set(
        xticks=range(3), yticks=range(3),
        xticklabels=STATE_NAMES, yticklabels=STATE_NAMES,
        xlabel="next state", ylabel="current state",
        title="Per-step transition matrix",
    )
    figure.colorbar(image, ax=axes[0, 0], shrink=.8)

    x = np.arange(3)
    width = .36
    axes[0, 1].bar(
        x-width/2, occupancy["expected_stationary"], width,
        label="expected stationary",
    )
    axes[0, 1].bar(
        x+width/2, occupancy["simulated"], width,
        label="simulated",
    )
    axes[0, 1].set(
        xticks=x, xticklabels=occupancy["state"], ylim=(0, 1),
        ylabel="state probability", title="State occupancy",
    )
    axes[0, 1].legend(frameon=False)

    axes[1, 0].bar(
        x-width/2, rates["generating_rate_per_s"], width,
        label="generating",
    )
    axes[1, 0].bar(
        x+width/2, rates["recovered_rate_per_s"], width,
        label="recovered",
    )
    axes[1, 0].set(
        xticks=x, xticklabels=rates["transition_family"],
        ylabel="hazard (s$^{-1}$)", title="Rate recovery",
    )
    axes[1, 0].legend(frameon=False)

    time = np.asarray(simulation["time_sec"])
    keep = time <= float(seconds)
    axes[1, 1].step(
        time[keep], simulation["states"][trial_index, keep], where="post",
        color="#4C72B0", lw=1.4,
    )
    axes[1, 1].set(
        yticks=range(3), yticklabels=STATE_NAMES,
        xlabel="time in trial (s)", title=f"Example latent trajectory: trial {trial}",
    )
    axes[1, 1].grid(axis="x", alpha=.2)
    return figure, axes


def simulate_task_schedule(
    *, n_trials, trial_duration_sec, dt, seed=2027,
    environment_kwargs=None,
):
    """Generate exogenous target paths and reward fields without behavior.

    This is the common task schedule consumed by closed-loop agents.  The
    temporary all-NonTracking state array is only an implementation device;
    state-dependent point accumulation is replaced by the agent simulator.
    """
    n_trials = int(n_trials)
    trial_duration_sec = float(trial_duration_sec)
    dt = float(dt)
    n_intervals = int(round(trial_duration_sec/dt))
    if n_trials <= 0 or n_intervals <= 0 or not np.isclose(
        n_intervals*dt, trial_duration_sec
    ):
        raise ValueError("trial duration must be a positive integer multiple of dt")
    dummy = {
        "states": np.full((n_trials, n_intervals+1), NONTRACKING, dtype=np.int8),
        "parameters": {"dt": dt},
    }
    kwargs = {} if environment_kwargs is None else dict(environment_kwargs)
    kwargs.pop("seed", None)
    kwargs["integrate_rewards"] = False
    schedule = simulate_task_environment(dummy, seed=seed, **kwargs)
    schedule["schema"] = "vl2-task-schedule-v1"
    schedule["parameters"]["trial_duration_sec"] = trial_duration_sec
    schedule["parameters"]["dt"] = dt
    return schedule


def simulate_no_learning_closed_loop(
    *, n_trials, trial_duration_sec, dt,
    acquisition_rate_per_s, loss_rate_per_s, switch_rate_per_s,
    initial_tracking_probability=0.99,
    initial_left_probability_given_tracking=0.5,
    target_visibility=0.8, seed=2026, environment_seed=2027,
    environment_kwargs=None, reward_update_hz=None,
    reward_sensory_sd_deg=0.0, reward_sigma_motor_deg=0.0,
    reward_tracking_error_correlation_sec=0.1,
    reward_error_seed=None,
    condition_profile=None,
):
    """Simulate the no-learning VL2 agent with reward advanced step by step.

    The environment is exogenous, but latent state, earned points, reward
    releases, and the shared point accumulator are advanced in temporal order.
    Reward does not feed back onto behavior for this control agent; later
    learners can use this same loop and update a belief after each outcome.
    """
    n_trials = int(n_trials)
    trial_duration_sec = float(trial_duration_sec)
    dt = float(dt)
    n_intervals = int(round(trial_duration_sec/dt))
    schedule = simulate_task_schedule(
        n_trials=n_trials, trial_duration_sec=trial_duration_sec, dt=dt,
        seed=environment_seed,
        environment_kwargs=_environment_kwargs_with_conditions(
            environment_kwargs, condition_profile
        ),
    )
    trial_parameters = _trial_condition_parameters(
        schedule, condition_profile, {
            "acquisition_rate_per_s": acquisition_rate_per_s,
            "loss_rate_per_s": loss_rate_per_s,
            "switch_rate_per_s": switch_rate_per_s,
            "sensory_sd_typical_speed_deg": reward_sensory_sd_deg,
            "beta_velocity": 0.0,
            "sigma_motor_deg": reward_sigma_motor_deg,
        }
    )
    transition_by_trial = np.stack([
        no_learning_transition_matrix(
            dt, trial_parameters["acquisition_rate_per_s"][trial],
            trial_parameters["loss_rate_per_s"][trial],
            trial_parameters["switch_rate_per_s"][trial],
            left_probability_on_acquisition=(
                initial_left_probability_given_tracking
            ),
        )
        for trial in range(n_trials)
    ])
    transition = np.mean(transition_by_trial, axis=0)
    tracking = float(initial_tracking_probability)
    left = float(initial_left_probability_given_tracking)
    if not 0 <= tracking <= 1 or not 0 <= left <= 1:
        raise ValueError("initial probabilities must lie in [0, 1]")
    initial = np.asarray([tracking*left, tracking*(1-left), 1-tracking])
    cumulative = np.cumsum(transition_by_trial, axis=2)
    rng = np.random.default_rng(seed)
    states = np.empty((n_trials, n_intervals+1), dtype=np.int8)
    if reward_update_hz is None:
        reward_update_hz = float(schedule["parameters"]["reward_update_hz"])

    for trial in range(n_trials):
        states[trial, 0] = rng.choice(3, p=initial)
        for step in range(n_intervals):
            current = int(states[trial, step])
            draw = rng.random()
            states[trial, step+1] = min(
                int(np.searchsorted(
                    cumulative[trial, current], draw, side="right"
                )), 2
            )

    if reward_error_seed is None:
        reward_error_seed = int(seed)+2
    closeness_radius_deg = (
        float(schedule["geometry"]["target_radius_deg"])
        * float(schedule["parameters"].get("closeness_radius_multiplier", 2.5))
    )
    reward_emission = _simulate_reward_evaluation_error(
        states,
        schedule["target_position_deg"],
        schedule["trial_reward_center_deg"],
        reward_sigma_deg=schedule["parameters"]["reward_sigma_deg"],
        reward_point_scalar=schedule["parameters"]["reward_point_scalar"],
        closeness_radius_deg=closeness_radius_deg,
        sensory_sd_deg=trial_parameters["sensory_sd_typical_speed_deg"],
        sigma_motor_deg=trial_parameters["sigma_motor_deg"],
        dt=dt,
        correlation_time_sec=reward_tracking_error_correlation_sec,
        seed=reward_error_seed,
    )
    rewards = _integrate_task_rewards(
        states, schedule["target_points_per_step"], state_dt=dt,
        reward_update_hz=reward_update_hz,
        reward_threshold_points=schedule["trial_reward_threshold_points"],
        reward_duration_sec=schedule["parameters"]["reward_duration_sec"],
        earned_points_per_step=(
            reward_emission["earned_points_per_reward_update"]
        ),
    )

    state_simulation = {
        "schema": "vl2-no-learning-closed-loop-states-v1",
        "state_names": STATE_NAMES,
        "states": states,
        "time_sec": np.arange(n_intervals+1, dtype=float)*dt,
        "transition_matrix": transition,
        "transition_matrix_by_trial": transition_by_trial,
        "initial_state_probability": initial,
        "stationary_state_probability": _stationary_distribution(transition),
        "parameters": {
            "n_trials": n_trials,
            "trial_duration_sec": trial_duration_sec,
            "dt": dt,
            "target_visibility": (
                float(np.nanmean(schedule["target_visibility"]))
                if condition_profile is not None else float(target_visibility)
            ),
            "acquisition_rate_per_s": float(np.mean(
                trial_parameters["acquisition_rate_per_s"]
            )),
            "loss_rate_per_s": float(np.mean(
                trial_parameters["loss_rate_per_s"]
            )),
            "switch_rate_per_s": float(np.mean(
                trial_parameters["switch_rate_per_s"]
            )),
            "trial_acquisition_rate_per_s": trial_parameters[
                "acquisition_rate_per_s"
            ],
            "trial_loss_rate_per_s": trial_parameters["loss_rate_per_s"],
            "trial_switch_rate_per_s": trial_parameters["switch_rate_per_s"],
            "trial_sensory_sd_typical_speed_deg": trial_parameters[
                "sensory_sd_typical_speed_deg"
            ],
            "trial_beta_velocity": trial_parameters["beta_velocity"],
            "condition_profile": (
                None if condition_profile is None
                else _condition_profile_frame(condition_profile).to_dict(
                    "records"
                )
            ),
            "initial_tracking_probability": tracking,
            "initial_left_probability_given_tracking": left,
            "reward_sensory_sd_deg": trial_parameters[
                "sensory_sd_typical_speed_deg"
            ],
            "reward_sigma_motor_deg": trial_parameters["sigma_motor_deg"],
            "reward_tracking_error_correlation_sec": float(
                reward_tracking_error_correlation_sec
            ),
            "seed": int(seed),
        },
    }
    schedule.update(rewards)
    schedule["reward_emission"] = reward_emission
    schedule["parameters"]["reward_update_hz"] = float(reward_update_hz)
    schedule["parameters"]["reward_sensory_sd_deg"] = trial_parameters[
        "sensory_sd_typical_speed_deg"
    ]
    schedule["parameters"]["reward_sigma_motor_deg"] = trial_parameters[
        "sigma_motor_deg"
    ]
    schedule["parameters"]["reward_tracking_error_correlation_sec"] = float(
        reward_tracking_error_correlation_sec
    )
    schedule["schema"] = "vl2-no-learning-closed-loop-environment-v1"
    return {
        "schema": "vl2-no-learning-closed-loop-v1",
        "agent": "no_learning",
        "state_simulation": state_simulation,
        "environment": schedule,
    }


def _normalize_log_belief(log_weights):
    normalizer = float(logsumexp(log_weights))
    if not np.isfinite(normalizer):
        raise FloatingPointError("reward-center belief became degenerate")
    belief = np.exp(log_weights-normalizer)
    belief /= np.sum(belief)
    return belief


def _draw_competing_transition(rng, origin, rate_a, state_a, rate_b, state_b, dt):
    total = max(float(rate_a)+float(rate_b), 0.0)
    # Always consume both uniforms. This keeps common-random-number streams
    # aligned when simulations differ only in their value-effect strength.
    event_draw, destination_draw = rng.random(2)
    if total <= 0 or event_draw < np.exp(-total*float(dt)):
        return int(origin)
    return int(state_a if destination_draw < float(rate_a)/total else state_b)


def _sm3_target_beliefs(
    targets, dt, sensory_sd_typical_speed_deg, beta_velocity,
    initial_sensory_sd_deg=1e-3,
):
    """Run the SM3 sensory filter over both simulated target trajectories.

    ``sensory_sd_typical_speed_deg`` is the raw single-observation SD at the
    median nonzero target speed.  It is converted back to SM3's zero-speed
    intercept before filtering.  The returned SD is instead the posterior
    target-location uncertainty after combining the observation with the
    motion prior; this is the uncertainty appropriate for spatial learning.
    """
    targets = np.asarray(targets, dtype=float)
    if targets.ndim != 4 or targets.shape[2:] != (2, 2):
        raise ValueError(
            "targets must have shape (trial, time, target, coordinate)"
        )
    dt = float(dt)
    n_trials = targets.shape[0]
    typical_sd = np.asarray(sensory_sd_typical_speed_deg, dtype=float)
    beta_velocity = np.asarray(beta_velocity, dtype=float)
    if typical_sd.ndim == 0:
        typical_sd = np.full(n_trials, float(typical_sd))
    if beta_velocity.ndim == 0:
        beta_velocity = np.full(n_trials, float(beta_velocity))
    initial_sd = float(initial_sensory_sd_deg)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if typical_sd.shape != (n_trials,) or np.any(
        ~np.isfinite(typical_sd) | (typical_sd <= 0)
    ):
        raise ValueError(
            "sensory_sd_typical_speed_deg must be positive and finite"
        )
    if beta_velocity.shape != (n_trials,) or np.any(
        ~np.isfinite(beta_velocity) | (beta_velocity < 0)
    ):
        raise ValueError("beta_velocity must be finite and nonnegative")
    if not np.isfinite(initial_sd) or initial_sd <= 0:
        raise ValueError(
            "initial_sensory_sd_deg must be positive and finite"
        )

    displacement = np.diff(targets, axis=1)
    finite_displacement = np.all(np.isfinite(displacement), axis=-1)
    speed = np.linalg.norm(displacement, axis=-1)/dt
    positive_speed = speed[finite_displacement & (speed > 0)]
    speed_scale = (
        float(np.median(positive_speed)) if positive_speed.size else 1.0
    )
    increments = np.sum(displacement*displacement, axis=-1)/2.0
    finite_increments = increments[finite_displacement]
    process_q = max(
        float(np.median(finite_increments))
        if finite_increments.size else 1e-6,
        1e-8,
    )
    speed_normalized = np.zeros(targets.shape[:3], dtype=float)
    speed_normalized[:, 1:] = np.nan_to_num(
        speed/speed_scale, nan=0.0, posinf=0.0, neginf=0.0
    )

    # SM3 parameterizes the observation SD at zero speed.  The notebook's
    # empirical reference is reported at normalized speed == 1.
    zero_speed_sd = typical_sd*np.exp(-0.5*beta_velocity)
    base_variance = zero_speed_sd**2
    posterior_mean = np.full_like(targets, np.nan)
    posterior_variance = np.full(targets.shape[:3], np.nan, dtype=float)
    observation_variance = np.full_like(posterior_variance, np.nan)
    gain = np.full_like(posterior_variance, np.nan)

    for trial in range(targets.shape[0]):
        for target_index in range(2):
            trajectory = targets[trial, :, target_index]
            valid = np.all(np.isfinite(trajectory), axis=1)
            indices = np.flatnonzero(valid)
            if not indices.size:
                continue
            start, stop = int(indices[0]), int(indices[-1])+1
            mean = trajectory[start].copy()
            variance = initial_sd**2
            posterior_mean[trial, start, target_index] = mean
            posterior_variance[trial, start, target_index] = variance
            observation_variance[trial, start, target_index] = base_variance[trial]
            gain[trial, start, target_index] = 1.0
            for time in range(start+1, stop):
                prior_variance = variance+process_q
                if valid[time]:
                    observation = base_variance[trial]*np.exp(np.clip(
                        beta_velocity[trial]*max(
                            float(speed_normalized[
                                trial, time, target_index
                            ]),
                            0.0,
                        ),
                        0.0, 30.0,
                    ))
                    current_gain = prior_variance/(prior_variance+observation)
                    mean = (
                        (1.0-current_gain)*mean
                        + current_gain*trajectory[time]
                    )
                    variance = (1.0-current_gain)*prior_variance
                    observation_variance[trial, time, target_index] = observation
                    gain[trial, time, target_index] = current_gain
                else:
                    variance = prior_variance
                    gain[trial, time, target_index] = 0.0
                posterior_mean[trial, time, target_index] = mean
                posterior_variance[trial, time, target_index] = variance

    return {
        "posterior_mean_deg": posterior_mean,
        "posterior_sd_deg": np.sqrt(np.maximum(posterior_variance, 0.0)),
        "observation_sd_deg": np.sqrt(np.maximum(
            observation_variance, 0.0
        )),
        "kalman_gain": gain,
        "speed_normalized": speed_normalized,
        "speed_scale_deg_per_s": speed_scale,
        "process_q_deg2_per_step": process_q,
        "sensory_sd_zero_speed_deg": zero_speed_sd,
        "sensory_sd_typical_speed_deg": typical_sd,
        "beta_velocity": beta_velocity,
        "initial_sensory_sd_deg": initial_sd,
    }


def _expected_gaussian_reward_kernel(
    locations, posterior_mean, posterior_sd_deg, reward_sigma_deg,
):
    """Average the physical reward field over an isotropic 2-D posterior.

    If ``X ~ N(posterior_mean, posterior_sd_deg**2 I)`` and the known task
    field is ``exp(-||X-c||^2 / (2*reward_sigma_deg**2))``, this returns its
    expectation for every candidate location ``c``.  In two dimensions the
    convolution both broadens the field and reduces its peak by
    ``reward_variance / total_variance``.  A zero posterior SD therefore
    recovers the original task field exactly.
    """
    locations = np.asarray(locations, dtype=float)
    posterior_mean = np.asarray(posterior_mean, dtype=float)
    sensory_variance = max(float(posterior_sd_deg), 0.0)**2
    reward_variance = float(reward_sigma_deg)**2
    if not np.isfinite(reward_variance) or reward_variance <= 0:
        raise ValueError("reward_sigma_deg must be positive and finite")
    total_variance = reward_variance+sensory_variance
    attenuation = reward_variance/total_variance
    squared_distance = np.sum(
        (locations-posterior_mean)**2, axis=-1
    )
    return attenuation*np.exp(-0.5*squared_distance/total_variance)


def _normalized_gaussian_location_kernel(locations, centers, widths):
    """Return probability mass over grid locations for each sensory target.

    ``widths`` describe uncertainty about target location, rather than the
    width of a physical reward field.  Each target column therefore sums to
    one: broader uncertainty redistributes a fixed amount of probability
    mass instead of increasing the total target value merely by covering
    more grid cells.
    """
    locations = np.asarray(locations, dtype=float)
    centers = np.asarray(centers, dtype=float)
    widths = np.atleast_1d(np.asarray(widths, dtype=float))
    if centers.ndim == 1:
        centers = centers[None, :]
    if centers.ndim != 2 or centers.shape[1] != locations.shape[1]:
        raise ValueError("centers must contain one row per target location")
    if widths.size == 1:
        widths = np.full(len(centers), float(widths[0]))
    if widths.shape != (len(centers),):
        raise ValueError("widths must be scalar or one value per target")
    if np.any(~np.isfinite(widths)) or np.any(widths <= 0):
        raise ValueError("all target-location widths must be positive")
    log_weight = -0.5*np.sum(
        (locations[:, None, :]-centers[None, :, :])**2, axis=2
    )/(widths[None, :]**2)
    log_weight -= np.max(log_weight, axis=0, keepdims=True)
    weight = np.exp(np.clip(log_weight, -745.0, 0.0))
    total = np.sum(weight, axis=0, keepdims=True)
    if np.any(~np.isfinite(total)) or np.any(total <= 0):
        raise FloatingPointError("could not normalize target-location kernel")
    return weight/total


def convert_peak_kernel_value_scale(
    peak_kernel_scale, *, grid_half_range_deg, grid_shape,
    reference_sensory_sd_deg,
):
    """Convert an old peak-normalized value scale to probability kernels.

    The conversion preserves the approximate directional-evidence magnitude
    for a centered target with the declared reference sensory SD.  It is a
    single global calibration; it must not be recomputed separately for each
    coherence condition, because that would remove genuine sensory
    attenuation.
    """
    scale = float(peak_kernel_scale)
    half_range = float(grid_half_range_deg)
    grid_n = int(grid_shape)
    width = float(reference_sensory_sd_deg)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("peak_kernel_scale must be positive")
    if not np.isfinite(half_range) or half_range <= 0 or grid_n < 2:
        raise ValueError("grid geometry must be positive")
    if not np.isfinite(width) or width <= 0:
        raise ValueError("reference_sensory_sd_deg must be positive")
    axis = np.linspace(-half_range, half_range, grid_n)
    grid_x, grid_y = np.meshgrid(axis, axis)
    squared_distance = grid_x*grid_x+grid_y*grid_y
    peak_kernel_mass = float(np.sum(np.exp(
        -0.5*squared_distance/(width*width)
    )))
    return scale/peak_kernel_mass


def _associative_update_settings(
    mode, reference_area_deg2, maximum_rate_per_s, initial_rate_per_s,
):
    """Validate explicit opt-in rate-field semantics without altering legacy."""
    options = vlrate.settings(dict(
        associative_update=mode,
        associative_reference_area_deg2=reference_area_deg2,
        associative_max_rate_per_s=maximum_rate_per_s,
    ))
    mode = options["update"]
    reference_area_deg2 = options["reference_area_deg2"]
    maximum_rate_per_s = options["max_rate_per_s"]
    if mode != "legacy" and not 0 < float(initial_rate_per_s) < maximum_rate_per_s:
        raise ValueError("initial reward rate must be positive and no larger than its cap")
    return mode, reference_area_deg2, maximum_rate_per_s


def simulate_ideal_learner_closed_loop(
    *, n_trials, trial_duration_sec, dt,
    acquisition_rate_per_s, loss_rate_per_s, switch_rate_per_s,
    beta_acquisition_value=0.043, beta_loss_value=0.057,
    beta_switch_value=0.043,
    value_mean=0.131, value_sd=0.226,
    value_difference_scale=None,
    clip_value_difference=True,
    initial_tracking_probability=0.99,
    initial_left_probability_given_tracking=0.5,
    sensorimotor_latency_sec=0.2,
    prior_sd_deg=12.0, prior_type="gaussian", belief_grid_shape=41,
    threshold_sd_points=40.0, reset_belief_at_reward_switch=True,
    target_visibility=0.8, seed=2036, environment_seed=2027,
    environment_kwargs=None, reward_update_hz=None,
    reward_sensory_sd_deg=0.0, reward_sigma_motor_deg=0.0,
    reward_tracking_error_correlation_sec=0.1,
    reward_error_seed=None,
    _learner_mode="ideal",
    rw_positive_learning_rate=0.5,
    rw_negative_learning_rate=0.1,
    rw_eligibility_time_constant_sec=0.9,
    rw_refractory_period_sec=0.25,
    rw_initial_reward_rate_per_s=0.5,
    associative_update="legacy",
    associative_reference_area_deg2=1.0,
    associative_max_rate_per_s=30.0,
    rw_sensory_sd_deg=None,
    rw_sensory_sd_typical_speed_deg=None,
    rw_sensory_beta_velocity=0.0,
    rw_initial_sensory_sd_deg=1e-3,
    ph_associability_rate=None,
    ph_initial_associability=1.0,
    ph_outcome_interval_sec=1.0,
    dual_timescale_fast_learning_rate=None,
    dual_timescale_slow_learning_rate=None,
    dual_timescale_fast_weight=0.5,
    change_point_block_length_range=None,
    change_point_min_shift_deg=None,
    change_point_timing_sd_trials=0.0,
    change_point_shift_sigma_deg=0.0,
    store_reward_event_snapshots=False,
    condition_profile=None,
):
    """Simulate the task-informed ideal reward learner in the VL2 loop.

    The observer knows the Gaussian reward field, threshold/accumulator rule,
    gaze-to-target closeness rule, and reward sampling rate. It updates a
    spatial reward-center posterior from both reward releases and omissions.
    The Bayesian change-point variant uses the causal SM3 target-position
    posterior and analytically averages the known Gaussian reward mapping over
    that uncertainty for both reward evidence and target-value readout.
    Value redistributes a fixed acquisition hazard between the two targets,
    redistributes the two counterfactual loss hazards around their common
    baseline, and changes switching through relative target value.
    By default the broad prior is reinstated at each known reward-switch block.
    Use :func:`simulate_bayesian_change_point_closed_loop` when switch trials
    should instead be inferred from the known task hazard and reward evidence.

    Associative wrappers can explicitly select ``associative_update``:
    ``legacy`` preserves old artifacts, ``rate_local`` stores per-location
    rates with a local omission residual, and ``rate_shared`` uses the single
    current sensory-cue reward hazard for its residual. Both rate modes use
    equal-area midpoint cells, density-scaled eligibility, density-valued
    target readout, and the same predictable current-cue hazard for PH
    surprise. A nontracking sample has zero current-cue hazard; local residual
    learning can nevertheless persist through a decaying eligibility trace.
    Reward deadtime excludes both omission learning and trace accumulation.
    """
    n_trials = int(n_trials)
    trial_duration_sec = float(trial_duration_sec)
    dt = float(dt)
    n_intervals = int(round(trial_duration_sec/dt))
    schedule = simulate_task_schedule(
        n_trials=n_trials, trial_duration_sec=trial_duration_sec, dt=dt,
        seed=environment_seed,
        environment_kwargs=_environment_kwargs_with_conditions(
            environment_kwargs, condition_profile
        ),
    )
    if reward_update_hz is None:
        reward_update_hz = float(schedule["parameters"]["reward_update_hz"])
    reward_counts, reward_update_times = _reward_updates_per_state_step(
        n_intervals, dt, reward_update_hz
    )
    geometry = schedule["geometry"]
    grid_n = int(belief_grid_shape)
    if grid_n < 5:
        raise ValueError("belief_grid_shape must be at least 5")
    half_range = float(geometry["normalized_unit_deg"])
    axis = vlrate.grid_axis(
        grid_n, half_range,
        str(associative_update).strip().lower()
        if str(_learner_mode).strip().lower() == "model-free-rw" else "legacy",
    )
    minimum_grid_width = 0.5*float(np.median(np.diff(axis)))
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    prior, prior_type = _spatial_prior(
        grid, prior_type=prior_type, prior_sd_deg=prior_sd_deg
    )
    log_prior = np.log(np.clip(prior, 1e-300, None))
    threshold_sd_points = float(threshold_sd_points)
    if threshold_sd_points <= 0:
        raise ValueError("threshold_sd_points must be positive")
    value_sd = float(value_sd)
    if value_sd <= 0:
        raise ValueError("value_sd must be positive")
    if value_difference_scale is not None:
        value_difference_scale = float(value_difference_scale)
        if (
            not np.isfinite(value_difference_scale)
            or value_difference_scale <= 0
        ):
            raise ValueError(
                "value_difference_scale must be positive and finite"
            )
    learner_mode = str(_learner_mode).strip().lower()
    if learner_mode not in {
        "ideal", "model-free-rw", "bayesian-change-point"
    }:
        raise ValueError(
            "_learner_mode must be 'ideal', 'model-free-rw', or "
            "'bayesian-change-point'"
        )
    task_informed = learner_mode in {"ideal", "bayesian-change-point"}
    rw_positive_learning_rate = float(rw_positive_learning_rate)
    rw_negative_learning_rate = float(rw_negative_learning_rate)
    rw_eligibility_time_constant_sec = float(
        rw_eligibility_time_constant_sec
    )
    rw_refractory_period_sec = float(rw_refractory_period_sec)
    rw_initial_reward_rate_per_s = float(rw_initial_reward_rate_per_s)
    if learner_mode != "model-free-rw":
        # These conventions belong only to associative fields. Task-informed
        # observers keep their original likelihood, grid, and truthful metadata
        # even when a mixed-family call supplies global associative options.
        associative_update = "legacy"
        associative_reference_area_deg2 = 1.0
        associative_max_rate_per_s = 30.0
    (
        associative_update, associative_reference_area_deg2,
        associative_max_rate_per_s,
    ) = _associative_update_settings(
        associative_update, associative_reference_area_deg2,
        associative_max_rate_per_s, rw_initial_reward_rate_per_s,
    )
    rate_field = associative_update != "legacy"
    cell_area_deg2 = float(np.median(np.diff(axis)))**2
    eligibility_kernel_scale = (
        associative_reference_area_deg2/cell_area_deg2 if rate_field else 1.0
    )
    pearce_hall = ph_associability_rate is not None
    ph_associability_rate = (
        0.0 if ph_associability_rate is None
        else float(ph_associability_rate)
    )
    ph_initial_associability = float(ph_initial_associability)
    ph_outcome_interval_sec = float(ph_outcome_interval_sec)
    if not 0 <= rw_positive_learning_rate <= 1:
        raise ValueError("rw_positive_learning_rate must be in [0, 1]")
    if not 0 <= rw_negative_learning_rate <= 1:
        raise ValueError("rw_negative_learning_rate must be in [0, 1]")
    if rw_eligibility_time_constant_sec <= 0:
        raise ValueError("rw_eligibility_time_constant_sec must be positive")
    if rw_refractory_period_sec < 0:
        raise ValueError("rw_refractory_period_sec must be nonnegative")
    if rw_initial_reward_rate_per_s <= 0:
        raise ValueError("rw_initial_reward_rate_per_s must be positive")
    if not 0 <= ph_associability_rate <= 1:
        raise ValueError("ph_associability_rate must be in [0, 1]")
    if not 0 <= ph_initial_associability <= 1:
        raise ValueError("ph_initial_associability must be in [0, 1]")
    if ph_outcome_interval_sec <= 0:
        raise ValueError("ph_outcome_interval_sec must be positive")
    dual_timescale = (
        dual_timescale_fast_learning_rate is not None
        or dual_timescale_slow_learning_rate is not None
    )
    if dual_timescale:
        if (
            dual_timescale_fast_learning_rate is None
            or dual_timescale_slow_learning_rate is None
        ):
            raise ValueError(
                "both dual-timescale learning rates must be provided"
            )
        dual_fast_alpha = float(dual_timescale_fast_learning_rate)
        dual_slow_alpha = float(dual_timescale_slow_learning_rate)
        dual_fast_weight = float(dual_timescale_fast_weight)
        if not 0.0 <= dual_slow_alpha <= dual_fast_alpha <= 1.0:
            raise ValueError(
                "dual-timescale rates must satisfy "
                "0 <= slow <= fast <= 1"
            )
        if not 0.0 <= dual_fast_weight <= 1.0:
            raise ValueError("dual_timescale_fast_weight must lie in [0, 1]")
        if learner_mode != "model-free-rw":
            raise ValueError(
                "dual-timescale learning is available only for the "
                "model-free prediction-error learner"
            )
        if pearce_hall:
            raise ValueError(
                "dual-timescale and Pearce-Hall learning cannot be combined"
            )
    else:
        dual_fast_alpha = dual_slow_alpha = None
        dual_fast_weight = None

    targets = np.asarray(schedule["target_position_deg"], dtype=float)
    centers = np.asarray(schedule["trial_reward_center_deg"], dtype=float)
    block_index = np.asarray(schedule["reward_block_index"], dtype=int)
    reward_sigma = float(schedule["parameters"]["reward_sigma_deg"])
    point_scalar = float(schedule["parameters"]["reward_point_scalar"])
    trial_threshold = np.asarray(
        schedule["trial_reward_threshold_points"], dtype=float
    )
    reward_duration = float(schedule["parameters"]["reward_duration_sec"])
    closeness_radius = (
        float(geometry["target_radius_deg"])
        * float(schedule["parameters"].get("closeness_radius_multiplier", 2.5))
    )
    if rw_sensory_sd_typical_speed_deg is None:
        # Backward-compatible alias: historical simulations called the raw
        # typical-speed observation SD ``rw_sensory_sd_deg``.  It is no
        # longer used directly as the belief-update width.
        rw_sensory_sd_typical_speed_deg = (
            reward_sensory_sd_deg
            if rw_sensory_sd_deg is None else rw_sensory_sd_deg
        )
    rw_sensory_sd_typical_speed_deg = float(
        rw_sensory_sd_typical_speed_deg
    )
    if (
        not np.isfinite(rw_sensory_sd_typical_speed_deg)
        or rw_sensory_sd_typical_speed_deg <= 0
    ):
        raise ValueError(
            "rw_sensory_sd_typical_speed_deg must be positive and finite"
        )
    rw_sensory_beta_velocity = float(rw_sensory_beta_velocity)
    rw_initial_sensory_sd_deg = float(rw_initial_sensory_sd_deg)
    trial_parameters = _trial_condition_parameters(
        schedule, condition_profile, {
            "acquisition_rate_per_s": acquisition_rate_per_s,
            "loss_rate_per_s": loss_rate_per_s,
            "switch_rate_per_s": switch_rate_per_s,
            "sensory_sd_typical_speed_deg": (
                rw_sensory_sd_typical_speed_deg
            ),
            "beta_velocity": rw_sensory_beta_velocity,
            "sigma_motor_deg": reward_sigma_motor_deg,
            "reward_sensory_sd_deg": reward_sensory_sd_deg,
        },
    )
    profile_frame = _condition_profile_frame(condition_profile)
    if (
        profile_frame is not None
        and "reward_sensory_sd_deg" not in profile_frame.columns
    ):
        trial_parameters["reward_sensory_sd_deg"] = trial_parameters[
            "sensory_sd_typical_speed_deg"
        ].copy()
    # Model-free associative learners and the Bayesian change-point observer
    # both receive the same causal SM3 sensory front end.  The latter retains
    # its task knowledge: sensory uncertainty is integrated through the known
    # physical reward map rather than replacing that map.
    uses_sm3_sensory_frontend = learner_mode in {
        "model-free-rw", "bayesian-change-point"
    }
    sensory_beliefs = (
        _sm3_target_beliefs(
            targets, dt,
            trial_parameters["sensory_sd_typical_speed_deg"],
            trial_parameters["beta_velocity"],
            rw_initial_sensory_sd_deg,
        )
        if uses_sm3_sensory_frontend else None
    )
    perceived_targets = (
        sensory_beliefs["posterior_mean_deg"]
        if sensory_beliefs is not None else targets
    )
    posterior_sensory_sd = (
        sensory_beliefs["posterior_sd_deg"]
        if sensory_beliefs is not None else None
    )
    tracking = float(initial_tracking_probability)
    left = float(initial_left_probability_given_tracking)
    initial_probability = np.asarray([
        tracking*left, tracking*(1-left), 1-tracking
    ])
    latency_steps = max(int(round(float(sensorimotor_latency_sec)/dt)), 0)
    total_error_sd = np.hypot(
        trial_parameters["reward_sensory_sd_deg"],
        trial_parameters["sigma_motor_deg"],
    )
    tau_error = float(reward_tracking_error_correlation_sec)
    error_rho = 0.0 if tau_error <= 0 else float(np.exp(-dt/tau_error))
    error_innovation_sd = total_error_sd*np.sqrt(max(1-error_rho**2, 0.0))
    if reward_error_seed is None:
        reward_error_seed = int(seed)+2
    rng = np.random.default_rng(seed)
    error_rng = np.random.default_rng(reward_error_seed)

    states = np.empty((n_trials, n_intervals+1), dtype=np.int8)
    values = np.full((n_trials, n_intervals, 2), np.nan)
    values_z = np.full_like(values, np.nan)
    value_difference_evidence = np.full(
        (n_trials, n_intervals), np.nan, dtype=float
    )
    associability_history = np.full(
        (n_trials, n_intervals), np.nan, dtype=float
    )
    transition_rates = np.full((n_trials, n_intervals, 2), np.nan)
    evaluation_position = np.full((n_trials, n_intervals, 2), np.nan)
    tracking_error = np.full_like(evaluation_position, np.nan)
    closeness_output = np.full((n_trials, n_intervals), np.nan)
    point_rate_step = np.zeros((n_trials, n_intervals), dtype=float)
    point_increment = np.zeros((n_trials, n_intervals), dtype=float)
    reward_event_count = np.zeros((n_trials, n_intervals), dtype=np.int16)
    reward_accumulator = np.zeros((n_trials, n_intervals+1), dtype=float)
    reward_event_times = []
    snapshot_beliefs = [prior.reshape(grid_n, grid_n).copy()]
    snapshot_rows = [{
        "trial": 0, "reward_block": 1, "phase": "initial",
        "map_x_deg": float(grid[np.argmax(prior), 0]),
        "map_y_deg": float(grid[np.argmax(prior), 1]),
        "map_error_deg": float(np.linalg.norm(grid[np.argmax(prior)]-centers[0])),
        "entropy": float(-np.sum(prior*np.log(np.clip(prior, 1e-300, None)))),
        "n_rewards_cumulative": 0,
    }]
    cumulative_rewards = 0
    reward_snapshot_rows = []
    reward_snapshot_beliefs = []
    cycle_log_belief = log_prior.copy()
    change_probability_prior = np.full(n_trials, np.nan, dtype=float)
    change_probability_posterior = np.full(n_trials, np.nan, dtype=float)
    expected_run_length = np.full(n_trials, np.nan, dtype=float)
    run_length_posterior = None
    cp_joint = None
    cp_transition = None
    cp_minimum_block = cp_task_maximum_block = None
    cp_run_support_maximum = None
    cp_minimum_shift = None
    cp_timing_sd = None
    cp_shift_sigma = None
    cp_block_length_values = None
    cp_block_length_probability = None
    cp_subjective_hazard = None
    if learner_mode == "bayesian-change-point":
        block_range = change_point_block_length_range
        if block_range is None:
            block_range = schedule["parameters"].get(
                "reward_block_length_range"
            )
        if block_range is None:
            raise ValueError(
                "Bayesian change-point learning requires the known reward "
                "block-length range"
            )
        cp_minimum_block, cp_task_maximum_block = map(int, block_range)
        if (
            cp_minimum_block <= 0
            or cp_task_maximum_block < cp_minimum_block
        ):
            raise ValueError(
                "change_point_block_length_range must be positive min <= max"
            )
        cp_minimum_shift = (
            float(schedule["parameters"]["reward_min_shift_deg"])
            if change_point_min_shift_deg is None
            else float(change_point_min_shift_deg)
        )
        cp_timing_sd = float(change_point_timing_sd_trials)
        cp_shift_sigma = float(change_point_shift_sigma_deg)
        timing_lower, timing_upper = (
            CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS
        )
        shift_lower, shift_upper = CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG
        if (
            not np.isfinite(cp_timing_sd)
            or not timing_lower <= cp_timing_sd <= timing_upper
        ):
            raise ValueError(
                "change_point_timing_sd_trials must lie in "
                f"[{timing_lower:g}, {timing_upper:g}] trials"
            )
        if (
            not np.isfinite(cp_shift_sigma)
            or not shift_lower <= cp_shift_sigma <= shift_upper
        ):
            raise ValueError(
                "change_point_shift_sigma_deg must lie in "
                f"[{shift_lower:g}, {shift_upper:g}] degrees"
            )

        # The task distribution is discrete uniform on [min, max].  Timing
        # uncertainty convolves it with a discrete Gaussian.  Six SDs retain
        # essentially all of the upper tail; normalization also accounts for
        # truncation at the physically meaningful lower bound of one trial.
        if cp_timing_sd == 0.0:
            cp_run_support_maximum = cp_task_maximum_block
            cp_block_length_values = np.arange(
                1, cp_run_support_maximum+1, dtype=int
            )
            cp_block_length_probability = np.zeros(
                cp_run_support_maximum, dtype=float
            )
            cp_block_length_probability[
                cp_minimum_block-1:cp_task_maximum_block
            ] = 1.0/(
                cp_task_maximum_block-cp_minimum_block+1.0
            )
        else:
            cp_run_support_maximum = max(
                cp_task_maximum_block,
                int(np.ceil(cp_task_maximum_block+6.0*cp_timing_sd)),
            )
            cp_block_length_values = np.arange(
                1, cp_run_support_maximum+1, dtype=int
            )
            programmed_lengths = np.arange(
                cp_minimum_block, cp_task_maximum_block+1, dtype=float
            )
            standardized = (
                cp_block_length_values[:, None]-programmed_lengths[None, :]
            )/cp_timing_sd
            cp_block_length_probability = np.exp(
                -0.5*standardized**2
            ).sum(axis=1)
            cp_block_length_probability /= np.sum(
                cp_block_length_probability
            )
        survival = np.cumsum(cp_block_length_probability[::-1])[::-1]
        cp_subjective_hazard = np.divide(
            cp_block_length_probability, survival,
            out=np.zeros_like(cp_block_length_probability),
            where=survival > 0,
        )
        cp_subjective_hazard[-1] = 1.0
        allowed_radius = (
            (np.linalg.norm(grid, axis=1) >= float(
                schedule["parameters"]["reward_min_radius_deg"]
            ))
            &(np.linalg.norm(grid, axis=1) <= float(
                schedule["parameters"]["reward_max_radius_deg"]
            ))
        )
        allowed_indices = np.flatnonzero(allowed_radius)
        if allowed_indices.size == 0:
            raise ValueError("belief grid contains no allowed reward centers")
        # T(old, new): task-informed relocation prior.  A zero shift sigma
        # preserves the exact minimum-distance rule.  Positive sigma replaces
        # the hard boundary with a logistic belief about rule compliance.
        cp_transition = np.zeros(
            (len(grid), len(grid)), dtype=np.float32
        )
        for old_index, old_center in enumerate(grid):
            displacement = np.linalg.norm(
                grid[allowed_indices]-old_center, axis=1
            )
            if cp_shift_sigma == 0.0:
                valid = allowed_indices[displacement >= cp_minimum_shift]
                if valid.size == 0:
                    valid = allowed_indices
                cp_transition[old_index, valid] = 1.0/valid.size
            else:
                weights = expit(
                    (displacement-cp_minimum_shift)/cp_shift_sigma
                )
                total_weight = float(np.sum(weights))
                if not np.isfinite(total_weight) or total_weight <= 0:
                    weights = np.ones_like(displacement)
                    total_weight = float(len(weights))
                cp_transition[old_index, allowed_indices] = (
                    weights/total_weight
                )
        cp_joint = np.zeros(
            (cp_run_support_maximum, len(grid)), dtype=float
        )
        cp_joint[0] = prior
        run_length_posterior = np.full(
            (n_trials, cp_run_support_maximum), np.nan, dtype=float
        )

        def change_hazard_for_run(run_index):
            return float(cp_subjective_hazard[int(run_index)])

        def advance_change_point_prior(joint):
            predicted = np.zeros_like(joint)
            reset_origin = np.zeros(len(grid), dtype=float)
            for run_index in range(cp_run_support_maximum):
                hazard = change_hazard_for_run(run_index)
                reset_origin += hazard*joint[run_index]
                if run_index+1 < cp_run_support_maximum:
                    predicted[run_index+1] += (
                        (1.0-hazard)*joint[run_index]
                    )
            predicted[0] = reset_origin @ cp_transition
            total = float(np.sum(predicted))
            if not np.isfinite(total) or total <= 0:
                raise FloatingPointError(
                    "change-point prior became degenerate"
                )
            return predicted/total

        def cp_joint_after_log_likelihood(joint, log_likelihood):
            log_weight = np.log(np.clip(joint, 1e-300, None))
            log_weight += np.asarray(log_likelihood, dtype=float)[None, :]
            log_weight -= np.max(log_weight)
            posterior = np.exp(np.clip(log_weight, -745.0, 0.0))
            posterior /= np.sum(posterior)
            return posterior

        def cp_spatial_belief_with_survival(
            joint, accumulator, *, return_joint=False
        ):
            z = (threshold-accumulator)/threshold_sd_points
            log_likelihood = log_ndtr(z)-log_positive_threshold_mass
            # The likelihood depends on center but not run length. Most calls
            # only need the spatial marginal, avoiding a run x grid array at
            # every 30-Hz behavioral step.
            spatial_log_weight = np.log(np.clip(
                np.sum(joint, axis=0), 1e-300, None
            ))+log_likelihood
            spatial_belief = _normalize_log_belief(spatial_log_weight)
            if not return_joint:
                return spatial_belief, None
            posterior = cp_joint_after_log_likelihood(
                joint, log_likelihood
            )
            return spatial_belief, posterior
    associative_shape, _, rw_maximum_shape = vlrate.initial_field(
        prior, rw_initial_reward_rate_per_s, dt, dict(
            associative_update=associative_update,
            associative_reference_area_deg2=associative_reference_area_deg2,
            associative_max_rate_per_s=associative_max_rate_per_s,
        ),
    )
    dual_fast_shape = associative_shape.copy() if dual_timescale else None
    dual_slow_shape = associative_shape.copy() if dual_timescale else None
    rw_associability = ph_initial_associability

    def effective_associative_shape():
        if not dual_timescale:
            return associative_shape
        return (
            dual_fast_weight*dual_fast_shape
            +(1.0-dual_fast_weight)*dual_slow_shape
        )

    def eligible_reward_probability(trace, duration, current_cue=None):
        if rate_field:
            expected_rate = float(np.sum(
                current_cue*effective_associative_shape()
            ))
            return float(1.0-np.exp(
                -max(expected_rate, 0.0)*float(duration)
            ))
        trace_mass = float(np.sum(trace))
        if trace_mass <= 0:
            return 0.0
        expected_rate = float(
            np.sum(
                trace*(1.0 if rate_field else rw_initial_reward_rate_per_s)
                *effective_associative_shape()
            )/trace_mass
        )
        return float(1.0-np.exp(
            -max(expected_rate, 0.0)*float(duration)
        ))

    def belief_with_survival(candidate_accumulator):
        z = (threshold-candidate_accumulator)/threshold_sd_points
        return _normalize_log_belief(
            cycle_log_belief+log_ndtr(z)-log_positive_threshold_mass
        )

    def rw_belief():
        effective_shape = effective_associative_shape()
        total = float(np.sum(effective_shape))
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("RW associative field became degenerate")
        return effective_shape/total

    def save_reward_snapshot(
        trial_index, step_index, event_in_trial, event_time_sec, phase,
        belief,
    ):
        if not bool(store_reward_event_snapshots):
            return
        reward_snapshot_rows.append({
            "trial": int(trial_index+1),
            "step": int(step_index),
            "event_in_trial": int(event_in_trial),
            "reward_time_sec": float(event_time_sec),
            "phase": str(phase),
            "reward_block": int(block_index[trial_index]+1),
        })
        reward_snapshot_beliefs.append(
            np.asarray(belief, dtype=np.float32).reshape(grid_n, grid_n)
        )

    for trial in range(n_trials):
        threshold = float(trial_threshold[trial])
        log_positive_threshold_mass = float(log_ndtr(
            threshold/threshold_sd_points
        ))
        if (
            learner_mode == "ideal"
            and
            bool(reset_belief_at_reward_switch) and trial > 0
            and block_index[trial] != block_index[trial-1]
        ):
            cycle_log_belief = log_prior.copy()
        if learner_mode == "bayesian-change-point":
            if trial > 0:
                cp_joint = advance_change_point_prior(cp_joint)
                change_probability_prior[trial] = float(np.sum(cp_joint[0]))
            else:
                change_probability_prior[trial] = 0.0
        candidate_accumulator = np.zeros(len(grid), dtype=float)
        actual_accumulator = 0.0
        reward_on_until = -np.inf
        reward_cursor = 0
        events_this_trial = []
        states[trial, 0] = rng.choice(3, p=initial_probability)
        error = error_rng.normal(0.0, total_error_sd[trial], 2)
        value_history = []
        rw_eligibility_trace = np.zeros(len(grid), dtype=float)
        rw_refractory_until = -np.inf
        if learner_mode == "ideal":
            start_belief = belief_with_survival(candidate_accumulator)
        elif learner_mode == "bayesian-change-point":
            start_belief, _ = cp_spatial_belief_with_survival(
                cp_joint, candidate_accumulator
            )
        else:
            start_belief = rw_belief()
        save_reward_snapshot(
            trial, 0, 0, 0.0, "pre_reward", start_belief
        )

        def process_rw_unrewarded_segment(start, stop, cue):
            nonlocal rw_eligibility_trace, rw_refractory_until
            nonlocal rw_associability
            if stop <= start:
                return
            start = max(float(start), float(rw_refractory_until))
            if stop <= start:
                return
            duration = float(stop)-start
            decay = np.exp(-duration/rw_eligibility_time_constant_sec)
            rw_eligibility_trace = (
                decay*rw_eligibility_trace
                +(1.0-decay)*(cue*eligibility_kernel_scale)
            )
            if pearce_hall and ph_associability_rate > 0 and rate_field:
                # Both new residual formulations use the same predictable
                # current-cue hazard for surprise, before observing the
                # omission. Only the local versus shared residual changes.
                omission_surprise = eligible_reward_probability(
                    rw_eligibility_trace, ph_outcome_interval_sec, cue
                )
            if associative_update == "rate_shared":
                predicted_count = float(np.sum(
                    cue*effective_associative_shape()
                ))*duration
            else:
                predicted_count = (
                    (1.0 if rate_field else rw_initial_reward_rate_per_s)
                    *effective_associative_shape()*duration
                )
            if dual_timescale:
                # Both systems receive the same point-process prediction
                # error; their learning rates alone set the timescales.
                dual_fast_shape[:] = np.clip(
                    dual_fast_shape-dual_fast_alpha
                    *rw_eligibility_trace*predicted_count,
                    1e-9, rw_maximum_shape,
                )
                dual_slow_shape[:] = np.clip(
                    dual_slow_shape-dual_slow_alpha
                    *rw_eligibility_trace*predicted_count,
                    1e-9, rw_maximum_shape,
                )
            else:
                effective_negative_rate = (
                    rw_negative_learning_rate*rw_associability
                )
                associative_shape[:] = np.clip(
                    associative_shape
                    -effective_negative_rate
                    *rw_eligibility_trace*predicted_count,
                    1e-9, rw_maximum_shape,
                )
            if pearce_hall and ph_associability_rate > 0:
                if not rate_field:
                    omission_surprise = eligible_reward_probability(
                        rw_eligibility_trace, ph_outcome_interval_sec, cue
                    )
                adaptation = 1.0-np.exp(
                    -ph_associability_rate*duration/ph_outcome_interval_sec
                )
                rw_associability += adaptation*(
                    omission_surprise-rw_associability
                )

        for step in range(n_intervals):
            if learner_mode == "model-free-rw":
                associability_history[trial, step] = rw_associability
            # Evolve the latent gaze-error stream at every time step, even
            # while nontracking. This preserves its temporal scale and makes
            # the realization identical across paired strength simulations.
            if step:
                error = (
                    error_rho*error
                    + error_rng.normal(
                        0.0, error_innovation_sd[trial], 2
                    )
                )
            step_start_time = float(step)*dt
            forced_omission = (
                task_informed and step_start_time < reward_on_until
            )
            if learner_mode == "ideal":
                belief = (
                    _normalize_log_belief(cycle_log_belief)
                    if forced_omission
                    else belief_with_survival(candidate_accumulator)
                )
            elif learner_mode == "bayesian-change-point":
                if forced_omission:
                    belief = np.sum(cp_joint, axis=0)
                else:
                    belief, _ = cp_spatial_belief_with_survival(
                        cp_joint, candidate_accumulator
                    )
            else:
                belief = rw_belief()
            if learner_mode == "ideal":
                value_centers = targets[trial, step]
                value_width = np.full(2, reward_sigma, dtype=float)
                value_attenuation = np.ones(2, dtype=float)
            elif learner_mode == "bayesian-change-point":
                value_centers = perceived_targets[trial, step]
                sensory_variance = posterior_sensory_sd[trial, step]**2
                reward_variance = reward_sigma**2
                value_width = np.sqrt(reward_variance+sensory_variance)
                # Expected height of a 2-D Gaussian reward field under the
                # target-position posterior.  Uncertain targets are both
                # spatially broader and less valuable at their apparent MAP.
                value_attenuation = reward_variance/(value_width**2)
            else:
                value_centers = perceived_targets[trial, step]
                # For model-free learners this Gaussian is the posterior over
                # target location, not a physical reward field.  Its mass must
                # therefore remain one as sensory uncertainty changes.
                value_width = (
                    posterior_sensory_sd[trial, step] if rate_field
                    else np.maximum(
                        posterior_sensory_sd[trial, step], minimum_grid_width
                    )
                )
                value_attenuation = None
            if learner_mode == "model-free-rw":
                target_kernel = (
                    vlrate.gaussian_mass(
                        grid, value_centers, value_width, cell_area_deg2
                    ) if rate_field
                    else _normalized_gaussian_location_kernel(
                        grid, value_centers, value_width
                    )
                )
            else:
                target_kernel = np.exp(
                    -0.5*np.sum(
                        (grid[:, None, :]-value_centers[None, :, :])**2,
                        axis=2,
                    )/(value_width[None, :]**2)
                )*value_attenuation[None, :]
            current_values = belief @ target_kernel
            if learner_mode == "model-free-rw" and rate_field:
                # Probability mass / cell area is a spatial density. A finer
                # quadrature grid must not dilute behavioral value evidence.
                current_values = current_values/cell_area_deg2
            values[trial, step] = current_values
            if value_difference_scale is None:
                current_z = (current_values-float(value_mean))/value_sd
            else:
                directional_evidence = (
                    (current_values[TLEFT]-current_values[TRIGHT])
                    /value_difference_scale
                )
                if bool(clip_value_difference):
                    directional_evidence = float(np.clip(
                        directional_evidence, -1.0, 1.0
                    ))
                # Centered target scores preserve exactly the desired
                # left-minus-right evidence while discarding arbitrary common
                # offsets and learner-specific field normalization.
                current_z = np.asarray([
                    0.5*directional_evidence,
                    -0.5*directional_evidence,
                ])
            values_z[trial, step] = current_z
            value_difference_evidence[trial, step] = (
                current_z[TLEFT]-current_z[TRIGHT]
            )
            value_history.append(current_z.copy())
            delayed_z = value_history[max(0, step-latency_steps)]

            current = int(states[trial, step])
            if current == NONTRACKING:
                # Value selects the acquired target without changing the
                # total acquisition hazard.  At a unit value difference,
                # exp(beta_acquisition_value) is the left:right choice odds.
                acquisition_log_odds = float(beta_acquisition_value)*(
                    delayed_z[TLEFT]-delayed_z[TRIGHT]
                )
                acquisition_left_probability = 1.0/(
                    1.0+np.exp(-np.clip(acquisition_log_odds, -50.0, 50.0))
                )
                rate_left = (
                    trial_parameters["acquisition_rate_per_s"][trial]
                    * acquisition_left_probability
                )
                rate_right = (
                    trial_parameters["acquisition_rate_per_s"][trial]
                    -rate_left
                )
                transition_rates[trial, step] = (rate_left, rate_right)
                next_state = _draw_competing_transition(
                    rng, current, rate_left, TLEFT, rate_right, TRIGHT, dt
                )
            else:
                other = TRIGHT if current == TLEFT else TLEFT
                # The two counterfactual loss hazards are complementary:
                # lambda_loss(i) + lambda_loss(j) = 2*baseline.  A less
                # valuable tracked target is therefore easier to lose, while
                # a more valuable target is stabilized by the same amount.
                loss_log_odds = float(beta_loss_value)*(
                    delayed_z[other]-delayed_z[current]
                )
                loss_probability = 1.0/(
                    1.0+np.exp(-np.clip(loss_log_odds, -50.0, 50.0))
                )
                loss_rate = (
                    2.0*trial_parameters["loss_rate_per_s"][trial]
                    *loss_probability
                )
                advantage = delayed_z[other]-delayed_z[current]
                switch_rate = trial_parameters["switch_rate_per_s"][trial]*np.exp(
                    float(beta_switch_value)*advantage
                )
                transition_rates[trial, step] = (loss_rate, switch_rate)
                next_state = _draw_competing_transition(
                    rng, current, loss_rate, NONTRACKING,
                    switch_rate, other, dt,
                )

            if current != NONTRACKING:
                gaze = targets[trial, step, current]+error
                distances = np.linalg.norm(targets[trial, step]-gaze, axis=1)
                closeness = float(np.clip(
                    1.0-np.min(distances)/closeness_radius, 0.0, 1.0
                ))
                true_kernel = float(np.exp(
                    -0.5*np.sum((gaze-centers[trial])**2)/(reward_sigma**2)
                ))
                earned = closeness*(1.0+(point_scalar-1.0)*true_kernel)
                if learner_mode == "ideal":
                    candidate_kernel = np.exp(
                        -0.5*np.sum((grid-gaze)**2, axis=1)
                        /(reward_sigma**2)
                    )
                    candidate_points = closeness*(
                        1.0+(point_scalar-1.0)*candidate_kernel
                    )
                elif learner_mode == "bayesian-change-point":
                    # The physical task field is known, but the position at
                    # which it is evaluated is uncertain.  Marginalizing the
                    # Gaussian task map over the causal SM3 posterior gives an
                    # analytic broadened-and-attenuated expected field.
                    candidate_kernel = _expected_gaussian_reward_kernel(
                        grid,
                        perceived_targets[trial, step, current],
                        posterior_sensory_sd[trial, step, current],
                        reward_sigma,
                    )
                    candidate_points = closeness*(
                        1.0+(point_scalar-1.0)*candidate_kernel
                    )
                else:
                    candidate_points = np.zeros(len(grid), dtype=float)
                evaluation_position[trial, step] = gaze
                tracking_error[trial, step] = error
                closeness_output[trial, step] = closeness
                point_rate_step[trial, step] = earned
            else:
                earned = 0.0
                candidate_points = np.zeros(len(grid), dtype=float)

            if learner_mode == "model-free-rw" and current != NONTRACKING:
                cue_center = perceived_targets[trial, step, current]
                cue_sd = float(posterior_sensory_sd[trial, step, current])
                # Subtract the nearest-grid log weight before exponentiating
                # so a very precise posterior cannot underflow everywhere.
                cue_log_weight = -0.5*np.sum(
                    (grid-cue_center)**2, axis=1
                )/max(cue_sd**2, 1e-12)
                cue_log_weight -= np.max(cue_log_weight)
                cue = np.exp(
                    np.clip(cue_log_weight, -745.0, 0.0)
                )
                cue_total = float(np.sum(cue))
                cue = cue/cue_total if cue_total > 0 else np.zeros_like(cue)
                if rate_field:
                    cue = vlrate.gaussian_mass(
                        grid, cue_center, cue_sd, cell_area_deg2
                    )
            else:
                cue = np.zeros(len(grid), dtype=float)

            n_updates = int(reward_counts[step])
            step_times = reward_update_times[
                reward_cursor:reward_cursor+n_updates
            ]
            reward_cursor += n_updates
            point_increment[trial, step] += earned*n_updates
            event_update = None
            if earned > 0 and n_updates:
                threshold_update = max(
                    int(np.floor((threshold-actual_accumulator)/earned))+1,
                    1,
                )
                eligible = int(np.searchsorted(
                    step_times, reward_on_until, side="left"
                ))+1
                event_update = max(threshold_update, eligible)
                if event_update > n_updates:
                    event_update = None
            event_time = None
            if event_update is None:
                actual_accumulator += earned*n_updates
                if task_informed:
                    candidate_accumulator += candidate_points*n_updates
            else:
                if task_informed:
                    candidate_accumulator += candidate_points*event_update
                sample_time = float(step_times[event_update-1])
                event_time = sample_time
                event_in_trial = len(events_this_trial)+1
                if learner_mode == "ideal":
                    pre_event_belief = belief_with_survival(
                        candidate_accumulator
                    )
                    save_reward_snapshot(
                        trial, step, event_in_trial, sample_time,
                        "pre_reward", pre_event_belief,
                    )
                    z = (candidate_accumulator-threshold)/threshold_sd_points
                    event_log_density = (
                        -0.5*z*z
                        -np.log(threshold_sd_points*np.sqrt(2*np.pi))
                        -log_positive_threshold_mass
                    )
                    event_belief = _normalize_log_belief(
                        cycle_log_belief+event_log_density
                    )
                    cycle_log_belief = np.log(np.clip(
                        event_belief, 1e-300, None
                    ))
                    save_reward_snapshot(
                        trial, step, event_in_trial, sample_time,
                        "post_reward", event_belief,
                    )
                elif learner_mode == "bayesian-change-point":
                    pre_event_belief, _ = cp_spatial_belief_with_survival(
                        cp_joint, candidate_accumulator
                    )
                    save_reward_snapshot(
                        trial, step, event_in_trial, sample_time,
                        "pre_reward", pre_event_belief,
                    )
                    z = (
                        candidate_accumulator-threshold
                    )/threshold_sd_points
                    event_log_density = (
                        -0.5*z*z
                        -np.log(threshold_sd_points*np.sqrt(2*np.pi))
                        -log_positive_threshold_mass
                    )
                    cp_joint = cp_joint_after_log_likelihood(
                        cp_joint, event_log_density
                    )
                    event_belief = np.sum(cp_joint, axis=0)
                    save_reward_snapshot(
                        trial, step, event_in_trial, sample_time,
                        "post_reward", event_belief,
                    )
                remaining = n_updates-event_update
                if task_informed:
                    candidate_accumulator = candidate_points*remaining
                actual_accumulator = earned*remaining
                reward_on_until = sample_time+reward_duration
                reward_event_count[trial, step] += 1
                events_this_trial.append(sample_time)
                cumulative_rewards += 1
            if learner_mode == "model-free-rw":
                step_start = float(step)*dt
                step_stop = step_start+dt
                if event_time is None:
                    process_rw_unrewarded_segment(step_start, step_stop, cue)
                else:
                    process_rw_unrewarded_segment(
                        step_start, event_time, cue
                    )
                    event_in_trial = len(events_this_trial)
                    save_reward_snapshot(
                        trial, step, event_in_trial, event_time,
                        "pre_reward", rw_belief(),
                    )
                    reward_surprise = (
                        1.0-eligible_reward_probability(
                            rw_eligibility_trace, ph_outcome_interval_sec, cue
                        ) if pearce_hall else 0.0
                    )
                    if dual_timescale:
                        dual_fast_shape[:] = np.clip(
                            dual_fast_shape
                            +dual_fast_alpha*rw_eligibility_trace,
                            1e-9, rw_maximum_shape,
                        )
                        dual_slow_shape[:] = np.clip(
                            dual_slow_shape
                            +dual_slow_alpha*rw_eligibility_trace,
                            1e-9, rw_maximum_shape,
                        )
                    else:
                        associative_shape[:] = np.clip(
                            associative_shape
                            +rw_positive_learning_rate*rw_associability
                            *rw_eligibility_trace,
                            1e-9, rw_maximum_shape,
                        )
                    if pearce_hall and ph_associability_rate > 0:
                        rw_associability += ph_associability_rate*(
                            reward_surprise-rw_associability
                        )
                    save_reward_snapshot(
                        trial, step, event_in_trial, event_time,
                        "post_reward", rw_belief(),
                    )
                    rw_eligibility_trace.fill(0.0)
                    rw_refractory_until = (
                        event_time+rw_refractory_period_sec
                    )
                    process_rw_unrewarded_segment(
                        event_time, step_stop, cue
                    )
            reward_accumulator[trial, step+1] = actual_accumulator
            states[trial, step+1] = next_state

        forced_omission_at_end = (
            task_informed and trial_duration_sec < reward_on_until
        )
        if learner_mode == "ideal":
            if forced_omission_at_end:
                end_belief = _normalize_log_belief(cycle_log_belief)
            else:
                end_belief = belief_with_survival(candidate_accumulator)
                cycle_log_belief = np.log(np.clip(
                    end_belief, 1e-300, None
                ))
        elif learner_mode == "bayesian-change-point":
            if forced_omission_at_end:
                end_belief = np.sum(cp_joint, axis=0)
            else:
                end_belief, cp_joint = cp_spatial_belief_with_survival(
                    cp_joint, candidate_accumulator, return_joint=True
                )
            run_probability = np.sum(cp_joint, axis=1)
            run_length_posterior[trial] = run_probability
            change_probability_posterior[trial] = (
                0.0 if trial == 0 else float(run_probability[0])
            )
            expected_run_length[trial] = float(
                np.dot(np.arange(cp_run_support_maximum), run_probability)
            )
        else:
            end_belief = rw_belief()
        map_position = grid[int(np.argmax(end_belief))]
        snapshot_beliefs.append(end_belief.reshape(grid_n, grid_n).copy())
        snapshot_rows.append({
            "trial": trial+1,
            "reward_block": int(block_index[trial]+1),
            "phase": "trial_end",
            "map_x_deg": float(map_position[0]),
            "map_y_deg": float(map_position[1]),
            "map_error_deg": float(np.linalg.norm(map_position-centers[trial])),
            "entropy": float(-np.sum(
                end_belief*np.log(np.clip(end_belief, 1e-300, None))
            )),
            "n_rewards_cumulative": int(cumulative_rewards),
        })
        reward_event_times.append(np.asarray(events_this_trial, dtype=float))

    reward_emission = {
        "earned_points_per_reward_update": point_rate_step,
        "reward_evaluation_position_deg": evaluation_position,
        "tracking_error_xy_deg": tracking_error,
        "tracking_error_distance_deg": np.linalg.norm(tracking_error, axis=2),
        "closeness": closeness_output,
        "sensory_sd_deg": trial_parameters["reward_sensory_sd_deg"],
        "sigma_motor_deg": trial_parameters["sigma_motor_deg"],
        "total_tracking_error_sd_per_axis_deg": total_error_sd,
        "tracking_error_correlation_time_sec": tau_error,
        "tracking_error_ar1": error_rho,
        "closeness_radius_deg": closeness_radius,
    }
    schedule.update({
        "point_increment": point_increment,
        "reward_event": reward_event_count > 0,
        "reward_event_count": reward_event_count,
        "reward_event_times_sec": reward_event_times,
        "reward_accumulator": reward_accumulator,
        "reward_updates_per_state_step": reward_counts,
        "n_reward_updates_per_trial": int(reward_counts.sum()),
        "reward_emission": reward_emission,
    })
    state_schema = {
        "ideal": "vl2-ideal-learner-closed-loop-states-v3",
        "model-free-rw": "vl2-model-free-rw-closed-loop-states-v3",
        "bayesian-change-point": (
            "vl2-bayesian-change-point-closed-loop-states-v3"
        ),
    }[learner_mode]
    result_schema = {
        "ideal": "vl2-ideal-learner-closed-loop-v3",
        "model-free-rw": "vl2-model-free-rw-closed-loop-v3",
        "bayesian-change-point": "vl2-bayesian-change-point-closed-loop-v3",
    }[learner_mode]
    agent_name = {
        "ideal": "ideal_observer",
        "model-free-rw": "rescorla_wagner_model_free",
        "bayesian-change-point": "bayesian_change_point",
    }[learner_mode]
    state_simulation = {
        "schema": state_schema,
        "state_names": STATE_NAMES,
        "states": states,
        "time_sec": np.arange(n_intervals+1, dtype=float)*dt,
        "initial_state_probability": initial_probability,
        "values": values,
        "values_z": values_z,
        "value_difference_evidence_left_minus_right": (
            value_difference_evidence
        ),
        "associability": associability_history,
        "transition_rates": transition_rates,
        "parameters": {
            "n_trials": n_trials, "trial_duration_sec": trial_duration_sec,
            "dt": dt,
            "target_visibility": float(np.nanmean(
                schedule["target_visibility"]
            )) if condition_profile is not None else float(target_visibility),
            "acquisition_rate_per_s": float(np.mean(
                trial_parameters["acquisition_rate_per_s"]
            )),
            "loss_rate_per_s": float(np.mean(
                trial_parameters["loss_rate_per_s"]
            )),
            "switch_rate_per_s": float(np.mean(
                trial_parameters["switch_rate_per_s"]
            )),
            "trial_acquisition_rate_per_s": trial_parameters[
                "acquisition_rate_per_s"
            ],
            "trial_loss_rate_per_s": trial_parameters["loss_rate_per_s"],
            "trial_switch_rate_per_s": trial_parameters["switch_rate_per_s"],
            "trial_sensory_sd_typical_speed_deg": trial_parameters[
                "sensory_sd_typical_speed_deg"
            ],
            "trial_beta_velocity": trial_parameters["beta_velocity"],
            "trial_reward_threshold_points": trial_threshold,
            "condition_profile": (
                None if profile_frame is None
                else profile_frame.to_dict("records")
            ),
            "beta_acquisition_value": float(beta_acquisition_value),
            "beta_loss_value": float(beta_loss_value),
            "beta_switch_value": float(beta_switch_value),
            "value_mean": float(value_mean), "value_sd": value_sd,
            "prior_type": prior_type,
            "prior_sd_deg": float(prior_sd_deg),
            "value_difference_scale": value_difference_scale,
            "clip_value_difference": bool(clip_value_difference),
            "target_value_kernel_normalization": (
                ("probability_density" if rate_field else "probability_mass")
                if learner_mode == "model-free-rw"
                else "physical_reward_field"
            ),
            "sensorimotor_latency_sec": float(sensorimotor_latency_sec),
            "readout_delay_steps": int(latency_steps),
            "seed": int(seed),
            "learner_mode": learner_mode,
            "rw_positive_learning_rate": rw_positive_learning_rate,
            "rw_negative_learning_rate": rw_negative_learning_rate,
            "rw_eligibility_time_constant_sec": (
                rw_eligibility_time_constant_sec
            ),
            "rw_refractory_period_sec": rw_refractory_period_sec,
            "rw_initial_reward_rate_per_s": rw_initial_reward_rate_per_s,
            "associative_update": associative_update,
            "associative_reference_area_deg2": associative_reference_area_deg2,
            "associative_max_rate_per_s": associative_max_rate_per_s,
            "associative_field_units": (
                "rewards_per_eligible_second" if rate_field else "raw_shape"
            ),
            "associative_cell_area_deg2": cell_area_deg2,
            "associative_schema": vlrate.SCHEMA,
            "belief_grid_shape": grid_n,
            "rw_sensory_sd_typical_speed_deg": (
                rw_sensory_sd_typical_speed_deg
            ),
            "rw_sensory_beta_velocity": rw_sensory_beta_velocity,
            "rw_initial_sensory_sd_deg": rw_initial_sensory_sd_deg,
            "pearce_hall": bool(pearce_hall),
            "ph_associability_rate": ph_associability_rate,
            "ph_initial_associability": ph_initial_associability,
            "ph_outcome_interval_sec": ph_outcome_interval_sec,
            "dual_timescale": bool(dual_timescale),
            "dual_timescale_fast_learning_rate": dual_fast_alpha,
            "dual_timescale_slow_learning_rate": dual_slow_alpha,
            "dual_timescale_fast_weight": dual_fast_weight,
            "change_point_block_length_range": (
                None if cp_minimum_block is None
                else (cp_minimum_block, cp_task_maximum_block)
            ),
            "change_point_min_shift_deg": cp_minimum_shift,
            "change_point_timing_sd_trials": cp_timing_sd,
            "change_point_shift_sigma_deg": cp_shift_sigma,
            "change_point_timing_sd_bounds_trials": (
                CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS
                if learner_mode == "bayesian-change-point" else None
            ),
            "change_point_shift_sigma_bounds_deg": (
                CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG
                if learner_mode == "bayesian-change-point" else None
            ),
            "change_point_run_support_maximum_trials": (
                cp_run_support_maximum
            ),
            "change_point_sensory_frontend": (
                "sm3_expected_physical_reward_field"
                if learner_mode == "bayesian-change-point" else None
            ),
            "omission_likelihood_refractory_gated": bool(task_informed),
        },
    }
    if sensory_beliefs is not None:
        state_simulation["sensory_target_mean_deg"] = perceived_targets
        state_simulation["sensory_target_sd_deg"] = posterior_sensory_sd
        state_simulation["sensory_observation_sd_deg"] = sensory_beliefs[
            "observation_sd_deg"
        ]
        state_simulation["sensory_kalman_gain"] = sensory_beliefs[
            "kalman_gain"
        ]
        state_simulation["sensory_filter_parameters"] = {
            key: value for key, value in sensory_beliefs.items()
            if key not in {
                "posterior_mean_deg", "posterior_sd_deg",
                "observation_sd_deg", "kalman_gain", "speed_normalized",
            }
        }
    return {
        "schema": result_schema,
        "agent": agent_name,
        "state_simulation": state_simulation,
        "environment": schedule,
        "belief": {
            "grid_x_deg": grid_x, "grid_y_deg": grid_y,
            "snapshots": pd.DataFrame(snapshot_rows),
            "snapshot_beliefs": np.asarray(snapshot_beliefs),
            "reset_at_reward_switch": bool(
                reset_belief_at_reward_switch and learner_mode == "ideal"
            ),
            "prior_sd_deg": float(prior_sd_deg),
            "threshold_sd_points": threshold_sd_points,
            "change_probability_prior": change_probability_prior,
            "change_probability_posterior": change_probability_posterior,
            "expected_run_length_trials": expected_run_length,
            "run_length_posterior": run_length_posterior,
            "subjective_block_length_trials": cp_block_length_values,
            "subjective_block_length_probability": (
                cp_block_length_probability
            ),
            "subjective_change_hazard": cp_subjective_hazard,
            "reward_event_snapshots": pd.DataFrame(reward_snapshot_rows),
            "reward_event_snapshot_beliefs": np.asarray(
                reward_snapshot_beliefs, dtype=np.float32
            ),
            "associative_final_rate_per_s": (
                effective_associative_shape().reshape(grid_n, grid_n).copy()
                if learner_mode == "model-free-rw" and rate_field else None
            ),
        },
    }


def simulate_bayesian_change_point_closed_loop(**kwargs):
    """Task-informed Bayesian learner with latent reward-center changes.

    The learner maintains a joint posterior over run length and the single
    reward-center location. ``change_point_timing_sd_trials`` blurs the known
    uniform block-length distribution, while ``change_point_shift_sigma_deg``
    softens the minimum-displacement rule.  Setting both to zero recovers the
    exact task-informed prior.  There is no learning-rate or observation-
    temperature parameter.
    """
    arguments = dict(kwargs)
    arguments["_learner_mode"] = "bayesian-change-point"
    arguments["reset_belief_at_reward_switch"] = False
    return simulate_ideal_learner_closed_loop(**arguments)


def simulate_model_free_rw_closed_loop(**kwargs):
    """Simulate the legacy separate-rate associative learner.

    The associative spatial field starts from the same broad prior as the
    other learners. A target-centered sensory eligibility trace receives
    positive reward updates and continuous negative omission updates. The
    learner has no programmed Gaussian reward-field kernel and is not reset
    when the unsignaled reward center jumps.  This compatibility entry point
    retains independent alpha+ and alpha- parameters; use
    :func:`simulate_positive_event_accumulator_closed_loop` for alpha+-only
    learning and :func:`simulate_prediction_error_rw_closed_loop` for the
    one-parameter prediction-error RW model.
    """
    kwargs = dict(kwargs)
    kwargs["_learner_mode"] = "model-free-rw"
    kwargs["reset_belief_at_reward_switch"] = False
    return simulate_ideal_learner_closed_loop(**kwargs)


def _rename_associative_result(result, *, agent, schema, learning_rule, **metadata):
    """Give a legacy associative simulation its explicit learner identity."""
    result["agent"] = str(agent)
    result["schema"] = str(schema)
    parameters = result["state_simulation"]["parameters"]
    parameters["learning_rule"] = str(learning_rule)
    parameters.update(metadata)
    return result


def simulate_positive_event_accumulator_closed_loop(
    *, positive_learning_rate=0.75, **kwargs,
):
    """Reward-triggered spatial accumulator with no omission/PE update.

    Each reward adds ``alpha_plus * eligibility`` to the spatial value field.
    The absence of reward carries no learning signal, so this is deliberately
    not labelled Rescorla--Wagner.
    """
    alpha = float(positive_learning_rate)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("positive_learning_rate must lie in [0, 1]")
    arguments = dict(kwargs)
    arguments.update({
        "rw_positive_learning_rate": alpha,
        "rw_negative_learning_rate": 0.0,
    })
    result = simulate_model_free_rw_closed_loop(**arguments)
    return _rename_associative_result(
        result,
        agent="positive_event_accumulator_model_free",
        schema="vl2-positive-event-accumulator-closed-loop-v1",
        learning_rule="positive_event_accumulation",
        positive_learning_rate=alpha,
    )


def simulate_prediction_error_rw_closed_loop(
    *, rw_learning_rate=0.75, **kwargs,
):
    """One-parameter continuous-time spatial Rescorla--Wagner learner.

    The same learning rate scales positive reward events and negative
    predicted-but-omitted reward.  In the small-time-step implementation this
    is ``Delta A(c) = alpha * E(c) * (dN - lambda(c) dt)`` outside the physical
    post-reward refractory period.
    """
    alpha = float(rw_learning_rate)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("rw_learning_rate must lie in [0, 1]")
    arguments = dict(kwargs)
    arguments.update({
        "rw_positive_learning_rate": alpha,
        "rw_negative_learning_rate": alpha,
    })
    result = simulate_model_free_rw_closed_loop(**arguments)
    return _rename_associative_result(
        result,
        agent="rescorla_wagner_prediction_error_model_free",
        schema="vl2-rw-prediction-error-closed-loop-v1",
        learning_rule="continuous_time_prediction_error",
        rw_learning_rate=alpha,
    )


def simulate_dual_timescale_prediction_error_closed_loop(
    *, fast_learning_rate=0.75, slow_learning_rate=0.1,
    fast_weight=0.5, **kwargs,
):
    """Two-system continuous-time spatial prediction-error learner.

    Fast and slow associative fields receive the same reward/omission
    prediction error and the same sensory eligibility trace, but update with
    separate rates.  Behavior reads their convex mixture
    ``fast_weight*fast + (1-fast_weight)*slow``.  The ordering constraint on
    the two rates removes fast/slow label switching; no additional forgetting
    or timescale parameter is introduced.
    """
    fast_alpha = float(fast_learning_rate)
    slow_alpha = float(slow_learning_rate)
    mixture = float(fast_weight)
    if not 0.0 <= slow_alpha <= fast_alpha <= 1.0:
        raise ValueError(
            "learning rates must satisfy 0 <= slow <= fast <= 1"
        )
    if not 0.0 <= mixture <= 1.0:
        raise ValueError("fast_weight must lie in [0, 1]")
    arguments = dict(kwargs)
    arguments.update({
        # Retained for the common core's scalar validation; dual-system
        # updates use the explicit parameters below.
        "rw_positive_learning_rate": fast_alpha,
        "rw_negative_learning_rate": fast_alpha,
        "dual_timescale_fast_learning_rate": fast_alpha,
        "dual_timescale_slow_learning_rate": slow_alpha,
        "dual_timescale_fast_weight": mixture,
    })
    result = simulate_model_free_rw_closed_loop(**arguments)
    return _rename_associative_result(
        result,
        agent="dual_timescale_prediction_error_model_free",
        schema="vl2-dual-timescale-prediction-error-closed-loop-v1",
        learning_rule="dual_timescale_continuous_time_prediction_error",
        fast_learning_rate=fast_alpha,
        slow_learning_rate=slow_alpha,
        fast_weight=mixture,
    )


def simulate_pearce_hall_closed_loop(
    *, learning_rate_scale=0.75, associability_rate=0.5,
    initial_associability=1.0, outcome_interval_sec=1.0, **kwargs,
):
    """Spatial Pearce--Hall learner with surprise-modulated associability.

    ``learning_rate_scale`` sets the largest prediction-error update, while
    ``associability_rate`` determines how rapidly absolute reward surprise
    changes the scalar associability. Omission surprise is integrated in
    continuous time; reward surprise is applied at reward onset.
    """
    alpha = float(learning_rate_scale)
    eta = float(associability_rate)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("learning_rate_scale must lie in [0, 1]")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("associability_rate must lie in [0, 1]")
    arguments = dict(kwargs)
    arguments.update({
        "rw_positive_learning_rate": alpha,
        "rw_negative_learning_rate": alpha,
        "ph_associability_rate": eta,
        "ph_initial_associability": float(initial_associability),
        "ph_outcome_interval_sec": float(outcome_interval_sec),
    })
    result = simulate_model_free_rw_closed_loop(**arguments)
    return _rename_associative_result(
        result,
        agent="pearce_hall_model_free",
        schema="vl2-pearce-hall-model-free-closed-loop-v1",
        learning_rule="surprise_modulated_prediction_error",
        learning_rate_scale=alpha,
        associability_rate=eta,
    )


def _replay_value_evidence(
    observed, candidate, *, belief_grid_shape=41, prior_sd_deg=12.0,
    prior_type=None,
    threshold_sd_points=40.0, reset_ideal_at_reward_switch=True,
    ideal_value_difference_scale=1.0, rw_value_difference_scale=1.0,
    clip_value_difference=True, rw_positive_learning_rate=0.75,
    rw_negative_learning_rate=0.25,
    rw_eligibility_time_constant_sec=0.9,
    rw_refractory_period_sec=0.25,
    rw_initial_reward_rate_per_s=0.5,
    associative_update="legacy",
    associative_reference_area_deg2=1.0,
    associative_max_rate_per_s=30.0,
    rw_sensory_sd_typical_speed_deg=2.0,
    rw_sensory_beta_velocity=1.3,
    rw_initial_sensory_sd_deg=1e-3,
    ph_associability_rate=0.5,
    ph_initial_associability=1.0,
    ph_outcome_interval_sec=1.0,
    dual_fast_learning_rate=0.75,
    dual_slow_learning_rate=0.1,
    dual_fast_weight=0.5,
):
    """Replay one candidate learner on an observed simulated history.

    States, target trajectories, reward-evaluation positions, and reward
    releases are held fixed.  Only the candidate's latent value field is
    recomputed.  This is the correct counterfactual input for model recovery;
    independently simulating a candidate would produce a different history.
    """
    aliases = {
        "no_learning": "no_learning",
        "ideal": "ideal_observer", "ideal_observer": "ideal_observer",
        "rw": "rescorla_wagner_model_free",
        "model-free-rw": "rescorla_wagner_model_free",
        "rescorla_wagner_model_free": "rescorla_wagner_model_free",
        "positive_event": "rescorla_wagner_model_free",
        "positive_event_accumulator": "rescorla_wagner_model_free",
        "positive_event_accumulator_model_free": "rescorla_wagner_model_free",
        "prediction_error_rw": "rescorla_wagner_model_free",
        "rescorla_wagner_prediction_error": "rescorla_wagner_model_free",
        "rescorla_wagner_prediction_error_model_free": "rescorla_wagner_model_free",
        "pearce_hall": "pearce_hall_model_free",
        "pearce_hall_model_free": "pearce_hall_model_free",
        "dual": "dual_timescale_model_free",
        "duallr": "dual_timescale_model_free",
        "dual_lr": "dual_timescale_model_free",
        "dual_timescale": "dual_timescale_model_free",
        "dual_timescale_model_free": "dual_timescale_model_free",
    }
    key = str(candidate).strip().lower().replace("-", "_")
    if key not in aliases:
        raise ValueError(f"unknown recovery candidate: {candidate!r}")
    candidate = aliases[key]
    if candidate not in {"rescorla_wagner_model_free", "pearce_hall_model_free",
                          "dual_timescale_model_free"}:
        # An ideal/no-learning candidate has no associative field to migrate.
        associative_update = "legacy"
        associative_reference_area_deg2 = 1.0
        associative_max_rate_per_s = 30.0
    (
        associative_update, associative_reference_area_deg2,
        associative_max_rate_per_s,
    ) = _associative_update_settings(
        associative_update, associative_reference_area_deg2,
        associative_max_rate_per_s, rw_initial_reward_rate_per_s,
    )
    rate_field = associative_update != "legacy"
    states = np.asarray(observed["state_simulation"]["states"], dtype=np.int8)
    environment = observed["environment"]
    targets = np.asarray(environment["target_position_deg"], dtype=float)
    n_trials, n_samples = states.shape
    n_intervals = n_samples-1
    dt = float(observed["state_simulation"]["parameters"]["dt"])
    if candidate == "no_learning":
        return np.zeros((n_trials, n_intervals), dtype=float)

    # Reuse the generator's evidence only when it is exactly the candidate,
    # including the RW learning-rate pair.
    generator = str(observed.get("agent", ""))
    associative_generators = {
        "rescorla_wagner_model_free",
        "positive_event_accumulator_model_free",
        "rescorla_wagner_prediction_error_model_free",
        "pearce_hall_model_free",
        "dual_timescale_prediction_error_model_free",
    }
    same_rw_parameters = True
    if (
        candidate in {
            "rescorla_wagner_model_free", "pearce_hall_model_free",
            "dual_timescale_model_free",
        }
        and generator in associative_generators
    ):
        observed_parameters = observed["state_simulation"]["parameters"]
        same_rw_parameters = (
            np.isclose(
                float(observed_parameters["rw_positive_learning_rate"]),
                float(rw_positive_learning_rate),
            )
            and np.isclose(
                float(observed_parameters["rw_negative_learning_rate"]),
                float(rw_negative_learning_rate),
            )
            and (
                generator != "pearce_hall_model_free"
                or (
                    candidate == "pearce_hall_model_free"
                    and np.isclose(
                        float(observed_parameters["ph_associability_rate"]),
                        float(ph_associability_rate),
                    )
                )
            )
        )
    same_family = (
        generator == candidate
        or (
            candidate == "rescorla_wagner_model_free"
            and generator in (
                associative_generators-{"pearce_hall_model_free"}
            )
        )
    )
    observed_parameters = observed["state_simulation"]["parameters"]
    same_rate_semantics = (
        observed_parameters.get("associative_update", "legacy")
        == associative_update
    )
    if rate_field:
        # New conventions cannot reuse a legacy value trace, a different
        # quadrature grid, or a field with different physical units/gain.
        same_rate_semantics = same_rate_semantics and all((
            observed_parameters.get("belief_grid_shape") == int(belief_grid_shape),
            observed_parameters.get("associative_schema") == vlrate.SCHEMA,
            np.isclose(observed_parameters.get(
                "associative_reference_area_deg2", np.nan
            ), associative_reference_area_deg2),
            np.isclose(observed_parameters.get(
                "associative_max_rate_per_s", np.nan
            ), associative_max_rate_per_s),
            np.isclose(observed_parameters.get(
                "rw_initial_reward_rate_per_s", np.nan
            ), rw_initial_reward_rate_per_s),
            np.isclose(observed_parameters.get(
                "rw_eligibility_time_constant_sec", np.nan
            ), rw_eligibility_time_constant_sec),
            np.isclose(observed_parameters.get(
                "rw_refractory_period_sec", np.nan
            ), rw_refractory_period_sec),
            np.isclose(observed_parameters.get(
                "ph_initial_associability", np.nan
            ), ph_initial_associability),
            np.isclose(observed_parameters.get(
                "ph_outcome_interval_sec", np.nan
            ), ph_outcome_interval_sec),
            np.isclose(observed_parameters.get(
                "prior_sd_deg", np.nan
            ), prior_sd_deg),
            prior_type is None or observed_parameters.get("prior_type") == prior_type,
            np.isclose(observed_parameters.get(
                "value_difference_scale", np.nan
            ) if observed_parameters.get("value_difference_scale") is not None
                else np.nan, rw_value_difference_scale),
            observed_parameters.get("clip_value_difference") == bool(clip_value_difference),
            generator != "dual_timescale_prediction_error_model_free",
        ))
    if same_family and same_rw_parameters and same_rate_semantics:
        stored = np.asarray(
            observed["state_simulation"].get(
                "value_difference_evidence_left_minus_right"
            ), dtype=float,
        )
        if stored.shape == (n_trials, n_intervals):
            return stored.copy()

    geometry = environment["geometry"]
    grid_n = int(belief_grid_shape)
    half_range = float(geometry["normalized_unit_deg"])
    associative_candidate = candidate in {
        "rescorla_wagner_model_free", "pearce_hall_model_free",
        "dual_timescale_model_free",
    }
    axis = vlrate.grid_axis(
        grid_n, half_range,
        associative_update if associative_candidate else "legacy",
    )
    cell_area_deg2 = float(np.median(np.diff(axis)))**2
    eligibility_kernel_scale = (
        associative_reference_area_deg2/cell_area_deg2 if rate_field else 1.0
    )
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    if prior_type is None:
        prior_type = observed["state_simulation"]["parameters"].get(
            "prior_type", "gaussian"
        )
    prior, _ = _spatial_prior(
        grid, prior_type=prior_type, prior_sd_deg=prior_sd_deg
    )
    log_prior = np.log(np.clip(prior, 1e-300, None))
    evidence = np.full((n_trials, n_intervals), np.nan, dtype=float)
    reward_sigma = float(environment["parameters"]["reward_sigma_deg"])
    trial_threshold = np.asarray(
        environment.get(
            "trial_reward_threshold_points",
            np.full(
                n_trials,
                float(environment["parameters"]["reward_threshold_points"]),
            ),
        ), dtype=float,
    )
    reward_hz = float(environment["parameters"]["reward_update_hz"])
    reward_counts, reward_update_times = _reward_updates_per_state_step(
        n_intervals, dt, reward_hz
    )
    block_index = np.asarray(environment["reward_block_index"], dtype=int)
    event_times_by_trial = environment["reward_event_times_sec"]
    event_counts = np.asarray(environment["reward_event_count"], dtype=int)
    evaluation_position = (
        np.asarray(
            environment["reward_emission"]["reward_evaluation_position_deg"],
            dtype=float,
        ) if candidate == "ideal_observer" else None
    )
    closeness = np.asarray(
        environment["reward_emission"]["closeness"], dtype=float
    )
    minimum_width = 0.5*float(np.median(np.diff(axis)))

    sensory = None
    associative_candidate = candidate in {
        "rescorla_wagner_model_free", "pearce_hall_model_free",
        "dual_timescale_model_free",
    }
    pearce_hall_candidate = candidate == "pearce_hall_model_free"
    dual_candidate = candidate == "dual_timescale_model_free"
    if associative_candidate:
        stored_state = observed["state_simulation"]
        stored_mean = stored_state.get("sensory_target_mean_deg")
        stored_sd = stored_state.get("sensory_target_sd_deg")
        if stored_mean is not None and stored_sd is not None:
            sensory = {
                "posterior_mean_deg": np.asarray(stored_mean, dtype=float),
                "posterior_sd_deg": np.asarray(stored_sd, dtype=float),
            }
        else:
            state_parameters = observed["state_simulation"]["parameters"]
            sensory = _sm3_target_beliefs(
                targets, dt,
                state_parameters.get(
                    "trial_sensory_sd_typical_speed_deg",
                    rw_sensory_sd_typical_speed_deg,
                ),
                state_parameters.get(
                    "trial_beta_velocity", rw_sensory_beta_velocity
                ),
                rw_initial_sensory_sd_deg,
            )
        associative_shape, _, maximum_shape = vlrate.initial_field(
            prior, rw_initial_reward_rate_per_s, dt, dict(
                associative_update=associative_update,
                associative_reference_area_deg2=associative_reference_area_deg2,
                associative_max_rate_per_s=associative_max_rate_per_s,
            ),
        )
        if dual_candidate:
            dual_fast_alpha = float(dual_fast_learning_rate)
            dual_slow_alpha = float(dual_slow_learning_rate)
            dual_weight = float(dual_fast_weight)
            if not 0 <= dual_slow_alpha <= dual_fast_alpha <= 1:
                raise ValueError(
                    "dual replay rates must satisfy 0 <= slow <= fast <= 1"
                )
            if not 0 <= dual_weight <= 1:
                raise ValueError("dual replay fast weight must lie in [0, 1]")
            dual_fast_shape = associative_shape.copy()
            dual_slow_shape = associative_shape.copy()

            def effective_shape():
                return (
                    dual_weight*dual_fast_shape
                    +(1.0-dual_weight)*dual_slow_shape
                )
        else:
            def effective_shape():
                return associative_shape
        rw_associability = float(ph_initial_associability)

        def eligible_reward_probability(trace, duration, current_cue=None):
            if rate_field:
                expected_rate = float(np.sum(current_cue*effective_shape()))
                return float(1.0-np.exp(
                    -max(expected_rate, 0.0)*float(duration)
                ))
            trace_mass = float(np.sum(trace))
            if trace_mass <= 0:
                return 0.0
            expected_rate = float(np.sum(
                trace*(1.0 if rate_field else float(rw_initial_reward_rate_per_s))
                *effective_shape()
            )/trace_mass)
            return float(1.0-np.exp(
                -max(expected_rate, 0.0)*float(duration)
            ))
    else:
        cycle_log_belief = log_prior.copy()

    def scale_difference(raw, scale):
        value = float(raw)/float(scale)
        return float(np.clip(value, -1.0, 1.0)) if clip_value_difference else value

    for trial in range(n_trials):
        threshold = float(trial_threshold[trial])
        log_positive_threshold_mass = float(log_ndtr(
            threshold/float(threshold_sd_points)
        ))
        if candidate == "ideal_observer":
            if (
                bool(reset_ideal_at_reward_switch) and trial > 0
                and block_index[trial] != block_index[trial-1]
            ):
                cycle_log_belief = log_prior.copy()
            candidate_accumulator = np.zeros(len(grid), dtype=float)

            def current_belief():
                z = (
                    threshold-candidate_accumulator
                )/float(threshold_sd_points)
                return _normalize_log_belief(
                    cycle_log_belief+log_ndtr(z)-log_positive_threshold_mass
                )
        else:
            rw_trace = np.zeros(len(grid), dtype=float)
            rw_refractory_until = -np.inf

            def current_belief():
                shape = effective_shape()
                return shape/np.sum(shape)

            def process_unrewarded(start, stop, cue):
                nonlocal rw_trace, rw_refractory_until, rw_associability
                start = max(float(start), float(rw_refractory_until))
                if stop <= start:
                    return
                duration = float(stop)-start
                decay = np.exp(
                    -duration/float(rw_eligibility_time_constant_sec)
                )
                rw_trace = (
                    decay*rw_trace+(1.0-decay)*(cue*eligibility_kernel_scale)
                )
                if pearce_hall_candidate and ph_associability_rate > 0 and rate_field:
                    omission_surprise = eligible_reward_probability(
                        rw_trace, ph_outcome_interval_sec, cue
                    )
                if associative_update == "rate_shared":
                    predicted = float(np.sum(cue*effective_shape()))*duration
                else:
                    predicted = (
                        (1.0 if rate_field else float(rw_initial_reward_rate_per_s))
                        *effective_shape()*duration
                    )
                if dual_candidate:
                    dual_fast_shape[:] = np.clip(
                        dual_fast_shape-dual_fast_alpha*rw_trace*predicted,
                        1e-9, maximum_shape,
                    )
                    dual_slow_shape[:] = np.clip(
                        dual_slow_shape-dual_slow_alpha*rw_trace*predicted,
                        1e-9, maximum_shape,
                    )
                else:
                    associative_shape[:] = np.clip(
                        associative_shape
                        -float(rw_negative_learning_rate)*rw_associability
                        *rw_trace*predicted,
                        1e-9, maximum_shape,
                    )
                if pearce_hall_candidate and ph_associability_rate > 0:
                    if not rate_field:
                        omission_surprise = eligible_reward_probability(
                            rw_trace, ph_outcome_interval_sec, cue
                        )
                    adaptation = 1.0-np.exp(
                        -float(ph_associability_rate)*duration
                        /float(ph_outcome_interval_sec)
                    )
                    rw_associability += adaptation*(
                        omission_surprise-rw_associability
                    )

        trial_events = np.asarray(event_times_by_trial[trial], dtype=float)
        event_cursor = 0
        update_cursor = 0
        for step in range(n_intervals):
            belief = current_belief()
            if candidate == "ideal_observer":
                centers = targets[trial, step]
                widths = np.full(2, reward_sigma, dtype=float)
                scale = ideal_value_difference_scale
            else:
                centers = sensory["posterior_mean_deg"][trial, step]
                widths = (
                    sensory["posterior_sd_deg"][trial, step] if rate_field
                    else np.maximum(
                        sensory["posterior_sd_deg"][trial, step], minimum_width
                    )
                )
                scale = rw_value_difference_scale
            if associative_candidate:
                kernels = (
                    vlrate.gaussian_mass(grid, centers, widths, cell_area_deg2)
                    if rate_field
                    else _normalized_gaussian_location_kernel(grid, centers, widths)
                )
            else:
                # The ideal observer uses the physical Gaussian reward field,
                # whose peak and integral carry task meaning and must not be
                # normalized as a target-location posterior.
                kernels = np.exp(
                    -0.5*np.sum(
                        (grid[:, None, :]-centers[None, :, :])**2, axis=2
                    )/(widths[None, :]**2)
                )
            target_values = belief @ kernels
            if associative_candidate and rate_field:
                target_values = target_values/cell_area_deg2
            evidence[trial, step] = scale_difference(
                target_values[TLEFT]-target_values[TRIGHT], scale
            )

            current = int(states[trial, step])
            if candidate == "ideal_observer" and current != NONTRACKING:
                gaze = evaluation_position[trial, step]
                quality = float(closeness[trial, step])
                candidate_kernel = np.exp(
                    -0.5*np.sum((grid-gaze)**2, axis=1)/(reward_sigma**2)
                )
                candidate_points = quality*(
                    1.0
                    +(float(environment["parameters"]["reward_point_scalar"])-1.0)
                    *candidate_kernel
                )
            else:
                candidate_points = np.zeros(len(grid), dtype=float)

            if associative_candidate and current != NONTRACKING:
                center = sensory["posterior_mean_deg"][trial, step, current]
                width = float(sensory["posterior_sd_deg"][trial, step, current])
                log_cue = -0.5*np.sum((grid-center)**2, axis=1)/max(
                    width**2, 1e-12
                )
                log_cue -= np.max(log_cue)
                cue = np.exp(np.clip(log_cue, -745.0, 0.0))
                cue /= np.sum(cue)
                if rate_field:
                    cue = vlrate.gaussian_mass(
                        grid, center, width, cell_area_deg2
                    )
            else:
                cue = np.zeros(len(grid), dtype=float)

            count = int(reward_counts[step])
            step_times = reward_update_times[update_cursor:update_cursor+count]
            update_cursor += count
            n_events = int(event_counts[trial, step])
            if n_events > 1:
                raise NotImplementedError(
                    "best-case replay currently expects at most one reward per step"
                )
            event_time = None
            if n_events:
                event_time = float(trial_events[event_cursor])
                event_cursor += 1
            if candidate == "ideal_observer":
                if event_time is None:
                    candidate_accumulator += candidate_points*count
                else:
                    event_update = int(np.argmin(
                        np.abs(step_times-event_time)
                    ))+1
                    candidate_accumulator += candidate_points*event_update
                    z = (
                        candidate_accumulator-threshold
                    )/float(threshold_sd_points)
                    event_log_density = (
                        -0.5*z*z
                        -np.log(float(threshold_sd_points)*np.sqrt(2*np.pi))
                        -log_positive_threshold_mass
                    )
                    event_belief = _normalize_log_belief(
                        cycle_log_belief+event_log_density
                    )
                    cycle_log_belief = np.log(np.clip(
                        event_belief, 1e-300, None
                    ))
                    candidate_accumulator = candidate_points*(count-event_update)
            elif associative_candidate:
                start, stop = float(step)*dt, float(step+1)*dt
                if event_time is None:
                    process_unrewarded(start, stop, cue)
                else:
                    process_unrewarded(start, event_time, cue)
                    reward_surprise = (
                        1.0-eligible_reward_probability(
                            rw_trace, ph_outcome_interval_sec, cue
                        ) if pearce_hall_candidate else 0.0
                    )
                    if dual_candidate:
                        dual_fast_shape[:] = np.clip(
                            dual_fast_shape+dual_fast_alpha*rw_trace,
                            1e-9, maximum_shape,
                        )
                        dual_slow_shape[:] = np.clip(
                            dual_slow_shape+dual_slow_alpha*rw_trace,
                            1e-9, maximum_shape,
                        )
                    else:
                        associative_shape[:] = np.clip(
                            associative_shape
                            +float(rw_positive_learning_rate)*rw_associability
                            *rw_trace,
                            1e-9, maximum_shape,
                        )
                    if pearce_hall_candidate and ph_associability_rate > 0:
                        rw_associability += float(ph_associability_rate)*(
                            reward_surprise-rw_associability
                        )
                    rw_trace.fill(0.0)
                    rw_refractory_until = (
                        event_time+float(rw_refractory_period_sec)
                    )
                    process_unrewarded(event_time, stop, cue)
        if candidate == "ideal_observer":
            cycle_log_belief = np.log(np.clip(
                current_belief(), 1e-300, None
            ))
    return evidence


def _replay_change_point_evidence(
    observed, *, belief_grid_shape=41, prior_sd_deg=12.0,
    prior_type=None, threshold_sd_points=40.0,
    value_difference_scale=1.0, clip_value_difference=True,
    timing_sd_trials=0.0, shift_sigma_deg=0.0,
    sensory_sd_typical_speed_deg=2.0, sensory_beta_velocity=1.3,
    initial_sensory_sd_deg=1e-3,
):
    """Replay a Bayesian change-point candidate on one fixed history."""
    states = np.asarray(observed["state_simulation"]["states"], dtype=np.int8)
    state_parameters = observed["state_simulation"]["parameters"]
    environment = observed["environment"]
    targets = np.asarray(environment["target_position_deg"], dtype=float)
    n_trials, n_samples = states.shape
    n_intervals = n_samples-1
    dt = float(state_parameters["dt"])
    geometry = environment["geometry"]
    grid_n = int(belief_grid_shape)
    half_range = float(geometry["normalized_unit_deg"])
    axis = np.linspace(-half_range, half_range, grid_n)
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    if prior_type is None:
        prior_type = state_parameters.get("prior_type", "gaussian")
    prior, _ = _spatial_prior(
        grid, prior_type=prior_type, prior_sd_deg=prior_sd_deg
    )

    timing_sd = float(timing_sd_trials)
    shift_sigma = float(shift_sigma_deg)
    timing_bounds = CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS
    shift_bounds = CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG
    if not timing_bounds[0] <= timing_sd <= timing_bounds[1]:
        raise ValueError("timing_sd_trials is outside its configured bounds")
    if not shift_bounds[0] <= shift_sigma <= shift_bounds[1]:
        raise ValueError("shift_sigma_deg is outside its configured bounds")
    block_range = environment["parameters"].get("reward_block_length_range")
    if block_range is None:
        block_range = state_parameters.get("change_point_block_length_range")
    if block_range is None:
        raise ValueError("change-point replay needs a block-length range")
    minimum_block, task_maximum_block = map(int, block_range)
    if timing_sd == 0:
        run_maximum = task_maximum_block
        length_probability = np.zeros(run_maximum, dtype=float)
        length_probability[minimum_block-1:task_maximum_block] = 1.0/(
            task_maximum_block-minimum_block+1.0
        )
    else:
        run_maximum = max(
            task_maximum_block,
            int(np.ceil(task_maximum_block+6.0*timing_sd)),
        )
        lengths = np.arange(1, run_maximum+1, dtype=float)
        programmed = np.arange(
            minimum_block, task_maximum_block+1, dtype=float
        )
        z = (lengths[:, None]-programmed[None, :])/timing_sd
        length_probability = np.exp(-0.5*z*z).sum(axis=1)
        length_probability /= np.sum(length_probability)
    survival = np.cumsum(length_probability[::-1])[::-1]
    hazard = np.divide(
        length_probability, survival, out=np.zeros_like(length_probability),
        where=survival > 0,
    )
    hazard[-1] = 1.0

    minimum_shift = float(environment["parameters"]["reward_min_shift_deg"])
    radius = np.linalg.norm(grid, axis=1)
    allowed = np.flatnonzero(
        (radius >= float(environment["parameters"]["reward_min_radius_deg"]))
        &(radius <= float(environment["parameters"]["reward_max_radius_deg"]))
    )
    transition = np.zeros((len(grid), len(grid)), dtype=np.float32)
    for old_index, old_center in enumerate(grid):
        displacement = np.linalg.norm(grid[allowed]-old_center, axis=1)
        if shift_sigma == 0:
            valid = allowed[displacement >= minimum_shift]
            if not len(valid):
                valid = allowed
            transition[old_index, valid] = 1.0/len(valid)
        else:
            weight = expit((displacement-minimum_shift)/shift_sigma)
            weight /= np.sum(weight)
            transition[old_index, allowed] = weight

    sensory_mean = observed["state_simulation"].get("sensory_target_mean_deg")
    sensory_sd = observed["state_simulation"].get("sensory_target_sd_deg")
    if sensory_mean is None or sensory_sd is None:
        sensory = _sm3_target_beliefs(
            targets, dt,
            state_parameters.get(
                "trial_sensory_sd_typical_speed_deg",
                sensory_sd_typical_speed_deg,
            ),
            state_parameters.get("trial_beta_velocity", sensory_beta_velocity),
            initial_sensory_sd_deg,
        )
        sensory_mean = sensory["posterior_mean_deg"]
        sensory_sd = sensory["posterior_sd_deg"]
    else:
        sensory_mean = np.asarray(sensory_mean, dtype=float)
        sensory_sd = np.asarray(sensory_sd, dtype=float)

    reward_sigma = float(environment["parameters"]["reward_sigma_deg"])
    point_scalar = float(environment["parameters"]["reward_point_scalar"])
    reward_duration = float(environment["parameters"]["reward_duration_sec"])
    reward_hz = float(environment["parameters"]["reward_update_hz"])
    reward_counts, reward_update_times = _reward_updates_per_state_step(
        n_intervals, dt, reward_hz
    )
    thresholds = np.asarray(
        environment.get(
            "trial_reward_threshold_points",
            np.full(n_trials, environment["parameters"]["reward_threshold_points"]),
        ), dtype=float,
    )
    event_times_by_trial = environment["reward_event_times_sec"]
    event_counts = np.asarray(environment["reward_event_count"], dtype=int)
    closeness = np.asarray(
        environment["reward_emission"]["closeness"], dtype=float
    )
    scale = float(value_difference_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("value_difference_scale must be positive")

    joint = np.zeros((run_maximum, len(grid)), dtype=float)
    joint[0] = prior
    evidence = np.full((n_trials, n_intervals), np.nan, dtype=float)

    def advance(current_joint):
        predicted = np.zeros_like(current_joint)
        reset = np.sum(hazard[:, None]*current_joint, axis=0)
        predicted[1:] = (1.0-hazard[:-1, None])*current_joint[:-1]
        predicted[0] = reset @ transition
        return predicted/np.sum(predicted)

    def update_joint(current_joint, log_likelihood):
        log_weight = np.log(np.clip(current_joint, 1e-300, None))
        log_weight += np.asarray(log_likelihood)[None, :]
        log_weight -= np.max(log_weight)
        posterior = np.exp(np.clip(log_weight, -745.0, 0.0))
        return posterior/np.sum(posterior)

    for trial in range(n_trials):
        if trial:
            joint = advance(joint)
        threshold = float(thresholds[trial])
        positive_mass = float(log_ndtr(threshold/float(threshold_sd_points)))
        accumulator = np.zeros(len(grid), dtype=float)
        reward_on_until = -np.inf
        event_cursor = 0
        update_cursor = 0
        trial_events = np.asarray(event_times_by_trial[trial], dtype=float)
        for step in range(n_intervals):
            step_start = float(step)*dt
            forced = step_start < reward_on_until
            if forced:
                belief = np.sum(joint, axis=0)
            else:
                z = (threshold-accumulator)/float(threshold_sd_points)
                spatial_log = (
                    np.log(np.clip(np.sum(joint, axis=0), 1e-300, None))
                    +log_ndtr(z)-positive_mass
                )
                belief = _normalize_log_belief(spatial_log)
            target_values = np.empty(2, dtype=float)
            for target_index in (TLEFT, TRIGHT):
                kernel = _expected_gaussian_reward_kernel(
                    grid, sensory_mean[trial, step, target_index],
                    sensory_sd[trial, step, target_index], reward_sigma,
                )
                target_values[target_index] = belief @ kernel
            delta = (target_values[TLEFT]-target_values[TRIGHT])/scale
            evidence[trial, step] = (
                np.clip(delta, -1.0, 1.0)
                if clip_value_difference else delta
            )

            current = int(states[trial, step])
            if current != NONTRACKING:
                kernel = _expected_gaussian_reward_kernel(
                    grid, sensory_mean[trial, step, current],
                    sensory_sd[trial, step, current], reward_sigma,
                )
                quality = float(closeness[trial, step])
                candidate_points = quality*(1.0+(point_scalar-1.0)*kernel)
            else:
                candidate_points = np.zeros(len(grid), dtype=float)

            count = int(reward_counts[step])
            step_times = reward_update_times[update_cursor:update_cursor+count]
            update_cursor += count
            n_events = int(event_counts[trial, step])
            if n_events > 1:
                raise NotImplementedError(
                    "change-point replay expects at most one event per step"
                )
            if not n_events:
                accumulator += candidate_points*count
                continue
            event_time = float(trial_events[event_cursor])
            event_cursor += 1
            event_update = int(np.argmin(np.abs(step_times-event_time)))+1
            accumulator += candidate_points*event_update
            z = (accumulator-threshold)/float(threshold_sd_points)
            event_log_density = (
                -0.5*z*z
                -np.log(float(threshold_sd_points)*np.sqrt(2*np.pi))
                -positive_mass
            )
            joint = update_joint(joint, event_log_density)
            accumulator = candidate_points*(count-event_update)
            reward_on_until = event_time+reward_duration
        if float(n_intervals)*dt >= reward_on_until:
            z = (threshold-accumulator)/float(threshold_sd_points)
            joint = update_joint(joint, log_ndtr(z)-positive_mass)
    return evidence


def _state_transition_nll(
    states, evidence_left_minus_right, *, dt,
    acquisition_rate_per_s, loss_rate_per_s, switch_rate_per_s,
    beta_acquisition_value, beta_loss_value, beta_switch_value,
    sensorimotor_latency_sec=0.2, likelihood="discrete",
):
    """Exact discrete-step competing-risk NLL for observed latent states."""
    likelihood = transition_likelihood.normalize_likelihood(likelihood)
    states = np.asarray(states, dtype=np.int8)
    evidence = np.asarray(evidence_left_minus_right, dtype=float)
    n_trials = states.shape[0]
    def trial_values(value, name):
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            array = np.full(n_trials, float(array))
        if array.shape != (n_trials,) or np.any(
            ~np.isfinite(array) | (array < 0)
        ):
            raise ValueError(f"{name} must be nonnegative scalar or trial vector")
        return array
    acquisition_rates = trial_values(
        acquisition_rate_per_s, "acquisition_rate_per_s"
    )
    loss_rates = trial_values(loss_rate_per_s, "loss_rate_per_s")
    switch_rates = trial_values(switch_rate_per_s, "switch_rate_per_s")
    latency_steps = max(int(round(float(sensorimotor_latency_sec)/float(dt))), 0)
    delayed = np.empty_like(evidence)
    if latency_steps:
        delayed[:, :latency_steps] = evidence[:, :1]
        delayed[:, latency_steps:] = evidence[:, :-latency_steps]
    else:
        delayed[:] = evidence
    total_nll = 0.0
    n_steps = 0
    for trial in range(states.shape[0]):
        for step in range(states.shape[1]-1):
            current, following = map(int, states[trial, step:step+2])
            delta = float(delayed[trial, step])
            if not np.isfinite(delta):
                continue
            if current == NONTRACKING:
                p_left = 1.0/(1.0+np.exp(-np.clip(
                    float(beta_acquisition_value)*delta, -50.0, 50.0
                )))
                rates = {
                    TLEFT: acquisition_rates[trial]*p_left,
                    TRIGHT: acquisition_rates[trial]*(1.0-p_left),
                }
            else:
                other = TRIGHT if current == TLEFT else TLEFT
                advantage = delta if other == TLEFT else -delta
                p_loss = 1.0/(1.0+np.exp(-np.clip(
                    float(beta_loss_value)*advantage, -50.0, 50.0
                )))
                rates = {
                    NONTRACKING: 2.0*loss_rates[trial]*p_loss,
                    other: switch_rates[trial]*np.exp(np.clip(
                        float(beta_switch_value)*advantage, -50.0, 50.0
                    )),
                }
            total_rate = float(sum(rates.values()))
            if likelihood == "event_exposure":
                destinations = np.asarray(list(rates))
                exit_rates = np.asarray(list(rates.values()), dtype=float)
                total_nll += float(transition_likelihood.conditional_event_exposure_nll(
                    exit_rates, ((destinations == following) & (following != current)).astype(float),
                    float(following == current), float(dt), normalize=False,
                    probability_floor=1e-300, maximum_integrated_hazard=None,
                    clip_survival=False,
                ))
                n_steps += 1
                continue
            if following == current:
                log_probability = -total_rate*float(dt)
            elif following in rates and total_rate > 0:
                event_probability = -np.expm1(-total_rate*float(dt))
                log_probability = (
                    np.log(max(event_probability, 1e-300))
                    +np.log(max(rates[following]/total_rate, 1e-300))
                )
            else:
                log_probability = np.log(1e-300)
            total_nll -= float(log_probability)
            n_steps += 1
    return {
        "total_nll": total_nll,
        "mean_nll": total_nll/max(n_steps, 1),
        "n_steps": n_steps,
    }


def _best_case_recovery_job(job):
    replicate, simulation_kwargs, association, replay_kwargs, learner_specs = job
    common = dict(simulation_kwargs)
    common.update({
        "seed": int(common.get("seed", 2026))+1000*replicate,
        "environment_seed": int(common.get("environment_seed", 2027))+1000*replicate,
        "reward_error_seed": int(common.get("reward_error_seed", 2028))+1000*replicate,
    })
    behavioral = {
        name: common[name] for name in (
            "n_trials", "trial_duration_sec", "dt",
            "acquisition_rate_per_s", "loss_rate_per_s", "switch_rate_per_s",
            "initial_tracking_probability",
            "initial_left_probability_given_tracking", "target_visibility",
            "seed", "environment_seed", "environment_kwargs",
            "reward_sensory_sd_deg", "reward_sigma_motor_deg",
            "reward_tracking_error_correlation_sec", "reward_error_seed",
            "condition_profile",
        ) if name in common
    }
    learner = dict(common)
    learner.pop("value_difference_scale", None)
    association_parameter_names = (
        "value_mean", "value_sd", "beta_acquisition_value",
        "beta_loss_value", "beta_switch_value",
    )
    missing_association = [
        name for name in association_parameter_names
        if name not in association
    ]
    if missing_association:
        raise KeyError(
            "association is missing simulator parameters: "
            f"{missing_association}"
        )
    learner.update({
        name: association[name] for name in association_parameter_names
    })
    ideal_kwargs = dict(learner)
    ideal_kwargs["value_difference_scale"] = float(
        replay_kwargs.get("ideal_value_difference_scale", 1.0)
    )
    candidate_names = tuple(learner_specs)
    rows = []
    for generating_model in candidate_names:
        if generating_model == "no_learning":
            observed = simulate_no_learning_closed_loop(**behavioral)
        elif generating_model == "ideal_observer":
            observed = simulate_ideal_learner_closed_loop(**ideal_kwargs)
        else:
            specification = learner_specs[generating_model]
            rates = specification["rates"]
            rw_kwargs = dict(learner)
            rw_kwargs.update({
                "value_difference_scale": float(
                    replay_kwargs.get("rw_value_difference_scale", 1.0)
                ),
                "rw_positive_learning_rate": float(rates[0]),
                "rw_negative_learning_rate": float(rates[1]),
            })
            if specification["family"] == "positive_event_accumulator":
                rw_kwargs.pop("rw_positive_learning_rate")
                rw_kwargs.pop("rw_negative_learning_rate")
                observed = simulate_positive_event_accumulator_closed_loop(
                    positive_learning_rate=float(rates[0]), **rw_kwargs
                )
            elif specification["family"] == "pearce_hall":
                rw_kwargs.pop("rw_positive_learning_rate")
                rw_kwargs.pop("rw_negative_learning_rate")
                observed = simulate_pearce_hall_closed_loop(
                    learning_rate_scale=float(rates[0]),
                    associability_rate=float(specification["eta"]),
                    initial_associability=float(
                        specification.get("initial_associability", 1.0)
                    ),
                    outcome_interval_sec=float(
                        specification.get("outcome_interval_sec", 1.0)
                    ),
                    **rw_kwargs,
                )
            else:
                rw_kwargs.pop("rw_positive_learning_rate")
                rw_kwargs.pop("rw_negative_learning_rate")
                observed = simulate_prediction_error_rw_closed_loop(
                    rw_learning_rate=float(rates[0]), **rw_kwargs
                )
        states = observed["state_simulation"]["states"]
        for candidate in candidate_names:
            if candidate not in {"no_learning", "ideal_observer"}:
                specification = learner_specs[candidate]
                candidate_family = (
                    "pearce_hall_model_free"
                    if specification["family"] == "pearce_hall"
                    else "rescorla_wagner_model_free"
                )
                rates = specification["rates"]
                candidate_replay = dict(replay_kwargs)
                candidate_replay.update({
                    "rw_positive_learning_rate": float(rates[0]),
                    "rw_negative_learning_rate": float(rates[1]),
                })
                if specification["family"] == "pearce_hall":
                    candidate_replay.update({
                        "ph_associability_rate": float(specification["eta"]),
                        "ph_initial_associability": float(
                            specification.get("initial_associability", 1.0)
                        ),
                        "ph_outcome_interval_sec": float(
                            specification.get("outcome_interval_sec", 1.0)
                        ),
                    })
            else:
                candidate_family = candidate
                candidate_replay = replay_kwargs
            evidence = _replay_value_evidence(
                observed, candidate_family, **candidate_replay
            )
            score = _state_transition_nll(
                states, evidence, dt=common["dt"],
                acquisition_rate_per_s=observed["state_simulation"][
                    "parameters"
                ].get(
                    "trial_acquisition_rate_per_s",
                    common["acquisition_rate_per_s"],
                ),
                loss_rate_per_s=observed["state_simulation"][
                    "parameters"
                ].get("trial_loss_rate_per_s", common["loss_rate_per_s"]),
                switch_rate_per_s=observed["state_simulation"][
                    "parameters"
                ].get(
                    "trial_switch_rate_per_s", common["switch_rate_per_s"]
                ),
                beta_acquisition_value=association["beta_acquisition_value"],
                beta_loss_value=association["beta_loss_value"],
                beta_switch_value=association["beta_switch_value"],
                sensorimotor_latency_sec=common.get(
                    "sensorimotor_latency_sec", 0.2
                ),
            )
            rows.append({
                "replicate": int(replicate),
                "generating_model": generating_model,
                "candidate_model": candidate,
                **score,
            })
    table = pd.DataFrame(rows)
    table["winner"] = False
    for _, indices in table.groupby("generating_model").groups.items():
        subset = table.loc[indices]
        winner = subset["total_nll"].idxmin()
        table.loc[winner, "winner"] = True
    return table


def simulate_best_case_model_recovery(
    *, simulation_kwargs, association,
    positive_event_learning_rate=0.75, rw_learning_rate=0.75,
    pearce_hall_variants=None,
    model_families=None,
    n_replicates=5, n_jobs=1, verbose=1,
    **replay_kwargs,
):
    """Best-case recovery across canonical and Pearce--Hall learners."""
    positive_alpha = float(positive_event_learning_rate)
    rw_alpha = float(rw_learning_rate)
    if not 0 <= positive_alpha <= 1 or not 0 <= rw_alpha <= 1:
        raise ValueError("learning rates must lie in [0, 1]")
    if pearce_hall_variants is None:
        pearce_hall_variants = {
            "pearce_hall_a050_e050": (0.5, 0.5),
            "pearce_hall_a050_e100": (0.5, 1.0),
            "pearce_hall_a100_e050": (1.0, 0.5),
            "pearce_hall_a100_e100": (1.0, 1.0),
        }
    learner_specs = {
        "no_learning": {"family": "no_learning", "rates": None},
        "ideal_observer": {"family": "ideal_observer", "rates": None},
        "positive_event_accumulator": {
            "family": "positive_event_accumulator",
            "rates": (positive_alpha, 0.0),
        },
        "rescorla_wagner_prediction_error": {
            "family": "rescorla_wagner_prediction_error",
            "rates": (rw_alpha, rw_alpha),
        },
    }
    for name, parameters in dict(pearce_hall_variants).items():
        if len(parameters) != 2:
            raise ValueError(
                "Each Pearce--Hall variant must be (alpha, eta)"
            )
        alpha, eta = map(float, parameters)
        if not 0 <= alpha <= 1 or not 0 <= eta <= 1:
            raise ValueError("Pearce--Hall alpha and eta must lie in [0, 1]")
        learner_specs[str(name)] = {
            "family": "pearce_hall", "rates": (alpha, alpha),
            "eta": eta, "initial_associability": 1.0,
            "outcome_interval_sec": 1.0,
        }
    family_aliases = {
        "no-learning": "no_learning", "no_learning": "no_learning",
        "none": "no_learning",
        "ideal": "ideal_observer", "ideal-observer": "ideal_observer",
        "ideal_observer": "ideal_observer",
        "positive-event": "positive_event_accumulator",
        "positive_event": "positive_event_accumulator",
        "positive-event-accumulator": "positive_event_accumulator",
        "positive_event_accumulator": "positive_event_accumulator",
        "rw": "rescorla_wagner_prediction_error",
        "rescorla-wagner": "rescorla_wagner_prediction_error",
        "rescorla_wagner": "rescorla_wagner_prediction_error",
        "rescorla-wagner-prediction-error": (
            "rescorla_wagner_prediction_error"
        ),
        "pearce-hall": "pearce_hall",
        "pearce_hall": "pearce_hall",
        "pierce-hall": "pearce_hall",
        "pierce_hall": "pearce_hall",
    }
    if model_families is not None:
        requested = (
            (model_families,)
            if isinstance(model_families, str)
            else tuple(model_families)
        )
        if not requested:
            raise ValueError(
                "model_families cannot be empty; use None for all families"
            )
        unknown = [
            name for name in requested
            if str(name).strip().lower() not in family_aliases
        ]
        if unknown:
            raise ValueError(f"unknown model families: {unknown}")
        selected_families = set(
            family_aliases[str(name).strip().lower()]
            for name in requested
        )
        learner_specs = {
            name: specification
            for name, specification in learner_specs.items()
            if (
                specification["family"] in selected_families
                or (
                    specification["family"] == "pearce_hall"
                    and "pearce_hall" in selected_families
                )
            )
        }
    if not learner_specs:
        raise ValueError("model_families selected no recovery models")
    jobs = [
        (
            replicate, dict(simulation_kwargs), dict(association),
            dict(replay_kwargs), dict(learner_specs),
        )
        for replicate in range(1, int(n_replicates)+1)
    ]
    if int(n_jobs) == 1:
        tables = []
        for index, job in enumerate(jobs, 1):
            tables.append(_best_case_recovery_job(job))
            if verbose:
                print(f"Best-case recovery replicates: {index}/{len(jobs)}")
    else:
        from joblib import Parallel, delayed
        tables = Parallel(
            n_jobs=int(n_jobs), prefer="processes", verbose=int(verbose)
        )(delayed(_best_case_recovery_job)(job) for job in jobs)
    table = pd.concat(tables, ignore_index=True)
    best = table.loc[table["winner"], [
        "replicate", "generating_model", "candidate_model"
    ]].rename(columns={"candidate_model": "selected_model"})
    confusion = pd.crosstab(
        best["generating_model"], best["selected_model"], normalize="index"
    )
    model_order = tuple(learner_specs)
    confusion = confusion.reindex(
        index=model_order, columns=model_order, fill_value=0.0
    )
    return {
        "scores": table, "selections": best, "confusion": confusion,
        "model_order": model_order,
        "model_families": model_families,
        "learner_specs": learner_specs,
        "model_labels": {
            "no_learning": "No learning",
            "ideal_observer": "Ideal",
            "positive_event_accumulator": (
                f"Positive-event accumulator (alpha+={positive_alpha:g})"
            ),
            "rescorla_wagner_prediction_error": (
                f"RW prediction error (alpha={rw_alpha:g})"
            ),
            **{
                name: (
                    "Pearce-Hall "
                    f"(alpha={spec['rates'][0]:g}, eta={spec['eta']:g})"
                )
                for name, spec in learner_specs.items()
                if spec["family"] == "pearce_hall"
            },
        },
    }


def plot_best_case_model_recovery(recovery, figsize=(12, 4.5)):
    """Plot recovery confusion and predictive NLL separation."""
    import matplotlib.pyplot as plt

    confusion = pd.DataFrame(recovery["confusion"])
    scores = pd.DataFrame(recovery["scores"]).copy()
    labels = dict(recovery.get("model_labels", {
        "no_learning": "No learning", "ideal_observer": "Ideal",
    }))
    order = list(recovery.get("model_order", confusion.index))
    figure, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    image = axes[0].imshow(confusion.to_numpy(), vmin=0, vmax=1, cmap="Blues")
    for row in range(len(order)):
        for column in range(len(order)):
            value = float(confusion.iloc[row, column])
            axes[0].text(
                column, row, f"{100*value:.0f}%", ha="center", va="center",
                color="white" if value > 0.55 else "black",
            )
    axes[0].set(
        xticks=range(len(order)), yticks=range(len(order)),
        xticklabels=[labels[x] for x in order],
        yticklabels=[labels[x] for x in order],
        xlabel="selected model", ylabel="generating model",
        title="Recovery confusion",
    )
    axes[0].tick_params(axis="x", rotation=25)
    figure.colorbar(image, ax=axes[0], label="selection probability")

    best_nll = scores.groupby(
        ["replicate", "generating_model"]
    )["mean_nll"].transform("min")
    scores["delta_nll_per_1000_steps"] = (
        scores["mean_nll"]-best_nll
    )*1000.0
    width = 0.8/max(len(order), 1)
    x = np.arange(len(order), dtype=float)
    for candidate_index, candidate in enumerate(order):
        means, errors = [], []
        for generator in order:
            values = scores.loc[
                (scores["generating_model"] == generator)
                &(scores["candidate_model"] == candidate),
                "delta_nll_per_1000_steps",
            ].to_numpy(float)
            means.append(float(np.mean(values)))
            errors.append(
                float(np.std(values, ddof=1)/np.sqrt(len(values)))
                if len(values) > 1 else 0.0
            )
        axes[1].bar(
            x+(candidate_index-(len(order)-1)/2)*width,
            means, width, yerr=errors,
            capsize=3, label=labels[candidate],
        )
    axes[1].set(
        xticks=x, xticklabels=[labels[x] for x in order],
        xlabel="generating model", ylabel="excess NLL / 1,000 steps",
        title="Predictive separation from best candidate",
    )
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(title="candidate", frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    return figure, axes


def plot_model_recovery_nll(
    recovery, *, exclude_models=(), figsize=(8.5, 4.5),
):
    """Plot candidate separation for a selected subset of recovery models.

    The best candidate among the retained models is the zero-NLL reference
    within every replicate and generating model. Excluded models are removed
    from both axes before that reference is calculated.
    """
    import matplotlib.pyplot as plt

    excluded = {str(value) for value in exclude_models}
    full_order = tuple(recovery.get(
        "model_order", recovery["confusion"].index
    ))
    order = [value for value in full_order if value not in excluded]
    if not order:
        raise ValueError("exclude_models removed every recovery model")
    scores = pd.DataFrame(recovery["scores"]).copy()
    scores = scores.loc[
        scores["generating_model"].isin(order)
        &scores["candidate_model"].isin(order)
    ].copy()
    if scores.empty:
        raise ValueError("no recovery scores remain after model exclusion")
    best_nll = scores.groupby(
        ["replicate", "generating_model"]
    )["mean_nll"].transform("min")
    scores["delta_nll_per_1000_steps"] = (
        scores["mean_nll"]-best_nll
    )*1000.0
    labels = dict(recovery.get("model_labels", {
        "no_learning": "No learning", "ideal_observer": "Ideal",
    }))

    figure, axis = plt.subplots(figsize=figsize, constrained_layout=True)
    width = 0.8/max(len(order), 1)
    x = np.arange(len(order), dtype=float)
    for candidate_index, candidate in enumerate(order):
        means, errors = [], []
        for generator in order:
            values = scores.loc[
                (scores["generating_model"] == generator)
                &(scores["candidate_model"] == candidate),
                "delta_nll_per_1000_steps",
            ].to_numpy(float)
            means.append(float(np.mean(values)))
            errors.append(
                float(np.std(values, ddof=1)/np.sqrt(len(values)))
                if len(values) > 1 else 0.0
            )
        axis.bar(
            x+(candidate_index-(len(order)-1)/2)*width,
            means, width, yerr=errors, capsize=3,
            label=labels.get(candidate, candidate),
        )
    axis.set(
        xticks=x,
        xticklabels=[labels.get(value, value) for value in order],
        xlabel="generating model",
        ylabel="excess NLL / 1,000 steps",
        title="Predictive separation among retained candidates",
    )
    axis.tick_params(axis="x", rotation=25)
    axis.legend(title="candidate", frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    return figure, axis


def _rw_parameter_recovery_job(job):
    (
        replicate, simulation_kwargs, association, true_rates,
        alpha_grid, optimizer_maxiter, optimizer_n_starts, replay_kwargs,
        recover_negative, fixed_alpha_negative, tie_learning_rates,
    ) = job
    from scipy.optimize import minimize, minimize_scalar

    common = dict(simulation_kwargs)
    common.update({
        "seed": int(common.get("seed", 2026))+1000*replicate,
        "environment_seed": int(common.get("environment_seed", 2027))+1000*replicate,
        "reward_error_seed": int(common.get("reward_error_seed", 2028))+1000*replicate,
        "rw_positive_learning_rate": float(true_rates[0]),
        "rw_negative_learning_rate": float(true_rates[1]),
        "value_difference_scale": float(
            replay_kwargs.get("rw_value_difference_scale", 1.0)
        ),
    })
    parameter_names = (
        "value_mean", "value_sd", "beta_acquisition_value",
        "beta_loss_value", "beta_switch_value",
    )
    common.update({name: association[name] for name in parameter_names})
    if tie_learning_rates:
        common.pop("rw_positive_learning_rate")
        common.pop("rw_negative_learning_rate")
        observed = simulate_prediction_error_rw_closed_loop(
            rw_learning_rate=float(true_rates[0]), **common
        )
        common["rw_positive_learning_rate"] = float(true_rates[0])
        common["rw_negative_learning_rate"] = float(true_rates[1])
    else:
        observed = simulate_model_free_rw_closed_loop(**common)
    states = observed["state_simulation"]["states"]
    generated_evidence = np.asarray(
        observed["state_simulation"][
            "value_difference_evidence_left_minus_right"
        ], dtype=float,
    )
    generated_absolute_evidence = np.abs(
        generated_evidence[np.isfinite(generated_evidence)]
    )
    likelihood_arguments = {
        "dt": common["dt"],
        "acquisition_rate_per_s": observed["state_simulation"][
            "parameters"
        ].get("trial_acquisition_rate_per_s", common["acquisition_rate_per_s"]),
        "loss_rate_per_s": observed["state_simulation"]["parameters"].get(
            "trial_loss_rate_per_s", common["loss_rate_per_s"]
        ),
        "switch_rate_per_s": observed["state_simulation"]["parameters"].get(
            "trial_switch_rate_per_s", common["switch_rate_per_s"]
        ),
        "beta_acquisition_value": association["beta_acquisition_value"],
        "beta_loss_value": association["beta_loss_value"],
        "beta_switch_value": association["beta_switch_value"],
        "sensorimotor_latency_sec": common.get(
            "sensorimotor_latency_sec", 0.2
        ),
    }
    cache = {}
    evaluations = []

    def evaluate(alpha_positive, alpha_negative, phase):
        alpha_positive = float(np.clip(alpha_positive, 0.0, 1.0))
        alpha_negative = float(np.clip(alpha_negative, 0.0, 1.0))
        key = (round(alpha_positive, 10), round(alpha_negative, 10))
        if key not in cache:
            arguments = dict(replay_kwargs)
            arguments.update({
                "rw_positive_learning_rate": alpha_positive,
                "rw_negative_learning_rate": alpha_negative,
            })
            evidence = _replay_value_evidence(
                observed, "rescorla_wagner_model_free", **arguments
            )
            score = _state_transition_nll(
                states, evidence, **likelihood_arguments
            )
            absolute_evidence = np.abs(evidence[np.isfinite(evidence)])
            score.update({
                "value_evidence_max_abs": float(np.max(absolute_evidence)),
                "value_evidence_p99_abs": float(np.quantile(
                    absolute_evidence, 0.99
                )),
                "value_evidence_fraction_at_boundary": float(np.mean(
                    np.isclose(
                        absolute_evidence, 1.0, rtol=0.0, atol=1e-12
                    )
                )),
                "value_evidence_fraction_beyond_boundary": float(np.mean(
                    absolute_evidence > 1.0
                )),
            })
            cache[key] = score
        score = cache[key]
        evaluations.append({
            "replicate": int(replicate),
            "true_alpha_positive": float(true_rates[0]),
            "true_alpha_negative": float(true_rates[1]),
            "alpha_positive": alpha_positive,
            "alpha_negative": alpha_negative,
            "total_nll": score["total_nll"],
            "mean_nll": score["mean_nll"],
            "n_steps": score["n_steps"],
            "value_evidence_max_abs": score["value_evidence_max_abs"],
            "value_evidence_p99_abs": score["value_evidence_p99_abs"],
            "value_evidence_fraction_at_boundary": score[
                "value_evidence_fraction_at_boundary"
            ],
            "value_evidence_fraction_beyond_boundary": score[
                "value_evidence_fraction_beyond_boundary"
            ],
            "phase": str(phase),
        })
        return float(score["total_nll"])

    grid_rows = []
    negative_grid = (
        np.asarray([np.nan], dtype=float) if tie_learning_rates else
        alpha_grid if recover_negative
        else np.asarray([fixed_alpha_negative], dtype=float)
    )
    for alpha_negative in negative_grid:
        for alpha_positive in alpha_grid:
            if tie_learning_rates:
                alpha_negative = alpha_positive
            value = evaluate(alpha_positive, alpha_negative, "grid")
            score = cache[(
                round(float(alpha_positive), 10),
                round(float(alpha_negative), 10),
            )]
            grid_rows.append({
                "replicate": int(replicate),
                "true_alpha_positive": float(true_rates[0]),
                "true_alpha_negative": float(true_rates[1]),
                "alpha_positive": float(alpha_positive),
                "alpha_negative": float(alpha_negative),
                "total_nll": value,
                "mean_nll": score["mean_nll"],
                "n_steps": score["n_steps"],
                "value_evidence_max_abs": score["value_evidence_max_abs"],
                "value_evidence_p99_abs": score["value_evidence_p99_abs"],
                "value_evidence_fraction_at_boundary": score[
                    "value_evidence_fraction_at_boundary"
                ],
                "value_evidence_fraction_beyond_boundary": score[
                    "value_evidence_fraction_beyond_boundary"
                ],
            })
    grid_table = pd.DataFrame(grid_rows).sort_values("total_nll")
    if recover_negative and not tie_learning_rates:
        starts = grid_table.head(max(int(optimizer_n_starts), 1))
        optimization_results = []
        for start in starts.itertuples(index=False):
            result = minimize(
                lambda pair: evaluate(pair[0], pair[1], "optimizer"),
                x0=np.asarray(
                    [start.alpha_positive, start.alpha_negative], dtype=float
                ),
                method="Powell", bounds=((0.0, 1.0), (0.0, 1.0)),
                options={
                    "maxiter": int(optimizer_maxiter),
                    "xtol": 1e-3, "ftol": 1e-9,
                },
            )
            optimization_results.append(result)
        best = min(
            optimization_results, key=lambda result: float(result.fun)
        )
        recovered_positive = float(best.x[0])
        recovered_negative = float(best.x[1])
        optimizer_n_evaluations = int(sum(
            result.nfev for result in optimization_results
        ))
        optimizer_n_starts_completed = len(optimization_results)
    else:
        best_grid = grid_table.iloc[0]
        grid_values = np.asarray(sorted(alpha_grid), dtype=float)
        grid_index = int(np.argmin(np.abs(
            grid_values-float(best_grid["alpha_positive"])
        )))
        lower = float(grid_values[max(grid_index-1, 0)])
        upper = float(grid_values[min(grid_index+1, len(grid_values)-1)])
        if lower == upper:
            lower, upper = 0.0, 1.0
        best = minimize_scalar(
            lambda value: evaluate(
                value, value if tie_learning_rates else fixed_alpha_negative,
                "optimizer",
            ),
            method="bounded", bounds=(lower, upper),
            options={
                "maxiter": int(optimizer_maxiter), "xatol": 1e-3,
            },
        )
        if float(best_grid["total_nll"]) <= float(best.fun):
            from scipy.optimize import OptimizeResult

            best = OptimizeResult(
                x=float(best_grid["alpha_positive"]),
                fun=float(best_grid["total_nll"]), success=True,
                message="Best regular-grid value retained",
                nfev=int(best.nfev),
            )
        recovered_positive = float(best.x)
        recovered_negative = (
            recovered_positive if tie_learning_rates
            else float(fixed_alpha_negative)
        )
        optimizer_n_evaluations = int(best.nfev)
        optimizer_n_starts_completed = 1
    recovered = {
        "replicate": int(replicate),
        "true_alpha_positive": float(true_rates[0]),
        "true_alpha_negative": float(true_rates[1]),
        "recovered_alpha_positive": recovered_positive,
        "recovered_alpha_negative": recovered_negative,
        "recovered_total_nll": float(best.fun),
        "optimizer_success": bool(best.success),
        "optimizer_message": str(best.message),
        "optimizer_n_evaluations": optimizer_n_evaluations,
        "optimizer_n_starts": optimizer_n_starts_completed,
        "negative_learning_rate_fixed": not bool(recover_negative),
        "learning_rates_tied": bool(tie_learning_rates),
        "generated_value_evidence_max_abs": float(np.max(
            generated_absolute_evidence
        )),
        "generated_value_evidence_p99_abs": float(np.quantile(
            generated_absolute_evidence, 0.99
        )),
        "generated_value_evidence_fraction_at_boundary": float(np.mean(
            np.isclose(
                generated_absolute_evidence, 1.0, rtol=0.0, atol=1e-12
            )
        )),
        "generated_value_evidence_fraction_beyond_boundary": float(np.mean(
            generated_absolute_evidence > 1.0
        )),
        "absolute_error_alpha_positive": abs(
            recovered_positive-float(true_rates[0])
        ),
        "absolute_error_alpha_negative": abs(
            recovered_negative-float(true_rates[1])
        ),
    }
    return grid_table, pd.DataFrame(evaluations), recovered


def recover_rw_learning_rates(
    *, simulation_kwargs, association, true_alpha_positive=0.75,
    true_alpha_negative=0.25, true_alpha_positive_values=None,
    alpha_grid=None, n_replicates=3,
    optimizer_maxiter=30, optimizer_n_starts=3,
    recover_negative=True, fixed_alpha_negative=None,
    tie_learning_rates=False,
    n_jobs=1, verbose=1,
    **replay_kwargs,
):
    """Recover associative learning rates from true latent transitions.

    Set ``tie_learning_rates=True`` for the canonical one-parameter
    prediction-error RW model, where alpha+ = alpha- = alpha.
    """
    if alpha_grid is None:
        alpha_grid = np.linspace(0.0, 1.0, 9)
    alpha_grid = np.unique(np.asarray(alpha_grid, dtype=float))
    if alpha_grid.size < 2 or np.any((alpha_grid < 0) | (alpha_grid > 1)):
        raise ValueError("alpha_grid needs at least two unique values in [0, 1]")
    if true_alpha_positive_values is None:
        true_positive_values = (float(true_alpha_positive),)
    else:
        true_positive_values = tuple(
            float(value) for value in true_alpha_positive_values
        )
    if (
        not true_positive_values
        or any(not 0 <= value <= 1 for value in true_positive_values)
    ):
        raise ValueError("true positive RW learning rates must lie in [0, 1]")
    tie_learning_rates = bool(tie_learning_rates)
    true_negative = float(true_alpha_negative)
    if not 0 <= true_negative <= 1:
        raise ValueError("true RW learning rates must lie in [0, 1]")
    recover_negative = bool(recover_negative)
    if tie_learning_rates:
        recover_negative = False
    if fixed_alpha_negative is None:
        fixed_alpha_negative = true_negative
    fixed_alpha_negative = float(fixed_alpha_negative)
    if not 0 <= fixed_alpha_negative <= 1:
        raise ValueError("fixed_alpha_negative must lie in [0, 1]")
    if not recover_negative and not tie_learning_rates and not np.isclose(
        fixed_alpha_negative, true_negative
    ):
        raise ValueError(
            "For best-case positive-rate recovery, fixed_alpha_negative "
            "must match the generating negative learning rate"
        )
    jobs = []
    for true_positive in true_positive_values:
        true_rates = (
            (true_positive, true_positive)
            if tie_learning_rates else (true_positive, true_negative)
        )
        for replicate in range(1, int(n_replicates)+1):
            jobs.append((
                replicate, dict(simulation_kwargs), dict(association),
                true_rates, alpha_grid.copy(), int(optimizer_maxiter),
                int(optimizer_n_starts), dict(replay_kwargs),
                recover_negative, fixed_alpha_negative, tie_learning_rates,
            ))
    if int(n_jobs) == 1:
        results = []
        for index, job in enumerate(jobs, 1):
            results.append(_rw_parameter_recovery_job(job))
            if verbose:
                print(f"RW parameter-recovery replicates: {index}/{len(jobs)}")
    else:
        from joblib import Parallel, delayed
        results = Parallel(
            n_jobs=int(n_jobs), prefer="processes", verbose=int(verbose)
        )(delayed(_rw_parameter_recovery_job)(job) for job in jobs)
    return {
        "grid_scores": pd.concat([value[0] for value in results], ignore_index=True),
        "evaluations": pd.concat([value[1] for value in results], ignore_index=True),
        "recovered": pd.DataFrame([value[2] for value in results]),
        "alpha_grid": alpha_grid,
        "true_alpha_positive_values": true_positive_values,
        "true_alpha_positive": (
            true_positive_values[0]
            if len(true_positive_values) == 1 else None
        ),
        "true_alpha_negative": true_negative,
        "recover_negative": recover_negative,
        "fixed_alpha_negative": fixed_alpha_negative,
        "tie_learning_rates": tie_learning_rates,
    }


def recover_prediction_error_rw_learning_rate(
    *, simulation_kwargs, association, true_learning_rate=0.75,
    true_learning_rate_values=None, clip_value_difference=False, **kwargs,
):
    """Recover the single shared alpha of prediction-error RW.

    Hard clipping defaults off because this is a within-model parameter-
    recovery analysis: clipping cannot improve cross-model comparability here
    and can erase precisely the high-alpha differences being recovered.  The
    setting is applied identically to generation and candidate replay.
    """
    simulation_arguments = dict(simulation_kwargs)
    simulation_arguments["clip_value_difference"] = bool(
        clip_value_difference
    )
    recovery = recover_rw_learning_rates(
        simulation_kwargs=simulation_arguments,
        association=association,
        true_alpha_positive=true_learning_rate,
        true_alpha_positive_values=true_learning_rate_values,
        true_alpha_negative=true_learning_rate,
        recover_negative=False,
        tie_learning_rates=True,
        clip_value_difference=bool(clip_value_difference),
        **kwargs,
    )
    recovery["clip_value_difference"] = bool(clip_value_difference)
    return recovery


def plot_rw_learning_rate_recovery(recovery, figsize=None):
    """Plot per-replicate alpha likelihood profiles/surfaces and optima."""
    import matplotlib.pyplot as plt

    grid_scores = pd.DataFrame(recovery["grid_scores"])
    recovered = pd.DataFrame(recovery["recovered"])
    replicates = tuple(sorted(grid_scores["replicate"].unique()))
    minimum_groups = ["true_alpha_positive", "replicate"]
    replicate_minimum = grid_scores.groupby(minimum_groups)[
        "mean_nll"
    ].transform("min")
    grid_scores["delta_nll_per_1000_steps"] = (
        grid_scores["mean_nll"]-replicate_minimum
    )*1000.0
    color_maximum = max(
        float(grid_scores["delta_nll_per_1000_steps"].max()), 1e-12
    )
    one_dimensional = not bool(recovery.get("recover_negative", True))
    tied = bool(recovery.get("tie_learning_rates", False))
    alpha_symbol = r"\alpha" if tied else r"\alpha_+"
    true_positive_values = tuple(sorted(
        grid_scores["true_alpha_positive"].unique()
    ))
    if one_dimensional and len(true_positive_values) > 1:
        import math

        panel_count = 1+len(true_positive_values)
        n_columns = 3
        n_rows = int(math.ceil(panel_count/n_columns))
        if figsize is None:
            figsize = (4.6*n_columns, 4.0*n_rows)
        figure, axes = plt.subplots(
            n_rows, n_columns, figsize=figsize,
            squeeze=False, constrained_layout=True,
        )
        flat_axes = axes.ravel()
        summary_axis = flat_axes[0]
        for replicate, rows in recovered.groupby("replicate"):
            rows = rows.sort_values("true_alpha_positive")
            summary_axis.plot(
                rows["true_alpha_positive"],
                rows["recovered_alpha_positive"],
                color="0.72", lw=1, alpha=0.8,
            )
            summary_axis.scatter(
                rows["true_alpha_positive"],
                rows["recovered_alpha_positive"],
                s=28, alpha=0.75,
            )
        recovery_summary = recovered.groupby("true_alpha_positive")[
            "recovered_alpha_positive"
        ].agg(["mean", "std", "count"]).reset_index()
        recovery_summary["sem"] = (
            recovery_summary["std"]
            /np.sqrt(recovery_summary["count"].clip(lower=1))
        ).fillna(0.0)
        summary_axis.errorbar(
            recovery_summary["true_alpha_positive"],
            recovery_summary["mean"], yerr=recovery_summary["sem"],
            color="black", marker="o", lw=2.2, capsize=3,
            label="mean ± SEM",
        )
        summary_axis.plot(
            [0, 1], [0, 1], ls="--", color="#00a65a",
            label="perfect recovery",
        )
        summary_axis.set(
            xlim=(0, 1), ylim=(0, 1),
            xlabel=rf"true ${alpha_symbol}$",
            ylabel=rf"recovered $\hat{{{alpha_symbol}}}$",
            title=("Prediction-error RW learning-rate recovery"
                   if tied else "Positive learning-rate recovery"),
        )
        summary_axis.legend(frameon=False)
        summary_axis.grid(alpha=0.2)

        for axis, true_positive in zip(
            flat_axes[1:], true_positive_values
        ):
            subset = grid_scores.loc[
                grid_scores["true_alpha_positive"] == true_positive
            ].copy()
            for replicate, rows in subset.groupby("replicate"):
                rows = rows.sort_values("alpha_positive")
                axis.plot(
                    rows["alpha_positive"],
                    rows["delta_nll_per_1000_steps"],
                    color="#6f87ad", alpha=0.35, lw=1,
                )
            average = subset.groupby("alpha_positive")[
                "delta_nll_per_1000_steps"
            ].mean()
            axis.plot(
                average.index, average.to_numpy(), color="#355c9a",
                marker="o", lw=2, label="mean likelihood",
            )
            estimates = recovered.loc[
                recovered["true_alpha_positive"] == true_positive,
                "recovered_alpha_positive",
            ].to_numpy(float)
            axis.scatter(
                estimates, np.zeros_like(estimates), marker="x", s=55,
                color="#e83e8c", label="recovered",
            )
            axis.axvline(
                true_positive, color="#00a65a", lw=2, ls="--",
                label="true",
            )
            axis.set(
                xlim=(0, 1), xlabel=rf"candidate ${alpha_symbol}$",
                ylabel="ΔNLL / 1,000 steps",
                title=(
                    rf"true $\alpha={true_positive:g}$"
                    if tied else
                    rf"true $\alpha_+={true_positive:g}$; $\alpha_-=0$"
                ),
            )
            axis.grid(alpha=0.2)
        flat_axes[1].legend(frameon=False)
        for axis in flat_axes:
            axis.spines[["top", "right"]].set_visible(False)
        for axis in flat_axes[panel_count:]:
            axis.set_visible(False)
        return figure, axes
    if figsize is None:
        figsize = (4.5*len(replicates), 4.2)
    figure, axes = plt.subplots(
        1, len(replicates), figsize=figsize,
        squeeze=False, constrained_layout=True,
    )
    color_images = []
    for axis, replicate in zip(axes[0], replicates):
        subset = grid_scores.loc[
            grid_scores["replicate"] == replicate
        ].copy()
        row = recovered.loc[recovered["replicate"] == replicate].iloc[0]
        if one_dimensional:
            subset = subset.sort_values("alpha_positive")
            axis.plot(
                subset["alpha_positive"],
                subset["delta_nll_per_1000_steps"],
                color="#355c9a", marker="o", label="grid likelihood",
            )
            axis.axvline(
                recovery["true_alpha_positive"], color="#00a65a",
                lw=2.5, ls="--", label="true",
            )
            axis.axvline(
                row["recovered_alpha_positive"], color="#e83e8c",
                lw=2.5, ls=":", label="recovered",
            )
            axis.set(
                xlim=(0, 1), xlabel=rf"${alpha_symbol}$",
                ylabel="grid ΔNLL / 1,000 steps",
                title=(
                    f"Replicate {replicate}; shared prediction-error alpha"
                    if tied else
                    f"Replicate {replicate}; "
                    rf"$\alpha_-={recovery['fixed_alpha_negative']:g}$"
                ),
            )
            axis.grid(alpha=0.2)
        else:
            surface = subset.pivot(
                index="alpha_negative", columns="alpha_positive",
                values="delta_nll_per_1000_steps",
            ).sort_index().sort_index(axis=1)
            image = axis.pcolormesh(
                surface.columns.to_numpy(float),
                surface.index.to_numpy(float), surface.to_numpy(float),
                shading="nearest", cmap="viridis", vmin=0.0,
                vmax=color_maximum,
            )
            color_images.append(image)
            axis.scatter(
                recovery["true_alpha_positive"],
                recovery["true_alpha_negative"], marker="+", s=180,
                linewidths=3, color="#00d084", label="true",
            )
            axis.scatter(
                row["recovered_alpha_positive"],
                row["recovered_alpha_negative"], marker="x", s=110,
                linewidths=2.5, color="#ff3b9d", label="recovered",
            )
            axis.set(
                xlim=(0, 1), ylim=(0, 1), xlabel=r"$\alpha_+$",
                ylabel=r"$\alpha_-$", title=f"Replicate {replicate}",
            )
        axis.legend(frameon=False)
        axis.spines[["top", "right"]].set_visible(False)
    if color_images:
        figure.colorbar(
            color_images[-1], ax=list(axes[0]), shrink=0.9,
            label="grid ΔNLL / 1,000 steps",
        )
    return figure, axes[0]


def _pearce_hall_parameter_recovery_job(job):
    (
        replicate, simulation_kwargs, association, true_alpha, true_eta,
        alpha_grid, eta_grid, replay_kwargs,
    ) = job
    common = dict(simulation_kwargs)
    common.update({
        "seed": int(common.get("seed", 2026))+1000*replicate,
        "environment_seed": (
            int(common.get("environment_seed", 2027))+1000*replicate
        ),
        "reward_error_seed": (
            int(common.get("reward_error_seed", 2028))+1000*replicate
        ),
        "value_difference_scale": float(
            replay_kwargs.get("rw_value_difference_scale", 1.0)
        ),
    })
    parameter_names = (
        "value_mean", "value_sd", "beta_acquisition_value",
        "beta_loss_value", "beta_switch_value",
    )
    common.update({name: association[name] for name in parameter_names})
    observed = simulate_pearce_hall_closed_loop(
        learning_rate_scale=float(true_alpha),
        associability_rate=float(true_eta),
        initial_associability=float(
            replay_kwargs.get("ph_initial_associability", 1.0)
        ),
        outcome_interval_sec=float(
            replay_kwargs.get("ph_outcome_interval_sec", 1.0)
        ),
        **common,
    )
    states = observed["state_simulation"]["states"]
    likelihood_arguments = {
        "dt": common["dt"],
        "acquisition_rate_per_s": observed["state_simulation"][
            "parameters"
        ].get("trial_acquisition_rate_per_s", common["acquisition_rate_per_s"]),
        "loss_rate_per_s": observed["state_simulation"]["parameters"].get(
            "trial_loss_rate_per_s", common["loss_rate_per_s"]
        ),
        "switch_rate_per_s": observed["state_simulation"]["parameters"].get(
            "trial_switch_rate_per_s", common["switch_rate_per_s"]
        ),
        "beta_acquisition_value": association["beta_acquisition_value"],
        "beta_loss_value": association["beta_loss_value"],
        "beta_switch_value": association["beta_switch_value"],
        "sensorimotor_latency_sec": common.get(
            "sensorimotor_latency_sec", 0.2
        ),
    }
    rows = []
    for candidate_alpha in alpha_grid:
        for candidate_eta in eta_grid:
            arguments = dict(replay_kwargs)
            arguments.update({
                "rw_positive_learning_rate": float(candidate_alpha),
                "rw_negative_learning_rate": float(candidate_alpha),
                "ph_associability_rate": float(candidate_eta),
            })
            evidence = _replay_value_evidence(
                observed, "pearce_hall_model_free", **arguments
            )
            score = _state_transition_nll(
                states, evidence, **likelihood_arguments
            )
            rows.append({
                "replicate": int(replicate),
                "true_alpha": float(true_alpha),
                "true_eta": float(true_eta),
                "candidate_alpha": float(candidate_alpha),
                "candidate_eta": float(candidate_eta),
                **score,
            })
    scores = pd.DataFrame(rows)
    best = scores.loc[scores["total_nll"].idxmin()]
    recovered = {
        "replicate": int(replicate),
        "true_alpha": float(true_alpha),
        "true_eta": float(true_eta),
        "recovered_alpha": float(best["candidate_alpha"]),
        "recovered_eta": float(best["candidate_eta"]),
        "absolute_error_alpha": abs(
            float(best["candidate_alpha"])-float(true_alpha)
        ),
        "absolute_error_eta": abs(
            float(best["candidate_eta"])-float(true_eta)
        ),
        "best_total_nll": float(best["total_nll"]),
    }
    return scores, recovered


def recover_pearce_hall_parameters(
    *, simulation_kwargs, association,
    true_alpha_values=(0.0, 0.25, 0.5, 0.75, 1.0),
    true_eta_values=(0.0, 0.25, 0.5, 0.75, 1.0),
    alpha_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
    eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
    n_replicates=3, n_jobs=1, verbose=1,
    clip_value_difference=False, **replay_kwargs,
):
    """Recover Pearce--Hall update scale and associability rate on a grid.

    Candidate alpha and eta use the same grids for every generated data set.
    Clipping defaults off so saturation cannot artificially flatten this
    within-model parameter-recovery surface.
    """
    true_alpha_values = np.unique(np.asarray(
        true_alpha_values, dtype=float
    ))
    true_eta_values = np.unique(np.asarray(true_eta_values, dtype=float))
    alpha_grid = np.unique(np.asarray(alpha_grid, dtype=float))
    eta_grid = np.unique(np.asarray(eta_grid, dtype=float))
    for name, values in (
        ("true_alpha_values", true_alpha_values),
        ("true_eta_values", true_eta_values),
        ("alpha_grid", alpha_grid), ("eta_grid", eta_grid),
    ):
        if values.size == 0 or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{name} must contain values in [0, 1]")
    simulation_arguments = dict(simulation_kwargs)
    simulation_arguments["clip_value_difference"] = bool(
        clip_value_difference
    )
    replay_arguments = dict(replay_kwargs)
    replay_arguments["clip_value_difference"] = bool(
        clip_value_difference
    )
    jobs = [
        (
            replicate, simulation_arguments, dict(association),
            float(true_alpha), float(true_eta), alpha_grid, eta_grid,
            replay_arguments,
        )
        for true_alpha in true_alpha_values
        for true_eta in true_eta_values
        for replicate in range(1, int(n_replicates)+1)
    ]
    if int(n_jobs) == 1:
        results = []
        for index, job in enumerate(jobs, 1):
            results.append(_pearce_hall_parameter_recovery_job(job))
            if verbose:
                print(
                    "Pearce-Hall recovery data sets: "
                    f"{index}/{len(jobs)}"
                )
    else:
        from joblib import Parallel, delayed
        results = Parallel(
            n_jobs=int(n_jobs), prefer="processes", verbose=int(verbose)
        )(
            delayed(_pearce_hall_parameter_recovery_job)(job)
            for job in jobs
        )
    return {
        "grid_scores": pd.concat(
            [result[0] for result in results], ignore_index=True
        ),
        "recovered": pd.DataFrame([result[1] for result in results]),
        "true_alpha_values": true_alpha_values,
        "true_eta_values": true_eta_values,
        "alpha_grid": alpha_grid, "eta_grid": eta_grid,
        "n_replicates": int(n_replicates),
        "clip_value_difference": bool(clip_value_difference),
    }


def plot_pearce_hall_parameter_recovery(
    recovery, figsize=(12.0, 8.5),
):
    """Plot mean recovered Pearce--Hall parameters and absolute errors."""
    import matplotlib.pyplot as plt

    recovered = pd.DataFrame(recovery["recovered"]).copy()
    summary = recovered.groupby(
        ["true_eta", "true_alpha"], sort=True
    ).agg(
        recovered_alpha=("recovered_alpha", "mean"),
        recovered_eta=("recovered_eta", "mean"),
        alpha_mae=("absolute_error_alpha", "mean"),
        eta_mae=("absolute_error_eta", "mean"),
    ).reset_index()
    true_alpha = np.asarray(recovery["true_alpha_values"], dtype=float)
    true_eta = np.asarray(recovery["true_eta_values"], dtype=float)
    panels = (
        ("recovered_alpha", r"mean recovered $\hat{\alpha}$", 0.0, 1.0),
        ("recovered_eta", r"mean recovered $\hat{\eta}$", 0.0, 1.0),
        ("alpha_mae", r"mean absolute error in $\alpha$", 0.0, None),
        ("eta_mae", r"mean absolute error in $\eta$", 0.0, None),
    )
    figure, axes = plt.subplots(
        2, 2, figsize=figsize, constrained_layout=True
    )
    for axis, (column, title, lower, upper) in zip(axes.ravel(), panels):
        matrix = summary.pivot(
            index="true_eta", columns="true_alpha", values=column
        ).reindex(index=true_eta, columns=true_alpha)
        maximum = upper
        if maximum is None:
            maximum = max(float(np.nanmax(matrix.to_numpy())), 1e-12)
        image = axis.imshow(
            matrix.to_numpy(), origin="lower", aspect="auto",
            extent=(true_alpha[0]-0.125, true_alpha[-1]+0.125,
                    true_eta[0]-0.125, true_eta[-1]+0.125),
            cmap="viridis", vmin=lower, vmax=maximum,
        )
        for row, eta in enumerate(true_eta):
            for column_index, alpha in enumerate(true_alpha):
                value = float(matrix.iloc[row, column_index])
                axis.text(
                    alpha, eta, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > 0.55*maximum else "black",
                )
        axis.set(
            xticks=true_alpha, yticks=true_eta,
            xlabel=r"true $\alpha$", ylabel=r"true $\eta$", title=title,
        )
        figure.colorbar(image, ax=axis, shrink=0.86)
    return figure, axes, summary


def plot_pearce_hall_parameter_recovery_diagnostics(
    recovery, figsize=(12.0, 8.5),
):
    """Show alpha and eta recovery separately, conditional on the other.

    The heatmap summary is useful for locating interactions, but it can hide
    whether either parameter is monotonically recoverable.  This diagnostic
    mirrors the RW schedule-recovery figure: the left column shows recovered
    values against their generating values and the right column shows mean
    absolute error.  Curves condition on the true value of the other
    Pearce--Hall parameter.
    """
    import matplotlib.pyplot as plt

    recovered = pd.DataFrame(recovery["recovered"]).copy()
    required = {
        "replicate", "true_alpha", "true_eta",
        "recovered_alpha", "recovered_eta",
    }
    missing = required.difference(recovered.columns)
    if missing:
        raise KeyError(
            "Pearce-Hall recovery table is missing: "
            + ", ".join(sorted(missing))
        )
    recovered["alpha_error"] = (
        recovered["recovered_alpha"]-recovered["true_alpha"]
    )
    recovered["eta_error"] = (
        recovered["recovered_eta"]-recovered["true_eta"]
    )
    summary = recovered.groupby(
        ["true_alpha", "true_eta"], sort=True
    ).agg(
        recovered_alpha_mean=("recovered_alpha", "mean"),
        recovered_alpha_sd=("recovered_alpha", "std"),
        alpha_mae=("alpha_error", lambda value: np.mean(np.abs(value))),
        recovered_eta_mean=("recovered_eta", "mean"),
        recovered_eta_sd=("recovered_eta", "std"),
        eta_mae=("eta_error", lambda value: np.mean(np.abs(value))),
        n_replicates=("replicate", "count"),
    ).reset_index()
    divisor = np.sqrt(summary["n_replicates"].clip(lower=1))
    summary["recovered_alpha_sem"] = (
        summary["recovered_alpha_sd"]/divisor
    ).fillna(0.0)
    summary["recovered_eta_sem"] = (
        summary["recovered_eta_sd"]/divisor
    ).fillna(0.0)

    figure, axes = plt.subplots(
        2, 2, figsize=figsize, constrained_layout=True
    )
    identity = np.linspace(0.0, 1.0, 101)
    axes[0, 0].plot(
        identity, identity, color="0.35", ls="--", lw=1.5,
        label="perfect recovery",
    )
    eta_values = np.sort(summary["true_eta"].unique())
    eta_colors = plt.cm.viridis(np.linspace(0.08, 0.88, len(eta_values)))
    for color, true_eta in zip(eta_colors, eta_values):
        rows = summary.loc[
            np.isclose(summary["true_eta"], true_eta)
        ].sort_values("true_alpha")
        label = rf"true $\eta={true_eta:g}$"
        axes[0, 0].errorbar(
            rows["true_alpha"], rows["recovered_alpha_mean"],
            yerr=rows["recovered_alpha_sem"], marker="o", lw=2,
            capsize=3, color=color, label=label,
        )
        axes[0, 1].plot(
            rows["true_alpha"], rows["alpha_mae"],
            marker="o", lw=2, color=color, label=label,
        )

    axes[1, 0].plot(
        identity, identity, color="0.35", ls="--", lw=1.5,
        label="perfect recovery",
    )
    alpha_values = np.sort(summary["true_alpha"].unique())
    alpha_colors = plt.cm.plasma(np.linspace(0.08, 0.88, len(alpha_values)))
    for color, true_alpha in zip(alpha_colors, alpha_values):
        rows = summary.loc[
            np.isclose(summary["true_alpha"], true_alpha)
        ].sort_values("true_eta")
        label = rf"true $\alpha={true_alpha:g}$"
        axes[1, 0].errorbar(
            rows["true_eta"], rows["recovered_eta_mean"],
            yerr=rows["recovered_eta_sem"], marker="o", lw=2,
            capsize=3, color=color, label=label,
        )
        axes[1, 1].plot(
            rows["true_eta"], rows["eta_mae"],
            marker="o", lw=2, color=color, label=label,
        )

    axes[0, 0].set(
        xlim=(0, 1), ylim=(0, 1), xlabel=r"true $\alpha$",
        ylabel=r"recovered $\hat{\alpha}$ (mean $\pm$ SEM)",
        title=r"$\alpha$ recovery at each true $\eta$",
    )
    axes[0, 1].set(
        xlim=(0, 1), ylim=(0, None), xlabel=r"true $\alpha$",
        ylabel="mean absolute error",
        title=r"$\alpha$ recovery error",
    )
    axes[1, 0].set(
        xlim=(0, 1), ylim=(0, 1), xlabel=r"true $\eta$",
        ylabel=r"recovered $\hat{\eta}$ (mean $\pm$ SEM)",
        title=r"$\eta$ recovery at each true $\alpha$",
    )
    axes[1, 1].set(
        xlim=(0, 1), ylim=(0, None), xlabel=r"true $\eta$",
        ylabel="mean absolute error",
        title=r"$\eta$ recovery error",
    )
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].legend(frameon=False, fontsize=8)
    return figure, axes, summary


def summarize_rw_schedule_recovery(recoveries):
    """Summarize shared-alpha recovery across reward-switch schedules."""
    rows = []
    for schedule, recovery in dict(recoveries).items():
        table = pd.DataFrame(recovery["recovered"]).copy()
        table["schedule"] = str(schedule)
        table["true_alpha"] = table["true_alpha_positive"].astype(float)
        table["recovered_alpha"] = table[
            "recovered_alpha_positive"
        ].astype(float)
        table["error"] = table["recovered_alpha"]-table["true_alpha"]
        rows.append(table)
    combined = pd.concat(rows, ignore_index=True)
    summary = combined.groupby(
        ["schedule", "true_alpha"], sort=False
    ).agg(
        recovered_mean=("recovered_alpha", "mean"),
        recovered_sd=("recovered_alpha", "std"),
        bias=("error", "mean"),
        mean_absolute_error=("error", lambda value: np.mean(np.abs(value))),
        root_mean_squared_error=(
            "error", lambda value: np.sqrt(np.mean(np.square(value)))
        ),
        n_replicates=("replicate", "count"),
    ).reset_index()
    summary["recovered_sem"] = (
        summary["recovered_sd"]
        /np.sqrt(summary["n_replicates"].clip(lower=1))
    ).fillna(0.0)
    return summary


def plot_rw_schedule_recovery_comparison(
    recoveries, *, labels=None, figsize=(12.0, 4.5),
):
    """Compare prediction-error RW alpha recovery across task schedules."""
    import matplotlib.pyplot as plt

    summary = summarize_rw_schedule_recovery(recoveries)
    labels = {} if labels is None else dict(labels)
    schedules = tuple(dict(recoveries))
    colors = plt.cm.viridis(np.linspace(0.12, 0.85, len(schedules)))
    figure, axes = plt.subplots(
        1, 2, figsize=figsize, constrained_layout=True
    )
    axes[0].plot(
        [0, 1], [0, 1], color="0.35", ls="--", lw=1.5,
        label="perfect recovery",
    )
    for color, schedule in zip(colors, schedules):
        rows = summary.loc[summary["schedule"] == schedule].sort_values(
            "true_alpha"
        )
        label = labels.get(schedule, schedule)
        axes[0].errorbar(
            rows["true_alpha"], rows["recovered_mean"],
            yerr=rows["recovered_sem"], marker="o", lw=2,
            capsize=3, color=color, label=label,
        )
        axes[1].plot(
            rows["true_alpha"], rows["mean_absolute_error"],
            marker="o", lw=2, color=color, label=label,
        )
    axes[0].set(
        xlim=(0, 1), ylim=(0, 1), xlabel=r"true $\alpha$",
        ylabel=r"recovered $\hat{\alpha}$ (mean ± SEM)",
        title="Learning-rate recovery",
    )
    axes[1].set(
        xlim=(0, 1), ylim=(0, None), xlabel=r"true $\alpha$",
        ylabel="mean absolute error", title="Recovery error",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    return figure, axes, summary


def _plot_simulated_belief_trial(
    result, trial, belief, *, title, selected_time_sec=None,
    figsize=(13.5, 8.0),
):
    """Shared plotting core for simulated trial and event inspectors."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    trial = int(trial)
    trial_index = 0 if trial == 0 else trial-1
    environment = result["environment"]
    state_simulation = result["state_simulation"]
    targets = np.asarray(
        environment["target_position_deg"][trial_index], dtype=float
    )
    gaze = np.asarray(
        environment["reward_emission"][
            "reward_evaluation_position_deg"
        ][trial_index], dtype=float,
    )
    time = np.asarray(state_simulation["time_sec"][:-1], dtype=float)
    n_steps = min(len(time), len(gaze), len(targets))
    time, gaze, targets = time[:n_steps], gaze[:n_steps], targets[:n_steps]
    center = np.asarray(
        environment["trial_reward_center_deg"][trial_index], dtype=float
    )
    reward_sigma = float(environment["parameters"]["reward_sigma_deg"])
    event_times = np.asarray(
        environment["reward_event_times_sec"][trial_index], dtype=float
    )
    grid_x = np.asarray(result["belief"]["grid_x_deg"], dtype=float)
    grid_y = np.asarray(result["belief"]["grid_y_deg"], dtype=float)
    belief = np.asarray(belief, dtype=float)
    if belief.shape != grid_x.shape or belief.shape != grid_y.shape:
        raise ValueError("belief shape does not match the simulation grid")
    total = float(np.nansum(belief))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("selected simulated belief is invalid")
    belief = belief/total
    peak = int(np.nanargmax(belief))
    peak_x = float(grid_x.ravel()[peak])
    peak_y = float(grid_y.ravel()[peak])

    figure = plt.figure(figsize=figsize, constrained_layout=True)
    layout = figure.add_gridspec(2, 2, width_ratios=(1.0, 1.35))
    belief_axis = figure.add_subplot(layout[0, 0])
    trajectory_axis = figure.add_subplot(layout[1, 0])
    x_axis = figure.add_subplot(layout[0, 1])
    y_axis = figure.add_subplot(layout[1, 1], sharex=x_axis)
    axes = np.asarray(
        [belief_axis, trajectory_axis, x_axis, y_axis], dtype=object
    )

    image = belief_axis.imshow(
        belief,
        extent=[grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()],
        origin="lower", aspect="equal", cmap="magma",
    )
    belief_axis.scatter(
        peak_x, peak_y, marker="X", s=105, color="#00E5FF",
        edgecolor="black", linewidth=.8, label="belief MAP",
    )
    for axis in (belief_axis, trajectory_axis):
        axis.scatter(
            center[0], center[1], marker="+", s=155, color="#00A65A",
            linewidth=2.4, label="reward center",
        )
        axis.add_patch(Circle(
            center, reward_sigma, fill=False, edgecolor="#00A65A",
            linestyle="--", linewidth=1.3, alpha=.9,
        ))
    belief_axis.set(
        xlabel="horizontal position (deg)",
        ylabel="vertical position (deg)", title="Spatial belief",
    )
    belief_axis.legend(frameon=False, fontsize=8)
    figure.colorbar(image, ax=belief_axis, shrink=.78, label="belief mass")

    specifications = (
        (targets[:, TLEFT], "#E69F00", "target left", .90),
        (targets[:, TRIGHT], "#0072B2", "target right", .90),
        (gaze, "#009E73", "simulated gaze", .30),
    )
    for positions, color, label, trace_alpha in specifications:
        trajectory_axis.plot(
            positions[:, 0], positions[:, 1], color=color,
            lw=1.5, alpha=trace_alpha, label=label,
        )
        x_axis.plot(
            time, positions[:, 0], color=color, lw=1.5,
            alpha=trace_alpha, label=label,
        )
        y_axis.plot(
            time, positions[:, 1], color=color, lw=1.5,
            alpha=trace_alpha, label=label,
        )
    trajectory_axis.set(
        xlabel="horizontal position (deg)",
        ylabel="vertical position (deg)", title="2D trial trajectory",
    )
    trajectory_axis.set_aspect("equal", adjustable="box")
    trajectory_axis.legend(frameon=False, fontsize=8, ncol=2)
    x_axis.axhline(center[0], color="#00A65A", ls=":", lw=1)
    y_axis.axhline(center[1], color="#00A65A", ls=":", lw=1)
    for event_time in event_times:
        x_axis.axvline(event_time, color="#CC79A7", lw=.75, alpha=.35)
        y_axis.axvline(event_time, color="#CC79A7", lw=.75, alpha=.35)
    if selected_time_sec is not None:
        selected_time_sec = float(selected_time_sec)
        for axis in (x_axis, y_axis):
            axis.axvline(selected_time_sec, color="#D55E00", lw=2.0)
        valid = np.all(np.isfinite(gaze), axis=1)
        if np.any(valid):
            valid_indices = np.flatnonzero(valid)
            point = valid_indices[np.argmin(
                np.abs(time[valid_indices]-selected_time_sec)
            )]
            if abs(float(time[point])-selected_time_sec) <= .10:
                trajectory_axis.scatter(
                    gaze[point, 0], gaze[point, 1], s=115,
                    facecolor="#009E73", edgecolor="black", linewidth=1.8,
                    zorder=8, label="gaze at snapshot",
                )
    x_axis.set(
        ylabel="horizontal position (deg)", title="Horizontal trajectory",
    )
    y_axis.set(
        xlabel="time from trial onset (s)",
        ylabel="vertical position (deg)", title="Vertical trajectory",
    )
    x_axis.legend(frameon=False, fontsize=8, ncol=2)
    for axis in axes:
        axis.grid(alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(title, fontsize=12)
    return figure, axes


def plot_simulated_trial_belief(result, trial, *, model_label=None):
    """Plot the initial or post-trial belief of a closed-loop simulation."""
    trial = int(trial)
    snapshots = result["belief"]["snapshots"].reset_index(drop=True)
    beliefs = np.asarray(result["belief"]["snapshot_beliefs"])
    if trial == 0:
        matches = snapshots.index[
            snapshots["phase"].astype(str).eq("initial")
        ].to_numpy(dtype=int)
        description = "Trial 0: before trial 1"
    else:
        matches = snapshots.index[
            snapshots["phase"].astype(str).eq("trial_end")
            & snapshots["trial"].astype(int).eq(trial)
        ].to_numpy(dtype=int)
        description = f"after trial {trial}"
    if len(matches) != 1:
        raise ValueError(f"no unique simulated belief exists for trial {trial}")
    if model_label is None:
        model_label = str(result.get("agent", "simulated learner"))
    return _plot_simulated_belief_trial(
        result, trial, beliefs[int(matches[0])],
        title=f"{model_label} — {description}",
    )


def plot_simulated_reward_event_belief(
    result, trial, event_in_trial, phase="pre_reward", *, model_label=None,
):
    """Plot a simulated belief immediately before or after one reward."""
    trial, event_in_trial = int(trial), int(event_in_trial)
    phase = str(phase)
    snapshots = result["belief"].get(
        "reward_event_snapshots", pd.DataFrame()
    ).reset_index(drop=True)
    beliefs = np.asarray(result["belief"].get(
        "reward_event_snapshot_beliefs", []
    ))
    matches = snapshots.index[
        snapshots["trial"].astype(int).eq(trial)
        & snapshots["event_in_trial"].astype(int).eq(event_in_trial)
        & snapshots["phase"].astype(str).eq(phase)
    ].to_numpy(dtype=int)
    if len(matches) != 1:
        raise ValueError(
            f"no unique {phase} snapshot for trial {trial}, "
            f"reward {event_in_trial}"
        )
    selected = snapshots.iloc[int(matches[0])]
    if model_label is None:
        model_label = str(result.get("agent", "simulated learner"))
    state = (
        "trial start" if event_in_trial == 0
        else "before reward" if phase == "pre_reward" else "after reward"
    )
    return _plot_simulated_belief_trial(
        result, trial, beliefs[int(matches[0])],
        selected_time_sec=float(selected["reward_time_sec"]),
        title=(f"{model_label} — trial {trial}, reward {event_in_trial}: "
               f"{state}"),
    )


def make_simulated_trial_belief_inspector(
    models, *, default_model=None, default_trial=1,
):
    """Create an interactive trial-level inspector for simulations."""
    import matplotlib.pyplot as plt
    import ipywidgets as widgets
    from IPython.display import display
    from vallearn_interactive import _IntegerNavigator

    models = dict(models)
    if not models:
        raise ValueError("models cannot be empty")
    names = list(models)
    if default_model not in models:
        default_model = names[0]

    def trials(name):
        snapshots = models[name]["belief"]["snapshots"]
        values = sorted(snapshots.loc[
            snapshots["phase"].astype(str).eq("trial_end"), "trial"
        ].astype(int).unique())
        return [0]+values

    model_control = widgets.Dropdown(
        options=names, value=default_model, description="Model:",
        layout=widgets.Layout(width="390px"),
    )
    trial = _IntegerNavigator(widgets, "Trial", trials(default_model))
    trial.set_values(trials(default_model), default_trial)
    output = widgets.Output()
    updating = {"active": False}

    def draw(*_):
        if updating["active"]:
            return
        trial.sync_buttons()
        with output:
            output.clear_output(wait=True)
            figure, _ = plot_simulated_trial_belief(
                models[model_control.value], trial.value,
                model_label=model_control.value,
            )
            display(figure)
            plt.close(figure)

    def change_model(change):
        if change.get("name") != "value":
            return
        updating["active"] = True
        trial.set_values(trials(change["new"]), trial.value)
        updating["active"] = False
        draw()

    model_control.observe(change_model, names="value")
    trial.control.observe(draw, names="value")
    container = widgets.VBox([
        widgets.HBox([model_control, trial.box]), output,
    ])
    display(container)
    draw()
    return container


def make_simulated_reward_event_inspector(
    models, *, default_model=None, default_trial=1,
    default_phase="pre_reward",
):
    """Create an interactive pre/post-reward inspector for simulations."""
    import matplotlib.pyplot as plt
    import ipywidgets as widgets
    from IPython.display import display
    from vallearn_interactive import _IntegerNavigator

    models = dict(models)

    def table(name):
        return models[name]["belief"].get(
            "reward_event_snapshots", pd.DataFrame()
        )

    models = {name: model for name, model in models.items() if len(table(name))}
    if not models:
        raise ValueError(
            "No simulation contains event snapshots; rerun it with "
            "store_reward_event_snapshots=True"
        )
    names = list(models)
    if default_model not in models:
        default_model = names[0]

    def trials(name):
        return sorted(table(name)["trial"].astype(int).unique())

    def events(name, trial_number):
        selected = table(name)
        selected = selected.loc[
            selected["trial"].astype(int).eq(int(trial_number))
            & selected["phase"].astype(str).eq("pre_reward"),
            "event_in_trial",
        ]
        return sorted(selected.astype(int).unique())

    model_control = widgets.Dropdown(
        options=names, value=default_model, description="Model:",
        layout=widgets.Layout(width="390px"),
    )
    trial = _IntegerNavigator(widgets, "Trial", trials(default_model))
    trial.set_values(trials(default_model), default_trial)
    reward = _IntegerNavigator(
        widgets, "Reward", events(default_model, trial.value)
    )
    phase = widgets.ToggleButtons(
        options=(("Before", "pre_reward"), ("After", "post_reward")),
        value=(default_phase if default_phase in {"pre_reward", "post_reward"}
               else "pre_reward"), description="Snapshot:",
    )
    output = widgets.Output()
    updating = {"active": False}

    def synchronize():
        trial.set_values(trials(model_control.value), trial.value)
        reward.set_values(
            events(model_control.value, trial.value), reward.value
        )
        phase.disabled = reward.value == 0
        if reward.value == 0:
            phase.value = "pre_reward"

    def draw(*_):
        if updating["active"]:
            return
        updating["active"] = True
        synchronize()
        updating["active"] = False
        with output:
            output.clear_output(wait=True)
            figure, _ = plot_simulated_reward_event_belief(
                models[model_control.value], trial.value, reward.value,
                phase.value, model_label=model_control.value,
            )
            display(figure)
            plt.close(figure)

    def change_model(*_):
        if updating["active"]:
            return
        updating["active"] = True
        synchronize()
        updating["active"] = False
        draw()

    def change_trial(*_):
        if updating["active"]:
            return
        updating["active"] = True
        synchronize()
        updating["active"] = False
        draw()

    model_control.observe(change_model, names="value")
    trial.control.observe(change_trial, names="value")
    reward.control.observe(draw, names="value")
    phase.observe(draw, names="value")
    container = widgets.VBox([
        widgets.HBox([model_control, trial.box]),
        widgets.HBox([reward.box, phase]), output,
    ])
    display(container)
    draw()
    return container


def _completed_bout_durations(states, dt, mode):
    """Return durations of bouts ending before the trial boundary."""
    states = np.asarray(states, dtype=np.int8)
    durations = []
    for trial_states in states:
        if mode == "target_identity":
            labels = trial_states
            eligible = lambda value: value in (TLEFT, TRIGHT)
        elif mode == "tracking":
            labels = trial_states != NONTRACKING
            eligible = bool
        elif mode == "nontracking":
            labels = trial_states == NONTRACKING
            eligible = bool
        else:
            raise ValueError("unknown bout mode")
        changes = np.flatnonzero(labels[1:] != labels[:-1])+1
        start = 0
        for stop in changes:
            value = labels[start]
            if eligible(value):
                durations.append((stop-start)*dt)
            start = stop
        # The final run is right-censored by trial termination and omitted.
    return np.asarray(durations, dtype=float)


def summarize_no_learning_closed_loop(result):
    """Validate occupancy, bouts, transitions, and reward statistics."""
    state_simulation = result["state_simulation"]
    environment = result["environment"]
    state_summary = summarize_no_learning_baseline(state_simulation)
    states = np.asarray(state_simulation["states"])
    dt = float(state_simulation["parameters"]["dt"])
    parameters = state_simulation["parameters"]
    bout_specs = (
        ("target identity", "target_identity",
         1/(parameters["loss_rate_per_s"]+parameters["switch_rate_per_s"])),
        ("tracking until loss", "tracking",
         1/parameters["loss_rate_per_s"]),
        ("nontracking", "nontracking",
         1/parameters["acquisition_rate_per_s"]),
    )
    bout_rows = []
    bout_samples = {}
    origins = states[:, :-1]
    destinations = states[:, 1:]
    identity_events = np.sum(
        ((origins == TLEFT) & (destinations != TLEFT)) |
        ((origins == TRIGHT) & (destinations != TRIGHT))
    )
    loss_events = np.sum(
        (origins != NONTRACKING) & (destinations == NONTRACKING)
    )
    acquisition_events = np.sum(
        (origins == NONTRACKING) & (destinations != NONTRACKING)
    )
    exposure_and_events = {
        "target_identity": (
            np.sum(origins != NONTRACKING)*dt, identity_events
        ),
        "tracking": (np.sum(origins != NONTRACKING)*dt, loss_events),
        "nontracking": (
            np.sum(origins == NONTRACKING)*dt, acquisition_events
        ),
    }
    for label, mode, expected in bout_specs:
        values = _completed_bout_durations(states, dt, mode)
        bout_samples[mode] = values
        exposure, n_events = exposure_and_events[mode]
        bout_rows.append({
            "bout": label,
            "expected_duration_sec": float(expected),
            "censor_adjusted_mean_sec": float(exposure/n_events),
            "completed_bout_mean_sec": float(np.mean(values)),
            "completed_bout_median_sec": float(np.median(values)),
            "n_completed_bouts": int(len(values)),
            "n_terminating_events": int(n_events),
        })
    bouts = pd.DataFrame(bout_rows)

    reward_event_count = np.asarray(
        environment.get("reward_event_count", environment["reward_event"]),
        dtype=int,
    )
    rewards_per_trial = reward_event_count.sum(axis=1)
    intervals = []
    event_times = environment.get("reward_event_times_sec")
    if event_times is None:
        event_times = [np.repeat(
            np.arange(reward_event_count.shape[1])*dt, row
        ) for row in reward_event_count]
    for times in event_times:
        times = np.asarray(times, dtype=float)
        if len(times) > 1:
            intervals.extend(np.diff(times))
    intervals = np.asarray(intervals, dtype=float)
    duration_min = states.shape[0]*parameters["trial_duration_sec"]/60
    reward_statistics = pd.Series({
        "n_rewards": int(reward_event_count.sum()),
        "rewards_per_min": float(reward_event_count.sum()/duration_min),
        "rewards_per_trial_mean": float(rewards_per_trial.mean()),
        "rewards_per_trial_median": float(np.median(rewards_per_trial)),
        "fraction_trials_rewarded": float(np.mean(rewards_per_trial > 0)),
        "within_trial_inter_reward_mean_sec": (
            float(intervals.mean()) if len(intervals) else np.nan
        ),
        "within_trial_inter_reward_median_sec": (
            float(np.median(intervals)) if len(intervals) else np.nan
        ),
        "mean_points_per_reward_update_when_tracking": float(
            environment["point_increment"].sum()
            / np.sum(
                np.asarray(environment["reward_updates_per_state_step"])[None, :]
                * (states[:, :-1] != NONTRACKING)
            )
        ),
    }, name="value")
    reward_emission = environment.get("reward_emission")
    if reward_emission is not None:
        tracking_error = np.asarray(
            reward_emission["tracking_error_distance_deg"], dtype=float
        )
        closeness = np.asarray(reward_emission["closeness"], dtype=float)
        reward_statistics.loc["tracking_error_mean_deg"] = float(
            np.nanmean(tracking_error)
        )
        reward_statistics.loc["tracking_error_median_deg"] = float(
            np.nanmedian(tracking_error)
        )
        reward_statistics.loc["tracking_closeness_mean"] = float(
            np.nanmean(closeness)
        )
    block_index = np.asarray(environment["reward_block_index"])
    reward_by_block = pd.DataFrame([
        {
            "block": int(block+1),
            "n_trials": int(np.sum(block_index == block)),
            "n_rewards": int(reward_event_count[block_index == block].sum()),
            "rewards_per_trial": float(
                reward_event_count[block_index == block].sum()
                /np.sum(block_index == block)
            ),
        }
        for block in np.unique(block_index)
    ])
    return {
        **state_summary,
        "bouts": bouts,
        "bout_samples": bout_samples,
        "reward_statistics": reward_statistics,
        "rewards_per_trial": rewards_per_trial,
        "reward_by_block": reward_by_block,
    }


def summarize_reward_learner_closed_loop(result):
    """Summarize any VL2 reward learner with the shared result schema."""
    states = np.asarray(result["state_simulation"]["states"], dtype=np.int8)
    environment = result["environment"]
    parameters = result["state_simulation"]["parameters"]
    dt = float(parameters["dt"])
    origins, destinations = states[:, :-1], states[:, 1:]
    transition_counts = np.zeros((3, 3), dtype=int)
    for origin in range(3):
        for destination in range(3):
            transition_counts[origin, destination] = int(np.sum(
                (origins == origin) & (destinations == destination)
            ))
    row_total = transition_counts.sum(axis=1, keepdims=True)
    transition_matrix = np.divide(
        transition_counts, row_total,
        out=np.zeros_like(transition_counts, dtype=float),
        where=row_total > 0,
    )
    occupancy = pd.Series(
        [np.mean(states == state) for state in range(3)],
        index=STATE_NAMES, name="probability",
    )

    reward_event_count = np.asarray(environment["reward_event_count"], dtype=int)
    rewards_per_trial = reward_event_count.sum(axis=1)
    intervals = np.concatenate([
        np.diff(np.asarray(times, dtype=float))
        for times in environment["reward_event_times_sec"] if len(times) > 1
    ]) if any(len(times) > 1 for times in environment["reward_event_times_sec"]) else np.empty(0)
    duration_min = states.shape[0]*float(parameters["trial_duration_sec"])/60
    tracking_mask = origins != NONTRACKING
    update_counts = np.asarray(
        environment["reward_updates_per_state_step"], dtype=float
    )[None, :]
    reward_statistics = pd.Series({
        "n_rewards": int(reward_event_count.sum()),
        "rewards_per_min": float(reward_event_count.sum()/duration_min),
        "rewards_per_trial_mean": float(np.mean(rewards_per_trial)),
        "rewards_per_trial_median": float(np.median(rewards_per_trial)),
        "fraction_trials_rewarded": float(np.mean(rewards_per_trial > 0)),
        "within_trial_inter_reward_mean_sec": (
            float(np.mean(intervals)) if len(intervals) else np.nan
        ),
        "within_trial_inter_reward_median_sec": (
            float(np.median(intervals)) if len(intervals) else np.nan
        ),
        "mean_points_per_reward_update_when_tracking": float(
            environment["point_increment"].sum()
            /np.sum(update_counts*tracking_mask)
        ),
    }, name="value")
    emission = environment["reward_emission"]
    reward_statistics.loc["tracking_error_mean_deg"] = float(np.nanmean(
        emission["tracking_error_distance_deg"]
    ))
    reward_statistics.loc["tracking_error_median_deg"] = float(np.nanmedian(
        emission["tracking_error_distance_deg"]
    ))
    reward_statistics.loc["tracking_closeness_mean"] = float(np.nanmean(
        emission["closeness"]
    ))

    closer = np.argmin(environment["target_reward_distance_deg"][:, :-1], axis=2)
    tracked_state = origins.copy()
    closer_fraction_by_trial = np.divide(
        np.sum((tracked_state == closer) & tracking_mask, axis=1),
        np.sum(tracking_mask, axis=1),
        out=np.full(states.shape[0], np.nan),
        where=np.sum(tracking_mask, axis=1) > 0,
    )
    snapshots = result["belief"]["snapshots"].copy()
    trial_end = snapshots.loc[snapshots["phase"] == "trial_end"].copy()
    trial_end["trial_within_reward_block"] = (
        trial_end.groupby("reward_block").cumcount()+1
    )
    block_index = np.asarray(environment["reward_block_index"], dtype=int)
    reward_by_block = pd.DataFrame([{
        "block": int(block+1),
        "n_trials": int(np.sum(block_index == block)),
        "n_rewards": int(reward_event_count[block_index == block].sum()),
        "rewards_per_trial": float(
            reward_event_count[block_index == block].sum()
            /np.sum(block_index == block)
        ),
        "mean_closer_tracking_fraction": float(np.nanmean(
            closer_fraction_by_trial[block_index == block]
        )),
        "final_map_error_deg": float(
            trial_end.loc[
                trial_end["reward_block"] == block+1, "map_error_deg"
            ].iloc[-1]
        ),
    } for block in np.unique(block_index)])
    return {
        "occupancy": occupancy,
        "transition_counts": transition_counts,
        "transition_matrix_observed": pd.DataFrame(
            transition_matrix, index=STATE_NAMES, columns=STATE_NAMES
        ),
        "reward_statistics": reward_statistics,
        "rewards_per_trial": rewards_per_trial,
        "closer_tracking_fraction_by_trial": closer_fraction_by_trial,
        "belief_snapshots": snapshots,
        "belief_trial_end": trial_end,
        "reward_by_block": reward_by_block,
    }


def summarize_simulated_conditions(result):
    """Summarize scheduled difficulty and realized behavior by condition."""
    state = result["state_simulation"]
    environment = result["environment"]
    states = np.asarray(state["states"], dtype=np.int8)
    parameters = state["parameters"]
    n_trials = states.shape[0]
    condition_index = np.asarray(environment["condition_index"], dtype=int)
    background = np.asarray(environment["background_noise_lvl"], dtype=float)
    visibility = np.asarray(environment["target_visibility"], dtype=float)
    thresholds = np.asarray(
        environment["trial_reward_threshold_points"], dtype=float
    )
    rewards = np.asarray(environment["reward_event_count"], dtype=int).sum(axis=1)

    def trial_parameter(name, fallback):
        value = np.asarray(parameters.get(name, fallback), dtype=float)
        if value.ndim == 0:
            value = np.full(n_trials, float(value))
        return value

    acquisition = trial_parameter(
        "trial_acquisition_rate_per_s", parameters["acquisition_rate_per_s"]
    )
    loss = trial_parameter(
        "trial_loss_rate_per_s", parameters["loss_rate_per_s"]
    )
    switch = trial_parameter(
        "trial_switch_rate_per_s", parameters["switch_rate_per_s"]
    )
    sensory = trial_parameter(
        "trial_sensory_sd_typical_speed_deg",
        parameters.get("reward_sensory_sd_deg", np.nan),
    )
    rows = []
    for condition in np.unique(condition_index):
        use = condition_index == condition
        sample_states = states[use, :-1]
        rows.append({
            "condition_index": int(condition),
            "condition_label": str(environment["condition_label"][np.flatnonzero(use)[0]]),
            "background_noise_lvl": float(background[use][0]),
            "target_visibility": float(visibility[use][0]),
            "n_trials": int(np.sum(use)),
            "reward_threshold_points": float(thresholds[use][0]),
            "sensory_sd_typical_speed_deg": float(np.mean(sensory[use])),
            "acquisition_rate_per_s": float(np.mean(acquisition[use])),
            "loss_rate_per_s": float(np.mean(loss[use])),
            "switch_rate_per_s": float(np.mean(switch[use])),
            "tracking_fraction": float(np.mean(sample_states != NONTRACKING)),
            "nontracking_fraction": float(np.mean(sample_states == NONTRACKING)),
            "rewards_per_trial": float(np.mean(rewards[use])),
        })
    return pd.DataFrame(rows).sort_values("condition_index").reset_index(drop=True)


def summarize_ideal_learner_closed_loop(result):
    """Compatibility alias for :func:`summarize_reward_learner_closed_loop`."""
    return summarize_reward_learner_closed_loop(result)


def belief_adaptation_by_block(
    result, error_threshold_deg=2.0, consecutive_trials=3,
    include_initial_block=False,
):
    """Return trials required for MAP error to settle after reward jumps.

    Adaptation is the first trial in a run of ``consecutive_trials`` trial-end
    MAP errors no larger than ``error_threshold_deg``. Blocks that never meet
    the criterion are retained with a missing adaptation time.
    """
    consecutive_trials = int(consecutive_trials)
    if consecutive_trials < 1:
        raise ValueError("consecutive_trials must be at least 1")
    threshold = float(error_threshold_deg)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("error_threshold_deg must be positive and finite")
    snapshots = result["belief"]["snapshots"]
    trial_end = snapshots.loc[snapshots["phase"] == "trial_end"].copy()
    trial_end["trial_within_reward_block"] = (
        trial_end.groupby("reward_block", sort=True).cumcount()+1
    )
    first_block = int(trial_end["reward_block"].min())
    rows = []
    for block, group in trial_end.groupby("reward_block", sort=True):
        if not include_initial_block and int(block) == first_block:
            continue
        group = group.sort_values("trial_within_reward_block")
        error = group["map_error_deg"].to_numpy(dtype=float)
        good = np.isfinite(error) & (error <= threshold)
        first = np.nan
        for start in range(max(len(good)-consecutive_trials+1, 0)):
            if np.all(good[start:start+consecutive_trials]):
                first = float(
                    group["trial_within_reward_block"].iloc[start]
                )
                break
        rows.append({
            "reward_block": int(block),
            "adaptation_trials": first,
            "criterion_reached": bool(np.isfinite(first)),
            "block_length_trials": int(len(group)),
            "final_map_error_deg": float(error[-1]),
        })
    return pd.DataFrame(rows)


def summarize_learner_strength_sweep(results):
    """Summarize paired simulations for any shared-schema reward learner."""
    rows = []
    for level, result in results.items():
        summary = summarize_reward_learner_closed_loop(result)
        simulation = result["state_simulation"]
        states = np.asarray(simulation["states"], dtype=np.int8)
        parameters = simulation["parameters"]
        directional_evidence = np.asarray(
            simulation.get(
                "value_difference_evidence_left_minus_right",
                np.full(
                    (
                        simulation["states"].shape[0],
                        simulation["states"].shape[1]-1,
                    ),
                    np.nan,
                ),
            ),
            dtype=float,
        )
        dt = float(parameters["dt"])
        origins, destinations = states[:, :-1], states[:, 1:]
        tracking = origins != NONTRACKING
        nontracking = ~tracking
        tracking_exposure = float(np.sum(tracking)*dt)
        nontracking_exposure = float(np.sum(nontracking)*dt)
        acquisitions = int(np.sum(
            nontracking & (destinations != NONTRACKING)
        ))
        losses = int(np.sum(
            tracking & (destinations == NONTRACKING)
        ))
        switches = int(np.sum(
            ((origins == TLEFT) & (destinations == TRIGHT))
            | ((origins == TRIGHT) & (destinations == TLEFT))
        ))
        identity_ends = losses+switches
        adaptation = belief_adaptation_by_block(result)
        rows.append({
            "strength": str(level),
            "rate_ratio_at_max_value": float(np.exp(
                parameters["beta_acquisition_value"]
            )),
            "rw_positive_learning_rate": (
                float(parameters["rw_positive_learning_rate"])
                if parameters.get("learner_mode") == "model-free-rw"
                else np.nan
            ),
            "rw_negative_learning_rate": (
                float(parameters["rw_negative_learning_rate"])
                if parameters.get("learner_mode") == "model-free-rw"
                else np.nan
            ),
            "value_evidence_abs_p90": float(np.nanquantile(
                np.abs(directional_evidence), 0.90
            )),
            "value_evidence_clipped_fraction": float(np.nanmean(
                np.abs(directional_evidence) >= 1.0-1e-12
            )),
            "rewards_per_min": float(
                summary["reward_statistics"]["rewards_per_min"]
            ),
            "rewards_per_trial": float(
                summary["reward_statistics"]["rewards_per_trial_mean"]
            ),
            "closer_tracking_fraction": float(np.nanmean(
                summary["closer_tracking_fraction_by_trial"]
            )),
            "tracking_occupancy": float(np.mean(states != NONTRACKING)),
            "nontracking_occupancy": float(np.mean(states == NONTRACKING)),
            "acquisition_hazard_per_s": (
                acquisitions/nontracking_exposure
                if nontracking_exposure > 0 else np.nan
            ),
            "loss_hazard_per_s": (
                losses/tracking_exposure if tracking_exposure > 0 else np.nan
            ),
            "switch_hazard_per_s": (
                switches/tracking_exposure if tracking_exposure > 0 else np.nan
            ),
            "target_identity_bout_sec": (
                tracking_exposure/identity_ends if identity_ends else np.nan
            ),
            "tracking_until_loss_bout_sec": (
                tracking_exposure/losses if losses else np.nan
            ),
            "nontracking_bout_sec": (
                nontracking_exposure/acquisitions if acquisitions else np.nan
            ),
            "mean_final_map_error_deg": float(
                summary["reward_by_block"]["final_map_error_deg"].mean()
            ),
            "mean_map_error_deg": float(
                summary["belief_trial_end"]["map_error_deg"].mean()
            ),
            "median_adaptation_trials": float(
                adaptation["adaptation_trials"].median()
                if len(adaptation) else np.nan
            ),
            "adaptation_success_fraction": float(
                adaptation["criterion_reached"].mean()
                if len(adaptation) else np.nan
            ),
        })
    return pd.DataFrame(rows).set_index("strength")


def summarize_ideal_strength_sweep(results):
    """Compatibility alias for :func:`summarize_learner_strength_sweep`."""
    return summarize_learner_strength_sweep(results)


def plot_learner_strength_sweep(
    results, no_learning_result=None, rolling_trials=10,
    order=("weak", "medium", "strong"),
    adaptation_error_deg=2.0, adaptation_consecutive_trials=3,
    agent_label=None,
):
    """Plot a shared panel suite for any VL2 learner strength sweep.

    ``results`` maps strength labels to closed-loop result objects following
    the common simulator schema. New panels added here therefore appear for
    every learner without model-specific plotting changes.
    """
    import matplotlib.pyplot as plt

    order = [level for level in order if level in results]
    if not order:
        raise ValueError("results contains none of the requested strengths")
    if agent_label is None:
        agents = {
            str(results[level].get("agent", "reward_learner"))
            for level in order
        }
        if len(agents) != 1:
            raise ValueError(
                "results contains multiple learner types; pass agent_label"
            )
        agent = agents.pop()
        agent_label = {
            "ideal_observer": "Ideal observer",
            "rescorla_wagner_model_free": "Model-free RW",
        }.get(agent, agent.replace("_", " ").title())
    table = summarize_learner_strength_sweep({
        level: results[level] for level in order
    })
    colors = {"weak": "#74a9cf", "medium": "#2b8cbe", "strong": "#045a8d"}
    layout = [
        ["tracking_time"]*3+["tracking_mean"]*3
        +["reward_time"]*3+["reward_mean"]*3,
        ["hazards"]*4+["occupancy"]*4+["bouts"]*4,
        ["map_error"]*8+["adaptation"]*4,
    ]
    figure, axes = plt.subplot_mosaic(
        layout, figsize=(18, 12), constrained_layout=True
    )

    for level in order:
        result = results[level]
        summary = summarize_reward_learner_closed_loop(result)
        closer = pd.Series(
            summary["closer_tracking_fraction_by_trial"]
        ).rolling(rolling_trials, min_periods=1, center=True).mean()
        rewards = pd.Series(summary["rewards_per_trial"]).rolling(
            rolling_trials, min_periods=1, center=True
        ).mean()
        trial = np.arange(1, len(closer)+1)
        axes["tracking_time"].plot(
            trial, closer, color=colors.get(level), label=level
        )
        axes["reward_time"].plot(
            trial, rewards, color=colors.get(level), label=level
        )
        trial_end = summary["belief_trial_end"].sort_values("trial")
        map_error = trial_end["map_error_deg"].rolling(
            rolling_trials, min_periods=1, center=True
        ).mean()
        axes["map_error"].plot(
            trial_end["trial"], map_error,
            color=colors.get(level), label=level,
        )

    no_learning_closer_mean = np.nan
    no_learning_rewards_mean = np.nan
    if no_learning_result is not None:
        no_summary = summarize_no_learning_closed_loop(no_learning_result)
        states = np.asarray(
            no_learning_result["state_simulation"]["states"], dtype=np.int8
        )[:, :-1]
        distance = np.asarray(
            no_learning_result["environment"]["target_reward_distance_deg"]
        )[:, :-1]
        closer = np.argmin(distance, axis=2)
        mask = states != NONTRACKING
        no_closer = np.divide(
            np.sum((states == closer) & mask, axis=1), np.sum(mask, axis=1),
            out=np.full(states.shape[0], np.nan),
            where=np.sum(mask, axis=1) > 0,
        )
        no_closer = pd.Series(no_closer).rolling(
            rolling_trials, min_periods=1, center=True
        ).mean()
        no_rewards = pd.Series(no_summary["rewards_per_trial"]).rolling(
            rolling_trials, min_periods=1, center=True
        ).mean()
        no_learning_closer_mean = float(np.nanmean(no_closer))
        no_learning_rewards_mean = float(np.mean(no_summary["rewards_per_trial"]))
        trial = np.arange(1, len(no_closer)+1)
        axes["tracking_time"].plot(
            trial, no_closer, "--", color="0.35", label="no learning"
        )
        axes["reward_time"].plot(
            trial, no_rewards, "--", color="0.35", label="no learning"
        )

    axes["tracking_time"].set(
        xlabel="trial", ylabel="P(tracking reward-closer target)", ylim=(0, 1),
        title=f"Value-guided tracking ({rolling_trials}-trial mean)",
    )
    axes["reward_time"].set(
        xlabel="trial", ylabel="rewards / trial",
        title=f"Reward yield ({rolling_trials}-trial mean)",
    )
    axes["tracking_time"].legend(frameon=False)
    axes["reward_time"].legend(frameon=False)

    first_result = results[order[0]]
    block_starts = np.asarray(
        first_result["environment"]["reward_block_start_trial_zero_based"],
        dtype=int,
    )+1
    for start in block_starts[1:]:
        axes["map_error"].axvline(start, color="0.75", lw=1, ls=":")
    axes["map_error"].axhline(
        adaptation_error_deg, color="0.3", lw=1, ls="--",
        label=f"adaptation criterion ({adaptation_error_deg:g} deg)",
    )
    axes["map_error"].set(
        xlabel="trial", ylabel="reward-center MAP error (deg)",
        title=(f"{agent_label}: belief accuracy "
               f"({rolling_trials}-trial mean)"),
    )
    axes["map_error"].legend(frameon=False, ncol=2)

    x = np.arange(len(order))
    strength_colors = [colors.get(level, "0.4") for level in order]
    axes["tracking_mean"].plot(
        x, table.loc[order, "closer_tracking_fraction"], color="0.25", marker="o"
    )
    axes["tracking_mean"].scatter(
        x, table.loc[order, "closer_tracking_fraction"],
        c=strength_colors, s=60, zorder=3,
    )
    if np.isfinite(no_learning_closer_mean):
        axes["tracking_mean"].axhline(
            no_learning_closer_mean, color="0.35", ls="--", label="no learning"
        )
    axes["tracking_mean"].set(
        xticks=x, xticklabels=order, xlabel="value-effect strength",
        ylabel="across-trial mean", ylim=(0, 1),
        title="Mean reward-closer tracking",
    )
    if np.isfinite(no_learning_closer_mean):
        axes["tracking_mean"].legend(frameon=False)

    axes["reward_mean"].plot(
        x, table.loc[order, "rewards_per_trial"], color="0.25", marker="o"
    )
    axes["reward_mean"].scatter(
        x, table.loc[order, "rewards_per_trial"],
        c=strength_colors, s=60, zorder=3,
    )
    if np.isfinite(no_learning_rewards_mean):
        axes["reward_mean"].axhline(
            no_learning_rewards_mean, color="0.35", ls="--", label="no learning"
        )
    axes["reward_mean"].set(
        xticks=x, xticklabels=order, xlabel="value-effect strength",
        ylabel="across-trial mean rewards / trial",
        title="Mean reward yield",
    )
    if np.isfinite(no_learning_rewards_mean):
        axes["reward_mean"].legend(frameon=False)

    hazards = (
        ("acquisition_hazard_per_s", "acquisition"),
        ("loss_hazard_per_s", "loss"),
        ("switch_hazard_per_s", "switch"),
    )
    for column, label in hazards:
        axes["hazards"].plot(
            x, table.loc[order, column], marker="o", label=label
        )
    axes["hazards"].set(
        xticks=x, xticklabels=order, ylabel="observed hazard (/s)",
        xlabel="value-effect strength", title="State-transition hazards",
    )
    axes["hazards"].legend(frameon=False)

    axes["occupancy"].plot(
        x, table.loc[order, "tracking_occupancy"], marker="o", label="tracking"
    )
    axes["occupancy"].plot(
        x, table.loc[order, "nontracking_occupancy"], marker="o",
        label="nontracking",
    )
    axes["occupancy"].set(
        xticks=x, xticklabels=order, ylabel="fraction of time", ylim=(0, 1),
        xlabel="value-effect strength", title="State occupancy",
    )
    axes["occupancy"].legend(frameon=False)

    bouts = (
        ("target_identity_bout_sec", "target identity"),
        ("tracking_until_loss_bout_sec", "tracking until loss"),
        ("nontracking_bout_sec", "nontracking"),
    )
    for column, label in bouts:
        axes["bouts"].plot(
            x, table.loc[order, column], marker="o", label=label
        )
    axes["bouts"].set(
        xticks=x, xticklabels=order, ylabel="censor-adjusted duration (s)",
        xlabel="value-effect strength", title="Bout durations",
    )
    axes["bouts"].legend(frameon=False)

    adaptation_rows = []
    for strength_index, level in enumerate(order):
        adaptation = belief_adaptation_by_block(
            results[level], error_threshold_deg=adaptation_error_deg,
            consecutive_trials=adaptation_consecutive_trials,
        )
        if len(adaptation):
            y = adaptation["adaptation_trials"].to_numpy(dtype=float)
            jitter = np.linspace(-0.08, 0.08, len(y))
            reached = np.isfinite(y)
            axes["adaptation"].scatter(
                strength_index+jitter[reached], y[reached],
                color=colors.get(level), alpha=.65, s=30,
            )
            if np.any(~reached):
                censored = (
                    adaptation.loc[~reached, "block_length_trials"]
                    .to_numpy(dtype=float)+1
                )
                axes["adaptation"].scatter(
                    strength_index+jitter[~reached], censored,
                    color=colors.get(level), marker="x", s=38,
                )
            adaptation_rows.append(
                float(np.median(y[reached])) if np.any(reached) else np.nan
            )
        else:
            adaptation_rows.append(np.nan)
    axes["adaptation"].plot(
        x, adaptation_rows, color="0.25", marker="o", lw=1.5,
        label="median across jumps",
    )
    axes["adaptation"].scatter(
        [], [], color="0.3", marker="x", label="criterion not reached",
    )
    axes["adaptation"].set(
        xticks=x, xticklabels=order, xlabel="value-effect strength",
        ylabel="trials after reward-center jump",
        title=("Adaptation: first of "
               f"{adaptation_consecutive_trials} trials at or below "
               f"{adaptation_error_deg:g} deg"),
    )
    axes["adaptation"].legend(frameon=False)

    for axis in axes.values():
        axis.spines[["top", "right"]].set_visible(False)
    return figure, axes, table


def plot_ideal_strength_sweep(*args, **kwargs):
    """Compatibility wrapper for the shared learner-strength plot."""
    kwargs = dict(kwargs)
    kwargs.setdefault("agent_label", "Ideal observer")
    return plot_learner_strength_sweep(*args, **kwargs)


def plot_model_free_rw_strength_sweep(*args, **kwargs):
    """Compatibility wrapper for the shared learner-strength plot."""
    kwargs = dict(kwargs)
    kwargs.setdefault("agent_label", "Model-free RW")
    return plot_learner_strength_sweep(*args, **kwargs)


def _rw_alpha_strength_grid_job(job):
    """Run and immediately compact one RW alpha-by-strength simulation."""
    import time

    (
        alpha_positive, alpha_negative, strength, association,
        simulation_kwargs,
    ) = job
    kwargs = dict(simulation_kwargs)
    kwargs.update({
        "rw_positive_learning_rate": float(alpha_positive),
        "rw_negative_learning_rate": float(alpha_negative),
        "value_mean": float(association["value_mean"]),
        "value_sd": float(association["value_sd"]),
        "beta_acquisition_value": float(
            association["beta_acquisition_value"]
        ),
        "beta_loss_value": float(association["beta_loss_value"]),
        "beta_switch_value": float(association["beta_switch_value"]),
    })
    started = time.perf_counter()
    result = simulate_model_free_rw_closed_loop(**kwargs)
    row = summarize_learner_strength_sweep({strength: result}).iloc[0].to_dict()

    # Does the learned directional field point toward the physically closer
    # target?  The second score applies the same sensorimotor delay used by
    # the state-transition model.
    evidence = np.asarray(
        result["state_simulation"][
            "value_difference_evidence_left_minus_right"
        ], dtype=float,
    )
    distances = np.asarray(
        result["environment"]["target_reward_distance_deg"], dtype=float,
    )[:, :-1]
    true_direction = distances[:, :, TRIGHT]-distances[:, :, TLEFT]
    valid = (
        np.isfinite(evidence) & np.isfinite(true_direction)
        & (true_direction != 0)
    )
    row["value_direction_accuracy"] = (
        float(np.mean(
            np.sign(evidence[valid]) == np.sign(true_direction[valid])
        )) if np.any(valid) else np.nan
    )
    latency_steps = int(round(
        float(kwargs.get("sensorimotor_latency_sec", 0.0))
        /float(kwargs["dt"])
    ))
    if latency_steps > 0:
        delayed = np.concatenate([
            np.repeat(evidence[:, :1], latency_steps, axis=1),
            evidence[:, :-latency_steps],
        ], axis=1)
    else:
        delayed = evidence
    valid_delayed = (
        np.isfinite(delayed) & np.isfinite(true_direction)
        & (true_direction != 0)
    )
    row["value_direction_accuracy_latency_aligned"] = (
        float(np.mean(
            np.sign(delayed[valid_delayed])
            == np.sign(true_direction[valid_delayed])
        )) if np.any(valid_delayed) else np.nan
    )
    correlation_valid = valid & (np.abs(evidence) > 0)
    row["value_distance_pearson"] = (
        float(np.corrcoef(
            evidence[correlation_valid], true_direction[correlation_valid]
        )[0, 1]) if np.sum(correlation_valid) > 2 else np.nan
    )
    row.update({
        "alpha_positive": float(alpha_positive),
        "alpha_negative": float(alpha_negative),
        "strength": str(strength),
        "elapsed_sec": float(time.perf_counter()-started),
    })
    return row


def simulate_rw_alpha_strength_grid(
    *, simulation_kwargs, association_presets,
    alpha_values=(0.0, 0.25, 0.5, 0.75, 1.0),
    strengths=("weak", "medium", "strong"), n_jobs=1, verbose=0,
):
    """Cross model-free RW learning rates with association strengths.

    Only one compact summary row is returned per simulation; the 75 large
    closed-loop result objects from the default grid are not retained.
    Common simulation seeds should be supplied through ``simulation_kwargs``
    so that every parameter combination uses paired stochastic realizations.
    """
    alpha_values = tuple(float(value) for value in alpha_values)
    if not alpha_values:
        raise ValueError("alpha_values cannot be empty")
    if any(not 0 <= value <= 1 for value in alpha_values):
        raise ValueError("all alpha_values must be in [0, 1]")
    strengths = tuple(str(value) for value in strengths)
    missing = [value for value in strengths if value not in association_presets]
    if missing:
        raise KeyError(f"association presets missing strengths: {missing}")
    kwargs = dict(simulation_kwargs)
    for key in (
        "rw_positive_learning_rate", "rw_negative_learning_rate",
        "value_mean", "value_sd", "beta_acquisition_value",
        "beta_loss_value", "beta_switch_value",
    ):
        kwargs.pop(key, None)
    jobs = [
        (
            alpha_positive, alpha_negative, strength,
            dict(association_presets[strength]), kwargs,
        )
        for alpha_negative in alpha_values
        for alpha_positive in alpha_values
        for strength in strengths
    ]
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero")
    if n_jobs == 1:
        rows = []
        for index, job in enumerate(jobs, start=1):
            rows.append(_rw_alpha_strength_grid_job(job))
            if verbose:
                print(f"RW alpha-strength simulations: {index}/{len(jobs)}")
    else:
        from joblib import Parallel, delayed

        rows = Parallel(
            n_jobs=n_jobs, verbose=int(verbose), prefer="processes"
        )(delayed(_rw_alpha_strength_grid_job)(job) for job in jobs)
    order = {strength: index for index, strength in enumerate(strengths)}
    table = pd.DataFrame(rows)
    table["_strength_order"] = table["strength"].map(order)
    table = table.sort_values(
        ["alpha_negative", "alpha_positive", "_strength_order"]
    ).drop(columns="_strength_order").reset_index(drop=True)
    return table


def plot_rw_alpha_strength_grid(
    table, metrics=(
        "closer_tracking_fraction", "rewards_per_trial",
        "mean_map_error_deg", "value_direction_accuracy_latency_aligned",
        "adaptation_success_fraction",
    ), strengths=("weak", "medium", "strong"),
    contrast=("strong", "weak"), annotate=False,
):
    """Plot RW alpha+/alpha- heatmaps and an association-strength contrast."""
    import matplotlib.pyplot as plt

    table = pd.DataFrame(table).copy()
    required = {
        "alpha_positive", "alpha_negative", "strength", *metrics,
        *contrast,
    }
    missing_columns = [
        value for value in required
        if value not in table.columns and value not in strengths
    ]
    if missing_columns:
        raise KeyError(f"missing grid columns: {missing_columns}")
    strengths = tuple(str(value) for value in strengths)
    if any(value not in set(table["strength"]) for value in strengths):
        raise ValueError("the table does not contain every requested strength")
    if any(value not in strengths for value in contrast):
        raise ValueError("contrast strengths must occur in strengths")
    alpha_positive = np.sort(table["alpha_positive"].unique())
    alpha_negative = np.sort(table["alpha_negative"].unique())
    columns = strengths+(f"{contrast[0]} - {contrast[1]}",)
    figure, axes = plt.subplots(
        len(metrics), len(columns),
        figsize=(3.45*len(columns), 3.0*len(metrics)),
        squeeze=False, constrained_layout=True,
    )
    labels = {
        "closer_tracking_fraction": "Closer-target tracking",
        "rewards_per_trial": "Rewards / trial",
        "mean_map_error_deg": "Mean MAP error (deg)",
        "value_direction_accuracy": "Value direction accuracy",
        "value_direction_accuracy_latency_aligned": (
            "Delayed value direction accuracy"
        ),
        "value_distance_pearson": "Value-distance correlation",
        "adaptation_success_fraction": "Adaptation success fraction",
        "median_adaptation_trials": "Median adaptation trials",
    }

    def matrix(metric, strength):
        selected = table.loc[table["strength"] == strength]
        return selected.pivot(
            index="alpha_negative", columns="alpha_positive", values=metric
        ).reindex(index=alpha_negative, columns=alpha_positive).to_numpy()

    for row_index, metric in enumerate(metrics):
        strength_matrices = [matrix(metric, strength) for strength in strengths]
        finite_parts = [
            value[np.isfinite(value)] for value in strength_matrices
            if np.any(np.isfinite(value))
        ]
        finite = (
            np.concatenate(finite_parts) if finite_parts else np.empty(0)
        )
        vmin = float(np.min(finite)) if len(finite) else 0.0
        vmax = float(np.max(finite)) if len(finite) else 1.0
        if np.isclose(vmin, vmax):
            padding = max(abs(vmin)*0.05, 1e-6)
            vmin, vmax = vmin-padding, vmax+padding
        images = []
        for column_index, (strength, values) in enumerate(zip(
            strengths, strength_matrices
        )):
            axis = axes[row_index, column_index]
            image = axis.imshow(
                values, origin="lower", aspect="auto", cmap="viridis",
                vmin=vmin, vmax=vmax,
            )
            images.append(image)
            if annotate:
                for y, x in np.ndindex(values.shape):
                    if np.isfinite(values[y, x]):
                        axis.text(
                            x, y, f"{values[y, x]:.2f}", ha="center",
                            va="center", fontsize=7,
                            color=("white" if values[y, x] < (vmin+vmax)/2
                                   else "black"),
                        )
            if row_index == 0:
                axis.set_title(strength)
        figure.colorbar(
            images[-1], ax=axes[row_index, :len(strengths)], shrink=.78,
            label=labels.get(metric, metric.replace("_", " ")),
        )

        difference = (
            matrix(metric, contrast[0])-matrix(metric, contrast[1])
        )
        finite_difference = np.abs(difference[np.isfinite(difference)])
        limit = float(np.max(finite_difference)) if len(finite_difference) else 1
        limit = max(limit, 1e-9)
        difference_axis = axes[row_index, -1]
        difference_image = difference_axis.imshow(
            difference, origin="lower", aspect="auto", cmap="RdBu_r",
            vmin=-limit, vmax=limit,
        )
        if annotate:
            for y, x in np.ndindex(difference.shape):
                if np.isfinite(difference[y, x]):
                    difference_axis.text(
                        x, y, f"{difference[y, x]:+.2f}", ha="center",
                        va="center", fontsize=7,
                    )
        if row_index == 0:
            difference_axis.set_title(columns[-1])
        figure.colorbar(
            difference_image, ax=difference_axis, shrink=.78,
            label=f"delta {labels.get(metric, metric.replace('_', ' '))}",
        )

        for column_index, axis in enumerate(axes[row_index]):
            axis.set(
                xticks=np.arange(len(alpha_positive)),
                xticklabels=[f"{value:g}" for value in alpha_positive],
                yticks=np.arange(len(alpha_negative)),
                yticklabels=[f"{value:g}" for value in alpha_negative],
                xlabel="alpha+",
                ylabel=(
                    f"{labels.get(metric, metric.replace('_', ' '))}\nalpha-"
                    if column_index == 0 else "alpha-"
                ),
            )
    return figure, axes


def plot_ideal_learner_comparison(
    no_learning_result, ideal_result, no_learning_summary=None,
    ideal_summary=None, rolling_trials=10,
):
    """Compare no learning and ideal learning in the same simulated task."""
    import matplotlib.pyplot as plt

    if no_learning_summary is None:
        no_learning_summary = summarize_no_learning_closed_loop(
            no_learning_result
        )
    if ideal_summary is None:
        ideal_summary = summarize_ideal_learner_closed_loop(ideal_result)
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    trial_end = ideal_summary["belief_trial_end"]
    for block, group in trial_end.groupby("reward_block", sort=True):
        axes[0, 0].plot(
            group["trial_within_reward_block"], group["map_error_deg"],
            alpha=.75, label=f"block {int(block)}",
        )
    axes[0, 0].set(
        xlabel="trial within reward block", ylabel="MAP error (deg)",
        title="Ideal-observer reward-center recovery",
    )
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)

    def closer_fraction(result):
        states = np.asarray(result["state_simulation"]["states"])[:, :-1]
        distance = np.asarray(
            result["environment"]["target_reward_distance_deg"]
        )[:, :-1]
        closer = np.argmin(distance, axis=2)
        mask = states != NONTRACKING
        return np.divide(
            np.sum((states == closer) & mask, axis=1), np.sum(mask, axis=1),
            out=np.full(states.shape[0], np.nan),
            where=np.sum(mask, axis=1) > 0,
        )

    window = int(rolling_trials)
    for result, label, color in (
        (no_learning_result, "no learning", "#7f7f7f"),
        (ideal_result, "ideal learner", "#4c78a8"),
    ):
        closer_series = pd.Series(closer_fraction(result)).rolling(
            window, center=True, min_periods=1
        ).mean()
        axes[0, 1].plot(np.arange(1, len(closer_series)+1), closer_series,
                        label=label, color=color)
    axes[0, 1].axhline(.5, color="black", linestyle=":", linewidth=1)
    axes[0, 1].set(
        xlabel="trial", ylabel="P(tracking reward-closer target)",
        ylim=(0, 1), title=f"Target selection ({window}-trial mean)",
    )
    axes[0, 1].legend(frameon=False)

    for summary, label, color in (
        (no_learning_summary, "no learning", "#7f7f7f"),
        (ideal_summary, "ideal learner", "#4c78a8"),
    ):
        rewards = pd.Series(summary["rewards_per_trial"]).rolling(
            window, center=True, min_periods=1
        ).mean()
        axes[1, 0].plot(np.arange(1, len(rewards)+1), rewards,
                        label=label, color=color)
    axes[1, 0].set(
        xlabel="trial", ylabel="rewards / trial",
        title=f"Reward yield ({window}-trial mean)",
    )
    axes[1, 0].legend(frameon=False)

    occupancy_no = np.asarray([
        np.mean(no_learning_result["state_simulation"]["states"] == state)
        for state in range(3)
    ])
    occupancy_ideal = ideal_summary["occupancy"].to_numpy()
    x = np.arange(3)
    axes[1, 1].bar(x-.18, occupancy_no, .36, label="no learning",
                   color="#7f7f7f")
    axes[1, 1].bar(x+.18, occupancy_ideal, .36, label="ideal learner",
                   color="#4c78a8")
    axes[1, 1].set(
        xticks=x, xticklabels=STATE_NAMES, ylabel="state occupancy",
        ylim=(0, 1), title="State occupancy",
    )
    axes[1, 1].legend(frameon=False)
    return figure, axes


def summarize_empirical_reward_sessions(
    sessions, *, target_num=2, run_phase=None,
):
    """Summarize observed reward releases on the simulator's scale.

    ``sessions`` may be a ``load_value_sessions`` result, its ``sessions``
    list, one loaded reward-session dictionary, or a list of those session
    dictionaries. Only post-stimulus reward releases are counted. Durations
    come from ``analysis_duration_sec`` rather than nominal trial length, so
    rewards/minute remains valid for aborted or slightly shortened trials.
    """
    if isinstance(sessions, dict) and "sessions" in sessions:
        sessions = sessions["sessions"]
    elif isinstance(sessions, dict) and "trials" in sessions:
        sessions = [sessions]
    sessions = list(sessions)
    if not sessions:
        raise ValueError("at least one empirical session is required")

    trial_parts = []
    event_parts = []
    for index, session in enumerate(sessions, start=1):
        if "trials" not in session or "events" not in session:
            raise KeyError("each session needs 'trials' and 'events' tables")
        session_id = session.get("session_id", index)
        trials = session["trials"].copy()
        events = session["events"].copy()
        trials.insert(0, "empirical_session", session_id)
        events.insert(0, "empirical_session", session_id)
        trial_parts.append(trials)
        event_parts.append(events)
    trials = pd.concat(trial_parts, ignore_index=True, sort=False)
    events = pd.concat(event_parts, ignore_index=True, sort=False)

    keep = np.ones(len(trials), dtype=bool)
    if target_num is not None and "target_num" in trials:
        keep &= np.isclose(
            pd.to_numeric(trials["target_num"], errors="coerce"),
            float(target_num), equal_nan=False,
        )
    if run_phase is not None and "run_phase" in trials:
        phases = {str(value) for value in np.atleast_1d(run_phase)}
        keep &= trials["run_phase"].astype(str).isin(phases).to_numpy()
    trials = trials.loc[keep].copy()
    if trials.empty:
        raise ValueError("the empirical filters selected no trials")

    keys = trials[["empirical_session", "trial"]].drop_duplicates()
    events = events.merge(keys, on=["empirical_session", "trial"], how="inner")
    if "reward_time_stim_sec" in events:
        events = events.loc[
            pd.to_numeric(events["reward_time_stim_sec"], errors="coerce") >= 0
        ].copy()

    counts = pd.to_numeric(
        trials["n_reward_events_post_stim"], errors="coerce"
    ).fillna(0).to_numpy(dtype=float)
    durations = pd.to_numeric(
        trials["analysis_duration_sec"], errors="coerce"
    ).to_numpy(dtype=float)
    valid_duration = np.isfinite(durations) & (durations > 0)
    n_rewards = float(np.sum(counts[valid_duration]))
    duration_min = float(np.sum(durations[valid_duration])/60)

    intervals = []
    if not events.empty:
        ordered = events.sort_values([
            "empirical_session", "trial", "reward_time_stim_sec"
        ])
        intervals = ordered.groupby(
            ["empirical_session", "trial"], sort=False
        )["reward_time_stim_sec"].diff().dropna().to_numpy(dtype=float)
    intervals = np.asarray(intervals, dtype=float)
    reward_statistics = pd.Series({
        "n_sessions": int(len(sessions)),
        "n_trials": int(np.sum(valid_duration)),
        "n_rewards": int(n_rewards),
        "rewards_per_min": n_rewards/duration_min,
        "rewards_per_trial_mean": float(np.mean(counts[valid_duration])),
        "rewards_per_trial_median": float(np.median(counts[valid_duration])),
        "fraction_trials_rewarded": float(np.mean(counts[valid_duration] > 0)),
        "within_trial_inter_reward_mean_sec": (
            float(np.mean(intervals)) if len(intervals) else np.nan
        ),
        "within_trial_inter_reward_median_sec": (
            float(np.median(intervals)) if len(intervals) else np.nan
        ),
        "reward_duration_sec_median": float(np.nanmedian(pd.to_numeric(
            trials["reward_duration_sec"], errors="coerce"
        ))),
    }, name="empirical")

    grouped = trials.loc[valid_duration].copy()
    grouped["reward_count"] = counts[valid_duration]
    grouped["duration_min"] = durations[valid_duration]/60
    reward_by_session = grouped.groupby(
        "empirical_session", as_index=False, sort=False
    ).agg(
        n_trials=("trial", "size"),
        n_rewards=("reward_count", "sum"),
        duration_min=("duration_min", "sum"),
        rewards_per_trial=("reward_count", "mean"),
    )
    reward_by_session["rewards_per_min"] = (
        reward_by_session["n_rewards"]/reward_by_session["duration_min"]
    )
    return {
        "reward_statistics": reward_statistics,
        "rewards_per_trial": counts[valid_duration],
        "inter_reward_intervals_sec": intervals,
        "reward_by_session": reward_by_session,
        "trials": trials,
        "events": events,
    }


def compare_reward_statistics(simulation_summary, empirical_summary):
    """Return directly comparable simulated and empirical reward metrics."""
    simulated = simulation_summary.get("reward_statistics", simulation_summary)
    empirical = empirical_summary.get("reward_statistics", empirical_summary)
    metrics = [
        "rewards_per_min", "rewards_per_trial_mean",
        "rewards_per_trial_median", "fraction_trials_rewarded",
        "within_trial_inter_reward_mean_sec",
        "within_trial_inter_reward_median_sec",
    ]
    table = pd.DataFrame({
        "simulated": [float(simulated.get(key, np.nan)) for key in metrics],
        "empirical": [float(empirical.get(key, np.nan)) for key in metrics],
    }, index=metrics)
    table["sim_minus_empirical"] = table["simulated"]-table["empirical"]
    table["sim_over_empirical"] = table["simulated"]/table["empirical"]
    return table


def plot_reward_statistics_comparison(
    simulation_summary, empirical_summary,
):
    """Plot reward yield, trial counts, and timing for simulation versus data."""
    import matplotlib.pyplot as plt

    comparison = compare_reward_statistics(
        simulation_summary, empirical_summary
    )
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    panels = (
        ("rewards_per_min", "rewards / min"),
        ("rewards_per_trial_mean", "rewards / trial"),
        ("within_trial_inter_reward_mean_sec", "mean IRI (s)"),
    )
    colors = ("#4c78a8", "#f58518")
    for axis, (metric, label) in zip(axes, panels):
        values = comparison.loc[metric, ["simulated", "empirical"]]
        axis.bar([0, 1], values, color=colors)
        axis.set(xticks=[0, 1], xticklabels=["simulation", "empirical"],
                 ylabel=label, title=metric.replace("_", " "))
        axis.tick_params(axis="x", rotation=15)
    return figure, axes


def plot_no_learning_closed_loop_validation(result, summary=None):
    """Plot the requested closed-loop no-learning regression checks."""
    import matplotlib.pyplot as plt

    if summary is None:
        summary = summarize_no_learning_closed_loop(result)
    state_simulation = result["state_simulation"]
    expected_transition = np.asarray(state_simulation["transition_matrix"])
    observed_transition = summary["transition_matrix_observed"].to_numpy()
    occupancy = summary["occupancy"]
    bouts = summary["bouts"]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)

    x = np.arange(3)
    width = .36
    axes[0, 0].bar(x-width/2, occupancy["expected_stationary"], width,
                   label="expected stationary")
    axes[0, 0].bar(x+width/2, occupancy["simulated"], width,
                   label="closed-loop simulation")
    axes[0, 0].set(xticks=x, xticklabels=STATE_NAMES, ylim=(0, 1),
                   ylabel="state probability", title="State occupancy")
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].bar(x-width/2, bouts["expected_duration_sec"], width,
                   label="continuous-time expectation")
    axes[0, 1].bar(x+width/2, bouts["censor_adjusted_mean_sec"], width,
                   label="exposure / terminating events")
    axes[0, 1].set(xticks=x, xticklabels=bouts["bout"], ylabel="seconds",
                   title="Bout duration")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].legend(frameon=False, fontsize=8)

    for ax, matrix, title in (
        (axes[0, 2], expected_transition, "Generating transitions"),
        (axes[1, 0], observed_transition, "Observed transitions"),
    ):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        for row in range(3):
            for column in range(3):
                ax.text(column, row, f"{matrix[row, column]:.3f}",
                        ha="center", va="center",
                        color="white" if matrix[row, column] > .55 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=STATE_NAMES,
               yticklabels=STATE_NAMES, xlabel="next state",
               ylabel="current state", title=title)
    figure.colorbar(image, ax=[axes[0, 2], axes[1, 0]], shrink=.7)

    rewards_per_trial = np.asarray(summary["rewards_per_trial"])
    bins = np.arange(rewards_per_trial.max()+2)-.5
    axes[1, 1].hist(rewards_per_trial, bins=bins, color="#55A868", alpha=.8)
    axes[1, 1].axvline(rewards_per_trial.mean(), color="black", ls="--",
                       label=f"mean = {rewards_per_trial.mean():.2f}")
    axes[1, 1].set(xlabel="rewards in trial", ylabel="number of trials",
                   title="Reward-count distribution")
    axes[1, 1].legend(frameon=False)

    blocks = summary["reward_by_block"]
    axes[1, 2].bar(blocks["block"], blocks["rewards_per_trial"],
                   color="#8172B2")
    axes[1, 2].set(xlabel="reward block", ylabel="rewards / trial",
                   title="Reward statistics across centers",
                   xticks=blocks["block"])
    return figure, axes
