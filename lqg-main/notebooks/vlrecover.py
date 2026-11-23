"""Within-family parameter recovery for the VL2 simulation models."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

import vlsim
import vlrate
import vltransition_likelihood as transition_likelihood

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    JAX_CACHE_DIR = Path(os.environ.get(
        "VLRECOVER_JAX_CACHE_DIR",
        Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()))
        / "vsg-lqg" / "jax-cache",
    ))
    try:
        JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        JAX_CACHE_DIR = Path(tempfile.gettempdir()) / "vsg-lqg-jax-cache"
        try:
            JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            JAX_CACHE_DIR = None
    if JAX_CACHE_DIR is not None:
        jax.config.update("jax_compilation_cache_dir", str(JAX_CACHE_DIR))
    import jax.numpy as jnp
except ImportError:  # JAX remains optional for portable NumPy recovery.
    jax = None
    jnp = None
    JAX_CACHE_DIR = None


FAMILIES = (
    "positive_evidence", "rescorla_wagner", "pearce_hall",
    "change_point", "dual_timescale",
)

_ASSOCIATIVE_FAMILY_CODES = {
    "positive_evidence": 0,
    "rescorla_wagner": 1,
    "pearce_hall": 2,
    "dual_timescale": 3,
}


def resolve_host_path(path):
    """Return one configured path on either native Windows or WSL.

    Notebook configuration uses Windows paths because the data live on the
    Windows host.  A Windows absolute path such as ``C:\\Users\\...`` is not
    meaningful to ``pathlib.Path`` inside WSL, where the same drive is mounted
    below ``/mnt/c``.  Relative paths and native POSIX paths are left alone.
    """
    raw = os.fspath(path)
    if os.name != "nt":
        windows_path = PureWindowsPath(raw)
        if windows_path.drive and windows_path.root:
            drive = windows_path.drive.rstrip(":").lower()
            return Path("/mnt") / drive / Path(*windows_path.parts[1:])
    return Path(raw).expanduser()


def _jax_precision_name(config):
    """Normalize the associative JAX arithmetic mode."""
    precision = str(config.get("jax_precision", "float64")).strip().lower()
    aliases = {
        "64": "float64", "fp64": "float64", "double": "float64",
        "32": "mixed", "fp32": "mixed", "float32": "mixed",
    }
    precision = aliases.get(precision, precision)
    if precision not in {"float64", "mixed"}:
        raise ValueError("jax_precision must be 'float64' or 'mixed'")
    return precision


def _jax_float_dtype(config):
    """Internal associative dtype; mixed mode still accumulates NLL in x64."""
    return jnp.float32 if _jax_precision_name(config) == "mixed" else jnp.float64


def _reward_event_time_array(observed):
    """Return one relative reward-event time per state interval."""
    environment = observed["environment"]
    counts = np.asarray(environment["reward_event_count"], dtype=np.int32)
    event_time = np.zeros_like(counts, dtype=float)
    for trial, trial_times in enumerate(environment["reward_event_times_sec"]):
        cursor = 0
        times = np.atleast_1d(np.asarray(trial_times, dtype=float))
        for step in np.flatnonzero(counts[trial]):
            count = int(counts[trial, step])
            if count > 1:
                raise NotImplementedError(
                    "JAX recovery expects at most one reward per state step"
                )
            event_time[trial, step] = times[cursor]
            cursor += count
        if cursor != len(times):
            raise ValueError("reward-event times and step counts are misaligned")
    return counts, event_time


def _readout_delay_steps(observed, config, nominal_steps):
    """Match the generating backend, keeping old nominal scoring explicit."""
    rate_mode = vlrate.settings(config.get("replay_kwargs", {}))["code"] > 0
    alignment = str(config.get("transition_alignment",
        "simulator" if rate_mode else "legacy_nominal")).strip().lower()
    if alignment not in {"simulator", "legacy_nominal"}:
        raise ValueError("transition_alignment must be simulator or legacy_nominal")
    if alignment == "legacy_nominal":
        return int(nominal_steps)
    parameters = observed["state_simulation"]["parameters"]
    if "readout_delay_steps" in parameters:
        delay = parameters["readout_delay_steps"]
        if not np.isfinite(delay) or int(delay) != delay or delay < 0:
            raise ValueError("Recorded readout_delay_steps must be a nonnegative integer")
        return int(delay)
    backend = observed.get("simulation_backend", parameters.get("simulation_backend", "numpy"))
    # JAX's fixed buffer has nominal+1 entries and reads before append;
    # NumPy appends before indexing its growing history and uses nominal.
    return int(nominal_steps)+(str(backend).lower() == "jax")


def _prepare_associative_jax_session(observed, config):
    """Compact one simulated history into arrays used by the JAX scan."""
    if jax is None:
        raise ImportError("JAX recovery requires jax and jaxlib")
    replay = config["replay_kwargs"]
    state = observed["state_simulation"]
    state_parameters = state["parameters"]
    environment = observed["environment"]
    states = np.asarray(state["states"], dtype=np.int32)
    n_trials, n_samples = states.shape
    n_intervals = n_samples-1
    dt = float(state_parameters["dt"])

    grid_n = int(replay["belief_grid_shape"])
    half_range = float(environment["geometry"]["normalized_unit_deg"])
    rate_settings = vlrate.settings(replay)
    axis = vlrate.grid_axis(grid_n, half_range, rate_settings["update"])
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    prior, _ = vlsim._spatial_prior(
        grid, prior_type=replay.get("prior_type", "gaussian"),
        prior_sd_deg=float(replay["prior_sd_deg"]),
    )
    initial_reward_rate = float(replay["rw_initial_reward_rate_per_s"])
    initial_shape, rate_multiplier, maximum_shape = vlrate.initial_field(
        prior, initial_reward_rate, dt, replay
    )

    sensory_mean = state.get("sensory_target_mean_deg")
    sensory_sd = state.get("sensory_target_sd_deg")
    if sensory_mean is None or sensory_sd is None:
        sensory = vlsim._sm3_target_beliefs(
            np.asarray(environment["target_position_deg"], dtype=float), dt,
            state_parameters.get(
                "trial_sensory_sd_typical_speed_deg",
                replay["rw_sensory_sd_typical_speed_deg"],
            ),
            state_parameters.get(
                "trial_beta_velocity", replay["rw_sensory_beta_velocity"]
            ),
            replay["rw_initial_sensory_sd_deg"],
        )
        sensory_mean = sensory["posterior_mean_deg"]
        sensory_sd = sensory["posterior_sd_deg"]
    sensory_mean = np.asarray(sensory_mean, dtype=float)[:, :n_intervals]
    sensory_sd = np.asarray(sensory_sd, dtype=float)[:, :n_intervals]
    cue_sd = sensory_sd.copy()
    minimum_width = 0.5*float(np.median(np.diff(axis)))
    if rate_settings["code"] == 0:
        sensory_sd = np.maximum(sensory_sd, minimum_width)

    event_count, event_time = _reward_event_time_array(observed)
    step_index = np.tile(np.arange(n_intervals), n_trials)
    trial_start = step_index == 0
    onset = step_index.astype(float)*dt
    offset = onset+dt

    def trial_vector(value, name):
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            array = np.full(n_trials, float(array))
        if array.shape != (n_trials,):
            raise ValueError(f"{name} must be scalar or one value per trial")
        return array

    prepared = {
        "grid": grid,
        "initial_shape": initial_shape,
        "maximum_shape": np.asarray(maximum_shape),
        "sensory_mean": sensory_mean.reshape(-1, 2, 2),
        "sensory_sd": sensory_sd.reshape(-1, 2),
        "cue_sd": cue_sd.reshape(-1, 2),
        "current_state": states[:, :-1].reshape(-1),
        "following_state": states[:, 1:].reshape(-1),
        "states_2d": states,
        "trial_start": trial_start,
        "onset": onset,
        "offset": offset,
        "event_count": event_count.reshape(-1),
        "event_time": event_time.reshape(-1),
        "acquisition_rate": trial_vector(
            state_parameters["trial_acquisition_rate_per_s"],
            "trial_acquisition_rate_per_s",
        ),
        "loss_rate": trial_vector(
            state_parameters["trial_loss_rate_per_s"],
            "trial_loss_rate_per_s",
        ),
        "switch_rate": trial_vector(
            state_parameters["trial_switch_rate_per_s"],
            "trial_switch_rate_per_s",
        ),
        "dt": np.asarray(dt),
        "latency_steps": np.asarray(max(int(round(
            float(state_parameters["sensorimotor_latency_sec"])/dt
        )), 0), dtype=np.int32),
        "n_trials": np.asarray(n_trials, dtype=np.int32),
        "n_intervals": np.asarray(n_intervals, dtype=np.int32),
        "initial_reward_rate": np.asarray(rate_multiplier),
        "eligibility_tau": np.asarray(
            float(replay["rw_eligibility_time_constant_sec"])
        ),
        "refractory_period": np.asarray(
            float(replay["rw_refractory_period_sec"])
        ),
        "ph_initial_associability": np.asarray(
            float(replay["ph_initial_associability"])
        ),
        "ph_outcome_interval": np.asarray(
            float(replay["ph_outcome_interval_sec"])
        ),
        "value_scale": np.asarray(float(replay["rw_value_difference_scale"])),
        "clip_value_difference": np.asarray(
            bool(replay["clip_value_difference"])
        ),
        "beta_acquisition": np.asarray(
            float(config["association"]["beta_acquisition_value"])
        ),
        "beta_loss": np.asarray(
            float(config["association"]["beta_loss_value"])
        ),
        "beta_switch": np.asarray(
            float(config["association"]["beta_switch_value"])
        ),
    }
    prepared.update(vlrate.prepared_metadata(grid, replay))
    prepared["readout_delay_steps"] = np.asarray(_readout_delay_steps(
        observed, config, int(prepared["latency_steps"])), dtype=np.int32)
    # Sensory cues do not depend on candidate learning parameters. Cache their
    # two one-dimensional axes once when this fits an explicit memory budget.
    # Never allocate time x n_locations kernels. Across-session budget is shared.
    cache_mb = float(config.get("associative_cue_cache_mb", 256.0))
    cache_sessions = max(int(config.get("_associative_cache_n_sessions",
                                       config.get("n_sessions", 1))), 1)
    required_bytes = sensory_sd.size*grid_n*2*np.dtype(float).itemsize
    if (rate_settings["code"] > 0 and cache_mb > 0
            and required_bytes*cache_sessions <= cache_mb*1024**2
            and np.array_equal(sensory_sd, cue_sd)):
        px, py = vlrate.gaussian_axis_masses(
            grid, prepared["sensory_mean"], prepared["sensory_sd"], prepared["grid_cell_area"])
        prepared["sensory_mass_x"], prepared["sensory_mass_y"] = px, py
    if transition_likelihood.normalize_likelihood(config.get("likelihood", "discrete")) == "event_exposure":
        prepared["event_exposure"] = np.asarray(True)
    return prepared


def _stack_associative_jax_sessions(sessions, config):
    cache_config = dict(config, _associative_cache_n_sessions=len(sessions))
    prepared = [
        _prepare_associative_jax_session(session, cache_config)
        for session in sessions
    ]
    shapes = [
        tuple((key, np.shape(value)) for key, value in item.items())
        for item in prepared
    ]
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError(
            "JAX recovery currently requires equally shaped simulated sessions"
        )
    float_dtype = _jax_float_dtype(config)
    return {
        key: jnp.asarray(np.stack([item[key] for item in prepared]), dtype=(
            jnp.bool_ if np.asarray(prepared[0][key]).dtype == np.bool_
            else jnp.int32 if np.issubdtype(
                np.asarray(prepared[0][key]).dtype, np.integer
            ) else float_dtype
        ))
        for key in prepared[0]
    }


def _prepare_associative_jax_simulation(family, parameters, common):
    """Prepare exogenous task and random arrays for closed-loop JAX scan."""
    if jax is None:
        raise ImportError("JAX simulation requires jax and jaxlib")
    n_trials = int(common["n_trials"])
    trial_duration = float(common["trial_duration_sec"])
    dt = float(common["dt"])
    n_intervals = int(round(trial_duration/dt))
    condition_profile = common.get("condition_profile")
    schedule = vlsim.simulate_task_schedule(
        n_trials=n_trials, trial_duration_sec=trial_duration, dt=dt,
        seed=int(common["environment_seed"]),
        environment_kwargs=vlsim._environment_kwargs_with_conditions(
            common.get("environment_kwargs"), condition_profile
        ),
    )
    defaults = {
        "acquisition_rate_per_s": common["acquisition_rate_per_s"],
        "loss_rate_per_s": common["loss_rate_per_s"],
        "switch_rate_per_s": common["switch_rate_per_s"],
        "sensory_sd_typical_speed_deg": common[
            "rw_sensory_sd_typical_speed_deg"
        ],
        "beta_velocity": common["rw_sensory_beta_velocity"],
        "sigma_motor_deg": common["reward_sigma_motor_deg"],
        "reward_sensory_sd_deg": common["reward_sensory_sd_deg"],
    }
    trial_parameters = vlsim._trial_condition_parameters(
        schedule, condition_profile, defaults
    )
    profile_frame = vlsim._condition_profile_frame(condition_profile)
    if (
        profile_frame is not None
        and "reward_sensory_sd_deg" not in profile_frame.columns
    ):
        trial_parameters["reward_sensory_sd_deg"] = trial_parameters[
            "sensory_sd_typical_speed_deg"
        ].copy()

    targets = np.asarray(schedule["target_position_deg"], dtype=float)
    sensory = vlsim._sm3_target_beliefs(
        targets, dt,
        trial_parameters["sensory_sd_typical_speed_deg"],
        trial_parameters["beta_velocity"],
        common["rw_initial_sensory_sd_deg"],
    )
    sensory_mean = np.asarray(sensory["posterior_mean_deg"], dtype=float)
    cue_sd = np.asarray(sensory["posterior_sd_deg"], dtype=float)

    grid_n = int(common["belief_grid_shape"])
    half_range = float(schedule["geometry"]["normalized_unit_deg"])
    rate_options = common if family in _ASSOCIATIVE_FAMILY_CODES else {}
    rate_settings = vlrate.settings(rate_options)
    axis = vlrate.grid_axis(grid_n, half_range, rate_settings["update"])
    grid_x, grid_y = np.meshgrid(axis, axis)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    prior, _ = vlsim._spatial_prior(
        grid, prior_type=common.get("prior_type", "gaussian"),
        prior_sd_deg=float(common["prior_sd_deg"]),
    )
    initial_rate = float(common["rw_initial_reward_rate_per_s"])
    initial_shape, rate_multiplier, maximum_shape = vlrate.initial_field(
        prior, initial_rate, dt, rate_options
    )
    minimum_width = 0.5*float(np.median(np.diff(axis)))
    value_sd = (np.maximum(cue_sd[:, :n_intervals], minimum_width)
                if rate_settings["code"] == 0 else cue_sd[:, :n_intervals])

    reward_hz = float(schedule["parameters"]["reward_update_hz"])
    reward_counts, reward_times = vlsim._reward_updates_per_state_step(
        n_intervals, dt, reward_hz
    )
    maximum_updates = int(np.max(reward_counts))
    update_times = np.full(
        (n_intervals, maximum_updates), np.inf, dtype=float
    )
    cursor = 0
    for step, count in enumerate(reward_counts):
        count = int(count)
        update_times[step, :count] = reward_times[cursor:cursor+count]
        cursor += count
    valid_updates = (
        np.arange(maximum_updates)[None, :] < reward_counts[:, None]
    )

    rng = np.random.default_rng(int(common["seed"]))
    tracking = float(common["initial_tracking_probability"])
    left = float(common["initial_left_probability_given_tracking"])
    initial_probability = np.asarray([
        tracking*left, tracking*(1.0-left), 1.0-tracking
    ])
    initial_draw = rng.random(n_trials)
    initial_state = np.searchsorted(
        np.cumsum(initial_probability), initial_draw, side="right"
    ).astype(np.int32)
    transition_event_draw = rng.random((n_trials, n_intervals))
    transition_destination_draw = rng.random((n_trials, n_intervals))

    total_error_sd = np.hypot(
        trial_parameters["reward_sensory_sd_deg"],
        trial_parameters["sigma_motor_deg"],
    )
    tau = float(common["reward_tracking_error_correlation_sec"])
    error_rho = 0.0 if tau <= 0 else float(np.exp(-dt/tau))
    innovation_sd = total_error_sd*np.sqrt(max(1.0-error_rho**2, 0.0))
    error_rng = np.random.default_rng(int(common["reward_error_seed"]))
    tracking_error = np.empty((n_trials, n_intervals, 2), dtype=float)
    tracking_error[:, 0] = error_rng.normal(
        0.0, total_error_sd[:, None], (n_trials, 2)
    )
    for step in range(1, n_intervals):
        tracking_error[:, step] = (
            error_rho*tracking_error[:, step-1]
            +error_rng.normal(
                0.0, innovation_sd[:, None], (n_trials, 2)
            )
        )

    latency_steps = max(int(round(
        float(common["sensorimotor_latency_sec"])/dt
    )), 0)
    arrays = {
        "grid": grid,
        "initial_shape": initial_shape,
        "maximum_shape": np.asarray(maximum_shape),
        "targets": targets[:, :n_intervals],
        "sensory_mean": sensory_mean[:, :n_intervals],
        "sensory_sd": value_sd,
        "cue_sd": cue_sd[:, :n_intervals],
        "reward_center": np.asarray(
            schedule["trial_reward_center_deg"], dtype=float
        ),
        "threshold": np.asarray(
            schedule["trial_reward_threshold_points"], dtype=float
        ),
        "acquisition_rate": trial_parameters["acquisition_rate_per_s"],
        "loss_rate": trial_parameters["loss_rate_per_s"],
        "switch_rate": trial_parameters["switch_rate_per_s"],
        "initial_state": initial_state,
        "transition_event_draw": transition_event_draw,
        "transition_destination_draw": transition_destination_draw,
        "tracking_error": tracking_error,
        "reward_count_by_step": reward_counts.astype(np.int32),
        "reward_update_time": update_times,
        "valid_reward_update": valid_updates,
        "onset": np.arange(n_intervals, dtype=float)*dt,
        "offset": (np.arange(n_intervals, dtype=float)+1.0)*dt,
        "dt": np.asarray(dt),
        "initial_reward_rate": np.asarray(rate_multiplier),
        "eligibility_tau": np.asarray(
            float(common["rw_eligibility_time_constant_sec"])
        ),
        "rw_refractory_period": np.asarray(
            float(common["rw_refractory_period_sec"])
        ),
        "ph_initial_associability": np.asarray(
            float(common.get("ph_initial_associability", 1.0))
        ),
        "ph_outcome_interval": np.asarray(
            float(common.get("ph_outcome_interval_sec", 1.0))
        ),
        "value_scale": np.asarray(float(common["value_difference_scale"])),
        "clip_value_difference": np.asarray(
            bool(common["clip_value_difference"])
        ),
        "beta_acquisition": np.asarray(
            float(common["beta_acquisition_value"])
        ),
        "beta_loss": np.asarray(float(common["beta_loss_value"])),
        "beta_switch": np.asarray(float(common["beta_switch_value"])),
        "reward_sigma": np.asarray(
            float(schedule["parameters"]["reward_sigma_deg"])
        ),
        "point_scalar": np.asarray(
            float(schedule["parameters"]["reward_point_scalar"])
        ),
        "reward_duration": np.asarray(
            float(schedule["parameters"]["reward_duration_sec"])
        ),
        "closeness_radius": np.asarray(
            float(schedule["geometry"]["target_radius_deg"])
            *float(schedule["parameters"].get(
                "closeness_radius_multiplier", 2.5
            ))
        ),
    }
    arrays.update(vlrate.prepared_metadata(grid, rate_options))
    float_dtype = _jax_float_dtype(common)
    jax_arrays = {
        key: jnp.asarray(value, dtype=(
            jnp.bool_ if np.asarray(value).dtype == np.bool_
            else jnp.int32 if np.issubdtype(
                np.asarray(value).dtype, np.integer
            ) else float_dtype
        ))
        for key, value in arrays.items()
    }
    return {
        "schedule": schedule,
        "trial_parameters": trial_parameters,
        "sensory": sensory,
        "arrays": jax_arrays,
        "vector": jnp.asarray(
            _encode_parameters(family, parameters), dtype=float_dtype
        ),
        "latency_steps": latency_steps,
        "dt": dt,
        "n_trials": n_trials,
        "n_intervals": n_intervals,
        "initial_probability": initial_probability,
    }


def _prepare_change_point_jax_simulation(parameters, common):
    """Prepare fixed-shape arrays for closed-loop change-point simulation."""
    prepared = _prepare_associative_jax_simulation(
        "change_point", parameters, common
    )
    schedule = prepared["schedule"]
    task_parameters = schedule["parameters"]
    block_range = common.get("change_point_block_length_range")
    if block_range is None:
        block_range = task_parameters.get("reward_block_length_range")
    if block_range is None:
        raise ValueError(
            "JAX change-point simulation needs a reward block-length range"
        )
    minimum_block, maximum_block = map(int, block_range)
    if minimum_block <= 0 or maximum_block < minimum_block:
        raise ValueError(
            "change_point_block_length_range must be positive min <= max"
        )
    timing_sd = float(parameters["timing_sd_trials"])
    shift_sigma = float(parameters["shift_sigma_deg"])
    timing_bounds = vlsim.CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS
    shift_bounds = vlsim.CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG
    if not np.isfinite(timing_sd) or not timing_bounds[0] <= timing_sd <= timing_bounds[1]:
        raise ValueError(
            "timing_sd_trials must lie in "
            f"[{timing_bounds[0]:g}, {timing_bounds[1]:g}]"
        )
    if not np.isfinite(shift_sigma) or not shift_bounds[0] <= shift_sigma <= shift_bounds[1]:
        raise ValueError(
            "shift_sigma_deg must lie in "
            f"[{shift_bounds[0]:g}, {shift_bounds[1]:g}]"
        )

    # Keep the compiled posterior shape constant across candidate timing SDs.
    # This is the same six-SD upper support used by recovery replay.
    run_maximum = max(
        maximum_block,
        int(np.ceil(maximum_block+6.0*float(timing_bounds[1]))),
    )
    arrays = dict(prepared["arrays"])
    dtype = _jax_float_dtype(common)
    grid = np.asarray(arrays["grid"], dtype=float)
    initial_spatial = np.asarray(
        arrays["initial_shape"], dtype=float
    ).copy()
    initial_spatial /= np.sum(initial_spatial)
    initial_joint = np.zeros((run_maximum, len(grid)), dtype=float)
    initial_joint[0] = initial_spatial
    radius = np.linalg.norm(grid, axis=1)
    minimum_shift = float(
        task_parameters["reward_min_shift_deg"]
        if common.get("change_point_min_shift_deg") is None
        else common["change_point_min_shift_deg"]
    )
    arrays.update({
        "initial_joint": jnp.asarray(initial_joint, dtype=dtype),
        "minimum_block": jnp.asarray(minimum_block, dtype=jnp.int32),
        "maximum_block": jnp.asarray(maximum_block, dtype=jnp.int32),
        "programmed_lengths": jnp.asarray(
            np.arange(minimum_block, maximum_block+1, dtype=float),
            dtype=dtype,
        ),
        "minimum_shift": jnp.asarray(minimum_shift, dtype=dtype),
        "allowed_location": jnp.asarray(
            (radius >= float(task_parameters["reward_min_radius_deg"]))
            &(radius <= float(task_parameters["reward_max_radius_deg"])),
            dtype=jnp.bool_,
        ),
        "threshold_sd": jnp.asarray(
            float(common["threshold_sd_points"]), dtype=dtype
        ),
    })
    prepared["arrays"] = arrays
    prepared["run_maximum"] = run_maximum
    return prepared


def _prepare_change_point_jax_session(observed, config):
    """Add fixed task arrays needed by the JAX change-point recurrence."""
    # Reuse array preparation, not the associative learner's rate conventions.
    # A mixed-family configuration may select rate_local/shared globally, but
    # CP simulation still uses its original endpoint grid and task likelihood.
    # Copy both levels so the caller's associative configuration is untouched.
    cp_config = dict(config)
    cp_config["replay_kwargs"] = dict(config["replay_kwargs"],
                                      associative_update="legacy")
    cp_config["replay_kwargs"].pop("associative_reference_area_deg2", None)
    cp_config["replay_kwargs"].pop("associative_max_rate_per_s", None)
    prepared = _prepare_associative_jax_session(observed, cp_config)
    replay = config["replay_kwargs"]
    environment = observed["environment"]
    state = observed["state_simulation"]
    n_trials = int(prepared["states_2d"].shape[0])
    n_intervals = int(prepared["states_2d"].shape[1]-1)
    dt = float(prepared["dt"])
    reward_hz = float(environment["parameters"]["reward_update_hz"])
    reward_count, reward_times = vlsim._reward_updates_per_state_step(
        n_intervals, dt, reward_hz
    )
    event_count, event_time = _reward_event_time_array(observed)
    event_update = np.zeros_like(event_count, dtype=np.int32)
    update_cursor = 0
    times_by_step = []
    for step, count in enumerate(reward_count):
        times = reward_times[update_cursor:update_cursor+int(count)]
        update_cursor += int(count)
        times_by_step.append(times)
    for trial in range(n_trials):
        for step in np.flatnonzero(event_count[trial]):
            times = times_by_step[int(step)]
            event_update[trial, step] = int(np.argmin(
                np.abs(times-event_time[trial, step])
            ))+1

    thresholds = np.asarray(
        environment.get(
            "trial_reward_threshold_points",
            np.full(
                n_trials,
                float(environment["parameters"]["reward_threshold_points"]),
            ),
        ), dtype=float,
    )
    block_range = environment["parameters"].get(
        "reward_block_length_range"
    )
    if block_range is None:
        block_range = state["parameters"].get(
            "change_point_block_length_range"
        )
    if block_range is None:
        raise ValueError("change-point recovery needs a block-length range")
    minimum_block, maximum_block = map(int, block_range)
    maximum_timing_sd = float(
        vlsim.CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS[1]
    )
    run_maximum = max(
        maximum_block,
        int(np.ceil(maximum_block+6.0*maximum_timing_sd)),
    )
    initial_joint = np.zeros(
        (run_maximum, len(prepared["grid"])), dtype=float
    )
    initial_joint[0] = (
        prepared["initial_shape"]/np.sum(prepared["initial_shape"])
    )
    radius = np.linalg.norm(prepared["grid"], axis=1)
    parameters = environment["parameters"]
    prepared.update({
        "initial_joint": initial_joint,
        "threshold": np.repeat(thresholds, n_intervals),
        "closeness": np.asarray(
            environment["reward_emission"]["closeness"], dtype=float
        ).reshape(-1),
        "reward_count": np.tile(
            np.asarray(reward_count, dtype=np.int32), n_trials
        ),
        "event_update": event_update.reshape(-1),
        "trial_end": np.tile(
            np.arange(n_intervals) == n_intervals-1, n_trials
        ),
        "first_trial": np.repeat(
            np.arange(n_trials) == 0, n_intervals
        ),
        "threshold_sd": np.asarray(float(replay["threshold_sd_points"])),
        "reward_sigma": np.asarray(float(parameters["reward_sigma_deg"])),
        "point_scalar": np.asarray(float(parameters["reward_point_scalar"])),
        "reward_duration": np.asarray(
            float(parameters["reward_duration_sec"])
        ),
        "minimum_block": np.asarray(minimum_block, dtype=np.int32),
        "maximum_block": np.asarray(maximum_block, dtype=np.int32),
        "programmed_lengths": np.arange(
            minimum_block, maximum_block+1, dtype=float
        ),
        "minimum_shift": np.asarray(
            float(parameters["reward_min_shift_deg"])
        ),
        "allowed_location": (
            (radius >= float(parameters["reward_min_radius_deg"]))
            &(radius <= float(parameters["reward_max_radius_deg"]))
        ),
        "value_scale": np.asarray(
            float(replay["ideal_value_difference_scale"])
        ),
    })
    return prepared


def _stack_change_point_jax_sessions(sessions, config):
    prepared = [
        _prepare_change_point_jax_session(session, config)
        for session in sessions
    ]
    shapes = [
        tuple((key, np.shape(value)) for key, value in item.items())
        for item in prepared
    ]
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError(
            "JAX recovery currently requires equally shaped simulated sessions"
        )
    return {
        key: jnp.asarray(np.stack([item[key] for item in prepared]), dtype=(
            jnp.bool_ if np.asarray(prepared[0][key]).dtype == np.bool_
            else jnp.int32 if np.issubdtype(
                np.asarray(prepared[0][key]).dtype, np.integer
            ) else jnp.float64
        ))
        for key in prepared[0]
    }


if jax is not None:
    def _associative_mass_jax(grid, means, sd, arrays, *, stable_legacy=False):
        """One mass per physical cell; preserve the old sampler for old fits."""
        difference = grid[:, None, :]-means[None, :, :]
        tiny = jnp.finfo(grid.dtype).tiny

        def sampled(_):
            log_mass = -.5*jnp.sum(difference*difference, axis=2)/(sd[None, :]**2)
            if stable_legacy:
                log_mass -= jnp.max(log_mass, axis=0, keepdims=True)
                mass = jnp.exp(jnp.clip(log_mass, -745.0, 0.0))
            else:
                mass = jnp.exp(log_mass)
            return mass/jnp.maximum(jnp.sum(mass, axis=0, keepdims=True), tiny)

        def integrated(_):
            from jax.scipy.special import ndtr
            half_width = .5*jnp.sqrt(arrays["grid_cell_area"])
            n_axis = int(np.sqrt(grid.shape[0]))

            def axis_probability(axis, center):
                delta = axis[:, None]-center[None, :]
                upper = (delta+half_width)/sd[None, :]
                lower = (delta-half_width)/sd[None, :]
                return jnp.maximum(jnp.where(lower > 0,
                    ndtr(-lower)-ndtr(-upper), ndtr(upper)-ndtr(lower)), 0.0)

            # A Gaussian factorizes over the two regular-grid axes. Compute
            # only O(n_axis) CDF differences instead of O(n_axis**2) per cue;
            # this is the same cell integral, not an approximation or cache of
            # a time x location tensor. Meshgrid uses x as the fast axis.
            px = axis_probability(grid[:n_axis, 0], means[:, 0])
            py = axis_probability(grid[::n_axis, 1], means[:, 1])
            mass = (py[:, None, :]*px[None, :, :]).reshape(grid.shape[0], -1)
            return mass/jnp.maximum(jnp.sum(mass, axis=0, keepdims=True), tiny)

        code = arrays.get("associative_update_code", jnp.asarray(0))
        # Python guard allows old manually prepared diagnostic dictionaries.
        if "grid_cell_area" not in arrays:
            return sampled(None)
        return jax.lax.cond(code > 0, integrated, sampled, operand=None)


    def _associative_credit_scale_jax(arrays):
        code = arrays.get("associative_update_code", jnp.asarray(0))
        return jnp.where(code > 0,
            arrays.get("associative_reference_area", 1.0)/arrays.get("grid_cell_area", 1.0),
            1.0)


    def _associative_readout_scale_jax(arrays):
        return jnp.where(arrays.get("associative_update_code", 0) > 0,
                         1.0/arrays.get("grid_cell_area", 1.0), 1.0)


    def _associative_expected_rate_jax(shape, trace, cue, arrays):
        rate = arrays["initial_reward_rate"]*shape
        mass = jnp.sum(trace)
        traced = jnp.where(mass > 0, jnp.sum(trace*rate)/jnp.maximum(
            mass, jnp.finfo(shape.dtype).tiny), 0.0)
        # In N there is no current tracking opportunity: lambda is zero in the
        # shared model. Residual trace still assigns credit to delayed rewards.
        return jnp.where(arrays.get("associative_update_code", 0) > 0,
                         jnp.sum(cue*rate), traced)


    def _associative_closed_loop_simulation_jax(
        vector, arrays, family_code, latency_steps,
    ):
        """Simulate associative VL2 behavior in nested compiled scans."""
        vector = jnp.pad(vector, (0, max(3-vector.shape[0], 0)))
        tiny = jnp.finfo(arrays["initial_shape"].dtype).tiny
        shape_floor = jnp.asarray(1e-9, dtype=arrays["initial_shape"].dtype)
        is_positive = family_code == 0
        is_ph = family_code == 2
        is_dual = family_code == 3
        alpha = vector[0]
        eta = jnp.where(is_ph, vector[1], 0.0)
        slow = jnp.where(is_dual, vector[0], 0.0)
        gap = jnp.where(is_dual, vector[1], 0.0)
        fast_weight = jnp.where(is_dual, vector[2], 0.0)
        fast = slow+(1.0-slow)*gap
        positive_rate = jnp.where(is_dual, fast, alpha)
        negative_rate = jnp.where(is_positive, 0.0, positive_rate)

        def effective_shape(fast_shape, slow_shape):
            return jnp.where(
                is_dual,
                fast_weight*fast_shape+(1.0-fast_weight)*slow_shape,
                fast_shape,
            )

        def process_segment(carry, start, stop, cue):
            fast_shape, slow_shape, trace, refractory_until, associability = carry
            effective_start = jnp.maximum(start, refractory_until)
            duration = jnp.maximum(stop-effective_start, 0.0)
            decay = jnp.exp(-duration/arrays["eligibility_tau"])
            updated_trace = decay*trace+(1.0-decay)*cue*_associative_credit_scale_jax(arrays)
            active = duration > 0
            trace = jnp.where(active, updated_trace, trace)
            shape = effective_shape(fast_shape, slow_shape)
            expected_before_update = _associative_expected_rate_jax(shape, trace, cue, arrays)
            predicted = jnp.where(
                arrays.get("associative_update_code", 0) == 2,
                jnp.sum(cue*arrays["initial_reward_rate"]*shape),
                arrays["initial_reward_rate"]*shape,
            )*duration
            updated_fast = jnp.clip(
                fast_shape-negative_rate*associability*trace*predicted,
                shape_floor, arrays["maximum_shape"],
            )
            updated_slow = jnp.clip(
                slow_shape-slow*trace*predicted,
                shape_floor, arrays["maximum_shape"],
            )
            fast_shape = jnp.where(active, updated_fast, fast_shape)
            slow_shape = jnp.where(active & is_dual, updated_slow, slow_shape)
            shape = effective_shape(fast_shape, slow_shape)
            expected_rate = jnp.where(arrays.get("associative_update_code", 0) > 0,
                expected_before_update, _associative_expected_rate_jax(shape, trace, cue, arrays))
            omission_surprise = 1.0-jnp.exp(
                -jnp.maximum(expected_rate, 0.0)
                *arrays["ph_outcome_interval"]
            )
            adaptation = 1.0-jnp.exp(
                -eta*duration/arrays["ph_outcome_interval"]
            )
            associability = jnp.where(
                active & is_ph & (eta > 0),
                associability+adaptation*(
                    omission_surprise-associability
                ),
                associability,
            )
            return (
                fast_shape, slow_shape, trace,
                refractory_until, associability,
            )

        shared_step_inputs = (
            arrays["reward_count_by_step"],
            arrays["reward_update_time"],
            arrays["valid_reward_update"],
            arrays["onset"], arrays["offset"],
        )

        def trial_step(carry, inputs):
            (
                fast_shape, slow_shape, associability, current_state,
                trace, rw_refractory_until, actual_accumulator,
                reward_on_until, delay_buffer,
            ) = carry
            (
                target, sensory_mean, sensory_sd, cue_sd,
                transition_event_draw, transition_destination_draw,
                tracking_error, reward_count, reward_update_time,
                valid_reward_update, onset, offset, threshold,
                acquisition_rate, loss_rate, switch_rate, reward_center,
            ) = inputs

            shape = effective_shape(fast_shape, slow_shape)
            belief = shape/jnp.sum(shape)
            kernels = _associative_mass_jax(arrays["grid"], sensory_mean, sensory_sd, arrays)
            target_values = (belief @ kernels)*_associative_readout_scale_jax(arrays)
            delta = (
                target_values[vlsim.TLEFT]-target_values[vlsim.TRIGHT]
            )/arrays["value_scale"]
            delta = jnp.where(
                arrays["clip_value_difference"],
                jnp.clip(delta, -1.0, 1.0), delta,
            )
            first_step = onset == 0
            delay_buffer = jnp.where(
                first_step, jnp.full_like(delay_buffer, delta), delay_buffer
            )
            delayed = delay_buffer[0]
            delay_buffer = jnp.concatenate((
                delay_buffer[1:], jnp.asarray([delta])
            ))

            is_nontracking = current_state == vlsim.NONTRACKING
            acquisition_left = jax.nn.sigmoid(
                arrays["beta_acquisition"]*delayed
            )
            acquisition_a = acquisition_rate*acquisition_left
            acquisition_b = acquisition_rate-acquisition_a
            other = jnp.where(
                current_state == vlsim.TLEFT,
                vlsim.TRIGHT, vlsim.TLEFT,
            )
            advantage = jnp.where(
                other == vlsim.TLEFT, delayed, -delayed
            )
            tracked_loss = 2.0*loss_rate*jax.nn.sigmoid(
                arrays["beta_loss"]*advantage
            )
            tracked_switch = switch_rate*jnp.exp(jnp.clip(
                arrays["beta_switch"]*advantage, -50.0, 50.0
            ))
            rate_a = jnp.where(is_nontracking, acquisition_a, tracked_loss)
            rate_b = jnp.where(is_nontracking, acquisition_b, tracked_switch)
            destination_a = jnp.where(
                is_nontracking, vlsim.TLEFT, vlsim.NONTRACKING
            )
            destination_b = jnp.where(
                is_nontracking, vlsim.TRIGHT, other
            )
            total_rate = jnp.maximum(rate_a+rate_b, 0.0)
            transition = (
                (total_rate > 0)
                &(transition_event_draw >= jnp.exp(
                    -total_rate*arrays["dt"]
                ))
            )
            destination = jnp.where(
                transition_destination_draw
                <rate_a/jnp.maximum(total_rate, tiny),
                destination_a, destination_b,
            )
            next_state = jnp.where(
                transition, destination, current_state
            ).astype(jnp.int32)

            tracked = ~is_nontracking
            safe_state = jnp.clip(
                current_state, vlsim.TLEFT, vlsim.TRIGHT
            )
            gaze = target[safe_state]+tracking_error
            target_distance = jnp.linalg.norm(target-gaze, axis=1)
            closeness = jnp.where(
                tracked,
                jnp.clip(
                    1.0-jnp.min(target_distance)
                    /arrays["closeness_radius"], 0.0, 1.0
                ),
                0.0,
            )
            reward_kernel = jnp.exp(
                -0.5*jnp.sum((gaze-reward_center)**2)
                /(arrays["reward_sigma"]**2)
            )
            earned = jnp.where(
                tracked,
                closeness*(1.0+(arrays["point_scalar"]-1.0)*reward_kernel),
                0.0,
            )

            cue_center = sensory_mean[safe_state]
            width = cue_sd[safe_state]
            cue = _associative_mass_jax(
                arrays["grid"], cue_center[None, :], jnp.asarray([width]), arrays,
                stable_legacy=True,
            )[:, 0]
            cue = jnp.where(
                tracked, cue/jnp.maximum(jnp.sum(cue), tiny),
                jnp.zeros_like(cue),
            )

            threshold_update = jnp.maximum(
                jnp.floor(
                    (threshold-actual_accumulator)
                    /jnp.maximum(earned, tiny)
                ).astype(jnp.int32)+1,
                1,
            )
            eligible_update = (
                jnp.sum(
                    valid_reward_update
                    &(reward_update_time < reward_on_until)
                ).astype(jnp.int32)+1
            )
            event_update = jnp.maximum(
                threshold_update, eligible_update
            )
            has_reward = (
                tracked & (earned > 0) & (reward_count > 0)
                &(event_update <= reward_count)
            )
            safe_event_index = jnp.clip(
                event_update-1, 0, reward_update_time.shape[0]-1
            )
            event_time = jnp.where(
                has_reward, reward_update_time[safe_event_index], offset
            )

            segment_carry = process_segment(
                (
                    fast_shape, slow_shape, trace,
                    rw_refractory_until, associability,
                ),
                onset, event_time, cue,
            )
            (
                fast_shape, slow_shape, trace,
                rw_refractory_until, associability,
            ) = segment_carry
            shape = effective_shape(fast_shape, slow_shape)
            expected_rate = _associative_expected_rate_jax(shape, trace, cue, arrays)
            reward_surprise = jnp.exp(
                -jnp.maximum(expected_rate, 0.0)
                *arrays["ph_outcome_interval"]
            )
            rewarded_fast = jnp.clip(
                fast_shape+positive_rate*associability*trace,
                shape_floor, arrays["maximum_shape"],
            )
            rewarded_slow = jnp.clip(
                slow_shape+slow*trace,
                shape_floor, arrays["maximum_shape"],
            )
            fast_shape = jnp.where(has_reward, rewarded_fast, fast_shape)
            slow_shape = jnp.where(
                has_reward & is_dual, rewarded_slow, slow_shape
            )
            associability = jnp.where(
                has_reward & is_ph & (eta > 0),
                associability+eta*(reward_surprise-associability),
                associability,
            )
            trace = jnp.where(
                has_reward, jnp.zeros_like(trace), trace
            )
            rw_refractory_until = jnp.where(
                has_reward,
                event_time+arrays["rw_refractory_period"],
                rw_refractory_until,
            )
            (
                fast_shape, slow_shape, trace,
                rw_refractory_until, associability,
            ) = process_segment(
                (
                    fast_shape, slow_shape, trace,
                    rw_refractory_until, associability,
                ),
                event_time, offset, cue,
            )

            remaining_updates = reward_count-event_update
            actual_accumulator = jnp.where(
                has_reward,
                earned*jnp.maximum(remaining_updates, 0),
                actual_accumulator+earned*reward_count,
            )
            reward_on_until = jnp.where(
                has_reward,
                event_time+arrays["reward_duration"], reward_on_until,
            )
            next_carry = (
                fast_shape, slow_shape, associability, next_state,
                trace, rw_refractory_until, actual_accumulator,
                reward_on_until, delay_buffer,
            )
            output = (
                current_state, next_state, has_reward.astype(jnp.int32),
                jnp.where(has_reward, event_time, 0.0), closeness, delta,
            )
            return next_carry, output

        def trial_scan(outer_carry, trial_inputs):
            fast_shape, slow_shape, associability = outer_carry
            (
                targets, sensory_mean, sensory_sd, cue_sd, reward_center,
                threshold, acquisition_rate, loss_rate, switch_rate,
                initial_state, transition_event_draw,
                transition_destination_draw, tracking_error,
            ) = trial_inputs
            delay_buffer = jnp.zeros(
                (latency_steps+1,), dtype=arrays["initial_shape"].dtype
            )
            initial_carry = (
                fast_shape, slow_shape, associability, initial_state,
                jnp.zeros_like(fast_shape), -jnp.inf, 0.0, -jnp.inf,
                delay_buffer,
            )
            step_inputs = (
                targets, sensory_mean, sensory_sd, cue_sd,
                transition_event_draw, transition_destination_draw,
                tracking_error, *shared_step_inputs,
                jnp.repeat(threshold, targets.shape[0]),
                jnp.repeat(acquisition_rate, targets.shape[0]),
                jnp.repeat(loss_rate, targets.shape[0]),
                jnp.repeat(switch_rate, targets.shape[0]),
                jnp.repeat(reward_center[None, :], targets.shape[0], axis=0),
            )
            final_carry, output = jax.lax.scan(
                trial_step, initial_carry, step_inputs
            )
            return (
                final_carry[0], final_carry[1], final_carry[2]
            ), output

        trial_inputs = (
            arrays["targets"], arrays["sensory_mean"],
            arrays["sensory_sd"], arrays["cue_sd"],
            arrays["reward_center"], arrays["threshold"],
            arrays["acquisition_rate"], arrays["loss_rate"],
            arrays["switch_rate"], arrays["initial_state"],
            arrays["transition_event_draw"],
            arrays["transition_destination_draw"],
            arrays["tracking_error"],
        )
        initial_outer_carry = (
            arrays["initial_shape"], arrays["initial_shape"],
            arrays["ph_initial_associability"],
        )
        _, outputs = jax.lax.scan(
            trial_scan, initial_outer_carry, trial_inputs
        )
        return outputs

    _associative_closed_loop_simulation_compiled_jax = jax.jit(
        _associative_closed_loop_simulation_jax,
        static_argnums=(2, 3),
    )


    def _change_point_closed_loop_simulation_jax(
        vector, arrays, latency_steps,
    ):
        """Simulate the task-informed change-point learner in JAX."""
        timing_sd, shift_sigma = vector
        dtype = arrays["initial_joint"].dtype
        tiny = jnp.finfo(dtype).tiny
        run_maximum = arrays["initial_joint"].shape[0]
        lengths = jnp.arange(1, run_maximum+1, dtype=dtype)
        programmed = arrays["programmed_lengths"]
        safe_timing_sd = jnp.maximum(timing_sd, 1e-6)
        z = (lengths[:, None]-programmed[None, :])/safe_timing_sd
        soft_length_probability = jnp.sum(jnp.exp(-0.5*z*z), axis=1)
        hard_length_probability = (
            (lengths >= arrays["minimum_block"])
            &(lengths <= arrays["maximum_block"])
        ).astype(dtype)
        length_probability = jnp.where(
            timing_sd <= 1e-8,
            hard_length_probability, soft_length_probability,
        )
        length_probability /= jnp.sum(length_probability)
        survival = jnp.cumsum(length_probability[::-1])[::-1]
        hazard = jnp.where(
            survival > 0, length_probability/survival, 0.0
        ).at[-1].set(1.0)

        displacement = jnp.linalg.norm(
            arrays["grid"][:, None, :]-arrays["grid"][None, :, :],
            axis=2,
        )
        allowed = arrays["allowed_location"][None, :]
        hard_weight = allowed & (displacement >= arrays["minimum_shift"])
        hard_count = jnp.sum(hard_weight, axis=1, keepdims=True)
        hard_weight = jnp.where(
            hard_count > 0,
            hard_weight,
            jnp.broadcast_to(allowed, hard_weight.shape),
        ).astype(dtype)
        safe_shift_sigma = jnp.maximum(shift_sigma, 1e-6)
        soft_weight = jax.nn.sigmoid(
            (displacement-arrays["minimum_shift"])/safe_shift_sigma
        )*allowed
        transition_weight = jnp.where(
            shift_sigma <= 1e-8, hard_weight, soft_weight
        )
        transition_total = jnp.sum(
            transition_weight, axis=1, keepdims=True
        )
        fallback_weight = jnp.broadcast_to(allowed, transition_weight.shape)
        transition_weight = jnp.where(
            transition_total > 0, transition_weight, fallback_weight
        )
        transition = transition_weight/jnp.sum(
            transition_weight, axis=1, keepdims=True
        )
        reward_variance = arrays["reward_sigma"]**2

        def expected_reward_kernel(mean, sensory_sd):
            sensory_variance = jnp.maximum(sensory_sd, 0.0)**2
            total_variance = reward_variance+sensory_variance
            attenuation = reward_variance/total_variance
            squared_distance = jnp.sum(
                (arrays["grid"]-mean)**2, axis=1
            )
            return attenuation*jnp.exp(
                -0.5*squared_distance/total_variance
            )

        def normalize_log_weight(log_weight):
            shifted = log_weight-jnp.max(log_weight)
            weight = jnp.exp(jnp.clip(shifted, -745.0, 0.0))
            return weight/jnp.sum(weight)

        def update_joint(joint, log_likelihood):
            log_weight = jnp.log(jnp.maximum(joint, 1e-300))
            log_weight = log_weight+log_likelihood[None, :]
            shifted = log_weight-jnp.max(log_weight)
            posterior = jnp.exp(jnp.clip(shifted, -745.0, 0.0))
            return posterior/jnp.sum(posterior)

        def advance(joint):
            reset = jnp.sum(hazard[:, None]*joint, axis=0)
            predicted = jnp.zeros_like(joint)
            predicted = predicted.at[1:].set(
                (1.0-hazard[:-1, None])*joint[:-1]
            )
            predicted = predicted.at[0].set(reset @ transition)
            return predicted/jnp.sum(predicted)

        shared_step_inputs = (
            arrays["reward_count_by_step"],
            arrays["reward_update_time"],
            arrays["valid_reward_update"],
            arrays["onset"], arrays["offset"],
        )

        def trial_step(carry, inputs):
            (
                joint, spatial_mass, current_state,
                candidate_accumulator, actual_accumulator,
                reward_on_until, delay_buffer,
            ) = carry
            (
                target, sensory_mean, sensory_sd, cue_sd,
                transition_event_draw, transition_destination_draw,
                tracking_error, reward_count, reward_update_time,
                valid_reward_update, onset, offset, threshold,
                acquisition_rate, loss_rate, switch_rate, reward_center,
            ) = inputs

            positive_mass = jax.scipy.special.log_ndtr(
                threshold/arrays["threshold_sd"]
            )
            forced_omission = onset < reward_on_until
            survival_z = (
                threshold-candidate_accumulator
            )/arrays["threshold_sd"]
            survival_belief = normalize_log_weight(
                jnp.log(jnp.maximum(spatial_mass, 1e-300))
                +jax.scipy.special.log_ndtr(survival_z)-positive_mass
            )
            belief = jnp.where(
                forced_omission, spatial_mass, survival_belief
            )

            left_kernel = expected_reward_kernel(
                sensory_mean[vlsim.TLEFT], sensory_sd[vlsim.TLEFT]
            )
            right_kernel = expected_reward_kernel(
                sensory_mean[vlsim.TRIGHT], sensory_sd[vlsim.TRIGHT]
            )
            delta = (
                jnp.sum(belief*left_kernel)
                -jnp.sum(belief*right_kernel)
            )/arrays["value_scale"]
            delta = jnp.where(
                arrays["clip_value_difference"],
                jnp.clip(delta, -1.0, 1.0), delta,
            )
            first_step = onset == 0
            delay_buffer = jnp.where(
                first_step, jnp.full_like(delay_buffer, delta), delay_buffer
            )
            delayed = delay_buffer[0]
            delay_buffer = jnp.concatenate((
                delay_buffer[1:], jnp.asarray([delta], dtype=dtype)
            ))

            is_nontracking = current_state == vlsim.NONTRACKING
            acquisition_left = jax.nn.sigmoid(
                arrays["beta_acquisition"]*delayed
            )
            acquisition_a = acquisition_rate*acquisition_left
            acquisition_b = acquisition_rate-acquisition_a
            other = jnp.where(
                current_state == vlsim.TLEFT,
                vlsim.TRIGHT, vlsim.TLEFT,
            )
            advantage = jnp.where(
                other == vlsim.TLEFT, delayed, -delayed
            )
            tracked_loss = 2.0*loss_rate*jax.nn.sigmoid(
                arrays["beta_loss"]*advantage
            )
            tracked_switch = switch_rate*jnp.exp(jnp.clip(
                arrays["beta_switch"]*advantage, -50.0, 50.0
            ))
            rate_a = jnp.where(is_nontracking, acquisition_a, tracked_loss)
            rate_b = jnp.where(is_nontracking, acquisition_b, tracked_switch)
            destination_a = jnp.where(
                is_nontracking, vlsim.TLEFT, vlsim.NONTRACKING
            )
            destination_b = jnp.where(
                is_nontracking, vlsim.TRIGHT, other
            )
            total_rate = jnp.maximum(rate_a+rate_b, 0.0)
            transition_event = (
                (total_rate > 0)
                &(transition_event_draw >= jnp.exp(
                    -total_rate*arrays["dt"]
                ))
            )
            destination = jnp.where(
                transition_destination_draw
                <rate_a/jnp.maximum(total_rate, tiny),
                destination_a, destination_b,
            )
            next_state = jnp.where(
                transition_event, destination, current_state
            ).astype(jnp.int32)

            tracked = ~is_nontracking
            safe_state = jnp.clip(
                current_state, vlsim.TLEFT, vlsim.TRIGHT
            )
            gaze = target[safe_state]+tracking_error
            target_distance = jnp.linalg.norm(target-gaze, axis=1)
            closeness = jnp.where(
                tracked,
                jnp.clip(
                    1.0-jnp.min(target_distance)
                    /arrays["closeness_radius"], 0.0, 1.0
                ),
                0.0,
            )
            true_reward_kernel = jnp.exp(
                -0.5*jnp.sum((gaze-reward_center)**2)
                /reward_variance
            )
            earned = jnp.where(
                tracked,
                closeness*(
                    1.0+(arrays["point_scalar"]-1.0)*true_reward_kernel
                ),
                0.0,
            )
            candidate_kernel = expected_reward_kernel(
                sensory_mean[safe_state], cue_sd[safe_state]
            )
            candidate_points = jnp.where(
                tracked,
                closeness*(
                    1.0+(arrays["point_scalar"]-1.0)*candidate_kernel
                ),
                jnp.zeros_like(candidate_kernel),
            )

            threshold_update = jnp.maximum(
                jnp.floor(
                    (threshold-actual_accumulator)
                    /jnp.maximum(earned, tiny)
                ).astype(jnp.int32)+1,
                1,
            )
            eligible_update = (
                jnp.sum(
                    valid_reward_update
                    &(reward_update_time < reward_on_until)
                ).astype(jnp.int32)+1
            )
            event_update = jnp.maximum(
                threshold_update, eligible_update
            )
            has_reward = (
                tracked & (earned > 0) & (reward_count > 0)
                &(event_update <= reward_count)
            )
            safe_event_index = jnp.clip(
                event_update-1, 0, reward_update_time.shape[0]-1
            )
            event_time = jnp.where(
                has_reward, reward_update_time[safe_event_index], offset
            )

            used_updates = jnp.where(
                has_reward, event_update, reward_count
            )
            candidate_accumulator = (
                candidate_accumulator+candidate_points*used_updates
            )
            event_z = (
                candidate_accumulator-threshold
            )/arrays["threshold_sd"]
            event_log_density = (
                -0.5*event_z*event_z
                -jnp.log(
                    arrays["threshold_sd"]*jnp.sqrt(2.0*jnp.pi)
                )
                -positive_mass
            )
            def apply_reward_update(operand):
                prior_joint, likelihood = operand
                posterior_joint = update_joint(prior_joint, likelihood)
                return posterior_joint, jnp.sum(posterior_joint, axis=0)

            joint, spatial_mass = jax.lax.cond(
                has_reward,
                apply_reward_update,
                lambda operand: (operand[0], spatial_mass),
                (joint, event_log_density),
            )
            remaining_updates = reward_count-event_update
            candidate_accumulator = jnp.where(
                has_reward,
                candidate_points*jnp.maximum(remaining_updates, 0),
                candidate_accumulator,
            )
            actual_accumulator = jnp.where(
                has_reward,
                earned*jnp.maximum(remaining_updates, 0),
                actual_accumulator+earned*reward_count,
            )
            reward_on_until = jnp.where(
                has_reward,
                event_time+arrays["reward_duration"], reward_on_until,
            )
            next_carry = (
                joint, spatial_mass, next_state,
                candidate_accumulator, actual_accumulator,
                reward_on_until, delay_buffer,
            )
            output = (
                current_state, next_state, has_reward.astype(jnp.int32),
                jnp.where(has_reward, event_time, 0.0), closeness, delta,
            )
            return next_carry, output

        def trial_scan(joint, trial_inputs):
            (
                trial_index, targets, sensory_mean, sensory_sd, cue_sd,
                reward_center, threshold, acquisition_rate, loss_rate,
                switch_rate, initial_state, transition_event_draw,
                transition_destination_draw, tracking_error,
            ) = trial_inputs
            joint = jax.lax.cond(
                trial_index > 0, advance, lambda value: value, joint
            )
            spatial_mass = jnp.sum(joint, axis=0)
            delay_buffer = jnp.zeros(
                (latency_steps+1,), dtype=dtype
            )
            initial_carry = (
                joint, spatial_mass, initial_state,
                jnp.zeros_like(spatial_mass), 0.0, -jnp.inf,
                delay_buffer,
            )
            step_inputs = (
                targets, sensory_mean, sensory_sd, cue_sd,
                transition_event_draw, transition_destination_draw,
                tracking_error, *shared_step_inputs,
                jnp.repeat(threshold, targets.shape[0]),
                jnp.repeat(acquisition_rate, targets.shape[0]),
                jnp.repeat(loss_rate, targets.shape[0]),
                jnp.repeat(switch_rate, targets.shape[0]),
                jnp.repeat(reward_center[None, :], targets.shape[0], axis=0),
            )
            final_carry, output = jax.lax.scan(
                trial_step, initial_carry, step_inputs
            )
            (
                joint, _, _, candidate_accumulator, _,
                reward_on_until, _,
            ) = final_carry
            positive_mass = jax.scipy.special.log_ndtr(
                threshold/arrays["threshold_sd"]
            )
            omission_z = (
                threshold-candidate_accumulator
            )/arrays["threshold_sd"]
            omitted_joint = update_joint(
                joint,
                jax.scipy.special.log_ndtr(omission_z)-positive_mass,
            )
            include_omission = arrays["offset"][-1] >= reward_on_until
            joint = jnp.where(include_omission, omitted_joint, joint)
            return joint, output

        trial_inputs = (
            jnp.arange(arrays["targets"].shape[0], dtype=jnp.int32),
            arrays["targets"], arrays["sensory_mean"],
            arrays["sensory_sd"], arrays["cue_sd"],
            arrays["reward_center"], arrays["threshold"],
            arrays["acquisition_rate"], arrays["loss_rate"],
            arrays["switch_rate"], arrays["initial_state"],
            arrays["transition_event_draw"],
            arrays["transition_destination_draw"],
            arrays["tracking_error"],
        )
        _, outputs = jax.lax.scan(
            trial_scan, arrays["initial_joint"], trial_inputs
        )
        return outputs


    _change_point_closed_loop_simulation_compiled_jax = jax.jit(
        _change_point_closed_loop_simulation_jax,
        static_argnums=(2,),
    )


    def _associative_evidence_one_session_jax(
        vector, arrays, family_code, rematerialize=False, snapshot_indices=None,
        trace_mode=False,
    ):
        """Differentiable replay of the four associative learner families.

        ``trace_mode`` is a Python/static option.  It returns ``(delta, trace)``
        instead of only delta, with scalar diagnostics rather than all spatial
        maps.  It cannot be combined with ``snapshot_indices``.  The default
        recurrence and output remain unchanged.
        """
        if trace_mode and snapshot_indices is not None:
            raise ValueError("trace_mode and snapshot_indices are separate replay modes")
        initial_shape = arrays["initial_shape"]
        maximum_shape = arrays["maximum_shape"]
        tiny = jnp.finfo(initial_shape.dtype).tiny
        shape_floor = jnp.asarray(1e-9, dtype=initial_shape.dtype)
        is_positive = family_code == 0
        is_rw = family_code == 1
        is_ph = family_code == 2
        is_dual = family_code == 3
        alpha = vector[0]
        eta = jnp.where(is_ph, vector[1], 0.0)
        slow = jnp.where(is_dual, vector[0], 0.0)
        gap = jnp.where(is_dual, vector[1], 0.0)
        fast_weight = jnp.where(is_dual, vector[2], 0.0)
        fast = slow+(1.0-slow)*gap
        positive_rate = jnp.where(is_dual, fast, alpha)
        negative_rate = jnp.where(is_positive, 0.0, positive_rate)

        def effective_shape(fast_shape, slow_shape):
            return jnp.where(
                is_dual,
                fast_weight*fast_shape+(1.0-fast_weight)*slow_shape,
                fast_shape,
            )

        def process_segment(carry, start, stop, cue):
            fast_shape, slow_shape, trace, refractory_until, associability = carry
            if trace_mode:
                before_shape = effective_shape(fast_shape, slow_shape)
                before_associability = associability
            effective_start = jnp.maximum(start, refractory_until)
            duration = jnp.maximum(stop-effective_start, 0.0)
            decay = jnp.exp(-duration/arrays["eligibility_tau"])
            updated_trace = decay*trace+(1.0-decay)*cue*_associative_credit_scale_jax(arrays)
            active = duration > 0
            trace = jnp.where(active, updated_trace, trace)
            shape = effective_shape(fast_shape, slow_shape)
            expected_before_update = _associative_expected_rate_jax(shape, trace, cue, arrays)
            predicted = jnp.where(
                arrays.get("associative_update_code", 0) == 2,
                jnp.sum(cue*arrays["initial_reward_rate"]*shape),
                arrays["initial_reward_rate"]*shape,
            )*duration
            proposed_fast = fast_shape-negative_rate*associability*trace*predicted
            updated_fast = jnp.clip(
                proposed_fast,
                shape_floor, maximum_shape,
            )
            if trace_mode:
                negative_clip_l1 = jnp.sum(jnp.abs(proposed_fast-updated_fast))
            updated_slow = jnp.clip(
                slow_shape-slow*trace*predicted, shape_floor, maximum_shape,
            )
            fast_shape = jnp.where(active, updated_fast, fast_shape)
            slow_shape = jnp.where(active & is_dual, updated_slow, slow_shape)
            shape = effective_shape(fast_shape, slow_shape)
            trace_mass = jnp.sum(trace)
            expected_rate = jnp.where(arrays.get("associative_update_code", 0) > 0,
                expected_before_update, _associative_expected_rate_jax(shape, trace, cue, arrays))
            omission_surprise = 1.0-jnp.exp(
                -jnp.maximum(expected_rate, 0.0)
                *arrays["ph_outcome_interval"]
            )
            adaptation = 1.0-jnp.exp(
                -eta*duration/arrays["ph_outcome_interval"]
            )
            updated_associability = associability+adaptation*(
                omission_surprise-associability
            )
            associability = jnp.where(
                active & is_ph & (eta > 0),
                updated_associability, associability,
            )
            carry = fast_shape, slow_shape, trace, refractory_until, associability
            if trace_mode:
                # This is the actual clipped field change, not the unbounded
                # proposed update, so a saturated field cannot fake learning.
                negative_update_l1 = jnp.sum(jnp.abs(shape-before_shape))
                return carry, (
                    duration, expected_rate, omission_surprise,
                    negative_update_l1, before_associability, associability,
                    trace_mass, negative_clip_l1,
                )
            return carry

        def scan_step(carry, inputs):
            fast_shape, slow_shape, trace, refractory_until, associability = carry
            (
                sensory_mean, sensory_sd, cue_sd, current_state, trial_start,
                onset, offset, event_count, event_time,
            ) = inputs[:9]
            trace = jnp.where(trial_start, jnp.zeros_like(trace), trace)
            refractory_until = jnp.where(
                trial_start, -jnp.inf, refractory_until
            )
            shape = effective_shape(fast_shape, slow_shape)
            belief = shape/jnp.sum(shape)
            if trace_mode:
                initial_associability = associability
                initial_shape_mass = jnp.sum(shape)
            if snapshot_indices is not None:
                diagnostic_mass = jnp.sum(shape)
                diagnostic_associability = associability
            if "sensory_mass_x" in arrays:
                px, py = inputs[9].T, inputs[10].T
                kernels = (py[:, None, :]*px[None, :, :]).reshape(initial_shape.shape[0], -1)
            else:
                kernels = _associative_mass_jax(arrays["grid"], sensory_mean, sensory_sd, arrays)
            target_values = (belief @ kernels)*_associative_readout_scale_jax(arrays)
            delta = (
                target_values[vlsim.TLEFT]-target_values[vlsim.TRIGHT]
            )/arrays["value_scale"]
            delta = jnp.where(
                arrays["clip_value_difference"],
                jnp.clip(delta, -1.0, 1.0), delta,
            )

            tracked = current_state != vlsim.NONTRACKING
            safe_state = jnp.clip(current_state, vlsim.TLEFT, vlsim.TRIGHT)
            center = sensory_mean[safe_state]
            width = cue_sd[safe_state]
            if "sensory_mass_x" in arrays:
                cue = kernels[:, safe_state]
            else:
                cue = _associative_mass_jax(
                    arrays["grid"], center[None, :], jnp.asarray([width]), arrays,
                    stable_legacy=True,
                )[:, 0]
            cue = jnp.where(
                tracked, cue/jnp.maximum(jnp.sum(cue), tiny),
                jnp.zeros_like(cue),
            )

            has_reward = event_count > 0
            first_stop = jnp.where(has_reward, event_time, offset)
            carry = process_segment(
                (fast_shape, slow_shape, trace, refractory_until, associability),
                onset, first_stop, cue,
            )
            if trace_mode:
                carry, pre_segment = carry
            fast_shape, slow_shape, trace, refractory_until, associability = carry
            shape = effective_shape(fast_shape, slow_shape)
            if trace_mode:
                before_reward_shape = shape
                before_reward_associability = associability
            trace_mass = jnp.sum(trace)
            expected_rate = _associative_expected_rate_jax(shape, trace, cue, arrays)
            reward_surprise = jnp.exp(
                -jnp.maximum(expected_rate, 0.0)
                *arrays["ph_outcome_interval"]
            )
            proposed_reward_fast = fast_shape+positive_rate*associability*trace
            rewarded_fast = jnp.clip(
                proposed_reward_fast,
                shape_floor, maximum_shape,
            )
            rewarded_slow = jnp.clip(
                slow_shape+slow*trace, shape_floor, maximum_shape,
            )
            fast_shape = jnp.where(has_reward, rewarded_fast, fast_shape)
            slow_shape = jnp.where(
                has_reward & is_dual, rewarded_slow, slow_shape
            )
            associability = jnp.where(
                has_reward & is_ph & (eta > 0),
                associability+eta*(reward_surprise-associability),
                associability,
            )
            if trace_mode:
                positive_clip_l1 = jnp.where(has_reward,
                    jnp.sum(jnp.abs(proposed_reward_fast-rewarded_fast)), 0.0)
                after_reward_associability = associability
                positive_update_l1 = jnp.sum(jnp.abs(
                    effective_shape(fast_shape, slow_shape)-before_reward_shape
                ))
            trace = jnp.where(has_reward, jnp.zeros_like(trace), trace)
            refractory_until = jnp.where(
                has_reward,
                event_time+arrays["refractory_period"], refractory_until,
            )
            carry = process_segment(
                (fast_shape, slow_shape, trace, refractory_until, associability),
                jnp.where(has_reward, event_time, offset), offset, cue,
            )
            if trace_mode:
                carry, post_segment = carry
                final_shape = effective_shape(carry[0], carry[1])
                diagnostic = {
                    "associability_pre_step": initial_associability,
                    "associability_pre_reward": before_reward_associability,
                    "associability_post_reward": after_reward_associability,
                    "associability_post_step": carry[4],
                    "effective_learning_rate_pre_step": positive_rate*initial_associability,
                    "effective_learning_rate_at_reward": positive_rate*before_reward_associability,
                    "eligible_duration_pre_reward_sec": pre_segment[0],
                    "eligible_duration_post_reward_sec": post_segment[0],
                    "eligible_duration_sec": pre_segment[0]+post_segment[0],
                    "expected_rate_pre_segment_per_s": pre_segment[1],
                    "expected_rate_post_segment_per_s": post_segment[1],
                    "expected_rate_at_reward_per_s": jnp.where(has_reward, expected_rate, jnp.nan),
                    "reward_surprise": jnp.where(has_reward, reward_surprise, jnp.nan),
                    "omission_surprise_pre_segment": pre_segment[2],
                    "omission_surprise_post_segment": post_segment[2],
                    "omission_surprise_exposure_mean": jnp.where(
                        pre_segment[0]+post_segment[0] > 0,
                        (pre_segment[0]*pre_segment[2]+post_segment[0]*post_segment[2])
                        /jnp.maximum(pre_segment[0]+post_segment[0], tiny), jnp.nan,
                    ),
                    "negative_update_pre_reward_l1": pre_segment[3],
                    "negative_update_post_reward_l1": post_segment[3],
                    "negative_update_l1": pre_segment[3]+post_segment[3],
                    "positive_update_l1": positive_update_l1,
                    "negative_clip_l1": pre_segment[7]+post_segment[7],
                    "positive_clip_l1": positive_clip_l1,
                    "field_min_post_step": jnp.min(final_shape),
                    "field_max_post_step": jnp.max(final_shape),
                    "shape_mass_pre_step": initial_shape_mass,
                    "shape_mass_post_step": jnp.sum(final_shape),
                    "trace_mass_at_reward": jnp.where(has_reward, trace_mass, jnp.nan),
                    "target_values_pre_step": target_values,
                    "delta_pre_step": delta,
                    "has_reward": has_reward,
                    "event_time_sec": jnp.where(has_reward, event_time, jnp.nan),
                    "onset_sec": onset,
                    "offset_sec": offset,
                }
                return carry, (delta, diagnostic)
            if snapshot_indices is not None:
                return carry, (
                    (delta, target_values, diagnostic_mass, diagnostic_associability),
                    belief,
                )
            return carry, delta

        inputs = (
            arrays["sensory_mean"], arrays["sensory_sd"], arrays["cue_sd"],
            arrays["current_state"], arrays["trial_start"],
            arrays["onset"], arrays["offset"], arrays["event_count"],
            arrays["event_time"],
        )
        if "sensory_mass_x" in arrays:
            inputs += (arrays["sensory_mass_x"], arrays["sensory_mass_y"])
        initial_carry = (
            initial_shape, initial_shape, jnp.zeros_like(initial_shape),
            -jnp.inf, arrays["ph_initial_associability"],
        )
        scan_function = jax.checkpoint(scan_step) if rematerialize else scan_step
        if snapshot_indices is not None:
            # Only selected maps enter the carry/output. Never materialize a
            # time x grid array for the entire session.
            snapshots = jnp.zeros(
                (snapshot_indices.shape[0], initial_shape.shape[0]),
                dtype=initial_shape.dtype,
            )

            def capture_step(carry, indexed_inputs):
                learner_carry, snapshots, cursor = carry
                index, step_inputs = indexed_inputs
                learner_carry, (scalars, belief) = scan_step(learner_carry, step_inputs)
                wanted = index == snapshot_indices[jnp.minimum(
                    cursor, snapshot_indices.shape[0]-1,
                )]
                snapshots = jax.lax.cond(
                    wanted, lambda x: x.at[cursor].set(belief), lambda x: x,
                    snapshots,
                )
                return (learner_carry, snapshots, cursor+wanted.astype(jnp.int32)), scalars

            (_, snapshots, _), scalars = jax.lax.scan(
                capture_step, (initial_carry, snapshots, jnp.int32(0)),
                (jnp.arange(arrays["current_state"].shape[0]), inputs),
            )
            return scalars, snapshots
        _, evidence = jax.lax.scan(scan_function, initial_carry, inputs)
        return evidence


    def _associative_internal_trace_impl_jax(vector, arrays, family_code):
        return _associative_evidence_one_session_jax(
            vector, arrays, family_code, trace_mode=True,
        )


    _associative_internal_trace_compiled_jax = jax.jit(
        _associative_internal_trace_impl_jax, static_argnums=(2,),
    )


    def _transition_nll_one_session_jax(evidence, arrays, return_probabilities=False):
        tiny = jnp.finfo(evidence.dtype).tiny
        n_trials = arrays["states_2d"].shape[0]
        n_intervals = arrays["states_2d"].shape[1]-1
        evidence = evidence.reshape((n_trials, n_intervals))
        latency = arrays.get("readout_delay_steps", arrays["latency_steps"])
        index = jnp.arange(n_intervals)
        source = jnp.maximum(index-latency, 0)
        delayed = evidence[:, source]
        current = arrays["states_2d"][:, :-1]
        following = arrays["states_2d"][:, 1:]
        acquisition = arrays["acquisition_rate"][:, None]
        loss = arrays["loss_rate"][:, None]
        switching = arrays["switch_rate"][:, None]

        p_left = jax.nn.sigmoid(arrays["beta_acquisition"]*delayed)
        acquisition_event_rate = jnp.where(
            following == vlsim.TLEFT,
            acquisition*p_left,
            acquisition*(1.0-p_left),
        )
        other = jnp.where(
            current == vlsim.TLEFT, vlsim.TRIGHT, vlsim.TLEFT
        )
        advantage = jnp.where(
            other == vlsim.TLEFT, delayed, -delayed
        )
        loss_rate = 2.0*loss*jax.nn.sigmoid(
            arrays["beta_loss"]*advantage
        )
        switch_rate = switching*jnp.exp(jnp.clip(
            arrays["beta_switch"]*advantage, -50.0, 50.0
        ))
        tracked_total = loss_rate+switch_rate
        is_nontracking = current == vlsim.NONTRACKING
        total_rate = jnp.where(is_nontracking, acquisition, tracked_total)
        selected_rate = jnp.where(
            is_nontracking,
            acquisition_event_rate,
            jnp.where(following == vlsim.NONTRACKING, loss_rate, switch_rate),
        )
        valid_transition = jnp.where(
            is_nontracking,
            (following == vlsim.TLEFT) | (following == vlsim.TRIGHT),
            (following == vlsim.NONTRACKING) | (following == other),
        )
        stayed = following == current
        event_probability = -jnp.expm1(-total_rate*arrays["dt"])
        if return_probabilities:
            stay = jnp.exp(-total_rate*arrays["dt"])
            tracked_event = -jnp.expm1(-tracked_total*arrays["dt"])
            loss_probability = tracked_event*loss_rate/jnp.maximum(tracked_total, tiny)
            switch_probability = tracked_event*switch_rate/jnp.maximum(tracked_total, tiny)
            tracking_row = jnp.stack((
                jnp.where(current == vlsim.TLEFT, stay, switch_probability),
                jnp.where(current == vlsim.TRIGHT, stay, switch_probability),
                loss_probability,
            ), axis=-1)
            acquisition_row = jnp.stack((
                event_probability*p_left, event_probability*(1-p_left), stay,
            ), axis=-1)
            return jnp.where(is_nontracking[..., None], acquisition_row, tracking_row), delayed
        if "event_exposure" in arrays:
            exit_rates = jnp.stack((
                jnp.where(is_nontracking, acquisition*p_left,
                          jnp.where(current == vlsim.TLEFT, 0., switch_rate)),
                jnp.where(is_nontracking, acquisition*(1-p_left),
                          jnp.where(current == vlsim.TRIGHT, 0., switch_rate)),
                jnp.where(is_nontracking, 0., loss_rate),
            ), axis=-1)
            event_counts = jax.nn.one_hot(following, 3)*((following != current)[..., None])
            return transition_likelihood.conditional_event_exposure_nll(
                exit_rates, event_counts, (following == current).astype(evidence.dtype),
                arrays["dt"], normalize=False, xp=jnp,
                probability_floor=tiny, maximum_integrated_hazard=None,
                clip_survival=False, accumulation_dtype=jnp.float64,
            )
        event_log_probability = (
            jnp.log(jnp.maximum(event_probability, tiny))
            +jnp.log(jnp.maximum(
                selected_rate/jnp.maximum(total_rate, tiny), tiny
            ))
        )
        log_probability = jnp.where(
            stayed, -total_rate*arrays["dt"],
            jnp.where(valid_transition, event_log_probability, jnp.log(tiny)),
        )
        # Mixed mode performs the recurrence in float32 but preserves a stable
        # session-level objective by accumulating millions of terms in x64.
        return -jnp.sum(log_probability, dtype=jnp.float64)


    def _associative_total_objective_jax(
        vector, arrays, family_code, rematerialize=False,
    ):
        vector = jnp.pad(vector, (0, max(3-vector.shape[0], 0)))
        def one_session(session_arrays):
            evidence = _associative_evidence_one_session_jax(
                vector, session_arrays, family_code, rematerialize
            )
            return _transition_nll_one_session_jax(evidence, session_arrays)
        return jnp.sum(jax.vmap(one_session)(arrays))


    def _associative_objective_no_remat_jax(vector, arrays, family_code):
        return _associative_total_objective_jax(
            vector, arrays, family_code, False
        )


    def _associative_objective_remat_jax(vector, arrays, family_code):
        return _associative_total_objective_jax(
            vector, arrays, family_code, True
        )


    _associative_value_and_grad_jax = jax.jit(
        jax.value_and_grad(_associative_objective_remat_jax),
        static_argnums=(2,),
    )

    _associative_objective_jax = jax.jit(
        _associative_objective_no_remat_jax,
        static_argnums=(2,),
    )

    def _associative_value_and_forward_grad(vector, arrays, family_code):
        """Value and forward-mode gradient for 2--3 parameter learners."""
        objective = lambda candidate: _associative_objective_no_remat_jax(
            candidate, arrays, family_code
        )
        return objective(vector), jax.jacfwd(objective)(vector)

    _associative_value_and_forward_grad_jax = jax.jit(
        _associative_value_and_forward_grad,
        static_argnums=(2,),
    )


    def _change_point_evidence_one_session_jax(vector, arrays):
        """Forward-only Bayesian change-point replay on one fixed history."""
        timing_sd, shift_sigma = vector
        run_maximum = arrays["initial_joint"].shape[0]
        lengths = jnp.arange(1, run_maximum+1, dtype=jnp.float64)
        programmed = arrays["programmed_lengths"]
        safe_timing_sd = jnp.maximum(timing_sd, 1e-6)
        z = (lengths[:, None]-programmed[None, :])/safe_timing_sd
        soft_length_probability = jnp.sum(jnp.exp(-0.5*z*z), axis=1)
        hard_length_probability = (
            (lengths >= arrays["minimum_block"])
            &(lengths <= arrays["maximum_block"])
        ).astype(jnp.float64)
        length_probability = jnp.where(
            timing_sd <= 1e-8,
            hard_length_probability, soft_length_probability,
        )
        length_probability /= jnp.sum(length_probability)
        survival = jnp.cumsum(length_probability[::-1])[::-1]
        hazard = jnp.where(
            survival > 0, length_probability/survival, 0.0
        ).at[-1].set(1.0)

        displacement = jnp.linalg.norm(
            arrays["grid"][:, None, :]-arrays["grid"][None, :, :],
            axis=2,
        )
        allowed = arrays["allowed_location"][None, :]
        hard_weight = allowed & (
            displacement >= arrays["minimum_shift"]
        )
        hard_count = jnp.sum(hard_weight, axis=1, keepdims=True)
        hard_weight = jnp.where(
            hard_count > 0, hard_weight, jnp.broadcast_to(
                allowed, hard_weight.shape
            )
        ).astype(jnp.float64)
        safe_shift_sigma = jnp.maximum(shift_sigma, 1e-6)
        soft_weight = jax.nn.sigmoid(
            (displacement-arrays["minimum_shift"])/safe_shift_sigma
        )*allowed
        transition_weight = jnp.where(
            shift_sigma <= 1e-8, hard_weight, soft_weight
        )
        transition = transition_weight/jnp.sum(
            transition_weight, axis=1, keepdims=True
        )

        reward_variance = arrays["reward_sigma"]**2

        def expected_reward_kernel(mean, sensory_sd):
            sensory_variance = jnp.maximum(sensory_sd, 0.0)**2
            total_variance = reward_variance+sensory_variance
            attenuation = reward_variance/total_variance
            squared_distance = jnp.sum(
                (arrays["grid"]-mean)**2, axis=1
            )
            return attenuation*jnp.exp(
                -0.5*squared_distance/total_variance
            )

        def normalize_log_weight(log_weight):
            shifted = log_weight-jnp.max(log_weight)
            weight = jnp.exp(jnp.clip(shifted, -745.0, 0.0))
            return weight/jnp.sum(weight)

        def update_joint(joint, log_likelihood):
            log_weight = jnp.log(jnp.maximum(joint, 1e-300))
            log_weight = log_weight+log_likelihood[None, :]
            shifted = log_weight-jnp.max(log_weight)
            posterior = jnp.exp(jnp.clip(shifted, -745.0, 0.0))
            return posterior/jnp.sum(posterior)

        def advance(joint):
            reset = jnp.sum(hazard[:, None]*joint, axis=0)
            predicted = jnp.zeros_like(joint)
            predicted = predicted.at[1:].set(
                (1.0-hazard[:-1, None])*joint[:-1]
            )
            predicted = predicted.at[0].set(reset @ transition)
            return predicted/jnp.sum(predicted)

        n_trials = arrays["states_2d"].shape[0]
        n_intervals = arrays["states_2d"].shape[1]-1

        def by_trial(value):
            return value.reshape(
                (n_trials, n_intervals)+value.shape[1:]
            )

        def trial_scan(joint, trial_inputs):
            (
                trial_index, sensory_mean, sensory_sd, cue_sd, current_state,
                onset, offset, threshold, closeness, reward_count,
                event_count, event_time, event_update,
            ) = trial_inputs
            joint = jax.lax.cond(
                trial_index > 0, advance, lambda value: value, joint
            )
            spatial_prior = jnp.sum(joint, axis=0)
            log_spatial_prior = jnp.log(jnp.maximum(
                spatial_prior, 1e-300
            ))

            def interval_scan(carry, interval_inputs):
                cumulative_log_likelihood, accumulator, reward_on_until = carry
                (
                    sensory_mean, sensory_sd, cue_sd, current_state,
                    onset, offset, threshold, closeness, reward_count,
                    event_count, event_time, event_update,
                ) = interval_inputs
                positive_mass = jax.scipy.special.log_ndtr(
                    threshold/arrays["threshold_sd"]
                )
                posterior_log = (
                    log_spatial_prior+cumulative_log_likelihood
                )
                posterior_belief = normalize_log_weight(posterior_log)
                forced = onset < reward_on_until
                z_survival = (
                    threshold-accumulator
                )/arrays["threshold_sd"]
                survival_belief = normalize_log_weight(
                    posterior_log
                    +jax.scipy.special.log_ndtr(z_survival)-positive_mass
                )
                belief = jnp.where(
                    forced, posterior_belief, survival_belief
                )

                left_kernel = expected_reward_kernel(
                    sensory_mean[vlsim.TLEFT], sensory_sd[vlsim.TLEFT]
                )
                right_kernel = expected_reward_kernel(
                    sensory_mean[vlsim.TRIGHT], sensory_sd[vlsim.TRIGHT]
                )
                delta = (
                    jnp.sum(belief*left_kernel)
                    -jnp.sum(belief*right_kernel)
                )/arrays["value_scale"]
                delta = jnp.where(
                    arrays["clip_value_difference"],
                    jnp.clip(delta, -1.0, 1.0), delta,
                )

                tracked = current_state != vlsim.NONTRACKING
                safe_state = jnp.clip(
                    current_state, vlsim.TLEFT, vlsim.TRIGHT
                )
                tracked_kernel = expected_reward_kernel(
                    sensory_mean[safe_state], cue_sd[safe_state]
                )
                candidate_points = closeness*(
                    1.0+(arrays["point_scalar"]-1.0)*tracked_kernel
                )
                candidate_points = jnp.where(
                    tracked,
                    candidate_points, jnp.zeros_like(candidate_points),
                )

                has_reward = event_count > 0
                used_updates = jnp.where(
                    has_reward, event_update, reward_count
                )
                accumulator = accumulator+candidate_points*used_updates
                event_z = (
                    accumulator-threshold
                )/arrays["threshold_sd"]
                event_log_density = (
                    -0.5*event_z*event_z
                    -jnp.log(
                        arrays["threshold_sd"]*jnp.sqrt(2.0*jnp.pi)
                    )
                    -positive_mass
                )
                cumulative_log_likelihood = jnp.where(
                    has_reward,
                    cumulative_log_likelihood+event_log_density,
                    cumulative_log_likelihood,
                )
                accumulator = jnp.where(
                    has_reward,
                    candidate_points*(reward_count-event_update),
                    accumulator,
                )
                reward_on_until = jnp.where(
                    has_reward,
                    event_time+arrays["reward_duration"],
                    reward_on_until,
                )
                return (
                    cumulative_log_likelihood,
                    accumulator, reward_on_until,
                ), delta

            interval_inputs = (
                sensory_mean, sensory_sd, cue_sd, current_state,
                onset, offset, threshold, closeness, reward_count,
                event_count, event_time, event_update,
            )
            initial_interval_carry = (
                jnp.zeros(arrays["grid"].shape[0], dtype=jnp.float64),
                jnp.zeros(arrays["grid"].shape[0], dtype=jnp.float64),
                -jnp.inf,
            )
            final_interval_carry, evidence = jax.lax.scan(
                interval_scan, initial_interval_carry, interval_inputs
            )
            cumulative_log_likelihood, accumulator, reward_on_until = (
                final_interval_carry
            )
            final_threshold = threshold[-1]
            positive_mass = jax.scipy.special.log_ndtr(
                final_threshold/arrays["threshold_sd"]
            )
            omission_z = (
                final_threshold-accumulator
            )/arrays["threshold_sd"]
            omission_log_likelihood = (
                jax.scipy.special.log_ndtr(omission_z)-positive_mass
            )
            include_omission = offset[-1] >= reward_on_until
            cumulative_log_likelihood = jnp.where(
                include_omission,
                cumulative_log_likelihood+omission_log_likelihood,
                cumulative_log_likelihood,
            )
            joint = update_joint(joint, cumulative_log_likelihood)
            return joint, evidence

        trial_inputs = (
            jnp.arange(n_trials, dtype=jnp.int32),
            by_trial(arrays["sensory_mean"]),
            by_trial(arrays["sensory_sd"]),
            by_trial(arrays["cue_sd"]),
            by_trial(arrays["current_state"]),
            by_trial(arrays["onset"]), by_trial(arrays["offset"]),
            by_trial(arrays["threshold"]),
            by_trial(arrays["closeness"]),
            by_trial(arrays["reward_count"]),
            by_trial(arrays["event_count"]),
            by_trial(arrays["event_time"]),
            by_trial(arrays["event_update"]),
        )
        _, evidence = jax.lax.scan(
            trial_scan, arrays["initial_joint"], trial_inputs
        )
        return evidence


    def _change_point_total_objective_jax(vector, arrays):
        def one_session(session_arrays):
            evidence = _change_point_evidence_one_session_jax(
                vector, session_arrays
            )
            return _transition_nll_one_session_jax(evidence, session_arrays)
        return jnp.sum(jax.vmap(one_session)(arrays))


    _change_point_objective_jax = jax.jit(
        _change_point_total_objective_jax
    )

    def _change_point_value_and_forward_grad(vector, arrays):
        """Value and forward-mode gradient for the two CP parameters."""
        objective = lambda candidate: _change_point_total_objective_jax(
            candidate, arrays
        )
        return objective(vector), jax.jacfwd(objective)(vector)

    _change_point_value_and_forward_grad_jax = jax.jit(
        _change_point_value_and_forward_grad
    )
else:
    _associative_closed_loop_simulation_compiled_jax = None
    _associative_internal_trace_compiled_jax = None
    _change_point_closed_loop_simulation_compiled_jax = None
    _associative_value_and_grad_jax = None
    _associative_objective_jax = None
    _associative_value_and_forward_grad_jax = None
    _change_point_objective_jax = None
    _change_point_value_and_forward_grad_jax = None


def associative_internal_trace(family, parameters, prepared, *, config=None):
    """Replay one unchanged history and return exact, map-free learner traces.

    ``prepared`` is a single-session dictionary from
    :func:`_prepare_associative_jax_session`, or a simulator result when
    ``config`` is supplied.  This is a diagnostic replay, not a new simulation:
    observed states, sensory evidence and reward times are never changed.

    All values returned are NumPy arrays with one row per state interval;
    ``target_values_pre_step`` has two columns. Times are trial-relative seconds,
    ``trial_index`` and ``step_index`` are zero-based. ``delta_pre_step`` is
    exactly the original causal evidence.  The reward update uses
    ``associability_pre_reward``; reward surprise then updates associability for
    subsequent evidence. Legacy omission surprise is computed after each
    segment's spatial update; rate modes use the pre-update current-cue hazard
    for predictable surprise. Segment duration excludes
    the refractory period and eligibility is reset at each trial start.

    ``*_update_l1`` measure actual clipped changes in the unnormalized field
    (not normalized-map displacement). Both sides of a mid-step reward are
    reported separately. Reward-specific surprises/rates/times are NaN when no
    reward occurs. ``first_reward_time_sec`` is a retrospective alignment aid,
    repeated across its trial, and is never fed into predictions.  No time x
    spatial-grid array is allocated.  Default replay and fitting are unaffected.
    """
    if jax is None:
        raise ImportError("Associative internal tracing requires JAX")
    if family not in _ASSOCIATIVE_FAMILY_CODES:
        raise ValueError(f"No associative internal trace for family {family!r}")
    if "state_simulation" in prepared:
        if config is None:
            raise ValueError("config is required when prepared is a simulator result")
        prepared = _prepare_associative_jax_session(prepared, config)
    arrays = {key: jnp.asarray(value) for key, value in prepared.items()}
    vector = _encode_parameters(family, parameters)
    vector = jnp.asarray(
        np.pad(vector, (0, max(3-len(vector), 0))),
        dtype=arrays["initial_shape"].dtype,
    )
    _, diagnostic = _associative_internal_trace_compiled_jax(
        vector, arrays, _ASSOCIATIVE_FAMILY_CODES[family],
    )
    result = {key: np.asarray(value) for key, value in diagnostic.items()}
    starts = np.asarray(prepared["trial_start"], dtype=bool)
    result["trial_index"] = np.cumsum(starts, dtype=np.int64)-1
    start_indices = np.maximum.accumulate(np.where(starts, np.arange(len(starts)), 0))
    result["step_index"] = np.arange(len(starts))-start_indices
    actual = result["has_reward"]
    first_by_trial = np.minimum.reduceat(
        np.where(actual, result["event_time_sec"], np.inf), np.flatnonzero(starts),
    )
    first_by_trial[~np.isfinite(first_by_trial)] = np.nan
    result["first_reward_time_sec"] = first_by_trial[result["trial_index"]]
    result["is_first_reward_in_trial"] = (
        actual & (result["event_time_sec"] == result["first_reward_time_sec"])
    )
    return result


def dense_true_parameter_table():
    """Return the agreed dense generating grid for all five families."""
    rows = []
    for family in ("positive_evidence", "rescorla_wagner"):
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            rows.append({"family": family, "alpha": alpha})
    for alpha in (0.25, 0.5, 0.75, 1.0):
        for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
            rows.append({"family": "pearce_hall", "alpha": alpha, "eta": eta})
    for timing in (0.0, 2.5, 5.0, 7.5, 10.0):
        for shift in (0.0, 1.25, 2.5, 3.75, 5.0):
            rows.append({
                "family": "change_point", "timing_sd_trials": timing,
                "shift_sigma_deg": shift,
            })
    for slow in (0.0, 0.25, 0.5):
        for gap in (0.25, 0.625, 1.0):
            fast = slow+(1.0-slow)*gap
            for weight in (0.25, 0.5, 0.75):
                rows.append({
                    "family": "dual_timescale", "alpha_slow": slow,
                    "alpha_gap": gap, "alpha_fast": fast,
                    "fast_weight": weight,
                })
    table = pd.DataFrame(rows)
    table.insert(0, "parameter_id", [
        f"{family}_{index:03d}"
        for index, family in enumerate(table["family"], 1)
    ])
    return table


def reference_design_table():
    """The first dense-recovery design selected before the full factorial."""
    return pd.DataFrame([{
        "design_id": "reference_medium",
        "n_sessions": 5,
        "trials_per_session": 270,
        "active_trial_duration_sec": 18.0,
        "inter_trial_interval_sec": 2.0,
        "session_duration_min": 90.0,
        "reward_location_mean_trials": 60,
        "reward_block_min_trials": 55,
        "reward_block_max_trials": 65,
        "visibility_levels": (0.6, 0.8, 1.0),
        "association_strength": "medium",
        "initial_prior": "uniform",
    }])


def filter_condition_profile(profile, visibility_levels=(0.6, 0.8, 1.0)):
    """Select dynamic-background SM3 rows and balance the requested levels."""
    table = pd.DataFrame(profile).copy()
    levels = tuple(float(value) for value in visibility_levels)
    dynamic = table.loc[np.isclose(table["background_noise_lvl"], 1)].copy()
    selected = []
    for level in levels:
        match = dynamic.loc[np.isclose(dynamic["target_visibility"], level)]
        if match.empty:
            raise ValueError(f"condition profile has no visibility {level:g}")
        selected.append(match.iloc[[0]])
    output = pd.concat(selected, ignore_index=True)
    output["condition_index"] = np.arange(len(output), dtype=int)
    return output


def _family_parameters(row):
    row = dict(row)
    family = str(row["family"])
    if family in {"positive_evidence", "rescorla_wagner"}:
        return {"alpha": float(row["alpha"])}
    if family == "pearce_hall":
        return {"alpha": float(row["alpha"]), "eta": float(row["eta"])}
    if family == "change_point":
        return {
            "timing_sd_trials": float(row["timing_sd_trials"]),
            "shift_sigma_deg": float(row["shift_sigma_deg"]),
        }
    if family == "dual_timescale":
        return {
            "alpha_slow": float(row["alpha_slow"]),
            "alpha_gap": float(row["alpha_gap"]),
            "alpha_fast": float(row["alpha_fast"]),
            "fast_weight": float(row["fast_weight"]),
        }
    raise ValueError(f"unknown family {family!r}")


def _simulate_one_session(family, parameters, common):
    kwargs = dict(common)
    # ``jax_precision`` configures the compiled associative simulator only.
    # This function is the NumPy/reference path (including the task-informed
    # change-point learner), whose public simulation functions do not accept
    # that implementation-specific keyword.
    kwargs.pop("jax_precision", None)
    if family == "positive_evidence":
        return vlsim.simulate_positive_event_accumulator_closed_loop(
            positive_learning_rate=parameters["alpha"], **kwargs
        )
    if family == "rescorla_wagner":
        return vlsim.simulate_prediction_error_rw_closed_loop(
            rw_learning_rate=parameters["alpha"], **kwargs
        )
    if family == "pearce_hall":
        return vlsim.simulate_pearce_hall_closed_loop(
            learning_rate_scale=parameters["alpha"],
            associability_rate=parameters["eta"], **kwargs,
        )
    if family == "change_point":
        return vlsim.simulate_bayesian_change_point_closed_loop(
            change_point_timing_sd_trials=parameters["timing_sd_trials"],
            change_point_shift_sigma_deg=parameters["shift_sigma_deg"],
            **kwargs,
        )
    if family == "dual_timescale":
        return vlsim.simulate_dual_timescale_prediction_error_closed_loop(
            fast_learning_rate=parameters["alpha_fast"],
            slow_learning_rate=parameters["alpha_slow"],
            fast_weight=parameters["fast_weight"], **kwargs,
        )
    raise ValueError(f"unknown family {family!r}")


def _simulate_one_associative_session_jax(family, parameters, common):
    """Generate one compact closed-loop recovery session with JAX."""
    prepared = _prepare_associative_jax_simulation(
        family, parameters, common
    )
    outputs = _associative_closed_loop_simulation_compiled_jax(
        prepared["vector"], prepared["arrays"],
        _ASSOCIATIVE_FAMILY_CODES[family], prepared["latency_steps"],
    )
    outputs[0].block_until_ready()
    (
        current_state, following_state, event_count,
        event_time, closeness, value_difference,
    ) = [np.asarray(value) for value in outputs]
    n_trials = prepared["n_trials"]
    n_intervals = prepared["n_intervals"]
    states = np.empty((n_trials, n_intervals+1), dtype=np.int8)
    states[:, :-1] = current_state.astype(np.int8)
    states[:, 1:] = following_state.astype(np.int8)
    event_count = event_count.astype(np.int16)
    reward_event_times = [
        event_time[trial, event_count[trial] > 0].astype(float)
        for trial in range(n_trials)
    ]

    schedule = prepared["schedule"]
    reward_emission = dict(schedule.get("reward_emission", {}))
    reward_emission["closeness"] = closeness.astype(float)
    schedule.update({
        "reward_event": event_count > 0,
        "reward_event_count": event_count,
        "reward_event_times_sec": reward_event_times,
        "reward_emission": reward_emission,
    })
    trial_parameters = prepared["trial_parameters"]
    state_parameters = {
        "n_trials": n_trials,
        "trial_duration_sec": float(common["trial_duration_sec"]),
        "dt": prepared["dt"],
        "trial_acquisition_rate_per_s": trial_parameters[
            "acquisition_rate_per_s"
        ],
        "trial_loss_rate_per_s": trial_parameters["loss_rate_per_s"],
        "trial_switch_rate_per_s": trial_parameters["switch_rate_per_s"],
        "trial_sensory_sd_typical_speed_deg": trial_parameters[
            "sensory_sd_typical_speed_deg"
        ],
        "trial_beta_velocity": trial_parameters["beta_velocity"],
        "sensorimotor_latency_sec": float(
            common["sensorimotor_latency_sec"]
        ),
        "simulation_backend": "jax",
    }
    rate_settings = vlrate.settings(common)
    state_parameters.update(
        associative_update=rate_settings["update"],
        associative_reference_area_deg2=rate_settings["reference_area_deg2"],
        associative_max_rate_per_s=rate_settings["max_rate_per_s"],
        associative_schema=rate_settings["schema"],
        rw_initial_reward_rate_per_s=float(common["rw_initial_reward_rate_per_s"]),
        readout_delay_steps=int(prepared["latency_steps"])+1,
    )
    sensory = prepared["sensory"]
    return {
        "schema": "vl2-associative-closed-loop-recovery-jax-v1",
        "agent": family,
        "state_simulation": {
            "states": states,
            "value_difference_evidence_left_minus_right": value_difference,
            "sensory_target_mean_deg": sensory["posterior_mean_deg"],
            "sensory_target_sd_deg": sensory["posterior_sd_deg"],
            "parameters": state_parameters,
        },
        "environment": schedule,
        "simulation_backend": "jax",
    }


def _simulate_one_change_point_session_jax(parameters, common):
    """Generate one compact closed-loop change-point session with JAX."""
    prepared = _prepare_change_point_jax_simulation(parameters, common)
    outputs = _change_point_closed_loop_simulation_compiled_jax(
        prepared["vector"], prepared["arrays"],
        prepared["latency_steps"],
    )
    outputs[0].block_until_ready()
    (
        current_state, following_state, event_count,
        event_time, closeness, value_difference,
    ) = [np.asarray(value) for value in outputs]
    n_trials = prepared["n_trials"]
    n_intervals = prepared["n_intervals"]
    states = np.empty((n_trials, n_intervals+1), dtype=np.int8)
    states[:, :-1] = current_state.astype(np.int8)
    states[:, 1:] = following_state.astype(np.int8)
    event_count = event_count.astype(np.int16)
    reward_event_times = [
        event_time[trial, event_count[trial] > 0].astype(float)
        for trial in range(n_trials)
    ]

    schedule = prepared["schedule"]
    reward_emission = dict(schedule.get("reward_emission", {}))
    reward_emission["closeness"] = closeness.astype(float)
    schedule.update({
        "reward_event": event_count > 0,
        "reward_event_count": event_count,
        "reward_event_times_sec": reward_event_times,
        "reward_emission": reward_emission,
    })
    trial_parameters = prepared["trial_parameters"]
    block_range = common.get("change_point_block_length_range")
    if block_range is None:
        block_range = schedule["parameters"].get(
            "reward_block_length_range"
        )
    sensory = prepared["sensory"]
    return {
        "schema": "vl2-change-point-closed-loop-recovery-jax-v1",
        "agent": "change_point",
        "state_simulation": {
            "states": states,
            "value_difference_evidence_left_minus_right": value_difference,
            "sensory_target_mean_deg": sensory["posterior_mean_deg"],
            "sensory_target_sd_deg": sensory["posterior_sd_deg"],
            "parameters": {
                "n_trials": n_trials,
                "trial_duration_sec": float(common["trial_duration_sec"]),
                "dt": prepared["dt"],
                "trial_acquisition_rate_per_s": trial_parameters[
                    "acquisition_rate_per_s"
                ],
                "trial_loss_rate_per_s": trial_parameters[
                    "loss_rate_per_s"
                ],
                "trial_switch_rate_per_s": trial_parameters[
                    "switch_rate_per_s"
                ],
                "trial_sensory_sd_typical_speed_deg": trial_parameters[
                    "sensory_sd_typical_speed_deg"
                ],
                "trial_beta_velocity": trial_parameters["beta_velocity"],
                "sensorimotor_latency_sec": float(
                    common["sensorimotor_latency_sec"]
                ),
                "change_point_block_length_range": block_range,
                "change_point_timing_sd_trials": float(
                    parameters["timing_sd_trials"]
                ),
                "change_point_shift_sigma_deg": float(
                    parameters["shift_sigma_deg"]
                ),
                "change_point_run_support_maximum_trials": prepared[
                    "run_maximum"
                ],
                "simulation_backend": "jax",
            },
        },
        "environment": schedule,
        "simulation_backend": "jax",
    }
def _compact_recovery_session(observed):
    """Keep only arrays consumed by recovery replay and likelihood code.

    The full closed-loop result is designed for plotting and can exceed
    45 MB per session. Recovery needs the latent states, causal sensory
    estimates, reward events, and a small amount of task metadata only.
    """
    state = observed["state_simulation"]
    environment = observed["environment"]
    compact_state = {
        "states": state["states"],
        "parameters": state["parameters"],
    }
    for key in ("sensory_target_mean_deg", "sensory_target_sd_deg"):
        if key in state:
            compact_state[key] = state[key]

    compact_environment = {
        "geometry": environment["geometry"],
        "parameters": environment["parameters"],
        "reward_event_count": environment["reward_event_count"],
        "reward_event_times_sec": environment["reward_event_times_sec"],
        "trial_reward_threshold_points": environment.get(
            "trial_reward_threshold_points"
        ),
        "reward_emission": {
            "closeness": environment["reward_emission"]["closeness"]
        },
    }
    if (
        "sensory_target_mean_deg" not in compact_state
        or "sensory_target_sd_deg" not in compact_state
    ):
        compact_environment["target_position_deg"] = environment[
            "target_position_deg"
        ]
    return {
        "schema": observed.get("schema"),
        "agent": observed.get("agent"),
        "state_simulation": compact_state,
        "environment": compact_environment,
        "simulation_backend": observed.get("simulation_backend", "numpy"),
        "recovery_compact": True,
    }


def _simulation_session_cache_key(
    family, parameters, config, replicate, session_index,
):
    """Stable key for one independently simulated recovery session."""
    import joblib

    cache_config = dict(config)
    # Scoring representation never changes the generated session history.
    cache_config.pop("likelihood", None)
    cache_config.pop("n_sessions", None)
    implementation = (
        "change-point-jax-v1"
        if str(family) == "change_point"
        and str(config.get("simulation_backend", "")).lower() == "jax"
        else "default-v1"
    )
    if (family in _ASSOCIATIVE_FAMILY_CODES
            and vlrate.settings(config["replay_kwargs"])["code"] > 0):
        implementation = vlrate.SCHEMA
    return joblib.hash((
        "within-family-simulation-v1", implementation,
        str(family), dict(parameters),
        cache_config, int(replicate), int(session_index),
    ))


def simulate_family_sessions(
    family, parameters, config, *, replicate=0, session_cache=None,
):
    """Generate independently reset sessions sharing learner parameters.

    ``session_cache`` is an optional mutable mapping owned by the caller. Its
    entries are individual sessions rather than whole multi-session datasets,
    so increasing ``n_sessions`` reuses every matching session already
    simulated. Keeping the cache outside this module also preserves it across
    ``importlib.reload(vlrecover)`` calls in a notebook.
    """
    sessions = []
    base = dict(config["simulator_kwargs"])
    if family in _ASSOCIATIVE_FAMILY_CODES:
        simulation_units, replay_units = vlrate.settings(base), vlrate.settings(config["replay_kwargs"])
        if simulation_units != replay_units:
            raise ValueError("Simulation and replay associative settings must match; set both explicitly")
    requested_backend = str(config.get(
        "simulation_backend", "jax" if jax is not None else "numpy"
    )).strip().lower()
    if requested_backend not in {"jax", "numpy"}:
        raise ValueError("simulation_backend must be 'jax' or 'numpy'")
    if requested_backend == "jax" and jax is None:
        raise ImportError("simulation_backend='jax' requires jax and jaxlib")
    for session_index in range(int(config["n_sessions"])):
        cache_key = None
        if session_cache is not None:
            cache_key = _simulation_session_cache_key(
                family, parameters, config, replicate, session_index
            )
            if cache_key in session_cache:
                sessions.append(session_cache[cache_key])
                continue
        offset = 100_000*int(replicate)+1_000*session_index
        common = dict(base)
        common["jax_precision"] = _jax_precision_name(config)
        common.update({
            "seed": int(config["seed"])+offset,
            "environment_seed": int(config["environment_seed"])+offset,
            "reward_error_seed": int(config["reward_error_seed"])+offset,
        })
        common["value_difference_scale"] = float(
            config["replay_kwargs"][
                "ideal_value_difference_scale"
                if family == "change_point"
                else "rw_value_difference_scale"
            ]
        )
        if requested_backend == "jax":
            if family in _ASSOCIATIVE_FAMILY_CODES:
                observed = _simulate_one_associative_session_jax(
                    family, parameters, common
                )
            elif family == "change_point":
                observed = _simulate_one_change_point_session_jax(
                    parameters, common
                )
            else:
                raise ValueError(f"unknown family {family!r}")
        else:
            observed = _simulate_one_session(family, parameters, common)
            observed["simulation_backend"] = "numpy"
        if bool(config.get("compact_recovery_sessions", False)):
            observed = _compact_recovery_session(observed)
        if session_cache is not None:
            session_cache[cache_key] = observed
        sessions.append(observed)
    return sessions


def _candidate_evidence(observed, family, parameters, config):
    replay = dict(config["replay_kwargs"])
    associative_keys = {
        "belief_grid_shape", "prior_sd_deg", "prior_type",
        "threshold_sd_points", "ideal_value_difference_scale",
        "rw_value_difference_scale", "clip_value_difference",
        "rw_eligibility_time_constant_sec", "rw_refractory_period_sec",
        "rw_initial_reward_rate_per_s",
        "rw_sensory_sd_typical_speed_deg", "rw_sensory_beta_velocity",
        "rw_initial_sensory_sd_deg", "ph_initial_associability",
        "ph_outcome_interval_sec",
        "associative_update", "associative_reference_area_deg2",
        "associative_max_rate_per_s",
    }
    associative_replay = {
        key: value for key, value in replay.items()
        if key in associative_keys
    }
    if (
        "rw_initial_sensory_sd_deg" not in associative_replay
        and "initial_sensory_sd_deg" in replay
    ):
        associative_replay["rw_initial_sensory_sd_deg"] = replay[
            "initial_sensory_sd_deg"
        ]
    if family == "positive_evidence":
        return vlsim._replay_value_evidence(
            observed, "rescorla_wagner_model_free",
            rw_positive_learning_rate=parameters["alpha"],
            rw_negative_learning_rate=0.0, **associative_replay,
        )
    if family == "rescorla_wagner":
        return vlsim._replay_value_evidence(
            observed, "rescorla_wagner_model_free",
            rw_positive_learning_rate=parameters["alpha"],
            rw_negative_learning_rate=parameters["alpha"],
            **associative_replay,
        )
    if family == "pearce_hall":
        return vlsim._replay_value_evidence(
            observed, "pearce_hall_model_free",
            rw_positive_learning_rate=parameters["alpha"],
            rw_negative_learning_rate=parameters["alpha"],
            ph_associability_rate=parameters["eta"], **associative_replay,
        )
    if family == "dual_timescale":
        return vlsim._replay_value_evidence(
            observed, "dual_timescale",
            dual_fast_learning_rate=parameters["alpha_fast"],
            dual_slow_learning_rate=parameters["alpha_slow"],
            dual_fast_weight=parameters["fast_weight"],
            **associative_replay,
        )
    if family == "change_point":
        allowed = {
            key: replay[key] for key in (
                "belief_grid_shape", "prior_sd_deg", "prior_type",
                "threshold_sd_points", "clip_value_difference",
                "initial_sensory_sd_deg",
            ) if key in replay
        }
        allowed["value_difference_scale"] = replay[
            "ideal_value_difference_scale"
        ]
        return vlsim._replay_change_point_evidence(
            observed,
            timing_sd_trials=parameters["timing_sd_trials"],
            shift_sigma_deg=parameters["shift_sigma_deg"], **allowed,
        )
    raise ValueError(f"unknown family {family!r}")


def _sessions_nll(sessions, family, parameters, config):
    total_nll = 0.0
    total_steps = 0
    association = config["association"]
    for observed in sessions:
        evidence = _candidate_evidence(observed, family, parameters, config)
        state = observed["state_simulation"]
        fitted = vlsim._state_transition_nll(
            state["states"], evidence,
            dt=state["parameters"]["dt"],
            acquisition_rate_per_s=state["parameters"][
                "trial_acquisition_rate_per_s"
            ],
            loss_rate_per_s=state["parameters"]["trial_loss_rate_per_s"],
            switch_rate_per_s=state["parameters"]["trial_switch_rate_per_s"],
            beta_acquisition_value=association["beta_acquisition_value"],
            beta_loss_value=association["beta_loss_value"],
            beta_switch_value=association["beta_switch_value"],
            likelihood=config.get("likelihood", "discrete"),
            sensorimotor_latency_sec=state["parameters"][
                "sensorimotor_latency_sec"
            ],
        )
        total_nll += fitted["total_nll"]
        total_steps += fitted["n_steps"]
    return total_nll, total_steps


def _decode_vector(family, vector):
    x = np.asarray(vector, dtype=float)
    if family in {"positive_evidence", "rescorla_wagner"}:
        return {"alpha": float(x[0])}
    if family == "pearce_hall":
        return {"alpha": float(x[0]), "eta": float(x[1])}
    if family == "change_point":
        return {
            "timing_sd_trials": float(x[0]),
            "shift_sigma_deg": float(x[1]),
        }
    if family == "dual_timescale":
        slow, gap, weight = map(float, x)
        return {
            "alpha_slow": slow, "alpha_gap": gap,
            "alpha_fast": slow+(1.0-slow)*gap,
            "fast_weight": weight,
        }
    raise ValueError(f"unknown family {family!r}")


def _encode_parameters(family, parameters):
    """Encode a public parameter mapping in optimizer-vector order."""
    if family in {"positive_evidence", "rescorla_wagner"}:
        return np.asarray([parameters["alpha"]], dtype=float)
    if family == "pearce_hall":
        return np.asarray([
            parameters["alpha"], parameters["eta"]
        ], dtype=float)
    if family == "change_point":
        return np.asarray([
            parameters["timing_sd_trials"],
            parameters["shift_sigma_deg"],
        ], dtype=float)
    if family == "dual_timescale":
        return np.asarray([
            parameters["alpha_slow"], parameters["alpha_gap"],
            parameters["fast_weight"],
        ], dtype=float)
    raise ValueError(f"unknown family {family!r}")


def _sessions_nll_jax(sessions, family, parameters, config):
    """Evaluate one fixed parameter vector through the compiled JAX replay."""
    if jax is None:
        raise ImportError("JAX likelihood evaluation requires jax and jaxlib")
    if family in _ASSOCIATIVE_FAMILY_CODES:
        arrays = _stack_associative_jax_sessions(sessions, config)
        vector = jnp.asarray(
            _encode_parameters(family, parameters),
            dtype=arrays["initial_shape"].dtype,
        )
        value = _associative_objective_jax(
            vector, arrays, _ASSOCIATIVE_FAMILY_CODES[family]
        )
    elif family == "change_point":
        arrays = _stack_change_point_jax_sessions(sessions, config)
        vector = jnp.asarray(
            _encode_parameters(family, parameters), dtype=jnp.float64
        )
        value = _change_point_objective_jax(vector, arrays)
    else:
        raise ValueError(f"unknown family {family!r}")
    value.block_until_ready()
    n_steps = sum(
        int(np.asarray(session["state_simulation"]["states"]).size)
        - int(np.asarray(session["state_simulation"]["states"]).shape[0])
        for session in sessions
    )
    return float(value), int(n_steps)


def _optimization_spec(family):
    if family in {"positive_evidence", "rescorla_wagner"}:
        return [(0.0, 1.0)], [(0.5,)]
    if family == "pearce_hall":
        return [(0.0, 1.0), (0.0, 1.0)], [
            (0.25, 0.25), (0.5, 0.5), (0.75, 0.75),
            (0.25, 0.75), (0.75, 0.25),
        ]
    if family == "change_point":
        return [
            vlsim.CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS,
            vlsim.CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG,
        ], [(0, 0), (2.5, 1.25), (5, 2.5), (10, 0), (0, 5), (10, 5)]
    if family == "dual_timescale":
        return [(0.0, 1.0)]*3, [
            (0.0, 0.5, 0.5), (0.25, 0.5, 0.5),
            (0.5, 0.5, 0.5), (0.1, 0.9, 0.25),
            (0.1, 0.9, 0.75),
        ]
    raise ValueError(f"unknown family {family!r}")


def _fit_dual_robust(objective, value_and_gradient, starts, bounds, *,
                     maxiter, options=None):
    """Optimize every start and explicitly compare the nested one-rate model.

    Centering NLL removes the arbitrary large baseline from relative stopping
    tests. The diagnostic NLL threshold can request independent retries; it
    supplies no generating parameter vector to the optimizer.
    """
    options = {} if options is None else dict(options)
    ftol = float(options.get("ftol", 1e-12))
    gtol = float(options.get("gtol", 1e-5))
    collapse_tolerance = float(options.get("collapse_tolerance", 1e-3))
    gradient_tolerance = float(options.get("gradient_check_tolerance", 1e-3))
    reference = float(objective((0.25, 0.5, 0.5)))
    candidates, attempts = [], []

    def centered(vector):
        return objective(vector)-reference

    def centered_gradient(vector):
        value, gradient = value_and_gradient(vector)
        return value-reference, gradient

    def evaluate(vector, *, source, converged, message=""):
        vector = np.clip(np.asarray(vector, float), 0, 1)
        nll = float(objective(vector))
        projected_gradient = np.nan
        if np.isfinite(nll):
            if value_and_gradient is not None:
                _, gradient = value_and_gradient(vector)
            else:
                gradient = []
                for axis in range(len(vector)):
                    lo, hi = vector.copy(), vector.copy()
                    lo[axis] = max(0, lo[axis]-1e-5)
                    hi[axis] = min(1, hi[axis]+1e-5)
                    gradient.append((objective(hi)-objective(lo))/(hi[axis]-lo[axis]))
            gradient = np.asarray(gradient, float).copy()
            gradient[(vector <= 1e-9) & (gradient > 0)] = 0
            gradient[(vector >= 1-1e-9) & (gradient < 0)] = 0
            projected_gradient = float(np.max(np.abs(gradient)))
        candidate = {
            "vector": vector, "nll": nll, "source": source,
            "optimizer_converged": bool(converged),
            "projected_gradient_inf": projected_gradient,
            "message": str(message),
        }
        if np.isfinite(nll):
            candidates.append(candidate)
        return candidate

    def optimize(start, label):
        # Retain the initial point without claiming that it was optimized.
        evaluate(start, source="screened_start", converged=False)
        result = minimize(
            centered_gradient if value_and_gradient is not None else centered,
            np.asarray(start, float), method="L-BFGS-B", bounds=bounds,
            jac=value_and_gradient is not None,
            options={"maxiter": int(maxiter), "ftol": ftol, "gtol": gtol,
                     "maxls": 40},
        )
        candidate = evaluate(
            result.x, source=label, converged=result.success,
            message=result.message,
        )
        attempts.append({**candidate, "vector": candidate["vector"].tolist(),
                         "nit": int(result.nit), "nfev": int(result.nfev)})

    for index, start in enumerate(starts):
        optimize(start, f"multistart_{index+1}")
    if options.get("incumbent_vector") is not None:
        evaluate(options["incumbent_vector"], source="previous_fit",
                 converged=False)

    # A collapsed mixture is a single-rate learner, whose unused parameters
    # cannot be recovered. Search that nested model directly, including endpoints.
    single = minimize_scalar(
        lambda alpha: centered((0.0, alpha, 1.0)), bounds=(0, 1),
        method="bounded", options={"xatol": 1e-6, "maxiter": int(maxiter)},
    )
    for alpha in (0.0, float(single.x), 1.0):
        evaluate((0.0, alpha, 1.0), source="single_rate",
                 converged=single.success, message=single.message)

    if not candidates:
        raise RuntimeError("All robust dual-timescale evaluations failed")
    best = min(candidates, key=lambda item: (item["nll"], not item["optimizer_converged"]))
    slow, gap, weight = best["vector"]
    collapsed = ((1-slow)*gap <= collapse_tolerance
                 or weight <= collapse_tolerance or weight >= 1-collapse_tolerance)
    diagnostic_threshold = float(options.get("retry_above_nll", np.inf))
    retry_required = (
        collapsed or not best["optimizer_converged"]
        or best["nll"] > diagnostic_threshold+1e-3
        or (np.isfinite(best["projected_gradient_inf"])
            and best["projected_gradient_inf"] > gradient_tolerance)
    )
    if retry_required:
        # Deterministic interior starts are independent of the generating truth.
        for index, start in enumerate(((0.02, 0.95, 0.2),
                                       (0.02, 0.95, 0.8), (0.2, 0.2, 0.5))):
            optimize(start, f"retry_{index+1}")
        best = min(candidates, key=lambda item: (item["nll"], not item["optimizer_converged"]))
    slow, gap, weight = best["vector"]
    collapsed = ((1-slow)*gap <= collapse_tolerance
                 or weight <= collapse_tolerance or weight >= 1-collapse_tolerance)
    gradient_ok = (np.isfinite(best["projected_gradient_inf"])
                   and best["projected_gradient_inf"] <= gradient_tolerance)
    # For a collapsed mixture the full gradient can be misleading; report the
    # valid nested optimum separately from successful two-component recovery.
    success = bool(best["optimizer_converged"] and gradient_ok and not collapsed)
    gradient_check_abs = np.nan
    gradient_check_relative = np.nan
    if options.get("verify_gradient", False) and value_and_gradient is not None:
        vector = best["vector"]
        _, analytic = value_and_gradient(vector)
        numeric = []
        for axis in range(len(vector)):
            lo, hi = vector.copy(), vector.copy()
            lo[axis] = max(0, lo[axis]-1e-5)
            hi[axis] = min(1, hi[axis]+1e-5)
            numeric.append((objective(hi)-objective(lo))/(hi[axis]-lo[axis]))
        gradient_check_abs = float(np.max(np.abs(np.asarray(analytic)-numeric)))
        gradient_check_relative = gradient_check_abs/max(
            1.0, float(np.max(np.abs(analytic))), float(np.max(np.abs(numeric))),
        )
        success = bool(success and gradient_check_relative <= 1e-3)
    return {
        "vector": best["vector"], "nll": best["nll"], "success": success,
        "optimizer_converged": best["optimizer_converged"],
        "optimizer_selected_source": best["source"],
        "optimizer_message": best["message"],
        "optimizer_projected_gradient_inf": best["projected_gradient_inf"],
        "optimizer_gradient_ok": bool(gradient_ok),
        "optimizer_collapsed": bool(collapsed),
        "optimizer_solution_region": "components_unresolved" if collapsed else "interior",
        "optimizer_starts_optimized": len(attempts),
        "optimizer_retry_performed": bool(retry_required),
        "optimizer_above_diagnostic_nll": bool(best["nll"] > diagnostic_threshold+1e-3),
        "optimizer_attempts": attempts,
        "optimizer_gradient_check_abs": gradient_check_abs,
        "optimizer_gradient_check_relative": gradient_check_relative,
    }


def fit_within_family(
    sessions, family, config, *, maxiter=60, optimizer_backend="auto",
    optimizer_strategy="auto", optimizer_n_starts=1,
    optimizer_max_screened_starts=None, jax_gradient_mode="auto", likelihood=None,
):
    """Recover only the generating family's learning parameters."""
    config = dict(config)
    config["likelihood"] = transition_likelihood.normalize_likelihood(
        config.get("likelihood", "discrete") if likelihood is None else likelihood,
    )
    bounds, starts = _optimization_spec(family)
    backend = str(optimizer_backend).strip().lower()
    if backend == "auto":
        backend = "jax" if jax is not None else "numpy"
    if backend not in {"jax", "numpy"}:
        raise ValueError("optimizer_backend must be 'auto', 'jax', or 'numpy'")
    if backend == "jax" and jax is None:
        raise ImportError("optimizer_backend='jax' requires jax and jaxlib")
    strategy = str(optimizer_strategy).strip().lower().replace("-", "_")
    if strategy == "auto":
        # The exact-zero change-point parameters activate hard-rule branches
        # whose derivative is identically zero. Optimize the two boundary
        # faces and the smooth interior separately rather than allowing a
        # screened (0, 0) start to strand L-BFGS-B at the corner.
        if family == "change_point":
            strategy = "boundary_aware"
        elif family == "dual_timescale":
            strategy = "robust_multistart"
        elif family == "pearce_hall":
            strategy = "screened_multistart"
        else:
            strategy = "exhaustive_multistart"
    aliases = {
        "screened": "screened_multistart",
        "best_start": "screened_multistart",
        "exhaustive": "exhaustive_multistart",
        "all_starts": "exhaustive_multistart",
        "boundary": "boundary_aware",
        "profile_boundaries": "boundary_aware",
    }
    strategy = aliases.get(strategy, strategy)
    if strategy not in {
        "screened_multistart", "exhaustive_multistart", "boundary_aware",
        "robust_multistart",
    }:
        raise ValueError(
            "optimizer_strategy must be 'auto', 'screened_multistart', "
            "'exhaustive_multistart', 'robust_multistart', or 'boundary_aware'"
        )
    if strategy == "boundary_aware" and family != "change_point":
        raise ValueError(
            "optimizer_strategy='boundary_aware' is specific to the "
            "change-point learner"
        )
    if strategy == "robust_multistart" and family != "dual_timescale":
        raise ValueError("robust_multistart is specific to the dual-timescale learner")
    optimizer_n_starts = int(optimizer_n_starts)
    if optimizer_n_starts < 1:
        raise ValueError("optimizer_n_starts must be at least 1")
    if optimizer_max_screened_starts is not None:
        optimizer_max_screened_starts = int(optimizer_max_screened_starts)
        if optimizer_max_screened_starts < 1:
            raise ValueError(
                "optimizer_max_screened_starts must be at least 1 or None"
            )
    requested_gradient_mode = str(jax_gradient_mode).strip().lower()
    if requested_gradient_mode == "auto":
        # Forward mode is faster for these long sequential scans, including
        # the three-parameter dual learner. Reverse mode remains available as
        # an explicit diagnostic option but incurs costly rematerialization.
        requested_gradient_mode = "forward"
    if requested_gradient_mode not in {"forward", "reverse"}:
        raise ValueError("jax_gradient_mode must be 'auto', 'forward', or 'reverse'")
    cache = {}
    gradient_cache = {}
    evaluations = 0
    compile_seconds = 0.0
    gradient_mode = "none"

    jax_associative = (
        backend == "jax" and family in _ASSOCIATIVE_FAMILY_CODES
    )
    jax_change_point = backend == "jax" and family == "change_point"
    jax_scalar = jax_associative and len(bounds) == 1
    jax_gradient = (
        (jax_associative and not jax_scalar) or jax_change_point
    )
    if jax_associative:
        jax_arrays = _stack_associative_jax_sessions(sessions, config)
        jax_parameter_dtype = jax_arrays["initial_shape"].dtype
        family_code = _ASSOCIATIVE_FAMILY_CODES[family]
        first_jax_call = True

        def objective(vector):
            nonlocal evaluations, compile_seconds, first_jax_call
            key = tuple(np.round(np.asarray(vector, dtype=float), 10))
            if key not in cache:
                evaluations += 1
                started = time.perf_counter()
                value = _associative_objective_jax(
                    jnp.asarray(vector, dtype=jax_parameter_dtype),
                    jax_arrays, family_code,
                )
                value.block_until_ready()
                elapsed = time.perf_counter()-started
                if first_jax_call:
                    compile_seconds = elapsed
                    first_jax_call = False
                cache[key] = float(value)
            return cache[key]

        if jax_gradient:
            gradient_mode = requested_gradient_mode
            gradient_function = (
                _associative_value_and_grad_jax
                if gradient_mode == "reverse"
                else _associative_value_and_forward_grad_jax
            )

            def value_and_gradient(vector):
                nonlocal evaluations, compile_seconds, first_jax_call
                key = tuple(np.round(np.asarray(vector, dtype=float), 10))
                if key not in gradient_cache:
                    evaluations += 1
                    started = time.perf_counter()
                    value, gradient = gradient_function(
                        jnp.asarray(vector, dtype=jax_parameter_dtype),
                        jax_arrays, family_code,
                    )
                    value.block_until_ready()
                    elapsed = time.perf_counter()-started
                    if first_jax_call:
                        compile_seconds = elapsed
                        first_jax_call = False
                    cache[key] = float(value)
                    gradient_cache[key] = np.asarray(
                        gradient, dtype=float
                    )
                return cache[key], gradient_cache[key]
        else:
            gradient_mode = "value-only-scalar"
            value_and_gradient = None
    elif jax_change_point:
        jax_arrays = _stack_change_point_jax_sessions(sessions, config)
        jax_parameter_dtype = jnp.float64
        first_jax_call = True
        gradient_mode = "forward"

        def objective(vector):
            nonlocal evaluations, compile_seconds, first_jax_call
            key = tuple(np.round(np.asarray(vector, dtype=float), 10))
            if key not in cache:
                evaluations += 1
                started = time.perf_counter()
                value = _change_point_objective_jax(
                    jnp.asarray(vector, dtype=jnp.float64), jax_arrays
                )
                value.block_until_ready()
                elapsed = time.perf_counter()-started
                if first_jax_call:
                    compile_seconds = elapsed
                    first_jax_call = False
                cache[key] = float(value)
            return cache[key]

        def value_and_gradient(vector):
            nonlocal evaluations, compile_seconds, first_jax_call
            key = tuple(np.round(np.asarray(vector, dtype=float), 10))
            if key not in gradient_cache:
                evaluations += 1
                started = time.perf_counter()
                value, gradient = _change_point_value_and_forward_grad_jax(
                    jnp.asarray(vector, dtype=jax_parameter_dtype),
                    jax_arrays,
                )
                value.block_until_ready()
                elapsed = time.perf_counter()-started
                if first_jax_call:
                    compile_seconds = elapsed
                    first_jax_call = False
                cache[key] = float(value)
                gradient_cache[key] = np.asarray(gradient, dtype=float)
            return cache[key], gradient_cache[key]
    else:
        value_and_gradient = None

        def objective(vector):
            nonlocal evaluations
            key = tuple(np.round(np.asarray(vector, dtype=float), 10))
            if key not in cache:
                evaluations += 1
                try:
                    parameters = _decode_vector(family, key)
                    cache[key] = _sessions_nll(
                        sessions, family, parameters, config
                    )[0]
                except (FloatingPointError, ValueError, OverflowError):
                    cache[key] = np.inf
            return cache[key]

    if strategy == "robust_multistart":
        robust = _fit_dual_robust(
            objective, value_and_gradient, starts, bounds, maxiter=maxiter,
            options=config.get("dual_optimizer"),
        )
        return {
            **{key: value for key, value in robust.items() if key not in {"vector", "nll"}},
            "parameters": _decode_vector(family, robust["vector"]),
            "total_nll": float(robust["nll"]),
            "n_evaluations": int(evaluations), "objective_cache": cache,
            "optimizer_backend": backend, "optimizer_strategy": strategy,
            "likelihood": config["likelihood"],
            "optimizer_starts_screened": len(starts),
            "optimizer_regions_optimized": ("interior", "single_rate"),
            "jax_gradient_mode": gradient_mode,
            "jax_precision": _jax_precision_name(config) if jax_associative else "float64",
            "jax_first_call_seconds": float(compile_seconds),
        }

    screening_starts = []
    optimized_region_labels = []
    if len(bounds) == 1 and (backend == "numpy" or jax_scalar):
        result = minimize_scalar(
            lambda value: objective((value,)), bounds=bounds[0],
            method="bounded", options={"maxiter": int(maxiter), "xatol": 1e-3},
        )
        candidates = [
            (float(result.fun), np.asarray([result.x]), bool(result.success)),
            (objective((bounds[0][0],)), np.asarray([bounds[0][0]]), True),
            (objective((bounds[0][1],)), np.asarray([bounds[0][1]]), True),
        ]
        starts_to_optimize = [tuple(np.asarray([result.x], dtype=float))]
        optimized_region_labels = ["scalar"]
    elif strategy == "boundary_aware":
        # The change-point recurrence is deliberately piecewise at zero:
        # sigma=0 means exact knowledge of the task rule, while sigma>0 uses
        # a smooth uncertainty kernel. A gradient started on the exact branch
        # cannot leave it. Profile the corner, both one-dimensional faces,
        # and the two-dimensional interior as distinct regions, then compare
        # their likelihoods.
        lower = np.asarray([bound[0] for bound in bounds], dtype=float)
        upper = np.asarray([bound[1] for bound in bounds], dtype=float)
        positive_floor = np.maximum(1e-6, 1e-4*(upper-lower))

        timing_points = upper[0]*np.asarray([0.25, 0.5, 1.0])
        shift_points = upper[1]*np.asarray([0.25, 0.5, 1.0])
        prescribed = [np.asarray(start, dtype=float) for start in starts]
        designed = [np.asarray([0.0, 0.0])]
        designed.extend(np.asarray([0.0, value]) for value in shift_points)
        designed.extend(np.asarray([value, 0.0]) for value in timing_points)
        designed.extend(
            np.asarray([timing, shift])
            for timing, shift in zip(timing_points, shift_points)
        )
        unique = {}
        for start in prescribed+designed:
            clipped = np.clip(start, lower, upper)
            unique[tuple(np.round(clipped, 10))] = clipped
        screening_starts = list(unique.values())
        screened = [
            (objective(start), np.asarray(start, dtype=float), True)
            for start in screening_starts
        ]
        candidates = list(screened)

        def optimize_region(label, active_indices, fixed_vector, region_bounds,
                            region_screened, n_starts=1):
            active_indices = np.asarray(active_indices, dtype=int)
            fixed_vector = np.asarray(fixed_vector, dtype=float)

            def expand(reduced):
                vector = fixed_vector.copy()
                vector[active_indices] = np.asarray(reduced, dtype=float)
                return vector

            if not region_screened:
                midpoint = np.asarray([
                    0.5*(bound[0]+bound[1]) for bound in region_bounds
                ])
                region_screened = [(
                    objective(expand(midpoint)), expand(midpoint), True,
                )]
            selected = sorted(
                region_screened, key=lambda item: item[0]
            )[:max(1, min(int(n_starts), len(region_screened)))]
            for _, start_vector, _ in selected:
                reduced_start = np.asarray(start_vector, dtype=float)[
                    active_indices
                ]
                reduced_start = np.asarray([
                    np.clip(value, bound[0], bound[1])
                    for value, bound in zip(reduced_start, region_bounds)
                ])
                if value_and_gradient is not None:
                    def local_value_and_gradient(reduced):
                        value, gradient = value_and_gradient(expand(reduced))
                        return value, np.asarray(gradient, dtype=float)[
                            active_indices
                        ]

                    result = minimize(
                        local_value_and_gradient, reduced_start,
                        method="L-BFGS-B", jac=True, bounds=region_bounds,
                        options={"maxiter": int(maxiter), "ftol": 1e-8},
                    )
                else:
                    result = minimize(
                        lambda reduced: objective(expand(reduced)),
                        reduced_start, method="L-BFGS-B",
                        bounds=region_bounds,
                        options={"maxiter": int(maxiter), "ftol": 1e-8},
                    )
                vector = expand(result.x)
                candidates.append((
                    float(result.fun), vector, bool(result.success),
                ))
                optimized_region_labels.append(label)

        tolerance = 1e-12
        timing_face = [
            item for item in screened
            if abs(item[1][0]) <= tolerance and item[1][1] > tolerance
        ]
        shift_face = [
            item for item in screened
            if item[1][0] > tolerance and abs(item[1][1]) <= tolerance
        ]
        interior = [
            item for item in screened
            if item[1][0] > tolerance and item[1][1] > tolerance
        ]
        optimize_region(
            "timing_zero_face", [1], [0.0, 0.0],
            [(positive_floor[1], upper[1])], timing_face,
        )
        optimize_region(
            "shift_zero_face", [0], [0.0, 0.0],
            [(positive_floor[0], upper[0])], shift_face,
        )
        optimize_region(
            "interior", [0, 1], [0.0, 0.0],
            [
                (positive_floor[0], upper[0]),
                (positive_floor[1], upper[1]),
            ],
            interior, n_starts=optimizer_n_starts,
        )
        starts_to_optimize = list(optimized_region_labels)
    else:
        candidates = []
        starts_to_optimize = list(starts)
        if strategy == "screened_multistart" and len(starts) > 1:
            screening_starts = list(starts)
            if (
                optimizer_max_screened_starts is not None
                and optimizer_max_screened_starts < len(screening_starts)
            ):
                indices = np.linspace(
                    0, len(screening_starts)-1,
                    optimizer_max_screened_starts,
                ).round().astype(int)
                screening_starts = [screening_starts[index] for index in indices]
            screened = [
                (objective(start), np.asarray(start, dtype=float), False)
                for start in screening_starts
            ]
            candidates.extend(screened)
            starts_to_optimize = [
                tuple(candidate[1]) for candidate in sorted(
                    screened, key=lambda item: item[0]
                )[:min(optimizer_n_starts, len(screened))]
            ]
        for start in starts_to_optimize:
            if jax_gradient:
                result = minimize(
                    value_and_gradient, np.asarray(start, dtype=float),
                    method="L-BFGS-B", jac=True, bounds=bounds,
                    options={"maxiter": int(maxiter), "ftol": 1e-8},
                )
            else:
                result = minimize(
                    objective, np.asarray(start, dtype=float), method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": int(maxiter), "ftol": 1e-8},
                )
            candidates.append((
                float(result.fun), np.asarray(result.x, dtype=float),
                bool(result.success),
            ))
        # Retain every prescribed start as a candidate. The objective/value-
        # gradient cache makes these free when the optimizer already visited
        # the point.
        retained_starts = (
            screening_starts
            if strategy == "screened_multistart" and len(starts) > 1
            else starts
        )
        for start in retained_starts:
            candidates.append((objective(start), np.asarray(start), False))
    finite = [candidate for candidate in candidates if np.isfinite(candidate[0])]
    if not finite:
        raise RuntimeError(f"all {family} recovery evaluations failed")
    best_nll, best_vector, success = min(finite, key=lambda item: (item[0], not item[2]))
    zero = np.isclose(best_vector, 0.0, atol=1e-10)
    if family == "change_point":
        if np.all(zero):
            solution_region = "corner"
        elif zero[0]:
            solution_region = "timing_zero_face"
        elif zero[1]:
            solution_region = "shift_zero_face"
        else:
            solution_region = "interior"
    else:
        solution_region = "scalar" if len(bounds) == 1 else "interior"
    return {
        "parameters": _decode_vector(family, best_vector),
        "total_nll": float(best_nll), "success": bool(success),
        "n_evaluations": int(evaluations), "objective_cache": cache,
        "optimizer_backend": backend,
        "likelihood": config["likelihood"],
        "optimizer_strategy": strategy,
        "optimizer_starts_screened": int(
            len(screening_starts)
            if strategy in {"screened_multistart", "boundary_aware"}
            and len(starts) > 1 else 0
        ),
        "optimizer_starts_optimized": int(len(starts_to_optimize)) if len(bounds) > 1 else 1,
        "optimizer_regions_optimized": tuple(optimized_region_labels),
        "optimizer_solution_region": solution_region,
        "jax_gradient_mode": gradient_mode,
        "jax_precision": (
            _jax_precision_name(config) if jax_associative else "float64"
        ),
        "jax_first_call_seconds": float(compile_seconds),
    }


def _recovery_job(
    row, replicate, config, checkpoint_dir, resume, maxiter,
    optimizer_backend, optimizer_strategy, optimizer_n_starts,
    optimizer_max_screened_starts, jax_gradient_mode, evaluate_truth,
):
    parameter_id = str(row["parameter_id"])
    family = str(row["family"])
    requested_backend = str(optimizer_backend).strip().lower()
    resolved_backend = (
        "jax" if requested_backend == "auto" and jax is not None
        else "numpy" if requested_backend == "auto"
        else requested_backend
    )
    # Preserve the existing float64 checkpoint names so earlier recovery runs
    # still resume, while preventing mixed-precision jobs from silently loading
    # numerically different float64 results.
    checkpoint_precision = (
        _jax_precision_name(config)
        if resolved_backend == "jax" and family in _ASSOCIATIVE_FAMILY_CODES
        else "float64"
    )
    precision_suffix = "" if checkpoint_precision == "float64" else "_mixed"
    checkpoint_version = (
        "v7cp" if family == "change_point"
        else "v6dual" if family == "dual_timescale" and
        str(optimizer_strategy).lower() in {"auto", "robust_multistart"}
        else "v5"
    )
    rate_settings = vlrate.settings(config.get("replay_kwargs", {}))
    rate_mode = family in _ASSOCIATIVE_FAMILY_CODES and rate_settings["code"] > 0
    migrated_alignment = str(config.get("transition_alignment", "")).lower() == "simulator"
    if rate_mode or migrated_alignment:
        import joblib
        semantic_key = joblib.hash((vlrate.SCHEMA, config))[:12]
        checkpoint_version = (f"v8rate_{rate_settings['update']}_{semantic_key}"
                              if rate_mode else f"v9aligned_{semantic_key}")
    likelihood = transition_likelihood.normalize_likelihood(config.get("likelihood", "discrete"))
    if likelihood != "discrete":
        checkpoint_version += "_"+likelihood
    checkpoint = Path(checkpoint_dir)/(
        f"{checkpoint_version}_{resolved_backend}{precision_suffix}_{parameter_id}_"
        f"rep{replicate:03d}.joblib"
    )
    if resume:
        import joblib
        candidates = [checkpoint]
        if (not rate_mode and not migrated_alignment and bool(config.get("resume_legacy_checkpoints", False))
                and likelihood == "discrete"):
            candidates.extend([
                Path(checkpoint_dir)/(
                    f"v6cp_{resolved_backend}{precision_suffix}_{parameter_id}_"
                    f"rep{replicate:03d}.joblib"
                ),
                Path(checkpoint_dir)/(
                    f"v5_{resolved_backend}{precision_suffix}_{parameter_id}_"
                    f"rep{replicate:03d}.joblib"
                ),
                Path(checkpoint_dir)/(
                    f"v4_{resolved_backend}_{parameter_id}_"
                    f"rep{replicate:03d}.joblib"
                ),
                Path(checkpoint_dir)/(
                    f"v3_{resolved_backend}_{parameter_id}_"
                    f"rep{replicate:03d}.joblib"
                ),
                Path(checkpoint_dir)/(
                    f"v2_{requested_backend}_{parameter_id}_"
                    f"rep{replicate:03d}.joblib"
                ),
                Path(checkpoint_dir)/(
                    f"{parameter_id}_rep{replicate:03d}.joblib"
                ),
            ])
        for candidate in candidates:
            if not candidate.exists():
                continue
            saved = dict(vlsim.load_joblib_portable(candidate))
            saved.setdefault(
                "optimizer_backend",
                "numpy-legacy" if not candidate.name.startswith("v")
                else "unknown",
            )
            saved.setdefault("jax_gradient_mode", "legacy")
            saved.setdefault("jax_precision", "float64")
            saved.setdefault("optimizer_strategy", "exhaustive_multistart")
            saved.setdefault("optimizer_starts_screened", 0)
            saved.setdefault("optimizer_starts_optimized", np.nan)
            saved.setdefault("optimizer_regions_optimized", ())
            saved.setdefault("optimizer_solution_region", "unknown")
            saved.setdefault("simulation_backend", "numpy-legacy")
            saved.setdefault("jax_first_call_seconds", 0.0)
            saved.setdefault("likelihood", likelihood)
            saved.setdefault("simulation_sec", np.nan)
            saved.setdefault("fit_sec", np.nan)
            saved.setdefault("truth_evaluation_sec", np.nan)
            saved.setdefault(
                "truth_evaluated",
                np.isfinite(saved.get("true_nll", np.nan)),
            )
            saved.setdefault("compact_recovery_sessions", False)
            return saved
    true_parameters = _family_parameters(row)
    job_config = dict(config)
    job_config["compact_recovery_sessions"] = bool(
        config.get("compact_recovery_sessions", True)
        and resolved_backend == "jax"
    )
    started = time.perf_counter()
    simulation_started = time.perf_counter()
    sessions = simulate_family_sessions(
        family, true_parameters, job_config, replicate=replicate
    )
    simulation_seconds = time.perf_counter()-simulation_started
    fit_started = time.perf_counter()
    fit = fit_within_family(
        sessions, family, job_config, maxiter=maxiter,
        optimizer_backend=optimizer_backend,
        optimizer_strategy=optimizer_strategy,
        optimizer_n_starts=optimizer_n_starts,
        optimizer_max_screened_starts=optimizer_max_screened_starts,
        jax_gradient_mode=jax_gradient_mode,
    )
    fit_seconds = time.perf_counter()-fit_started
    truth_started = time.perf_counter()
    if evaluate_truth:
        if resolved_backend == "jax":
            true_nll, n_steps = _sessions_nll_jax(
                sessions, family, true_parameters, job_config
            )
        else:
            true_nll, n_steps = _sessions_nll(
                sessions, family, true_parameters, job_config
            )
    else:
        true_nll = np.nan
        n_steps = sum(
            int(np.asarray(session["state_simulation"]["states"]).size)
            - int(np.asarray(session["state_simulation"]["states"]).shape[0])
            for session in sessions
        )
    truth_evaluation_seconds = time.perf_counter()-truth_started
    output = {
        "parameter_id": parameter_id, "family": family,
        "replicate": int(replicate), "converged": bool(fit["success"]),
        "true_nll": float(true_nll), "fitted_nll": fit["total_nll"],
        "n_steps": int(n_steps), "n_evaluations": fit["n_evaluations"],
        "runtime_sec": float(time.perf_counter()-started),
        "simulation_sec": float(simulation_seconds),
        "fit_sec": float(fit_seconds),
        "truth_evaluation_sec": float(truth_evaluation_seconds),
        "truth_evaluated": bool(evaluate_truth),
        "optimizer_backend": fit["optimizer_backend"],
        "likelihood": likelihood,
        "optimizer_strategy": fit["optimizer_strategy"],
        "optimizer_starts_screened": fit["optimizer_starts_screened"],
        "optimizer_starts_optimized": fit["optimizer_starts_optimized"],
        "optimizer_regions_optimized": fit[
            "optimizer_regions_optimized"
        ],
        "optimizer_solution_region": fit["optimizer_solution_region"],
        "simulation_backend": sessions[0].get(
            "simulation_backend", "numpy"
        ),
        "jax_gradient_mode": fit["jax_gradient_mode"],
        "jax_precision": fit["jax_precision"],
        "jax_first_call_seconds": fit["jax_first_call_seconds"],
        "jax_cache_dir": (
            None if JAX_CACHE_DIR is None else str(JAX_CACHE_DIR)
        ),
        "compact_recovery_sessions": bool(
            job_config["compact_recovery_sessions"]
        ),
        **{key: value for key, value in fit.items()
           if key.startswith("optimizer_") and key != "optimizer_attempts"},
    }
    output.update({f"true_{key}": value for key, value in true_parameters.items()})
    if family in _ASSOCIATIVE_FAMILY_CODES:
        output.update(associative_update=rate_settings["update"],
            associative_schema=rate_settings["schema"],
            associative_reference_area_deg2=rate_settings["reference_area_deg2"],
            associative_max_rate_per_s=rate_settings["max_rate_per_s"],
            associative_config_key=semantic_key if rate_mode or migrated_alignment else "legacy",
            transition_alignment=config.get("transition_alignment",
                "simulator" if rate_mode else "legacy_nominal"))
    output.update({
        f"fitted_{key}": value for key, value in fit["parameters"].items()
    })
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(output, checkpoint, compress=3)
    return output


def run_dense_recovery(
    parameter_table, config, *, n_replicates=5, n_jobs=1,
    checkpoint_dir="withinRecVL2_checkpoints", resume=True, maxiter=60,
    optimizer_backend="auto", optimizer_strategy="auto",
    optimizer_n_starts=1, optimizer_max_screened_starts=None,
    jax_gradient_mode="auto", evaluate_truth=True, likelihood=None,
):
    """Run/checkpoint the dense reference-design recovery."""
    config = dict(config)
    config["likelihood"] = transition_likelihood.normalize_likelihood(
        config.get("likelihood", "discrete") if likelihood is None else likelihood,
    )
    table = pd.DataFrame(parameter_table).copy()
    if table.empty:
        raise ValueError(
            "parameter_table contains no recovery jobs. Check the family "
            "filter; canonical names use underscores, for example "
            "'change_point' rather than 'change-point'."
        )
    required = {"parameter_id", "family"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            "parameter_table is missing required columns: "
            f"{sorted(missing)}"
        )
    if int(n_replicates) < 1:
        raise ValueError("n_replicates must be at least 1")
    jobs = [
        (
            row.to_dict(), replicate, config, checkpoint_dir, resume,
            maxiter, optimizer_backend, optimizer_strategy,
            optimizer_n_starts, optimizer_max_screened_starts,
            jax_gradient_mode, bool(evaluate_truth),
        )
        for _, row in table.iterrows()
        for replicate in range(int(n_replicates))
    ]
    if int(n_jobs) == 1:
        rows = []
        print(f"Recovery jobs finished: 0/{len(jobs)}", flush=True)
        for index, job in enumerate(jobs, 1):
            print(
                f"Starting recovery job {index}/{len(jobs)}: "
                f"{job[0]['parameter_id']}, replicate {job[1]+1}",
                flush=True,
            )
            rows.append(_recovery_job(*job))
            print(f"Recovery jobs finished: {index}/{len(jobs)}", flush=True)
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=int(n_jobs), verbose=10)(
            delayed(_recovery_job)(*job) for job in jobs
        )
    return pd.DataFrame(rows).sort_values(
        ["family", "parameter_id", "replicate"]
    ).reset_index(drop=True)


def recovery_summary(results):
    """Family-level convergence, runtime, and normalized error summary."""
    table = pd.DataFrame(results).copy()
    rows = []
    parameter_ranges = {
        "alpha": 1.0, "eta": 1.0, "timing_sd_trials": 10.0,
        "shift_sigma_deg": 5.0, "alpha_slow": 1.0,
        "alpha_fast": 1.0, "fast_weight": 1.0,
    }
    for family, group in table.groupby("family", sort=False):
        errors = []
        for parameter, width in parameter_ranges.items():
            true_col, fitted_col = f"true_{parameter}", f"fitted_{parameter}"
            if true_col in group and fitted_col in group:
                valid = group[[true_col, fitted_col]].dropna()
                errors.extend(
                    np.abs(valid[fitted_col]-valid[true_col])/width
                )
        rows.append({
            "family": family, "n_fits": len(group),
            "convergence_rate": float(group["converged"].mean()),
            "median_runtime_min": float(group["runtime_sec"].median()/60),
            "median_n_evaluations": float(group["n_evaluations"].median()),
            "mean_normalized_absolute_error": (
                float(np.mean(errors)) if errors else np.nan
            ),
        })
    return pd.DataFrame(rows)


def load_recovery_checkpoints(checkpoint_dir, *, families=None, associative_updates=None):
    """Load all completed legacy or versioned recovery checkpoints.

    When both formats contain the same family/parameter/replicate task, the
    newest checkpoint within the same model convention/configuration is retained.
    Rate-local, rate-shared and legacy tasks are never silently deduplicated
    together. Use associative_updates=('rate_local',) to select before pooling.
    This makes interrupted NumPy runs directly
    inspectable and allows their completed tasks to coexist with later JAX
    results.
    """
    import joblib

    directory = Path(checkpoint_dir)
    if not directory.exists():
        return pd.DataFrame()
    selected = None if families is None else {
        str(family) for family in families
    }
    selected_updates = None if associative_updates is None else set(
        np.atleast_1d(associative_updates).astype(str))
    records = []
    for path in directory.glob("*.joblib"):
        try:
            record = dict(vlsim.load_joblib_portable(path))
        except Exception as error:
            print(f"Skipping unreadable checkpoint {path.name}: {error}")
            continue
        required = {"family", "parameter_id", "replicate"}
        if not required.issubset(record):
            continue
        if selected is not None and str(record["family"]) not in selected:
            continue
        record.setdefault("associative_update", "legacy")
        record.setdefault("associative_config_key", "legacy")
        if selected_updates is not None and record["associative_update"] not in selected_updates:
            continue
        record["checkpoint_path"] = str(path)
        record["checkpoint_time"] = float(path.stat().st_mtime)
        record.setdefault("optimizer_backend", "numpy-legacy")
        record.setdefault("jax_gradient_mode", "legacy")
        record.setdefault("jax_precision", "float64")
        record.setdefault("optimizer_strategy", "exhaustive_multistart")
        record.setdefault("optimizer_starts_screened", 0)
        record.setdefault("optimizer_starts_optimized", np.nan)
        record.setdefault("optimizer_regions_optimized", ())
        record.setdefault("optimizer_solution_region", "unknown")
        record.setdefault("simulation_backend", "numpy-legacy")
        record.setdefault("jax_first_call_seconds", 0.0)
        record.setdefault("simulation_sec", np.nan)
        record.setdefault("fit_sec", np.nan)
        record.setdefault("truth_evaluation_sec", np.nan)
        record.setdefault("compact_recovery_sessions", False)
        records.append(record)
    if not records:
        return pd.DataFrame()
    table = pd.DataFrame(records).sort_values("checkpoint_time")
    table = table.drop_duplicates(
        ["family", "parameter_id", "replicate", "associative_update", "associative_config_key"], keep="last"
    )
    return table.sort_values(
        ["family", "parameter_id", "replicate"]
    ).reset_index(drop=True)


_RECOVERY_PARAMETER_SPECIFICATIONS = [
    ("positive_evidence", "alpha", r"$\alpha_+$", (0.0, 1.0)),
    ("rescorla_wagner", "alpha", r"$\alpha$", (0.0, 1.0)),
    ("pearce_hall", "alpha", r"$\alpha$", (0.0, 1.0)),
    ("pearce_hall", "eta", r"$\eta$", (0.0, 1.0)),
    (
        "change_point", "timing_sd_trials", r"$\sigma_{time}$ (trials)",
        tuple(vlsim.CHANGE_POINT_TIMING_SD_BOUNDS_TRIALS),
    ),
    (
        "change_point", "shift_sigma_deg", r"$\sigma_{shift}$ (deg)",
        tuple(vlsim.CHANGE_POINT_SHIFT_SIGMA_BOUNDS_DEG),
    ),
    ("dual_timescale", "alpha_slow", r"$\alpha_{slow}$", (0.0, 1.0)),
    ("dual_timescale", "alpha_fast", r"$\alpha_{fast}$", (0.0, 1.0)),
    ("dual_timescale", "fast_weight", r"$w_{fast}$", (0.0, 1.0)),
]


def parameter_recovery_diagnostics(results):
    """Return comparable recovery metrics for every available parameter.

    Absolute errors retain each parameter's natural units. Normalized errors
    and tolerance rates divide by the parameter's allowed range so the table
    remains meaningful for learning rates, timing uncertainty, and spatial
    displacement uncertainty alike.
    """
    table = pd.DataFrame(results)
    rows = []
    for family, parameter, _, bounds in _RECOVERY_PARAMETER_SPECIFICATIONS:
        true_column = f"true_{parameter}"
        fitted_column = f"fitted_{parameter}"
        if (
            not np.any(table["family"].eq(family))
            or true_column not in table or fitted_column not in table
        ):
            continue
        subset = table.loc[
            table["family"].eq(family), [true_column, fitted_column]
        ].dropna()
        if subset.empty:
            continue
        true = subset[true_column].to_numpy(float)
        fitted = subset[fitted_column].to_numpy(float)
        error = fitted-true
        low, high = map(float, bounds)
        width = high-low
        pearson_r = (
            float(np.corrcoef(true, fitted)[0, 1])
            if np.std(true) > 0 and np.std(fitted) > 0 else np.nan
        )
        slope = (
            float(np.polyfit(true, fitted, 1)[0])
            if np.std(true) > 0 else np.nan
        )
        rows.append({
            "family": family, "parameter": parameter,
            "n_fits": len(subset), "pearson_r": pearson_r,
            "recovery_slope": slope,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error*error))),
            "bias": float(np.mean(error)),
            "normalized_mae": float(np.mean(np.abs(error))/width),
            "normalized_rmse": float(np.sqrt(np.mean(error*error))/width),
            "within_10pct_range": float(np.mean(np.abs(error) <= 0.10*width)),
            "within_20pct_range": float(np.mean(np.abs(error) <= 0.20*width)),
            "boundary_fraction": float(np.mean(
                (fitted <= low+0.01*width) | (fitted >= high-0.01*width)
            )),
        })
    return pd.DataFrame(rows)


def plot_parameter_recovery(results, figsize=None):
    """Plot recovered against generating values for every fitted parameter."""
    import matplotlib.pyplot as plt

    table = pd.DataFrame(results)
    available = [
        item for item in _RECOVERY_PARAMETER_SPECIFICATIONS
        if np.any(table["family"].eq(item[0]))
        and f"true_{item[1]}" in table and f"fitted_{item[1]}" in table
    ]
    ncols = 3
    nrows = int(np.ceil(len(available)/ncols))
    if figsize is None:
        figsize = (4.2*ncols, 3.8*nrows)
    figure, axes = plt.subplots(
        nrows, ncols, figsize=figsize, constrained_layout=True, squeeze=False
    )
    for axis, (family, parameter, label, _) in zip(axes.ravel(), available):
        subset = table.loc[table["family"].eq(family)]
        x = subset[f"true_{parameter}"].to_numpy(float)
        y = subset[f"fitted_{parameter}"].to_numpy(float)
        axis.scatter(x, y, s=24, alpha=0.55)
        finite = np.isfinite(x)&np.isfinite(y)
        if np.any(finite):
            low = float(min(np.min(x[finite]), np.min(y[finite])))
            high = float(max(np.max(x[finite]), np.max(y[finite])))
            padding = max((high-low)*0.05, 0.02)
            axis.plot([low-padding, high+padding], [low-padding, high+padding],
                      "--", color="black", lw=1)
            axis.set_xlim(low-padding, high+padding)
            axis.set_ylim(low-padding, high+padding)
        axis.set(
            title=family.replace("_", " "), xlabel=f"true {label}",
            ylabel=f"recovered {label}",
        )
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[len(available):]:
        axis.set_visible(False)
    return figure, axes


def save_recovery(results, config, output_dir):
    """Save the compact result table and JSON-serializable configuration."""
    config = dict(config)
    if "likelihood" in pd.DataFrame(results):
        likelihoods = tuple(pd.DataFrame(results)["likelihood"].dropna().unique())
        if len(likelihoods) == 1:
            config["likelihood"] = likelihoods[0]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results_path = output/"within_family_recovery.csv"
    config_path = output/"within_family_recovery_config.json"
    pd.DataFrame(results).to_csv(results_path, index=False)

    def serializable(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, pd.DataFrame):
            return value.to_dict("records")
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, dict):
            return {str(key): serializable(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [serializable(item) for item in value]
        return value
    config_path.write_text(
        json.dumps(serializable(config), indent=2), encoding="utf-8"
    )
    return {"results": results_path, "config": config_path}

