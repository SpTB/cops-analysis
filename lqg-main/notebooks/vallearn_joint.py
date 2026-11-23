"""Joint acquisition, loss, and target-switch value-learning models."""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
import threading
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.optimize import minimize

import rewlearn
import vallearn
import vltransition_likelihood as transition_likelihood

try:
    import psutil
except ImportError:  # pragma: no cover - optional diagnostics
    psutil = None

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except ImportError:  # pragma: no cover - optional acceleration
    jax = None
    jnp = None


def _process_rss_gib():
    if psutil is None:
        return np.nan
    return float(psutil.Process().memory_info().rss/(1024**3))


MODEL_ORDER = (
    "no_learning", "ideal_observer", "rescorla_wagner",
    "positive_event_kalman",
)
ACROSS_SESSION_MODEL_ORDER = (
    "no_learning", "ideal_observer", "rescorla_wagner",
    "rescorla_wagner_model_free", "positive_event_kalman",
    "positive_event_kalman_model_free",
    "reward_rate_model_free", "reward_rate_single_center",
)
DEFAULT_ACROSS_SESSION_MODELS = ACROSS_SESSION_MODEL_ORDER[:6]
TRANSITION_VARIANTS = ("symmetric_sensory_controls",)
LEARNER_VARIANTS = ("task_informed", "model_free", "both")
RW_MODELS = ("rescorla_wagner", "rescorla_wagner_model_free")
KALMAN_MODELS = (
    "positive_event_kalman", "positive_event_kalman_model_free",
)
RATE_MODELS = ("reward_rate_model_free", "reward_rate_single_center")


def _learning_model_family(name):
    if name in RW_MODELS:
        return "rw"
    if name in KALMAN_MODELS:
        return "kalman"
    if name in RATE_MODELS:
        return "rate"
    return None


def _learning_reward_model(name):
    if name == "reward_rate_model_free":
        return "model-free"
    return "model-free" if name.endswith("_model_free") else "task-informed"
XI_COLUMNS = (
    "choice_xi_LL", "choice_xi_LR", "choice_xi_LN",
    "choice_xi_RL", "choice_xi_RR", "choice_xi_RN",
    "choice_xi_NL", "choice_xi_NR", "choice_xi_NN",
)
PARAMETER_NAMES = (
    "log_acquisition_rate", "beta_acquisition_value",
    "gamma_acquisition_sensory", "beta_acquisition_ambiguity",
    "log_loss_rate", "beta_loss_value", "gamma_loss_sensory",
    "beta_loss_gaze_error", "beta_loss_ambiguity",
    "log_switch_baseline_rate", "beta_switch_value",
    "switch_sensory_gamma",
    "beta_switch_gaze_error", "beta_switch_gaze_to_other",
    "beta_switch_target_separation", "beta_switch_target_ambiguity",
    "beta_switch_trial_time",
)


def _alignment_for_column(steps, column, latency_spread_ms):
    temporary = steps.copy()
    temporary["belief_value_delta_left_minus_right"] = temporary[column]
    return vallearn._build_latency_value_alignment(
        temporary, latency_spread_ms
    )


def _aligned_values(steps, column, alignment):
    return vallearn._apply_latency_value_alignment(
        steps[column].to_numpy(dtype=float), alignment
    )


def _joint_transition_frame(
    result, latency_spread_ms=25.0, max_gap_sec=0.1,
    min_bout_age_sec=0.0,
):
    """Build joint transition rows and apply an origin-specific risk set.

    ``min_bout_age_sec`` suppresses likelihood mass whose origin is a tracked
    target until that target's posterior expected bout age reaches the
    threshold.  Non-tracking-origin mass is retained, so acquisition remains
    estimable during the beginning of a tracking bout.  The retained HMM mass
    is deliberately not renormalized after masking: an uncertain early
    tracked origin should contribute less evidence, not become acquisition.
    """
    min_bout_age_sec = float(min_bout_age_sec)
    if not np.isfinite(min_bout_age_sec) or min_bout_age_sec < 0:
        raise ValueError("min_bout_age_sec must be finite and nonnegative")
    steps = result["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True)
    missing = sorted(set(XI_COLUMNS).difference(steps.columns))
    if missing:
        raise ValueError(
            "Full 3-state pairwise SM3 posteriors are required. Reload the "
            "session with the updated vallearn loader. Missing: "
            + ", ".join(missing)
        )
    table = vallearn._latency_aligned_switch_predictors(
        steps, latency_spread_ms, px_per_degree=vallearn._px_per_degree(result)
    )
    left_alignment = _alignment_for_column(
        steps, "belief_value_left", latency_spread_ms
    )
    right_alignment = _alignment_for_column(
        steps, "belief_value_right", latency_spread_ms
    )
    table["latency_aligned_value_left"] = _aligned_values(
        steps, "belief_value_left", left_alignment
    )
    table["latency_aligned_value_right"] = _aligned_values(
        steps, "belief_value_right", right_alignment
    )
    previous_time = table.groupby("trial", sort=False)[
        "step_onset_abs"
    ].shift(1)
    table["duration_sec"] = table["step_onset_abs"]-previous_time
    # pandas may expose a read-only view here (notably with copy-on-write).
    # This tensor is normalized and risk-masked in place below, so request an
    # owned writable buffer explicitly.
    xi = table.loc[:, XI_COLUMNS].to_numpy(
        dtype=float, copy=True
    ).reshape(-1, 3, 3)
    pair_mass = np.sum(xi, axis=(1, 2))
    positive_mass = np.isfinite(pair_mass) & (pair_mass > 0)
    xi[positive_mass] /= pair_mass[positive_mass, None, None]
    expected_left_age = np.zeros(len(table), dtype=float)
    expected_right_age = np.zeros(len(table), dtype=float)
    for _, trial_rows in table.groupby("trial", sort=False):
        indices = trial_rows.index.to_numpy(dtype=int)
        for position in range(1, len(indices)):
            current_index = indices[position]
            previous_index = indices[position-1]
            dt = float(table.at[current_index, "duration_sec"])
            if not np.isfinite(dt) or dt <= 0 or dt > float(max_gap_sec):
                continue
            current_left = float(np.sum(xi[current_index, :, 0]))
            current_right = float(np.sum(xi[current_index, :, 1]))
            left_stay = (
                np.clip(xi[current_index, 0, 0]/current_left, 0, 1)
                if current_left > 0 else 0.0
            )
            right_stay = (
                np.clip(xi[current_index, 1, 1]/current_right, 0, 1)
                if current_right > 0 else 0.0
            )
            expected_left_age[current_index] = (
                dt+left_stay*expected_left_age[previous_index]
            )
            expected_right_age[current_index] = (
                dt+right_stay*expected_right_age[previous_index]
            )
    table["expected_bout_age_left_sec"] = expected_left_age
    table["expected_bout_age_right_sec"] = expected_right_age
    grouped = table.groupby("trial", sort=False)
    table["previous_bout_age_left_sec"] = grouped[
        "expected_bout_age_left_sec"
    ].shift(1)
    table["previous_bout_age_right_sec"] = grouped[
        "expected_bout_age_right_sec"
    ].shift(1)
    left_risk = (
        np.isfinite(table["previous_bout_age_left_sec"])
        & (table["previous_bout_age_left_sec"] >= min_bout_age_sec)
    ).to_numpy(dtype=bool)
    right_risk = (
        np.isfinite(table["previous_bout_age_right_sec"])
        & (table["previous_bout_age_right_sec"] >= min_bout_age_sec)
    ).to_numpy(dtype=bool)
    table["left_origin_in_risk_set"] = left_risk
    table["right_origin_in_risk_set"] = right_risk
    if min_bout_age_sec > 0:
        xi[~left_risk, 0, :] = 0.0
        xi[~right_risk, 1, :] = 0.0
    usable_pair_mass = np.sum(xi, axis=(1, 2))
    valid = (
        np.all(np.isfinite(xi), axis=(1, 2)) & (usable_pair_mass > 0)
        & np.isfinite(table["duration_sec"])
        & (table["duration_sec"] > 0)
        & (table["duration_sec"] <= float(max_gap_sec))
        & np.isfinite(table["latency_aligned_value_left"])
        & np.isfinite(table["latency_aligned_value_right"])
        & np.isfinite(table["latency_aligned_sensory_sd_left_deg"])
        & np.isfinite(table["latency_aligned_sensory_sd_right_deg"])
        & np.isfinite(table["latency_aligned_target_separation_deg"])
        & np.isfinite(table["latency_aligned_target_ambiguity"])
        & np.isfinite(table["latency_aligned_trial_time_sec"])
    )
    table = table.loc[valid].reset_index(drop=True)
    xi = xi[valid]
    for index, column in enumerate(XI_COLUMNS):
        table[column] = xi[:, index // 3, index % 3]
    return table, left_alignment, right_alignment


def _replace_candidate_values(template, candidate_steps, left_alignment, right_alignment):
    output = template.copy()
    output["latency_aligned_value_left"] = _aligned_values(
        candidate_steps, "belief_value_left", left_alignment
    )[template["_source_row"].to_numpy(dtype=int)]
    output["latency_aligned_value_right"] = _aligned_values(
        candidate_steps, "belief_value_right", right_alignment
    )[template["_source_row"].to_numpy(dtype=int)]
    return output


def _safe_standardization(values, selected):
    values = np.asarray(values, dtype=float)
    selected_values = values[selected & np.isfinite(values)]
    mean = float(np.mean(selected_values))
    sd = float(np.std(selected_values))
    if not np.isfinite(sd) or sd < 1e-10:
        sd = 1.0
    return mean, sd


def _prepare_fold_static_arrays(frame, ideal_frame, train):
    """Prepare candidate-invariant likelihood arrays once per CV fold."""
    ideal_values = np.concatenate((
        ideal_frame["latency_aligned_value_left"].to_numpy(float),
        ideal_frame["latency_aligned_value_right"].to_numpy(float),
    ))
    duplicated_train = np.tile(train, 2)
    value_mean, value_sd = _safe_standardization(
        ideal_values, duplicated_train
    )

    left_sd = frame["latency_aligned_sensory_sd_left_deg"].to_numpy(float)
    right_sd = frame["latency_aligned_sensory_sd_right_deg"].to_numpy(float)
    sensory_reference = float(np.nanmedian(np.concatenate((
        left_sd[train], right_sd[train],
    ))))
    if not np.isfinite(sensory_reference) or sensory_reference <= 0:
        sensory_reference = 1.0
    sensory_left = left_sd/sensory_reference
    sensory_right = right_sd/sensory_reference

    gaze_left = frame["latency_aligned_gaze_distance_left_deg"].to_numpy(float)
    gaze_right = frame["latency_aligned_gaze_distance_right_deg"].to_numpy(float)
    gaze_all = np.concatenate((gaze_left, gaze_right))
    gaze_mean, gaze_sd = _safe_standardization(gaze_all, duplicated_train)
    gaze_left_z = np.nan_to_num((gaze_left-gaze_mean)/gaze_sd, nan=0.0)
    gaze_right_z = np.nan_to_num((gaze_right-gaze_mean)/gaze_sd, nan=0.0)

    common = np.column_stack((
        frame["latency_aligned_target_separation_deg"].to_numpy(float),
        frame["latency_aligned_target_ambiguity"].to_numpy(float),
        frame["latency_aligned_trial_time_sec"].to_numpy(float),
    ))
    common_mean = np.mean(common[train], axis=0)
    common_sd = np.std(common[train], axis=0)
    common_sd[~np.isfinite(common_sd) | (common_sd < 1e-10)] = 1.0
    common_z = (common-common_mean)/common_sd
    switch_lr_controls = np.column_stack((
        gaze_left_z, gaze_right_z, common_z,
    ))
    switch_rl_controls = np.column_stack((
        gaze_right_z, gaze_left_z, common_z,
    ))
    return {
        "sensory_left": sensory_left, "sensory_right": sensory_right,
        "gaze_left_z": gaze_left_z, "gaze_right_z": gaze_right_z,
        "ambiguity": frame["latency_aligned_target_ambiguity"].to_numpy(float),
        "switch_lr_controls": switch_lr_controls,
        "switch_rl_controls": switch_rl_controls,
        "duration": frame["duration_sec"].to_numpy(float),
        "xi": frame.loc[:, XI_COLUMNS].to_numpy(float).reshape(-1, 3, 3),
        "value_mean": value_mean, "value_sd": value_sd,
        "sensory_reference": sensory_reference,
    }


def _fold_arrays_with_values(static_arrays, left_value, right_value):
    """Insert candidate values into precomputed fold arrays without pandas."""
    left_value = np.asarray(left_value, dtype=float)
    right_value = np.asarray(right_value, dtype=float)
    n_rows = len(static_arrays["duration"])
    if left_value.shape != (n_rows,) or right_value.shape != (n_rows,):
        raise ValueError("Candidate value arrays do not match transition rows")
    output = dict(static_arrays)
    output["value_left_z"] = (
        left_value-static_arrays["value_mean"]
    )/static_arrays["value_sd"]
    output["value_right_z"] = (
        right_value-static_arrays["value_mean"]
    )/static_arrays["value_sd"]
    return output


def _prepare_fold_arrays(frame, ideal_frame, train):
    static = _prepare_fold_static_arrays(frame, ideal_frame, train)
    return _fold_arrays_with_values(
        static,
        frame["latency_aligned_value_left"].to_numpy(float),
        frame["latency_aligned_value_right"].to_numpy(float),
    )


def _joint_transition_rates(theta, arrays, xp=np):
    theta = xp.asarray(theta, dtype=float)
    vl, vr = arrays["value_left_z"], arrays["value_right_z"]
    sl, sr = arrays["sensory_left"], arrays["sensory_right"]
    gl, gr = arrays["gaze_left_z"], arrays["gaze_right_z"]
    ambiguity = arrays["ambiguity"]
    duration = arrays["duration"]
    acq_left = xp.exp(xp.clip(
        theta[0]+theta[1]*vl-theta[2]*sl-theta[3]*ambiguity, -20, 12
    ))
    acq_right = xp.exp(xp.clip(
        theta[0]+theta[1]*vr-theta[2]*sr-theta[3]*ambiguity, -20, 12
    ))
    loss_left = xp.exp(xp.clip(
        theta[4]-theta[5]*vl+theta[6]*sl+theta[7]*gl
        +theta[8]*ambiguity, -20, 12
    ))
    loss_right = xp.exp(xp.clip(
        theta[4]-theta[5]*vr+theta[6]*sr+theta[7]*gr
        +theta[8]*ambiguity, -20, 12
    ))
    advantage_lr = vr-vl
    advantage_rl = vl-vr
    beta_lr = theta[10]/(1.0+theta[11]*sr)
    beta_rl = theta[10]/(1.0+theta[11]*sl)
    switch_lr = xp.exp(xp.clip(
        theta[9]+beta_lr*advantage_lr
        +arrays["switch_lr_controls"] @ theta[12:17], -20, 12
    ))
    switch_rl = xp.exp(xp.clip(
        theta[9]+beta_rl*advantage_rl
        +arrays["switch_rl_controls"] @ theta[12:17], -20, 12
    ))

    zero = xp.zeros_like(acq_left)
    return xp.stack((
        xp.stack((zero, switch_lr, loss_left), axis=-1),
        xp.stack((switch_rl, zero, loss_right), axis=-1),
        xp.stack((acq_left, acq_right, zero), axis=-1),
    ), axis=-2)


def _joint_transition_probabilities(theta, arrays, threshold_smoothness=None):
    return transition_likelihood.competing_probabilities(
        _joint_transition_rates(theta, arrays), arrays["duration"],
    )


def _joint_training_loss(theta, arrays, weight, likelihood="discrete", return_parts=False):
    # Candidate construction can intentionally omit held-out session values.
    # Slice before scoring: multiplying their NaNs by zero is not sufficient.
    selected = np.asarray(weight) > 0
    result = transition_likelihood.transition_nll(
        _joint_transition_rates(theta, arrays)[selected], arrays["xi"][selected],
        arrays["duration"][selected], weight=np.asarray(weight)[selected],
        likelihood=likelihood, return_parts=return_parts,
    )
    return result if return_parts else float(result)


if jax is not None:
    def _joint_transition_probabilities_jax(theta, arrays, tau=None):
        return transition_likelihood.competing_probabilities(
            _joint_transition_rates(theta, arrays, jnp), arrays["duration"], xp=jnp,
        )

    def _joint_objective_jax(theta, arrays, fit_weight, tau, l2, likelihood="discrete"):
        nll = transition_likelihood.transition_nll(
            _joint_transition_rates(theta, arrays, jnp), arrays["xi"], arrays["duration"],
            weight=fit_weight, likelihood=likelihood, xp=jnp,
        )
        penalized = theta[jnp.asarray((
            1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16,
        ))]
        return nll+l2*jnp.sum(penalized**2)

    _joint_value_and_grad_jax = jax.jit(
        jax.value_and_grad(_joint_objective_jax), static_argnums=(5,),
    )
else:
    _joint_value_and_grad_jax = None


def _initial_joint_hazard_parameters(arrays, train, cost_bounds, gamma_bounds):
    """Return the empirical initialization and bounds for a joint hazard fit."""
    xi = arrays["xi"]
    duration = arrays["duration"]
    origin = np.sum(xi, axis=2)

    def empirical_rate(mass, exposure):
        return max(float(np.sum(mass[train])/np.sum(exposure[train]*duration[train])), 1e-4)

    acq_rate = empirical_rate(xi[:, 2, 0]+xi[:, 2, 1], origin[:, 2])
    loss_rate = empirical_rate(xi[:, 0, 2]+xi[:, 1, 2], origin[:, 0]+origin[:, 1])
    switch_rate = empirical_rate(xi[:, 0, 1]+xi[:, 1, 0], origin[:, 0]+origin[:, 1])
    initial = np.asarray([
        np.log(acq_rate/2), .1, .1, .1,
        np.log(loss_rate), .1, .1, .1, .1,
        np.log(switch_rate), .1, .5,
        0, 0, 0, 0, 0,
    ], dtype=float)
    bounds = [
        (-12, 5), (0, 5), (0, 5), (0, 5),
        (-12, 5), (0, 5), (0, 5), (0, 5), (0, 5),
        (-12, 5), (0, 5), tuple(map(float, gamma_bounds)),
        *[(-5, 5)]*5,
    ]
    return initial, bounds


def _fit_joint_hazard(frame, ideal_frame, train, *, threshold_smoothness,
                      cost_bounds, gamma_bounds, l2, maxiter,
                      initial_theta=None, sample_weight=None,
                      optimizer_backend="auto", arrays=None, likelihood="discrete"):
    likelihood = transition_likelihood.normalize_likelihood(likelihood)
    total_start = time.perf_counter()
    if arrays is None:
        arrays = _prepare_fold_arrays(frame, ideal_frame, train)
    array_seconds = time.perf_counter()-total_start
    xi = arrays["xi"]
    duration = arrays["duration"]
    if sample_weight is None:
        sample_weight = np.ones(len(duration), dtype=float)
    else:
        sample_weight = np.asarray(sample_weight, dtype=float)
        if sample_weight.shape != (len(duration),):
            raise ValueError("sample_weight must have one value per interval")
        if np.any(~np.isfinite(sample_weight)) or np.any(sample_weight < 0):
            raise ValueError("sample_weight must be finite and nonnegative")

    initial, bounds = _initial_joint_hazard_parameters(
        arrays, train, cost_bounds, gamma_bounds
    )
    if initial_theta is not None:
        warm = np.asarray(initial_theta, dtype=float)
        if warm.shape == initial.shape and np.all(np.isfinite(warm)):
            initial = np.asarray([
                np.clip(value, *bound)
                for value, bound in zip(warm, bounds)
            ])

    optimizer_backend = str(optimizer_backend).strip().lower()
    if optimizer_backend == "auto":
        optimizer_backend = "jax" if jax is not None else "numpy"
    if optimizer_backend not in {"jax", "numpy"}:
        raise ValueError("optimizer_backend must be auto, jax, or numpy")
    if optimizer_backend == "jax" and jax is None:
        raise ImportError("optimizer_backend='jax' requires jax and jaxlib")
    compile_seconds = 0.0
    if optimizer_backend == "jax":
        jax_arrays = {
            key: jnp.asarray(arrays[key][train], dtype=jnp.float64)
            for key in (
                "value_left_z", "value_right_z", "sensory_left",
                "sensory_right", "gaze_left_z", "gaze_right_z",
                "ambiguity", "switch_lr_controls", "switch_rl_controls",
                "duration", "xi",
            )
        }
        fit_weight = jnp.asarray(
            sample_weight[train], dtype=jnp.float64
        )
        first_call = True

        def objective(theta):
            nonlocal first_call, compile_seconds
            call_start = time.perf_counter()
            value, gradient = _joint_value_and_grad_jax(
                jnp.asarray(theta, dtype=jnp.float64), jax_arrays, fit_weight,
                jnp.asarray(0.0 if threshold_smoothness is None else threshold_smoothness,
                            dtype=jnp.float64),
                jnp.asarray(l2, dtype=jnp.float64),
                likelihood,
            )
            value.block_until_ready()
            elapsed = time.perf_counter()-call_start
            if first_call:
                compile_seconds = elapsed
                first_call = False
            return float(value), np.asarray(gradient, dtype=float)
        minimize_jac = True
    else:
        def objective(theta):
            nll = _joint_training_loss(
                theta, arrays, sample_weight*np.asarray(train, float), likelihood,
            )
            # Do not shrink baseline log-rates.
            penalized = np.asarray(theta)[[
                1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16,
            ]]
            return float(nll + float(l2)*np.sum(penalized**2))
        minimize_jac = None

    optimizer_start = time.perf_counter()
    fitted = minimize(
        objective, initial, method="L-BFGS-B", bounds=bounds,
        jac=minimize_jac,
        options={"maxiter": int(maxiter), "ftol": 1e-8},
    )
    optimizer_seconds = time.perf_counter()-optimizer_start
    probability = _joint_transition_probabilities(
        fitted.x, arrays, threshold_smoothness
    )
    weighted_xi = xi[train]*sample_weight[train, None, None]
    training_nll = _joint_training_loss(
        fitted.x, arrays, sample_weight*np.asarray(train, float), likelihood,
    )
    loss_parts = _joint_training_loss(
        fitted.x, arrays, sample_weight*np.asarray(train, float), likelihood,
        return_parts=True,
    )
    return {
        "theta": np.asarray(fitted.x), "probability": probability,
        "training_nll": training_nll, "success": bool(fitted.success),
        "likelihood": likelihood,
        "training_loss_parts": {key: float(value) for key, value in loss_parts.items()},
        "message": str(fitted.message), "n_iterations": int(fitted.nit),
        "arrays": arrays,
        "timing": {
            "backend": optimizer_backend,
            "array_preparation_seconds": float(array_seconds),
            "optimizer_seconds": float(optimizer_seconds),
            "jax_first_call_seconds": float(compile_seconds),
            "total_seconds": float(time.perf_counter()-total_start),
        },
    }


def _grid_axis(bounds, start, size):
    axis = np.geomspace(float(bounds[0]), float(bounds[1]), int(size))
    axis[np.argmin(np.abs(np.log(axis)-np.log(float(start))))] = float(start)
    return np.sort(np.unique(axis))


def _fully_joint_multistarts(configured_start, bounds, n_starts):
    """Return deterministic, opposing log-space learner starts."""
    configured = np.asarray(configured_start, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    n_starts = int(n_starts)
    if configured.shape != (2,) or bounds.shape != (2, 2):
        raise ValueError("Fully joint multistarts require two parameters")
    configured = np.clip(configured, bounds[:, 0], bounds[:, 1])
    starts = [tuple(configured)]

    def interpolate(parameter, fraction):
        lower, upper = bounds[parameter]
        if lower > 0:
            return float(np.exp(
                np.log(lower)+fraction*(np.log(upper)-np.log(lower))
            ))
        return float(lower+fraction*(upper-lower))

    fractions = np.linspace(0.2, 0.8, max(n_starts-1, 1))
    for fraction in fractions:
        candidate = (
            interpolate(0, float(fraction)),
            interpolate(1, float(1-fraction)),
        )
        if not any(np.allclose(candidate, existing) for existing in starts):
            starts.append(candidate)
        if len(starts) >= n_starts:
            break
    for fraction in np.linspace(0.15, 0.85, max(2*n_starts, 2)):
        if len(starts) >= n_starts:
            break
        candidate = (
            interpolate(0, float(fraction)),
            interpolate(1, float(fraction)),
        )
        if not any(np.allclose(candidate, existing) for existing in starts):
            starts.append(candidate)
    return tuple(starts[:n_starts])


def fit_joint_state_value_models(
    session_data, *, grid_shape=41, prior_mean_px=None, prior_sd_deg=12.0,
    threshold_sd_points=40.0, reward_rate_scale=1.0,
    rw_positive_start=0.3, rw_negative_start=0.2,
    rw_positive_bounds=(0.01, 1.0), rw_negative_bounds=(0.01, 1.0),
    rw_grid_size=4, eligibility_time_constant_sec=0.9,
    rw_optimizer="shared-grid", rw_optimizer_maxiter=15,
    rw_block_cycles=2, rw_block_xatol=1e-3, rw_block_tol=1e-5,
    refractory_period_sec=0.25,
    initial_reward_probability="estimate_by_threshold",
    kalman_internal_sd_start=1.0, kalman_process_start=0.1,
    kalman_internal_sd_bounds=(1e-4, 10.0),
    kalman_process_bounds=(1e-4, 3.0), kalman_grid_size=4,
    kalman_optimizer="shared-grid", kalman_optimizer_maxiter=15,
    kalman_block_cycles=2, kalman_block_xatol=1e-3,
    kalman_block_tol=1e-5,
    n_folds=5, seed=2026, latency_spread_ms=25.0, max_gap_sec=0.1,
    min_bout_age_sec=0.10,
    gamma_bounds=(0.0, 5.0), l2=1e-3, maxiter=80, n_jobs=1,
    likelihood="discrete",
):
    """Cross-fit one joint N/L/R transition model for four learning rules.

    RW and Kalman learning parameters can use the original ``shared-grid``
    profile, a continuous joint L-BFGS-B profile, or bounded
    ``block-coordinate`` profiling. Every proposed learning-parameter pair
    refits the joint transition likelihood using training trials only.
    ``likelihood='event_exposure'`` uses an equivalent event/survival
    factorization shared by every learner; ``'discrete'`` preserves the
    categorical representation. Neither option removes at-risk intervals.
    """
    likelihood = transition_likelihood.normalize_likelihood(likelihood)
    fit_hazard = partial(_fit_joint_hazard, likelihood=likelihood)
    threshold_smoothness = None
    cost_bounds = (0.0, 0.0)
    def normalize_optimizer(value, name):
        value = str(value).strip().lower().replace("_", "-")
        aliases = {
            "grid": "shared-grid", "shared-grid": "shared-grid",
            "joint": "joint", "lbfgsb": "joint", "l-bfgs-b": "joint",
            "block": "block-coordinate", "coordinate": "block-coordinate",
            "block-coordinate": "block-coordinate",
        }
        if value not in aliases:
            raise ValueError(
                f"{name} must be 'shared-grid', 'joint', or "
                "'block-coordinate'"
            )
        return aliases[value]

    rw_optimizer = normalize_optimizer(rw_optimizer, "rw_optimizer")
    kalman_optimizer = normalize_optimizer(
        kalman_optimizer, "kalman_optimizer"
    )
    grid_shape = rewlearn._square_grid_size(grid_shape)
    base_models = vallearn.build_initial_value_models(
        session_data,
        models=("no_learning", "ideal_observer"),
        grid_shape=grid_shape, prior_mean_px=prior_mean_px,
        prior_sd_deg=prior_sd_deg,
        threshold_sd_points=threshold_sd_points,
        reward_rate_scale=reward_rate_scale,
    )
    ex, steps, events = (
        session_data["ex"], session_data["steps"], session_data["events"]
    )
    initial_rw = vallearn.build_rescorla_wagner_belief(
        ex, steps, events, grid_shape=grid_shape,
        prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
        learning_rate=rw_positive_start,
        negative_learning_rate=rw_negative_start,
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec,
        initial_reward_probability=initial_reward_probability,
        return_prepared=True, engine="numpy",
    )
    rw_prepared = initial_rw.pop("_rw_prepared")
    initial_kalman = vallearn.build_positive_event_kalman_belief(
        ex, steps, events, grid_shape=grid_shape,
        prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
        internal_observation_sd_deg=kalman_internal_sd_start,
        process_sd_deg_sqrt_sec=kalman_process_start,
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec, return_prepared=True,
    )
    kalman_prepared = initial_kalman.pop("_kalman_prepared")
    base_models["rescorla_wagner"] = initial_rw
    base_models["positive_event_kalman"] = initial_kalman

    frames = {}
    alignments = {}
    for name, model in base_models.items():
        frame, left_alignment, right_alignment = _joint_transition_frame(
            model, latency_spread_ms=latency_spread_ms,
            max_gap_sec=max_gap_sec,
            min_bout_age_sec=min_bout_age_sec,
        )
        frames[name] = frame
        alignments[name] = (left_alignment, right_alignment)
    keys = ["trial", "step", "step_onset_abs"]
    reference_keys = pd.MultiIndex.from_frame(frames["ideal_observer"][keys])
    for name, frame in frames.items():
        if not pd.MultiIndex.from_frame(frame[keys]).equals(reference_keys):
            raise RuntimeError(f"{name} transition rows do not align")

    # Source-row lookup is explicit because invalid first/gap rows were removed.
    full_keys = pd.MultiIndex.from_frame(initial_rw["steps"][["trial", "step"]])
    retained_keys = pd.MultiIndex.from_frame(frames["rescorla_wagner"][["trial", "step"]])
    source_rows = full_keys.get_indexer(retained_keys)
    if np.any(source_rows < 0):
        raise RuntimeError("Joint transition rows do not map to belief steps")
    for frame in frames.values():
        frame["_source_row"] = source_rows

    rw_pairs = [
        (float(a), float(b))
        for a in _grid_axis(rw_positive_bounds, rw_positive_start, rw_grid_size)
        for b in _grid_axis(rw_negative_bounds, rw_negative_start, rw_grid_size)
    ]
    kalman_pairs = [
        (float(a), float(b))
        for a in _grid_axis(
            kalman_internal_sd_bounds, kalman_internal_sd_start,
            kalman_grid_size,
        )
        for b in _grid_axis(
            kalman_process_bounds, kalman_process_start, kalman_grid_size,
        )
    ]

    def candidate_frame(name, pair):
        if name == "rescorla_wagner":
            if np.allclose(pair, (rw_positive_start, rw_negative_start)):
                candidate = initial_rw
            else:
                candidate = vallearn.build_rescorla_wagner_belief(
                    ex, steps, events, grid_shape=grid_shape,
                    prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                    learning_rate=pair[0], negative_learning_rate=pair[1],
                    eligibility_time_constant_sec=eligibility_time_constant_sec,
                    refractory_period_sec=refractory_period_sec,
                    initial_reward_probability=initial_reward_probability,
                    store_snapshot_beliefs=False,
                    store_belief_diagnostics=False, value_only=True,
                    prepared=rw_prepared, engine="numpy",
                )
        else:
            if np.allclose(pair, (kalman_internal_sd_start, kalman_process_start)):
                candidate = initial_kalman
            else:
                candidate = vallearn.build_positive_event_kalman_belief(
                    ex, steps, events, grid_shape=grid_shape,
                    prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                    internal_observation_sd_deg=pair[0],
                    process_sd_deg_sqrt_sec=pair[1],
                    eligibility_time_constant_sec=eligibility_time_constant_sec,
                    refractory_period_sec=refractory_period_sec,
                    store_belief_diagnostics=False, value_only=True,
                    prepared=kalman_prepared,
                )
        candidate_steps = candidate["steps"].reset_index(drop=True)
        left_alignment, right_alignment = alignments[name]
        return _replace_candidate_values(
            frames[name], candidate_steps, left_alignment, right_alignment
        )

    candidate_frames = {"rescorla_wagner": {}, "positive_event_kalman": {}}
    optimizer_by_model = {
        "rescorla_wagner": rw_optimizer,
        "positive_event_kalman": kalman_optimizer,
    }
    for name, pairs in (
        ("rescorla_wagner", rw_pairs),
        ("positive_event_kalman", kalman_pairs),
    ):
        if optimizer_by_model[name] != "shared-grid":
            continue
        for index, pair in enumerate(pairs, start=1):
            candidate_frames[name][pair] = candidate_frame(name, pair)
            print(f"\rBuilding {name} beliefs: {index}/{len(pairs)}", end="", flush=True)
        print()

    trials = np.asarray(sorted(frames["ideal_observer"]["trial"].unique()))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(trials)
    folds = [part for part in np.array_split(trials, min(int(n_folds), len(trials))) if len(part)]

    def fit_fold(fold_number, heldout_trials):
        test = frames["ideal_observer"]["trial"].isin(heldout_trials).to_numpy()
        train = ~test
        ideal_frame = frames["ideal_observer"]
        fitted_models = {}
        profiles = []
        for name in ("no_learning", "ideal_observer"):
            fitted_models[name] = fit_hazard(
                frames[name], ideal_frame, train,
                threshold_smoothness=threshold_smoothness,
                cost_bounds=cost_bounds, gamma_bounds=gamma_bounds,
                l2=l2, maxiter=maxiter,
            )
        for name, pairs in (
            ("rescorla_wagner", rw_pairs),
            ("positive_event_kalman", kalman_pairs),
        ):
            optimizer = optimizer_by_model[name]
            if optimizer == "shared-grid":
                best = None
                warm = None
                for pair in pairs:
                    frame = candidate_frames[name][pair]
                    fitted = fit_hazard(
                        frame, ideal_frame, train,
                        threshold_smoothness=threshold_smoothness,
                        cost_bounds=cost_bounds, gamma_bounds=gamma_bounds,
                        l2=l2, maxiter=maxiter, initial_theta=warm,
                    )
                    warm = fitted["theta"]
                    profiles.append({
                        "fold": fold_number, "model": name,
                        "parameter_1": pair[0], "parameter_2": pair[1],
                        "training_nll": fitted["training_nll"],
                        "optimizer_method": optimizer,
                        "block_cycle": 0, "block_coordinate": "grid",
                    })
                    if best is None or fitted["training_nll"] < best[1]["training_nll"]:
                        best = (pair, fitted, frame)
                optimizer_diagnostics = {
                    "method": optimizer, "success": True,
                    "n_evaluations": len(pairs), "block_cycles": 0,
                }
            else:
                evaluated = {}
                context = {"cycle": 0, "coordinate": "initial"}
                if name == "rescorla_wagner":
                    start = (rw_positive_start, rw_negative_start)
                    parameter_bounds = (rw_positive_bounds, rw_negative_bounds)
                    optimizer_maxiter = rw_optimizer_maxiter
                    block_cycles = rw_block_cycles
                    block_xatol = rw_block_xatol
                    block_tol = rw_block_tol
                else:
                    start = (kalman_internal_sd_start, kalman_process_start)
                    parameter_bounds = (
                        kalman_internal_sd_bounds, kalman_process_bounds,
                    )
                    optimizer_maxiter = kalman_optimizer_maxiter
                    block_cycles = kalman_block_cycles
                    block_xatol = kalman_block_xatol
                    block_tol = kalman_block_tol

                def profile_objective(raw_pair):
                    pair = tuple(float(value) for value in raw_pair)
                    key = tuple(round(value, 12) for value in pair)
                    if key not in evaluated:
                        frame = candidate_frame(name, pair)
                        warm = None
                        if evaluated:
                            nearest = min(
                                evaluated,
                                key=lambda candidate: np.linalg.norm(
                                    np.log(np.asarray(candidate))
                                    -np.log(np.asarray(pair))
                                ),
                            )
                            warm = evaluated[nearest][1]["theta"]
                        fitted = fit_hazard(
                            frame, ideal_frame, train,
                            threshold_smoothness=threshold_smoothness,
                            cost_bounds=cost_bounds, gamma_bounds=gamma_bounds,
                            l2=l2, maxiter=maxiter, initial_theta=warm,
                        )
                        evaluated[key] = (frame, fitted, pair)
                        profiles.append({
                            "fold": fold_number, "model": name,
                            "parameter_1": pair[0], "parameter_2": pair[1],
                            "training_nll": fitted["training_nll"],
                            "optimizer_method": optimizer,
                            "block_cycle": context.get("cycle", 0),
                            "block_coordinate": context.get(
                                "coordinate", "joint"
                            ),
                        })
                    return evaluated[key][1]["training_nll"]

                result = vallearn._optimize_profile_learning_rates(
                    profile_objective, start, parameter_bounds,
                    method=optimizer, maxiter=optimizer_maxiter,
                    block_cycles=block_cycles, block_xatol=block_xatol,
                    block_tol=block_tol, evaluation_context=context,
                )
                selected_pair = tuple(float(value) for value in result.x)
                profile_objective(selected_pair)
                selected_key = tuple(round(value, 12) for value in selected_pair)
                selected_frame, selected_fit, selected_pair = evaluated[selected_key]
                best = (selected_pair, selected_fit, selected_frame)
                optimizer_diagnostics = {
                    "method": optimizer, "success": bool(result.success),
                    "n_evaluations": len(evaluated),
                    "block_cycles": int(result.get(
                        "block_cycles_completed", 0
                    )),
                }
            best[1]["learning_optimizer"] = optimizer_diagnostics
            fitted_models[name] = best

        prediction_rows, parameter_rows = [], []
        for name in MODEL_ORDER:
            if name in ("rescorla_wagner", "positive_event_kalman"):
                pair, fitted, frame = fitted_models[name]
            else:
                pair, fitted = (np.nan, np.nan), fitted_models[name]
                frame = frames[name]
            probability = fitted["probability"]
            xi = fitted["arrays"]["xi"]
            selected = np.flatnonzero(test)
            for row_index in selected:
                origin_mass = np.sum(xi[row_index], axis=1)
                row = {
                    "model": name, "fold": fold_number,
                    "trial": frame.at[row_index, "trial"],
                    "step": frame.at[row_index, "step"],
                    "duration_sec": frame.at[row_index, "duration_sec"],
                    "value_left_z": fitted["arrays"]["value_left_z"][row_index],
                    "value_right_z": fitted["arrays"]["value_right_z"][row_index],
                    "bout_age_left_sec": frame.at[row_index, "previous_bout_age_left_sec"],
                    "bout_age_right_sec": frame.at[row_index, "previous_bout_age_right_sec"],
                    "reward_distance_left_deg": frame.at[row_index, "latency_aligned_reward_distance_left_deg"],
                    "reward_distance_right_deg": frame.at[row_index, "latency_aligned_reward_distance_right_deg"],
                    "gaze_distance_left_deg": frame.at[row_index, "latency_aligned_gaze_distance_left_deg"],
                    "gaze_distance_right_deg": frame.at[row_index, "latency_aligned_gaze_distance_right_deg"],
                    "target_visibility": frame.at[row_index, "target_visibility"],
                }
                for flat_index, column in enumerate(XI_COLUMNS):
                    origin, destination = divmod(flat_index, 3)
                    row[f"observed_{column[7:]}"] = xi[row_index, origin, destination]
                    row[f"conditional_{column[7:]}"] = probability[
                        row_index, origin, destination
                    ]
                    row[f"predicted_{column[7:]}"] = (
                        origin_mass[origin]
                        * probability[row_index, origin, destination]
                    )
                prediction_rows.append(row)
            parameter = {
                "model": name, "fold": fold_number,
                "heldout_trials": ", ".join(map(str, heldout_trials)),
                "training_nll": fitted["training_nll"],
                "likelihood": likelihood,
                "training_survival_nll": fitted["training_loss_parts"]["survival_loss"],
                "training_event_nll": fitted["training_loss_parts"]["event_loss"],
                "optimizer_success": fitted["success"],
                "optimizer_message": fitted["message"],
                "optimizer_iterations": fitted["n_iterations"],
                "learning_optimizer_method": fitted.get(
                    "learning_optimizer", {}
                ).get("method", np.nan),
                "learning_optimizer_success": fitted.get(
                    "learning_optimizer", {}
                ).get("success", np.nan),
                "learning_optimizer_n_evaluations": fitted.get(
                    "learning_optimizer", {}
                ).get("n_evaluations", 0),
                "learning_optimizer_block_cycles": fitted.get(
                    "learning_optimizer", {}
                ).get("block_cycles", 0),
                "rw_positive_learning_rate": pair[0] if name == "rescorla_wagner" else np.nan,
                "rw_negative_learning_rate": pair[1] if name == "rescorla_wagner" else np.nan,
                "kalman_internal_observation_sd_deg": pair[0] if name == "positive_event_kalman" else np.nan,
                "kalman_process_sd_deg_sqrt_sec": pair[1] if name == "positive_event_kalman" else np.nan,
                "value_mean": fitted["arrays"]["value_mean"],
                "value_sd": fitted["arrays"]["value_sd"],
                "sensory_reference_deg": fitted["arrays"]["sensory_reference"],
            }
            parameter.update(dict(zip(PARAMETER_NAMES, fitted["theta"])))
            parameter["acquisition_rate_per_s"] = float(np.exp(fitted["theta"][0]))
            parameter["loss_rate_per_s"] = float(np.exp(fitted["theta"][4]))
            parameter["switch_baseline_rate_per_s"] = float(np.exp(fitted["theta"][9]))
            parameter_rows.append(parameter)
        return prediction_rows, parameter_rows, profiles

    jobs = list(enumerate(folds, start=1))
    if int(n_jobs) == 1:
        results = []
        for index, job in enumerate(jobs, start=1):
            results.append(fit_fold(*job))
            print(f"Joint transition folds finished: {index}/{len(jobs)}")
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=int(n_jobs), prefer="threads")(
            delayed(fit_fold)(*job) for job in jobs
        )
    predictions = pd.DataFrame([
        row for result in results for row in result[0]
    ])
    parameters = pd.DataFrame([
        row for result in results for row in result[1]
    ])
    profile = pd.DataFrame([row for result in results for row in result[2]])
    metrics = joint_state_metrics(predictions)
    return {
        "metrics": metrics, "fold_parameters": parameters,
        "learning_profile": profile, "predictions": predictions,
        "fixed_models": base_models,
        "config": {
            "grid_shape": grid_shape, "n_folds": len(folds),
            "likelihood": likelihood,
            "latency_spread_ms": float(latency_spread_ms),
            "max_gap_sec": float(max_gap_sec),
            "min_bout_age_sec": float(min_bout_age_sec),
            "switch_link": "symmetric_log_hazard",
            "gamma_bounds": tuple(gamma_bounds),
            "rw_grid_size": int(rw_grid_size),
            "kalman_grid_size": int(kalman_grid_size),
            "rw_optimizer": rw_optimizer,
            "rw_optimizer_maxiter": int(rw_optimizer_maxiter),
            "rw_block_cycles": int(rw_block_cycles),
            "kalman_optimizer": kalman_optimizer,
            "kalman_optimizer_maxiter": int(kalman_optimizer_maxiter),
            "kalman_block_cycles": int(kalman_block_cycles),
        },
    }


def fit_across_session_joint_value_models(
    dataset, *, models=DEFAULT_ACROSS_SESSION_MODELS,
    transition_variant="symmetric_sensory_controls",
    learner_variant="both",
    grid_shape=41, prior_mean_px=None, prior_sd_deg=12.0,
    threshold_sd_points=40.0, reward_rate_scale=1.0,
    initial_positive_learning_rate=0.3,
    initial_negative_learning_rate=0.2,
    positive_learning_rate_bounds=(0.01, 1.0),
    negative_learning_rate_bounds=(0.01, 1.0),
    eligibility_time_constant_sec=0.9, refractory_period_sec=0.25,
    initial_reward_probability="estimate_by_threshold",
    initial_kalman_internal_observation_sd_deg=1.0,
    initial_kalman_process_sd_deg_sqrt_sec=0.1,
    kalman_internal_observation_sd_deg_bounds=(1e-4, 10.0),
    kalman_process_sd_deg_sqrt_sec_bounds=(1e-4, 3.0),
    initial_rate_grid_prior_fraction=0.05,
    initial_rate_grid_prior_exposure_sec=2.0,
    rate_grid_prior_fraction_bounds=(0.001, 1.0),
    rate_grid_prior_exposure_bounds=(0.05, 30.0),
    initial_rate_center_peak_fraction=0.05,
    initial_rate_center_forgetting_per_s=0.01,
    rate_center_peak_fraction_bounds=(0.001, 1.0),
    rate_center_forgetting_bounds=(0.0, 1.0),
    rate_optimizer="fully-joint",
    rate_optimizer_maxiter=15, rate_block_cycles=2,
    rate_block_xatol=1e-3, rate_block_tol=1e-5,
    n_folds=5, seed=2026, cv_unit="session",
    session_weighting="equal_session", latency_spread_ms=25.0,
    max_gap_sec=0.1, min_bout_age_sec=0.10,
    gamma_bounds=(0.0, 5.0), l2=1e-3,
    maxiter=80, alpha_optimizer="block-coordinate",
    alpha_optimizer_maxiter=15, alpha_block_cycles=2,
    alpha_block_xatol=1e-3, alpha_block_tol=1e-5,
    alpha_grid_size=5, kalman_optimizer="block-coordinate",
    kalman_optimizer_maxiter=15, kalman_block_cycles=2,
    kalman_block_xatol=1e-3, kalman_block_tol=1e-5,
    kalman_grid_size=5, preprocess_n_jobs=1, candidate_n_jobs=1,
    n_jobs=1, rw_engine="auto", kalman_engine="auto",
    hazard_optimizer_backend="auto", fully_joint_maxiter=80,
    fully_joint_n_starts=3,
    reuse_fixed_beliefs=True,
    candidate_cache_max_entries=1, store_fixed_models=False,
    fold_checkpoint_dir=None, resume_fold_checkpoints=True,
    fit_reference_model=True, likelihood="discrete",
):
    """Fit shared joint N/L/R value models across experimental blocks.

    Complete blocks (or dates) are held out. Each proposed RW or Kalman
    learning-parameter pair rebuilds causal beliefs independently within each
    block, then refits one shared 17-parameter acquisition/loss/switch model on
    the pooled training blocks.
    ``likelihood`` selects the common scoring representation independently
    of learner family and optimizer. Event/exposure checkpoints use a separate
    subdirectory. Held-out metrics retain the same categorical definition.
    """
    threshold_smoothness = None
    cost_bounds = (0.0, 0.0)
    fit_wall_start = time.perf_counter()
    likelihood = transition_likelihood.normalize_likelihood(likelihood)
    fit_hazard = partial(_fit_joint_hazard, likelihood=likelihood)
    sessions = list(dataset["sessions"])
    cv_unit = str(cv_unit).strip().lower()
    if cv_unit not in {"session", "date", "trial"}:
        raise ValueError("cv_unit must be session, date, or trial")
    if len(sessions) < 2 and cv_unit != "trial":
        raise ValueError(
            "At least two sessions are required unless cv_unit='trial'"
        )
    model_order = tuple(dict.fromkeys(str(name) for name in models))
    if not model_order:
        raise ValueError("models must contain at least one model name")
    unknown_models = sorted(
        set(model_order).difference(ACROSS_SESSION_MODEL_ORDER)
    )
    if unknown_models:
        raise ValueError(
            "Unknown model(s): " + ", ".join(unknown_models)
            + ". Available models: " + ", ".join(ACROSS_SESSION_MODEL_ORDER)
        )
    if "ideal_observer" not in model_order:
        raise ValueError(
            "models must include 'ideal_observer'; it supplies the common "
            "value scaling and optional optimal-learner sensory bound"
        )
    fit_reference_model = bool(fit_reference_model)
    output_model_order = (
        model_order if fit_reference_model
        else tuple(name for name in model_order if name != "ideal_observer")
    )
    if not output_model_order:
        raise ValueError("At least one output model must be requested")
    transition_variant = str(transition_variant).strip().lower().replace(
        "-", "_"
    )
    if transition_variant not in TRANSITION_VARIANTS:
        raise ValueError(
            "Unknown transition_variant. Available variants: "
            + ", ".join(TRANSITION_VARIANTS)
        )
    learner_variant = str(learner_variant).strip().lower().replace("-", "_")
    if learner_variant not in LEARNER_VARIANTS:
        raise ValueError(
            "Unknown learner_variant. Available variants: "
            + ", ".join(LEARNER_VARIANTS)
        )
    selected_learning = {
        _learning_reward_model(name).replace("-", "_")
        for name in model_order if _learning_model_family(name) is not None
    }
    allowed_learning = (
        {"task_informed", "model_free"}
        if learner_variant == "both" else {learner_variant}
    )
    if not selected_learning.issubset(allowed_learning):
        raise ValueError(
            "models and learner_variant disagree: selected learner variants "
            f"are {sorted(selected_learning)}, but learner_variant is "
            f"{learner_variant!r}"
        )
    grid_shape = rewlearn._square_grid_size(grid_shape)
    min_bout_age_sec = float(min_bout_age_sec)
    if not np.isfinite(min_bout_age_sec) or min_bout_age_sec < 0:
        raise ValueError("min_bout_age_sec must be finite and nonnegative")

    def optimizer_name(value, label):
        value = str(value).strip().lower().replace("_", "-")
        aliases = {
            "grid": "shared-grid", "shared-grid": "shared-grid",
            "joint": "joint", "profile": "joint", "l-bfgs-b": "joint",
            "block": "block-coordinate", "coordinate": "block-coordinate",
            "block-coordinate": "block-coordinate",
            "fully-joint": "fully-joint", "differentiable": "fully-joint",
            "jax-joint": "fully-joint",
        }
        if value not in aliases:
            raise ValueError(
                f"{label} must be shared-grid, joint, block-coordinate, or "
                "fully-joint"
            )
        return aliases[value]

    alpha_optimizer = optimizer_name(alpha_optimizer, "alpha_optimizer")
    kalman_optimizer = optimizer_name(kalman_optimizer, "kalman_optimizer")
    rate_optimizer = optimizer_name(rate_optimizer, "rate_optimizer")
    if rate_optimizer not in {"fully-joint", "block-coordinate"}:
        raise ValueError(
            "rate_optimizer must be 'fully-joint' or 'block-coordinate'"
        )
    positive_bounds = tuple(map(float, positive_learning_rate_bounds))
    negative_bounds = tuple(map(float, negative_learning_rate_bounds))
    kalman_internal_sd_bounds = tuple(map(
        float, kalman_internal_observation_sd_deg_bounds
    ))
    kalman_process_bounds = tuple(map(
        float, kalman_process_sd_deg_sqrt_sec_bounds
    ))
    rw_start = (
        float(initial_positive_learning_rate),
        float(initial_negative_learning_rate),
    )
    kalman_start = (
        float(initial_kalman_internal_observation_sd_deg),
        float(initial_kalman_process_sd_deg_sqrt_sec),
    )
    rate_starts = {
        "reward_rate_model_free": (
            float(initial_rate_grid_prior_fraction),
            float(initial_rate_grid_prior_exposure_sec),
        ),
        "reward_rate_single_center": (
            float(initial_rate_center_peak_fraction),
            float(initial_rate_center_forgetting_per_s),
        ),
    }
    rate_bounds = {
        "reward_rate_model_free": (
            tuple(map(float, rate_grid_prior_fraction_bounds)),
            tuple(map(float, rate_grid_prior_exposure_bounds)),
        ),
        "reward_rate_single_center": (
            tuple(map(float, rate_center_peak_fraction_bounds)),
            tuple(map(float, rate_center_forgetting_bounds)),
        ),
    }
    for label, bounds in (
        ("positive learning rate", positive_bounds),
        ("negative learning rate", negative_bounds),
    ):
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] > 1 or bounds[0] >= bounds[1]:
            raise ValueError(f"{label} bounds must increase within [0, 1]")
    if not np.isfinite(refractory_period_sec) or refractory_period_sec <= 0:
        raise ValueError(
            "refractory_period_sec must be positive for reward-rate learners"
        )
    for name in RATE_MODELS:
        bounds = rate_bounds[name][0]
        if (
            len(bounds) != 2 or bounds[0] < 0 or bounds[1] > 1
            or bounds[0] >= bounds[1]
        ):
            raise ValueError(
                f"{name} rate-fraction bounds must increase within [0, 1]"
            )
    for label, bounds in (
        ("Kalman extra internal observation SD", kalman_internal_sd_bounds),
        ("Kalman process noise", kalman_process_bounds),
    ):
        if len(bounds) != 2 or bounds[0] <= 0 or bounds[0] >= bounds[1]:
            raise ValueError(f"{label} bounds must be positive and increasing")

    def parse_reference_bounds(value, label, default):
        if isinstance(value, str):
            if value.strip().lower().replace("-", "_") != "optimal_learner":
                raise ValueError(
                    f"{label}_bounds must be numeric or 'optimal_learner'"
                )
            return True, tuple(map(float, default))
        bounds = tuple(map(float, value))
        if len(bounds) != 2 or bounds[0] > bounds[1]:
            raise ValueError(f"{label}_bounds must be increasing")
        return False, bounds

    # The symmetric log-hazard has no separately identifiable switching-cost
    # or soft-threshold parameter.
    cost_from_ideal = False
    numeric_cost_bounds = (0.0, 0.0)
    gamma_from_ideal, numeric_gamma_bounds = parse_reference_bounds(
        gamma_bounds, "gamma", (0.0, 5.0)
    )
    if not fit_reference_model and gamma_from_ideal:
        raise ValueError(
            "fit_reference_model=False requires numeric gamma_bounds; "
            "optimal-learner bounds require fitting the ideal "
            "reference model in every fold"
        )
    preprocess_n_jobs = int(preprocess_n_jobs)
    candidate_n_jobs = int(candidate_n_jobs)
    candidate_cache_max_entries = int(candidate_cache_max_entries)
    if preprocess_n_jobs == 0 or candidate_n_jobs == 0 or int(n_jobs) == 0:
        raise ValueError("Parallel worker counts cannot be zero")
    if candidate_cache_max_entries < 0:
        raise ValueError("candidate_cache_max_entries must be nonnegative")
    rw_engine = str(rw_engine).lower()
    if rw_engine not in {"auto", "numba", "numpy"}:
        raise ValueError("rw_engine must be auto, numba, or numpy")
    kalman_engine = str(kalman_engine).lower()
    if kalman_engine not in {"auto", "jax", "numpy"}:
        raise ValueError("kalman_engine must be auto, jax, or numpy")
    if kalman_engine == "jax" and vallearn.jax is None:
        raise ImportError("kalman_engine='jax' requires jax and jaxlib")
    hazard_optimizer_backend = str(hazard_optimizer_backend).lower()
    if hazard_optimizer_backend not in {"auto", "jax", "numpy"}:
        raise ValueError(
            "hazard_optimizer_backend must be auto, jax, or numpy"
        )
    if hazard_optimizer_backend == "jax" and jax is None:
        raise ImportError(
            "hazard_optimizer_backend='jax' requires jax and jaxlib"
        )
    fully_joint_maxiter = int(fully_joint_maxiter)
    fully_joint_n_starts = int(fully_joint_n_starts)
    if fully_joint_maxiter < 1:
        raise ValueError("fully_joint_maxiter must be positive")
    if fully_joint_n_starts < 1:
        raise ValueError("fully_joint_n_starts must be positive")
    if any(name in model_order for name in RATE_MODELS) and jax is None:
        raise ImportError("Reward-rate learners require jax and jaxlib")
    if (
        (any(name in model_order for name in RW_MODELS)
         and alpha_optimizer == "fully-joint")
        or (
            any(name in model_order for name in KALMAN_MODELS)
            and kalman_optimizer == "fully-joint"
        )
    ) and jax is None:
        raise ImportError("fully-joint optimization requires jax and jaxlib")

    cache_signature = repr((
        "shared-spatial-prior-reward-rate-fraction-v3",
        model_order, transition_variant, learner_variant,
        grid_shape, None if prior_mean_px is None else tuple(prior_mean_px),
        float(prior_sd_deg), float(threshold_sd_points),
        float(reward_rate_scale), rw_start,
        float(eligibility_time_constant_sec), float(refractory_period_sec),
        repr(initial_reward_probability), kalman_start, rate_starts,
        float(latency_spread_ms), float(max_gap_sec), min_bout_age_sec,
        kalman_engine,
    ))
    fixed_cache = (
        dataset.setdefault("_joint_fixed_value_belief_cache", {})
        if reuse_fixed_beliefs else {}
    )

    def prepare_session(session):
        session_start = time.perf_counter()
        sid = str(session["session_id"])
        cache_key = (sid, cache_signature)
        if cache_key in fixed_cache:
            if not store_fixed_models:
                fixed_cache[cache_key].pop("models", None)
            return (
                cache_key, fixed_cache[cache_key], True,
                time.perf_counter()-session_start,
            )
        ex, steps, events = session["ex"], session["steps"], session["events"]
        base_model_names = tuple(
            name for name in ("no_learning", "ideal_observer")
            if name in model_order
        )
        models = vallearn.build_initial_value_models(
            session, models=base_model_names,
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            threshold_sd_points=threshold_sd_points,
            reward_rate_scale=reward_rate_scale,
        )
        learner_prepared = {}
        for model_name in (name for name in RW_MODELS if name in model_order):
            rw = vallearn.build_rescorla_wagner_belief(
                ex, steps, events, grid_shape=grid_shape,
                prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                learning_rate=rw_start[0], negative_learning_rate=rw_start[1],
                eligibility_time_constant_sec=eligibility_time_constant_sec,
                refractory_period_sec=refractory_period_sec,
                initial_reward_probability=initial_reward_probability,
                store_snapshot_beliefs=False,
                store_belief_diagnostics=False,
                return_prepared=True, engine=rw_engine,
                reward_model=_learning_reward_model(model_name),
            )
            learner_prepared[model_name] = rw.pop("_rw_prepared")
            models[model_name] = rw
        for model_name in (
            name for name in KALMAN_MODELS if name in model_order
        ):
            kalman = vallearn.build_positive_event_kalman_belief(
                ex, steps, events, grid_shape=grid_shape,
                prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                internal_observation_sd_deg=kalman_start[0],
                process_sd_deg_sqrt_sec=kalman_start[1],
                eligibility_time_constant_sec=eligibility_time_constant_sec,
                refractory_period_sec=refractory_period_sec,
                store_belief_diagnostics=False,
                return_prepared=True,
                reward_model=_learning_reward_model(model_name),
            )
            learner_prepared[model_name] = kalman.pop("_kalman_prepared")
            models[model_name] = kalman
        for model_name in (name for name in RATE_MODELS if name in model_order):
            reward_model = _learning_reward_model(model_name)
            placeholder = vallearn.build_rescorla_wagner_belief(
                ex, steps, events, grid_shape=grid_shape,
                prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                learning_rate=rw_start[0], negative_learning_rate=rw_start[1],
                eligibility_time_constant_sec=eligibility_time_constant_sec,
                refractory_period_sec=refractory_period_sec,
                initial_reward_probability=initial_reward_probability,
                store_snapshot_beliefs=False,
                store_belief_diagnostics=False,
                return_prepared=True, engine=rw_engine,
                reward_model=reward_model,
            )
            rate_prepared = placeholder.pop("_rw_prepared")
            learner_prepared[model_name] = rate_prepared
            rate_arrays, rate_initial, _ = vallearn.prepare_rw_jax_arrays(
                rate_prepared
            )
            rate_values = vallearn._reward_rate_value_scan_jax(
                jnp.asarray(rate_starts[model_name], dtype=jnp.float64),
                rate_arrays, rate_initial,
                eligibility_time_constant_sec, refractory_period_sec,
                "model-free" if model_name == "reward_rate_model_free"
                else "single-center",
            )
            rate_values.block_until_ready()
            rate_values = np.asarray(rate_values, dtype=float)
            placeholder_steps = placeholder["steps"].reset_index(drop=True)
            placeholder_steps.loc[:, "belief_value_left"] = rate_values[:, 0]
            placeholder_steps.loc[:, "belief_value_right"] = rate_values[:, 1]
            placeholder_steps.loc[:, "belief_value_delta_left_minus_right"] = (
                rate_values[:, 2]
            )
            placeholder["steps"] = placeholder_steps
            placeholder["name"] = model_name
            models[model_name] = placeholder
        frames, alignments = {}, {}
        for name, model in models.items():
            frame, left_alignment, right_alignment = _joint_transition_frame(
                model, latency_spread_ms=latency_spread_ms,
                max_gap_sec=max_gap_sec,
                min_bout_age_sec=min_bout_age_sec,
            )
            frame.insert(0, "session_id", sid)
            frame.insert(1, "date", str(session["date"]))
            frame.insert(2, "block", int(session["session"]))
            full_keys = pd.MultiIndex.from_frame(
                model["steps"][["trial", "step"]]
            )
            retained = pd.MultiIndex.from_frame(frame[["trial", "step"]])
            frame["_source_row"] = full_keys.get_indexer(retained)
            frames[name] = frame
            alignments[name] = (left_alignment, right_alignment)
        result = {
            "frames": frames, "alignments": alignments,
            "learner_prepared": learner_prepared,
        }
        if store_fixed_models:
            result["models"] = models
        return cache_key, result, False, time.perf_counter()-session_start

    prepared_sessions = [None]*len(sessions)
    preprocessing_rows = []
    preprocessing_start = time.perf_counter()
    print(f"Preparing joint fixed beliefs: 0/{len(sessions)}", end="", flush=True)
    if preprocess_n_jobs == 1:
        for index, session in enumerate(sessions):
            key, result, reused, elapsed = prepare_session(session)
            fixed_cache[key] = result
            prepared_sessions[index] = result
            preprocessing_rows.append({
                "session_id": str(session["session_id"]),
                "reused_cache": bool(reused),
                "seconds": float(elapsed),
            })
            print(
                f"\rPreparing joint fixed beliefs: {index+1}/{len(sessions)} "
                f"({'cached' if reused else 'built'})", end="", flush=True,
            )
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        workers = preprocess_n_jobs if preprocess_n_jobs > 0 else None
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(prepare_session, session): index
                for index, session in enumerate(sessions)
            }
            completed = 0
            for future in as_completed(futures):
                index = futures[future]
                key, result, reused, elapsed = future.result()
                fixed_cache[key] = result
                prepared_sessions[index] = result
                preprocessing_rows.append({
                    "session_id": str(sessions[index]["session_id"]),
                    "reused_cache": bool(reused),
                    "seconds": float(elapsed),
                })
                completed += 1
                print(
                    f"\rPreparing joint fixed beliefs: {completed}/{len(sessions)} "
                    f"({'cached' if reused else 'built'})", end="", flush=True,
                )
    print()
    preprocessing_seconds = time.perf_counter()-preprocessing_start
    preprocessing_rss_gib = _process_rss_gib()

    frames = {
        name: pd.concat(
            [prepared["frames"][name] for prepared in prepared_sessions],
            ignore_index=True,
        ) for name in model_order
    }
    key_columns = ["session_id", "trial", "step", "step_onset_abs"]
    reference_keys = pd.MultiIndex.from_frame(
        frames["ideal_observer"][key_columns]
    )
    for name in model_order:
        if not pd.MultiIndex.from_frame(frames[name][key_columns]).equals(reference_keys):
            raise RuntimeError(f"{name} joint transition rows do not align")
    session_slices = []
    row_start = 0
    for prepared in prepared_sessions:
        row_stop = row_start+len(prepared["frames"]["ideal_observer"])
        session_slices.append(slice(row_start, row_stop))
        row_start = row_stop
    all_session_indices = tuple(range(len(sessions)))

    learning_models = tuple(
        name for name in model_order if _learning_model_family(name) is not None
    )
    candidate_cache = {name: OrderedDict() for name in learning_models}
    candidate_timing = {
        name: {"seconds": 0.0, "builds": 0} for name in learning_models
    }
    candidate_timing_lock = threading.Lock()

    def jax_alignment(alignment, retained_rows):
        return {
            "n_rows": int(alignment["n_rows"]),
            "destination_rows": jnp.asarray(
                alignment["destination_rows"], dtype=jnp.int64
            ),
            "source_rows": jnp.asarray(
                alignment["source_rows"], dtype=jnp.int64
            ),
            "weights": jnp.asarray(alignment["weights"], dtype=jnp.float64),
            "retained_rows": jnp.asarray(retained_rows, dtype=jnp.int64),
        }

    differentiable_contexts = {}
    if alpha_optimizer == "fully-joint":
        differentiable_contexts.update({
            name: [] for name in RW_MODELS if name in model_order
        })
    if kalman_optimizer == "fully-joint":
        differentiable_contexts.update({
            name: [] for name in KALMAN_MODELS if name in model_order
        })
    if rate_optimizer == "fully-joint":
        differentiable_contexts.update({
            name: [] for name in RATE_MODELS if name in model_order
        })
    for prepared in prepared_sessions:
        for name in tuple(differentiable_contexts):
            left_alignment, right_alignment = prepared["alignments"][name]
            retained_rows = prepared["frames"][name][
                "_source_row"
            ].to_numpy(dtype=int)
            context = {
                "left_alignment": jax_alignment(
                    left_alignment, retained_rows
                ),
                "right_alignment": jax_alignment(
                    right_alignment, retained_rows
                ),
            }
            learner_prepared = prepared["learner_prepared"][name]
            family = _learning_model_family(name)
            if family in {"rw", "rate"}:
                arrays, initial_shape, maximum_shape = (
                    vallearn.prepare_rw_jax_arrays(learner_prepared)
                )
                context.update({
                    "arrays": arrays, "initial_shape": initial_shape,
                    "maximum_shape": maximum_shape,
                })
            else:
                arrays, prior_mean, prior_covariance = (
                    vallearn.prepare_positive_event_kalman_jax_arrays(
                        learner_prepared
                    )
                )
                context.update({
                    "arrays": arrays, "prior_mean": prior_mean,
                    "prior_covariance": prior_covariance,
                    "px_per_degree": jnp.asarray(
                        learner_prepared["px_per_degree"],
                        dtype=jnp.float64,
                    ),
                })
            differentiable_contexts[name].append(context)

    def apply_jax_alignment(values, alignment):
        aligned = jnp.zeros(alignment["n_rows"], dtype=jnp.float64)
        aligned = aligned.at[alignment["destination_rows"]].add(
            alignment["weights"]*values[alignment["source_rows"]]
        )
        return aligned[alignment["retained_rows"]]

    def differentiable_context_values(name, learner_parameters, context):
        """Evaluate and latency-align one session's differentiable learner."""
        family = _learning_model_family(name)
        if family == "rw":
            raw = vallearn._rw_value_scan_jax(
                learner_parameters, context["arrays"],
                context["initial_shape"], context["maximum_shape"],
                eligibility_time_constant_sec, refractory_period_sec,
            )
        elif family == "kalman":
            px_per_degree = context["px_per_degree"]
            transformed = jnp.asarray((
                (learner_parameters[0]*px_per_degree)**2,
                (learner_parameters[1]*px_per_degree)**2,
            ))
            raw = vallearn._positive_event_kalman_scan_jax(
                transformed, context["arrays"], context["prior_mean"],
                context["prior_covariance"],
            )
        else:
            raw = vallearn._reward_rate_value_scan_jax(
                learner_parameters, context["arrays"],
                context["initial_shape"],
                eligibility_time_constant_sec, refractory_period_sec,
                "model-free" if name == "reward_rate_model_free"
                else "single-center",
            )
        return (
            apply_jax_alignment(raw[:, 0], context["left_alignment"]),
            apply_jax_alignment(raw[:, 1], context["right_alignment"]),
        )

    def make_fold_fully_joint_value_and_grad(name, active_session_rows):
        """Compile a fold objective containing training-session scans only.

        ``active_session_rows`` contains one ``(session index, local rows)``
        pair per session with training data.  Held-out sessions are omitted
        from the JAX graph entirely; for trial/date CV, only the training rows
        from each retained session enter the transition likelihood.
        """
        active_session_rows = tuple(
            (int(index), jnp.asarray(local_rows, dtype=jnp.int64))
            for index, local_rows in active_session_rows
        )

        def objective(combined, arrays, fit_weight, value_mean,
                      value_sd, tau, penalty):
            learner_parameters = combined[:2]
            theta = combined[2:]
            left_values, right_values = [], []
            for index, local_rows in active_session_rows:
                left, right = differentiable_context_values(
                    name, learner_parameters,
                    differentiable_contexts[name][index],
                )
                left_values.append(left[local_rows])
                right_values.append(right[local_rows])
            left = jnp.concatenate(left_values)
            right = jnp.concatenate(right_values)
            current_arrays = dict(arrays)
            current_arrays["value_left_z"] = (
                left-value_mean
            )/value_sd
            current_arrays["value_right_z"] = (
                right-value_mean
            )/value_sd
            return _joint_objective_jax(
                theta, current_arrays, fit_weight, tau, penalty, likelihood
            )
        return jax.jit(jax.value_and_grad(objective))

    def align_candidate_values(prepared, name, left_values, right_values):
        left_alignment, right_alignment = prepared["alignments"][name]
        retained = prepared["frames"][name]["_source_row"].to_numpy(
            dtype=int
        )
        left = vallearn._apply_latency_value_alignment(
            np.asarray(left_values, dtype=float), left_alignment
        )[retained]
        right = vallearn._apply_latency_value_alignment(
            np.asarray(right_values, dtype=float), right_alignment
        )[retained]
        return left, right

    def build_candidate_session(index, name, pair):
        prepared = prepared_sessions[index]
        family = _learning_model_family(name)
        learner_prepared = prepared["learner_prepared"][name]
        if family == "rw":
            values = vallearn.rescorla_wagner_value_arrays(
                learner_prepared, pair[0], pair[1],
                eligibility_time_constant_sec, refractory_period_sec,
                engine=rw_engine,
            )
            return align_candidate_values(
                prepared, name, values[:, 0], values[:, 1]
            )
        elif family == "kalman":
            values = vallearn.positive_event_kalman_value_batch_jax(
                learner_prepared, [pair]
            )[0]
            return align_candidate_values(
                prepared, name, values[:, 0], values[:, 1]
            )
        else:
            rate_arrays, rate_initial, _ = vallearn.prepare_rw_jax_arrays(
                learner_prepared
            )
            rate_values = vallearn._reward_rate_value_scan_jax(
                jnp.asarray(pair, dtype=jnp.float64), rate_arrays,
                rate_initial, eligibility_time_constant_sec,
                refractory_period_sec,
                "model-free" if name == "reward_rate_model_free"
                else "single-center",
            )
            rate_values.block_until_ready()
            rate_values = np.asarray(rate_values, dtype=float)
            return align_candidate_values(
                prepared, name, rate_values[:, 0], rate_values[:, 1]
            )

    def candidate_values(name, raw_pair, active_session_indices=None):
        pair = tuple(round(float(value), 12) for value in raw_pair)
        active = (
            all_session_indices
            if active_session_indices is None
            else tuple(int(index) for index in active_session_indices)
        )
        cache_key = (pair, active)
        if cache_key in candidate_cache[name]:
            result = candidate_cache[name].pop(cache_key)
            candidate_cache[name][cache_key] = result
            return result
        build_start = time.perf_counter()
        family = _learning_model_family(name)
        start = (
            rw_start if family == "rw" else
            kalman_start if family == "kalman" else rate_starts[name]
        )
        if np.allclose(pair, start):
            left = np.zeros(len(frames[name]), dtype=float)
            right = np.zeros(len(frames[name]), dtype=float)
            source_left = frames[name][
                "latency_aligned_value_left"
            ].to_numpy(float)
            source_right = frames[name][
                "latency_aligned_value_right"
            ].to_numpy(float)
            for index in active:
                rows = session_slices[index]
                left[rows] = source_left[rows]
                right[rows] = source_right[rows]
            result = left, right
        elif candidate_n_jobs == 1:
            parts = [
                build_candidate_session(index, name, pair)
                for index in active
            ]
            left = np.zeros(len(frames[name]), dtype=float)
            right = np.zeros(len(frames[name]), dtype=float)
            for index, part in zip(active, parts):
                rows = session_slices[index]
                left[rows], right[rows] = part
            result = left, right
        else:
            from joblib import Parallel, delayed
            parts = Parallel(n_jobs=candidate_n_jobs, prefer="threads")(
                delayed(build_candidate_session)(index, name, pair)
                for index in active
            )
            left = np.zeros(len(frames[name]), dtype=float)
            right = np.zeros(len(frames[name]), dtype=float)
            for index, part in zip(active, parts):
                rows = session_slices[index]
                left[rows], right[rows] = part
            result = left, right
        if candidate_cache_max_entries:
            candidate_cache[name][cache_key] = result
            while len(candidate_cache[name]) > candidate_cache_max_entries:
                candidate_cache[name].popitem(last=False)
        with candidate_timing_lock:
            candidate_timing[name]["seconds"] += (
                time.perf_counter()-build_start
            )
            candidate_timing[name]["builds"] += 1
        return result

    selected_rw_models = tuple(name for name in RW_MODELS if name in model_order)
    selected_kalman_models = tuple(
        name for name in KALMAN_MODELS if name in model_order
    )
    selected_rate_models = tuple(name for name in RATE_MODELS if name in model_order)
    if selected_rw_models and alpha_optimizer == "shared-grid":
        rw_pairs = [
            (float(a), float(b))
            for a in _grid_axis(positive_bounds, rw_start[0], alpha_grid_size)
            for b in _grid_axis(negative_bounds, rw_start[1], alpha_grid_size)
        ]
        total = len(selected_rw_models)*len(rw_pairs)
        completed = 0
        for model_name in selected_rw_models:
            for pair in rw_pairs:
                candidate_values(model_name, pair)
                completed += 1
                print(
                    f"\rBuilding shared RW candidates: {completed}/{total}",
                    end="", flush=True,
                )
        print()
    else:
        rw_pairs = None
    if selected_kalman_models and kalman_optimizer == "shared-grid":
        kalman_pairs = [
            (float(a), float(b))
            for a in _grid_axis(
                kalman_internal_sd_bounds, kalman_start[0], kalman_grid_size
            )
            for b in _grid_axis(
                kalman_process_bounds, kalman_start[1], kalman_grid_size
            )
        ]
        for model_name in selected_kalman_models:
            if kalman_engine in {"auto", "jax"} and vallearn.jax is not None:
                batch_start = time.perf_counter()
                batched_parts = {
                    tuple(round(float(value), 12) for value in pair): []
                    for pair in kalman_pairs
                }
                for prepared in prepared_sessions:
                    learner_prepared = prepared["learner_prepared"][model_name]
                    value_batch = vallearn.positive_event_kalman_value_batch_jax(
                        learner_prepared, kalman_pairs
                    )
                    for pair_index, pair in enumerate(kalman_pairs):
                        key = tuple(round(float(value), 12) for value in pair)
                        values = value_batch[pair_index]
                        batched_parts[key].append(align_candidate_values(
                            prepared, model_name, values[:, 0], values[:, 1]
                        ))
                for key, parts in batched_parts.items():
                    candidate_cache[model_name][
                        (key, all_session_indices)
                    ] = (
                        np.concatenate([part[0] for part in parts]),
                        np.concatenate([part[1] for part in parts]),
                    )
                with candidate_timing_lock:
                    candidate_timing[model_name]["seconds"] += (
                        time.perf_counter()-batch_start
                    )
                    candidate_timing[model_name]["builds"] += len(kalman_pairs)
        total = len(selected_kalman_models)*len(kalman_pairs)
        completed = 0
        for model_name in selected_kalman_models:
            for pair in kalman_pairs:
                candidate_values(model_name, pair)
                completed += 1
                print(
                    f"\rBuilding shared Kalman candidates: {completed}/{total}",
                    end="", flush=True,
                )
        print()
    else:
        kalman_pairs = None

    base = frames["ideal_observer"]
    group_column = {
        "session": "session_id", "date": "date", "trial": "trial",
    }[cv_unit]
    group_values = base[group_column]
    groups = np.asarray(sorted(group_values.astype(str).unique()))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(groups)
    folds = [part for part in np.array_split(
        groups, min(int(n_folds), len(groups))
    ) if len(part)]
    session_weighting = str(session_weighting).lower().replace("-", "_")
    if session_weighting == "exposure":
        weights = np.ones(len(base), dtype=float)
    elif session_weighting == "equal_session":
        counts = base.groupby("session_id")["session_id"].transform("size").to_numpy(float)
        weights = np.mean(counts)/counts
    else:
        raise ValueError("session_weighting must be equal_session or exposure")

    def fit_fold(fold_number, heldout_groups):
        fold_start = time.perf_counter()
        test = group_values.astype(str).isin(heldout_groups).to_numpy()
        train = ~test
        fold_static = _prepare_fold_static_arrays(
            frames["ideal_observer"], frames["ideal_observer"], train
        )

        def frame_values(name):
            return (
                frames[name]["latency_aligned_value_left"].to_numpy(float),
                frames[name]["latency_aligned_value_right"].to_numpy(float),
            )

        def arrays_for_values(values):
            return _fold_arrays_with_values(
                fold_static, values[0], values[1]
            )

        training_session_indices = tuple(
            index for index, rows in enumerate(session_slices)
            if np.any(train[rows])
        )
        training_session_rows = tuple(
            (index, np.flatnonzero(train[rows]).astype(np.int64))
            for index, rows in enumerate(session_slices)
            if np.any(train[rows])
        )
        if sum(len(rows) for _, rows in training_session_rows) != int(
            np.sum(train)
        ):
            raise RuntimeError(
                "Fold training rows do not align with session slices"
            )

        def fold_candidate_values(name, pair):
            return candidate_values(name, pair, training_session_indices)

        def finalize_candidate_fit(name, selected, current):
            full_arrays = arrays_for_values(candidate_values(name, selected))
            current["arrays"] = full_arrays
            current["probability"] = _joint_transition_probabilities(
                current["theta"], full_arrays, threshold_smoothness
            )
            return current

        baseline_start = time.perf_counter()
        model_fit_seconds = {}
        model_fit_rss_gib = {}
        fitted = {}
        reference_theta = None
        if fit_reference_model:
            model_start = time.perf_counter()
            ideal = fit_hazard(
                frames["ideal_observer"], frames["ideal_observer"], train,
                threshold_smoothness=threshold_smoothness,
                cost_bounds=numeric_cost_bounds, gamma_bounds=numeric_gamma_bounds,
                l2=l2, maxiter=maxiter, sample_weight=weights,
                optimizer_backend=hazard_optimizer_backend,
                arrays=arrays_for_values(frame_values("ideal_observer")),
            )
            model_fit_seconds["ideal_observer"] = (
                time.perf_counter()-model_start
            )
            model_fit_rss_gib["ideal_observer"] = _process_rss_gib()
            model_cost_bounds = (
                (0.0, 0.0)
                if cost_from_ideal else numeric_cost_bounds
            )
            model_gamma_bounds = (
                (float(ideal["theta"][11]),)*2
                if gamma_from_ideal else numeric_gamma_bounds
            )
            fitted["ideal_observer"] = (
                None, ideal, frames["ideal_observer"]
            )
            reference_theta = np.asarray(ideal["theta"], dtype=float)
        else:
            model_cost_bounds = numeric_cost_bounds
            model_gamma_bounds = numeric_gamma_bounds
        if "no_learning" in model_order:
            model_start = time.perf_counter()
            fitted["no_learning"] = (
                None,
                fit_hazard(
                    frames["no_learning"], frames["ideal_observer"], train,
                    threshold_smoothness=threshold_smoothness,
                    cost_bounds=model_cost_bounds,
                    gamma_bounds=model_gamma_bounds, l2=l2, maxiter=maxiter,
                    sample_weight=weights,
                    optimizer_backend=hazard_optimizer_backend,
                    arrays=arrays_for_values(frame_values("no_learning")),
                ),
                frames["no_learning"],
            )
            model_fit_seconds["no_learning"] = (
                time.perf_counter()-model_start
            )
            model_fit_rss_gib["no_learning"] = _process_rss_gib()
        baseline_seconds = time.perf_counter()-baseline_start
        profile_rows = []

        def fit_fully_joint(name, start, learner_bounds):
            joint_start = time.perf_counter()
            arrays = arrays_for_values(fold_candidate_values(name, start))
            jax_arrays = {
                key: jnp.asarray(arrays[key][train], dtype=jnp.float64)
                for key in (
                    "value_left_z", "value_right_z", "sensory_left",
                    "sensory_right", "gaze_left_z", "gaze_right_z",
                    "ambiguity", "switch_lr_controls",
                    "switch_rl_controls", "duration", "xi",
                )
            }
            fit_weight = jnp.asarray(
                weights[train], dtype=jnp.float64
            )
            theta_bounds = [
                (-12, 5), (0, 5), (0, 5), (0, 5),
                (-12, 5), (0, 5), (0, 5), (0, 5), (0, 5),
                (-12, 5), (0, 5), tuple(map(float, model_gamma_bounds)),
                *[(-5, 5)]*5,
            ]
            if reference_theta is None:
                initial_theta, _ = _initial_joint_hazard_parameters(
                    arrays, train, model_cost_bounds, model_gamma_bounds
                )
            else:
                initial_theta = np.asarray(reference_theta, dtype=float)
            initial_theta = np.asarray([
                np.clip(value, *bound)
                for value, bound in zip(initial_theta, theta_bounds)
            ])
            bounds = [*learner_bounds, *theta_bounds]
            value_and_grad = make_fold_fully_joint_value_and_grad(
                name, training_session_rows
            )
            first_call = True
            compile_seconds = 0.0

            def objective(combined):
                nonlocal first_call, compile_seconds
                call_start = time.perf_counter()
                value, gradient = value_and_grad(
                    jnp.asarray(combined, dtype=jnp.float64), jax_arrays,
                    fit_weight, jnp.asarray(arrays["value_mean"]),
                    jnp.asarray(arrays["value_sd"]),
                    jnp.asarray(0.0 if threshold_smoothness is None else threshold_smoothness),
                    jnp.asarray(l2),
                )
                value.block_until_ready()
                elapsed = time.perf_counter()-call_start
                if first_call:
                    compile_seconds = elapsed
                    first_call = False
                return float(value), np.asarray(gradient, dtype=float)

            learner_starts = _fully_joint_multistarts(
                start, learner_bounds, fully_joint_n_starts
            )
            optimizer_start = time.perf_counter()
            multistart_results = []
            penalized_indices = np.asarray((
                1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16,
            ))
            for start_index, learner_start in enumerate(learner_starts, 1):
                initial = np.concatenate((
                    np.asarray(learner_start, float), initial_theta
                ))
                current_result = minimize(
                    objective, initial, method="L-BFGS-B", bounds=bounds,
                    jac=True, options={
                        "maxiter": fully_joint_maxiter, "ftol": 1e-8,
                    },
                )
                multistart_results.append(current_result)
                theta_at_solution = np.asarray(current_result.x[2:], float)
                unpenalized_nll = float(
                    current_result.fun-l2*np.sum(
                        theta_at_solution[penalized_indices]**2
                    )
                )
                profile_rows.append({
                    "fold": fold_number, "model": name,
                    "parameter_1": float(current_result.x[0]),
                    "parameter_2": float(current_result.x[1]),
                    "training_nll": unpenalized_nll,
                    "penalized_objective": float(current_result.fun),
                    "optimizer_method": "fully-joint-jax-multistart",
                    "block_cycle": 0,
                    "block_coordinate": "all-parameters",
                    "multistart_index": int(start_index),
                    "initial_parameter_1": float(learner_start[0]),
                    "initial_parameter_2": float(learner_start[1]),
                    "optimizer_success": bool(current_result.success),
                    "optimizer_iterations": int(current_result.nit),
                    "gradient_norm": float(np.linalg.norm(
                        current_result.jac
                    )),
                })
            finite_results = [
                (index, current_result)
                for index, current_result in enumerate(multistart_results)
                if np.isfinite(current_result.fun)
            ]
            if not finite_results:
                raise FloatingPointError(
                    f"All fully-joint {name} multistarts returned nonfinite "
                    "objectives"
                )
            selected_start_index, result = min(
                finite_results, key=lambda item: float(item[1].fun)
            )
            optimizer_seconds = time.perf_counter()-optimizer_start
            selected = tuple(float(value) for value in result.x[:2])
            theta = np.asarray(result.x[2:], dtype=float)
            selected_arrays = arrays_for_values(
                candidate_values(name, selected)
            )
            probability = _joint_transition_probabilities(
                theta, selected_arrays, threshold_smoothness
            )
            weighted_xi = (
                selected_arrays["xi"][train]*weights[train, None, None]
            )
            training_nll = _joint_training_loss(
                theta, selected_arrays, weights*np.asarray(train, float), likelihood,
            )
            current = {
                "theta": theta, "probability": probability,
                "training_nll": training_nll,
                "likelihood": likelihood,
                "training_loss_parts": {
                    key: float(value) for key, value in _joint_training_loss(
                        theta, selected_arrays, weights*np.asarray(train, float),
                        likelihood, return_parts=True,
                    ).items()
                },
                "success": bool(result.success),
                "message": str(result.message),
                "n_iterations": int(result.nit),
                "arrays": selected_arrays,
                "timing": {
                    "backend": "jax-fully-joint",
                    "array_preparation_seconds": 0.0,
                    "optimizer_seconds": float(optimizer_seconds),
                    "jax_first_call_seconds": float(compile_seconds),
                    "total_seconds": float(time.perf_counter()-joint_start),
                },
                "learning_optimizer": {
                    "method": "fully-joint-jax-multistart",
                    "success": bool(result.success),
                    "n_evaluations": int(sum(
                        current_result.nfev
                        for current_result in multistart_results
                    )),
                    "block_cycles": 0, "transition_refits": 0,
                    "gradient_norm": float(np.linalg.norm(result.jac)),
                    "penalized_objective": float(result.fun),
                    "n_starts": int(len(multistart_results)),
                    "training_sessions_evaluated": int(
                        len(training_session_rows)
                    ),
                    "heldout_sessions_skipped": int(
                        len(sessions)-len(training_session_rows)
                    ),
                    "training_rows_evaluated": int(np.sum(train)),
                    "selected_start": int(selected_start_index+1),
                    "initial_learner_parameters": tuple(map(
                        float, learner_starts[selected_start_index]
                    )),
                },
            }
            return selected, current, frames[name]

        def profile_model(name, optimizer, start, bounds, shared_pairs,
                          optimizer_maxiter, block_cycles, block_xatol,
                          block_tol, use_log=False):
            if optimizer == "fully-joint":
                return fit_fully_joint(name, start, bounds)
            if optimizer == "block-coordinate":
                # Genuine alternating optimization: optimize the two learner
                # parameters with transition coefficients fixed, then refit
                # the complete transition model once per outer cycle.  The
                # previous implementation refit all transition parameters
                # at every scalar learner proposal, which made a nominally
                # cheap coordinate search hundreds of times more expensive.
                selected = tuple(float(value) for value in start)
                selected_values = fold_candidate_values(name, selected)
                selected_arrays = arrays_for_values(selected_values)
                current = fit_hazard(
                    frames[name], frames["ideal_observer"], train,
                    threshold_smoothness=threshold_smoothness,
                    cost_bounds=model_cost_bounds,
                    gamma_bounds=model_gamma_bounds, l2=l2,
                    maxiter=maxiter, initial_theta=reference_theta,
                    sample_weight=weights,
                    optimizer_backend=hazard_optimizer_backend,
                    arrays=selected_arrays,
                )
                transition_refits = 1
                total_evaluations = 0
                completed_cycles = 0
                optimizer_success = bool(current["success"])
                profile_rows.append({
                    "fold": fold_number, "model": name,
                    "parameter_1": selected[0],
                    "parameter_2": selected[1],
                    "training_nll": current["training_nll"],
                    "optimizer_method": "alternating-block-coordinate",
                    "block_cycle": 0,
                    "block_coordinate": "initial-transition-refit",
                })

                for outer_cycle in range(1, int(block_cycles)+1):
                    fixed_theta = np.asarray(current["theta"], dtype=float)
                    evaluated = {}
                    context = {"cycle": outer_cycle, "coordinate": "initial"}

                    def fixed_theta_objective(raw_pair):
                        actual = (
                            np.exp(raw_pair)
                            if use_log else np.asarray(raw_pair, dtype=float)
                        )
                        pair = tuple(round(float(value), 12) for value in actual)
                        if pair not in evaluated:
                            arrays = arrays_for_values(
                                fold_candidate_values(name, pair)
                            )
                            nll = _joint_training_loss(
                                fixed_theta, arrays, weights*np.asarray(train, float), likelihood,
                            )
                            evaluated[pair] = nll
                            profile_rows.append({
                                "fold": fold_number, "model": name,
                                "parameter_1": pair[0],
                                "parameter_2": pair[1],
                                "training_nll": nll,
                                "optimizer_method": (
                                    "alternating-block-coordinate"
                                ),
                                "block_cycle": outer_cycle,
                                "block_coordinate": context.get(
                                    "coordinate", "fixed-transition"
                                ),
                            })
                        return evaluated[pair]

                    optimizer_start = (
                        np.log(selected)
                        if use_log else np.asarray(selected, dtype=float)
                    )
                    optimizer_bounds = (
                        tuple((np.log(a), np.log(b)) for a, b in bounds)
                        if use_log else bounds
                    )
                    learning_result = vallearn._optimize_profile_learning_rates(
                        fixed_theta_objective, optimizer_start,
                        optimizer_bounds, method="block-coordinate",
                        maxiter=optimizer_maxiter, block_cycles=1,
                        block_xatol=block_xatol, block_tol=block_tol,
                        evaluation_context=context,
                    )
                    selected_values = (
                        np.exp(learning_result.x)
                        if use_log else learning_result.x
                    )
                    next_selected = tuple(
                        round(float(value), 12) for value in selected_values
                    )
                    fixed_theta_objective(learning_result.x)
                    next_arrays = arrays_for_values(
                        fold_candidate_values(name, next_selected)
                    )
                    previous_nll = float(current["training_nll"])
                    current = fit_hazard(
                        frames[name], frames["ideal_observer"], train,
                        threshold_smoothness=threshold_smoothness,
                        cost_bounds=model_cost_bounds,
                        gamma_bounds=model_gamma_bounds, l2=l2,
                        maxiter=maxiter, initial_theta=fixed_theta,
                        sample_weight=weights,
                        optimizer_backend=hazard_optimizer_backend,
                        arrays=next_arrays,
                    )
                    transition_refits += 1
                    total_evaluations += len(evaluated)
                    completed_cycles = outer_cycle
                    optimizer_success = bool(
                        optimizer_success and learning_result.success
                        and current["success"]
                    )
                    movement = float(np.max(np.abs(
                        np.asarray(learning_result.x)-optimizer_start
                    )))
                    improvement = previous_nll-float(current["training_nll"])
                    selected = tuple(float(value) for value in next_selected)
                    selected_arrays = next_arrays
                    if (
                        movement <= float(block_xatol)
                        and abs(improvement) <= float(block_tol)
                    ):
                        break

                current["learning_optimizer"] = {
                    "method": "alternating-block-coordinate",
                    "success": optimizer_success,
                    "n_evaluations": total_evaluations,
                    "block_cycles": completed_cycles,
                    "transition_refits": transition_refits,
                }
                current = finalize_candidate_fit(name, selected, current)
                return selected, current, frames[name]

            evaluated = {}
            context = {"cycle": 0, "coordinate": "initial"}

            def evaluate(raw_pair):
                actual = np.exp(raw_pair) if use_log else np.asarray(raw_pair)
                pair = tuple(round(float(value), 12) for value in actual)
                if pair not in evaluated:
                    arrays = arrays_for_values(fold_candidate_values(name, pair))
                    warm = None
                    if evaluated:
                        nearest = min(
                            evaluated,
                            key=lambda known: np.linalg.norm(
                                np.log(np.maximum(known, 1e-12))
                                -np.log(np.maximum(pair, 1e-12))
                            ),
                        )
                        warm = evaluated[nearest]["theta"]
                    current = fit_hazard(
                        frames[name], frames["ideal_observer"], train,
                        threshold_smoothness=threshold_smoothness,
                        cost_bounds=model_cost_bounds,
                        gamma_bounds=model_gamma_bounds, l2=l2,
                        maxiter=maxiter, initial_theta=warm,
                        sample_weight=weights,
                        optimizer_backend=hazard_optimizer_backend,
                        arrays=arrays,
                    )
                    evaluated[pair] = current
                    profile_rows.append({
                        "fold": fold_number, "model": name,
                        "parameter_1": pair[0], "parameter_2": pair[1],
                        "training_nll": current["training_nll"],
                        "optimizer_method": optimizer,
                        "block_cycle": context.get("cycle", 0),
                        "block_coordinate": context.get("coordinate", "joint"),
                    })
                return evaluated[pair]["training_nll"]

            if optimizer == "shared-grid":
                selected = min(shared_pairs, key=evaluate)
                success, cycles = True, 0
            else:
                initial = np.log(start) if use_log else np.asarray(start)
                optimized_bounds = (
                    tuple((np.log(a), np.log(b)) for a, b in bounds)
                    if use_log else bounds
                )
                result = vallearn._optimize_profile_learning_rates(
                    evaluate, initial, optimized_bounds, method=optimizer,
                    maxiter=optimizer_maxiter, block_cycles=block_cycles,
                    block_xatol=block_xatol, block_tol=block_tol,
                    evaluation_context=context,
                )
                selected_values = np.exp(result.x) if use_log else result.x
                selected = tuple(round(float(value), 12) for value in selected_values)
                evaluate(result.x)
                success = bool(result.success)
                cycles = int(result.get("block_cycles_completed", 0))
            selected = tuple(float(value) for value in selected)
            current = evaluated[tuple(round(value, 12) for value in selected)]
            current["learning_optimizer"] = {
                "method": optimizer, "success": success,
                "n_evaluations": len(evaluated), "block_cycles": cycles,
            }
            current = finalize_candidate_fit(name, selected, current)
            return selected, current, frames[name]

        rw_fit_seconds = 0.0
        for model_name in selected_rw_models:
            rw_fit_start = time.perf_counter()
            fitted[model_name] = profile_model(
                model_name, alpha_optimizer, rw_start,
                (positive_bounds, negative_bounds), rw_pairs,
                alpha_optimizer_maxiter, alpha_block_cycles,
                alpha_block_xatol, alpha_block_tol,
            )
            elapsed = time.perf_counter()-rw_fit_start
            rw_fit_seconds += elapsed
            model_fit_seconds[model_name] = elapsed
            model_fit_rss_gib[model_name] = _process_rss_gib()
        kalman_fit_seconds = 0.0
        for model_name in selected_kalman_models:
            kalman_fit_start = time.perf_counter()
            fitted[model_name] = profile_model(
                model_name, kalman_optimizer, kalman_start,
                (kalman_internal_sd_bounds, kalman_process_bounds), kalman_pairs,
                kalman_optimizer_maxiter, kalman_block_cycles,
                kalman_block_xatol, kalman_block_tol, use_log=True,
            )
            elapsed = time.perf_counter()-kalman_fit_start
            kalman_fit_seconds += elapsed
            model_fit_seconds[model_name] = elapsed
            model_fit_rss_gib[model_name] = _process_rss_gib()
        rate_fit_seconds = 0.0
        for model_name in selected_rate_models:
            rate_fit_start = time.perf_counter()
            fitted[model_name] = profile_model(
                model_name, rate_optimizer, rate_starts[model_name],
                rate_bounds[model_name], None,
                rate_optimizer_maxiter, rate_block_cycles,
                rate_block_xatol, rate_block_tol,
                use_log=False,
            )
            elapsed = time.perf_counter()-rate_fit_start
            rate_fit_seconds += elapsed
            model_fit_seconds[model_name] = elapsed
            model_fit_rss_gib[model_name] = _process_rss_gib()

        prediction_parts, parameter_rows = [], []
        selected_rows = np.flatnonzero(test)
        for name in output_model_order:
            pair, current_fit, frame = fitted[name]
            probability = current_fit["probability"]
            xi = current_fit["arrays"]["xi"]
            selected_frame = frame.iloc[selected_rows]
            selected_xi = xi[selected_rows]
            selected_probability = probability[selected_rows]
            origin_mass = np.sum(selected_xi, axis=2)
            part = pd.DataFrame({
                "model": name,
                "fold": fold_number,
                "learner_variant": (
                    _learning_reward_model(name)
                    if _learning_model_family(name) is not None
                    else "reference"
                ),
                "session_id": selected_frame["session_id"].to_numpy(),
                "date": selected_frame["date"].to_numpy(),
                "block": selected_frame["block"].to_numpy(),
                "trial": selected_frame["trial"].to_numpy(),
                "step": selected_frame["step"].to_numpy(),
                "step_onset_abs": selected_frame["step_onset_abs"].to_numpy(),
                "duration_sec": selected_frame["duration_sec"].to_numpy(),
                "weight": weights[selected_rows],
                "value_left_z": current_fit["arrays"]["value_left_z"][selected_rows],
                "value_right_z": current_fit["arrays"]["value_right_z"][selected_rows],
                "bout_age_left_sec": selected_frame["previous_bout_age_left_sec"].to_numpy(),
                "bout_age_right_sec": selected_frame["previous_bout_age_right_sec"].to_numpy(),
                "reward_distance_left_deg": selected_frame["latency_aligned_reward_distance_left_deg"].to_numpy(),
                "reward_distance_right_deg": selected_frame["latency_aligned_reward_distance_right_deg"].to_numpy(),
                "gaze_distance_left_deg": selected_frame["latency_aligned_gaze_distance_left_deg"].to_numpy(),
                "gaze_distance_right_deg": selected_frame["latency_aligned_gaze_distance_right_deg"].to_numpy(),
                "target_visibility": selected_frame["target_visibility"].to_numpy(),
            })
            for flat_index, column in enumerate(XI_COLUMNS):
                origin, destination = divmod(flat_index, 3)
                suffix = column[7:]
                part[f"observed_{suffix}"] = selected_xi[:, origin, destination]
                part[f"conditional_{suffix}"] = selected_probability[
                    :, origin, destination
                ]
                part[f"predicted_{suffix}"] = (
                    origin_mass[:, origin]
                    * selected_probability[:, origin, destination]
                )
            prediction_parts.append(part)
            theta = current_fit["theta"]
            diagnostics = current_fit.get("learning_optimizer", {})
            parameter = {
                "model": name, "fold": fold_number,
                "heldout_groups": ", ".join(map(str, heldout_groups)),
                "training_nll": current_fit["training_nll"],
                "likelihood": likelihood,
                "training_survival_nll": current_fit["training_loss_parts"]["survival_loss"],
                "training_event_nll": current_fit["training_loss_parts"]["event_loss"],
                "optimizer_success": current_fit["success"],
                "optimizer_message": current_fit["message"],
                "optimizer_iterations": current_fit["n_iterations"],
                "hazard_optimizer_backend": current_fit["timing"]["backend"],
                "hazard_optimizer_seconds": current_fit["timing"][
                    "optimizer_seconds"
                ],
                "hazard_jax_first_call_seconds": current_fit["timing"][
                    "jax_first_call_seconds"
                ],
                "model_fit_seconds": float(model_fit_seconds[name]),
                "process_rss_gib_after_model": float(
                    model_fit_rss_gib[name]
                ),
                "learning_optimizer_method": diagnostics.get("method", np.nan),
                "learning_optimizer_success": diagnostics.get("success", np.nan),
                "learning_optimizer_n_evaluations": diagnostics.get("n_evaluations", 0),
                "learning_optimizer_block_cycles": diagnostics.get("block_cycles", 0),
                "learning_optimizer_transition_refits": diagnostics.get(
                    "transition_refits", 0
                ),
                "fully_joint_gradient_norm": diagnostics.get(
                    "gradient_norm", np.nan
                ),
                "fully_joint_penalized_objective": diagnostics.get(
                    "penalized_objective", np.nan
                ),
                "fully_joint_n_starts": diagnostics.get("n_starts", 0),
                "fully_joint_training_sessions_evaluated": diagnostics.get(
                    "training_sessions_evaluated", np.nan
                ),
                "fully_joint_heldout_sessions_skipped": diagnostics.get(
                    "heldout_sessions_skipped", np.nan
                ),
                "fully_joint_training_rows_evaluated": diagnostics.get(
                    "training_rows_evaluated", np.nan
                ),
                "fully_joint_selected_start": diagnostics.get(
                    "selected_start", np.nan
                ),
                "fully_joint_initial_parameter_1": (
                    diagnostics.get("initial_learner_parameters", (np.nan, np.nan))[0]
                ),
                "fully_joint_initial_parameter_2": (
                    diagnostics.get("initial_learner_parameters", (np.nan, np.nan))[1]
                ),
                "learner_variant": (
                    _learning_reward_model(name)
                    if _learning_model_family(name) is not None else "reference"
                ),
                "rw_positive_learning_rate": pair[0] if name in RW_MODELS else np.nan,
                "rw_negative_learning_rate": pair[1] if name in RW_MODELS else np.nan,
                "kalman_internal_observation_sd_deg": pair[0] if name in KALMAN_MODELS else np.nan,
                "kalman_process_sd_deg_sqrt_sec": pair[1] if name in KALMAN_MODELS else np.nan,
                "rate_parameter_1": pair[0] if name in RATE_MODELS else np.nan,
                "rate_parameter_2": pair[1] if name in RATE_MODELS else np.nan,
                "rate_fraction_of_max": (
                    pair[0] if name in RATE_MODELS else np.nan
                ),
                "rate_per_s": (
                    pair[0]/refractory_period_sec
                    if name in RATE_MODELS else np.nan
                ),
                "value_mean": current_fit["arrays"]["value_mean"],
                "value_sd": current_fit["arrays"]["value_sd"],
                "sensory_reference_deg": current_fit["arrays"]["sensory_reference"],
            }
            parameter.update(dict(zip(PARAMETER_NAMES, theta)))
            parameter.update({
                "acquisition_rate_per_s": float(np.exp(theta[0])),
                "loss_rate_per_s": float(np.exp(theta[4])),
                "switch_baseline_rate_per_s": float(np.exp(theta[9])),
            })
            parameter_rows.append(parameter)
        prediction_frame = pd.concat(
            prediction_parts, ignore_index=True, copy=False
        )
        del prediction_parts
        for column in prediction_frame.select_dtypes(include=["float64"]):
            if column != "step_onset_abs":
                prediction_frame[column] = prediction_frame[column].astype(
                    np.float32, copy=False
                )
        for column in ("fold", "block", "trial", "step"):
            prediction_frame[column] = pd.to_numeric(
                prediction_frame[column], downcast="integer"
            )
        prediction_frame["model"] = pd.Categorical(
            prediction_frame["model"], categories=output_model_order
        )
        prediction_frame["learner_variant"] = pd.Categorical(
            prediction_frame["learner_variant"],
            categories=("reference", "task-informed", "model-free"),
        )
        prediction_frame["session_id"] = pd.Categorical(
            prediction_frame["session_id"],
            categories=tuple(str(session["session_id"]) for session in sessions),
        )
        prediction_frame["date"] = pd.Categorical(
            prediction_frame["date"],
            categories=tuple(sorted({str(session["date"]) for session in sessions})),
        )
        return prediction_frame, parameter_rows, profile_rows, {
            "fold": int(fold_number),
            "heldout_groups": ", ".join(map(str, heldout_groups)),
            "baseline_models_seconds": float(baseline_seconds),
            "rw_profile_seconds": float(rw_fit_seconds),
            "kalman_profile_seconds": float(kalman_fit_seconds),
            "rate_profile_seconds": float(rate_fit_seconds),
            **{
                f"{name}_seconds": float(model_fit_seconds[name])
                for name in output_model_order
            },
            "total_seconds": float(time.perf_counter()-fold_start),
            "process_rss_gib": _process_rss_gib(),
        }

    jobs = list(enumerate(folds, 1))
    checkpoint_signature = None
    checkpoint_directory = None
    if fold_checkpoint_dir is not None:
        from pathlib import Path
        import joblib
        checkpoint_directory = Path(fold_checkpoint_dir).expanduser().resolve()
        if likelihood != "discrete" and checkpoint_directory.name != f"likelihood_{likelihood}":
            checkpoint_directory = checkpoint_directory / f"likelihood_{likelihood}"
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        uses_fully_joint = any(
            optimizer == "fully-joint" for optimizer in (
                alpha_optimizer, kalman_optimizer, rate_optimizer,
            )
        )
        checkpoint_engine_version = (
            "joint-value-learning-fold-checkpoint-v3-fold-jax-training-only"
            if uses_fully_joint else
            "joint-value-learning-fold-checkpoint-v2-array-engine"
        )
        fully_joint_checkpoint_config = (
            (int(fully_joint_maxiter), int(fully_joint_n_starts))
            if uses_fully_joint else ()
        )
        checkpoint_signature = joblib.hash((
            checkpoint_engine_version,
            cache_signature, model_order, fit_reference_model,
            transition_variant, learner_variant,
            cv_unit, tuple(tuple(map(str, fold)) for fold in folds),
            session_weighting, positive_bounds, negative_bounds,
            kalman_internal_sd_bounds, kalman_process_bounds,
            rate_starts, rate_bounds, alpha_optimizer, alpha_block_cycles,
            alpha_optimizer_maxiter, kalman_optimizer,
            kalman_block_cycles, kalman_optimizer_maxiter, rate_optimizer,
            rate_block_cycles, rate_optimizer_maxiter, cost_bounds,
            gamma_bounds, float(l2), int(maxiter),
            *fully_joint_checkpoint_config,
            tuple((str(session["session_id"]), len(session["steps"]))
                  for session in sessions),
            *((("likelihood", likelihood),) if likelihood != "discrete" else ()),
        ))

    def run_or_resume_fold(job):
        fold_number, _ = job
        if checkpoint_directory is None:
            return fit_fold(*job)
        import joblib
        path = checkpoint_directory / f"fold_{fold_number:02d}.joblib"
        if bool(resume_fold_checkpoints) and path.exists():
            try:
                payload = joblib.load(path)
                if payload.get("signature") == checkpoint_signature:
                    result = payload["result"]
                    result[3]["loaded_from_checkpoint"] = True
                    print(f"Resumed joint fold {fold_number}/{len(jobs)}")
                    return result
            except Exception as exc:
                print(f"Ignoring unreadable fold checkpoint {path.name}: {exc}")
        result = fit_fold(*job)
        result[3]["loaded_from_checkpoint"] = False
        temporary = path.with_suffix(".tmp")
        joblib.dump(
            {"signature": checkpoint_signature, "result": result},
            temporary, compress=1,
        )
        temporary.replace(path)
        return result

    if int(n_jobs) == 1:
        results = []
        for index, job in enumerate(jobs, 1):
            results.append(run_or_resume_fold(job))
            print(f"Joint across-session folds finished: {index}/{len(jobs)}")
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=int(n_jobs), prefer="threads")(
            delayed(run_or_resume_fold)(job) for job in jobs
        )
        print(f"Joint across-session folds finished: {len(jobs)}/{len(jobs)}")
    predictions = pd.concat(
        [result[0] for result in results], ignore_index=True, copy=False
    )
    parameters = pd.DataFrame([
        row for result in results for row in result[1]
    ])
    profile = pd.DataFrame([
        row for result in results for row in result[2]
    ])
    fold_timing = pd.DataFrame([result[3] for result in results])
    total_seconds = time.perf_counter()-fit_wall_start
    return {
        "schema": "joint-value-learning-multisession-v1",
        "metrics": joint_state_metrics(predictions),
        "fold_parameters": parameters,
        "learning_profile": profile,
        "predictions": predictions,
        "timing": {
            "total_seconds": float(total_seconds),
            "preprocessing_seconds": float(preprocessing_seconds),
            "preprocessing_rss_gib": float(preprocessing_rss_gib),
            "preprocessing_sessions": pd.DataFrame(preprocessing_rows).sort_values(
                "session_id"
            ).reset_index(drop=True),
            "candidate_builds": {
                name: dict(values) for name, values in candidate_timing.items()
            },
            "folds": fold_timing,
        },
        "fixed_models": (
            {
                name: [
                    prepared["models"][name]
                    for prepared in prepared_sessions
                ]
                for name in model_order
            }
            if store_fixed_models else None
        ),
        "config": {
            "models": output_model_order,
            "reference_models": ("ideal_observer",),
            "fit_reference_model": fit_reference_model,
            "transition_variant": transition_variant,
            "likelihood": likelihood,
            "learner_variant": learner_variant,
            "grid_shape": grid_shape, "n_folds": len(folds),
            "seed": int(seed), "cv_unit": cv_unit,
            "session_weighting": session_weighting,
            "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "threshold_sd_points": float(threshold_sd_points),
            "reward_rate_scale": float(reward_rate_scale),
            "eligibility_time_constant_sec": float(
                eligibility_time_constant_sec
            ),
            "refractory_period_sec": float(refractory_period_sec),
            "latency_spread_ms": float(latency_spread_ms),
            "max_gap_sec": float(max_gap_sec),
            "min_bout_age_sec": float(min_bout_age_sec),
            "switch_link": "symmetric_log_hazard",
            "gamma_bounds": gamma_bounds,
            "l2": float(l2), "maxiter": int(maxiter),
            "alpha_optimizer": alpha_optimizer,
            "alpha_optimizer_maxiter": int(alpha_optimizer_maxiter),
            "alpha_block_cycles": int(alpha_block_cycles),
            "alpha_grid_size": int(alpha_grid_size),
            "kalman_optimizer": kalman_optimizer,
            "kalman_optimizer_maxiter": int(kalman_optimizer_maxiter),
            "kalman_block_cycles": int(kalman_block_cycles),
            "kalman_grid_size": int(kalman_grid_size),
            "rate_optimizer": rate_optimizer,
            "rate_optimizer_maxiter": int(rate_optimizer_maxiter),
            "rate_block_cycles": int(rate_block_cycles),
            "rate_block_xatol": float(rate_block_xatol),
            "rate_block_tol": float(rate_block_tol),
            "rate_starts": rate_starts,
            "rate_bounds": rate_bounds,
            "maximum_reward_rate_per_s": 1.0/float(refractory_period_sec),
            "fully_joint_maxiter": int(fully_joint_maxiter),
            "fully_joint_n_starts": int(fully_joint_n_starts),
            "preprocess_n_jobs": preprocess_n_jobs,
            "candidate_n_jobs": candidate_n_jobs,
            "n_jobs": int(n_jobs), "rw_engine": rw_engine,
            "kalman_engine": kalman_engine,
            "hazard_optimizer_backend": hazard_optimizer_backend,
            "jax_version": getattr(jax, "__version__", None),
            "jax_devices": (
                tuple(str(device) for device in jax.devices())
                if jax is not None else ()
            ),
            "reuse_fixed_beliefs": bool(reuse_fixed_beliefs),
            "candidate_cache_max_entries": candidate_cache_max_entries,
            "store_fixed_models": bool(store_fixed_models),
            "optimization_data_backend": "numpy-jax-arrays",
            "candidate_training_sessions_only": True,
            "fully_joint_training_sessions_only": True,
            "fold_checkpoint_dir": (
                str(checkpoint_directory)
                if checkpoint_directory is not None else None
            ),
            "resume_fold_checkpoints": bool(resume_fold_checkpoints),
            "fixed_belief_diagnostics": False,
            "block_coordinate_scope": "learner-transition-alternating",
        },
    }


def append_joint_value_models(base_fit, extension_fit, models=None):
    """Append new models fitted with the same observations and CV folds."""
    expected = "joint-value-learning-multisession-v1"
    if base_fit.get("schema") != expected or extension_fit.get("schema") != expected:
        raise ValueError("Both inputs must be joint value-learning fits")
    if base_fit.get("config", {}).get("likelihood", "discrete") != extension_fit.get(
            "config", {}).get("likelihood", "discrete"):
        raise ValueError("Cannot append fits trained with different likelihood options")
    base_predictions = base_fit["predictions"]
    extension_predictions = extension_fit["predictions"]
    base_models = tuple(map(str, base_predictions["model"].dropna().unique()))
    available = tuple(map(
        str, extension_predictions["model"].dropna().unique()
    ))
    if models is None:
        selected = tuple(name for name in available if name not in base_models)
    else:
        requested = tuple(dict.fromkeys(map(str, models)))
        missing = sorted(set(requested).difference(available))
        if missing:
            raise ValueError(
                "Extension fit does not contain: " + ", ".join(missing)
            )
        selected = tuple(name for name in requested if name not in base_models)
    if not selected:
        raise ValueError("No new models remain to append")

    fold_keys = [
        name for name in ("session_id", "date", "block", "trial", "step")
        if name in base_predictions and name in extension_predictions
    ]
    def fold_map(frame):
        output = frame.loc[:, fold_keys + ["fold"]].copy()
        for name in fold_keys:
            output[name] = output[name].astype(str)
        return output.drop_duplicates().sort_values(fold_keys).reset_index(drop=True)
    if not fold_map(base_predictions).equals(fold_map(extension_predictions)):
        raise ValueError(
            "The extension uses a different observation set or CV fold "
            "assignment; use the same dataset, n_folds, seed, and cv_unit"
        )

    result = dict(base_fit)
    added_predictions = extension_predictions.loc[
        extension_predictions["model"].astype(str).isin(selected)
    ].copy()
    result["predictions"] = pd.concat(
        [base_predictions, added_predictions], ignore_index=True, copy=False
    )
    result["metrics"] = joint_state_metrics(result["predictions"])
    for key in ("fold_parameters", "learning_profile"):
        base_table = base_fit.get(key)
        extension_table = extension_fit.get(key)
        if base_table is None or extension_table is None:
            continue
        if "model" in extension_table:
            extension_table = extension_table.loc[
                extension_table["model"].astype(str).isin(selected)
            ]
        result[key] = pd.concat(
            [base_table, extension_table], ignore_index=True, copy=False
        )
    result["config"] = dict(base_fit.get("config", {}))
    result["config"]["models"] = tuple(base_models) + selected
    result["extensions"] = list(base_fit.get("extensions", [])) + [{
        "models": selected,
        "config": dict(extension_fit.get("config", {})),
        "timing": extension_fit.get("timing"),
    }]
    return result


def joint_across_session_artifact_path(output_root, dataset, *, tag="vl2"):
    """Return the canonical artifact path for an across-session VL2 fit."""
    from pathlib import Path
    animal = str(dataset["animal"]).strip().lower()
    start = str(dataset["date_from"])[:10].replace(".", "-")
    stop = str(dataset["date_to"])[:10].replace(".", "-")
    tag = str(tag).strip().replace(" ", "_")
    return Path(output_root).expanduser().resolve() / (
        f"value_learning_joint_{animal}_{start}_to_{stop}_{tag}.joblib"
    )


def save_joint_across_session_fit(
    fit, dataset, path, *, overwrite=False, compress=3,
):
    """Save a validated across-session joint fit as a compressed joblib."""
    from pathlib import Path
    import joblib
    path = Path(path).expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Artifact already exists: {path}. Set overwrite=True to replace it."
        )
    if fit.get("schema") != "joint-value-learning-multisession-v1":
        raise ValueError("Not an across-session joint value-learning fit")
    artifact = {
        "schema": "joint-value-learning-multisession-artifact-v1",
        "animal": dataset["animal"],
        "date_from": dataset["date_from"],
        "date_to": dataset["date_to"],
        "session_manifest": dataset["summary"].copy(),
        "selection_failures": dataset.get("failures", pd.DataFrame()).copy(),
        "model_result": fit,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=int(compress))
    return path


def load_joint_across_session_fit(path, *, expected_animal=None):
    """Load and minimally validate an across-session VL2 artifact."""
    from pathlib import Path
    import joblib
    path = Path(path).expanduser().resolve()
    artifact = joblib.load(path)
    if artifact.get("schema") != "joint-value-learning-multisession-artifact-v1":
        raise ValueError(f"Unsupported joint VL2 artifact: {path}")
    if (
        expected_animal is not None
        and str(artifact.get("animal", "")).lower()
        != str(expected_animal).lower()
    ):
        raise ValueError("Saved artifact belongs to a different animal")
    artifact["path"] = path
    return artifact


def joint_likelihood_diagnostics(fit):
    """Decompose held-out scoring without refitting, including legacy fit objects.

    Contributions sum to the usual posterior cross-entropy. Expected event
    counts and risk exposure are soft SM3 quantities. Exposure is the included
    risk-set duration after gap/bout masks, not the full physical session length.
    """
    frame = fit["predictions"] if isinstance(fit, dict) else fit
    rows = []
    for (model, fold), group in frame.groupby(["model", "fold"], sort=False):
        xi = group[[f"observed_{column[7:]}" for column in XI_COLUMNS]].to_numpy(float).reshape(-1, 3, 3)
        probability = group[[f"conditional_{column[7:]}" for column in XI_COLUMNS]].to_numpy(float).reshape(-1, 3, 3)
        weight = group["weight"].to_numpy(float) if "weight" in group else np.ones(len(group))
        duration = group["duration_sec"].to_numpy(float)
        loss = -xi*np.log(np.clip(probability, 1e-12, 1))
        mass = float(np.sum(weight[:, None, None]*xi))
        for component, edges in {
            "survival": ((0, 0), (1, 1), (2, 2)),
            "acquisition": ((2, 0), (2, 1)),
            "loss": ((0, 2), (1, 2)),
            "switch": ((0, 1), (1, 0)),
        }.items():
            event_mass = np.sum([xi[:, i, j] for i, j in edges], axis=0)
            contribution = np.sum([loss[:, i, j] for i, j in edges], axis=0)
            origins = sorted({i for i, _ in edges})
            risk_mass = xi[:, origins, :].sum(axis=(1, 2))
            rows.append({
                "model": model, "fold": fold, "component": component,
                "nll_contribution": float(np.sum(weight*contribution)/max(mass, 1e-300)),
                "expected_events": float(event_mass.sum()) if component != "survival" else np.nan,
                "included_exposure_seconds": float(np.sum(risk_mass*duration)),
                "observation_mass": mass,
            })
    return pd.DataFrame(rows)


def joint_state_metrics(predictions):
    rows = []
    families = {
        "acquisition": ((2, 0), (2, 1)),
        "loss": ((0, 2), (1, 2)),
        "switch": ((0, 1), (1, 0)),
    }
    suffix = (("LL", "LR", "LN"), ("RL", "RR", "RN"), ("NL", "NR", "NN"))
    for model, current in predictions.groupby("model", sort=False):
        row_weight = (
            current["weight"].to_numpy(float)
            if "weight" in current else np.ones(len(current), dtype=float)
        )
        observed_all = np.column_stack([
            current[f"observed_xi_{suffix[i][j]}"].to_numpy(float)
            for i in range(3) for j in range(3)
        ])
        conditional_all = np.column_stack([
            current[f"conditional_xi_{suffix[i][j]}"].to_numpy(float)
            for i in range(3) for j in range(3)
        ])
        weighted_observed = observed_all*row_weight[:, None]
        rows.append({
            "model": model, "transition_family": "all",
            "heldout_nll": float(-np.sum(
                weighted_observed*np.log(np.clip(conditional_all, 1e-12, 1))
            )/np.sum(weighted_observed)),
            "posterior_mass": float(np.sum(weighted_observed)),
            "event_mass": float(np.sum(weighted_observed)-np.sum(
                weighted_observed[:, [0, 4, 8]]
            )),
            "predicted_event_mass": float(np.sum([
                np.sum(
                    row_weight
                    *current[f"predicted_xi_{suffix[i][j]}"].to_numpy(float)
                )
                for i in range(3) for j in range(3) if i != j
            ])),
            "n_intervals": len(current),
        })
        for family, cells in families.items():
            observed_event = np.sum(np.column_stack([
                current[f"observed_xi_{suffix[i][j]}"].to_numpy(float)
                for i, j in cells
            ]), axis=1)
            predicted_event = np.sum(np.column_stack([
                current[f"predicted_xi_{suffix[i][j]}"].to_numpy(float)
                for i, j in cells
            ]), axis=1)
            origins = sorted({i for i, _ in cells})
            exposure = np.sum(np.column_stack([
                current[f"observed_xi_{suffix[i][j]}"].to_numpy(float)
                for i in origins for j in range(3)
            ]), axis=1)
            valid = exposure > 0
            observed_probability = np.divide(
                observed_event, exposure,
                out=np.zeros_like(observed_event), where=valid,
            )
            predicted_probability = np.divide(
                predicted_event, exposure,
                out=np.zeros_like(predicted_event), where=valid,
            )
            predicted_probability = np.clip(predicted_probability, 1e-12, 1-1e-12)
            nll = float(-np.sum(row_weight[valid]*exposure[valid]*(
                observed_probability[valid]*np.log(predicted_probability[valid])
                +(1-observed_probability[valid])*np.log(1-predicted_probability[valid])
            ))/np.sum(row_weight[valid]*exposure[valid]))
            rows.append({
                "model": model, "transition_family": family,
                "heldout_nll": nll,
                "posterior_mass": float(np.sum(row_weight*exposure)),
                "event_mass": float(np.sum(row_weight*observed_event)),
                "predicted_event_mass": float(np.sum(row_weight*predicted_event)),
                "n_intervals": len(current),
            })
    return pd.DataFrame(rows)


def _resolve_joint_plot_models(available, models=None):
    """Resolve an optional model selector against models present in a fit."""
    available = tuple(dict.fromkeys(str(name) for name in available))
    available_set = set(available)
    if models is None or (isinstance(models, str) and models.lower() == "all"):
        return tuple(
            name for name in ACROSS_SESSION_MODEL_ORDER if name in available_set
        )
    requested = (models,) if isinstance(models, str) else tuple(models)
    requested = tuple(dict.fromkeys(str(name) for name in requested))
    unknown = tuple(name for name in requested if name not in available_set)
    if unknown:
        raise ValueError(
            "Requested model(s) are absent from this fit: "
            + ", ".join(unknown)
            + ". Available: " + ", ".join(available)
        )
    if not requested:
        raise ValueError("models must select at least one fitted model")
    return requested


def plot_joint_state_fit(fit, *, models=None):
    metrics = fit["metrics"]
    selected_models = _resolve_joint_plot_models(metrics["model"], models)
    metrics = metrics.loc[metrics["model"].isin(selected_models)]
    families = ("all", "acquisition", "loss", "switch")
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
        "rescorla_wagner_model_free": "#56B4A9",
        "positive_event_kalman_model_free": "#E69FC5",
        "reward_rate_model_free": "#CC79A7",
        "reward_rate_single_center": "#F0E442",
    }
    figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for axis, family in zip(axes, families):
        current = metrics.loc[metrics["transition_family"].eq(family)].set_index("model")
        names = [name for name in selected_models if name in current.index]
        axis.bar(
            [name.replace("positive_event_", "") for name in names],
            current.loc[names, "heldout_nll"],
            color=[colors[name] for name in names],
        )
        axis.set(title=family, ylabel="held-out posterior cross-entropy")
        axis.tick_params(axis="x", rotation=28)
        axis.grid(axis="y", alpha=.2)
    return figure, axes


def _weighted_efron_r2(observed, predicted, weight=None, *, null_mean=None):
    """Efron R2 for soft outcomes, with an optional externally defined null."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if weight is None:
        weight = np.ones_like(observed, dtype=float)
    else:
        weight = np.broadcast_to(np.asarray(weight, dtype=float), observed.shape)
    valid = (
        np.isfinite(observed) & np.isfinite(predicted)
        & np.isfinite(weight) & (weight > 0)
    )
    if not np.any(valid):
        return np.nan, np.nan, np.nan
    y = observed[valid]
    p = predicted[valid]
    w = weight[valid]
    if null_mean is None:
        null_mean = np.sum(w*y)/np.sum(w)
    null = np.broadcast_to(np.asarray(null_mean, dtype=float), observed.shape)[valid]
    residual_ss = float(np.sum(w*(y-p)**2))
    null_ss = float(np.sum(w*(y-null)**2))
    r2 = np.nan if null_ss <= 0 else 1.0-residual_ss/null_ss
    return float(r2), residual_ss, null_ss


def joint_interval_r2_table(fit):
    """Held-out interval R2 for all transitions and each event family.

    The all-transition statistic compares the three-way conditional
    destination distribution within each origin state.  It therefore does
    not give the model credit for the observed HMM origin-state mass.  Its
    null is a separate constant destination distribution for each origin.
    Family statistics use the posterior event probability conditional on the
    relevant origin-state mass (N for acquisition; L/R for loss and
    switching), weighted by that posterior exposure.
    """
    predictions = fit["predictions"]
    suffix = (("LL", "LR", "LN"), ("RL", "RR", "RN"), ("NL", "NR", "NN"))
    families = {
        "acquisition": ((2, 0), (2, 1)),
        "loss": ((0, 2), (1, 2)),
        "switch": ((0, 1), (1, 0)),
    }

    def summarize(current, model, scope, session_id=None):
        rows = []
        row_weight = (
            current["weight"].to_numpy(float)
            if "weight" in current else np.ones(len(current), dtype=float)
        )
        observed_all = np.column_stack([
            current[f"observed_xi_{suffix[i][j]}"].to_numpy(float)
            for i in range(3) for j in range(3)
        ])
        conditional_all = np.column_stack([
            current[f"conditional_xi_{suffix[i][j]}"].to_numpy(float)
            for i in range(3) for j in range(3)
        ]).reshape(-1, 3, 3)
        observed_all = observed_all.reshape(-1, 3, 3)
        origin_exposure = np.sum(observed_all, axis=2)
        observed_conditional = np.divide(
            observed_all, origin_exposure[:, :, None],
            out=np.full_like(observed_all, np.nan),
            where=origin_exposure[:, :, None] > 0,
        )
        cell_weight = np.broadcast_to(
            row_weight[:, None, None]*origin_exposure[:, :, None],
            observed_conditional.shape,
        )
        cell_means = np.divide(
            np.nansum(cell_weight*observed_conditional, axis=0),
            np.sum(cell_weight, axis=0),
            out=np.full((3, 3), np.nan),
            where=np.sum(cell_weight, axis=0) > 0,
        )
        r2, residual_ss, null_ss = _weighted_efron_r2(
            observed_conditional, conditional_all, cell_weight,
            null_mean=cell_means[None, :, :],
        )
        rows.append({
            "model": model, "transition_family": "all", "scope": scope,
            "session_id": session_id, "r2": r2,
            "residual_ss": residual_ss, "null_ss": null_ss,
            "posterior_exposure": float(np.sum(row_weight)),
            "n_intervals": int(len(current)),
        })
        for family, cells in families.items():
            observed_event = np.sum(np.column_stack([
                current[f"observed_xi_{suffix[i][j]}"].to_numpy(float)
                for i, j in cells
            ]), axis=1)
            predicted_event = np.sum(np.column_stack([
                current[f"predicted_xi_{suffix[i][j]}"].to_numpy(float)
                for i, j in cells
            ]), axis=1)
            origins = sorted({i for i, _ in cells})
            exposure = np.sum(np.column_stack([
                current[f"observed_xi_{suffix[i][j]}"].to_numpy(float)
                for i in origins for j in range(3)
            ]), axis=1)
            valid = np.isfinite(exposure) & (exposure > 0)
            observed_probability = np.divide(
                observed_event, exposure, out=np.full_like(exposure, np.nan),
                where=valid,
            )
            predicted_probability = np.divide(
                predicted_event, exposure, out=np.full_like(exposure, np.nan),
                where=valid,
            )
            effective_weight = row_weight*exposure
            r2, residual_ss, null_ss = _weighted_efron_r2(
                observed_probability, predicted_probability, effective_weight,
            )
            rows.append({
                "model": model, "transition_family": family, "scope": scope,
                "session_id": session_id, "r2": r2,
                "residual_ss": residual_ss, "null_ss": null_ss,
                "posterior_exposure": float(np.nansum(effective_weight)),
                "n_intervals": int(np.sum(valid)),
            })
        return rows

    rows = []
    for model, current in predictions.groupby("model", sort=False):
        rows.extend(summarize(current, model, "pooled"))
        if "session_id" in current:
            for session_id, session_rows in current.groupby("session_id", sort=False):
                rows.extend(summarize(
                    session_rows, model, "session", str(session_id)
                ))
    return pd.DataFrame(rows)


def joint_trial_count_r2_table(fit):
    """Held-out R2 after aggregating posterior event mass within each trial."""
    predictions = fit["predictions"]
    family_columns = {
        "all": ("LR", "LN", "RL", "RN", "NL", "NR"),
        "acquisition": ("NL", "NR"),
        "loss": ("LN", "RN"),
        "switch": ("LR", "RL"),
    }
    group_columns = [
        column for column in ("model", "fold", "session_id", "date", "block", "trial")
        if column in predictions
    ]
    trial_parts = []
    for family, cells in family_columns.items():
        current = predictions.loc[:, group_columns].copy()
        current["observed_count"] = np.sum(np.column_stack([
            predictions[f"observed_xi_{cell}"].to_numpy(float) for cell in cells
        ]), axis=1)
        current["predicted_count"] = np.sum(np.column_stack([
            predictions[f"predicted_xi_{cell}"].to_numpy(float) for cell in cells
        ]), axis=1)
        current = current.groupby(group_columns, as_index=False, dropna=False)[
            ["observed_count", "predicted_count"]
        ].sum()
        current["transition_family"] = family
        trial_parts.append(current)
    trials = pd.concat(trial_parts, ignore_index=True)

    rows = []
    for (model, family), current in trials.groupby(
        ["model", "transition_family"], sort=False
    ):
        r2, residual_ss, null_ss = _weighted_efron_r2(
            current["observed_count"], current["predicted_count"]
        )
        rows.append({
            "model": model, "transition_family": family, "scope": "pooled",
            "session_id": None, "r2": r2, "residual_ss": residual_ss,
            "null_ss": null_ss, "n_trials": int(len(current)),
        })
        if "session_id" in current:
            for session_id, session_rows in current.groupby("session_id", sort=False):
                r2, residual_ss, null_ss = _weighted_efron_r2(
                    session_rows["observed_count"], session_rows["predicted_count"]
                )
                rows.append({
                    "model": model, "transition_family": family,
                    "scope": "session", "session_id": str(session_id),
                    "r2": r2, "residual_ss": residual_ss,
                    "null_ss": null_ss, "n_trials": int(len(session_rows)),
                })
    return pd.DataFrame(rows), trials


def _plot_joint_r2_summary(metrics, title, ylabel):
    families = ("all", "acquisition", "loss", "switch")
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
        "rescorla_wagner_model_free": "#56B4A9",
        "positive_event_kalman_model_free": "#E69FC5",
        "reward_rate_model_free": "#CC79A7",
        "reward_rate_single_center": "#F0E442",
    }
    figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for axis, family in zip(axes, families):
        current = metrics.loc[metrics["transition_family"].eq(family)]
        pooled = current.loc[current["scope"].eq("pooled")].set_index("model")
        names = [
            name for name in ACROSS_SESSION_MODEL_ORDER
            if name in pooled.index
        ]
        x = np.arange(len(names), dtype=float)
        axis.bar(
            x, pooled.loc[names, "r2"], width=.72,
            color=[colors.get(name, "#777777") for name in names], alpha=.78,
        )
        sessions = current.loc[current["scope"].eq("session")]
        for position, name in zip(x, names):
            values = sessions.loc[sessions["model"].eq(name), "r2"].to_numpy(float)
            values = values[np.isfinite(values)]
            if len(values):
                jitter = np.linspace(-.18, .18, len(values)) if len(values) > 1 else np.zeros(1)
                axis.scatter(
                    position+jitter, values, s=18, color="white",
                    edgecolor="black", linewidth=.55, alpha=.8, zorder=3,
                )
        axis.axhline(0, color="black", linewidth=.8, linestyle="--", alpha=.65)
        axis.set(
            title=family, ylabel=ylabel,
            xticks=x,
            xticklabels=[name.replace("positive_event_", "") for name in names],
        )
        axis.tick_params(axis="x", rotation=28)
        axis.grid(axis="y", alpha=.2)
    figure.suptitle(title)
    return figure, axes


def plot_joint_interval_r2(fit, *, models=None):
    """Plot pooled held-out interval R2; dots show individual sessions."""
    selected_models = _resolve_joint_plot_models(
        fit["predictions"]["model"], models
    )
    subset = dict(fit)
    subset["predictions"] = fit["predictions"].loc[
        fit["predictions"]["model"].isin(selected_models)
    ]
    metrics = joint_interval_r2_table(subset)
    figure, axes = _plot_joint_r2_summary(
        metrics, "Held-out interval-level R²", "held-out Efron R²"
    )
    return figure, axes, metrics


def plot_joint_trial_count_r2(fit, *, models=None):
    """Plot held-out trial event-count R2; dots show individual sessions."""
    selected_models = _resolve_joint_plot_models(
        fit["predictions"]["model"], models
    )
    subset = dict(fit)
    subset["predictions"] = fit["predictions"].loc[
        fit["predictions"]["model"].isin(selected_models)
    ]
    metrics, trials = joint_trial_count_r2_table(subset)
    figure, axes = _plot_joint_r2_summary(
        metrics, "Held-out trial-level event-count R²",
        "held-out trial-count R²",
    )
    return figure, axes, metrics, trials


def plot_joint_value_parameters(fit, *, models=None):
    """Plot all joint-transition and learner parameters in grouped panels.

    Baseline log-rates are shown after exponentiation, so every displayed
    baseline has its interpretable rate scale.
    Colored points are outer-fold estimates; black points and bars are the
    across-fold mean and SD.
    """
    parameters = fit["fold_parameters"]
    groups = {
        "Acquisition: N → target": (
            ("acquisition_rate_per_s", "baseline acquisition rate", "s$^{-1}$", True, None),
            ("beta_acquisition_value", "target value", "log-hazard coefficient", False, None),
            ("gamma_acquisition_sensory", "sensory uncertainty", "log-hazard coefficient", False, None),
            ("beta_acquisition_ambiguity", "target ambiguity", "log-hazard coefficient", False, None),
        ),
        "Loss: tracked target → N": (
            ("loss_rate_per_s", "baseline loss rate", "s$^{-1}$", True, None),
            ("beta_loss_value", "value retention", "positive retention coefficient", False, None),
            ("gamma_loss_sensory", "sensory uncertainty", "log-hazard coefficient", False, None),
            ("beta_loss_gaze_error", "gaze error", "log-hazard coefficient", False, None),
            ("beta_loss_ambiguity", "target ambiguity", "log-hazard coefficient", False, None),
        ),
        "Switching: tracked target → alternative": (
            ("switch_baseline_rate_per_s", "baseline switch rate", "s$^{-1}$", True, None),
            ("beta_switch_value", "directional target value", "log-hazard coefficient", False, None),
            ("switch_sensory_gamma", "sensory attenuation", "attenuation coefficient", False, None),
            ("beta_switch_gaze_error", "gaze error to tracked", "log-hazard coefficient", False, None),
            ("beta_switch_gaze_to_other", "gaze distance to alternative", "log-hazard coefficient", False, None),
            ("beta_switch_target_separation", "target separation", "log-hazard coefficient", False, None),
            ("beta_switch_target_ambiguity", "target ambiguity", "log-hazard coefficient", False, None),
            ("beta_switch_trial_time", "within-trial time", "log-hazard coefficient", False, None),
        ),
        "Learning-rule parameters": (
            ("rw_positive_learning_rate", "RW positive learning rate", "learning rate", False, RW_MODELS),
            ("rw_negative_learning_rate", "RW negative learning rate", "learning rate", False, RW_MODELS),
            ("kalman_internal_observation_sd_deg",
             "Kalman extra internal observation SD", "deg", True,
             KALMAN_MODELS),
            ("kalman_process_sd_deg_sqrt_sec", "Kalman process noise", "deg / $\\sqrt{s}$", True, KALMAN_MODELS),
        ),
    }
    rate_parameter_specs = (
            ("rate_fraction_of_max", "model-free prior peak-rate fraction",
             "fraction of maximum rate", False,
             ("reward_rate_model_free",)),
            ("rate_parameter_2", "model-free prior pseudo-exposure",
             "pseudo-exposure (s)", True,
             ("reward_rate_model_free",)),
            ("rate_fraction_of_max", "single-center peak rate fraction",
             "fraction of maximum rate", False,
             ("reward_rate_single_center",)),
            ("rate_parameter_2", "single-center forgetting rate",
             "s$^{-1}$", False,
             ("reward_rate_single_center",)),
    )
    if set(parameters["model"].astype(str)).intersection(RATE_MODELS):
        groups["Reward-rate learner parameters"] = rate_parameter_specs
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
        "rescorla_wagner_model_free": "#56B4A9",
        "positive_event_kalman_model_free": "#E69FC5",
        "reward_rate_model_free": "#CC79A7",
        "reward_rate_single_center": "#F0E442",
    }

    def plain_number(value, _position=None):
        """Readable fixed-point ticks without scientific notation/offsets."""
        if not np.isfinite(value):
            return ""
        if value == 0:
            return "0"
        magnitude = abs(float(value))
        if magnitude >= 1000:
            return f"{value:,.0f}"
        decimals = int(np.clip(np.ceil(-np.log10(magnitude))+2, 0, 12))
        return f"{value:.{decimals}f}".rstrip("0").rstrip(".")

    selected_models = _resolve_joint_plot_models(parameters["model"], models)
    figure = plt.figure(
        figsize=(18, 4.5*len(groups)+.5), constrained_layout=True
    )
    subfigures = figure.subfigures(
        len(groups), 1,
        height_ratios=tuple(
            2.0 if title.startswith("Switching:") else 1.0
            for title in groups
        ),
    )
    axes_by_group = {}
    for subfigure, (group_title, specs) in zip(subfigures, groups.items()):
        n_columns = min(5, len(specs))
        n_rows = int(np.ceil(len(specs)/n_columns))
        axes = np.asarray(subfigure.subplots(n_rows, n_columns)).reshape(-1)
        subfigure.suptitle(group_title, fontsize=14, fontweight="bold")
        axes_by_group[group_title] = axes[:len(specs)]
        for axis in axes[len(specs):]:
            axis.set_visible(False)
        for axis, (column, title, ylabel, log_scale, selected) in zip(axes, specs):
            major_formatter = FuncFormatter(plain_number)
            names = tuple(
                name for name in selected_models
                if selected is None or name in selected
            )
            plotted_positions = []
            plotted_labels = []
            for position, name in enumerate(names):
                values = parameters.loc[
                    parameters["model"].eq(name), column
                ].to_numpy(float)
                values = values[np.isfinite(values)]
                if not len(values):
                    continue
                plotted_positions.append(position)
                plotted_labels.append(name.replace("positive_event_", ""))
                jitter = (
                    np.linspace(-.08, .08, len(values))
                    if len(values) > 1 else np.zeros(1)
                )
                axis.scatter(
                    position+jitter, values, color=colors[name],
                    alpha=.7, s=24,
                )
                axis.errorbar(
                    position, np.mean(values),
                    yerr=np.std(values, ddof=1) if len(values)>1 else 0,
                    fmt="o", color="black", capsize=3, zorder=4,
                )
            axis.set(
                title=title, ylabel=ylabel, xticks=plotted_positions,
                xticklabels=plotted_labels,
            )
            axis.tick_params(axis="x", rotation=28)
            axis.grid(axis="y", alpha=.2)
            if log_scale and np.all(
                parameters.loc[:, column].dropna().to_numpy(float) > 0
            ):
                axis.set_yscale("log")
                lower, upper = axis.get_ylim()
                if np.isfinite(lower) and np.isfinite(upper) and lower > 0 and upper > lower:
                    # A narrow log range may contain no power-of-ten major
                    # tick. Supply readable ticks spanning the actual panel.
                    log_ticks = np.geomspace(lower, upper, 5)
                    axis.yaxis.set_major_locator(FixedLocator(log_ticks))
                    spacing = np.min(np.diff(np.sort(np.unique(log_ticks))))
                    tick_decimals = int(np.clip(
                        np.ceil(-np.log10(spacing))+1, 0, 15
                    ))

                    def log_plain_number(value, _position=None, decimals=tick_decimals):
                        if not np.isfinite(value):
                            return ""
                        if value == 0:
                            return "0"
                        return f"{value:.{decimals}f}".rstrip("0").rstrip(".")

                    major_formatter = FuncFormatter(log_plain_number)
            elif not log_scale:
                axis.axhline(0, color=".65", lw=.8, ls="--", zorder=0)
            # Major and minor log ticks use separate formatters.  In a narrow
            # log range Matplotlib may label minor ticks as, e.g., 2 x 10^-3,
            # even after the major formatter has been replaced.  Give each
            # axis its own fixed-decimal formatter and suppress minor labels.
            axis.yaxis.set_major_formatter(major_formatter)
            axis.yaxis.set_minor_formatter(NullFormatter())
            axis.tick_params(axis="y", which="minor", labelleft=False)
            axis.yaxis.get_offset_text().set_visible(False)
    return figure, axes_by_group


def plot_joint_transition_calibration(fit):
    predictions = fit["predictions"]
    models = tuple(
        name for name in ACROSS_SESSION_MODEL_ORDER
        if name in set(predictions["model"].astype(str))
    )
    families = {
        "acquisition": ("xi_NL", "xi_NR"),
        "loss": ("xi_LN", "xi_RN"),
        "switch": ("xi_LR", "xi_RL"),
    }
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    summary_rows = []
    for axis, (family, suffixes) in zip(axes, families.items()):
        for model in models:
            current = predictions.loc[predictions["model"].eq(model)]
            observed = sum(current[f"observed_{suffix}"].sum() for suffix in suffixes)
            predicted = sum(current[f"predicted_{suffix}"].sum() for suffix in suffixes)
            summary_rows.append({
                "model": model, "transition_family": family,
                "observed_mass": observed, "predicted_mass": predicted,
            })
        summary = pd.DataFrame(summary_rows)
        summary = summary.loc[summary["transition_family"].eq(family)]
        axis.scatter(summary["observed_mass"], summary["predicted_mass"], s=55)
        limit = float(np.nanmax(summary[["observed_mass", "predicted_mass"]]))
        axis.plot([0, limit], [0, limit], "--", color="black", lw=1)
        for row in summary.itertuples():
            axis.annotate(row.model.replace("positive_event_", ""),
                          (row.observed_mass, row.predicted_mass), fontsize=8)
        axis.set(
            title=family, xlabel="observed held-out posterior mass",
            ylabel="predicted held-out mass",
        )
        axis.grid(alpha=.2)
    return figure, axes, pd.DataFrame(summary_rows)


def _directional_switch_predictions(fit):
    """Expand interval predictions into left- and right-origin risk rows."""
    source = fit["predictions"]
    rows = []
    for direction, current, other in (
        ("L_to_R", "L", "R"), ("R_to_L", "R", "L"),
    ):
        current_name = {"L": "left", "R": "right"}[current]
        other_name = {"L": "left", "R": "right"}[other]
        frame = source.copy()
        frame["switch_direction"] = direction
        frame["origin_mass"] = sum(
            frame[f"observed_xi_{current}{destination}"]
            for destination in ("L", "R", "N")
        )
        frame["observed_switch_mass"] = frame[
            f"observed_xi_{current}{other}"
        ]
        frame["predicted_switch_mass"] = frame[
            f"predicted_xi_{current}{other}"
        ]
        frame["observed_switch_probability"] = np.divide(
            frame["observed_switch_mass"], frame["origin_mass"],
            out=np.full(len(frame), np.nan),
            where=frame["origin_mass"].to_numpy(float) > 0,
        )
        frame["predicted_switch_probability"] = frame[
            f"conditional_xi_{current}{other}"
        ]
        frame["value_advantage_z"] = (
            frame[f"value_{other_name}_z"]
            -frame[f"value_{current_name}_z"]
        )
        frame["true_reward_closeness_advantage_other_deg"] = (
            frame[f"reward_distance_{current_name}_deg"]
            -frame[f"reward_distance_{other_name}_deg"]
        )
        frame["gaze_distance_other_deg"] = frame[
            f"gaze_distance_{other_name}_deg"
        ]
        frame["bout_age_sec"] = frame[
            f"bout_age_{current_name}_sec"
        ]
        rows.append(frame)
    output = pd.concat(rows, ignore_index=True)
    valid = (
        np.isfinite(output["origin_mass"])
        & (output["origin_mass"] > 0)
        & np.isfinite(output["duration_sec"])
        & (output["duration_sec"] > 0)
    )
    return output.loc[valid].reset_index(drop=True)


def _quantile_bin(values, n_bins, upper_quantile, *, symmetric=False):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if symmetric:
        lower = float(np.quantile(values, 1-float(upper_quantile)))
    else:
        lower = float(np.min(values))
    upper = float(np.quantile(values, float(upper_quantile)))
    retained = values[(values >= lower) & (values <= upper)]
    edges = np.unique(np.quantile(
        retained, np.linspace(0, 1, int(n_bins)+1)
    ))
    if len(edges) < 3:
        raise ValueError("Predictor has too little variation for binning")
    display = edges.copy()
    edges[0], edges[-1] = -np.inf, np.inf
    return edges, display, lower, upper


def _aggregate_directional_bins(frame, bin_column, predictor, model):
    current = frame.loc[frame["model"].eq(model)].copy()
    current["weighted_predictor"] = current["origin_mass"]*current[predictor]
    current["exposure_sec"] = current["origin_mass"]*current["duration_sec"]
    grouped = current.groupby(bin_column, observed=True, sort=True)
    output = grouped.agg(
        n_intervals=("trial", "size"),
        risk_mass=("origin_mass", "sum"),
        exposure_sec=("exposure_sec", "sum"),
        weighted_predictor=("weighted_predictor", "sum"),
        observed_switch_mass=("observed_switch_mass", "sum"),
        predicted_switch_mass=("predicted_switch_mass", "sum"),
    ).reset_index()
    output["predictor_mean"] = output["weighted_predictor"]/output["risk_mass"]
    output["observed_probability"] = output["observed_switch_mass"]/output["risk_mass"]
    output["predicted_probability"] = output["predicted_switch_mass"]/output["risk_mass"]
    output["observed_hazard_per_s"] = output["observed_switch_mass"]/output["exposure_sec"]
    output["predicted_hazard_per_s"] = output["predicted_switch_mass"]/output["exposure_sec"]
    output.insert(0, "model", model)
    return output.drop(columns="weighted_predictor")


def plot_joint_switch_calibration(
    fit, *, n_bins=8, upper_quantile=.99, models=None,
):
    """Plot held-out switch hazard against each model's value advantage."""
    directional = _directional_switch_predictions(fit)
    selected_models = _resolve_joint_plot_models(
        directional["model"], models
    )
    figure, axes = plt.subplots(
        1, len(selected_models), figsize=(4.4*len(selected_models), 4.2),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    rows = []
    for axis, model in zip(axes, selected_models):
        current = directional.loc[directional["model"].eq(model)].copy()
        edges, _, lower, upper = _quantile_bin(
            current["value_advantage_z"], n_bins, upper_quantile,
            symmetric=True,
        )
        current = current.loc[current["value_advantage_z"].between(lower, upper)]
        current["value_bin"] = pd.cut(
            current["value_advantage_z"], edges, labels=False,
            include_lowest=True,
        )
        summary = _aggregate_directional_bins(
            current, "value_bin", "value_advantage_z", model
        )
        rows.append(summary)
        axis.plot(
            summary["predictor_mean"], summary["observed_hazard_per_s"],
            "o-", color="black", lw=1.8, label="HMM posterior observed",
        )
        axis.plot(
            summary["predictor_mean"], summary["predicted_hazard_per_s"],
            "o-", color="#7B3294", lw=1.8, label="held-out predicted",
        )
        axis.axvline(0, color=".65", ls="--", lw=.8)
        axis.set(
            title=model.replace("positive_event_", ""),
            xlabel="alternative value advantage (training-fold z)",
        )
        axis.grid(alpha=.2)
    axes[0].set_ylabel("switch mass / tracked-target exposure (s$^{-1}$)")
    axes[-1].legend(frameon=False, fontsize=8)
    return figure, axes, pd.concat(rows, ignore_index=True)


def plot_joint_bout_hazard(
    fit, *, n_bins=12, upper_quantile=.99, first_bin_min_sec=.1,
    models=None,
):
    """Plot observed and held-out switch hazard over posterior bout age."""
    directional = _directional_switch_predictions(fit)
    selected_models = _resolve_joint_plot_models(
        directional["model"], models
    )
    available_models = set(directional["model"].astype(str))
    reference_model = (
        "no_learning" if "no_learning" in available_models
        else selected_models[0]
    )
    reference = directional.loc[
        directional["model"].eq(reference_model)
        & np.isfinite(directional["bout_age_sec"])
    ].copy()
    upper = float(reference["bout_age_sec"].quantile(upper_quantile))
    later = reference.loc[
        reference["bout_age_sec"] > float(first_bin_min_sec), "bout_age_sec"
    ].to_numpy(float)
    later_edges = np.quantile(later, np.linspace(0, 1, int(n_bins))[1:])
    edges = np.unique(np.r_[-np.inf, float(first_bin_min_sec), later_edges])
    edges[-1] = np.inf
    rows = []
    for model in selected_models:
        current = directional.loc[
            directional["model"].eq(model)
            & directional["bout_age_sec"].between(0, upper)
        ].copy()
        current["bout_bin"] = pd.cut(
            current["bout_age_sec"], edges, labels=False, include_lowest=True
        )
        rows.append(_aggregate_directional_bins(
            current, "bout_bin", "bout_age_sec", model
        ))
    table = pd.concat(rows, ignore_index=True)
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
        "rescorla_wagner_model_free": "#56B4A9",
        "positive_event_kalman_model_free": "#E69FC5",
        "reward_rate_model_free": "#CC79A7",
        "reward_rate_single_center": "#F0E442",
    }
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    observed = table.loc[table["model"].eq(selected_models[0])]
    axes[0].plot(
        observed["predictor_mean"], observed["observed_hazard_per_s"],
        "o-", color="black", lw=2, label="HMM posterior observed",
    )
    for model in selected_models:
        current = table.loc[table["model"].eq(model)]
        label = model.replace("positive_event_", "")
        axes[0].plot(
            current["predictor_mean"], current["predicted_hazard_per_s"],
            "o-", color=colors[model], lw=1.6, ms=4, label=label,
        )
        axes[1].plot(
            current["predictor_mean"],
            current["predicted_hazard_per_s"]-current["observed_hazard_per_s"],
            "o-", color=colors[model], lw=1.6, ms=4,
        )
    axes[1].axhline(0, color="black", lw=.8)
    axes[2].bar(
        observed["predictor_mean"], observed["exposure_sec"],
        width=np.maximum(.02, np.diff(np.r_[0, observed["predictor_mean"]])),
        color=".55", alpha=.75,
    )
    axes[0].set(title="Held-out bout hazard", ylabel="switch hazard (s$^{-1}$)")
    axes[1].set(title="Calibration residual", ylabel="predicted − observed (s$^{-1}$)")
    axes[2].set(title="Tracked-target exposure", ylabel="posterior exposure (s)")
    for axis in axes:
        axis.set_xlabel("posterior expected bout age (s)")
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    return figure, axes, table


def plot_joint_switch_by_true_closeness(
    fit, *, n_bins=12, upper_quantile=.99, models=None,
):
    """Plot P(switch) against the alternative's true reward closeness."""
    directional = _directional_switch_predictions(fit)
    selected_models = _resolve_joint_plot_models(
        directional["model"], models
    )
    available_models = set(directional["model"].astype(str))
    reference_model = (
        "no_learning" if "no_learning" in available_models
        else selected_models[0]
    )
    reference = directional.loc[directional["model"].eq(reference_model)]
    predictor = "true_reward_closeness_advantage_other_deg"
    edges, _, lower, upper = _quantile_bin(
        reference[predictor], n_bins, upper_quantile, symmetric=True
    )
    rows = []
    for model in selected_models:
        current = directional.loc[
            directional["model"].eq(model)
            & directional[predictor].between(lower, upper)
        ].copy()
        current["distance_bin"] = pd.cut(
            current[predictor], edges, labels=False, include_lowest=True
        )
        rows.append(_aggregate_directional_bins(
            current, "distance_bin", predictor, model
        ))
    table = pd.concat(rows, ignore_index=True)
    colors = {
        "no_learning": "#D55E00", "ideal_observer": "#0072B2",
        "rescorla_wagner": "#009E73", "positive_event_kalman": "#AA4499",
        "rescorla_wagner_model_free": "#56B4A9",
        "positive_event_kalman_model_free": "#E69FC5",
        "reward_rate_model_free": "#CC79A7",
        "reward_rate_single_center": "#F0E442",
    }
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    observed = table.loc[table["model"].eq(selected_models[0])]
    axes[0].plot(
        observed["predictor_mean"], observed["observed_probability"],
        "o-", color="black", lw=2, label="HMM posterior observed",
    )
    for model in selected_models:
        current = table.loc[table["model"].eq(model)]
        label = model.replace("positive_event_", "")
        axes[0].plot(
            current["predictor_mean"], current["predicted_probability"],
            "o-", color=colors[model], lw=1.6, ms=4, label=label,
        )
        axes[1].plot(
            current["predictor_mean"],
            current["predicted_probability"]-current["observed_probability"],
            "o-", color=colors[model], lw=1.6, ms=4,
        )
    axes[1].axhline(0, color="black", lw=.8)
    for axis in axes:
        axis.axvline(0, color=".55", ls="--", lw=.8)
        axis.set_xlabel(r"alternative closeness advantage, $d_{current}-d_{other}$ (deg)")
        axis.grid(alpha=.2)
    axes[0].set(title="Switching by true reward closeness", ylabel="P(switch | current target)")
    axes[1].set(title="Calibration residual", ylabel="predicted − observed")
    axes[0].legend(frameon=False, fontsize=8)
    return figure, axes, table


def plot_joint_switch_by_value_and_true_direction(
    fit, *, n_bins=10, upper_quantile=.99,
):
    """Split value calibration by whether the alternative is truly closer."""
    directional = _directional_switch_predictions(fit)
    models = tuple(
        name for name in ACROSS_SESSION_MODEL_ORDER
        if name in set(directional["model"].astype(str))
    )
    rows = []
    for model in models:
        current = directional.loc[directional["model"].eq(model)].copy()
        current["objective_direction"] = np.where(
            current["true_reward_closeness_advantage_other_deg"] > 0,
            "alternative closer", "alternative farther",
        )
        edges, _, lower, upper = _quantile_bin(
            current["value_advantage_z"], n_bins, upper_quantile,
            symmetric=True,
        )
        current = current.loc[current["value_advantage_z"].between(lower, upper)]
        current["value_bin"] = pd.cut(
            current["value_advantage_z"], edges, labels=False,
            include_lowest=True,
        )
        for direction, group in current.groupby("objective_direction", sort=False):
            summary = _aggregate_directional_bins(
                group, "value_bin", "value_advantage_z", model
            )
            summary["objective_direction"] = direction
            rows.append(summary)
    table = pd.concat(rows, ignore_index=True)
    colors = {"alternative closer": "#0072B2", "alternative farther": "#D55E00"}
    figure, axes = plt.subplots(
        1, len(models), figsize=(4.2*len(models), 4.3),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, model in zip(axes, models):
        for direction, color in colors.items():
            current = table.loc[
                table["model"].eq(model)
                & table["objective_direction"].eq(direction)
            ]
            axis.plot(current["predictor_mean"], current["observed_probability"],
                      "o--", color=color, lw=1.2, ms=3)
            axis.plot(current["predictor_mean"], current["predicted_probability"],
                      "o-", color=color, lw=1.8, ms=3, label=direction)
        axis.axvline(0, color=".65", ls="--", lw=.8)
        axis.set(title=model.replace("positive_event_", ""),
                 xlabel="alternative value advantage (training-fold z)",
                 ylabel="P(switch | current target)")
        axis.grid(alpha=.2)
    axes[-1].legend(frameon=False, fontsize=8)
    return figure, axes, table


def plot_joint_switch_by_value_and_gaze_distance(
    fit, *, n_value_bins=10, n_gaze_bins=3, upper_quantile=.99,
):
    """Split value calibration by gaze distance to the alternative target."""
    directional = _directional_switch_predictions(fit)
    models = tuple(
        name for name in ACROSS_SESSION_MODEL_ORDER
        if name in set(directional["model"].astype(str))
    )
    reference = directional.loc[
        directional["model"].eq("no_learning")
        & np.isfinite(directional["gaze_distance_other_deg"])
    ]
    gaze_edges, gaze_display, _, gaze_upper = _quantile_bin(
        reference["gaze_distance_other_deg"], n_gaze_bins,
        upper_quantile, symmetric=False,
    )
    rows = []
    for model in models:
        current = directional.loc[
            directional["model"].eq(model)
            & np.isfinite(directional["gaze_distance_other_deg"])
            & (directional["gaze_distance_other_deg"] <= gaze_upper)
        ].copy()
        current["gaze_bin"] = pd.cut(
            current["gaze_distance_other_deg"], gaze_edges,
            labels=False, include_lowest=True,
        )
        value_edges, _, lower, upper = _quantile_bin(
            current["value_advantage_z"], n_value_bins,
            upper_quantile, symmetric=True,
        )
        current = current.loc[current["value_advantage_z"].between(lower, upper)]
        current["value_bin"] = pd.cut(
            current["value_advantage_z"], value_edges,
            labels=False, include_lowest=True,
        )
        for gaze_bin, group in current.groupby("gaze_bin", observed=True):
            summary = _aggregate_directional_bins(
                group, "value_bin", "value_advantage_z", model
            )
            summary["gaze_bin"] = int(gaze_bin)
            summary["gaze_bin_lower_deg"] = gaze_display[int(gaze_bin)]
            summary["gaze_bin_upper_deg"] = gaze_display[int(gaze_bin)+1]
            rows.append(summary)
    table = pd.concat(rows, ignore_index=True)
    palette = plt.cm.viridis(np.linspace(.15, .85, int(n_gaze_bins)))
    figure, axes = plt.subplots(
        1, len(models), figsize=(4.2*len(models), 4.3),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, model in zip(axes, models):
        for gaze_bin, color in enumerate(palette):
            current = table.loc[
                table["model"].eq(model) & table["gaze_bin"].eq(gaze_bin)
            ]
            if current.empty:
                continue
            label = (
                f"{current['gaze_bin_lower_deg'].iloc[0]:.2g}–"
                f"{current['gaze_bin_upper_deg'].iloc[0]:.2g}°"
            )
            axis.plot(current["predictor_mean"], current["observed_probability"],
                      "o--", color=color, lw=1.2, ms=3)
            axis.plot(current["predictor_mean"], current["predicted_probability"],
                      "o-", color=color, lw=1.8, ms=3, label=label)
        axis.axvline(0, color=".65", ls="--", lw=.8)
        axis.set(title=model.replace("positive_event_", ""),
                 xlabel="alternative value advantage (training-fold z)",
                 ylabel="P(switch | current target)")
        axis.grid(alpha=.2)
    axes[-1].legend(title="gaze–alternative", frameon=False, fontsize=8)
    return figure, axes, table
