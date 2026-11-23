"""Compact single-session API for spatial value-learning models.

The first-stage models construct a causal belief over one fixed reward center:

``no_learning``
    The screen-truncated Gaussian prior never changes.
``positive_event``
    Belief updates only at liquid-reward onsets.
``rescorla_wagner``
    A spatial associative field follows positive and negative reward-prediction
    errors using a target-mixture center-evidence field.
``positive_event_kalman``
    A Gaussian center belief updates from the moments of that same evidence.
``ideal_observer``
    Belief uses reward onsets and task-informed no-reward survival evidence.

Held-out filtered SM3 probabilities and sensory variances define the common
causal evidence q_t(c) used by RW and Kalman.  The ideal and no-learning models
remain independent of those inferred tracking probabilities.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize, minimize_scalar
from scipy.special import expit

import rewlearn
import sessionio
from sm_prediction_data import find_state_predictions
from cops_artifacts import load_joblib_portable
from cops_paths import data_root as cops_data_root

try:
    from numba import njit
except ImportError:  # Numba is an optional acceleration dependency.
    njit = None

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except ImportError:  # JAX is an optional acceleration dependency.
    jax = None
    jnp = None


DEFAULT_DATA_ROOT = cops_data_root()
DEFAULT_PREDICTION_ROOT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health"
    r"\cops_project\output\exp1\hmm\tidSM3\preds"
)

MAP_MARKER_COLOR = "#00E5FF"


if njit is not None:
    @njit(cache=True, nogil=True)
    def _rw_value_only_numba_kernel(
        initial_shape, maximum_shape, left_x, left_y, right_x, right_y,
        evidence_left_x, evidence_left_y, evidence_right_x, evidence_right_y,
        left_valid, right_valid, evidence_left_valid, evidence_right_valid,
        evidence_p_left, evidence_p_right,
        trial_start, onset, offset, event_rate, event_starts, event_counts,
        event_times, positive_learning_rate, negative_learning_rate,
        eligibility_time_constant_sec, refractory_period_sec,
    ):
        """Compiled RW recurrence used by repeated learning-rate candidates."""
        n_rows = onset.shape[0]
        n_y, n_x = initial_shape.shape
        associative_shape = initial_shape.copy()
        eligibility_trace = np.zeros_like(associative_shape)
        value_left_all = np.empty(n_rows, dtype=np.float64)
        value_right_all = np.empty(n_rows, dtype=np.float64)
        value_delta = np.empty(n_rows, dtype=np.float64)
        n_updates = 0
        positive_updates = 0
        negative_updates = 0
        refractory_seconds_skipped = 0.0
        refractory_until = -np.inf

        for row_index in range(n_rows):
            if trial_start[row_index]:
                eligibility_trace[:, :] = 0.0
                refractory_until = -np.inf

            total = 0.0
            for yi in range(n_y):
                for xi in range(n_x):
                    total += associative_shape[yi, xi]
            if not np.isfinite(total) or total <= 0.0:
                raise FloatingPointError("RW associative field became degenerate")

            left_value = np.nan
            if left_valid[row_index]:
                left_value = 0.0
                for yi in range(n_y):
                    ky = left_y[row_index, yi]
                    for xi in range(n_x):
                        left_value += (
                            associative_shape[yi, xi]
                            * ky * left_x[row_index, xi]
                        )
                left_value /= total
            right_value = np.nan
            if right_valid[row_index]:
                right_value = 0.0
                for yi in range(n_y):
                    ky = right_y[row_index, yi]
                    for xi in range(n_x):
                        right_value += (
                            associative_shape[yi, xi]
                            * ky * right_x[row_index, xi]
                        )
                right_value /= total
            value_left_all[row_index] = left_value
            value_right_all[row_index] = right_value
            value_delta[row_index] = (
                left_value-right_value
                if np.isfinite(left_value) and np.isfinite(right_value)
                else np.nan
            )

            segment_start = onset[row_index]
            first_event = event_starts[row_index]
            final_event = first_event+event_counts[row_index]
            for event_position in range(first_event, final_event+1):
                is_reward = event_position < final_event
                segment_stop = (
                    min(max(event_times[event_position], onset[row_index]),
                        offset[row_index])
                    if is_reward else offset[row_index]
                )
                start = segment_start
                stop = segment_stop
                if np.isfinite(start) and np.isfinite(stop) and stop > start:
                    if start < refractory_until:
                        skipped_stop = min(stop, refractory_until)
                        refractory_seconds_skipped += max(
                            0.0, skipped_stop-start
                        )
                        start = skipped_stop
                    if stop > start:
                        duration = stop-start
                        decay = np.exp(
                            -duration/eligibility_time_constant_sec
                        )
                        one_minus_decay = 1.0-decay
                        any_trace = False
                        for yi in range(n_y):
                            for xi in range(n_x):
                                cue = 0.0
                                if evidence_left_valid[row_index]:
                                    cue += (
                                        evidence_p_left[row_index]
                                        * evidence_left_y[row_index, yi]
                                        * evidence_left_x[row_index, xi]
                                    )
                                if evidence_right_valid[row_index]:
                                    cue += (
                                        evidence_p_right[row_index]
                                        * evidence_right_y[row_index, yi]
                                        * evidence_right_x[row_index, xi]
                                    )
                                trace = (
                                    decay*eligibility_trace[yi, xi]
                                    + one_minus_decay*cue
                                )
                                eligibility_trace[yi, xi] = trace
                                any_trace = any_trace or trace > 0.0
                                updated = associative_shape[yi, xi] * (
                                    1.0-negative_learning_rate*trace
                                    * event_rate[row_index]*duration
                                )
                                associative_shape[yi, xi] = min(
                                    max(updated, 1e-9), maximum_shape
                                )
                        if negative_learning_rate > 0.0 and any_trace:
                            n_updates += 1
                            negative_updates += 1

                if is_reward:
                    for yi in range(n_y):
                        for xi in range(n_x):
                            updated = (
                                associative_shape[yi, xi]
                                + positive_learning_rate
                                * eligibility_trace[yi, xi]
                            )
                            associative_shape[yi, xi] = min(
                                max(updated, 1e-9), maximum_shape
                            )
                            eligibility_trace[yi, xi] = 0.0
                    n_updates += 1
                    positive_updates += 1
                    refractory_until = (
                        segment_stop+refractory_period_sec
                    )
                    segment_start = segment_stop

        return (
            value_left_all, value_right_all, value_delta, n_updates,
            positive_updates, negative_updates, refractory_seconds_skipped,
        )
else:
    _rw_value_only_numba_kernel = None


if jax is not None:
    def _rw_value_scan_jax(
        learning_rates, arrays, initial_shape, maximum_shape,
        eligibility_time_constant_sec, refractory_period_sec,
        snapshot_indices=None,
    ):
        """Differentiable RW recurrence; optional exact pre-update raw fields.

        The default return is unchanged. With sorted selected step indices,
        return ``(values, snapshots)`` where snapshots contain the associative
        shape BEFORE rewards/omissions in that interval. No future/trial-end
        interpolation is used and the normal learning recurrence is reused.
        """
        positive_rate, negative_rate = learning_rates

        def spatial_outer(y_factor, x_factor):
            return y_factor[:, None]*x_factor[None, :]

        def scan_step(carry, inputs):
            associative_shape, eligibility_trace, refractory_until = carry
            (
                left_x, left_y, right_x, right_y,
                evidence_left_x, evidence_left_y,
                evidence_right_x, evidence_right_y,
                left_valid, right_valid,
                evidence_left_valid, evidence_right_valid,
                evidence_p_left, evidence_p_right, trial_start,
                onset, offset, event_times, event_count, event_rate,
            ) = inputs
            eligibility_trace = jnp.where(
                trial_start, jnp.zeros_like(eligibility_trace),
                eligibility_trace,
            )
            refractory_until = jnp.where(
                trial_start, -jnp.inf, refractory_until
            )
            total = jnp.sum(associative_shape)
            left_kernel = spatial_outer(left_y, left_x)
            right_kernel = spatial_outer(right_y, right_x)
            left_value = jnp.where(
                left_valid, jnp.sum(associative_shape*left_kernel)/total,
                jnp.nan,
            )
            right_value = jnp.where(
                right_valid, jnp.sum(associative_shape*right_kernel)/total,
                jnp.nan,
            )
            cue = (
                jnp.where(
                    evidence_left_valid, evidence_p_left*spatial_outer(
                        evidence_left_y, evidence_left_x
                    ), jnp.zeros_like(associative_shape),
                )
                +jnp.where(
                    evidence_right_valid, evidence_p_right*spatial_outer(
                        evidence_right_y, evidence_right_x
                    ), jnp.zeros_like(associative_shape),
                )
            )
            segment_start = onset

            # event_times has one padded column beyond the maximum event
            # count. The fixed Python loop is differentiable, unlike a
            # dynamic while loop, and reward counts per step are normally tiny.
            for event_offset in range(event_times.shape[0]+1):
                is_reward = event_offset < event_count
                event_time = jnp.where(
                    event_offset < event_times.shape[0],
                    event_times[jnp.minimum(
                        event_offset, event_times.shape[0]-1
                    )],
                    offset,
                )
                segment_stop = jnp.where(
                    is_reward, jnp.clip(event_time, onset, offset), offset
                )
                effective_start = jnp.maximum(
                    segment_start, refractory_until
                )
                duration = jnp.maximum(segment_stop-effective_start, 0.0)
                decay = jnp.exp(
                    -duration/eligibility_time_constant_sec
                )
                updated_trace = decay*eligibility_trace+(1-decay)*cue
                negative_update = jnp.clip(
                    associative_shape*(
                        1-negative_rate*updated_trace*event_rate*duration
                    ), 1e-9, maximum_shape,
                )
                active_segment = (event_offset <= event_count) & (duration > 0)
                eligibility_trace = jnp.where(
                    active_segment, updated_trace, eligibility_trace
                )
                associative_shape = jnp.where(
                    active_segment, negative_update, associative_shape
                )
                reward_update = jnp.clip(
                    associative_shape+positive_rate*eligibility_trace,
                    1e-9, maximum_shape,
                )
                associative_shape = jnp.where(
                    is_reward, reward_update, associative_shape
                )
                eligibility_trace = jnp.where(
                    is_reward, jnp.zeros_like(eligibility_trace),
                    eligibility_trace,
                )
                refractory_until = jnp.where(
                    is_reward,
                    segment_stop+refractory_period_sec,
                    refractory_until,
                )
                segment_start = jnp.where(
                    is_reward, segment_stop, segment_start
                )

            values = jnp.stack((
                left_value, right_value, left_value-right_value
            ))
            return (
                associative_shape, eligibility_trace, refractory_until
            ), values

        scan_inputs = (
            arrays["left_x"], arrays["left_y"],
            arrays["right_x"], arrays["right_y"],
            arrays["evidence_left_x"], arrays["evidence_left_y"],
            arrays["evidence_right_x"], arrays["evidence_right_y"],
            arrays["left_valid"], arrays["right_valid"],
            arrays["evidence_left_valid"], arrays["evidence_right_valid"],
            arrays["evidence_p_left"], arrays["evidence_p_right"],
            arrays["trial_start"], arrays["onset"], arrays["offset"],
            arrays["event_times_padded"], arrays["event_counts"],
            arrays["event_rate"],
        )
        initial_carry = (
            initial_shape, jnp.zeros_like(initial_shape), -jnp.inf
        )
        if snapshot_indices is not None:
            snapshots = jnp.zeros(
                (snapshot_indices.shape[0],)+initial_shape.shape,
                dtype=initial_shape.dtype,
            )

            def capture_step(carry, indexed_inputs):
                learner, snapshots, cursor = carry
                index, inputs = indexed_inputs
                # Capture the raw field before this interval's observations.
                shape = learner[0]
                learner, values = scan_step(learner, inputs)
                wanted = index == snapshot_indices[jnp.minimum(
                    cursor, snapshot_indices.shape[0]-1,
                )]
                snapshots = jax.lax.cond(
                    wanted, lambda value: value.at[cursor].set(shape),
                    lambda value: value, snapshots,
                )
                return (learner, snapshots, cursor+wanted.astype(jnp.int32)), values

            (_, snapshots, _), values = jax.lax.scan(
                capture_step, (initial_carry, snapshots, jnp.int32(0)),
                (jnp.arange(arrays["onset"].shape[0]), scan_inputs),
            )
            return values, snapshots
        _, values = jax.lax.scan(
            jax.checkpoint(scan_step), initial_carry, scan_inputs
        )
        return values
else:
    _rw_value_scan_jax = None


if jax is not None:
    def _reward_rate_value_scan_jax(
        parameters, arrays, initial_shape, eligibility_time_constant_sec,
        refractory_period_sec, variant,
    ):
        """Differentiable reward-count/exposure learning recurrence."""
        variant = str(variant)

        def spatial_outer(y_factor, x_factor):
            return y_factor[:, None]*x_factor[None, :]

        prior = initial_shape/jnp.sum(initial_shape)
        log_prior = jnp.log(jnp.maximum(prior, 1e-300))
        maximum_reward_rate_per_sec = 1.0/refractory_period_sec
        if variant == "model-free":
            prior_rate_fraction, prior_exposure = parameters
            prior_peak_rate = (
                prior_rate_fraction*maximum_reward_rate_per_sec
            )
            # Give every learner the same broad spatial starting prior.  The
            # model-free learner remains unconstrained after initialization:
            # each grid cell independently accumulates reward counts and
            # eligibility-weighted exposure.  Uniform pseudo-exposure makes
            # the initial local-rate field proportional to ``prior`` while
            # keeping the fitted fraction interpretable as its peak rate
            # relative to the refractory-limited maximum.
            prior_mass = jnp.ones_like(prior)/prior.size
            prior_rate_field = (
                prior_peak_rate*prior/jnp.maximum(jnp.max(prior), 1e-300)
            )
            initial_carry = (
                prior_rate_field*prior_exposure*prior_mass,
                prior_exposure*prior_mass,
                jnp.zeros_like(prior), -jnp.inf,
            )
        else:
            initial_carry = log_prior, jnp.zeros_like(prior), -jnp.inf

        def scan_step(carry, inputs):
            (
                left_x, left_y, right_x, right_y,
                evidence_left_x, evidence_left_y,
                evidence_right_x, evidence_right_y,
                left_valid, right_valid, evidence_left_valid,
                evidence_right_valid, evidence_p_left, evidence_p_right,
                trial_start, onset, offset, event_times, event_count,
                _event_rate,
            ) = inputs
            if variant == "model-free":
                reward_count, exposure, trace, refractory_until = carry
                field = reward_count/jnp.maximum(exposure, 1e-12)
            else:
                log_weight, trace, refractory_until = carry
                field = jax.nn.softmax(log_weight.reshape(-1)).reshape(
                    log_weight.shape
                )
            trace = jnp.where(trial_start, jnp.zeros_like(trace), trace)
            refractory_until = jnp.where(
                trial_start, -jnp.inf, refractory_until
            )
            left_kernel = spatial_outer(left_y, left_x)
            right_kernel = spatial_outer(right_y, right_x)
            left_value = jnp.where(
                left_valid, jnp.sum(field*left_kernel), jnp.nan
            )
            right_value = jnp.where(
                right_valid, jnp.sum(field*right_kernel), jnp.nan
            )
            cue = (
                jnp.where(
                    evidence_left_valid,
                    evidence_p_left*spatial_outer(
                        evidence_left_y, evidence_left_x
                    ), jnp.zeros_like(field),
                )
                + jnp.where(
                    evidence_right_valid,
                    evidence_p_right*spatial_outer(
                        evidence_right_y, evidence_right_x
                    ), jnp.zeros_like(field),
                )
            )
            segment_start = onset
            for event_offset in range(event_times.shape[0]+1):
                is_reward = event_offset < event_count
                event_time = jnp.where(
                    event_offset < event_times.shape[0],
                    event_times[jnp.minimum(
                        event_offset, event_times.shape[0]-1
                    )], offset,
                )
                segment_stop = jnp.where(
                    is_reward, jnp.clip(event_time, onset, offset), offset
                )
                effective_start = jnp.maximum(
                    segment_start, refractory_until
                )
                duration = jnp.maximum(segment_stop-effective_start, 0.0)
                decay = jnp.exp(-duration/eligibility_time_constant_sec)
                updated_trace = decay*trace+(1-decay)*cue
                active = (event_offset <= event_count) & (duration > 0)
                trace = jnp.where(active, updated_trace, trace)
                if variant == "model-free":
                    exposure = jnp.where(
                        active, exposure+trace*duration, exposure
                    )
                    reward_count = jnp.where(
                        is_reward, reward_count+trace, reward_count
                    )
                else:
                    peak_rate_fraction, forgetting_rate = parameters
                    peak_rate = (
                        peak_rate_fraction*maximum_reward_rate_per_sec
                    )
                    memory = jnp.exp(-forgetting_rate*duration)
                    forgotten = memory*log_weight+(1-memory)*log_prior
                    survived = forgotten-peak_rate*trace*duration
                    log_weight = jnp.where(active, survived, log_weight)
                    rewarded = log_weight+jnp.log(jnp.maximum(trace, 1e-300))
                    log_weight = jnp.where(is_reward, rewarded, log_weight)
                    log_weight = log_weight-jax.scipy.special.logsumexp(
                        log_weight
                    )
                trace = jnp.where(is_reward, jnp.zeros_like(trace), trace)
                refractory_until = jnp.where(
                    is_reward, segment_stop+refractory_period_sec,
                    refractory_until,
                )
                segment_start = jnp.where(
                    is_reward, segment_stop, segment_start
                )
            values = jnp.stack((
                left_value, right_value, left_value-right_value
            ))
            if variant == "model-free":
                new_carry = reward_count, exposure, trace, refractory_until
            else:
                new_carry = log_weight, trace, refractory_until
            return new_carry, values

        scan_inputs = (
            arrays["left_x"], arrays["left_y"],
            arrays["right_x"], arrays["right_y"],
            arrays["evidence_left_x"], arrays["evidence_left_y"],
            arrays["evidence_right_x"], arrays["evidence_right_y"],
            arrays["left_valid"], arrays["right_valid"],
            arrays["evidence_left_valid"], arrays["evidence_right_valid"],
            arrays["evidence_p_left"], arrays["evidence_p_right"],
            arrays["trial_start"], arrays["onset"], arrays["offset"],
            arrays["event_times_padded"], arrays["event_counts"],
            arrays["event_rate"],
        )
        _, values = jax.lax.scan(
            jax.checkpoint(scan_step), initial_carry, scan_inputs
        )
        return values
else:
    _reward_rate_value_scan_jax = None


def prepare_rw_jax_arrays(prepared):
    """Convert a prepared RW session into differentiable JAX arrays."""
    if jax is None:
        raise ImportError("Differentiable RW fitting requires jax and jaxlib")
    source = _prepare_rw_numba_arrays(prepared)
    max_events = int(np.max(source["event_counts"])) if len(
        source["event_counts"]
    ) else 0
    # Keep at least one event-time column so indexed traced branches are valid.
    padded = np.zeros((len(source["event_counts"]), max(max_events, 1)))
    for row, (start, count) in enumerate(zip(
        source["event_starts"], source["event_counts"]
    )):
        if count:
            padded[row, :count] = source["event_times"][start:start+count]
    arrays = {}
    boolean_keys = {
        "left_valid", "right_valid", "evidence_left_valid",
        "evidence_right_valid", "trial_start",
    }
    integer_keys = {"event_counts"}
    for key in (
        "left_x", "left_y", "right_x", "right_y",
        "evidence_left_x", "evidence_left_y", "evidence_right_x",
        "evidence_right_y", "left_valid", "right_valid",
        "evidence_left_valid", "evidence_right_valid", "evidence_p_left",
        "evidence_p_right", "trial_start", "onset", "offset",
        "event_counts", "event_rate",
    ):
        dtype = (
            jnp.bool_ if key in boolean_keys
            else jnp.int64 if key in integer_keys else jnp.float64
        )
        arrays[key] = jnp.asarray(source[key], dtype=dtype)
    arrays["event_times_padded"] = jnp.asarray(padded, dtype=jnp.float64)
    initial_shape = jnp.asarray(
        prepared["prior"]/np.max(prepared["prior"]), dtype=jnp.float64
    )
    maximum_shape = jnp.asarray(
        1.0/max(prepared["probability_by_threshold"].values()),
        dtype=jnp.float64,
    )
    return arrays, initial_shape, maximum_shape


def rescorla_wagner_value_arrays(
    prepared, positive_learning_rate, negative_learning_rate,
    eligibility_time_constant_sec, refractory_period_sec, *, engine="auto",
):
    """Evaluate an RW candidate directly as an ``(n_steps, 3)`` array."""
    engine = str(engine).strip().lower()
    if engine not in {"auto", "numba", "jax", "numpy"}:
        raise ValueError("RW array engine must be auto, numba, jax, or numpy")
    use_numba = engine in {"auto", "numba", "numpy"} and (
        _rw_value_only_numba_kernel is not None
    )
    if engine == "numba" and _rw_value_only_numba_kernel is None:
        raise ImportError("The Numba RW value kernel is unavailable")
    if use_numba:
        source = _prepare_rw_numba_arrays(prepared)
        initial_shape = prepared["prior"]/np.max(prepared["prior"])
        maximum_shape = 1.0/max(
            prepared["probability_by_threshold"].values()
        )
        result = _rw_value_only_numba_kernel(
            np.ascontiguousarray(initial_shape, dtype=np.float64),
            float(maximum_shape),
            source["left_x"], source["left_y"],
            source["right_x"], source["right_y"],
            source["evidence_left_x"], source["evidence_left_y"],
            source["evidence_right_x"], source["evidence_right_y"],
            source["left_valid"], source["right_valid"],
            source["evidence_left_valid"], source["evidence_right_valid"],
            source["evidence_p_left"], source["evidence_p_right"],
            source["trial_start"], source["onset"], source["offset"],
            source["event_rate"], source["event_starts"],
            source["event_counts"], source["event_times"],
            float(positive_learning_rate), float(negative_learning_rate),
            float(eligibility_time_constant_sec),
            float(refractory_period_sec),
        )
        return np.column_stack(result[:3])
    if jax is None:
        raise ImportError("JAX is required when the Numba RW kernel is absent")
    arrays, initial_shape, maximum_shape = prepare_rw_jax_arrays(prepared)
    values = _rw_value_scan_jax(
        jnp.asarray(
            (positive_learning_rate, negative_learning_rate),
            dtype=jnp.float64,
        ),
        arrays, initial_shape, maximum_shape,
        float(eligibility_time_constant_sec), float(refractory_period_sec),
    )
    values.block_until_ready()
    return np.asarray(values, dtype=float)


def _optimize_profile_learning_rates(
    objective, initial_rates, bounds, *, method="joint", maxiter=20,
    ftol=1e-5, block_cycles=2, block_xatol=1e-3, block_tol=1e-5,
    evaluation_context=None,
):
    """Optimize a two-rate profile objective jointly or one rate at a time."""
    method = str(method).strip().lower().replace("_", "-")
    aliases = {
        "joint": "joint",
        "lbfgsb": "joint",
        "l-bfgs-b": "joint",
        "block": "block-coordinate",
        "coordinate": "block-coordinate",
        "block-coordinate": "block-coordinate",
    }
    if method not in aliases:
        raise ValueError(
            "alpha_optimizer must be 'joint' or 'block-coordinate'"
        )
    method = aliases[method]
    if evaluation_context is None:
        evaluation_context = {}
    initial_rates = np.asarray(initial_rates, dtype=float)
    bounds = tuple(tuple(map(float, bound)) for bound in bounds)
    if method == "joint":
        evaluation_context.update(cycle=0, coordinate="joint")
        result = minimize(
            objective, initial_rates, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": float(ftol)},
        )
        result["optimizer_method"] = method
        result["block_cycles_completed"] = 0
        return result

    block_cycles = int(block_cycles)
    if block_cycles < 1:
        raise ValueError("alpha_block_cycles must be at least one")
    block_xatol = float(block_xatol)
    block_tol = float(block_tol)
    if not np.isfinite(block_xatol) or block_xatol <= 0:
        raise ValueError("alpha_block_xatol must be positive")
    if not np.isfinite(block_tol) or block_tol < 0:
        raise ValueError("alpha_block_tol must be nonnegative")

    current = np.asarray([
        np.clip(initial_rates[index], *bounds[index]) for index in range(2)
    ])
    evaluation_context.update(cycle=0, coordinate="initial")
    current_value = float(objective(current))
    coordinate_results = []
    converged = False
    cycles_completed = 0
    for cycle in range(1, block_cycles + 1):
        cycle_start = current_value
        for coordinate in range(2):
            evaluation_context.update(
                cycle=cycle,
                coordinate=("positive" if coordinate == 0 else "negative"),
            )
            fixed = current.copy()

            def scalar_objective(value):
                proposal = fixed.copy()
                proposal[coordinate] = float(value)
                return float(objective(proposal))

            scalar_result = minimize_scalar(
                scalar_objective, method="bounded", bounds=bounds[coordinate],
                options={
                    "maxiter": int(maxiter), "xatol": block_xatol,
                },
            )
            # Bounded scalar search does not guarantee evaluation of either
            # endpoint, which matters when a learning rate is boundary-bound.
            choices = [
                (float(scalar_result.x), float(scalar_result.fun)),
                (fixed[coordinate], scalar_objective(fixed[coordinate])),
                (bounds[coordinate][0], scalar_objective(bounds[coordinate][0])),
                (bounds[coordinate][1], scalar_objective(bounds[coordinate][1])),
            ]
            coordinate_value, current_value = min(
                choices, key=lambda item: item[1]
            )
            current[coordinate] = coordinate_value
            coordinate_results.append(scalar_result)
        cycles_completed = cycle
        improvement = cycle_start-current_value
        if improvement >= 0 and improvement <= block_tol:
            converged = True
            break
    success = converged or all(result.success for result in coordinate_results)
    return OptimizeResult(
        x=current,
        fun=current_value,
        success=bool(success),
        message=(
            "Block-coordinate profile converged"
            if converged else "Block-coordinate cycle limit reached"
        ),
        nit=cycles_completed,
        nfev=int(sum(result.nfev for result in coordinate_results)),
        optimizer_method=method,
        block_cycles_completed=cycles_completed,
    )


def _plot_map_marker(axis, x, y, *, markersize=11, label="MAP center"):
    """Draw a cyan MAP '+' with a black halo for contrast on heatmaps."""
    line, = axis.plot(
        x, y, "+", color=MAP_MARKER_COLOR, ms=markersize, mew=2.2,
        label=label, zorder=8,
    )
    line.set_path_effects([
        path_effects.Stroke(linewidth=4.2, foreground="black"),
        path_effects.Normal(),
    ])
    return line


def _reward_sigma_px(source):
    """Return the session reward-field SD in pixels when available."""
    if isinstance(source, dict):
        try:
            direct = float(source.get("reward_sigma_px", np.nan))
        except (TypeError, ValueError):
            direct = np.nan
        if np.isfinite(direct) and direct > 0:
            return direct
        steps = source.get("steps")
    else:
        steps = source
    if not isinstance(steps, pd.DataFrame) or "reward_sigma_px" not in steps:
        return np.nan
    values = steps["reward_sigma_px"].to_numpy(dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if values.size else np.nan


def _plot_reward_marker(axis, center, *, radius_px=np.nan, label="true center"):
    """Draw the reward center and its dashed one-SD reward-field circle."""
    center = np.asarray(center, dtype=float).reshape(-1)
    if center.size < 2 or not np.all(np.isfinite(center[:2])):
        return
    axis.plot(
        center[0], center[1], "+", color="#00A65A", ms=12, mew=2.5,
        linestyle="none", label=label, zorder=7,
    )
    if np.isfinite(radius_px) and radius_px > 0:
        axis.add_patch(plt.Circle(
            center[:2], radius_px, fill=False, edgecolor="#00A65A",
            linestyle="--", linewidth=1.6, alpha=0.95,
            label="reward field (1 SD)", zorder=6,
        ))


def _rewarded_target_location(event):
    """Infer the target location associated with one reward event."""
    def point(prefix):
        values = np.asarray([
            event.get(f"{prefix}_x_px", np.nan),
            event.get(f"{prefix}_y_px", np.nan),
        ], dtype=float)
        return values if np.all(np.isfinite(values)) else None

    left = point("t_left")
    right = point("t_right")
    if left is None:
        return right
    if right is None:
        return left
    gaze = point("gaze")
    if gaze is None:
        return None
    return (
        right if np.linalg.norm(gaze-right) < np.linalg.norm(gaze-left)
        else left
    )


def _attach_sm3_derived_predictions(
    steps, predictions_path, block, outcome_state_estimate
):
    """Attach held-out sensory SDs and retrospective event posteriors."""
    sensory_columns = ("sensory_sd_TLeft_deg", "sensory_sd_TRight_deg")
    switch_column = f"{outcome_state_estimate}_pSwitchGivenTracking"
    xi_suffixes = (
        "xiTLeftTLeft", "xiTLeftTRight",
        "xiTRightTLeft", "xiTRightTRight",
        "xiTLeftNonTracking", "xiTRightNonTracking",
        "xiNonTrackingTLeft", "xiNonTrackingTRight",
        "xiNonTrackingNonTracking",
    )
    xi_columns = tuple(
        f"{outcome_state_estimate}_{value}" for value in xi_suffixes
    )
    latency_column = "sensorimotor_latency_ms"
    columns = (*sensory_columns, latency_column, switch_column, *xi_columns)
    prediction_table = pd.read_csv(predictions_path)
    from sm3_exports import derived_columns_missing
    if derived_columns_missing(prediction_table, columns):
        fit_stem = Path(predictions_path).stem
        if fit_stem.endswith("_predictions"):
            fit_stem = fit_stem[:-len("_predictions")]
        fit_path = (
            Path(predictions_path).parent.parent / "fits"
            / (fit_stem + ".joblib")
        )
        if not fit_path.exists():
            raise FileNotFoundError(
                "The prediction CSV predates derived SM3 export and its matching "
                f"fit file was not found: {fit_path}"
            )
        try:
            import importlib
            import joblib
            import sm3_day
        except ImportError as exc:
            raise RuntimeError(
                "Reconstructing held-out SM3 quantities requires joblib "
                "and sm3_day"
            ) from exc
        sm3_day = importlib.reload(sm3_day)
        saved = load_joblib_portable(fit_path)
        from sm3_exports import complete_prediction_rows
        prediction_table = complete_prediction_rows(saved)
    trial_column = "trial_no" if "trial_no" in prediction_table else "trial"
    if "block" in prediction_table:
        prediction_table = prediction_table.loc[
            prediction_table["block"].astype(int) == int(block)
        ]
    aligned = prediction_table[
        [trial_column, "step", *columns]
    ].rename(columns={
        trial_column: "trial",
        latency_column: "sm3_sensorimotor_latency_ms",
        switch_column: "choice_p_switch_given_tracking",
        xi_columns[0]: "choice_xi_LL",
        xi_columns[1]: "choice_xi_LR",
        xi_columns[2]: "choice_xi_RL",
        xi_columns[3]: "choice_xi_RR",
        xi_columns[4]: "choice_xi_LN",
        xi_columns[5]: "choice_xi_RN",
        xi_columns[6]: "choice_xi_NL",
        xi_columns[7]: "choice_xi_NR",
        xi_columns[8]: "choice_xi_NN",
    })
    aligned["trial"] = np.rint(aligned["trial"]).astype(int)
    aligned["step"] = np.rint(aligned["step"]).astype(int)
    if aligned.duplicated(["trial", "step"]).any():
        raise ValueError("Derived SM3 predictions have duplicate trial/step rows")
    return steps.merge(
        aligned, on=["trial", "step"], how="left", validate="one_to_one"
    )


def _attach_sm3_history_predictions(steps, predictions_path, block, predictor_state_estimate):
    """Fill rejected-block learning inputs only; never create transition outcomes.

    The separate sidecar is derived from saved population SM3 parameters, not
    fitted to the rejected block. Original CV/control states are immutable.
    """
    choices = ("choice_p_left", "choice_p_right", "choice_p_nontracking")
    target_num = pd.to_numeric(steps.get("target_num", pd.Series(2, index=steps.index)), errors="coerce")
    missing = ~np.all(np.isfinite(steps.loc[:, choices].to_numpy(float)), axis=1)
    if not np.any(target_num.eq(2).to_numpy() & missing):
        return steps, {"method": "not_needed", "n_attached_steps": 0}
    from sm3_exports import load_learning_history_predictions
    table, provenance = load_learning_history_predictions(predictions_path, auto_generate=True)
    if table.empty:
        return steps, {**provenance, "n_attached_steps": 0}
    table = table.loc[pd.to_numeric(table.block, errors="raise").eq(int(block))].copy()
    if table.empty:
        return steps, {**provenance, "n_attached_steps": 0}
    if predictor_state_estimate not in {"filtered", "predictive"}:
        raise ValueError("History-only SM3 evidence is causal; select predictor_state_estimate='filtered' "
                         "or 'predictive'. Smoothed states remain available for retained transition outcomes only.")
    trial = "trial_no" if "trial_no" in table else "trial"
    renamed = table.rename(columns={trial: "trial"})
    for key in ("trial", "step"):
        values = pd.to_numeric(renamed[key], errors="raise").to_numpy(float)
        if np.any(~np.isfinite(values)) or np.any(values != np.floor(values)):
            raise ValueError("History-only SM3 trial/step keys must be finite integers")
        renamed[key] = values.astype(int)
    if renamed.duplicated(["trial", "step"]).any():
        raise ValueError("Duplicate history-only SM3 trial/step rows")
    source_columns = [f"{predictor_state_estimate}_{name}" for name in ("pTLeft", "pTRight", "pNonTracking")]
    canonical = [
        "sm3_history_mean_left_x_deg", "sm3_history_mean_left_y_deg",
        "sm3_history_mean_right_x_deg", "sm3_history_mean_right_y_deg",
        "sm3_history_sd_left_deg", "sm3_history_sd_right_deg",
        "sm3_history_target_left_x_deg", "sm3_history_target_left_y_deg",
        "sm3_history_target_right_x_deg", "sm3_history_target_right_y_deg",
        "sm3_history_observed", "sm3_history_only",
        "sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sensorimotor_latency_ms",
    ]
    required = source_columns + canonical
    absent = set(required)-set(renamed)
    if absent:
        raise ValueError("History-only SM3 sidecar lacks canonical inputs: "+", ".join(sorted(absent)))
    if not renamed.sm3_history_only.fillna(False).eq(True).all():
        raise ValueError("A learning-history sidecar must contain history-only rows exclusively")
    extra = [key for key in ("fold", "prediction_role", "parameter_source") if key in renamed]
    renamed = renamed[["trial", "step", *required, *extra]].copy()
    renamed.columns = [key if key in ("trial", "step") else "_history_join_"+key for key in renamed]
    output = steps.merge(renamed, on=["trial", "step"], how="left", validate="one_to_one", sort=False)
    attached = output._history_join_sm3_history_only.fillna(False).to_numpy(bool)
    if np.any(attached & ~missing):
        raise ValueError("History-only inference overlaps existing CV/control state estimates; refusing to overwrite them")
    if np.any(attached & ~target_num.eq(2).to_numpy()):
        raise ValueError("History-only two-target inference overlaps a one-target trial")
    observed = output._history_join_sm3_history_observed.fillna(False).to_numpy(bool)
    probabilities = output[["_history_join_"+name for name in source_columns]].to_numpy(float)
    valid = attached & observed
    if (np.any(~np.isfinite(probabilities[valid])) or np.any(probabilities[valid] < -1e-8)
            or np.any(probabilities[valid] > 1+1e-8)
            or not np.allclose(probabilities[valid].sum(axis=1), 1., rtol=0., atol=1e-6)):
        raise ValueError("History-only SM3 probabilities must be finite and sum to one on observed rows")
    for j, name in enumerate(choices):
        output.loc[valid, name] = probabilities[valid, j]
    for key in canonical:
        if key not in output:
            output[key] = False if key in ("sm3_history_only", "sm3_history_observed") else np.nan
        source = "_history_join_"+key
        output.loc[attached, key] = output.loc[attached, source].to_numpy()
    output.loc[attached, "sm3_sensorimotor_latency_ms"] = output.loc[attached, "_history_join_sensorimotor_latency_ms"].to_numpy()
    if "vl_score_mask" not in output: output["vl_score_mask"] = True
    output.loc[attached, "vl_score_mask"] = False
    for key in extra:
        name = "sm3_history_"+key
        if name not in output: output[name] = None
        output.loc[attached, name] = output.loc[attached, "_history_join_"+key].to_numpy()
    output = output.drop(columns=[key for key in output if key.startswith("_history_join_")])
    return output, {**provenance, "n_attached_steps": int(valid.sum()),
                    "n_attached_trials": int(output.loc[valid, "trial"].nunique())}


def _normalize_animal(animal):
    aliases = {
        "ka": "kaki", "kaki": "kaki",
        "ly": "lychee", "lychee": "lychee",
    }
    key = str(animal).strip().lower()
    if key not in aliases:
        raise ValueError("ANIMAL must be ka/kaki or ly/lychee")
    return aliases[key]


def _trial_filter(table, trial_from, trial_to):
    output = table.copy()
    if trial_from is not None:
        output = output.loc[output["trial"] >= int(trial_from)]
    if trial_to is not None:
        output = output.loc[output["trial"] <= int(trial_to)]
    return output.reset_index(drop=True)


def reward_refractory_period_sec(data, fallback=0.25):
    """Return the programmed reward duration for a session or dataset.

    The refractory interval is read from ``ex.exp.CoPs.rew.duration`` via the
    ``reward_duration_sec`` column created by :mod:`rewlearn`. Across-session
    datasets must have one common duration because the current fit API uses a
    shared task refractory interval. ``fallback`` supports older cached inputs
    that predate the exported duration.
    """
    sessions = data.get("sessions") if isinstance(data, dict) else None
    sessions = list(sessions) if sessions is not None else [data]
    durations = []
    for session in sessions:
        trials = session.get("trials") if isinstance(session, dict) else None
        if trials is not None and "reward_duration_sec" in trials:
            values = np.asarray(trials["reward_duration_sec"], dtype=float)
            values = values[np.isfinite(values) & (values >= 0)]
            durations.extend(values.tolist())
            continue
        if isinstance(session, dict) and session.get("ex") is not None:
            value = float(rewlearn._session_reward_duration(session["ex"]))
            if np.isfinite(value) and value >= 0:
                durations.append(value)
    if not durations:
        value = float(fallback)
        if not np.isfinite(value) or value < 0:
            raise ValueError("fallback refractory duration must be nonnegative")
        return value
    unique = np.unique(np.round(np.asarray(durations, dtype=float), 9))
    if unique.size != 1:
        raise ValueError(
            "Loaded blocks have different ex.exp.CoPs.rew.duration values: "
            + ", ".join(f"{value:g}" for value in unique)
        )
    return float(unique[0])


def load_value_session(
    data_root,
    prediction_root,
    animal,
    date_from,
    date_to,
    *,
    session=1,
    trial_from=None,
    trial_to=None,
    model_type="sm3",
    predictor_state_estimate="filtered",
    outcome_state_estimate="smoothed",
    state_estimate=None,
    force_gaze_export=False,
    source_folder="experimental",
    internal_block=None,
    prediction_block=None,
    reward_session=None,
):
    """Load one session, reward onsets, steps, and held-out HMM states.

    ``DATE_FROM`` and ``DATE_TO`` use the standard shorthand-date parser. This
    first notebook intentionally requires them to resolve to the same day.

    Predictor states default to filtered probabilities so reward evidence at
    time t uses only gaze available through t. Retrospective event outcomes
    default to smoothed pairwise posteriors for the best offline labeling of
    switches, acquisitions, and losses. ``state_estimate`` is a compatibility
    alias: when supplied, it sets both selectors to the same value.
    """
    animal = _normalize_animal(animal)
    date_from = sessionio.normalize_date(date_from)
    date_to = date_from if date_to in (None, "") else sessionio.normalize_date(date_to)
    if date_from != date_to:
        raise ValueError(
            "0.2.1 currently fits one day/session; set DATE_FROM == DATE_TO"
        )
    if session is None:
        raise ValueError("SESSION must select one chronological block for now")
    session = int(session)
    model_type = str(model_type).strip().lower()
    if model_type not in {"sm", "sm3"}:
        raise ValueError("MODEL_TYPE must be 'sm' or 'sm3'")
    if state_estimate is not None:
        predictor_state_estimate = state_estimate
        outcome_state_estimate = state_estimate
    valid_state_estimates = {"predictive", "filtered", "smoothed"}
    predictor_state_estimate = str(predictor_state_estimate).strip().lower()
    outcome_state_estimate = str(outcome_state_estimate).strip().lower()
    if predictor_state_estimate not in valid_state_estimates:
        raise ValueError(
            "predictor_state_estimate must be predictive, filtered, or smoothed"
        )
    if outcome_state_estimate not in valid_state_estimates:
        raise ValueError(
            "outcome_state_estimate must be predictive, filtered, or smoothed"
        )

    # Use sessionio explicitly for canonical chronological block selection.
    expected_path = sessionio.select_session_file(
        data_root, animal, date_from, session, source_folder=source_folder
    )
    reward = reward_session
    if reward is None:
        reward = rewlearn.load_reward_session(
            data_root,
            animal,
            date_from,
            session,
            force_gaze_export=force_gaze_export,
            source_folder=source_folder,
        )
    if Path(reward["path"]).resolve() != Path(expected_path).resolve():
        raise RuntimeError("sessionio and reward loader selected different files")

    if internal_block is not None:
        internal_block = int(internal_block)
        reward = dict(reward)
        for table_name in ("trials", "events", "steps"):
            table = reward[table_name]
            if "joint_block" not in table:
                raise KeyError(
                    f"{table_name} has no joint_block column for reward-switch "
                    "partitioning"
                )
            reward[table_name] = table.loc[
                pd.to_numeric(table["joint_block"], errors="coerce").eq(
                    internal_block
                )
            ].copy()
        if reward["steps"].empty:
            raise ValueError(f"jointBlockIdx={internal_block} has no target steps")
    prediction_block = (
        int(prediction_block) if prediction_block is not None
        else int(internal_block) if internal_block is not None
        else session
    )
    predictions_path = find_state_predictions(
        prediction_root, animal, date_from, model=model_type
    )
    trials = reward["trials"].copy()
    events = reward["events"].copy()
    steps = reward["steps"].copy()
    if steps.empty:
        raise ValueError("No target steps remain after the trial filter")
    steps = rewlearn.attach_hmm_target_probabilities(
        steps,
        predictions_path,
        block=prediction_block,
        probability=predictor_state_estimate,
    )
    if model_type == "sm3":
        steps = _attach_sm3_derived_predictions(
            steps, predictions_path, prediction_block, outcome_state_estimate
        )
        steps, history_provenance = _attach_sm3_history_predictions(
            steps, predictions_path, prediction_block, predictor_state_estimate
        )
    else:
        history_provenance = {"method": "not_applicable", "n_attached_steps": 0}
    if internal_block is not None:
        # Prediction joins use the original file-level trial indices.  After
        # those joins, expose block-local trial numbers so learning time starts
        # at one after every reward-location jump.
        for table in (trials, events, steps):
            if "joint_block_trial" not in table:
                raise KeyError("joint_block_trial is required for block-local time")
            table["source_trial"] = table["trial"].to_numpy(copy=True)
            table["trial"] = pd.to_numeric(
                table["joint_block_trial"], errors="raise"
            ).astype(int)
    trials = _trial_filter(trials, trial_from, trial_to)
    events = _trial_filter(events, trial_from, trial_to)
    steps = _trial_filter(steps, trial_from, trial_to)
    if steps.empty:
        raise ValueError("No target steps remain after the trial filter")
    probability_columns = (
        "choice_p_left", "choice_p_right", "choice_p_nontracking"
    )
    has_probabilities = np.all(np.isfinite(
        steps.loc[:, probability_columns].to_numpy(dtype=float)
    ), axis=1)
    steps["hmm_probability_available"] = has_probabilities
    summary = dict(reward["summary"])
    summary.update({
        "n_selected_trials": int(steps["trial"].nunique()),
        "n_selected_steps": int(len(steps)),
        "n_selected_reward_events": int(len(events)),
        "n_hmm_probability_steps": int(np.sum(has_probabilities)),
        "n_history_only_steps": int(steps.get("sm3_history_only", pd.Series(False, index=steps.index)).fillna(False).sum()),
    })
    return {
        "schema": "value-learning-session-v1",
        "animal": animal,
        "date": date_from,
        "session": session,
        "source_folder": str(source_folder),
        "internal_block": internal_block,
        "prediction_block": prediction_block,
        "model_type": model_type,
        "state_estimate": predictor_state_estimate,
        "predictor_state_estimate": predictor_state_estimate,
        "outcome_state_estimate": outcome_state_estimate,
        "path": Path(reward["path"]),
        "predictions_path": Path(predictions_path),
        "sm3_history_provenance": history_provenance,
        "gaze_export_path": reward["gaze_export_path"],
        "ex": reward["ex"],
        "trials": trials,
        "events": events,
        "steps": steps,
        "summary": summary,
        "selection": {
            "trial_from": trial_from,
            "trial_to": trial_to,
        },
    }


def _belief_grid(ex, reward_steps, grid_shape, prior_mean_px, prior_sd_deg):
    reward_rect = rewlearn._reward_map_rect(ex)
    n_grid = rewlearn._square_grid_size(grid_shape)
    x_axis = np.linspace(reward_rect[0], reward_rect[2], n_grid)
    y_axis = np.linspace(reward_rect[1], reward_rect[3], n_grid)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    if prior_mean_px is None:
        prior_mean_px = np.asarray([
            (reward_rect[0] + reward_rect[2]) / 2,
            (reward_rect[1] + reward_rect[3]) / 2,
        ])
    else:
        prior_mean_px = np.asarray(prior_mean_px, dtype=float).reshape(-1)
    if prior_mean_px.size != 2 or not np.all(np.isfinite(prior_mean_px)):
        raise ValueError("prior_mean_px must contain finite [x, y]")
    px_per_degree = float(np.nanmedian(
        reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        / reward_steps["reward_sigma_deg"].to_numpy(dtype=float)
    ))
    prior_sd_px = float(prior_sd_deg) * px_per_degree
    if not np.isfinite(prior_sd_px) or prior_sd_px <= 0:
        raise ValueError("prior_sd_deg must resolve to a positive pixel SD")
    prior = np.exp(-0.5 * (
        ((grid_x - prior_mean_px[0]) / prior_sd_px) ** 2
        + ((grid_y - prior_mean_px[1]) / prior_sd_px) ** 2
    ))
    prior /= np.sum(prior)
    return x_axis, y_axis, grid_x, grid_y, prior, prior_mean_px, px_per_degree


def build_no_learning_belief(
    ex,
    reward_steps,
    reward_events,
    *,
    grid_shape=61,
    prior_mean_px=None,
    prior_sd_deg=12.0,
    store_reward_event_snapshots=False,
):
    """Construct the fixed-prior, no-learning reward-center baseline."""
    if reward_steps.empty:
        raise ValueError("reward_steps is empty")
    grid_shape = rewlearn._square_grid_size(grid_shape)
    (
        x_axis, y_axis, grid_x, grid_y, prior, prior_mean_px, px_per_degree
    ) = _belief_grid(
        ex, reward_steps, grid_shape, prior_mean_px, prior_sd_deg
    )
    moments = rewlearn._belief_moments(prior, grid_x, grid_y)
    prior_map_index = int(np.nanargmax(prior))
    prior_map_x_px = float(grid_x.ravel()[prior_map_index])
    prior_map_y_px = float(grid_y.ravel()[prior_map_index])
    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    )
    output_rows = []
    cumulative_events = 0
    for row in ordered.itertuples(index=False):
        sigma = float(row.reward_sigma_px)
        left_kernel = rewlearn._grid_kernel(
            grid_x, grid_y, (row.t_left_x_px, row.t_left_y_px), sigma
        )
        right_kernel = rewlearn._grid_kernel(
            grid_x, grid_y, (row.t_right_x_px, row.t_right_y_px), sigma
        )
        value_left = (
            float(np.sum(prior * left_kernel))
            if left_kernel is not None else np.nan
        )
        value_right = (
            float(np.sum(prior * right_kernel))
            if right_kernel is not None else np.nan
        )
        output_rows.append({
            **row._asdict(),
            "belief_value_left": value_left,
            "belief_value_right": value_right,
            "belief_value_delta_left_minus_right": value_left - value_right,
            "belief_mean_x_px": moments[0],
            "belief_mean_y_px": moments[1],
            "belief_map_x_px": prior_map_x_px,
            "belief_map_y_px": prior_map_y_px,
            "belief_sd_x_px": moments[2],
            "belief_sd_y_px": moments[3],
            "belief_cov_xy_px2": moments[4],
            "belief_entropy": moments[5],
            "cumulative_reward_events_before_step": cumulative_events,
        })
        cumulative_events += int(row.reward_event_count_in_step)

    true_centers = reward_steps[
        ["reward_center_x_px", "reward_center_y_px"]
    ].dropna().drop_duplicates().to_numpy(dtype=float)
    true_center = true_centers[0] if true_centers.shape[0] == 1 else None
    snapshot_rows = []
    snapshot_beliefs = []
    trial_values = sorted(ordered["trial"].astype(int).unique())
    phases = [(trial_values[0], "initial")] + [
        (trial, "trial_end") for trial in trial_values
    ]
    for trial, phase in phases:
        record = {
            "trial": int(trial),
            "phase": phase,
            "cumulative_reward_events": int(
                np.sum(reward_events["trial"].to_numpy(dtype=int) <= int(trial))
                if phase == "trial_end" else 0
            ),
            "belief_mean_x_px": moments[0],
            "belief_mean_y_px": moments[1],
            "belief_map_x_px": prior_map_x_px,
            "belief_map_y_px": prior_map_y_px,
            "belief_sd_x_px": moments[2],
            "belief_sd_y_px": moments[3],
            "belief_cov_xy_px2": moments[4],
            "belief_entropy": moments[5],
        }
        if true_center is not None:
            record["belief_error_px"] = float(np.hypot(
                moments[0] - true_center[0], moments[1] - true_center[1]
            ))
            record["belief_error_deg"] = (
                record["belief_error_px"] / px_per_degree
            )
            record["belief_map_error_px"] = float(np.hypot(
                prior_map_x_px - true_center[0],
                prior_map_y_px - true_center[1],
            ))
            record["belief_map_error_deg"] = (
                record["belief_map_error_px"] / px_per_degree
            )
        snapshot_rows.append(record)
        snapshot_beliefs.append(prior.copy())
    reward_snapshot_rows = []
    reward_snapshot_beliefs = []
    if bool(store_reward_event_snapshots):
        ordered_events = reward_events.sort_values(
            ["trial", "reward_time_abs"], kind="stable"
        ) if not reward_events.empty else reward_events
        event_in_session = 0
        events_by_trial = {
            int(trial): group
            for trial, group in ordered_events.groupby("trial", sort=True)
        } if not ordered_events.empty else {}
        for trial, trial_steps in ordered.groupby("trial", sort=True):
            first = trial_steps.iloc[0]
            for phase in ("pre_reward", "post_reward"):
                reward_snapshot_rows.append({
                    "trial": int(trial), "step": int(first["step"]),
                    "event_in_trial": 0,
                    "event_in_session": int(event_in_session),
                    "reward_time_abs": float(first["step_onset_abs"]),
                    "phase": phase,
                })
                reward_snapshot_beliefs.append(prior.copy())
            trial_events = events_by_trial.get(int(trial), pd.DataFrame())
            for event_in_trial, event in enumerate(
                trial_events.itertuples(index=False), start=1
            ):
                event_in_session += 1
                for phase in ("pre_reward", "post_reward"):
                    reward_snapshot_rows.append({
                        "trial": int(trial), "step": int(event.step),
                        "event_in_trial": int(event_in_trial),
                        "event_in_session": int(event_in_session),
                        "reward_time_abs": float(event.reward_time_abs),
                        "phase": phase,
                    })
                    reward_snapshot_beliefs.append(prior.copy())
    return {
        "schema": "no-learning-reward-belief-v1",
        "name": "no_learning",
        "steps": pd.DataFrame(output_rows),
        "events": reward_events.copy(),
        "snapshots": pd.DataFrame(snapshot_rows),
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "reward_event_snapshots": pd.DataFrame(reward_snapshot_rows),
        "reward_event_snapshot_beliefs": np.asarray(
            reward_snapshot_beliefs
        ),
        "x_axis_px": x_axis,
        "y_axis_px": y_axis,
        "prior": prior,
        "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "parameters": {
            "grid_shape": grid_shape,
            "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "prior_sd_px": float(prior_sd_deg) * px_per_degree,
            "px_per_degree": px_per_degree,
            "forgetting": 0.0,
            "learning": False,
        },
        "n_belief_updates": 0,
    }


def estimate_rw_initial_reward_probabilities(
    session_data, *, fast_iri_quantile=0.10, min_intervals=20,
):
    """Estimate threshold-specific upper-envelope reward-onset probabilities.

    The estimate uses a low, but robust, quantile of within-trial inter-reward
    intervals for each programmed threshold. It is converted to a probability
    over the median displayed-step duration. If too few intervals are
    available, the condition's overall event rate supplies a conservative
    fallback. The absolute minimum IRI is reported but never used.
    """
    steps = session_data["steps"]
    events = session_data["events"]
    quantile = float(fast_iri_quantile)
    min_intervals = int(min_intervals)
    if not 0 < quantile < .5:
        raise ValueError("fast_iri_quantile must be between zero and 0.5")
    if min_intervals < 1:
        raise ValueError("min_intervals must be positive")
    duration = steps["step_duration_sec"].to_numpy(dtype=float)
    duration = duration[np.isfinite(duration) & (duration > 0)]
    if len(duration) == 0:
        raise ValueError("No positive step durations are available")
    reference_step_sec = float(np.median(duration))
    rows = []
    for threshold, condition_steps in steps.groupby(
        "reward_threshold", sort=True
    ):
        trials = condition_steps["trial"].astype(int).unique()
        intervals = []
        for trial in trials:
            times = events.loc[
                events["trial"].astype(int) == int(trial), "reward_time_abs"
            ].to_numpy(dtype=float)
            times = np.sort(times[np.isfinite(times)])
            if len(times) > 1:
                intervals.extend(np.diff(times).tolist())
        intervals = np.asarray(intervals, dtype=float)
        intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
        exposure_sec = float(np.nansum(
            condition_steps["step_duration_sec"].to_numpy(dtype=float)
        ))
        event_count = int(np.nansum(
            condition_steps["reward_event_count_in_step"].to_numpy(dtype=float)
        ))
        overall_rate = event_count/exposure_sec if exposure_sec > 0 else np.nan
        overall_probability = (
            float(-np.expm1(-overall_rate*reference_step_sec))
            if np.isfinite(overall_rate) else np.nan
        )
        if len(intervals) >= min_intervals:
            fast_iri = float(np.quantile(intervals, quantile))
            probability = float(-np.expm1(-reference_step_sec/fast_iri))
            method = f"IRI q{100*quantile:g}"
        elif np.isfinite(overall_probability):
            fast_iri = np.nan
            probability = overall_probability
            method = "overall-rate fallback"
        else:
            raise ValueError(
                f"Cannot estimate an initial probability for threshold {threshold}"
            )
        rows.append({
            "reward_threshold": float(threshold),
            "n_trials": int(len(trials)),
            "n_reward_events": event_count,
            "n_within_trial_intervals": int(len(intervals)),
            "reference_step_sec": reference_step_sec,
            "fast_iri_quantile": quantile,
            "fast_iri_sec": fast_iri,
            "minimum_iri_sec": (
                float(np.min(intervals)) if len(intervals) else np.nan
            ),
            "overall_reward_probability": overall_probability,
            "initial_reward_probability": probability,
            "method": method,
        })
    table = pd.DataFrame(rows)
    probabilities = dict(zip(
        table["reward_threshold"].astype(float),
        table["initial_reward_probability"].astype(float),
    ))
    return table, probabilities


def _normalize_reward_model(value):
    value = str(value).strip().lower().replace("_", "-")
    aliases = {
        "task-informed": "task-informed", "model-based": "task-informed",
        "informed": "task-informed", "model-free": "model-free",
        "point-reward": "model-free",
    }
    if value not in aliases:
        raise ValueError("reward_model must be 'task-informed' or 'model-free'")
    return aliases[value]


def _center_evidence_components(row, px_per_degree, reward_model="task-informed"):
    """Return the common target-mixture evidence for a candidate center.

    Each target contributes its filtered tracking probability and a Gaussian
    center likelihood whose covariance is the sum of the physical reward-field
    covariance and the SM3 target-position sensory covariance.  The returned
    mass is deliberately not renormalized: missing/non-tracking probability
    therefore weakens evidence for both learners.
    """
    probabilities = np.asarray((
        getattr(row, "choice_p_left", np.nan),
        getattr(row, "choice_p_right", np.nan),
    ), dtype=float)
    probabilities = np.where(np.isfinite(probabilities), probabilities, 0.0)
    probabilities = np.maximum(probabilities, 0.0)
    total = float(np.sum(probabilities))
    if total > 1.0:
        probabilities /= total
    positions = np.asarray((
        (row.t_left_x_px, row.t_left_y_px),
        (row.t_right_x_px, row.t_right_y_px),
    ), dtype=float)
    sensory_sd_deg = np.asarray((
        getattr(row, "sensory_sd_TLeft_deg", np.nan),
        getattr(row, "sensory_sd_TRight_deg", np.nan),
    ), dtype=float)
    sensory_sd_px = np.where(
        np.isfinite(sensory_sd_deg) & (sensory_sd_deg > 0),
        sensory_sd_deg*float(px_per_degree), 0.0,
    )
    reward_model = _normalize_reward_model(reward_model)
    reward_sigma_px = float(row.reward_sigma_px)
    reward_variance = reward_sigma_px**2 if reward_model == "task-informed" else 0.0
    variances = np.maximum(reward_variance+sensory_sd_px**2, 1e-6)
    valid = (
        (probabilities > 0) & np.all(np.isfinite(positions), axis=1)
        & np.isfinite(variances) & (variances > 0)
    )
    probabilities = np.where(valid, probabilities, 0.0)
    return probabilities, positions, variances, valid


def _normalized_gaussian_factor(axis, center, variance):
    factor = np.exp(-.5*(np.asarray(axis, dtype=float)-float(center))**2/variance)
    total = float(np.sum(factor))
    if not np.isfinite(total) or total <= 0:
        return None
    return factor/total


def _prepare_rw_numba_arrays(prepared):
    """Convert an RW preparation cache to contiguous arrays once per session."""
    cached = prepared.get("_numba_arrays")
    if cached is not None:
        return cached
    ordered = prepared["ordered"]
    n_rows = len(ordered)
    trials = ordered["trial"].to_numpy(dtype=np.int64)
    trial_start = np.empty(n_rows, dtype=np.bool_)
    trial_start[0] = True
    trial_start[1:] = trials[1:] != trials[:-1]
    onset = ordered["step_onset_abs"].to_numpy(dtype=np.float64)
    offset = ordered["step_offset_abs"].to_numpy(dtype=np.float64)
    thresholds = ordered["reward_threshold"].to_numpy(dtype=np.float64)
    event_rates = prepared["event_rate_by_threshold"]
    event_rate = np.empty(n_rows, dtype=np.float64)
    for row_index, threshold in enumerate(thresholds):
        key = min(event_rates, key=lambda value: abs(value-threshold))
        if not np.isclose(key, threshold):
            raise ValueError(f"No RW event-rate scale for threshold {threshold:g}")
        event_rate[row_index] = float(event_rates[key])

    event_starts = np.empty(n_rows, dtype=np.int64)
    event_counts = np.empty(n_rows, dtype=np.int64)
    flattened_events = []
    event_position = 0
    event_lookup = prepared["event_lookup"]
    steps = ordered["step"].to_numpy(dtype=np.int64)
    for row_index, (trial, step) in enumerate(zip(trials, steps)):
        key = (int(trial), int(step))
        events = np.asarray(event_lookup.get(key, ()), dtype=np.float64)
        event_starts[row_index] = event_position
        event_counts[row_index] = len(events)
        flattened_events.extend(events.tolist())
        event_position += len(events)
    event_times = np.asarray(flattened_events, dtype=np.float64)

    factors = prepared["kernel_factors"]
    cached = {
        "left_x": np.ascontiguousarray(factors["left_x"], dtype=np.float64),
        "left_y": np.ascontiguousarray(factors["left_y"], dtype=np.float64),
        "right_x": np.ascontiguousarray(factors["right_x"], dtype=np.float64),
        "right_y": np.ascontiguousarray(factors["right_y"], dtype=np.float64),
        "evidence_left_x": np.ascontiguousarray(
            factors["evidence_left_x"], dtype=np.float64),
        "evidence_left_y": np.ascontiguousarray(
            factors["evidence_left_y"], dtype=np.float64),
        "evidence_right_x": np.ascontiguousarray(
            factors["evidence_right_x"], dtype=np.float64),
        "evidence_right_y": np.ascontiguousarray(
            factors["evidence_right_y"], dtype=np.float64),
        "left_valid": np.ascontiguousarray(factors["left_valid"], dtype=np.bool_),
        "right_valid": np.ascontiguousarray(factors["right_valid"], dtype=np.bool_),
        "evidence_left_valid": np.ascontiguousarray(
            factors["evidence_left_valid"], dtype=np.bool_),
        "evidence_right_valid": np.ascontiguousarray(
            factors["evidence_right_valid"], dtype=np.bool_),
        "evidence_p_left": np.ascontiguousarray(
            factors["evidence_p_left"], dtype=np.float64),
        "evidence_p_right": np.ascontiguousarray(
            factors["evidence_p_right"], dtype=np.float64),
        "trial_start": np.ascontiguousarray(trial_start),
        "onset": np.ascontiguousarray(onset),
        "offset": np.ascontiguousarray(offset),
        "event_rate": np.ascontiguousarray(event_rate),
        "event_starts": np.ascontiguousarray(event_starts),
        "event_counts": np.ascontiguousarray(event_counts),
        "event_times": np.ascontiguousarray(event_times),
    }
    prepared["_numba_arrays"] = cached
    return cached


def build_rescorla_wagner_belief(
    ex,
    reward_steps,
    reward_events,
    *,
    grid_shape=61,
    prior_mean_px=None,
    prior_sd_deg=12.0,
    learning_rate=0.05,
    negative_learning_rate=0.005,
    eligibility_time_constant_sec=0.9,
    refractory_period_sec=0.25,
    initial_reward_probability="estimate_by_threshold",
    store_steps=True,
    store_snapshot_beliefs=True,
    store_belief_diagnostics=True,
    store_reward_event_snapshots=False,
    value_only=False,
    prepared=None,
    return_prepared=False,
    engine="auto",
    reward_model="task-informed",
):
    """Build a causal continuous-time RW field with an eligibility trace.

    A decaying trace integrates the common center-evidence field q_t(c): a
    filtered-probability mixture of target-centered Gaussians whose variance
    combines SM3 sensory uncertainty with the fixed physical reward width.
    Reward and omission prediction errors use separate learning
    rates. Between onsets, negative evidence is proportional to elapsed time
    and predicted event intensity. After each onset the trace is reset and no
    trace or negative evidence is accumulated during the refractory period.
    ``initial_reward_probability`` may map programmed thresholds to their
    condition-specific event probabilities over one reference step. The
    default ``"estimate_by_threshold"`` estimates a separate value for every
    programmed threshold from that session's reward timing. ``engine`` selects
    the reference NumPy implementation or the compiled Numba kernel; ``"auto"``
    accelerates repeated value-only candidate evaluations.
    """
    if reward_steps.empty:
        raise ValueError("reward_steps is empty")
    grid_shape = rewlearn._square_grid_size(grid_shape)
    learning_rate = float(learning_rate)
    negative_learning_rate = float(negative_learning_rate)
    eligibility_time_constant_sec = float(eligibility_time_constant_sec)
    refractory_period_sec = float(refractory_period_sec)
    engine = str(engine).strip().lower()
    reward_model = _normalize_reward_model(reward_model)
    if engine not in {"auto", "numba", "numpy"}:
        raise ValueError("engine must be 'auto', 'numba', or 'numpy'")
    if engine == "numba" and _rw_value_only_numba_kernel is None:
        raise ImportError("engine='numba' requires the numba package")
    if bool(value_only) and bool(store_belief_diagnostics):
        raise ValueError(
            "value_only cannot be combined with store_belief_diagnostics=True"
        )
    if bool(value_only) and not bool(store_steps):
        raise ValueError("value_only requires store_steps=True")
    if not 0 < learning_rate <= 1:
        raise ValueError("learning_rate must be in (0, 1]")
    if not 0 <= negative_learning_rate <= 1:
        raise ValueError("negative_learning_rate must be in [0, 1]")
    if not np.isfinite(eligibility_time_constant_sec) or eligibility_time_constant_sec <= 0:
        raise ValueError("eligibility_time_constant_sec must be positive")
    if not np.isfinite(refractory_period_sec) or refractory_period_sec < 0:
        raise ValueError("refractory_period_sec must be nonnegative")
    if prepared is None:
        thresholds = np.sort(
            reward_steps["reward_threshold"].dropna().astype(float).unique()
        )
        if len(thresholds) == 0:
            raise ValueError("reward_steps contains no finite reward thresholds")
        probability_estimation_table = None
        if isinstance(initial_reward_probability, str):
            mode = initial_reward_probability.strip().lower().replace("-", "_")
            if mode not in {"estimate", "estimate_by_threshold", "by_threshold"}:
                raise ValueError(
                    "initial_reward_probability must be a probability, a "
                    "threshold-to-probability mapping, or 'estimate_by_threshold'"
                )
            (
                probability_estimation_table,
                probability_by_threshold,
            ) = estimate_rw_initial_reward_probabilities({
                "steps": reward_steps,
                "events": reward_events,
            })
        elif hasattr(initial_reward_probability, "items"):
            supplied = {
                float(key): float(value)
                for key, value in initial_reward_probability.items()
            }
            probability_by_threshold = {}
            for threshold in thresholds:
                matches = [
                    value for key, value in supplied.items()
                    if np.isclose(key, threshold)
                ]
                if len(matches) != 1:
                    raise ValueError(
                        "initial_reward_probability needs one entry for reward "
                        f"threshold {threshold:g}"
                    )
                probability_by_threshold[float(threshold)] = matches[0]
        else:
            probability = float(initial_reward_probability)
            probability_by_threshold = {
                float(threshold): probability for threshold in thresholds
            }
        if any(
            not np.isfinite(value) or not 0 < value < 1
            for value in probability_by_threshold.values()
        ):
            raise ValueError(
                "Every initial reward probability must be finite and in (0, 1)"
            )
        (
            x_axis, y_axis, grid_x, grid_y, prior, prior_mean_px,
            px_per_degree
        ) = _belief_grid(
            ex, reward_steps, grid_shape, prior_mean_px, prior_sd_deg
        )
        ordered = reward_steps.sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        durations = (
            ordered["step_offset_abs"].to_numpy(float)
            - ordered["step_onset_abs"].to_numpy(float)
        )
        valid_durations = durations[
            np.isfinite(durations) & (durations > 0)
        ]
        reference_step_sec = (
            float(np.median(valid_durations)) if len(valid_durations) else 0.1
        )
        event_rate_by_threshold = {
            threshold: float(-np.log1p(-probability)/reference_step_sec)
            for threshold, probability in probability_by_threshold.items()
        }
        event_lookup = {
            (int(trial), int(step)): np.sort(
                group["reward_time_abs"].to_numpy(dtype=float)
            )
            for (trial, step), group in reward_events.groupby(["trial", "step"])
        }
        true_centers = reward_steps[[
            "reward_center_x_px", "reward_center_y_px"
        ]].dropna().drop_duplicates().to_numpy(dtype=float)
        true_center = true_centers[0] if true_centers.shape[0] == 1 else None
        n_rows = len(ordered)
        n_x, n_y = len(x_axis), len(y_axis)
        # Separable 1-D factors preserve the exact float64 Gaussian kernels
        # while using O(n_x+n_y), rather than O(n_x*n_y), storage per step.
        kernel_factor_dtype = np.float64
        kernel_factors = {
            "left_x": np.zeros((n_rows, n_x), dtype=kernel_factor_dtype),
            "left_y": np.zeros((n_rows, n_y), dtype=kernel_factor_dtype),
            "right_x": np.zeros((n_rows, n_x), dtype=kernel_factor_dtype),
            "right_y": np.zeros((n_rows, n_y), dtype=kernel_factor_dtype),
            "evidence_left_x": np.zeros((n_rows, n_x), dtype=kernel_factor_dtype),
            "evidence_left_y": np.zeros((n_rows, n_y), dtype=kernel_factor_dtype),
            "evidence_right_x": np.zeros((n_rows, n_x), dtype=kernel_factor_dtype),
            "evidence_right_y": np.zeros((n_rows, n_y), dtype=kernel_factor_dtype),
            "left_valid": np.zeros(n_rows, dtype=bool),
            "right_valid": np.zeros(n_rows, dtype=bool),
            "evidence_left_valid": np.zeros(n_rows, dtype=bool),
            "evidence_right_valid": np.zeros(n_rows, dtype=bool),
            "evidence_p_left": np.zeros(n_rows, dtype=kernel_factor_dtype),
            "evidence_p_right": np.zeros(n_rows, dtype=kernel_factor_dtype),
        }
        row_position_lookup = {}

        def save_kernel_factors(
            prefix, row_index, position, sigma, *, normalize=False,
        ):
            position = np.asarray(position, dtype=float)
            if (
                position.size < 2 or not np.all(np.isfinite(position[:2]))
                or not np.isfinite(sigma) or sigma <= 0
            ):
                return
            denominator = 2*float(sigma)**2
            x_factor = np.exp(
                -(x_axis-position[0])**2/denominator
            )
            y_factor = np.exp(
                -(y_axis-position[1])**2/denominator
            )
            if bool(normalize):
                x_total, y_total = float(np.sum(x_factor)), float(np.sum(y_factor))
                if (
                    not np.isfinite(x_total) or x_total <= 0
                    or not np.isfinite(y_total) or y_total <= 0
                ):
                    return
                x_factor /= x_total
                y_factor /= y_total
            kernel_factors[f"{prefix}_x"][row_index] = x_factor
            kernel_factors[f"{prefix}_y"][row_index] = y_factor
            kernel_factors[f"{prefix}_valid"][row_index] = True

        for row_index, row in enumerate(ordered.itertuples(index=False)):
            targets = (
                np.asarray((row.t_left_x_px, row.t_left_y_px), dtype=float),
                np.asarray((row.t_right_x_px, row.t_right_y_px), dtype=float),
            )
            row_position_lookup[(int(row.trial), int(row.step))] = row_index
            sensory_sd = (
                float(getattr(row, "sensory_sd_TLeft_deg", np.nan)),
                float(getattr(row, "sensory_sd_TRight_deg", np.nan)),
            )
            minimum_sigma = .5*max(
                np.median(np.diff(x_axis)), np.median(np.diff(y_axis))
            )
            for target_index, prefix in enumerate(("left", "right")):
                value_sigma = (
                    float(row.reward_sigma_px)
                    if reward_model == "task-informed" else max(
                        sensory_sd[target_index]*px_per_degree
                        if np.isfinite(sensory_sd[target_index]) else 0.0,
                        minimum_sigma,
                    )
                )
                save_kernel_factors(
                    prefix, row_index, targets[target_index], value_sigma,
                    normalize=(reward_model == "model-free"),
                )
            probabilities, positions, variances, valid = (
                _center_evidence_components(row, px_per_degree, reward_model)
            )
            for target_index, prefix in enumerate(("left", "right")):
                if not valid[target_index]:
                    continue
                x_factor = _normalized_gaussian_factor(
                    x_axis, positions[target_index, 0], variances[target_index]
                )
                y_factor = _normalized_gaussian_factor(
                    y_axis, positions[target_index, 1], variances[target_index]
                )
                if x_factor is None or y_factor is None:
                    continue
                kernel_factors[f"evidence_{prefix}_x"][row_index] = x_factor
                kernel_factors[f"evidence_{prefix}_y"][row_index] = y_factor
                kernel_factors[f"evidence_{prefix}_valid"][row_index] = True
                kernel_factors[f"evidence_p_{prefix}"][row_index] = (
                    probabilities[target_index]
                )
        prepared = {
            "grid_shape": grid_shape,
            "prior_sd_deg": float(prior_sd_deg),
            "x_axis": x_axis, "y_axis": y_axis,
            "grid_x": grid_x, "grid_y": grid_y,
            "prior": prior, "prior_mean_px": prior_mean_px,
            "px_per_degree": px_per_degree,
            "ordered": ordered,
            "reference_step_sec": reference_step_sec,
            "probability_by_threshold": probability_by_threshold,
            "event_rate_by_threshold": event_rate_by_threshold,
            "probability_estimation_table": probability_estimation_table,
            "event_lookup": event_lookup,
            "true_center": true_center,
            "row_position_lookup": row_position_lookup,
            "kernel_factors": kernel_factors,
            "reward_model": reward_model,
        }
    else:
        if grid_shape != int(prepared["grid_shape"]):
            raise ValueError("Prepared RW cache uses a different grid_shape")
        if reward_model != prepared.get("reward_model", "task-informed"):
            raise ValueError("Prepared RW cache uses a different reward_model")
        x_axis, y_axis = prepared["x_axis"], prepared["y_axis"]
        grid_x, grid_y = prepared["grid_x"], prepared["grid_y"]
        prior = prepared["prior"]
        prior_mean_px = prepared["prior_mean_px"]
        px_per_degree = float(prepared["px_per_degree"])
        ordered = prepared["ordered"]
        reference_step_sec = float(prepared["reference_step_sec"])
        probability_by_threshold = prepared["probability_by_threshold"]
        event_rate_by_threshold = prepared["event_rate_by_threshold"]
        probability_estimation_table = prepared.get(
            "probability_estimation_table"
        )
        event_lookup = prepared["event_lookup"]
        true_center = prepared["true_center"]
        row_position_lookup = prepared["row_position_lookup"]
        kernel_factors = prepared["kernel_factors"]
    # One shared spatial map transfers reward-location learning across threshold
    # contexts. Each context supplies its own reward-probability scale, so the
    # Bernoulli prediction error still reflects its programmed reward rate.
    associative_shape = prior / np.max(prior)
    maximum_shape = 1.0/max(probability_by_threshold.values())
    associative_shape = np.clip(associative_shape, 1e-9, maximum_shape)
    use_numba = (
        engine == "numba"
        or (
            engine == "auto" and _rw_value_only_numba_kernel is not None
            and bool(value_only) and not bool(store_belief_diagnostics)
            and not bool(store_reward_event_snapshots)
        )
    )
    if use_numba:
        if not bool(value_only) or bool(store_belief_diagnostics):
            raise ValueError(
                "The Numba RW engine currently requires value_only=True and "
                "store_belief_diagnostics=False"
            )
        arrays = _prepare_rw_numba_arrays(prepared)
        kernel_result = _rw_value_only_numba_kernel(
            np.ascontiguousarray(associative_shape, dtype=np.float64),
            float(maximum_shape),
            arrays["left_x"], arrays["left_y"],
            arrays["right_x"], arrays["right_y"],
            arrays["evidence_left_x"], arrays["evidence_left_y"],
            arrays["evidence_right_x"], arrays["evidence_right_y"],
            arrays["left_valid"], arrays["right_valid"],
            arrays["evidence_left_valid"], arrays["evidence_right_valid"],
            arrays["evidence_p_left"], arrays["evidence_p_right"],
            arrays["trial_start"], arrays["onset"], arrays["offset"],
            arrays["event_rate"], arrays["event_starts"],
            arrays["event_counts"], arrays["event_times"],
            learning_rate, negative_learning_rate,
            eligibility_time_constant_sec, refractory_period_sec,
        )
        (
            value_left, value_right, value_delta, n_updates,
            positive_updates, negative_updates, skipped,
        ) = kernel_result
        result = {
            "schema": "rescorla-wagner-shared-center-evidence-v4",
            "name": ("rescorla_wagner" if reward_model == "task-informed"
                     else "rescorla_wagner_model_free"),
            "steps": pd.DataFrame({
                "belief_value_left": value_left,
                "belief_value_right": value_right,
                "belief_value_delta_left_minus_right": value_delta,
            }),
            "events": reward_events.copy(),
            "snapshots": pd.DataFrame(),
            "snapshot_beliefs": np.empty((0,)),
            "x_axis_px": x_axis, "y_axis_px": y_axis,
            "prior": prior, "true_center_px": true_center,
            "reward_sigma_px": float(np.nanmedian(
                reward_steps["reward_sigma_px"].to_numpy(dtype=float)
            )),
            "parameters": {
                "grid_shape": grid_shape,
                "prior_mean_px": prior_mean_px,
                "prior_sd_deg": float(prior_sd_deg),
                "prior_sd_px": float(prior_sd_deg)*px_per_degree,
                "px_per_degree": px_per_degree,
                "learning_rate": learning_rate,
                "positive_learning_rate": learning_rate,
                "negative_learning_rate": negative_learning_rate,
                "eligibility_time_constant_sec": eligibility_time_constant_sec,
                "refractory_period_sec": refractory_period_sec,
                "initial_reward_probability": probability_by_threshold,
                "initial_reward_rate_per_sec": event_rate_by_threshold,
                "initial_reward_probability_method": (
                    "estimated_by_threshold"
                    if probability_estimation_table is not None else "supplied"
                ),
                "reference_step_sec": reference_step_sec,
                "forgetting": 0.0,
                "store_belief_diagnostics": False,
                "value_only": True,
                "engine": "numba",
                "spatial_evidence": "shared-center-q-v1",
                "reward_model": reward_model,
                "target_value_kernel_normalization": (
                    "probability_mass"
                    if reward_model == "model-free"
                    else "physical_reward_field"
                ),
            },
            "diagnostics": {
                "positive_updates": int(positive_updates),
                "negative_updates": int(negative_updates),
                "refractory_seconds_skipped": float(skipped),
            },
            "n_belief_updates": int(n_updates),
        }
        if bool(return_prepared):
            result["_rw_prepared"] = prepared
        return result
    output_rows = []
    snapshot_rows = []
    snapshot_beliefs = []
    reward_snapshot_rows = []
    reward_snapshot_beliefs = []
    reward_snapshot_event = 0
    cumulative_events = 0
    n_updates = 0
    positive_updates = 0
    negative_updates = 0
    refractory_seconds_skipped = 0.0

    def current_belief():
        total = float(np.sum(associative_shape))
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("RW associative field became degenerate")
        return associative_shape / total

    def probability_for_threshold(threshold):
        threshold = float(threshold)
        key = min(
            probability_by_threshold,
            key=lambda value: abs(value-threshold),
        )
        if not np.isclose(key, threshold):
            raise ValueError(f"No RW probability scale for threshold {threshold:g}")
        return probability_by_threshold[key]

    def rate_for_threshold(threshold):
        threshold = float(threshold)
        key = min(
            event_rate_by_threshold,
            key=lambda value: abs(value-threshold),
        )
        if not np.isclose(key, threshold):
            raise ValueError(f"No RW event-rate scale for threshold {threshold:g}")
        return event_rate_by_threshold[key]

    def advance_trace(trace, cue, duration):
        if duration <= 0:
            return trace
        decay = np.exp(-duration/eligibility_time_constant_sec)
        return decay*trace + (1.0-decay)*cue

    def cached_kernel(prefix, row_index):
        if not kernel_factors[f"{prefix}_valid"][row_index]:
            return None
        return (
            kernel_factors[f"{prefix}_y"][row_index, :, None]
            * kernel_factors[f"{prefix}_x"][row_index, None, :]
        )

    def save_snapshot(trial, phase):
        if not bool(store_belief_diagnostics):
            return
        belief = current_belief()
        moments = rewlearn._belief_moments(belief, grid_x, grid_y)
        map_index = int(np.nanargmax(belief))
        map_x_px = float(grid_x.ravel()[map_index])
        map_y_px = float(grid_y.ravel()[map_index])
        record = {
            "trial": int(trial), "phase": phase,
            "cumulative_reward_events": cumulative_events,
            "belief_mean_x_px": moments[0], "belief_mean_y_px": moments[1],
            "belief_map_x_px": map_x_px, "belief_map_y_px": map_y_px,
            "belief_sd_x_px": moments[2], "belief_sd_y_px": moments[3],
            "belief_cov_xy_px2": moments[4], "belief_entropy": moments[5],
        }
        if true_center is not None:
            record["belief_error_px"] = float(np.hypot(
                moments[0]-true_center[0], moments[1]-true_center[1]
            ))
            record["belief_error_deg"] = record["belief_error_px"] / px_per_degree
            record["belief_map_error_px"] = float(np.hypot(
                map_x_px-true_center[0], map_y_px-true_center[1]
            ))
            record["belief_map_error_deg"] = (
                record["belief_map_error_px"] / px_per_degree
            )
        snapshot_rows.append(record)
        if bool(store_snapshot_beliefs):
            snapshot_beliefs.append(belief.copy())

    def save_reward_snapshot(
        trial, step, event_in_trial, reward_time_abs, phase,
    ):
        if not bool(store_reward_event_snapshots):
            return
        reward_snapshot_rows.append({
            "trial": int(trial), "step": int(step),
            "event_in_trial": int(event_in_trial),
            "event_in_session": int(reward_snapshot_event),
            "reward_time_abs": float(reward_time_abs), "phase": phase,
        })
        reward_snapshot_beliefs.append(current_belief().copy())

    if bool(store_belief_diagnostics):
        save_snapshot(int(ordered["trial"].iloc[0]), "initial")
    for trial, trial_steps in ordered.groupby("trial", sort=True):
        eligibility_trace = np.zeros_like(associative_shape)
        refractory_until = -np.inf
        event_in_trial = 0
        first = trial_steps.iloc[0]
        for phase in ("pre_reward", "post_reward"):
            save_reward_snapshot(
                trial, first["step"], 0, first["step_onset_abs"], phase
            )
        for row in trial_steps.itertuples(index=False):
            row_index = row_position_lookup[(int(row.trial), int(row.step))]
            condition_probability = probability_for_threshold(
                row.reward_threshold
            )
            condition_event_rate = rate_for_threshold(row.reward_threshold)
            if bool(store_steps):
                belief = current_belief()
                left_kernel = cached_kernel("left", row_index)
                right_kernel = cached_kernel("right", row_index)
                value_left = (
                    float(np.sum(belief*left_kernel))
                    if left_kernel is not None else np.nan
                )
                value_right = (
                    float(np.sum(belief*right_kernel))
                    if right_kernel is not None else np.nan
                )
                value_delta = (
                    value_left-value_right
                    if np.isfinite(value_left) and np.isfinite(value_right)
                    else np.nan
                )
                if bool(value_only):
                    output_row = {
                        "belief_value_left": value_left,
                        "belief_value_right": value_right,
                        "belief_value_delta_left_minus_right": value_delta,
                    }
                else:
                    output_row = {
                        **row._asdict(),
                        "belief_value_left": value_left,
                        "belief_value_right": value_right,
                        "belief_value_delta_left_minus_right": value_delta,
                        "cumulative_reward_events_before_step": cumulative_events,
                        "rw_initial_reward_probability": condition_probability,
                    }
                if bool(store_belief_diagnostics):
                    moments = rewlearn._belief_moments(belief, grid_x, grid_y)
                    map_index = int(np.nanargmax(belief))
                    output_row.update({
                        "belief_mean_x_px": moments[0],
                        "belief_mean_y_px": moments[1],
                        "belief_map_x_px": float(grid_x.ravel()[map_index]),
                        "belief_map_y_px": float(grid_y.ravel()[map_index]),
                        "belief_sd_x_px": moments[2],
                        "belief_sd_y_px": moments[3],
                        "belief_cov_xy_px2": moments[4],
                        "belief_entropy": moments[5],
                    })
                output_rows.append(output_row)

            n_events = int(row.reward_event_count_in_step)
            cumulative_events += n_events
            cue = np.zeros_like(associative_shape)
            for prefix in ("left", "right"):
                spatial_kernel = cached_kernel(f"evidence_{prefix}", row_index)
                if spatial_kernel is not None:
                    cue += (
                        kernel_factors[f"evidence_p_{prefix}"][row_index]
                        * spatial_kernel
                    )
            onset = float(row.step_onset_abs)
            offset = float(row.step_offset_abs)
            events = event_lookup.get((int(row.trial), int(row.step)), [])
            segment_start = onset

            def process_unrewarded_segment(start, stop):
                nonlocal eligibility_trace, n_updates, negative_updates
                nonlocal refractory_seconds_skipped
                if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
                    return
                if start < refractory_until:
                    skipped_stop = min(stop, refractory_until)
                    refractory_seconds_skipped += max(0.0, skipped_stop-start)
                    start = skipped_stop
                if stop <= start:
                    return
                duration = stop-start
                eligibility_trace = advance_trace(
                    eligibility_trace, cue, duration
                )
                predicted_count = (
                    condition_event_rate*associative_shape*duration
                )
                associative_shape[:] = np.clip(
                    associative_shape
                    - negative_learning_rate*eligibility_trace*predicted_count,
                    1e-9, maximum_shape,
                )
                if negative_learning_rate > 0 and np.any(eligibility_trace > 0):
                    n_updates += 1
                    negative_updates += 1

            for event_time in events:
                event_time = float(np.clip(event_time, onset, offset))
                process_unrewarded_segment(segment_start, event_time)
                event_in_trial += 1
                reward_snapshot_event += 1
                save_reward_snapshot(
                    trial, row.step, event_in_trial, event_time, "pre_reward"
                )
                associative_shape[:] = np.clip(
                    associative_shape + learning_rate*eligibility_trace,
                    1e-9, maximum_shape,
                )
                n_updates += 1
                positive_updates += 1
                eligibility_trace.fill(0.0)
                refractory_until = event_time+refractory_period_sec
                save_reward_snapshot(
                    trial, row.step, event_in_trial, event_time, "post_reward"
                )
                segment_start = event_time
            process_unrewarded_segment(segment_start, offset)
        save_snapshot(trial, "trial_end")

    result = {
        "schema": "rescorla-wagner-shared-center-evidence-v4",
        "name": ("rescorla_wagner" if reward_model == "task-informed"
                 else "rescorla_wagner_model_free"),
        "steps": pd.DataFrame(output_rows),
        "events": reward_events.copy(),
        "snapshots": pd.DataFrame(snapshot_rows),
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "reward_event_snapshots": pd.DataFrame(reward_snapshot_rows),
        "reward_event_snapshot_beliefs": np.asarray(
            reward_snapshot_beliefs
        ),
        "x_axis_px": x_axis, "y_axis_px": y_axis,
        "prior": prior, "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "parameters": {
            "grid_shape": grid_shape,
            "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "prior_sd_px": float(prior_sd_deg)*px_per_degree,
            "px_per_degree": px_per_degree,
            "learning_rate": learning_rate,
            "positive_learning_rate": learning_rate,
            "negative_learning_rate": negative_learning_rate,
            "eligibility_time_constant_sec": eligibility_time_constant_sec,
            "refractory_period_sec": refractory_period_sec,
            "initial_reward_probability": probability_by_threshold,
            "initial_reward_rate_per_sec": event_rate_by_threshold,
            "initial_reward_probability_method": (
                "estimated_by_threshold"
                if probability_estimation_table is not None else "supplied"
            ),
            "reference_step_sec": reference_step_sec,
            "forgetting": 0.0,
            "store_belief_diagnostics": bool(store_belief_diagnostics),
            "value_only": bool(value_only),
            "engine": "numpy",
            "spatial_evidence": "shared-center-q-v1",
            "reward_model": reward_model,
            "target_value_kernel_normalization": (
                "probability_mass"
                if reward_model == "model-free"
                else "physical_reward_field"
            ),
        },
        "diagnostics": {
            "positive_updates": positive_updates,
            "negative_updates": negative_updates,
            "refractory_seconds_skipped": refractory_seconds_skipped,
        },
        "n_belief_updates": n_updates,
    }
    if bool(return_prepared):
        result["_rw_prepared"] = prepared
    return result


def build_model_free_rescorla_wagner_belief(*args, **kwargs):
    """Build point-reward RW without a programmed reward-field shape."""
    kwargs["reward_model"] = "model-free"
    return build_rescorla_wagner_belief(*args, **kwargs)


def build_reward_rate_belief(
    ex,
    reward_steps,
    reward_events,
    *,
    variant="model-free",
    grid_shape=61,
    prior_mean_px=None,
    prior_sd_deg=12.0,
    rate_fraction_of_max=0.05,
    prior_exposure_sec=2.0,
    forgetting_per_s=0.01,
    eligibility_time_constant_sec=0.9,
    refractory_period_sec=0.25,
    initial_reward_probability="estimate_by_threshold",
    store_reward_event_snapshots=False,
    prepared=None,
    return_prepared=False,
):
    """Replay a reward-rate learner and retain trial-end spatial fields.

    The recurrence is the NumPy diagnostic counterpart of
    ``_reward_rate_value_scan_jax`` used during fitting.  The model-free
    variant visualizes its normalized local reward-rate field.  The
    single-center variant visualizes its posterior over the one latent center.
    These snapshots are intended for qualitative inspection; target values
    used by fitting are evaluated from the unnormalized rate field where
    appropriate.
    """
    variant = str(variant).strip().lower().replace("_", "-")
    aliases = {
        "model-free": "model-free", "field": "model-free",
        "single-center": "single-center", "center": "single-center",
    }
    if variant not in aliases:
        raise ValueError("variant must be 'model-free' or 'single-center'")
    variant = aliases[variant]
    grid_shape = rewlearn._square_grid_size(grid_shape)
    rate_fraction_of_max = float(rate_fraction_of_max)
    prior_exposure_sec = float(prior_exposure_sec)
    forgetting_per_s = float(forgetting_per_s)
    eligibility_time_constant_sec = float(eligibility_time_constant_sec)
    refractory_period_sec = float(refractory_period_sec)
    if not 0 <= rate_fraction_of_max <= 1:
        raise ValueError("rate_fraction_of_max must be within [0, 1]")
    if not np.isfinite(prior_exposure_sec) or prior_exposure_sec <= 0:
        raise ValueError("prior_exposure_sec must be positive")
    if not np.isfinite(forgetting_per_s) or forgetting_per_s < 0:
        raise ValueError("forgetting_per_s must be nonnegative")
    if (
        not np.isfinite(eligibility_time_constant_sec)
        or eligibility_time_constant_sec <= 0
    ):
        raise ValueError("eligibility_time_constant_sec must be positive")
    if not np.isfinite(refractory_period_sec) or refractory_period_sec <= 0:
        raise ValueError("refractory_period_sec must be positive")

    reward_model = "model-free" if variant == "model-free" else "task-informed"
    if prepared is None:
        preparation = build_rescorla_wagner_belief(
            ex, reward_steps, reward_events,
            grid_shape=grid_shape, prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=0.05, negative_learning_rate=0.005,
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            store_steps=True, store_snapshot_beliefs=False,
            store_belief_diagnostics=False, value_only=True,
            return_prepared=True, engine="auto", reward_model=reward_model,
        )
        prepared = preparation.pop("_rw_prepared")
    elif int(prepared["grid_shape"]) != grid_shape:
        raise ValueError("Prepared reward-rate cache uses a different grid_shape")
    elif prepared.get("reward_model", "task-informed") != reward_model:
        raise ValueError("Prepared reward-rate cache uses a different reward_model")

    ordered = prepared["ordered"]
    prior = np.asarray(prepared["prior"], dtype=float)
    prior = prior/np.sum(prior)
    log_prior = np.log(np.maximum(prior, 1e-300))
    x_axis = np.asarray(prepared["x_axis"], dtype=float)
    y_axis = np.asarray(prepared["y_axis"], dtype=float)
    grid_x = np.asarray(prepared["grid_x"], dtype=float)
    grid_y = np.asarray(prepared["grid_y"], dtype=float)
    px_per_degree = float(prepared["px_per_degree"])
    true_center = prepared.get("true_center")
    event_lookup = prepared["event_lookup"]
    row_position_lookup = prepared["row_position_lookup"]
    factors = prepared["kernel_factors"]
    maximum_reward_rate_per_s = 1.0/refractory_period_sec

    if variant == "model-free":
        prior_mass = np.full_like(prior, 1.0/prior.size)
        prior_peak_rate = (
            rate_fraction_of_max*maximum_reward_rate_per_s
        )
        prior_rate_field = (
            prior_peak_rate*prior/np.maximum(np.max(prior), 1e-300)
        )
        reward_count = prior_rate_field*prior_exposure_sec*prior_mass
        exposure = prior_exposure_sec*prior_mass
        log_weight = None
    else:
        reward_count = exposure = None
        log_weight = log_prior.copy()

    def normalized_field():
        if variant == "model-free":
            field = reward_count/np.maximum(exposure, 1e-12)
        else:
            shifted = log_weight-np.max(log_weight)
            field = np.exp(shifted)
        total = float(np.sum(field))
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("Reward-rate spatial field became degenerate")
        return field/total

    def value_field():
        if variant == "model-free":
            return reward_count/np.maximum(exposure, 1e-12)
        return normalized_field()

    def cached_kernel(prefix, row_index):
        if not factors[f"{prefix}_valid"][row_index]:
            return None
        return (
            factors[f"{prefix}_y"][row_index, :, None]
            * factors[f"{prefix}_x"][row_index, None, :]
        )

    output_rows, snapshot_rows, snapshot_beliefs = [], [], []
    reward_snapshot_rows, reward_snapshot_beliefs = [], []
    reward_snapshot_event = 0
    cumulative_events = 0

    def save_snapshot(trial, phase):
        field = normalized_field()
        moments = rewlearn._belief_moments(field, grid_x, grid_y)
        map_index = int(np.nanargmax(field))
        map_x_px = float(grid_x.ravel()[map_index])
        map_y_px = float(grid_y.ravel()[map_index])
        row = {
            "trial": int(trial), "phase": phase,
            "cumulative_reward_events": int(cumulative_events),
            "belief_mean_x_px": moments[0], "belief_mean_y_px": moments[1],
            "belief_map_x_px": map_x_px, "belief_map_y_px": map_y_px,
            "belief_sd_x_px": moments[2], "belief_sd_y_px": moments[3],
            "belief_cov_xy_px2": moments[4], "belief_entropy": moments[5],
        }
        if true_center is not None:
            row["belief_error_px"] = float(np.hypot(
                moments[0]-true_center[0], moments[1]-true_center[1]
            ))
            row["belief_error_deg"] = row["belief_error_px"]/px_per_degree
            row["belief_map_error_px"] = float(np.hypot(
                map_x_px-true_center[0], map_y_px-true_center[1]
            ))
            row["belief_map_error_deg"] = (
                row["belief_map_error_px"]/px_per_degree
            )
        snapshot_rows.append(row)
        snapshot_beliefs.append(field.copy())

    def save_reward_snapshot(
        trial, step, event_in_trial, reward_time_abs, phase,
    ):
        if not bool(store_reward_event_snapshots):
            return
        reward_snapshot_rows.append({
            "trial": int(trial), "step": int(step),
            "event_in_trial": int(event_in_trial),
            "event_in_session": int(reward_snapshot_event),
            "reward_time_abs": float(reward_time_abs), "phase": phase,
        })
        reward_snapshot_beliefs.append(normalized_field().copy())

    save_snapshot(int(ordered["trial"].iloc[0]), "initial")
    for trial, trial_steps in ordered.groupby("trial", sort=True):
        trace = np.zeros_like(prior)
        refractory_until = -np.inf
        event_in_trial = 0
        first = trial_steps.iloc[0]
        for phase in ("pre_reward", "post_reward"):
            save_reward_snapshot(
                trial, first["step"], 0, first["step_onset_abs"], phase
            )
        for source_row in trial_steps.itertuples(index=False):
            row_index = row_position_lookup[
                (int(source_row.trial), int(source_row.step))
            ]
            field = value_field()
            left_kernel = cached_kernel("left", row_index)
            right_kernel = cached_kernel("right", row_index)
            left_value = (
                float(np.sum(field*left_kernel))
                if left_kernel is not None else np.nan
            )
            right_value = (
                float(np.sum(field*right_kernel))
                if right_kernel is not None else np.nan
            )
            output_rows.append({
                **source_row._asdict(),
                "belief_value_left": left_value,
                "belief_value_right": right_value,
                "belief_value_delta_left_minus_right": left_value-right_value,
                "cumulative_reward_events_before_step": cumulative_events,
            })

            cue = np.zeros_like(prior)
            for prefix in ("left", "right"):
                kernel = cached_kernel(f"evidence_{prefix}", row_index)
                if kernel is not None:
                    cue += factors[f"evidence_p_{prefix}"][row_index]*kernel
            onset = float(source_row.step_onset_abs)
            offset = float(source_row.step_offset_abs)
            events = np.asarray(event_lookup.get(
                (int(source_row.trial), int(source_row.step)), ()
            ), dtype=float)
            cumulative_events += len(events)
            segment_start = onset
            for event_index in range(len(events)+1):
                is_reward = event_index < len(events)
                segment_stop = (
                    float(np.clip(events[event_index], onset, offset))
                    if is_reward else offset
                )
                effective_start = max(segment_start, refractory_until)
                duration = max(segment_stop-effective_start, 0.0)
                if duration > 0:
                    decay = np.exp(-duration/eligibility_time_constant_sec)
                    trace = decay*trace+(1.0-decay)*cue
                    if variant == "model-free":
                        exposure += trace*duration
                    else:
                        memory = np.exp(-forgetting_per_s*duration)
                        log_weight = (
                            memory*log_weight+(1.0-memory)*log_prior
                            - rate_fraction_of_max
                            * maximum_reward_rate_per_s*trace*duration
                        )
                if is_reward:
                    event_in_trial += 1
                    reward_snapshot_event += 1
                    save_reward_snapshot(
                        trial, source_row.step, event_in_trial,
                        segment_stop, "pre_reward",
                    )
                    if variant == "model-free":
                        reward_count += trace
                    else:
                        log_weight += np.log(np.maximum(trace, 1e-300))
                    trace.fill(0.0)
                    refractory_until = segment_stop+refractory_period_sec
                    segment_start = segment_stop
                if variant == "single-center":
                    shifted = log_weight-np.max(log_weight)
                    log_weight = shifted-np.log(np.sum(np.exp(shifted)))
                if is_reward:
                    save_reward_snapshot(
                        trial, source_row.step, event_in_trial,
                        segment_stop, "post_reward",
                    )
        save_snapshot(trial, "trial_end")

    result = {
        "schema": "reward-rate-spatial-diagnostic-v1",
        "name": (
            "reward_rate_model_free" if variant == "model-free"
            else "reward_rate_single_center"
        ),
        "steps": pd.DataFrame(output_rows),
        "events": reward_events.copy(),
        "snapshots": pd.DataFrame(snapshot_rows),
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "reward_event_snapshots": pd.DataFrame(reward_snapshot_rows),
        "reward_event_snapshot_beliefs": np.asarray(
            reward_snapshot_beliefs
        ),
        "x_axis_px": x_axis, "y_axis_px": y_axis,
        "prior": prior, "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "parameters": {
            "grid_shape": grid_shape, "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "prior_sd_px": float(prior_sd_deg)*px_per_degree,
            "px_per_degree": px_per_degree,
            "rate_fraction_of_max": rate_fraction_of_max,
            "prior_exposure_sec": prior_exposure_sec,
            "forgetting_per_s": forgetting_per_s,
            "eligibility_time_constant_sec": eligibility_time_constant_sec,
            "refractory_period_sec": refractory_period_sec,
            "maximum_reward_rate_per_s": maximum_reward_rate_per_s,
            "spatial_field_kind": (
                "reward_rate_field" if variant == "model-free"
                else "center_belief"
            ),
            "variant": variant,
        },
        "n_belief_updates": int(len(reward_events)),
    }
    if bool(return_prepared):
        result["_rw_prepared"] = prepared
    return result


def _kalman_grid_belief(mean, covariance, grid_x, grid_y):
    """Evaluate and normalize one Gaussian center belief on the display grid."""
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    covariance = .5*(covariance+covariance.T)
    eigenvalue, eigenvector = np.linalg.eigh(covariance)
    eigenvalue = np.maximum(eigenvalue, 1e-9)
    precision = (eigenvector/eigenvalue) @ eigenvector.T
    dx = grid_x-mean[0]
    dy = grid_y-mean[1]
    exponent = -.5*(
        precision[0, 0]*dx**2 + 2*precision[0, 1]*dx*dy
        + precision[1, 1]*dy**2
    )
    belief = np.exp(exponent-np.nanmax(exponent))
    total = float(np.sum(belief))
    if not np.isfinite(total) or total <= 0:
        raise FloatingPointError("Kalman grid belief became degenerate")
    return belief/total


def _prepare_positive_event_kalman(
    ex, reward_steps, reward_events, grid_shape, prior_mean_px, prior_sd_deg,
    eligibility_time_constant_sec, refractory_period_sec, reward_model,
):
    """Cache alpha-invariant Kalman observations and session geometry."""
    (
        x_axis, y_axis, grid_x, grid_y, prior, prior_mean_px, px_per_degree,
    ) = _belief_grid(
        ex, reward_steps, grid_shape, prior_mean_px, prior_sd_deg
    )
    ordered = reward_steps.sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True)
    event_lookup = {
        (int(trial), int(step)): np.sort(
            group["reward_time_abs"].to_numpy(dtype=float)
        )
        for (trial, step), group in reward_events.groupby(["trial", "step"])
    }
    event_starts = np.empty(len(ordered), dtype=np.int64)
    event_counts = np.zeros(len(ordered), dtype=np.int64)
    observation_mean = []
    observation_covariance = []
    observation_evidence_mass = []
    observation_reward_time = []
    event_update_index_lookup = {}
    event_position = 0
    tau = float(eligibility_time_constant_sec)
    refractory = float(refractory_period_sec)

    def cue_moments(row):
        probabilities, positions, variances, valid = (
            _center_evidence_components(row, px_per_degree, reward_model)
        )
        mass, first, second = 0.0, np.zeros(2), np.zeros((2, 2))
        for probability, position, variance, is_valid in zip(
            probabilities, positions, variances, valid
        ):
            if not is_valid:
                continue
            x_factor = _normalized_gaussian_factor(
                x_axis, position[0], variance
            )
            y_factor = _normalized_gaussian_factor(
                y_axis, position[1], variance
            )
            if x_factor is None or y_factor is None:
                continue
            component_mean = np.asarray((
                np.sum(x_factor*x_axis), np.sum(y_factor*y_axis)
            ))
            component_second = np.asarray((
                [np.sum(x_factor*x_axis**2),
                 component_mean[0]*component_mean[1]],
                [component_mean[0]*component_mean[1],
                 np.sum(y_factor*y_axis**2)],
            ))
            mass += probability
            first += probability*component_mean
            second += probability*component_second
        return mass, first, second

    for _, trial_steps in ordered.groupby("trial", sort=True):
        trace_mass = 0.0
        trace_first = np.zeros(2)
        trace_second = np.zeros((2, 2))
        refractory_until = -np.inf

        def advance(start, stop, cue):
            nonlocal trace_mass, trace_first, trace_second
            if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
                return
            start = max(start, refractory_until)
            if stop <= start:
                return
            decay = np.exp(-(stop-start)/tau)
            trace_mass = decay*trace_mass+(1-decay)*cue[0]
            trace_first = decay*trace_first+(1-decay)*cue[1]
            trace_second = decay*trace_second+(1-decay)*cue[2]

        for row_index, row in zip(
            trial_steps.index, trial_steps.itertuples(index=False)
        ):
            row_index = int(row_index)
            event_starts[row_index] = event_position
            events = event_lookup.get((int(row.trial), int(row.step)), ())
            update_indices = []
            cue = cue_moments(row)
            segment_start = float(row.step_onset_abs)
            for event_time in events:
                event_time = float(np.clip(
                    event_time, row.step_onset_abs, row.step_offset_abs
                ))
                advance(segment_start, event_time, cue)
                if trace_mass > 1e-9:
                    mean = trace_first/trace_mass
                    covariance = trace_second/trace_mass-np.outer(mean, mean)
                    covariance = .5*(covariance+covariance.T)
                    eigenvalue, eigenvector = np.linalg.eigh(covariance)
                    covariance = (
                        eigenvector*np.maximum(eigenvalue, 1e-6)
                    ) @ eigenvector.T
                    observation_mean.append(mean)
                    observation_covariance.append(covariance)
                    observation_evidence_mass.append(min(trace_mass, 1.0))
                    observation_reward_time.append(float(event_time))
                    update_indices.append(int(event_position))
                    event_counts[row_index] += 1
                    event_position += 1
                else:
                    update_indices.append(-1)
                trace_mass = 0.0
                trace_first.fill(0.0)
                trace_second.fill(0.0)
                refractory_until = event_time+refractory
                segment_start = event_time
            event_update_index_lookup[(int(row.trial), int(row.step))] = tuple(
                update_indices
            )
            advance(segment_start, float(row.step_offset_abs), cue)

    onset = ordered["step_onset_abs"].to_numpy(dtype=float)
    elapsed = np.zeros(len(ordered), dtype=float)
    if len(ordered) > 1:
        elapsed[1:] = np.maximum(np.diff(onset), 0.0)
    target_left = ordered[["t_left_x_px", "t_left_y_px"]].to_numpy(float)
    target_right = ordered[["t_right_x_px", "t_right_y_px"]].to_numpy(float)
    if reward_model == "task-informed":
        readout_variance_left = (
            ordered["reward_sigma_px"].to_numpy(float)**2
        )
        readout_variance_right = readout_variance_left.copy()
    else:
        left_sd = ordered.get(
            "sensory_sd_TLeft_deg",
            pd.Series(np.nan, index=ordered.index),
        ).to_numpy(float)*px_per_degree
        right_sd = ordered.get(
            "sensory_sd_TRight_deg",
            pd.Series(np.nan, index=ordered.index),
        ).to_numpy(float)*px_per_degree
        readout_variance_left = np.where(
            np.isfinite(left_sd) & (left_sd > 0), left_sd**2, 1e-6
        )
        readout_variance_right = np.where(
            np.isfinite(right_sd) & (right_sd > 0), right_sd**2, 1e-6
        )
    observation_mean_array = np.asarray(
        observation_mean, dtype=float
    ).reshape(-1, 2)
    observation_covariance_array = np.asarray(
        observation_covariance, dtype=float
    ).reshape(-1, 2, 2)
    observation_mass_array = np.asarray(
        observation_evidence_mass, dtype=float
    )
    # A dummy row keeps dynamic JAX indexing valid for sessions without any
    # usable reward observation; event_counts remains zero in that case.
    if len(observation_mean_array) == 0:
        observation_mean_array = np.zeros((1, 2), dtype=float)
        observation_covariance_array = np.eye(2, dtype=float)[None, :, :]
        observation_mass_array = np.ones(1, dtype=float)
    max_events = max(int(np.max(event_counts)) if len(event_counts) else 0, 1)
    observation_mean_padded = np.zeros((len(ordered), max_events, 2))
    observation_covariance_padded = np.tile(
        np.eye(2, dtype=float), (len(ordered), max_events, 1, 1)
    )
    observation_mass_padded = np.ones((len(ordered), max_events))
    for row_index, (start, count) in enumerate(zip(event_starts, event_counts)):
        if count:
            stop = int(start+count)
            observation_mean_padded[row_index, :count] = (
                observation_mean_array[start:stop]
            )
            observation_covariance_padded[row_index, :count] = (
                observation_covariance_array[start:stop]
            )
            observation_mass_padded[row_index, :count] = (
                observation_mass_array[start:stop]
            )

    return {
        "grid_shape": int(grid_shape),
        "prior_sd_deg": float(prior_sd_deg),
        "x_axis": x_axis, "y_axis": y_axis,
        "grid_x": grid_x, "grid_y": grid_y,
        "prior": prior, "prior_mean_px": np.asarray(prior_mean_px, dtype=float),
        "px_per_degree": float(px_per_degree), "ordered": ordered,
        "event_starts": event_starts, "event_counts": event_counts,
        "observation_mean": observation_mean_array,
        "observation_covariance": observation_covariance_array,
        "observation_evidence_mass": observation_mass_array,
        "observation_reward_time": np.asarray(
            observation_reward_time, dtype=float
        ),
        "reward_event_lookup": event_lookup,
        "event_update_index_lookup": event_update_index_lookup,
        "observation_mean_padded": observation_mean_padded,
        "observation_covariance_padded": observation_covariance_padded,
        "observation_mass_padded": observation_mass_padded,
        "elapsed_onset_sec": elapsed,
        "target_left_px": target_left,
        "target_right_px": target_right,
        "readout_variance_left_px2": readout_variance_left,
        "readout_variance_right_px2": readout_variance_right,
        "reward_model": reward_model,
    }


if jax is not None:
    def _positive_event_kalman_scan_jax(parameters, arrays, prior_mean,
                                        prior_covariance):
        """Return value traces for one Kalman parameter pair."""
        internal_variance, process_variance_rate = parameters
        identity = jnp.eye(2, dtype=jnp.float64)

        def target_value(mean, covariance, position, readout_variance):
            total = covariance+readout_variance*identity
            difference = position-mean
            determinant = jnp.linalg.det(total)
            quadratic = difference @ jnp.linalg.solve(total, difference)
            physical_field_value = jnp.sqrt(
                (readout_variance**2)/determinant
            )*jnp.exp(-0.5*quadratic)
            normalized_location_overlap = (
                1.0/(2.0*jnp.pi*jnp.sqrt(determinant))
            )*jnp.exp(-0.5*quadratic)
            return jnp.where(
                arrays["normalize_target_location_readout"],
                normalized_location_overlap, physical_field_value,
            )

        def step(carry, inputs):
            mean, covariance = carry
            (
                elapsed, left_position, right_position,
                left_readout_variance, right_readout_variance,
                event_count, observation_mean_row,
                observation_covariance_row, observation_mass_row,
            ) = inputs
            covariance = covariance+process_variance_rate*elapsed*identity
            left = target_value(
                mean, covariance, left_position, left_readout_variance
            )
            right = target_value(
                mean, covariance, right_position, right_readout_variance
            )

            def update(event_offset, state):
                current_mean, current_covariance = state
                evidence_mass = jnp.maximum(
                    observation_mass_row[event_offset], 1e-6
                )
                observation_covariance = (
                    observation_covariance_row[event_offset]/evidence_mass
                    +internal_variance*identity
                )
                innovation_covariance = (
                    current_covariance+observation_covariance
                )
                gain = jnp.linalg.solve(
                    innovation_covariance.T, current_covariance.T
                ).T
                updated_mean = (
                    current_mean+gain@(
                        observation_mean_row[event_offset]-current_mean
                    )
                )
                residual = identity-gain
                updated_covariance = (
                    residual@current_covariance@residual.T
                    +gain@observation_covariance@gain.T
                )
                updated_covariance = 0.5*(
                    updated_covariance+updated_covariance.T
                )
                active = event_offset < event_count
                return (
                    jnp.where(active, updated_mean, current_mean),
                    jnp.where(
                        active, updated_covariance, current_covariance
                    ),
                )

            for event_offset in range(observation_mean_row.shape[0]):
                mean, covariance = update(
                    event_offset, (mean, covariance)
                )
            return (mean, covariance), jnp.stack((left, right, left-right))

        inputs = (
            arrays["elapsed_onset_sec"], arrays["target_left_px"],
            arrays["target_right_px"],
            arrays["readout_variance_left_px2"],
            arrays["readout_variance_right_px2"],
            arrays["event_counts"], arrays["observation_mean_padded"],
            arrays["observation_covariance_padded"],
            arrays["observation_mass_padded"],
        )
        _, values = jax.lax.scan(
            step, (prior_mean, prior_covariance), inputs
        )
        return values


    _positive_event_kalman_batch_jax = jax.jit(jax.vmap(
        _positive_event_kalman_scan_jax, in_axes=(0, None, None, None)
    ))
else:
    _positive_event_kalman_batch_jax = None


def prepare_positive_event_kalman_jax_arrays(prepared):
    """Convert a prepared Kalman session into differentiable JAX arrays."""
    if jax is None:
        raise ImportError("JAX Kalman acceleration requires jax and jaxlib")
    px_per_degree = float(prepared["px_per_degree"])
    keys = (
        "elapsed_onset_sec", "target_left_px", "target_right_px",
        "readout_variance_left_px2", "readout_variance_right_px2",
        "event_starts", "event_counts", "observation_mean",
        "observation_covariance", "observation_evidence_mass",
        "observation_mean_padded", "observation_covariance_padded",
        "observation_mass_padded",
    )
    integer_keys = {"event_starts", "event_counts"}
    arrays = {
        key: jnp.asarray(
            prepared[key], dtype=(jnp.int64 if key in integer_keys else jnp.float64)
        ) for key in keys
    }
    arrays["normalize_target_location_readout"] = jnp.asarray(
        prepared.get("reward_model") == "model-free", dtype=jnp.bool_
    )
    prior_mean = jnp.asarray(prepared["prior_mean_px"], dtype=jnp.float64)
    prior_covariance = (
        float(prepared["prior_sd_deg"])*px_per_degree
    )**2*jnp.eye(2, dtype=jnp.float64)
    return arrays, prior_mean, prior_covariance


def positive_event_kalman_value_batch_jax(prepared, parameter_pairs):
    """Evaluate one or more Kalman parameter pairs with JAX.

    Returns an array shaped ``(n_pairs, n_steps, 3)`` containing left, right,
    and left-minus-right target values. This is the reusable batched candidate
    API used by the joint model.
    """
    if jax is None:
        raise ImportError("JAX Kalman acceleration requires jax and jaxlib")
    pairs = np.asarray(parameter_pairs, dtype=float).reshape(-1, 2)
    px_per_degree = float(prepared["px_per_degree"])
    transformed_pairs = np.column_stack((
        (pairs[:, 0]*px_per_degree)**2,
        (pairs[:, 1]*px_per_degree)**2,
    ))
    arrays, prior_mean, prior_covariance = (
        prepare_positive_event_kalman_jax_arrays(prepared)
    )
    values = _positive_event_kalman_batch_jax(
        jnp.asarray(transformed_pairs, dtype=jnp.float64), arrays,
        prior_mean, prior_covariance,
    )
    values.block_until_ready()
    return np.asarray(values, dtype=float)


def build_positive_event_kalman_belief(
    ex, reward_steps, reward_events, *, grid_shape=61, prior_mean_px=None,
    prior_sd_deg=12.0, internal_observation_sd_deg=1.0,
    process_sd_deg_sqrt_sec=0.1, eligibility_time_constant_sec=0.9,
    refractory_period_sec=0.25, store_belief_diagnostics=True,
    store_reward_event_snapshots=False,
    value_only=False, prepared=None, return_prepared=False,
    reward_model="task-informed", engine="auto",
):
    """Build a causal Kalman center belief from the shared q_t(c) evidence.

    The observation covariance is Cov[q_t]/rho_t plus an isotropic fitted
    internal-uncertainty variance.  Thus physical reward width and SM3 sensory
    uncertainty enter identically to RW, while this learner's free observation
    parameter describes only uncertainty beyond those measured sources.
    """
    if reward_steps.empty:
        raise ValueError("reward_steps is empty")
    grid_shape = rewlearn._square_grid_size(grid_shape)
    reward_model = _normalize_reward_model(reward_model)
    internal_observation_sd_deg = float(internal_observation_sd_deg)
    process_sd_deg_sqrt_sec = float(process_sd_deg_sqrt_sec)
    engine = str(engine).strip().lower()
    if engine not in {"auto", "jax", "numpy"}:
        raise ValueError("Kalman engine must be auto, jax, or numpy")
    if engine == "jax" and jax is None:
        raise ImportError("Kalman engine='jax' requires jax and jaxlib")
    if (
        not np.isfinite(internal_observation_sd_deg)
        or internal_observation_sd_deg < 0
    ):
        raise ValueError("internal_observation_sd_deg must be nonnegative")
    if (
        not np.isfinite(process_sd_deg_sqrt_sec)
        or process_sd_deg_sqrt_sec < 0
    ):
        raise ValueError("process_sd_deg_sqrt_sec must be nonnegative")
    if bool(value_only) and bool(store_belief_diagnostics):
        raise ValueError(
            "value_only cannot be combined with store_belief_diagnostics=True"
        )
    if prepared is None:
        prepared = _prepare_positive_event_kalman(
            ex, reward_steps, reward_events, grid_shape, prior_mean_px,
            prior_sd_deg, eligibility_time_constant_sec,
            refractory_period_sec, reward_model,
        )
    elif int(prepared["grid_shape"]) != grid_shape:
        raise ValueError("Prepared Kalman cache uses a different grid_shape")
    elif reward_model != prepared.get("reward_model", "task-informed"):
        raise ValueError("Prepared Kalman cache uses a different reward_model")
    ordered = prepared["ordered"]
    x_axis, y_axis = prepared["x_axis"], prepared["y_axis"]
    grid_x, grid_y = prepared["grid_x"], prepared["grid_y"]
    px_per_degree = float(prepared["px_per_degree"])
    prior_mean_px = prepared["prior_mean_px"]
    process_variance_rate = (process_sd_deg_sqrt_sec*px_per_degree)**2
    mean = np.asarray(prior_mean_px, dtype=float).copy()
    covariance = (float(prior_sd_deg)*px_per_degree)**2*np.eye(2)
    identity = np.eye(2)
    output_rows, snapshot_rows, snapshot_beliefs = [], [], []
    cumulative_events = 0
    used_events = 0
    previous_onset = np.nan

    centers = reward_steps[[
        "reward_center_x_px", "reward_center_y_px"
    ]].dropna().drop_duplicates().to_numpy(dtype=float)
    true_center = centers[0] if centers.shape[0] == 1 else None

    use_jax = (
        engine == "jax"
        or (
            engine == "auto" and jax is not None and bool(value_only)
            and not bool(store_belief_diagnostics)
            and not bool(store_reward_event_snapshots)
        )
    )
    if use_jax:
        values = positive_event_kalman_value_batch_jax(
            prepared,
            ((internal_observation_sd_deg, process_sd_deg_sqrt_sec),),
        )[0]
        used_events = int(np.sum(prepared["event_counts"]))
        result = {
            "schema": "positive-event-kalman-shared-center-evidence-v3",
            "name": ("positive_event_kalman"
                     if reward_model == "task-informed"
                     else "positive_event_kalman_model_free"),
            "steps": pd.DataFrame({
                "belief_value_left": values[:, 0],
                "belief_value_right": values[:, 1],
                "belief_value_delta_left_minus_right": values[:, 2],
            }),
            "events": reward_events.copy(),
            "snapshots": pd.DataFrame(),
            "snapshot_beliefs": np.empty((0,)),
            "x_axis_px": x_axis, "y_axis_px": y_axis,
            "prior": prepared["prior"], "true_center_px": true_center,
            "reward_sigma_px": float(np.nanmedian(
                reward_steps["reward_sigma_px"].to_numpy(dtype=float)
            )),
            "parameters": {
                "grid_shape": grid_shape, "prior_mean_px": prior_mean_px,
                "prior_sd_deg": float(prior_sd_deg),
                "prior_sd_px": float(prior_sd_deg)*px_per_degree,
                "px_per_degree": px_per_degree,
                "internal_observation_sd_deg": internal_observation_sd_deg,
                "process_sd_deg_sqrt_sec": process_sd_deg_sqrt_sec,
                "eligibility_time_constant_sec": float(
                    eligibility_time_constant_sec
                ),
                "refractory_period_sec": float(refractory_period_sec),
                "store_belief_diagnostics": False, "value_only": True,
                "spatial_evidence": "shared-center-q-v1",
                "reward_model": reward_model, "engine": "jax",
                "target_value_kernel_normalization": (
                    "probability_density"
                    if reward_model == "model-free"
                    else "physical_reward_field"
                ),
            },
            "diagnostics": {
                "reward_events_used": used_events,
                "reward_events_skipped_no_tracking_evidence": int(
                    len(reward_events)-used_events
                ),
                "mean_reward_event_tracking_mass": float(np.mean(
                    prepared["observation_evidence_mass"][:used_events]
                )) if used_events else np.nan,
                "minimum_reward_event_tracking_mass": float(np.min(
                    prepared["observation_evidence_mass"][:used_events]
                )) if used_events else np.nan,
            },
            "n_belief_updates": used_events,
        }
        if bool(return_prepared):
            result["_kalman_prepared"] = prepared
        return result

    def grid_belief():
        return _kalman_grid_belief(mean, covariance, grid_x, grid_y)

    reward_snapshot_rows = []
    reward_snapshot_beliefs = []
    reward_snapshot_event = 0

    def save_snapshot(trial, phase):
        belief = grid_belief()
        moments = rewlearn._belief_moments(belief, grid_x, grid_y)
        map_index = int(np.nanargmax(belief))
        map_x = float(grid_x.ravel()[map_index])
        map_y = float(grid_y.ravel()[map_index])
        row = {
            "trial": int(trial), "phase": phase,
            "cumulative_reward_events": cumulative_events,
            "belief_mean_x_px": moments[0], "belief_mean_y_px": moments[1],
            "belief_map_x_px": map_x, "belief_map_y_px": map_y,
            "belief_sd_x_px": moments[2], "belief_sd_y_px": moments[3],
            "belief_cov_xy_px2": moments[4], "belief_entropy": moments[5],
        }
        if true_center is not None:
            row["belief_error_px"] = float(np.linalg.norm(mean-true_center))
            row["belief_error_deg"] = row["belief_error_px"]/px_per_degree
            row["belief_map_error_px"] = float(np.hypot(
                map_x-true_center[0], map_y-true_center[1]
            ))
            row["belief_map_error_deg"] = row["belief_map_error_px"]/px_per_degree
        snapshot_rows.append(row)
        snapshot_beliefs.append(belief)

    def save_reward_snapshot(
        trial, step, event_in_trial, reward_time_abs, phase,
    ):
        if not bool(store_reward_event_snapshots):
            return
        reward_snapshot_rows.append({
            "trial": int(trial), "step": int(step),
            "event_in_trial": int(event_in_trial),
            "event_in_session": int(reward_snapshot_event),
            "reward_time_abs": float(reward_time_abs), "phase": phase,
        })
        reward_snapshot_beliefs.append(grid_belief())

    def target_value(position, reward_sigma_px, sensory_sd_deg):
        position = np.asarray(position, dtype=float)
        if not np.all(np.isfinite(position)):
            return np.nan
        if reward_model == "task-informed":
            readout_variance = float(reward_sigma_px)**2
        else:
            sensory_sd_deg = float(sensory_sd_deg)
            readout_variance = (
                (sensory_sd_deg*px_per_degree)**2
                if np.isfinite(sensory_sd_deg) and sensory_sd_deg > 0
                else 1e-6
            )
        readout_covariance = readout_variance*identity
        total_covariance = covariance+readout_covariance
        difference = position-mean
        sign, logdet_total = np.linalg.slogdet(total_covariance)
        if sign <= 0:
            return np.nan
        _, logdet_reward = np.linalg.slogdet(readout_covariance)
        quadratic = difference @ np.linalg.solve(
            total_covariance, difference
        )
        if reward_model == "model-free":
            # Both the Kalman center belief and the sensory target-location
            # posterior are probability densities. Their normalized overlap
            # is a density score, so broader sensory uncertainty cannot add
            # value merely by covering more spatial area.
            return float(np.exp(
                -np.log(2*np.pi)-.5*logdet_total-.5*quadratic
            ))
        return float(np.exp(
            .5*(logdet_reward-logdet_total)-.5*quadratic
        ))

    if bool(store_belief_diagnostics):
        save_snapshot(int(ordered["trial"].iloc[0]), "initial")
    for trial, trial_steps in ordered.groupby("trial", sort=True):
        event_in_trial = 0
        trial_start_saved = False
        for row_index, row in zip(trial_steps.index, trial_steps.itertuples(index=False)):
            onset = float(row.step_onset_abs)
            if np.isfinite(previous_onset):
                elapsed = max(0.0, onset-previous_onset)
                covariance += process_variance_rate*elapsed*identity
            previous_onset = onset
            if not trial_start_saved:
                for phase in ("pre_reward", "post_reward"):
                    save_reward_snapshot(
                        trial, row.step, 0, onset, phase
                    )
                trial_start_saved = True
            value_left = target_value(
                (row.t_left_x_px, row.t_left_y_px), row.reward_sigma_px,
                getattr(row, "sensory_sd_TLeft_deg", np.nan),
            )
            value_right = target_value(
                (row.t_right_x_px, row.t_right_y_px), row.reward_sigma_px,
                getattr(row, "sensory_sd_TRight_deg", np.nan),
            )
            value_delta = (
                value_left-value_right
                if np.isfinite(value_left) and np.isfinite(value_right)
                else np.nan
            )
            if bool(value_only):
                output_rows.append({
                    "belief_value_left": value_left,
                    "belief_value_right": value_right,
                    "belief_value_delta_left_minus_right": value_delta,
                })
            else:
                record = {
                    **row._asdict(), "belief_value_left": value_left,
                    "belief_value_right": value_right,
                    "belief_value_delta_left_minus_right": value_delta,
                    "belief_mean_x_px": float(mean[0]),
                    "belief_mean_y_px": float(mean[1]),
                    "belief_map_x_px": float(mean[0]),
                    "belief_map_y_px": float(mean[1]),
                    "belief_sd_x_px": float(np.sqrt(covariance[0, 0])),
                    "belief_sd_y_px": float(np.sqrt(covariance[1, 1])),
                    "belief_cov_xy_px2": float(covariance[0, 1]),
                    "belief_entropy": float(
                        np.log(2*np.pi*np.e)+.5*np.linalg.slogdet(covariance)[1]
                    ),
                    "cumulative_reward_events_before_step": cumulative_events,
                }
                output_rows.append(record)

            start = int(prepared["event_starts"][row_index])
            count = int(prepared["event_counts"][row_index])
            if bool(store_reward_event_snapshots):
                key = (int(row.trial), int(row.step))
                event_pairs = tuple(zip(
                    prepared["reward_event_lookup"].get(key, ()),
                    prepared["event_update_index_lookup"].get(key, ()),
                ))
            else:
                event_pairs = tuple(
                    (prepared["observation_reward_time"][event_index], event_index)
                    for event_index in range(start, start+count)
                )
            for reward_time, event_index in event_pairs:
                event_in_trial += 1
                reward_snapshot_event += 1
                reward_time = float(reward_time)
                save_reward_snapshot(
                    trial, row.step, event_in_trial, reward_time, "pre_reward"
                )
                if int(event_index) < 0:
                    save_reward_snapshot(
                        trial, row.step, event_in_trial, reward_time,
                        "post_reward",
                    )
                    continue
                observation = prepared["observation_mean"][event_index]
                evidence_mass = max(
                    float(prepared["observation_evidence_mass"][event_index]),
                    1e-6,
                )
                observation_covariance = (
                    prepared["observation_covariance"][event_index]
                    / evidence_mass
                    + (internal_observation_sd_deg*px_per_degree)**2*identity
                )
                innovation_covariance = covariance+observation_covariance
                gain = np.linalg.solve(
                    innovation_covariance.T, covariance.T
                ).T
                mean += gain @ (observation-mean)
                residual = identity-gain
                covariance = (
                    residual @ covariance @ residual.T
                    + gain @ observation_covariance @ gain.T
                )
                covariance = .5*(covariance+covariance.T)
                used_events += 1
                save_reward_snapshot(
                    trial, row.step, event_in_trial, reward_time, "post_reward"
                )
            cumulative_events += int(row.reward_event_count_in_step)
        if bool(store_belief_diagnostics):
            save_snapshot(trial, "trial_end")

    result = {
        "schema": "positive-event-kalman-shared-center-evidence-v3",
        "name": ("positive_event_kalman"
                 if reward_model == "task-informed"
                 else "positive_event_kalman_model_free"),
        "steps": pd.DataFrame(output_rows), "events": reward_events.copy(),
        "snapshots": pd.DataFrame(snapshot_rows),
        "snapshot_beliefs": np.asarray(snapshot_beliefs),
        "reward_event_snapshots": pd.DataFrame(reward_snapshot_rows),
        "reward_event_snapshot_beliefs": np.asarray(
            reward_snapshot_beliefs
        ),
        "x_axis_px": x_axis, "y_axis_px": y_axis,
        "prior": prepared["prior"], "true_center_px": true_center,
        "reward_sigma_px": float(np.nanmedian(
            reward_steps["reward_sigma_px"].to_numpy(dtype=float)
        )),
        "parameters": {
            "grid_shape": grid_shape, "prior_mean_px": prior_mean_px,
            "prior_sd_deg": float(prior_sd_deg),
            "prior_sd_px": float(prior_sd_deg)*px_per_degree,
            "px_per_degree": px_per_degree,
            "internal_observation_sd_deg": internal_observation_sd_deg,
            "process_sd_deg_sqrt_sec": process_sd_deg_sqrt_sec,
            "eligibility_time_constant_sec": float(eligibility_time_constant_sec),
            "refractory_period_sec": float(refractory_period_sec),
            "store_belief_diagnostics": bool(store_belief_diagnostics),
            "value_only": bool(value_only),
            "spatial_evidence": "shared-center-q-v1",
            "reward_model": reward_model, "engine": "numpy",
            "target_value_kernel_normalization": (
                "probability_density"
                if reward_model == "model-free"
                else "physical_reward_field"
            ),
        },
        "diagnostics": {
            "reward_events_used": int(used_events),
            "reward_events_skipped_no_tracking_evidence": int(
                len(reward_events)-used_events
            ),
            "mean_reward_event_tracking_mass": float(np.mean(
                prepared["observation_evidence_mass"]
            )) if used_events else np.nan,
            "minimum_reward_event_tracking_mass": float(np.min(
                prepared["observation_evidence_mass"]
            )) if used_events else np.nan,
        },
        "n_belief_updates": int(used_events),
    }
    if bool(return_prepared):
        result["_kalman_prepared"] = prepared
    return result


def build_model_free_positive_event_kalman_belief(*args, **kwargs):
    """Build point-reward Kalman without a programmed reward-field shape."""
    kwargs["reward_model"] = "model-free"
    return build_positive_event_kalman_belief(*args, **kwargs)


def build_initial_value_models(
    session_data,
    *,
    models=(
        "no_learning", "positive_event", "rescorla_wagner", "ideal_observer",
    ),
    grid_shape=61,
    prior_mean_px=None,
    prior_sd_deg=12.0,
    threshold_sd_points=40.0,
    reward_rate_scale=1.0,
    positive_likelihood_weight=1.0,
    rw_learning_rate=0.05,
    rw_negative_learning_rate=0.005,
    rw_eligibility_time_constant_sec=0.9,
    rw_refractory_period_sec=0.25,
    rw_initial_reward_probability="estimate_by_threshold",
    kalman_internal_observation_sd_deg=1.0,
    kalman_process_sd_deg_sqrt_sec=0.1,
    store_reward_event_snapshots=False,
):
    """Build the fixed-assumption reward-belief model family."""
    requested = tuple(str(value).strip().lower() for value in models)
    allowed = {
        "no_learning", "positive_event", "rescorla_wagner", "ideal_observer",
        "rescorla_wagner_model_free", "positive_event_kalman",
        "positive_event_kalman_model_free",
    }
    unknown = sorted(set(requested).difference(allowed))
    if unknown:
        raise ValueError("Unknown value models: " + ", ".join(unknown))
    ex = session_data["ex"]
    steps = session_data["steps"]
    events = session_data["events"]
    output = {}
    if "no_learning" in requested:
        output["no_learning"] = build_no_learning_belief(
            ex, steps, events,
            grid_shape=grid_shape,
            prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            store_reward_event_snapshots=store_reward_event_snapshots,
        )
    if "positive_event" in requested:
        result = rewlearn.build_causal_reward_belief(
            ex, steps, events,
            grid_shape=grid_shape,
            prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            threshold_noise_points=threshold_sd_points,
            reward_rate_scale=reward_rate_scale,
            likelihood_weight=positive_likelihood_weight,
        )
        result["name"] = "positive_event"
        result["n_belief_updates"] = int(len(result["events"]))
        output["positive_event"] = result
    if "rescorla_wagner" in requested:
        output["rescorla_wagner"] = build_rescorla_wagner_belief(
            ex, steps, events,
            grid_shape=grid_shape,
            prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=rw_learning_rate,
            negative_learning_rate=rw_negative_learning_rate,
            eligibility_time_constant_sec=rw_eligibility_time_constant_sec,
            refractory_period_sec=rw_refractory_period_sec,
            initial_reward_probability=rw_initial_reward_probability,
            store_reward_event_snapshots=store_reward_event_snapshots,
        )
    if "rescorla_wagner_model_free" in requested:
        output["rescorla_wagner_model_free"] = (
            build_model_free_rescorla_wagner_belief(
                ex, steps, events, grid_shape=grid_shape,
                prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                learning_rate=rw_learning_rate,
                negative_learning_rate=rw_negative_learning_rate,
                eligibility_time_constant_sec=rw_eligibility_time_constant_sec,
                refractory_period_sec=rw_refractory_period_sec,
                initial_reward_probability=rw_initial_reward_probability,
                store_reward_event_snapshots=store_reward_event_snapshots,
            )
        )
    for model_name, reward_model in (
        ("positive_event_kalman", "task-informed"),
        ("positive_event_kalman_model_free", "model-free"),
    ):
        if model_name in requested:
            output[model_name] = build_positive_event_kalman_belief(
                ex, steps, events, grid_shape=grid_shape,
                prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                internal_observation_sd_deg=kalman_internal_observation_sd_deg,
                process_sd_deg_sqrt_sec=kalman_process_sd_deg_sqrt_sec,
                eligibility_time_constant_sec=rw_eligibility_time_constant_sec,
                refractory_period_sec=rw_refractory_period_sec,
                reward_model=reward_model,
                store_reward_event_snapshots=store_reward_event_snapshots,
            )
    if "ideal_observer" in requested:
        result = rewlearn.build_ideal_reward_belief(
            ex, steps, events,
            grid_shape=grid_shape,
            prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            threshold_sd_points=threshold_sd_points,
            reward_rate_scale=reward_rate_scale,
            store_reward_event_snapshots=store_reward_event_snapshots,
        )
        result["name"] = "ideal_observer"
        result["n_belief_updates"] = int(len(result["events"]))
        output["ideal_observer"] = result
    return output


def summarize_value_models(models):
    """Return and print comparable final belief summaries."""
    rows = []
    for name, result in models.items():
        snapshots = _map_snapshot_table(result)
        final = snapshots.iloc[-1]
        rows.append({
            "model": name,
            "reward_events_observed": int(len(result.get("events", []))),
            "belief_updates": int(result.get("n_belief_updates", 0)),
            "final_map_x_px": float(final["belief_map_x_px"]),
            "final_map_y_px": float(final["belief_map_y_px"]),
            "final_sd_x_px": float(final["belief_sd_x_px"]),
            "final_sd_y_px": float(final["belief_sd_y_px"]),
            "final_entropy": float(final["belief_entropy"]),
            "final_map_error_deg": float(
                final.get("belief_map_error_deg", np.nan)
            ),
        })
    table = pd.DataFrame(rows)
    print("Initial spatial value-learning models")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return table


def _map_snapshot_table(result):
    """Return snapshots augmented with grid-MAP coordinates and errors."""
    snapshots = result["snapshots"].reset_index(drop=True).copy()
    beliefs = np.asarray(result["snapshot_beliefs"], dtype=float)
    if len(snapshots) != len(beliefs):
        raise ValueError("snapshots and snapshot_beliefs disagree")
    x_axis = np.asarray(result["x_axis_px"], dtype=float)
    y_axis = np.asarray(result["y_axis_px"], dtype=float)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    map_x = np.empty(len(beliefs), dtype=float)
    map_y = np.empty(len(beliefs), dtype=float)
    for index, belief in enumerate(beliefs):
        flat_index = int(np.nanargmax(belief))
        map_x[index] = float(grid_x.ravel()[flat_index])
        map_y[index] = float(grid_y.ravel()[flat_index])
    snapshots["belief_map_x_px"] = map_x
    snapshots["belief_map_y_px"] = map_y
    true_center = result.get("true_center_px")
    if true_center is not None:
        true_center = np.asarray(true_center, dtype=float).reshape(-1)
        if true_center.size >= 2 and np.all(np.isfinite(true_center[:2])):
            snapshots["belief_map_error_px"] = np.hypot(
                map_x-true_center[0], map_y-true_center[1]
            )
            snapshots["belief_map_error_deg"] = (
                snapshots["belief_map_error_px"] / _px_per_degree(result)
            )
    return snapshots


def plot_value_model_comparison(models):
    """Plot final beliefs and MAP-center error over trials."""
    names = list(models)
    figure, axes = plt.subplots(
        2, len(names), figsize=(5.0 * len(names), 8.0),
        squeeze=False, constrained_layout=True,
    )
    image = None
    for column, name in enumerate(names):
        result = models[name]
        belief = np.asarray(result["snapshot_beliefs"][-1], dtype=float)
        extent = [
            result["x_axis_px"][0], result["x_axis_px"][-1],
            result["y_axis_px"][-1], result["y_axis_px"][0],
        ]
        image = axes[0, column].imshow(
            belief, extent=extent, origin="upper", aspect="equal", cmap="magma"
        )
        center = result.get("true_center_px")
        if center is not None:
            _plot_reward_marker(
                axes[0, column], center,
                radius_px=_reward_sigma_px(result),
            )
        snapshots = _map_snapshot_table(result)
        final = snapshots.iloc[-1]
        _plot_map_marker(
            axes[0, column],
            final["belief_map_x_px"], final["belief_map_y_px"],
        )
        axes[0, column].set(
            title=name.replace("_", " "), xlabel="x (px)", ylabel="y (px)"
        )
        axes[0, column].legend(frameon=False, fontsize=8)

        trial_end = snapshots.loc[snapshots["phase"] == "trial_end"]
        if "belief_map_error_deg" in trial_end:
            axes[1, column].plot(
                trial_end["trial"], trial_end["belief_map_error_deg"], lw=2
            )
            axes[1, column].set_ylabel("MAP center error (deg)")
        else:
            axes[1, column].plot(
                trial_end["trial"], trial_end["belief_entropy"], lw=2
            )
            axes[1, column].set_ylabel("belief entropy")
        axes[1, column].set_xlabel("trial")
        axes[1, column].grid(alpha=0.2)
    if image is not None:
        figure.colorbar(image, ax=axes[0].tolist(), shrink=0.75, label="probability")
    return figure, axes


def _px_per_degree(result):
    """Recover the spatial conversion saved with a belief-model result."""
    parameters = result.get("parameters", {})
    value = parameters.get("px_per_degree", np.nan)
    if np.isfinite(value) and value > 0:
        return float(value)
    prior_sd_px = float(parameters.get("prior_sd_px", np.nan))
    prior_sd_deg = float(parameters.get("prior_sd_deg", np.nan))
    if np.isfinite(prior_sd_px) and np.isfinite(prior_sd_deg) and prior_sd_deg > 0:
        return prior_sd_px / prior_sd_deg
    snapshots = result.get("snapshots", pd.DataFrame())
    if {"belief_error_px", "belief_error_deg"}.issubset(snapshots.columns):
        valid = snapshots.loc[
            np.isfinite(snapshots["belief_error_px"])
            & np.isfinite(snapshots["belief_error_deg"])
            & (snapshots["belief_error_deg"] > 0)
        ]
        if not valid.empty:
            return float(np.median(
                valid["belief_error_px"] / valid["belief_error_deg"]
            ))
    raise ValueError("Could not recover pixels-per-degree for a value model")


def value_uncertainty_table(models, credible_mass=0.95):
    """Compute trial-wise spatial uncertainty and true-center calibration.

    ``true_center_hpd_level`` is the smallest highest-posterior-density (HPD)
    credible mass that contains the saved reward center. Thus, values <= .95
    mean that the true center lies inside the 95% HPD region.
    """
    credible_mass = float(credible_mass)
    if not 0 < credible_mass < 1:
        raise ValueError("credible_mass must be between zero and one")
    rows = []
    for name, result in models.items():
        snapshots = _map_snapshot_table(result)
        beliefs = np.asarray(result["snapshot_beliefs"], dtype=float)
        if len(snapshots) != len(beliefs):
            raise ValueError(f"{name}: snapshots and snapshot_beliefs disagree")
        x_axis = np.asarray(result["x_axis_px"], dtype=float)
        y_axis = np.asarray(result["y_axis_px"], dtype=float)
        grid_x, grid_y = np.meshgrid(x_axis, y_axis)
        dx = float(np.median(np.diff(x_axis))) if len(x_axis) > 1 else 1.0
        dy = float(np.median(np.diff(y_axis))) if len(y_axis) > 1 else 1.0
        px_per_degree = _px_per_degree(result)
        cell_area_deg2 = abs(dx * dy) / px_per_degree ** 2
        true_center = result.get("true_center_px")
        if true_center is not None:
            ix = int(np.argmin(np.abs(x_axis - float(true_center[0]))))
            iy = int(np.argmin(np.abs(y_axis - float(true_center[1]))))
        completed_trials = 0
        for index, snapshot in snapshots.iterrows():
            if snapshot["phase"] == "trial_end":
                completed_trials += 1
            belief = np.asarray(beliefs[index], dtype=float)
            belief = belief / np.sum(belief)
            ordered = np.sort(belief.ravel())[::-1]
            cumulative = np.cumsum(ordered)
            n_hpd_cells = int(np.searchsorted(
                cumulative, credible_mass, side="left"
            ) + 1)
            true_hpd_level = np.nan
            if true_center is not None:
                true_probability = belief[iy, ix]
                true_hpd_level = float(np.sum(
                    belief[belief >= true_probability - np.finfo(float).eps]
                ))
            radial_sd_deg = float(np.sqrt(
                max(float(snapshot["belief_sd_x_px"]) ** 2
                    + float(snapshot["belief_sd_y_px"]) ** 2, 0.0)
            ) / px_per_degree)
            rows.append({
                "model": name,
                "trial": int(snapshot["trial"]),
                "phase": snapshot["phase"],
                "completed_trials": completed_trials,
                "cumulative_reward_events": int(
                    snapshot["cumulative_reward_events"]
                ),
                "center_error_deg": float(
                    snapshot.get("belief_map_error_deg", np.nan)
                ),
                "map_center_error_deg": float(
                    snapshot.get("belief_map_error_deg", np.nan)
                ),
                "radial_sd_deg": radial_sd_deg,
                "hpd_area_deg2": n_hpd_cells * cell_area_deg2,
                "true_center_hpd_level": true_hpd_level,
                "true_center_in_hpd": (
                    true_hpd_level <= credible_mass
                    if np.isfinite(true_hpd_level) else np.nan
                ),
                "error_over_radial_sd": (
                    float(snapshot.get("belief_map_error_deg", np.nan))
                    / radial_sd_deg if radial_sd_deg > 0 else np.nan
                ),
            })
    return pd.DataFrame(rows)


def plot_value_uncertainty(models, *, x="trial", credible_mass=0.95):
    """Plot uncertainty contraction and spatial calibration over learning."""
    table = value_uncertainty_table(models, credible_mass=credible_mass)
    if x == "trial":
        x_column, x_label = "completed_trials", "completed trials"
    elif x in {"reward_events", "cumulative_reward_events"}:
        x_column, x_label = "cumulative_reward_events", "cumulative reward events"
    else:
        raise ValueError("x must be 'trial' or 'reward_events'")
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    for name, group in table.groupby("model", sort=False):
        axes[0].plot(group[x_column], group["radial_sd_deg"], marker="o", ms=3,
                     label=name.replace("_", " "))
        axes[1].plot(group[x_column], group["hpd_area_deg2"], marker="o", ms=3)
        axes[2].plot(group[x_column], group["true_center_hpd_level"],
                     marker="o", ms=3)
    axes[0].set_ylabel("belief radial SD (deg)")
    axes[1].set_ylabel(f"{100 * credible_mass:.0f}% HPD area (deg²)")
    axes[2].set_ylabel("HPD mass needed to include true center")
    axes[2].axhline(credible_mass, color="black", ls="--", lw=1,
                    label=f"{100 * credible_mass:.0f}% boundary")
    for axis in axes:
        axis.set_xlabel(x_label)
        axis.grid(alpha=0.2)
    if np.all(table["hpd_area_deg2"] > 0):
        axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    return figure, axes, table


def plot_value_belief_snapshots(
    models, *, trials=(0, 5, 20, 40), contour_masses=(0.50, 0.95)
):
    """Plot spatial belief distributions after selected numbers of trials.

    Trial 0 is the initial prior; trial ``n`` is the posterior after the nth
    selected trial. Colors are normalized to each panel's own peak so that
    both broad early beliefs and concentrated late beliefs remain visible.
    HPD contours preserve a direct view of uncertainty.
    """
    trials = tuple(int(value) for value in trials)
    if not trials or any(value < 0 for value in trials):
        raise ValueError("trials must contain non-negative completed-trial counts")
    contour_masses = tuple(float(value) for value in contour_masses)
    if any(not 0 < value < 1 for value in contour_masses):
        raise ValueError("contour_masses must be between zero and one")

    names = list(models)
    figure, axes = plt.subplots(
        len(names), len(trials),
        figsize=(4.0 * len(trials), 3.7 * len(names)),
        squeeze=False, constrained_layout=True,
    )
    for row, name in enumerate(names):
        result = models[name]
        snapshots = result["snapshots"].reset_index(drop=True)
        beliefs = np.asarray(result["snapshot_beliefs"], dtype=float)
        x_axis = np.asarray(result["x_axis_px"], dtype=float)
        y_axis = np.asarray(result["y_axis_px"], dtype=float)
        grid_x, grid_y = np.meshgrid(x_axis, y_axis)
        extent = [x_axis[0], x_axis[-1], y_axis[-1], y_axis[0]]
        available = int(np.sum(snapshots["phase"] == "trial_end"))
        true_center = result.get("true_center_px")

        snapshot_indices = [0]
        snapshot_indices.extend(
            snapshots.index[snapshots["phase"] == "trial_end"].tolist()
        )
        for column, completed_trials in enumerate(trials):
            if completed_trials > available:
                raise ValueError(
                    f"{name}: requested trial {completed_trials}, but only "
                    f"{available} selected trials are available"
                )
            index = snapshot_indices[completed_trials]
            belief = np.asarray(beliefs[index], dtype=float)
            belief = belief / np.sum(belief)
            peak = float(np.max(belief))
            relative = belief / peak if peak > 0 else belief
            axis = axes[row, column]
            axis.imshow(
                relative, extent=extent, origin="upper", aspect="equal",
                cmap="magma", vmin=0.0, vmax=1.0,
            )

            # Convert desired HPD masses into posterior-density thresholds.
            ordered = np.sort(belief.ravel())[::-1]
            cumulative = np.cumsum(ordered)
            levels = []
            labels = []
            for mass in sorted(contour_masses, reverse=True):
                position = min(
                    int(np.searchsorted(cumulative, mass, side="left")),
                    len(ordered) - 1,
                )
                level = ordered[position] / peak if peak > 0 else np.nan
                if np.isfinite(level) and level > 0:
                    levels.append(level)
                    labels.append(f"{100 * mass:.0f}%")
            if levels:
                unique = sorted(set(levels))
                contour = axis.contour(
                    x_axis, y_axis, relative, levels=unique,
                    colors="white", linewidths=0.8, alpha=0.9,
                )
                label_by_level = {
                    level: labels[levels.index(level)] for level in unique
                }
                axis.clabel(contour, fmt=label_by_level, fontsize=7, inline=True)

            map_index = int(np.nanargmax(belief))
            map_x_px = float(grid_x.ravel()[map_index])
            map_y_px = float(grid_y.ravel()[map_index])
            _plot_map_marker(axis, map_x_px, map_y_px, markersize=9)
            if true_center is not None:
                _plot_reward_marker(
                    axis, true_center, radius_px=_reward_sigma_px(result),
                )
                px_per_degree = float(
                    result.get("parameters", {}).get("px_per_degree", np.nan)
                )
                if np.isfinite(px_per_degree) and px_per_degree > 0:
                    map_error_deg = np.hypot(
                        map_x_px-true_center[0], map_y_px-true_center[1]
                    ) / px_per_degree
                    axis.text(
                        0.02, 0.02,
                        f"MAP error {map_error_deg:.2f} deg",
                        transform=axis.transAxes, ha="left", va="bottom",
                        color="white", fontsize=7,
                        bbox={"facecolor": "black", "alpha": 0.45,
                              "edgecolor": "none", "pad": 2},
                    )
            if row == 0:
                axis.set_title(f"after {completed_trials} trial"
                               f"{'s' if completed_trials != 1 else ''}")
            if column == 0:
                axis.set_ylabel(name.replace("_", " ") + "\ny (px)")
            else:
                axis.set_ylabel("y (px)")
            axis.set_xlabel("x (px)")
    axes[0, -1].legend(frameon=False, fontsize=7, loc="upper right")
    return figure, axes


def _fit_soft_logistic(features, outcome, weights, l2, maxiter):
    """Fit weighted logistic regression to fractional Bernoulli outcomes."""
    features = np.asarray(features, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    weights = np.asarray(weights, dtype=float)

    def objective(beta):
        probability = expit(features @ beta)
        probability = np.clip(probability, 1e-9, 1 - 1e-9)
        nll = -np.sum(weights * (
            outcome * np.log(probability)
            + (1 - outcome) * np.log(1 - probability)
        ))
        penalty = 0.5 * float(l2) * np.sum(beta[1:] ** 2)
        return float(nll + penalty)

    fit = minimize(
        objective, np.zeros(features.shape[1]), method="L-BFGS-B",
        options={"maxiter": int(maxiter)},
    )
    if not fit.success:
        raise RuntimeError("Value-choice fit failed: " + fit.message)
    return np.asarray(fit.x, dtype=float)


def _value_choice_frame(result, min_tracking_probability):
    table = result["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).copy()
    required = {
        "trial", "step", "choice_p_left", "choice_p_right",
        "belief_value_delta_left_minus_right", "t_left_x_px", "t_left_y_px",
        "t_right_x_px", "t_right_y_px", "reward_center_x_px",
        "reward_center_y_px", "gaze_x_px", "gaze_y_px", "gaze_valid",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError("Missing value-choice fields: " + ", ".join(missing))
    p_left = table["choice_p_left"].to_numpy(dtype=float)
    p_right = table["choice_p_right"].to_numpy(dtype=float)
    tracking = p_left + p_right
    table["choice_tracking_probability"] = tracking
    table["choice_left_conditional"] = np.divide(
        p_left, tracking, out=np.full_like(p_left, np.nan), where=tracking > 0
    )
    table["previous_choice_preference"] = (
        table.groupby("trial", sort=False)["choice_left_conditional"].shift(1)
        - 0.5
    ) * 2.0
    table["previous_choice_preference"] = table[
        "previous_choice_preference"
    ].fillna(0.0)
    valid = (
        (tracking >= float(min_tracking_probability))
        & table["gaze_valid"].fillna(False).to_numpy(dtype=bool)
        & np.isfinite(table["choice_left_conditional"])
        & np.isfinite(table["belief_value_delta_left_minus_right"])
    )
    return table.loc[valid].reset_index(drop=True)


def fit_value_choice_models(
    models, *, n_folds=5, seed=2026, min_tracking_probability=0.5,
    l2=1e-3, maxiter=200,
):
    """Trial-cross-validate a value-to-target-selection model.

    The response is the held-out SM3 probability of tracking TLeft,
    conditional on tracking either target. The full model uses causal belief
    value difference and previous target preference. A history-only model is
    fitted on the same folds as the key behavioral benchmark.
    """
    if int(n_folds) < 2:
        raise ValueError("n_folds must be at least two")
    output = {}
    metric_rows = []
    for name, result in models.items():
        table = _value_choice_frame(result, min_tracking_probability)
        trials = np.asarray(sorted(table["trial"].astype(int).unique()))
        if len(trials) < int(n_folds):
            raise ValueError(f"{name}: fewer trials than folds")
        rng = np.random.default_rng(int(seed))
        shuffled = trials.copy()
        rng.shuffle(shuffled)
        fold_trials = np.array_split(shuffled, int(n_folds))
        table["cv_fold"] = -1
        table["cv_p_left_full"] = np.nan
        table["cv_p_left_history"] = np.nan
        table["cv_p_left_null"] = np.nan
        fold_rows = []
        for fold, test_trials in enumerate(fold_trials, start=1):
            test = table["trial"].isin(test_trials).to_numpy()
            train = ~test
            delta_train = table.loc[
                train, "belief_value_delta_left_minus_right"
            ].to_numpy(dtype=float)
            delta_mean = float(np.mean(delta_train))
            delta_sd = float(np.std(delta_train))
            if not np.isfinite(delta_sd) or delta_sd < 1e-12:
                delta_sd = 1.0
            delta_z = (
                table["belief_value_delta_left_minus_right"].to_numpy(dtype=float)
                - delta_mean
            ) / delta_sd
            previous = table["previous_choice_preference"].to_numpy(dtype=float)
            full_features = np.column_stack([
                np.ones(len(table)), delta_z, previous,
            ])
            history_features = np.column_stack([
                np.ones(len(table)), previous,
            ])
            outcome = table["choice_left_conditional"].to_numpy(dtype=float)
            weights = table["choice_tracking_probability"].to_numpy(dtype=float)
            beta_full = _fit_soft_logistic(
                full_features[train], outcome[train], weights[train], l2, maxiter
            )
            beta_history = _fit_soft_logistic(
                history_features[train], outcome[train], weights[train], l2,
                maxiter,
            )
            null_probability = float(np.average(
                outcome[train], weights=weights[train]
            ))
            table.loc[test, "cv_fold"] = fold
            table.loc[test, "cv_p_left_full"] = expit(
                full_features[test] @ beta_full
            )
            table.loc[test, "cv_p_left_history"] = expit(
                history_features[test] @ beta_history
            )
            table.loc[test, "cv_p_left_null"] = null_probability
            fold_rows.append({
                "fold": fold,
                "n_train_trials": int(np.sum(~np.isin(trials, test_trials))),
                "n_test_trials": int(len(test_trials)),
                "value_mean": delta_mean,
                "value_sd": delta_sd,
                "intercept": beta_full[0],
                "beta_value_z": beta_full[1],
                "beta_previous_preference": beta_full[2],
            })

        outcome = table["choice_left_conditional"].to_numpy(dtype=float)
        weights = table["choice_tracking_probability"].to_numpy(dtype=float)

        def score(column):
            probability = np.clip(table[column].to_numpy(dtype=float), 1e-9, 1-1e-9)
            return float(-np.sum(weights * (
                outcome * np.log(probability)
                + (1-outcome) * np.log(1-probability)
            )) / np.sum(weights))

        nll_full = score("cv_p_left_full")
        nll_history = score("cv_p_left_history")
        nll_null = score("cv_p_left_null")

        def brier(column):
            probability = table[column].to_numpy(dtype=float)
            return float(np.average(
                (probability - outcome) ** 2, weights=weights
            ))

        brier_full = brier("cv_p_left_full")
        brier_history = brier("cv_p_left_history")
        brier_null = brier("cv_p_left_null")
        metric_rows.append({
            "model": name,
            "n_trials": len(trials),
            "effective_tracking_steps": float(np.sum(weights)),
            "cv_nll_full": nll_full,
            "cv_nll_history": nll_history,
            "cv_nll_null": nll_null,
            "cv_delta_nll_vs_history": nll_full - nll_history,
            "value_gain_bits_per_step": (nll_history - nll_full) / np.log(2),
            "cv_pseudo_r2_vs_null": 1.0 - nll_full / nll_null,
            "cv_pseudo_r2_vs_history": 1.0 - nll_full / nll_history,
            "cv_brier_full": brier_full,
            "cv_brier_history": brier_history,
            "cv_brier_null": brier_null,
        })
        output[name] = {
            "predictions": table,
            "fold_parameters": pd.DataFrame(fold_rows),
        }
    metrics = pd.DataFrame(metric_rows)
    print("Cross-validated value-to-target-selection fits")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    return {"models": output, "metrics": metrics, "config": {
        "n_folds": int(n_folds), "seed": int(seed),
        "min_tracking_probability": float(min_tracking_probability),
        "l2": float(l2),
    }}


def plot_value_choice_distance(
    choice_fit, models, *, smooth_trials=5, show_raw=True, lines=None
):
    """Plot held-out value-choice predictions as reward distance by trial."""
    if not choice_fit.get("models"):
        raise ValueError("choice_fit contains no fitted models")
    first_name = next(iter(choice_fit["models"]))
    reference = choice_fit["models"][first_name]["predictions"].copy()
    px_per_degree = _px_per_degree(models[first_name])
    center = reference[["reward_center_x_px", "reward_center_y_px"]].to_numpy(float)
    left = reference[["t_left_x_px", "t_left_y_px"]].to_numpy(float)
    right = reference[["t_right_x_px", "t_right_y_px"]].to_numpy(float)
    gaze = reference[["gaze_x_px", "gaze_y_px"]].to_numpy(float)
    left_distance = np.linalg.norm(left - center, axis=1) / px_per_degree
    right_distance = np.linalg.norm(right - center, axis=1) / px_per_degree
    reference["measured_gaze_deg"] = np.linalg.norm(
        gaze - center, axis=1
    ) / px_per_degree
    observed_left = reference["choice_left_conditional"].to_numpy(float)
    reference["hmm_selected_target_deg"] = (
        observed_left * left_distance + (1-observed_left) * right_distance
    )
    reference["random_target_deg"] = 0.5 * (left_distance + right_distance)
    reference["perfect_nearest_deg"] = np.minimum(left_distance, right_distance)
    for name, fitted in choice_fit["models"].items():
        current = fitted["predictions"].set_index(["trial", "step"])
        key = pd.MultiIndex.from_frame(reference[["trial", "step"]])
        p_left = current.reindex(key)["cv_p_left_full"].to_numpy(float)
        reference[f"predicted_{name}_deg"] = (
            p_left * left_distance + (1-p_left) * right_distance
        )

    columns = [
        "measured_gaze_deg", "hmm_selected_target_deg", "random_target_deg",
        "perfect_nearest_deg",
    ] + [f"predicted_{name}_deg" for name in choice_fit["models"]]
    rows = []
    for trial, group in reference.groupby("trial", sort=True):
        weights = group["choice_tracking_probability"].to_numpy(float)
        row = {"trial": int(trial), "n_steps": len(group)}
        for column in columns:
            values = group[column].to_numpy(float)
            valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
            row[column] = (
                float(np.average(values[valid], weights=weights[valid]))
                if np.any(valid) else np.nan
            )
        rows.append(row)
    trial_table = pd.DataFrame(rows)

    smooth_trials = int(smooth_trials)
    if smooth_trials < 1:
        raise ValueError("smooth_trials must be at least one")
    available_lines = {
        "measured_gaze", "hmm_target", "random_target", "perfect_nearest",
        *choice_fit["models"].keys(),
    }
    selected_lines = (
        available_lines if lines is None else {str(value) for value in lines}
    )
    unknown_lines = selected_lines.difference(available_lines)
    if unknown_lines:
        raise ValueError("Unknown plot lines: " + ", ".join(sorted(unknown_lines)))

    def smooth(column):
        if smooth_trials == 1:
            return trial_table[column]
        return trial_table[column].rolling(
            window=smooth_trials, center=True,
            min_periods=max(1, smooth_trials // 2),
        ).mean()

    figure, axis = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    if "measured_gaze" in selected_lines and show_raw and smooth_trials > 1:
        axis.plot(
            trial_table["trial"], trial_table["measured_gaze_deg"],
            color="green", lw=0.8, alpha=0.20, label="measured gaze (raw)",
        )
    if "measured_gaze" in selected_lines:
        axis.plot(
            trial_table["trial"], smooth("measured_gaze_deg"),
            color="green", lw=2.4,
            label=(f"measured gaze ({smooth_trials}-trial mean)"
                   if smooth_trials > 1 else "measured gaze"),
        )
    if "hmm_target" in selected_lines:
        axis.plot(
            trial_table["trial"], smooth("hmm_selected_target_deg"),
            color="0.45", lw=1.3, label="HMM-inferred tracked target",
        )
    colors = plt.cm.viridis(np.linspace(
        0.15, 0.85, max(len(choice_fit["models"]), 2)
    ))
    for color, name in zip(colors, choice_fit["models"]):
        if name not in selected_lines:
            continue
        model_color = {
            "no_learning": "#d62728",
            "positive_event": "#9467bd",
            "rescorla_wagner": "#009E73",
            "ideal_observer": "#1f77b4",
        }.get(name, color)
        axis.plot(
            trial_table["trial"], smooth(f"predicted_{name}_deg"),
            color=model_color, lw=2.3 if name == "no_learning" else 1.8,
            label=name.replace("_", " ") + " (held-out fit)",
        )
    if "random_target" in selected_lines:
        axis.plot(
            trial_table["trial"], smooth("random_target_deg"),
            color="black", ls="--", lw=1.7,
            label="random target (no knowledge)",
        )
    if "perfect_nearest" in selected_lines:
        axis.plot(
            trial_table["trial"], smooth("perfect_nearest_deg"),
            color="black", ls=":", lw=2.0,
            label="reward-nearest target (perfect)",
        )
    axis.set(
        xlabel="trial",
        ylabel="mean distance from true reward center (deg)",
        title="Measured gaze and belief-guided target policy",
    )
    axis.grid(alpha=0.2)
    if selected_lines:
        axis.legend(frameon=False, fontsize=8, ncol=2)
    metric_rows = []
    prediction_columns = {
        **{
            name: f"predicted_{name}_deg"
            for name in choice_fit["models"]
        },
        "random_target": "random_target_deg",
        "perfect_nearest": "perfect_nearest_deg",
    }
    for name, column in prediction_columns.items():
        predicted = trial_table[column].to_numpy(float)
        measured = trial_table["measured_gaze_deg"].to_numpy(float)
        hmm_target = trial_table["hmm_selected_target_deg"].to_numpy(float)
        valid_gaze = np.isfinite(predicted) & np.isfinite(measured)
        valid_target = np.isfinite(predicted) & np.isfinite(hmm_target)

        def r_squared(observed, estimate, valid):
            observed = observed[valid]
            estimate = estimate[valid]
            denominator = np.sum((observed - np.mean(observed)) ** 2)
            if len(observed) < 2 or denominator <= 0:
                return np.nan
            return float(1.0 - np.sum((estimate - observed) ** 2) / denominator)

        metric_rows.append({
            "prediction": name,
            "trial_rmse_to_measured_gaze_deg": float(np.sqrt(np.mean(
                (predicted[valid_gaze] - measured[valid_gaze]) ** 2
            ))),
            "trial_r2_to_measured_gaze": r_squared(
                measured, predicted, valid_gaze
            ),
            "trial_bias_vs_measured_gaze_deg": float(np.mean(
                predicted[valid_gaze] - measured[valid_gaze]
            )),
            "trial_rmse_to_hmm_target_deg": float(np.sqrt(np.mean(
                (predicted[valid_target] - hmm_target[valid_target]) ** 2
            ))),
            "trial_r2_to_hmm_target": r_squared(
                hmm_target, predicted, valid_target
            ),
        })
    distance_metrics = pd.DataFrame(metric_rows)
    return figure, axis, trial_table, distance_metrics


def explore_value_choice_distance(
    choice_fit, models, *, smooth_trials=5, max_smoothing=25
):
    """Interactive selector for held-out reward-distance plot lines."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError(
            "The interactive distance plot requires ipywidgets"
        ) from exc

    labels = {
        "measured_gaze": "Measured gaze",
        "hmm_target": "HMM tracked target",
        "random_target": "Random target",
        "perfect_nearest": "Perfect reward-nearest",
    }
    checkboxes = {
        "measured_gaze": widgets.Checkbox(
            value=True, description=labels["measured_gaze"], indent=False
        ),
        "hmm_target": widgets.Checkbox(
            value=True, description=labels["hmm_target"], indent=False
        ),
    }
    for name in choice_fit["models"]:
        checkboxes[name] = widgets.Checkbox(
            value=True, description=name.replace("_", " "), indent=False
        )
    checkboxes["random_target"] = widgets.Checkbox(
        value=True, description=labels["random_target"], indent=False
    )
    checkboxes["perfect_nearest"] = widgets.Checkbox(
        value=True, description=labels["perfect_nearest"], indent=False
    )
    smoothing = widgets.IntSlider(
        value=max(1, int(smooth_trials)), min=1, max=max(1, int(max_smoothing)),
        step=1, description="Smooth trials:", continuous_update=False,
        style={"description_width": "100px"},
        layout=widgets.Layout(width="380px"),
    )
    show_raw = widgets.Checkbox(
        value=True, description="Show raw measured gaze", indent=False
    )
    output = widgets.Output()

    def render(change=None):
        selected = [name for name, widget in checkboxes.items() if widget.value]
        with output:
            clear_output(wait=True)
            figure, _, _, metrics = plot_value_choice_distance(
                choice_fit, models, smooth_trials=smoothing.value,
                show_raw=show_raw.value, lines=selected,
            )
            metric_names = [
                name for name in selected
                if name in set(metrics["prediction"])
            ]
            if metric_names:
                display(metrics.loc[
                    metrics["prediction"].isin(metric_names)
                ].round(4))
            display(figure)
            plt.close(figure)

    for widget in [*checkboxes.values(), smoothing, show_raw]:
        widget.observe(render, names="value")
    controls = widgets.VBox([
        widgets.HBox(list(checkboxes.values())[:4]),
        widgets.HBox(list(checkboxes.values())[4:]),
        widgets.HBox([smoothing, show_raw]),
    ])
    render()
    return widgets.VBox([controls, output])


def _switch_hazard_probability(features, beta, duration):
    log_rate = np.clip(np.asarray(features) @ np.asarray(beta), -25.0, 15.0)
    return -np.expm1(-np.exp(log_rate) * np.asarray(duration, dtype=float))


def _fit_soft_switch_hazard(features, outcome, weights, duration, l2, maxiter):
    features = np.asarray(features, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    weights = np.asarray(weights, dtype=float)
    duration = np.asarray(duration, dtype=float)
    initial_rate = max(
        float(np.sum(weights * outcome) / np.sum(weights * duration)), 1e-5
    )
    initial = np.zeros(features.shape[1], dtype=float)
    initial[0] = np.log(initial_rate)

    def objective(beta):
        probability = np.clip(
            _switch_hazard_probability(features, beta, duration), 1e-9, 1-1e-9
        )
        nll = -np.sum(weights * (
            outcome * np.log(probability)
            + (1-outcome) * np.log(1-probability)
        ))
        return float(nll + 0.5 * float(l2) * np.sum(beta[1:] ** 2))

    fit = minimize(
        objective, initial, method="L-BFGS-B",
        options={"maxiter": int(maxiter)},
    )
    if not fit.success:
        raise RuntimeError("Value-switch hazard fit failed: " + fit.message)
    return np.asarray(fit.x, dtype=float)


def _latency_aligned_switch_predictors(
    table, latency_spread_ms, px_per_degree=None,
):
    """Gaussian-average switch predictors around t - fitted SM3 latency."""
    required = {
        "sm3_sensorimotor_latency_ms", "belief_value_delta_left_minus_right",
        "sensory_sd_TLeft_deg", "sensory_sd_TRight_deg",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(
            "Latency alignment requires updated SM3 fields: "
            + ", ".join(missing)
        )
    spread_s = float(latency_spread_ms) / 1000.0
    if not np.isfinite(spread_s) or spread_s <= 0:
        raise ValueError("latency_spread_ms must be finite and greater than zero")
    gaussian_sd_s = spread_s / 2.0
    output = table.copy()
    n_rows = len(output)
    aligned_delta = np.full(n_rows, np.nan)
    aligned_left_sd = np.full(n_rows, np.nan)
    aligned_right_sd = np.full(n_rows, np.nan)
    center_time = np.full(n_rows, np.nan)
    window_count = np.zeros(n_rows, dtype=int)
    columns = (
        "belief_value_delta_left_minus_right",
        "sensory_sd_TLeft_deg", "sensory_sd_TRight_deg",
    )
    destinations = [aligned_delta, aligned_left_sd, aligned_right_sd]
    geometry_columns = ()
    if px_per_degree is not None:
        px_per_degree = float(px_per_degree)
        if not np.isfinite(px_per_degree) or px_per_degree <= 0:
            raise ValueError("px_per_degree must be finite and positive")
        geometry_required = {
            "gaze_x_px", "gaze_y_px", "t_left_x_px", "t_left_y_px",
            "t_right_x_px", "t_right_y_px", "reward_center_x_px",
            "reward_center_y_px",
        }
        missing_geometry = sorted(geometry_required.difference(output.columns))
        if missing_geometry:
            raise ValueError(
                "Latency-aligned geometry requires: "
                + ", ".join(missing_geometry)
            )
        gaze = output[["gaze_x_px", "gaze_y_px"]].to_numpy(dtype=float)
        left_target = output[["t_left_x_px", "t_left_y_px"]].to_numpy(dtype=float)
        right_target = output[["t_right_x_px", "t_right_y_px"]].to_numpy(dtype=float)
        output["gaze_distance_left_deg"] = np.linalg.norm(
            gaze-left_target, axis=1
        ) / px_per_degree
        output["gaze_distance_right_deg"] = np.linalg.norm(
            gaze-right_target, axis=1
        ) / px_per_degree
        if "gaze_valid" in output:
            invalid_gaze = ~output["gaze_valid"].fillna(False).to_numpy(dtype=bool)
            output.loc[invalid_gaze, [
                "gaze_distance_left_deg", "gaze_distance_right_deg",
            ]] = np.nan
        output["target_separation_deg"] = np.linalg.norm(
            left_target-right_target, axis=1
        ) / px_per_degree
        combined_sensory_sd = np.sqrt(
            output["sensory_sd_TLeft_deg"].to_numpy(dtype=float)**2
            + output["sensory_sd_TRight_deg"].to_numpy(dtype=float)**2
        )
        separation = output["target_separation_deg"].to_numpy(dtype=float)
        ambiguity = np.full(n_rows, np.nan)
        valid_ambiguity = (
            np.isfinite(separation) & np.isfinite(combined_sensory_sd)
            & (combined_sensory_sd > 0)
        )
        ambiguity[valid_ambiguity] = np.exp(-0.5 * (
            separation[valid_ambiguity]
            / combined_sensory_sd[valid_ambiguity]
        )**2)
        ambiguity[np.isfinite(separation) & (separation == 0)] = 1.0
        output["target_ambiguity"] = np.clip(ambiguity, 0.0, 1.0)
        reward_center = output[
            ["reward_center_x_px", "reward_center_y_px"]
        ].to_numpy(dtype=float)
        output["reward_distance_left_deg"] = np.linalg.norm(
            left_target-reward_center, axis=1
        ) / px_per_degree
        output["reward_distance_right_deg"] = np.linalg.norm(
            right_target-reward_center, axis=1
        ) / px_per_degree
        geometry_columns = (
            "gaze_distance_left_deg", "gaze_distance_right_deg",
            "target_separation_deg", "reward_distance_left_deg",
            "reward_distance_right_deg", "target_ambiguity",
        )
        destinations.extend([
            np.full(n_rows, np.nan), np.full(n_rows, np.nan),
            np.full(n_rows, np.nan), np.full(n_rows, np.nan),
            np.full(n_rows, np.nan), np.full(n_rows, np.nan),
        ])
    columns = (*columns, *geometry_columns)
    for _, group in output.groupby("trial", sort=False):
        indices = group.index.to_numpy(dtype=int)
        time = group["step_onset_abs"].to_numpy(dtype=float)
        latency = group["sm3_sensorimotor_latency_ms"].to_numpy(dtype=float)
        values = [group[column].to_numpy(dtype=float) for column in columns]
        for local_index, row_index in enumerate(indices):
            if not np.isfinite(time[local_index]) or not np.isfinite(latency[local_index]):
                continue
            center = time[local_index] - latency[local_index] / 1000.0
            start = int(np.searchsorted(time, center - spread_s, side="left"))
            stop = int(np.searchsorted(
                time, min(center + spread_s, time[local_index]), side="right"
            ))
            if stop <= start:
                continue
            candidate_time = time[start:stop]
            base_weight = np.exp(-0.5 * (
                (candidate_time - center) / gaussian_sd_s
            ) ** 2)
            center_time[row_index] = center
            window_count[row_index] = stop - start
            for source, destination in zip(values, destinations):
                selected = source[start:stop]
                valid = np.isfinite(selected) & np.isfinite(base_weight)
                if np.any(valid):
                    destination[row_index] = float(np.average(
                        selected[valid], weights=base_weight[valid]
                    ))
    output["latency_aligned_value_delta"] = aligned_delta
    output["latency_aligned_sensory_sd_left_deg"] = aligned_left_sd
    output["latency_aligned_sensory_sd_right_deg"] = aligned_right_sd
    if geometry_columns:
        output["latency_aligned_gaze_distance_left_deg"] = destinations[3]
        output["latency_aligned_gaze_distance_right_deg"] = destinations[4]
        output["latency_aligned_target_separation_deg"] = destinations[5]
        output["latency_aligned_reward_distance_left_deg"] = destinations[6]
        output["latency_aligned_reward_distance_right_deg"] = destinations[7]
        output["latency_aligned_target_ambiguity"] = destinations[8]
    output["value_predictor_time_abs"] = center_time
    trial_start = output.groupby("trial", sort=False)[
        "step_onset_abs"
    ].transform("min").to_numpy(dtype=float)
    output["latency_aligned_trial_time_sec"] = np.maximum(
        center_time-trial_start, 0.0
    )
    output["latency_window_n_steps"] = window_count
    output["latency_spread_ms"] = float(latency_spread_ms)
    output["latency_gaussian_sd_ms"] = float(latency_spread_ms) / 2.0
    return output


def _build_latency_value_alignment(table, latency_spread_ms):
    """Precompute the fixed Gaussian alignment used by the value predictor."""
    spread_s = float(latency_spread_ms) / 1000.0
    if not np.isfinite(spread_s) or spread_s <= 0:
        raise ValueError("latency_spread_ms must be finite and greater than zero")
    gaussian_sd_s = spread_s / 2.0
    valid_value = np.isfinite(
        table["belief_value_delta_left_minus_right"].to_numpy(dtype=float)
    )
    destination_rows = []
    source_rows = []
    normalized_weights = []
    for _, group in table.groupby("trial", sort=False):
        indices = group.index.to_numpy(dtype=int)
        time = group["step_onset_abs"].to_numpy(dtype=float)
        latency = group["sm3_sensorimotor_latency_ms"].to_numpy(dtype=float)
        for local_index, row_index in enumerate(indices):
            if not np.isfinite(time[local_index]) or not np.isfinite(
                latency[local_index]
            ):
                continue
            center = time[local_index] - latency[local_index] / 1000.0
            start = int(np.searchsorted(time, center-spread_s, side="left"))
            stop = int(np.searchsorted(
                time, min(center+spread_s, time[local_index]), side="right"
            ))
            if stop <= start:
                continue
            candidate_indices = indices[start:stop]
            candidate_time = time[start:stop]
            weights = np.exp(-0.5*((
                candidate_time-center
            )/gaussian_sd_s)**2)
            valid = valid_value[candidate_indices] & np.isfinite(weights)
            if not np.any(valid):
                continue
            weights = weights[valid]
            weights = weights/np.sum(weights)
            sources = candidate_indices[valid]
            destination_rows.extend([int(row_index)]*len(sources))
            source_rows.extend(sources.tolist())
            normalized_weights.extend(weights.tolist())
    return {
        "n_rows": int(len(table)),
        "valid_value": valid_value,
        "destination_rows": np.asarray(destination_rows, dtype=int),
        "source_rows": np.asarray(source_rows, dtype=int),
        "weights": np.asarray(normalized_weights, dtype=float),
    }


def _apply_latency_value_alignment(values, alignment):
    """Apply a cached value-alignment operator to one RW trajectory."""
    values = np.asarray(values, dtype=float)
    if len(values) != int(alignment["n_rows"]):
        raise ValueError("RW value trajectory changed length")
    valid = np.isfinite(values)
    if not np.array_equal(valid, alignment["valid_value"]):
        raise RuntimeError("RW value missingness changed across learning rates")
    output = np.full(len(values), np.nan)
    destinations = alignment["destination_rows"]
    if len(destinations):
        weighted = alignment["weights"]*values[alignment["source_rows"]]
        sums = np.bincount(destinations, weights=weighted, minlength=len(values))
        covered = np.bincount(destinations, minlength=len(values)) > 0
        output[covered] = sums[covered]
    return output


def _value_switch_frame(
    result, min_tracking_probability, hard_state_probability, max_gap_sec,
    latency_spread_ms=25.0,
):
    table = result["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True)
    table = _latency_aligned_switch_predictors(
        table, latency_spread_ms, px_per_degree=_px_per_degree(result),
    )
    p_left = table["choice_p_left"].to_numpy(dtype=float)
    p_right = table["choice_p_right"].to_numpy(dtype=float)
    tracking = p_left + p_right
    conditional_left = np.divide(
        p_left, tracking, out=np.full_like(p_left, np.nan), where=tracking > 0
    )
    table["choice_tracking_probability"] = tracking
    table["choice_left_conditional"] = conditional_left
    xi_columns = ("choice_xi_LL", "choice_xi_LR", "choice_xi_RL", "choice_xi_RR")
    if not set(xi_columns).issubset(table.columns):
        raise ValueError(
            "Directional pairwise HMM posteriors are required. Reload value_session "
            "with the updated vallearn loader, then rebuild value_models."
        )
    grouped = table.groupby("trial", sort=False)
    table["previous_left_conditional"] = grouped[
        "choice_left_conditional"
    ].shift(1)
    table["previous_tracking_probability"] = grouped[
        "choice_tracking_probability"
    ].shift(1)
    table["previous_gaze_valid"] = grouped["gaze_valid"].shift(1)
    table["previous_step_onset_abs"] = grouped["step_onset_abs"].shift(1)
    table["transition_duration_sec"] = (
        table["step_onset_abs"] - table["previous_step_onset_abs"]
    )
    # Posterior expected run length conditional on each current target state.
    # For state j, E[age_t | z_t=j] is updated by the posterior probability
    # that the state also occupied j at t-1; arrivals from the other target or
    # the non-tracking state therefore reset the inherited component to zero.
    expected_left_age = np.zeros(len(table), dtype=float)
    expected_right_age = np.zeros(len(table), dtype=float)
    for _, trial_rows in table.groupby("trial", sort=False):
        indices = trial_rows.index.to_numpy(dtype=int)
        for position in range(1, len(indices)):
            current_index = indices[position]
            previous_index = indices[position-1]
            dt = float(table.at[current_index, "transition_duration_sec"])
            if not np.isfinite(dt) or dt <= 0 or dt > float(max_gap_sec):
                continue
            current_left = float(table.at[current_index, "choice_p_left"])
            current_right = float(table.at[current_index, "choice_p_right"])
            xi_left_stay = float(table.at[current_index, "choice_xi_LL"])
            xi_right_stay = float(table.at[current_index, "choice_xi_RR"])
            left_stay = (
                np.clip(xi_left_stay/current_left, 0.0, 1.0)
                if np.isfinite(current_left) and current_left > 0
                and np.isfinite(xi_left_stay) else 0.0
            )
            right_stay = (
                np.clip(xi_right_stay/current_right, 0.0, 1.0)
                if np.isfinite(current_right) and current_right > 0
                and np.isfinite(xi_right_stay) else 0.0
            )
            expected_left_age[current_index] = (
                dt + left_stay*expected_left_age[previous_index]
            )
            expected_right_age[current_index] = (
                dt + right_stay*expected_right_age[previous_index]
            )
    table["expected_bout_age_left_sec"] = expected_left_age
    table["expected_bout_age_right_sec"] = expected_right_age
    table["previous_bout_age_left_sec"] = grouped[
        "expected_bout_age_left_sec"
    ].shift(1)
    table["previous_bout_age_right_sec"] = grouped[
        "expected_bout_age_right_sec"
    ].shift(1)
    previous = table["previous_left_conditional"].to_numpy(dtype=float)
    current = table["choice_left_conditional"].to_numpy(dtype=float)
    table["marginal_target_probability_change"] = np.abs(current - previous)
    xi_ll, xi_lr, xi_rl, xi_rr = (
        table[column].to_numpy(dtype=float) for column in xi_columns
    )
    target_pair_mass = xi_ll + xi_lr + xi_rl + xi_rr
    q_ll = np.divide(
        xi_ll, target_pair_mass, out=np.full_like(xi_ll, np.nan),
        where=target_pair_mass > 0,
    )
    q_lr = np.divide(
        xi_lr, target_pair_mass, out=np.full_like(xi_lr, np.nan),
        where=target_pair_mass > 0,
    )
    q_rl = np.divide(
        xi_rl, target_pair_mass, out=np.full_like(xi_rl, np.nan),
        where=target_pair_mass > 0,
    )
    q_rr = np.divide(
        xi_rr, target_pair_mass, out=np.full_like(xi_rr, np.nan),
        where=target_pair_mass > 0,
    )
    previous_confidence = np.maximum(previous, 1-previous)
    current_confidence = np.maximum(current, 1-current)
    table["hard_transition_available"] = (
        (previous_confidence >= float(hard_state_probability))
        & (current_confidence >= float(hard_state_probability))
    )
    duration = table["transition_duration_sec"].to_numpy(dtype=float)
    valid = (
        (table["choice_tracking_probability"] > float(min_tracking_probability))
        & (table["previous_tracking_probability"] > float(min_tracking_probability))
        & table["gaze_valid"].fillna(False).to_numpy(dtype=bool)
        & table["previous_gaze_valid"].fillna(False).to_numpy(dtype=bool)
        & np.isfinite(table["latency_aligned_value_delta"])
        & np.isfinite(target_pair_mass) & (target_pair_mass > 0)
        & np.isfinite(duration) & (duration > 0)
        & (duration <= float(max_gap_sec))
    )
    base = table.loc[valid].copy()
    valid_index = np.flatnonzero(valid)
    value_delta = base["latency_aligned_value_delta"].to_numpy(dtype=float)
    base_previous = previous[valid_index]
    base_current = current[valid_index]
    base_hard = base["hard_transition_available"].to_numpy(dtype=bool)

    left_risk = q_ll[valid_index] + q_lr[valid_index]
    left = base.copy()
    left["switch_direction"] = "TLeft_to_TRight"
    left["value_advantage_other_minus_current"] = -value_delta
    left["soft_switch_probability"] = np.divide(
        q_lr[valid_index], left_risk,
        out=np.full_like(left_risk, np.nan), where=left_risk > 0,
    )
    left["transition_weight"] = target_pair_mass[valid_index] * left_risk
    left["hard_transition_available"] = base_hard & (base_previous >= 0.5)
    left["hard_switch"] = (base_current < 0.5).astype(float)
    if "latency_aligned_sensory_sd_right_deg" in left:
        left["sensory_sd_other_deg"] = left[
            "latency_aligned_sensory_sd_right_deg"
        ].to_numpy(dtype=float)
    left["gaze_error_tracked_deg"] = left[
        "latency_aligned_gaze_distance_left_deg"
    ].to_numpy(dtype=float)
    left["gaze_distance_other_deg"] = left[
        "latency_aligned_gaze_distance_right_deg"
    ].to_numpy(dtype=float)
    left["true_reward_distance_current_deg"] = left[
        "latency_aligned_reward_distance_left_deg"
    ].to_numpy(dtype=float)
    left["true_reward_distance_other_deg"] = left[
        "latency_aligned_reward_distance_right_deg"
    ].to_numpy(dtype=float)
    left["true_reward_closeness_advantage_other_deg"] = (
        left["true_reward_distance_current_deg"]
        - left["true_reward_distance_other_deg"]
    )
    left["bout_age_sec"] = left[
        "previous_bout_age_left_sec"
    ].to_numpy(dtype=float)

    right_risk = q_rl[valid_index] + q_rr[valid_index]
    right = base.copy()
    right["switch_direction"] = "TRight_to_TLeft"
    right["value_advantage_other_minus_current"] = value_delta
    right["soft_switch_probability"] = np.divide(
        q_rl[valid_index], right_risk,
        out=np.full_like(right_risk, np.nan), where=right_risk > 0,
    )
    right["transition_weight"] = target_pair_mass[valid_index] * right_risk
    right["hard_transition_available"] = base_hard & (base_previous < 0.5)
    right["hard_switch"] = (base_current >= 0.5).astype(float)
    if "latency_aligned_sensory_sd_left_deg" in right:
        right["sensory_sd_other_deg"] = right[
            "latency_aligned_sensory_sd_left_deg"
        ].to_numpy(dtype=float)
    right["gaze_error_tracked_deg"] = right[
        "latency_aligned_gaze_distance_right_deg"
    ].to_numpy(dtype=float)
    right["gaze_distance_other_deg"] = right[
        "latency_aligned_gaze_distance_left_deg"
    ].to_numpy(dtype=float)
    right["true_reward_distance_current_deg"] = right[
        "latency_aligned_reward_distance_right_deg"
    ].to_numpy(dtype=float)
    right["true_reward_distance_other_deg"] = right[
        "latency_aligned_reward_distance_left_deg"
    ].to_numpy(dtype=float)
    right["true_reward_closeness_advantage_other_deg"] = (
        right["true_reward_distance_current_deg"]
        - right["true_reward_distance_other_deg"]
    )
    right["bout_age_sec"] = right[
        "previous_bout_age_right_sec"
    ].to_numpy(dtype=float)

    directional = pd.concat([left, right], ignore_index=True)
    directional = directional.loc[
        np.isfinite(directional["soft_switch_probability"])
        & np.isfinite(directional["transition_weight"])
        & (directional["transition_weight"] > 0)
    ]
    return directional.sort_values(
        ["trial", "step_onset_abs", "switch_direction"], kind="stable"
    ).reset_index(drop=True)


def _hard_transition_metrics(outcome, probability):
    outcome = np.asarray(outcome, dtype=int)
    probability = np.asarray(probability, dtype=float)
    valid = np.isfinite(probability) & np.isin(outcome, [0, 1])
    outcome = outcome[valid]
    probability = probability[valid]
    positives = int(np.sum(outcome == 1))
    negatives = int(np.sum(outcome == 0))
    if positives == 0 or negatives == 0:
        return np.nan, np.nan, positives, negatives
    order = np.argsort(-probability, kind="stable")
    ordered_outcome = outcome[order]
    precision = np.cumsum(ordered_outcome) / np.arange(1, len(outcome)+1)
    average_precision = float(np.sum(
        precision * ordered_outcome
    ) / positives)
    ranks = pd.Series(probability).rank(method="average").to_numpy(dtype=float)
    auc = float((
        np.sum(ranks[outcome == 1]) - positives * (positives + 1) / 2
    ) / (positives * negatives))
    return average_precision, auc, positives, negatives


def fit_value_switch_models(
    models, *, n_folds=5, seed=2026, min_tracking_probability=0.5,
    hard_state_probability=0.9, max_gap_sec=0.1,
    latency_spread_ms=25.0, l2=1e-3, maxiter=200,
):
    """Fit directional value-dependent hazards and held-out rollouts.

    Each eligible transition contributes an L-to-R and an R-to-L risk row.
    Their outcomes and exposure weights come from the corresponding pairwise
    HMM posterior cells, avoiding soft averaging of the origin identity.
    """
    output = {}
    metric_rows = []
    for name, result in models.items():
        transitions = _value_switch_frame(
            result, min_tracking_probability, hard_state_probability,
            max_gap_sec, latency_spread_ms,
        )
        trials = np.asarray(sorted(transitions["trial"].astype(int).unique()))
        if len(trials) < int(n_folds):
            raise ValueError(f"{name}: fewer usable trials than folds")
        shuffled = trials.copy()
        np.random.default_rng(int(seed)).shuffle(shuffled)
        fold_trials = np.array_split(shuffled, int(n_folds))
        transitions["cv_fold"] = -1
        transitions["cv_switch_probability"] = np.nan
        transitions["cv_switch_probability_null"] = np.nan
        fold_rows = []
        fold_fits = {}
        outcome = transitions["soft_switch_probability"].to_numpy(float)
        weights = transitions["transition_weight"].to_numpy(float)
        duration = transitions["transition_duration_sec"].to_numpy(float)
        for fold, test_trials in enumerate(fold_trials, start=1):
            test = transitions["trial"].isin(test_trials).to_numpy()
            train = ~test
            advantage_train = transitions.loc[
                train, "value_advantage_other_minus_current"
            ].to_numpy(dtype=float)
            train_weights = weights[train]
            advantage_mean = float(np.average(
                advantage_train, weights=train_weights
            ))
            advantage_sd = float(np.sqrt(np.average(
                (advantage_train - advantage_mean) ** 2,
                weights=train_weights,
            )))
            if not np.isfinite(advantage_sd) or advantage_sd < 1e-12:
                advantage_sd = 1.0
            advantage_z = (
                transitions["value_advantage_other_minus_current"].to_numpy(float)
                - advantage_mean
            ) / advantage_sd
            full_features = np.column_stack([np.ones(len(transitions)), advantage_z])
            null_features = np.ones((len(transitions), 1), dtype=float)
            beta = _fit_soft_switch_hazard(
                full_features[train], outcome[train], weights[train],
                duration[train], l2, maxiter,
            )
            beta_null = _fit_soft_switch_hazard(
                null_features[train], outcome[train], weights[train],
                duration[train], l2, maxiter,
            )
            transitions.loc[test, "cv_fold"] = fold
            transitions.loc[test, "cv_switch_probability"] = (
                _switch_hazard_probability(
                    full_features[test], beta, duration[test]
                )
            )
            transitions.loc[test, "cv_switch_probability_null"] = (
                _switch_hazard_probability(
                    null_features[test], beta_null, duration[test]
                )
            )
            fold_fits[fold] = {
                "test_trials": np.asarray(test_trials, dtype=int),
                "advantage_mean": advantage_mean,
                "advantage_sd": advantage_sd,
                "beta": beta,
            }
            fold_rows.append({
                "fold": fold,
                "n_train_trials": int(len(trials) - len(test_trials)),
                "n_test_trials": int(len(test_trials)),
                "advantage_mean": advantage_mean,
                "advantage_sd": advantage_sd,
                "baseline_switch_rate_per_s": float(np.exp(beta[0])),
                "beta_value_advantage_z": float(beta[1]),
                "null_switch_rate_per_s": float(np.exp(beta_null[0])),
            })

        def score(column):
            probability = np.clip(transitions[column].to_numpy(float), 1e-9, 1-1e-9)
            return float(-np.sum(weights * (
                outcome*np.log(probability) + (1-outcome)*np.log(1-probability)
            )) / np.sum(weights))

        probability = transitions["cv_switch_probability"].to_numpy(float)
        null_probability = transitions[
            "cv_switch_probability_null"
        ].to_numpy(float)
        nll = score("cv_switch_probability")
        nll_null = score("cv_switch_probability_null")
        brier = float(np.average((probability-outcome)**2, weights=weights))
        brier_null = float(np.average(
            (null_probability-outcome)**2, weights=weights
        ))
        hard = transitions["hard_transition_available"].to_numpy(bool)
        ap, auc, n_switch, n_stay = _hard_transition_metrics(
            transitions.loc[hard, "hard_switch"], probability[hard]
        )
        metric_rows.append({
            "model": name,
            "n_trials": len(trials),
            "effective_transitions": float(np.sum(weights)),
            "cv_switch_nll": nll,
            "cv_null_nll": nll_null,
            "cv_delta_nll_vs_null": nll - nll_null,
            "cv_value_gain_bits_per_transition": (nll_null-nll)/np.log(2),
            "cv_pseudo_r2_vs_null": 1.0 - nll/nll_null,
            "cv_switch_brier": brier,
            "cv_null_brier": brier_null,
            "hard_switch_average_precision": ap,
            "hard_switch_roc_auc": auc,
            "n_hard_switch": n_switch,
            "n_hard_stay": n_stay,
        })

        # Generate free-running probabilities without reusing later HMM states.
        rollout = result["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        rollout = _latency_aligned_switch_predictors(
            rollout, latency_spread_ms
        )
        p_left = rollout["choice_p_left"].to_numpy(float)
        p_right = rollout["choice_p_right"].to_numpy(float)
        tracking = p_left + p_right
        observed_left = np.divide(
            p_left, tracking, out=np.full_like(p_left, np.nan), where=tracking > 0
        )
        rollout["choice_tracking_probability"] = tracking
        rollout["choice_left_conditional"] = observed_left
        rollout["cv_fold"] = -1
        rollout["cv_recursive_p_left"] = np.nan
        for fold, fold_fit in fold_fits.items():
            beta = fold_fit["beta"]
            mean = fold_fit["advantage_mean"]
            sd = fold_fit["advantage_sd"]
            for trial in fold_fit["test_trials"]:
                indices = rollout.index[rollout["trial"].astype(int) == int(trial)]
                if len(indices) == 0:
                    continue
                trial_rows = rollout.loc[indices]
                initial_ok = (
                    trial_rows["gaze_valid"].fillna(False).to_numpy(bool)
                    & (trial_rows["choice_tracking_probability"].to_numpy(float)
                       >= float(min_tracking_probability))
                    & np.isfinite(trial_rows["choice_left_conditional"])
                )
                if not np.any(initial_ok):
                    continue
                start_position = int(np.flatnonzero(initial_ok)[0])
                trial_probability = np.full(len(indices), np.nan)
                trial_probability[start_position] = float(
                    trial_rows["choice_left_conditional"].iloc[start_position]
                )
                onset = trial_rows["step_onset_abs"].to_numpy(float)
                delta = trial_rows[
                    "latency_aligned_value_delta"
                ].to_numpy(float)
                for position in range(start_position + 1, len(indices)):
                    dt = onset[position] - onset[position-1]
                    if not np.isfinite(dt) or dt <= 0:
                        dt = float(trial_rows["step_duration_sec"].iloc[position-1])
                    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(delta[position]):
                        trial_probability[position] = trial_probability[position-1]
                        continue
                    x_lr = (-delta[position] - mean) / sd
                    x_rl = (delta[position] - mean) / sd
                    p_lr = _switch_hazard_probability([[1.0, x_lr]], beta, [dt])[0]
                    p_rl = _switch_hazard_probability([[1.0, x_rl]], beta, [dt])[0]
                    previous_probability = trial_probability[position-1]
                    trial_probability[position] = (
                        previous_probability*(1-p_lr)
                        + (1-previous_probability)*p_rl
                    )
                rollout.loc[indices, "cv_fold"] = fold
                rollout.loc[indices, "cv_recursive_p_left"] = trial_probability

        output[name] = {
            "transitions": transitions,
            "fold_parameters": pd.DataFrame(fold_rows),
            "rollout": rollout,
        }
    metrics = pd.DataFrame(metric_rows)
    print("Cross-validated value-dependent switch hazards")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    return {"models": output, "metrics": metrics, "config": {
        "n_folds": int(n_folds), "seed": int(seed),
        "min_tracking_probability": float(min_tracking_probability),
        "hard_state_probability": float(hard_state_probability),
        "max_gap_sec": float(max_gap_sec),
        "latency_spread_ms": float(latency_spread_ms), "l2": float(l2),
    }}


def value_switch_hazard_calibration(switch_fit, *, n_bins=10):
    """Compare held-out linear-value hazards with observed soft switch rates.

    Bins are equal-count bins of the fold-standardized value advantage.  Both
    observed and predicted rates are switch-probability mass divided by the
    pairwise target-state posterior exposure, so they are comparable in s^-1.
    """
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two")
    bin_rows = []
    summary_rows = []
    for model_name, fitted in switch_fit["models"].items():
        table = fitted["transitions"].copy()
        parameters = fitted["fold_parameters"].set_index("fold")
        fold = table["cv_fold"].to_numpy(dtype=int)
        advantage = table[
            "value_advantage_other_minus_current"
        ].to_numpy(dtype=float)
        advantage_z = np.full(len(table), np.nan)
        for fold_number in np.unique(fold[fold > 0]):
            row = parameters.loc[int(fold_number)]
            selected = fold == fold_number
            advantage_z[selected] = (
                advantage[selected] - float(row["advantage_mean"])
            ) / float(row["advantage_sd"])
        outcome = table["soft_switch_probability"].to_numpy(dtype=float)
        predicted = table["cv_switch_probability"].to_numpy(dtype=float)
        null = table["cv_switch_probability_null"].to_numpy(dtype=float)
        duration = table["transition_duration_sec"].to_numpy(dtype=float)
        weight = table["transition_weight"].to_numpy(dtype=float)
        valid = (
            np.isfinite(advantage_z) & np.isfinite(outcome)
            & np.isfinite(predicted) & np.isfinite(null)
            & np.isfinite(duration) & (duration > 0)
            & np.isfinite(weight) & (weight > 0)
        )
        frame = pd.DataFrame({
            "trial": table.loc[valid, "trial"].to_numpy(dtype=int),
            "advantage_z": advantage_z[valid],
            "outcome": outcome[valid],
            "predicted": predicted[valid],
            "null": null[valid],
            "duration": duration[valid],
            "weight": weight[valid],
        })
        if frame.empty:
            raise ValueError(f"{model_name}: no valid held-out transitions")
        bin_count = min(n_bins, len(frame))
        frame["bin"] = pd.qcut(
            frame["advantage_z"].rank(method="first"),
            q=bin_count, labels=False,
        ).astype(int)

        def rates(current):
            exposure = float(np.sum(current["weight"] * current["duration"]))
            observed_mass = float(np.sum(current["weight"] * current["outcome"]))
            predicted_mass = float(np.sum(
                current["weight"] * current["predicted"]
            ))
            null_mass = float(np.sum(current["weight"] * current["null"]))
            return exposure, observed_mass, predicted_mass, null_mass

        exposure, observed_mass, predicted_mass, null_mass = rates(frame)
        summary_rows.append({
            "model": model_name,
            "n_transitions": len(frame),
            "posterior_target_exposure_s": exposure,
            "observed_posterior_switch_rate_per_s": observed_mass / exposure,
            "predicted_switch_rate_per_s": predicted_mass / exposure,
            "constant_switch_rate_per_s": null_mass / exposure,
            "prediction_minus_observed_per_s": (
                predicted_mass - observed_mass
            ) / exposure,
        })
        for bin_number, current in frame.groupby("bin", sort=True):
            exposure, observed_mass, predicted_mass, null_mass = rates(current)
            bin_rows.append({
                "model": model_name,
                "advantage_bin": int(bin_number) + 1,
                "n_transitions": len(current),
                "n_trials": int(current["trial"].nunique()),
                "mean_value_advantage_z": float(np.average(
                    current["advantage_z"],
                    weights=current["weight"] * current["duration"],
                )),
                "posterior_target_exposure_s": exposure,
                "observed_posterior_switch_rate_per_s": observed_mass / exposure,
                "predicted_switch_rate_per_s": predicted_mass / exposure,
                "constant_switch_rate_per_s": null_mass / exposure,
            })
    return pd.DataFrame(bin_rows), pd.DataFrame(summary_rows)


def plot_value_switch_hazard_calibration(switch_fit, *, n_bins=10):
    """Plot observed and held-out predicted switch rates by value advantage."""
    calibration, summary = value_switch_hazard_calibration(
        switch_fit, n_bins=n_bins
    )
    model_names = list(switch_fit["models"])
    figure, axes = plt.subplots(
        1, len(model_names), figsize=(4.4 * len(model_names), 4.1),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    colors = {
        "no_learning": "#d62728",
        "positive_event": "#9467bd",
        "rescorla_wagner": "#009E73",
        "ideal_observer": "#1f77b4",
    }
    for axis, model_name in zip(axes, model_names):
        current = calibration.loc[calibration["model"] == model_name]
        x = current["mean_value_advantage_z"]
        axis.plot(
            x, current["observed_posterior_switch_rate_per_s"], "o-",
            color="black", lw=1.6, ms=5,
            label="HMM posterior switch rate",
        )
        axis.plot(
            x, current["predicted_switch_rate_per_s"], "o-",
            color=colors.get(model_name, "#2a788e"), lw=2.0, ms=4,
            label="held-out linear-value prediction",
        )
        axis.plot(
            x, current["constant_switch_rate_per_s"], "--",
            color="0.55", lw=1.4, label="held-out constant prediction",
        )
        axis.axvline(0, color="0.8", lw=0.8)
        axis.set(
            title=model_name.replace("_", " "),
            xlabel="value advantage of other target (training-fold z)",
        )
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("posterior switch mass / target exposure (s)")
    axes[-1].legend(frameon=False, fontsize=8)
    return figure, axes, calibration, summary


SWITCH_CONTROL_COLUMNS = (
    "gaze_error_tracked_deg",
    "gaze_distance_other_deg",
    "latency_aligned_target_separation_deg",
    "latency_aligned_target_ambiguity",
    "latency_aligned_trial_time_sec",
)


def _trial_switch_count_r2(trial, outcome, probability, transition_weight):
    """Efron R2 after summing posterior switch mass within each trial."""
    trial = np.asarray(trial)
    outcome = np.asarray(outcome, dtype=float)
    probability = np.asarray(probability, dtype=float)
    transition_weight = np.asarray(transition_weight, dtype=float)
    valid = (
        pd.notna(trial) & np.isfinite(outcome) & np.isfinite(probability)
        & np.isfinite(transition_weight) & (transition_weight > 0)
    )
    if not np.any(valid):
        return np.nan
    frame = pd.DataFrame({
        "trial": trial[valid],
        "observed": transition_weight[valid]*outcome[valid],
        "predicted": transition_weight[valid]*probability[valid],
    })
    counts = frame.groupby("trial", sort=False, observed=True)[
        ["observed", "predicted"]
    ].sum()
    observed = counts["observed"].to_numpy(dtype=float)
    predicted = counts["predicted"].to_numpy(dtype=float)
    if len(observed) < 2:
        return np.nan
    denominator = float(np.sum((observed-np.mean(observed))**2))
    tolerance = np.finfo(float).eps*max(1.0, float(np.sum(observed**2)))
    if denominator <= tolerance:
        return np.nan
    return 1.0-float(np.sum((observed-predicted)**2))/denominator


def _table_trial_switch_count_r2(table, probability_column):
    """Convenience wrapper for a directional transition table."""
    return _trial_switch_count_r2(
        table["trial"], table["soft_switch_probability"],
        table[probability_column], table["transition_weight"],
    )


def _switch_extension_rate(
    variant, theta, advantage_z, uncertainty_ratio, tau, controls_z=None,
):
    advantage_z = np.asarray(advantage_z, dtype=float)
    core_variant = "constant" if variant == "controls_only" else variant
    core_size = {
        "constant": 1, "linear_value": 2, "symmetric_value": 2,
        "symmetric_sensory": 3,
        # Deprecated shape-compatible aliases. They now use the symmetric
        # link; their former cost slot is fixed to zero and ignored.
        "cost": 3, "cost_sensory": 4,
    }.get(core_variant)
    if core_size is None:
        raise ValueError(f"Unknown switch extension: {variant}")
    if core_variant == "constant":
        rate = np.full_like(advantage_z, np.exp(theta[0]))
    elif core_variant in {"linear_value", "symmetric_value"}:
        rate = np.exp(np.clip(theta[0] + theta[1]*advantage_z, -25, 15))
    else:
        gamma = (
            theta[2] if core_variant == "symmetric_sensory"
            else theta[3] if core_variant == "cost_sensory" else 0.0
        )
        effective_beta = theta[1]/(1.0+gamma*uncertainty_ratio)
        rate = np.exp(np.clip(
            theta[0]+effective_beta*advantage_z, -25, 15
        ))
    controls_z = np.asarray(controls_z, dtype=float)
    if controls_z.ndim != 2 or controls_z.shape[1] != len(SWITCH_CONTROL_COLUMNS):
        raise ValueError(
            f"Every switch variant requires {len(SWITCH_CONTROL_COLUMNS)} "
            "standardized controls"
        )
    control_beta = np.asarray(theta[core_size:], dtype=float)
    if len(control_beta) != len(SWITCH_CONTROL_COLUMNS):
        raise ValueError(f"{variant} has the wrong number of control coefficients")
    return rate * np.exp(np.clip(controls_z @ control_beta, -15, 15))


def _fit_switch_extension(
    variant, advantage_z, uncertainty_ratio, outcome, weights, duration,
    tau, cost_bounds, gamma_bounds, l2, maxiter, controls_z=None,
    control_bounds=(-5.0, 5.0), initial_theta=None,
):
    base_rate = max(float(np.sum(weights*outcome)/np.sum(weights*duration)), 1e-5)
    core_variant = "constant" if variant == "controls_only" else variant
    if core_variant == "constant":
        initial, bounds = [np.log(base_rate)], [(-12, 5)]
    elif core_variant in {"linear_value", "symmetric_value"}:
        initial, bounds = [np.log(base_rate), .1], [(-12, 5), (0, 5)]
    elif core_variant == "symmetric_sensory":
        initial = [np.log(base_rate), .1, .5]
        bounds = [(-12, 5), (0, 5), tuple(map(float, gamma_bounds))]
    elif core_variant == "cost":
        initial = [np.log(base_rate), .1, 0.0]
        bounds = [(-12, 5), (0, 5), (0.0, 0.0)]
    elif core_variant == "cost_sensory":
        initial = [np.log(base_rate), .1, 0.0, .5]
        bounds = [(-12, 5), (0, 5), (0.0, 0.0),
                  tuple(map(float, gamma_bounds))]
    else:
        raise ValueError(f"Unknown switch extension: {variant}")
    initial = [*initial, *np.zeros(len(SWITCH_CONTROL_COLUMNS))]
    bounds = [
        *bounds,
        *[tuple(map(float, control_bounds))] * len(SWITCH_CONTROL_COLUMNS),
    ]
    if initial_theta is not None:
        warm = np.asarray(initial_theta, dtype=float).reshape(-1)
        if len(warm) != len(initial) or np.any(~np.isfinite(warm)):
            raise ValueError("initial_theta has the wrong shape or values")
        initial = [
            float(np.clip(value, lower, upper))
            for value, (lower, upper) in zip(warm, bounds)
        ]
    def objective(theta):
        rate = _switch_extension_rate(
            variant, theta, advantage_z, uncertainty_ratio, tau, controls_z
        )
        probability = np.clip(-np.expm1(-rate*duration), 1e-9, 1-1e-9)
        nll = -np.sum(weights*(
            outcome*np.log(probability) + (1-outcome)*np.log(1-probability)
        ))
        return float(nll + .5*float(l2)*np.sum(np.asarray(theta[1:])**2))
    fit = minimize(objective, initial, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter":int(maxiter)})
    if not fit.success:
        raise RuntimeError(f"{variant} switch fit failed: {fit.message}")
    return np.asarray(fit.x, dtype=float)


def fit_value_switch_extensions(
    models, *, variants=(
        "controls_only", "symmetric_value", "symmetric_sensory",
    ),
    n_folds=5, seed=2026, min_tracking_probability=.5,
    hard_state_probability=.9, max_gap_sec=.1,
    latency_spread_ms=25.0,
    gamma_bounds=(0.0, 5.0), l2=1e-3,
    control_bounds=(-5.0, 5.0), maxiter=250,
):
    """Cross-validate nested directional value, sensory, and control hazards.

    Every variant contains latency-aligned gaze error to the tracked target,
    gaze distance to the alternative target, target separation, and within-
    trial time. Each control is standardized from the training trials only,
    so the comparison isolates the symmetric value/sensory structure.
    """
    threshold_smoothness = None
    cost_bounds = (0.0, 0.0)
    variants = tuple(variants)
    results = {}
    metric_rows = []
    parameter_rows = []
    for model_name, result in models.items():
        transitions = _value_switch_frame(
            result, min_tracking_probability, hard_state_probability,
            max_gap_sec, latency_spread_ms,
        )
        if "sensory_sd_other_deg" not in transitions:
            raise ValueError(
                "Clean per-target sensory SDs are required. Reload value_session "
                "and then rebuild value_models from that updated session."
            )
        transitions = transitions.loc[
            np.isfinite(transitions["sensory_sd_other_deg"])
            & (transitions["sensory_sd_other_deg"] > 0)
        ].reset_index(drop=True)
        missing_controls = sorted(
            set(SWITCH_CONTROL_COLUMNS).difference(transitions.columns)
        )
        if missing_controls:
            raise ValueError(
                "Switch controls require latency-aligned geometry: "
                + ", ".join(missing_controls)
            )
        finite_controls = np.all(np.isfinite(
            transitions.loc[:, SWITCH_CONTROL_COLUMNS].to_numpy(float)
        ), axis=1)
        transitions = transitions.loc[finite_controls].reset_index(drop=True)
        trials = np.asarray(sorted(transitions["trial"].astype(int).unique()))
        shuffled = trials.copy(); np.random.default_rng(int(seed)).shuffle(shuffled)
        folds = np.array_split(shuffled, int(n_folds))
        transitions["cv_fold"] = -1
        for variant in variants:
            transitions[f"cv_probability_{variant}"] = np.nan
        fold_parameters = []
        outcome = transitions["soft_switch_probability"].to_numpy(float)
        weights = transitions["transition_weight"].to_numpy(float)
        duration = transitions["transition_duration_sec"].to_numpy(float)
        for fold, test_trials in enumerate(folds, start=1):
            test = transitions["trial"].isin(test_trials).to_numpy()
            train = ~test
            transitions.loc[test, "cv_fold"] = fold
            advantage = transitions[
                "value_advantage_other_minus_current"
            ].to_numpy(float)
            mean = float(np.average(advantage[train], weights=weights[train]))
            sd = float(np.sqrt(np.average(
                (advantage[train]-mean)**2, weights=weights[train]
            )))
            if not np.isfinite(sd) or sd < 1e-12: sd = 1.0
            advantage_z = (advantage-mean)/sd
            uncertainty = transitions["sensory_sd_other_deg"].to_numpy(float)
            uncertainty_reference = float(np.median(uncertainty[train]))
            uncertainty_ratio = uncertainty/uncertainty_reference
            controls = transitions.loc[
                :, SWITCH_CONTROL_COLUMNS
            ].to_numpy(dtype=float)
            control_mean = np.average(
                controls[train], axis=0, weights=weights[train]
            )
            control_sd = np.sqrt(np.average(
                (controls[train]-control_mean) ** 2,
                axis=0, weights=weights[train],
            ))
            control_sd[~np.isfinite(control_sd) | (control_sd < 1e-12)] = 1.0
            controls_z = (controls-control_mean)/control_sd
            for variant in variants:
                theta = _fit_switch_extension(
                    variant, advantage_z[train], uncertainty_ratio[train],
                    outcome[train], weights[train], duration[train],
                    threshold_smoothness, cost_bounds, gamma_bounds, l2, maxiter,
                    controls_z=controls_z[train],
                    control_bounds=control_bounds,
                )
                rate = _switch_extension_rate(
                    variant, theta, advantage_z[test], uncertainty_ratio[test],
                    threshold_smoothness, controls_z[test],
                )
                transitions.loc[test, f"cv_probability_{variant}"] = np.clip(
                    -np.expm1(-rate*duration[test]), 1e-9, 1-1e-9
                )
                row = {
                    "model":model_name, "variant":variant, "fold":fold,
                    "advantage_mean":mean, "advantage_sd":sd,
                    "sensory_sd_reference_deg":uncertainty_reference,
                    "baseline_rate_per_s":float(np.exp(theta[0])),
                    "linear_beta":np.nan, "guided_rate_scale":np.nan,
                    "switch_cost_z":np.nan, "sensory_gamma":np.nan,
                    "beta_gaze_error_z":np.nan,
                    "beta_gaze_to_other_z":np.nan,
                    "beta_target_separation_z":np.nan,
                    "beta_target_ambiguity_z":np.nan,
                    "beta_trial_time_z":np.nan,
                }
                core_size = {
                    "controls_only": 1, "constant": 1, "linear_value": 2,
                    "symmetric_value": 2, "symmetric_sensory": 3,
                    "cost": 3, "cost_sensory": 4,
                }[variant]
                if variant in {"linear_value", "symmetric_value",
                               "symmetric_sensory", "cost", "cost_sensory"}:
                    row["linear_beta"] = theta[1]
                if variant in {"cost", "cost_sensory"}:
                    row["switch_cost_z"] = np.nan
                if variant == "cost_sensory": row["sensory_gamma"] = theta[3]
                if variant == "symmetric_sensory": row["sensory_gamma"] = theta[2]
                for column, value in zip((
                    "beta_gaze_error_z", "beta_gaze_to_other_z",
                    "beta_target_separation_z", "beta_target_ambiguity_z",
                    "beta_trial_time_z",
                ), theta[core_size:]):
                    row[column] = float(value)
                for column, value in zip(SWITCH_CONTROL_COLUMNS, control_mean):
                    row[f"{column}_mean"] = float(value)
                for column, value in zip(SWITCH_CONTROL_COLUMNS, control_sd):
                    row[f"{column}_sd"] = float(value)
                fold_parameters.append(row); parameter_rows.append(row)
        hard = transitions["hard_transition_available"].to_numpy(bool)
        variant_scores = {}
        for variant in variants:
            probability = transitions[f"cv_probability_{variant}"].to_numpy(float)
            nll = float(-np.sum(weights*(outcome*np.log(probability)
                +(1-outcome)*np.log(1-probability)))/np.sum(weights))
            brier = float(np.average((probability-outcome)**2, weights=weights))
            ap, auc, n_switch, n_stay = _hard_transition_metrics(
                transitions.loc[hard,"hard_switch"], probability[hard]
            )
            variant_scores[variant] = (nll, brier)
            metric_rows.append({"model":model_name, "variant":variant,
                "cv_nll":nll, "cv_brier":brier,
                "trial_switch_count_r2": _table_trial_switch_count_r2(
                    transitions, f"cv_probability_{variant}"
                ),
                "hard_switch_average_precision":ap, "hard_switch_roc_auc":auc,
                "n_hard_switch":n_switch, "n_hard_stay":n_stay})
        baseline_variant = (
            "controls_only" if "controls_only" in variant_scores else "constant"
        )
        constant_nll, constant_brier = variant_scores[baseline_variant]
        for row in metric_rows:
            if row["model"] == model_name:
                row["delta_nll_vs_controls_only"] = row["cv_nll"]-constant_nll
                row["gain_bits_per_transition"] = (
                    constant_nll-row["cv_nll"]
                )/np.log(2)
                row["pseudo_r2_vs_controls_only"] = 1-row["cv_nll"]/constant_nll
                row["delta_brier_vs_controls_only"] = row["cv_brier"]-constant_brier
        results[model_name] = {"transitions":transitions,
            "fold_parameters":pd.DataFrame(fold_parameters)}
    metrics = pd.DataFrame(metric_rows)
    parameters = pd.DataFrame(parameter_rows)
    print("Nested value-switch comparison")
    print(metrics.to_string(index=False, float_format=lambda value:f"{value:.5f}"))
    return {"models":results, "metrics":metrics, "fold_parameters":parameters,
            "config":{"variants":variants, "n_folds":int(n_folds),
                "switch_link":"symmetric_log_hazard",
                "latency_spread_ms":float(latency_spread_ms),
                "gamma_bounds":tuple(gamma_bounds),
                "control_bounds":tuple(control_bounds),
                "control_columns":SWITCH_CONTROL_COLUMNS}}


def plot_value_switch_extension_comparison(extension_fit):
    """Plot held-out NLL gain and trial-level switch-count R2."""
    metrics = extension_fit["metrics"]
    variants = list(extension_fit["config"]["variants"])
    models = list(metrics["model"].drop_duplicates())
    x = np.arange(len(variants)); width = .8/max(len(models), 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for index, model in enumerate(models):
        current = metrics.set_index(["model","variant"]).loc[model].reindex(variants)
        offset = (index-(len(models)-1)/2)*width
        axes[0].bar(x+offset, -current["delta_nll_vs_controls_only"], width,
                    label=model.replace("_", " "))
        axes[1].bar(x+offset, current["trial_switch_count_r2"], width)
    axes[0].set_ylabel("CV NLL improvement over controls-only")
    axes[1].set_ylabel(r"held-out trial switch-count $R^2$")
    for axis in axes:
        axis.set_xticks(x, [value.replace("_", " ") for value in variants],
                        rotation=20, ha="right")
        axis.axhline(0, color="black", lw=.8); axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    return figure, axes


def value_switch_parameter_summary(extension_fit):
    """Summarize CV-fold parameter stability for the switch models."""
    parameters = extension_fit["fold_parameters"].copy()
    parameter_columns = (
        "baseline_rate_per_s", "linear_beta", "sensory_gamma", "beta_gaze_error_z",
        "beta_gaze_to_other_z", "beta_target_separation_z",
        "beta_target_ambiguity_z", "beta_trial_time_z",
    )
    rows = []
    for (model, variant), group in parameters.groupby(
        ["model", "variant"], sort=False
    ):
        for parameter in parameter_columns:
            values = group[parameter].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue
            fold_sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            rows.append({
                "model": model,
                "variant": variant,
                "parameter": parameter,
                "n_folds": len(values),
                "mean": float(np.mean(values)),
                "fold_sd": fold_sd,
                "fold_sem": fold_sd / np.sqrt(len(values)) if len(values) > 1 else np.nan,
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            })
    return pd.DataFrame(rows)


def plot_value_switch_extension_parameters(extension_fit):
    """Plot fold estimates and mean +/- fold SD for all switch parameters."""
    parameters = extension_fit["fold_parameters"].copy()
    summary = value_switch_parameter_summary(extension_fit)
    models = list(parameters["model"].drop_duplicates())
    variants = list(extension_fit["config"]["variants"])
    colors = {
        "controls_only": "#7f7f7f",
        "linear_value": "#1f77b4",
        "symmetric_value": "#1f77b4",
        "symmetric_sensory": "#2ca02c",
    }
    labels = {
        "controls_only": "controls only",
        "linear_value": "linear value + controls",
        "symmetric_value": "symmetric value + controls",
        "symmetric_sensory": "symmetric value + sensory + controls",
    }
    core_specs = (
        ("baseline_rate_per_s", "baseline rate (s$^{-1}$)", True),
        ("linear_beta", "directional value coefficient", False),
        ("sensory_gamma", "sensory attenuation", False),
    )
    control_specs = (
        ("beta_gaze_error_z", "tracked-target gaze error"),
        ("beta_gaze_to_other_z", "gaze distance to alternative"),
        ("beta_target_separation_z", "target separation"),
        ("beta_target_ambiguity_z", "target ambiguity"),
        ("beta_trial_time_z", "within-trial time"),
    )

    def draw(axes, specs, title, zero_line):
        axes = np.atleast_1d(axes)
        x_base = np.arange(len(models), dtype=float)
        width = 0.72 / max(len(variants), 1)
        for axis_index, (axis, specification) in enumerate(zip(axes, specs)):
            parameter = specification[0]
            ylabel = specification[1]
            log_scale = bool(specification[2]) if len(specification) > 2 else False
            for variant_index, variant in enumerate(variants):
                offset = (variant_index-(len(variants)-1)/2) * width
                color = colors.get(variant)
                for model_index, model in enumerate(models):
                    selected = parameters.loc[
                        (parameters["model"] == model)
                        & (parameters["variant"] == variant), parameter
                    ].to_numpy(dtype=float)
                    selected = selected[np.isfinite(selected)]
                    if len(selected) == 0:
                        continue
                    x = x_base[model_index] + offset
                    jitter = (
                        np.linspace(-0.025, 0.025, len(selected))
                        if len(selected) > 1 else np.zeros(1)
                    )
                    axis.scatter(
                        x+jitter, selected, s=22, color=color, alpha=0.45,
                        linewidths=0, zorder=2,
                    )
                    mean = float(np.mean(selected))
                    sd = (
                        float(np.std(selected, ddof=1))
                        if len(selected) > 1 else 0.0
                    )
                    axis.errorbar(
                        x, mean, yerr=sd, fmt="o", ms=5.5,
                        color=color, capsize=3, lw=1.4, zorder=3,
                        label=(labels.get(variant, variant.replace("_", " "))
                               if axis_index == 0 and model_index == 0 else None),
                    )
            if zero_line or not log_scale:
                axis.axhline(0, color="0.55", lw=0.8, ls="--")
            if log_scale:
                axis.set_yscale("log")
            axis.set_xticks(x_base, [value.replace("_", " ") for value in models],
                            rotation=20, ha="right")
            axis.set_title(ylabel)
            axis.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel("parameter estimate")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].figure.suptitle(
            title + "\nfold dots; mean +/- fold SD", fontsize=12
        )

    core_figure, core_axes = plt.subplots(
        1, len(core_specs), figsize=(17, 4.3), constrained_layout=True
    )
    draw(core_axes, core_specs, "Value-switch core parameters", False)
    control_figure, control_axes = plt.subplots(
        1, len(control_specs), figsize=(14, 4.3), constrained_layout=True,
        sharey=True,
    )
    draw(
        control_axes, control_specs,
        "Common geometric/time control coefficients", True,
    )
    return core_figure, core_axes, control_figure, control_axes, summary


def value_switch_extension_calibration(extension_fit, *, n_bins=10):
    """Bin observed and held-out predicted switch rates by value advantage.

    Bins are shared across switch variants within each reward-belief model.
    Rates are posterior switch-probability mass divided by posterior target
    exposure time, making the observed and predicted curves comparable in
    events per second despite unequal transition durations.
    """
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError("n_bins must be at least two")
    variants = tuple(extension_fit["config"]["variants"])
    bin_rows = []
    summary_rows = []
    for model_name, fitted in extension_fit["models"].items():
        table = fitted["transitions"].copy()
        parameters = fitted["fold_parameters"]
        reference_variant = (
            "controls_only" if "controls_only" in variants else variants[0]
        )
        parameters = parameters.loc[
            parameters["variant"] == reference_variant
        ].set_index("fold")
        fold = table["cv_fold"].to_numpy(dtype=int)
        advantage = table[
            "value_advantage_other_minus_current"
        ].to_numpy(dtype=float)
        advantage_z = np.full(len(table), np.nan)
        for fold_number in np.unique(fold[fold > 0]):
            row = parameters.loc[int(fold_number)]
            selected = fold == fold_number
            advantage_z[selected] = (
                advantage[selected] - float(row["advantage_mean"])
            ) / float(row["advantage_sd"])
        outcome = table["soft_switch_probability"].to_numpy(dtype=float)
        duration = table["transition_duration_sec"].to_numpy(dtype=float)
        weight = table["transition_weight"].to_numpy(dtype=float)
        predicted = {
            variant: table[f"cv_probability_{variant}"].to_numpy(dtype=float)
            for variant in variants
        }
        valid = (
            np.isfinite(advantage_z) & np.isfinite(outcome)
            & np.isfinite(duration) & (duration > 0)
            & np.isfinite(weight) & (weight > 0)
        )
        for values in predicted.values():
            valid &= np.isfinite(values)
        frame = pd.DataFrame({
            "trial": table.loc[valid, "trial"].to_numpy(dtype=int),
            "advantage_z": advantage_z[valid],
            "outcome": outcome[valid],
            "duration": duration[valid],
            "weight": weight[valid],
            **{f"predicted_{variant}": values[valid]
               for variant, values in predicted.items()},
        })
        if frame.empty:
            raise ValueError(f"{model_name}: no valid held-out transitions")
        bin_count = min(n_bins, len(frame))
        frame["bin"] = pd.qcut(
            frame["advantage_z"].rank(method="first"),
            q=bin_count, labels=False,
        ).astype(int)

        def aggregate(current, variant):
            exposure = float(np.sum(current["weight"] * current["duration"]))
            observed_mass = float(np.sum(current["weight"] * current["outcome"]))
            predicted_mass = float(np.sum(
                current["weight"] * current[f"predicted_{variant}"]
            ))
            return exposure, observed_mass, predicted_mass

        for variant in variants:
            exposure, observed_mass, predicted_mass = aggregate(frame, variant)
            summary_rows.append({
                "model": model_name,
                "variant": variant,
                "n_transitions": len(frame),
                "posterior_target_exposure_s": exposure,
                "observed_posterior_switch_rate_per_s": observed_mass / exposure,
                "predicted_switch_rate_per_s": predicted_mass / exposure,
                "prediction_minus_observed_per_s": (
                    predicted_mass-observed_mass
                ) / exposure,
            })
            for bin_number, current in frame.groupby("bin", sort=True):
                exposure, observed_mass, predicted_mass = aggregate(
                    current, variant
                )
                bin_rows.append({
                    "model": model_name,
                    "variant": variant,
                    "advantage_bin": int(bin_number) + 1,
                    "n_transitions": len(current),
                    "n_trials": int(current["trial"].nunique()),
                    "mean_value_advantage_z": float(np.average(
                        current["advantage_z"],
                        weights=current["weight"] * current["duration"],
                    )),
                    "posterior_target_exposure_s": exposure,
                    "observed_posterior_switch_rate_per_s": (
                        observed_mass / exposure
                    ),
                    "predicted_switch_rate_per_s": predicted_mass / exposure,
                })
    return pd.DataFrame(bin_rows), pd.DataFrame(summary_rows)


def plot_value_switch_extension_calibration(extension_fit, *, n_bins=10):
    """Plot observed and four held-out switch rates across value advantage."""
    calibration, summary = value_switch_extension_calibration(
        extension_fit, n_bins=n_bins
    )
    model_names = list(extension_fit["models"])
    variants = tuple(extension_fit["config"]["variants"])
    figure, axes = plt.subplots(
        1, len(model_names), figsize=(4.8 * len(model_names), 4.2),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    styles = {
        "controls_only": ("#7f7f7f", "--"),
        "linear_value": ("#1f77b4", "-"),
        "cost": ("#ff7f0e", "-"),
        "cost_sensory": ("#2ca02c", "-"),
    }
    labels = {
        "controls_only": "controls only",
        "linear_value": "linear value + controls",
        "cost": "cost + controls",
        "cost_sensory": "cost + sensory + controls",
    }
    for axis, model_name in zip(axes, model_names):
        current_model = calibration.loc[calibration["model"] == model_name]
        observed = current_model.loc[
            current_model["variant"] == variants[0]
        ].sort_values("advantage_bin")
        axis.plot(
            observed["mean_value_advantage_z"],
            observed["observed_posterior_switch_rate_per_s"],
            "o-", color="black", lw=1.8, ms=5,
            label="HMM posterior switch rate",
        )
        for variant in variants:
            current = current_model.loc[
                current_model["variant"] == variant
            ].sort_values("advantage_bin")
            color, linestyle = styles.get(variant, (None, "-"))
            axis.plot(
                current["mean_value_advantage_z"],
                current["predicted_switch_rate_per_s"],
                linestyle=linestyle, color=color, lw=1.8,
                label=labels.get(variant, variant.replace("_", " ")),
            )
        axis.axvline(0, color="0.8", lw=0.8)
        axis.set(
            title=model_name.replace("_", " "),
            xlabel="value advantage of other target (training-fold z)",
        )
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("posterior switch mass / target exposure (s$^{-1}$)")
    axes[-1].legend(frameon=False, fontsize=8)
    return figure, axes, calibration, summary


def _cost_sensory_transition_table(
    result, min_tracking_probability, hard_state_probability, max_gap_sec,
    latency_spread_ms,
):
    """Build and validate the common cost-sensory transition table."""
    transitions = _value_switch_frame(
        result, min_tracking_probability, hard_state_probability,
        max_gap_sec, latency_spread_ms,
    )
    if "sensory_sd_other_deg" not in transitions:
        raise ValueError(
            "Clean per-target sensory SDs are required. Reload value_session "
            "and rebuild the value models."
        )
    missing = sorted(set(SWITCH_CONTROL_COLUMNS).difference(transitions.columns))
    if missing:
        raise ValueError(
            "Cost-sensory controls require latency-aligned geometry: "
            + ", ".join(missing)
        )
    finite = (
        np.isfinite(transitions["sensory_sd_other_deg"].to_numpy(float))
        & (transitions["sensory_sd_other_deg"].to_numpy(float) > 0)
        & np.all(np.isfinite(
            transitions.loc[:, SWITCH_CONTROL_COLUMNS].to_numpy(float)
        ), axis=1)
    )
    return transitions.loc[finite].reset_index(drop=True)


def _cost_sensory_recursive_rollout(
    result, fold_parameters, trial_to_fold, *, min_tracking_probability,
    latency_spread_ms, threshold_smoothness,
):
    """Recursively propagate target occupancy under fitted cost-sensory rates."""
    rollout = result["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True)
    rollout = _latency_aligned_switch_predictors(
        rollout, latency_spread_ms, px_per_degree=_px_per_degree(result)
    )
    p_left = rollout["choice_p_left"].to_numpy(dtype=float)
    p_right = rollout["choice_p_right"].to_numpy(dtype=float)
    tracking = p_left+p_right
    observed_left = np.divide(
        p_left, tracking, out=np.full_like(p_left, np.nan), where=tracking > 0
    )
    rollout["choice_tracking_probability"] = tracking
    rollout["choice_left_conditional"] = observed_left
    rollout["cv_fold"] = rollout["trial"].astype(int).map(trial_to_fold).fillna(-1)
    rollout["cv_recursive_p_left"] = np.nan
    parameters = fold_parameters.set_index("fold")
    for trial, trial_rows in rollout.groupby("trial", sort=False):
        fold = int(trial_to_fold.get(int(trial), -1))
        if fold < 1 or fold not in parameters.index:
            continue
        parameter = parameters.loc[fold]
        indices = trial_rows.index.to_numpy(dtype=int)
        initial_ok = (
            trial_rows["gaze_valid"].fillna(False).to_numpy(dtype=bool)
            & (trial_rows["choice_tracking_probability"].to_numpy(float)
               >= float(min_tracking_probability))
            & np.isfinite(trial_rows["choice_left_conditional"])
        )
        if not np.any(initial_ok):
            continue
        start = int(np.flatnonzero(initial_ok)[0])
        probability_left = np.full(len(indices), np.nan)
        probability_left[start] = float(
            trial_rows["choice_left_conditional"].iloc[start]
        )
        onset = trial_rows["step_onset_abs"].to_numpy(dtype=float)
        delta = trial_rows["latency_aligned_value_delta"].to_numpy(dtype=float)
        left_sd = trial_rows[
            "latency_aligned_sensory_sd_left_deg"
        ].to_numpy(dtype=float)
        right_sd = trial_rows[
            "latency_aligned_sensory_sd_right_deg"
        ].to_numpy(dtype=float)
        gaze_left = trial_rows[
            "latency_aligned_gaze_distance_left_deg"
        ].to_numpy(dtype=float)
        gaze_right = trial_rows[
            "latency_aligned_gaze_distance_right_deg"
        ].to_numpy(dtype=float)
        separation = trial_rows[
            "latency_aligned_target_separation_deg"
        ].to_numpy(dtype=float)
        ambiguity = trial_rows[
            "latency_aligned_target_ambiguity"
        ].to_numpy(dtype=float)
        trial_time = trial_rows[
            "latency_aligned_trial_time_sec"
        ].to_numpy(dtype=float)
        control_mean = np.asarray([
            parameter[f"{column}_mean"] for column in SWITCH_CONTROL_COLUMNS
        ], dtype=float)
        control_sd = np.asarray([
            parameter[f"{column}_sd"] for column in SWITCH_CONTROL_COLUMNS
        ], dtype=float)
        theta = np.asarray([
            np.log(float(parameter["baseline_rate_per_s"])),
            np.log(float(parameter["guided_rate_scale"])),
            float(parameter["switch_cost_z"]),
            float(parameter["sensory_gamma"]),
            float(parameter["beta_gaze_error_z"]),
            float(parameter["beta_gaze_to_other_z"]),
            float(parameter["beta_target_separation_z"]),
            float(parameter["beta_target_ambiguity_z"]),
            float(parameter["beta_trial_time_z"]),
        ])
        reference_sd = float(parameter["sensory_sd_reference_deg"])
        advantage_mean = float(parameter["advantage_mean"])
        advantage_sd = float(parameter["advantage_sd"])
        for position in range(start+1, len(indices)):
            dt = onset[position]-onset[position-1]
            if not np.isfinite(dt) or dt <= 0:
                dt = float(trial_rows["step_duration_sec"].iloc[position-1])
            common = np.asarray([
                delta[position], left_sd[position], right_sd[position],
                gaze_left[position], gaze_right[position], separation[position],
                ambiguity[position], trial_time[position], dt,
            ])
            if not np.all(np.isfinite(common)) or dt <= 0:
                probability_left[position] = probability_left[position-1]
                continue
            left_controls = np.asarray([
                gaze_left[position], gaze_right[position],
                separation[position], ambiguity[position], trial_time[position],
            ])
            right_controls = np.asarray([
                gaze_right[position], gaze_left[position],
                separation[position], ambiguity[position], trial_time[position],
            ])
            left_controls = (left_controls-control_mean)/control_sd
            right_controls = (right_controls-control_mean)/control_sd
            advantage_lr = (-delta[position]-advantage_mean)/advantage_sd
            advantage_rl = (delta[position]-advantage_mean)/advantage_sd
            rate_lr = _switch_extension_rate(
                "cost_sensory", theta, np.asarray([advantage_lr]),
                np.asarray([right_sd[position]/reference_sd]), threshold_smoothness,
                left_controls[None, :],
            )[0]
            rate_rl = _switch_extension_rate(
                "cost_sensory", theta, np.asarray([advantage_rl]),
                np.asarray([left_sd[position]/reference_sd]), threshold_smoothness,
                right_controls[None, :],
            )[0]
            switch_lr = np.clip(-np.expm1(-rate_lr*dt), 0.0, 1.0)
            switch_rl = np.clip(-np.expm1(-rate_rl*dt), 0.0, 1.0)
            previous = probability_left[position-1]
            probability_left[position] = (
                previous*(1-switch_lr) + (1-previous)*switch_rl
            )
        rollout.loc[indices, "cv_recursive_p_left"] = probability_left
    return rollout


def fit_rw_learning_rate_comparison(
    session_data, models, *,
    initial_positive_learning_rate=.4,
    initial_negative_learning_rate=.2,
    eligibility_time_constant_sec=0.9, refractory_period_sec=0.25,
    initial_reward_probability=None,
    n_folds=5, seed=2026, min_tracking_probability=.5,
    hard_state_probability=.9, max_gap_sec=.1, latency_spread_ms=25.0,
    threshold_smoothness=.25, cost_bounds=(0.0, 3.0),
    gamma_bounds=(0.0, 5.0), control_bounds=(-5.0, 5.0),
    l2=1e-3, maxiter=250, optimize_learning_rates=True,
    value_scaling="candidate",
    grid_shape=None,
    positive_learning_rate_bounds=(1e-3, 1.0),
    negative_learning_rate_bounds=(1e-4, 1.0),
    alpha_optimizer="joint", alpha_optimizer_maxiter=20,
    alpha_optimizer_ftol=1e-5, alpha_block_cycles=2,
    alpha_block_xatol=1e-3, alpha_block_tol=1e-5,
    rw_engine="auto", n_jobs=1, reward_model="task-informed",
):
    """Profile-fit fold-specific RW rates versus the ideal observer.

    When ``optimize_learning_rates`` is true, the supplied positive and
    negative rates define one initialization point. In every outer trial fold,
    a bounded continuous
    optimizer proposes positive and negative rates. ``alpha_optimizer`` can
    be ``"joint"`` (L-BFGS-B) or ``"block-coordinate"``, which alternately
    profiles the positive and negative rate while holding the other fixed.
    Each proposal causally
    reconstructs the RW belief and fully refits the cost-sensory hazard on
    training switch outcomes, producing the profile likelihood for the two
    learning rates. The selected pair is evaluated once on held-out trials.
    The ideal observer uses the same folds and hazard specification. Fixed RW
    session setup and transition alignment are cached, nearby proposals warm-
    start the inner hazard fit, and folds may run in parallel via ``n_jobs``.
    Setting ``cost_bounds`` or ``gamma_bounds`` to ``"optimal_learner"``
    estimates that parameter from the ideal observer on each outer training
    fold and then fixes it for every RW learning-rate candidate in that fold.
    ``value_scaling="optimal_learner"`` applies the ideal observer's
    training-fold value mean and SD to every candidate, preserving genuine
    alpha-dependent differences in value magnitude.
    """
    if "ideal_observer" not in models or "rescorla_wagner" not in models:
        raise ValueError(
            "models must contain 'rescorla_wagner' and 'ideal_observer'"
        )
    initial_positive_learning_rate = float(initial_positive_learning_rate)
    initial_negative_learning_rate = float(initial_negative_learning_rate)
    if (
        not np.isfinite(initial_positive_learning_rate)
        or not 0 < initial_positive_learning_rate <= 1
    ):
        raise ValueError(
            "initial_positive_learning_rate must be in (0, 1]"
        )
    if (
        not np.isfinite(initial_negative_learning_rate)
        or not 0 <= initial_negative_learning_rate <= 1
    ):
        raise ValueError(
            "initial_negative_learning_rate must be in [0, 1]"
        )
    rate_pairs = [(
        initial_positive_learning_rate,
        initial_negative_learning_rate,
    )]
    eligibility_time_constant_sec = float(eligibility_time_constant_sec)
    refractory_period_sec = float(refractory_period_sec)
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError("n_folds must be at least two")
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero")
    rw_engine = str(rw_engine).strip().lower()
    reward_model = _normalize_reward_model(reward_model)
    if rw_engine not in {"auto", "numba", "numpy"}:
        raise ValueError("rw_engine must be 'auto', 'numba', or 'numpy'")
    alpha_optimizer = str(alpha_optimizer).strip().lower().replace("_", "-")
    alpha_optimizer = {
        "joint": "joint", "lbfgsb": "joint", "l-bfgs-b": "joint",
        "block": "block-coordinate", "coordinate": "block-coordinate",
        "block-coordinate": "block-coordinate",
    }.get(alpha_optimizer, alpha_optimizer)
    if alpha_optimizer not in {"joint", "block-coordinate"}:
        raise ValueError(
            "alpha_optimizer must be 'joint' or 'block-coordinate'"
        )
    value_scaling = str(value_scaling).strip().lower().replace("-", "_")
    value_scaling = {
        "candidate_specific": "candidate",
        "ideal": "optimal_learner",
        "optimal": "optimal_learner",
        "raw": "none",
    }.get(value_scaling, value_scaling)
    if value_scaling not in {"candidate", "optimal_learner", "none"}:
        raise ValueError(
            "value_scaling must be 'candidate', 'optimal_learner', or 'none'"
        )
    positive_learning_rate_bounds = tuple(map(
        float, positive_learning_rate_bounds
    ))
    negative_learning_rate_bounds = tuple(map(
        float, negative_learning_rate_bounds
    ))
    for name, bounds in (
        ("positive", positive_learning_rate_bounds),
        ("negative", negative_learning_rate_bounds),
    ):
        if (
            len(bounds) != 2 or not np.all(np.isfinite(bounds))
            or bounds[0] < 0 or bounds[1] > 1 or bounds[0] >= bounds[1]
        ):
            raise ValueError(
                f"{name}_learning_rate_bounds must increase within [0, 1]"
            )

    def resolve_hazard_bounds(value, name, default):
        if isinstance(value, str):
            if value.strip().lower().replace("-", "_") != "optimal_learner":
                raise ValueError(
                    f"{name}_bounds must be a numeric pair or "
                    "'optimal_learner'"
                )
            return True, tuple(map(float, default))
        bounds = tuple(map(float, value))
        if (
            len(bounds) != 2 or np.any(~np.isfinite(bounds))
            or bounds[0] > bounds[1]
        ):
            raise ValueError(f"{name}_bounds must be a finite increasing pair")
        return False, bounds

    cost_from_optimal, calibration_cost_bounds = resolve_hazard_bounds(
        cost_bounds, "cost", (0.0, 3.0)
    )
    gamma_from_optimal, calibration_gamma_bounds = resolve_hazard_bounds(
        gamma_bounds, "gamma", (0.0, 5.0)
    )

    rw_reference = models["rescorla_wagner"]
    reference_parameters = rw_reference["parameters"]
    if grid_shape is None:
        grid_shape = rewlearn._square_grid_size(
            reference_parameters["grid_shape"]
        )
    else:
        grid_shape = rewlearn._square_grid_size(grid_shape)
    prior_mean_px = reference_parameters["prior_mean_px"]
    prior_sd_deg = float(reference_parameters["prior_sd_deg"])
    if initial_reward_probability is None:
        initial_reward_probability = reference_parameters[
            "initial_reward_probability"
        ]
    key_columns = ["trial", "step", "step_onset_abs", "switch_direction"]
    shared = None
    shared_keys = None
    advantages = {}
    full_value_deltas = {}
    full_step_keys = None
    value_alignment = None
    transition_step_positions = None
    transition_direction_sign = None
    rw_prepared = None
    def rate_key(rate_pair):
        return tuple(float(np.round(value, 10)) for value in rate_pair)

    def ensure_rw_candidate(rate_pair):
        nonlocal shared, shared_keys, full_step_keys, value_alignment
        nonlocal transition_step_positions, transition_direction_sign
        nonlocal rw_prepared
        rate_pair = rate_key(rate_pair)
        if rate_pair in advantages:
            return rate_pair
        positive_rate, negative_rate = rate_pair
        build_full = rw_prepared is None
        rw_result = build_rescorla_wagner_belief(
            session_data["ex"], session_data["steps"], session_data["events"],
            grid_shape=grid_shape,
            prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=positive_rate,
            negative_learning_rate=negative_rate,
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            store_snapshot_beliefs=build_full,
            store_belief_diagnostics=build_full,
            value_only=not build_full,
            prepared=rw_prepared,
            return_prepared=build_full,
            engine=rw_engine,
            reward_model=reward_model,
        )
        if build_full:
            rw_prepared = rw_result["_rw_prepared"]
        else:
            delta = rw_result["steps"][
                "belief_value_delta_left_minus_right"
            ].to_numpy(dtype=float)
            if len(delta) != len(full_step_keys):
                raise RuntimeError("RW step rows changed across learning rates")
            full_value_deltas[rate_pair] = delta
            aligned_delta = _apply_latency_value_alignment(
                delta, value_alignment
            )
            advantages[rate_pair] = (
                transition_direction_sign
                * aligned_delta[transition_step_positions]
            )
            return rate_pair
        rw_steps = rw_result["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable"
        ).reset_index(drop=True)
        step_keys = pd.MultiIndex.from_frame(
            rw_steps[["trial", "step", "step_onset_abs"]]
        )
        if full_step_keys is None:
            full_step_keys = step_keys
        elif not step_keys.equals(full_step_keys):
            raise RuntimeError("RW step rows changed across learning rates")
        full_value_deltas[rate_pair] = rw_steps[
            "belief_value_delta_left_minus_right"
        ].to_numpy(dtype=float)
        if shared is None:
            transitions = _cost_sensory_transition_table(
                rw_result, min_tracking_probability,
                hard_state_probability, max_gap_sec, latency_spread_ms,
            )
            keys = pd.MultiIndex.from_frame(transitions[key_columns])
            shared = transitions.copy()
            shared_keys = keys
            value_alignment = _build_latency_value_alignment(
                rw_steps, latency_spread_ms
            )
            transition_keys = pd.MultiIndex.from_frame(
                transitions[["trial", "step", "step_onset_abs"]]
            )
            transition_step_positions = full_step_keys.get_indexer(
                transition_keys
            )
            if np.any(transition_step_positions < 0):
                raise RuntimeError(
                    "Transition rows do not align with RW step rows"
                )
            transition_direction_sign = np.where(
                transitions["switch_direction"].to_numpy(dtype=str)
                == "TLeft_to_TRight", -1.0, 1.0,
            )
            advantages[rate_pair] = transitions[
                "value_advantage_other_minus_current"
            ].to_numpy(dtype=float)
        else:
            aligned_delta = _apply_latency_value_alignment(
                full_value_deltas[rate_pair], value_alignment
            )
            advantages[rate_pair] = (
                transition_direction_sign
                * aligned_delta[transition_step_positions]
            )
        return rate_pair

    print(
        "Building RW learning-rate initializations: "
        f"0/{len(rate_pairs)}", end="", flush=True,
    )
    for rate_index, rate_pair in enumerate(rate_pairs, start=1):
        ensure_rw_candidate(rate_pair)
        print(
            f"\rBuilding RW learning-rate initializations: "
            f"{rate_index}/{len(rate_pairs)}", end="", flush=True,
        )
    print()

    ideal = _cost_sensory_transition_table(
        models["ideal_observer"], min_tracking_probability,
        hard_state_probability, max_gap_sec, latency_spread_ms,
    )
    ideal_keys = pd.MultiIndex.from_frame(ideal[key_columns])
    if not ideal_keys.equals(shared_keys):
        raise RuntimeError(
            "RW and ideal-observer transition rows do not align"
        )
    ideal_advantage = ideal[
        "value_advantage_other_minus_current"
    ].to_numpy(dtype=float)

    trials = np.asarray(sorted(shared["trial"].astype(int).unique()))
    if len(trials) < n_folds:
        raise ValueError("Fewer usable trials than requested CV folds")
    shuffled = trials.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    folds = np.array_split(shuffled, n_folds)
    outcome = shared["soft_switch_probability"].to_numpy(dtype=float)
    weights = shared["transition_weight"].to_numpy(dtype=float)
    duration = shared["transition_duration_sec"].to_numpy(dtype=float)
    uncertainty = shared["sensory_sd_other_deg"].to_numpy(dtype=float)
    controls = shared.loc[:, SWITCH_CONTROL_COLUMNS].to_numpy(dtype=float)

    output_tables = {
        "rescorla_wagner": shared.copy(),
        "ideal_observer": ideal.copy(),
    }
    for table in output_tables.values():
        table["cv_fold"] = -1
        table["cv_probability_cost_sensory"] = np.nan
    # The RW column is overwritten fold by fold with the advantage generated
    # by that fold's training-selected learning rate.
    output_tables["rescorla_wagner"][
        "value_advantage_other_minus_current"
    ] = np.nan

    fold_parameter_rows = []
    profile_rows = []
    optimization_rows = []
    controls_probability = np.full(len(shared), np.nan)

    def weighted_value_scale(advantage, train):
        mean = float(np.average(advantage[train], weights=weights[train]))
        sd = float(np.sqrt(np.average(
            (advantage[train]-mean)**2, weights=weights[train]
        )))
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        return mean, sd

    def fit_fold(
        advantage, train, controls_z, uncertainty_ratio,
        initial_theta=None, fitted_cost_bounds=None,
        fitted_gamma_bounds=None, scaling_mean=None, scaling_sd=None,
    ):
        if value_scaling == "none":
            mean, sd = 0.0, 1.0
        elif scaling_mean is None or scaling_sd is None:
            mean, sd = weighted_value_scale(advantage, train)
        else:
            mean, sd = float(scaling_mean), float(scaling_sd)
        advantage_z = (advantage-mean)/sd
        theta = _fit_switch_extension(
            "cost_sensory", advantage_z[train], uncertainty_ratio[train],
            outcome[train], weights[train], duration[train],
            threshold_smoothness,
            calibration_cost_bounds if fitted_cost_bounds is None
            else fitted_cost_bounds,
            calibration_gamma_bounds if fitted_gamma_bounds is None
            else fitted_gamma_bounds,
            l2, maxiter,
            controls_z=controls_z[train], control_bounds=control_bounds,
            initial_theta=initial_theta,
        )
        train_rate = _switch_extension_rate(
            "cost_sensory", theta, advantage_z[train],
            uncertainty_ratio[train], threshold_smoothness,
            controls_z[train],
        )
        train_probability = np.clip(
            -np.expm1(-train_rate*duration[train]), 1e-9, 1-1e-9
        )
        train_nll = float(-np.sum(weights[train] * (
            outcome[train]*np.log(train_probability)
            + (1-outcome[train])*np.log(1-train_probability)
        )) / np.sum(weights[train]))
        return theta, mean, sd, advantage_z, train_nll

    def fit_one_fold(fold, test_trials):
        test = shared["trial"].isin(test_trials).to_numpy()
        train = ~test
        uncertainty_reference = float(np.median(uncertainty[train]))
        uncertainty_ratio = uncertainty/uncertainty_reference
        control_mean = np.average(
            controls[train], axis=0, weights=weights[train]
        )
        control_sd = np.sqrt(np.average(
            (controls[train]-control_mean)**2,
            axis=0, weights=weights[train],
        ))
        control_sd[~np.isfinite(control_sd) | (control_sd < 1e-12)] = 1.0
        controls_z = (controls-control_mean)/control_sd

        controls_theta = _fit_switch_extension(
            "controls_only", np.zeros(np.sum(train)),
            uncertainty_ratio[train], outcome[train], weights[train],
            duration[train], threshold_smoothness, calibration_cost_bounds,
            calibration_gamma_bounds, l2, maxiter,
            controls_z=controls_z[train],
            control_bounds=control_bounds,
        )
        controls_rate = _switch_extension_rate(
            "controls_only", controls_theta, np.zeros(np.sum(test)),
            uncertainty_ratio[test], threshold_smoothness, controls_z[test],
        )
        fold_controls_probability = np.clip(
            -np.expm1(-controls_rate*duration[test]), 1e-9, 1-1e-9
        )

        if value_scaling == "optimal_learner":
            reference_value_mean, reference_value_sd = weighted_value_scale(
                ideal_advantage, train
            )
        else:
            reference_value_mean, reference_value_sd = None, None

        # Calibrate requested nuisance parameters from the task-informed
        # observer using this outer fold's training trials only.
        ideal_fit = fit_fold(
            ideal_advantage, train, controls_z, uncertainty_ratio,
            fitted_cost_bounds=calibration_cost_bounds,
            fitted_gamma_bounds=calibration_gamma_bounds,
            scaling_mean=reference_value_mean,
            scaling_sd=reference_value_sd,
        )
        ideal_theta = ideal_fit[0]
        optimal_cost = float(ideal_theta[2])
        optimal_gamma = float(ideal_theta[3])
        rw_cost_bounds = (
            (optimal_cost, optimal_cost)
            if cost_from_optimal else calibration_cost_bounds
        )
        rw_gamma_bounds = (
            (optimal_gamma, optimal_gamma)
            if gamma_from_optimal else calibration_gamma_bounds
        )

        candidate_fits = {}
        local_profile_rows = []
        for rate_pair in rate_pairs:
            rate_pair = ensure_rw_candidate(rate_pair)
            positive_rate, negative_rate = rate_pair
            candidate = fit_fold(
                advantages[rate_pair], train, controls_z, uncertainty_ratio,
                fitted_cost_bounds=rw_cost_bounds,
                fitted_gamma_bounds=rw_gamma_bounds,
                scaling_mean=reference_value_mean,
                scaling_sd=reference_value_sd,
            )
            candidate_fits[rate_pair] = candidate
            theta, _, _, advantage_z, train_nll = candidate
            candidate_test_rate = _switch_extension_rate(
                "cost_sensory", theta, advantage_z[test],
                uncertainty_ratio[test], threshold_smoothness,
                controls_z[test],
            )
            candidate_probability = np.clip(
                -np.expm1(-candidate_test_rate*duration[test]),
                1e-9, 1-1e-9,
            )
            heldout_nll = float(-np.sum(weights[test] * (
                outcome[test]*np.log(candidate_probability)
                + (1-outcome[test])*np.log(1-candidate_probability)
            )) / np.sum(weights[test]))
            heldout_brier = float(np.average(
                (candidate_probability-outcome[test])**2,
                weights=weights[test],
            ))
            heldout_trial_r2 = _trial_switch_count_r2(
                shared.loc[test, "trial"], outcome[test],
                candidate_probability, weights[test],
            )
            local_profile_rows.append({
                "fold": fold,
                "positive_learning_rate": positive_rate,
                "negative_learning_rate": negative_rate,
                "training_nll": train_nll,
                "heldout_nll": heldout_nll,
                "heldout_brier": heldout_brier,
                "heldout_trial_switch_count_r2": heldout_trial_r2,
            })
        selected_pair = min(
            candidate_fits, key=lambda value: candidate_fits[value][-1]
        )
        optimizer_result = None
        local_optimization_rows = []
        if optimize_learning_rates:
            evaluated = set()
            optimization_context = {}

            def profile_objective(rate_values):
                pair = ensure_rw_candidate(rate_values)
                if pair not in candidate_fits:
                    nearest_pair = min(
                        candidate_fits,
                        key=lambda known: (
                            ((known[0]-pair[0]) / (
                                positive_learning_rate_bounds[1]
                                - positive_learning_rate_bounds[0]
                            ))**2
                            + ((known[1]-pair[1]) / (
                                negative_learning_rate_bounds[1]
                                - negative_learning_rate_bounds[0]
                            ))**2
                        ),
                    )
                    candidate_fits[pair] = fit_fold(
                        advantages[pair], train, controls_z,
                        uncertainty_ratio,
                        initial_theta=candidate_fits[nearest_pair][0],
                        fitted_cost_bounds=rw_cost_bounds,
                        fitted_gamma_bounds=rw_gamma_bounds,
                        scaling_mean=reference_value_mean,
                        scaling_sd=reference_value_sd,
                    )
                training_nll = float(candidate_fits[pair][-1])
                if pair not in evaluated:
                    evaluated.add(pair)
                    theta, _, _, advantage_z, _ = candidate_fits[pair]
                    heldout_rate = _switch_extension_rate(
                        "cost_sensory", theta, advantage_z[test],
                        uncertainty_ratio[test], threshold_smoothness,
                        controls_z[test],
                    )
                    heldout_probability = np.clip(
                        -np.expm1(-heldout_rate*duration[test]),
                        1e-9, 1-1e-9,
                    )
                    heldout_nll = float(-np.sum(weights[test] * (
                        outcome[test]*np.log(heldout_probability)
                        + (1-outcome[test])
                        * np.log(1-heldout_probability)
                    )) / np.sum(weights[test]))
                    heldout_brier = float(np.average(
                        (heldout_probability-outcome[test])**2,
                        weights=weights[test],
                    ))
                    heldout_trial_r2 = _trial_switch_count_r2(
                        shared.loc[test, "trial"], outcome[test],
                        heldout_probability, weights[test],
                    )
                    local_optimization_rows.append({
                        "fold": fold,
                        "evaluation": len(evaluated),
                        "positive_learning_rate": pair[0],
                        "negative_learning_rate": pair[1],
                        "training_nll": training_nll,
                        "heldout_nll": heldout_nll,
                        "heldout_brier": heldout_brier,
                        "heldout_trial_switch_count_r2": heldout_trial_r2,
                        "optimizer_method": alpha_optimizer,
                        "block_cycle": optimization_context.get("cycle", 0),
                        "block_coordinate": optimization_context.get(
                            "coordinate", "joint"
                        ),
                        "selected": False,
                    })
                    if n_jobs == 1:
                        print(
                            f"\rProfile optimizing RW fold {fold}/{n_folds}: "
                            f"{len(evaluated)} alpha evaluations",
                            end="", flush=True,
                        )
                return training_nll

            optimizer_result = _optimize_profile_learning_rates(
                profile_objective,
                np.asarray(selected_pair, dtype=float),
                bounds=(
                    positive_learning_rate_bounds,
                    negative_learning_rate_bounds,
                ),
                method=alpha_optimizer,
                maxiter=alpha_optimizer_maxiter,
                ftol=alpha_optimizer_ftol,
                block_cycles=alpha_block_cycles,
                block_xatol=alpha_block_xatol,
                block_tol=alpha_block_tol,
                evaluation_context=optimization_context,
            )
            profile_objective(optimizer_result.x)
            selected_pair = min(
                candidate_fits, key=lambda value: candidate_fits[value][-1]
            )
            for trace_row in local_optimization_rows:
                trace_row["selected"] = rate_key((
                    trace_row["positive_learning_rate"],
                    trace_row["negative_learning_rate"],
                )) == selected_pair

        model_results = {}
        for model_name, advantage, fitted_pair in (
            (
                "rescorla_wagner", advantages[selected_pair], selected_pair,
            ),
            ("ideal_observer", ideal_advantage, (np.nan, np.nan)),
        ):
            if model_name == "rescorla_wagner":
                theta, mean, sd, advantage_z, train_nll = candidate_fits[
                    selected_pair
                ]
            else:
                theta, mean, sd, advantage_z, train_nll = ideal_fit
            test_rate = _switch_extension_rate(
                "cost_sensory", theta, advantage_z[test],
                uncertainty_ratio[test], threshold_smoothness,
                controls_z[test],
            )
            probability = np.clip(
                -np.expm1(-test_rate*duration[test]), 1e-9, 1-1e-9
            )
            row = {
                "model": model_name,
                "variant": "cost_sensory",
                "fold": fold,
                "n_train_trials": int(len(trials)-len(test_trials)),
                "n_test_trials": int(len(test_trials)),
                "rw_learning_rate": fitted_pair[0],
                "rw_positive_learning_rate": fitted_pair[0],
                "rw_negative_learning_rate": fitted_pair[1],
                "training_nll": train_nll,
                "alpha_optimizer_success": (
                    bool(optimizer_result.success)
                    if optimizer_result is not None
                    and model_name == "rescorla_wagner" else np.nan
                ),
                "alpha_optimizer_n_evaluations": (
                    int(len(evaluated))
                    if optimizer_result is not None
                    and model_name == "rescorla_wagner" else 0
                ),
                "alpha_optimizer_method": (
                    alpha_optimizer
                    if model_name == "rescorla_wagner" else np.nan
                ),
                "alpha_block_cycles_completed": (
                    int(optimizer_result.block_cycles_completed)
                    if optimizer_result is not None
                    and model_name == "rescorla_wagner" else 0
                ),
                "advantage_mean": mean,
                "advantage_sd": sd,
                "value_scaling": value_scaling,
                "sensory_sd_reference_deg": uncertainty_reference,
                "baseline_rate_per_s": float(np.exp(theta[0])),
                "linear_beta": float(theta[1]),
                "beta_switch_value": float(theta[1]),
                "guided_rate_scale": float(np.exp(theta[1])),
                "switch_cost_z": float(theta[2]),
                "sensory_gamma": float(theta[3]),
                "cost_parameter_source": (
                    "optimal_learner" if cost_from_optimal
                    and model_name == "rescorla_wagner" else "fitted"
                ),
                "gamma_parameter_source": (
                    "optimal_learner" if gamma_from_optimal
                    and model_name == "rescorla_wagner" else "fitted"
                ),
                "optimal_learner_switch_cost_z": optimal_cost,
                "optimal_learner_sensory_gamma": optimal_gamma,
                "beta_gaze_error_z": float(theta[4]),
                "beta_gaze_to_other_z": float(theta[5]),
                "beta_target_separation_z": float(theta[6]),
                "beta_target_ambiguity_z": float(theta[7]),
                "beta_trial_time_z": float(theta[8]),
            }
            for column, value in zip(SWITCH_CONTROL_COLUMNS, control_mean):
                row[f"{column}_mean"] = float(value)
            for column, value in zip(SWITCH_CONTROL_COLUMNS, control_sd):
                row[f"{column}_sd"] = float(value)
            model_results[model_name] = {
                "probability": probability,
                "advantage": advantage[test],
                "parameters": row,
            }
        return {
            "fold": int(fold),
            "test": test,
            "controls_probability": fold_controls_probability,
            "models": model_results,
            "profile_rows": local_profile_rows,
            "optimization_rows": local_optimization_rows,
            "selected_pair": selected_pair,
            "selected_value_delta": full_value_deltas[selected_pair],
        }

    print(
        f"Fitting RW/ideal cost-sensory folds with n_jobs={n_jobs}: "
        f"0/{n_folds}", flush=True,
    )
    fold_arguments = list(enumerate(folds, start=1))
    if n_jobs == 1:
        fitted_folds = [
            fit_one_fold(fold, test_trials)
            for fold, test_trials in fold_arguments
        ]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError(
                "Parallel RW folds require joblib; install it in this kernel."
            ) from exc
        fitted_folds = Parallel(
            n_jobs=n_jobs, prefer="processes", verbose=5,
        )(
            delayed(fit_one_fold)(fold, test_trials)
            for fold, test_trials in fold_arguments
        )
    for completed, fold_result in enumerate(fitted_folds, start=1):
        fold = fold_result["fold"]
        test = fold_result["test"]
        controls_probability[test] = fold_result["controls_probability"]
        profile_rows.extend(fold_result["profile_rows"])
        optimization_rows.extend(fold_result["optimization_rows"])
        selected_pair = rate_key(fold_result["selected_pair"])
        full_value_deltas[selected_pair] = fold_result[
            "selected_value_delta"
        ]
        for model_name, model_result in fold_result["models"].items():
            table = output_tables[model_name]
            table.loc[test, "cv_fold"] = fold
            table.loc[
                test, "cv_probability_cost_sensory"
            ] = model_result["probability"]
            if model_name == "rescorla_wagner":
                table.loc[
                    test, "value_advantage_other_minus_current"
                ] = model_result["advantage"]
            fold_parameter_rows.append(model_result["parameters"])
        print(
            f"RW/ideal cost-sensory folds finished: "
            f"{completed}/{n_folds}", flush=True,
        )

    parameter_table = pd.DataFrame(fold_parameter_rows)
    valid_controls = np.isfinite(controls_probability)
    controls_nll = float(-np.sum(weights[valid_controls] * (
        outcome[valid_controls]*np.log(controls_probability[valid_controls])
        + (1-outcome[valid_controls])
        * np.log(1-controls_probability[valid_controls])
    )) / np.sum(weights[valid_controls]))
    controls_brier = float(np.average(
        (controls_probability[valid_controls]-outcome[valid_controls])**2,
        weights=weights[valid_controls],
    ))
    oracle_probability = np.clip(outcome, 1e-9, 1-1e-9)
    oracle_nll = float(-np.sum(weights * (
        outcome*np.log(oracle_probability)
        + (1-outcome)*np.log(1-oracle_probability)
    )) / np.sum(weights))
    oracle_brier = 0.0
    reducible_nll = controls_nll-oracle_nll
    metric_rows = []
    for model_name, table in output_tables.items():
        probability = table[
            "cv_probability_cost_sensory"
        ].to_numpy(dtype=float)
        valid = np.isfinite(probability)
        nll = float(-np.sum(weights[valid] * (
            outcome[valid]*np.log(probability[valid])
            + (1-outcome[valid])*np.log(1-probability[valid])
        )) / np.sum(weights[valid]))
        brier = float(np.average(
            (probability[valid]-outcome[valid])**2,
            weights=weights[valid],
        ))
        hard = table["hard_transition_available"].to_numpy(bool) & valid
        ap, auc, n_switch, n_stay = _hard_transition_metrics(
            table.loc[hard, "hard_switch"], probability[hard]
        )
        metric_rows.append({
            "model": model_name,
            "variant": "cost_sensory",
            "cv_nll": nll,
            "cv_brier": brier,
            "trial_switch_count_r2": _table_trial_switch_count_r2(
                table, "cv_probability_cost_sensory"
            ),
            "hard_switch_average_precision": ap,
            "hard_switch_roc_auc": auc,
            "n_hard_switch": n_switch,
            "n_hard_stay": n_stay,
            "controls_only_cv_nll": controls_nll,
            "posterior_oracle_nll": oracle_nll,
            "nll_gap_to_oracle": nll-oracle_nll,
            "fraction_reducible_nll_captured": (
                (controls_nll-nll)/reducible_nll
                if reducible_nll > 0 else np.nan
            ),
            "controls_only_cv_brier": controls_brier,
            "posterior_oracle_brier": oracle_brier,
            "brier_skill_vs_controls": (
                1.0-brier/controls_brier if controls_brier > 0 else np.nan
            ),
        })
    metrics = pd.DataFrame(metric_rows)
    rw_rows = parameter_table.loc[
        parameter_table["model"] == "rescorla_wagner"
    ]
    rw_positive_rates = rw_rows[
        "rw_positive_learning_rate"
    ].to_numpy(dtype=float)
    rw_negative_rates = rw_rows[
        "rw_negative_learning_rate"
    ].to_numpy(dtype=float)
    representative_positive_rate = float(np.exp(
        np.median(np.log(rw_positive_rates))
    ))
    if np.any(rw_negative_rates == 0):
        representative_negative_rate = float(np.median(rw_negative_rates))
    else:
        representative_negative_rate = float(np.exp(
            np.median(np.log(rw_negative_rates))
        ))
    representative_rw = build_rescorla_wagner_belief(
        session_data["ex"], session_data["steps"], session_data["events"],
        grid_shape=grid_shape,
        prior_mean_px=prior_mean_px,
        prior_sd_deg=prior_sd_deg,
        learning_rate=representative_positive_rate,
        negative_learning_rate=representative_negative_rate,
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec,
        initial_reward_probability=initial_reward_probability,
        prepared=rw_prepared,
        reward_model=reward_model,
    )
    representative_rw["name"] = "rescorla_wagner"
    trial_to_fold = {
        int(trial): int(fold)
        for trial, fold in output_tables["rescorla_wagner"].groupby(
            "trial", sort=False
        )["cv_fold"].first().items()
        if int(fold) > 0
    }
    rw_rollout_result = dict(representative_rw)
    rw_rollout_steps = representative_rw["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True).copy()
    if not pd.MultiIndex.from_frame(
        rw_rollout_steps[["trial", "step", "step_onset_abs"]]
    ).equals(full_step_keys):
        raise RuntimeError("Representative RW step rows do not align")
    rw_parameters = parameter_table.loc[
        parameter_table["model"] == "rescorla_wagner"
    ]
    for parameter in rw_parameters.itertuples(index=False):
        selected_trials = [
            trial for trial, fold in trial_to_fold.items()
            if fold == int(parameter.fold)
        ]
        selected = rw_rollout_steps["trial"].astype(int).isin(
            selected_trials
        ).to_numpy()
        rw_rollout_steps.loc[
            selected, "belief_value_delta_left_minus_right"
        ] = full_value_deltas[(
            float(parameter.rw_positive_learning_rate),
            float(parameter.rw_negative_learning_rate),
        )][selected]
    rw_rollout_result["steps"] = rw_rollout_steps
    model_outputs = {
        name: {
            "transitions": table,
            "fold_parameters": parameter_table.loc[
                parameter_table["model"] == name
            ].reset_index(drop=True),
        }
        for name, table in output_tables.items()
    }
    model_outputs["rescorla_wagner"]["rollout"] = (
        _cost_sensory_recursive_rollout(
            rw_rollout_result,
            model_outputs["rescorla_wagner"]["fold_parameters"],
            trial_to_fold,
            min_tracking_probability=min_tracking_probability,
            latency_spread_ms=latency_spread_ms,
            threshold_smoothness=threshold_smoothness,
        )
    )
    model_outputs["ideal_observer"]["rollout"] = (
        _cost_sensory_recursive_rollout(
            models["ideal_observer"],
            model_outputs["ideal_observer"]["fold_parameters"],
            trial_to_fold,
            min_tracking_probability=min_tracking_probability,
            latency_spread_ms=latency_spread_ms,
            threshold_smoothness=threshold_smoothness,
        )
    )
    print("RW versus ideal-observer cost-sensory comparison")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    print(
        "RW positive learning rate by fold:",
        np.array2string(rw_positive_rates, precision=4),
        f"; representative={representative_positive_rate:.4g}",
    )
    print(
        "RW negative learning rate by fold:",
        np.array2string(rw_negative_rates, precision=4),
        f"; representative={representative_negative_rate:.4g}",
    )
    return {
        "models": model_outputs,
        "metrics": metrics,
        "fold_parameters": parameter_table,
        "alpha_profile": pd.DataFrame(profile_rows),
        "alpha_optimization_trace": pd.DataFrame(optimization_rows),
        "ceiling_diagnostics": {
            "outcome": outcome.copy(),
            "weights": weights.copy(),
            "duration": duration.copy(),
            "controls_probability": controls_probability.copy(),
            "oracle_probability": oracle_probability.copy(),
        },
        "representative_models": {
            "rescorla_wagner": representative_rw,
            "ideal_observer": models["ideal_observer"],
        },
        "config": {
            "variants": ("cost_sensory",),
            "n_folds": n_folds,
            "seed": int(seed),
            "initial_positive_learning_rate": (
                initial_positive_learning_rate
            ),
            "initial_negative_learning_rate": (
                initial_negative_learning_rate
            ),
            "optimize_learning_rates": bool(optimize_learning_rates),
            "value_scaling": value_scaling,
            "positive_learning_rate_bounds": positive_learning_rate_bounds,
            "negative_learning_rate_bounds": negative_learning_rate_bounds,
            "alpha_optimizer": alpha_optimizer,
            "alpha_optimizer_maxiter": int(alpha_optimizer_maxiter),
            "alpha_optimizer_ftol": float(alpha_optimizer_ftol),
            "alpha_block_cycles": int(alpha_block_cycles),
            "alpha_block_xatol": float(alpha_block_xatol),
            "alpha_block_tol": float(alpha_block_tol),
            "n_jobs": n_jobs,
            "rw_engine": (
                "numba" if (
                    rw_engine == "numba"
                    or (rw_engine == "auto"
                        and _rw_value_only_numba_kernel is not None)
                ) else "numpy"
            ),
            "grid_shape": grid_shape,
            "cached_rw_session_setup": True,
            "cached_transition_geometry": True,
            "warm_started_switch_fits": True,
            "initial_reward_probability": initial_reward_probability,
            "representative_positive_learning_rate": representative_positive_rate,
            "representative_negative_learning_rate": representative_negative_rate,
            "eligibility_time_constant_sec": eligibility_time_constant_sec,
            "refractory_period_sec": refractory_period_sec,
            "threshold_smoothness": float(threshold_smoothness),
            "latency_spread_ms": float(latency_spread_ms),
            "min_tracking_probability": float(min_tracking_probability),
            "hard_state_probability": float(hard_state_probability),
            "max_gap_sec": float(max_gap_sec),
            "l2": float(l2),
            "maxiter": int(maxiter),
            "cost_bounds": (
                "optimal_learner" if cost_from_optimal
                else calibration_cost_bounds
            ),
            "gamma_bounds": (
                "optimal_learner" if gamma_from_optimal
                else calibration_gamma_bounds
            ),
            "optimal_learner_cost_fit_bounds": calibration_cost_bounds,
            "optimal_learner_gamma_fit_bounds": calibration_gamma_bounds,
            "control_bounds": tuple(control_bounds),
            "control_columns": SWITCH_CONTROL_COLUMNS,
            "reward_model": reward_model,
        },
    }


def fit_positive_event_kalman_comparison(
    session_data, models, rw_comparison, *,
    initial_internal_observation_sd_deg=1.0,
    initial_process_sd_deg_sqrt_sec=0.1,
    internal_observation_sd_deg_bounds=(1e-4, 10.0),
    process_sd_deg_sqrt_sec_bounds=(1e-4, 3.0),
    eligibility_time_constant_sec=0.9, refractory_period_sec=0.25,
    value_scaling="optimal_learner", cost_bounds="optimal_learner",
    gamma_bounds="optimal_learner", threshold_smoothness=.25,
    control_bounds=(-5.0, 5.0), l2=1e-3, maxiter=80,
    parameter_optimizer="block-coordinate", parameter_optimizer_maxiter=15,
    parameter_block_cycles=2, parameter_block_xatol=1e-3,
    parameter_block_tol=1e-5, grid_shape=None, n_jobs=1,
    reward_model="task-informed",
):
    """Profile a positive-event Kalman learner against RW/ideal/no learning.

    The outer held-out folds are independent and may be fit in parallel with
    ``n_jobs``. Process workers are used so that the fold-specific optimizers
    do not contend for Python's interpreter lock.
    """
    required = {"no_learning", "ideal_observer"}
    missing = sorted(required.difference(models))
    if missing:
        raise ValueError("models are missing: " + ", ".join(missing))
    if not {"rescorla_wagner", "ideal_observer"}.issubset(
        rw_comparison.get("models", {})
    ):
        raise ValueError("rw_comparison must contain fitted RW and ideal models")
    rw_config = rw_comparison["config"]
    reward_model = _normalize_reward_model(reward_model)
    value_scaling = str(value_scaling).strip().lower().replace("-", "_")
    value_scaling = {
        "optimal": "optimal_learner", "ideal": "optimal_learner",
        "candidate_specific": "candidate", "raw": "none",
    }.get(value_scaling, value_scaling)
    if value_scaling not in {"optimal_learner", "candidate", "none"}:
        raise ValueError(
            "value_scaling must be optimal_learner, candidate, or none"
        )
    internal_sd_bounds = tuple(map(float, internal_observation_sd_deg_bounds))
    process_bounds = tuple(map(float, process_sd_deg_sqrt_sec_bounds))
    for name, bounds in (
        ("internal_observation_sd_deg", internal_sd_bounds),
        ("process_sd_deg_sqrt_sec", process_bounds),
    ):
        if (
            len(bounds) != 2 or np.any(~np.isfinite(bounds))
            or bounds[0] <= 0 or bounds[0] >= bounds[1]
        ):
            raise ValueError(f"{name}_bounds must be positive and increasing")
    initial_pair = (
        float(initial_internal_observation_sd_deg),
        float(initial_process_sd_deg_sqrt_sec),
    )
    if not (
        internal_sd_bounds[0] <= initial_pair[0] <= internal_sd_bounds[1]
        and process_bounds[0] <= initial_pair[1] <= process_bounds[1]
    ):
        raise ValueError("Initial Kalman parameters must lie within their bounds")
    parameter_optimizer = str(parameter_optimizer).strip().lower().replace("_", "-")
    if parameter_optimizer not in {"joint", "block-coordinate"}:
        raise ValueError("parameter_optimizer must be joint or block-coordinate")
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero")

    def resolve_bounds(value, name, default):
        if isinstance(value, str):
            if value.strip().lower().replace("-", "_") != "optimal_learner":
                raise ValueError(
                    f"{name}_bounds must be numeric or 'optimal_learner'"
                )
            return True, tuple(map(float, default))
        bounds = tuple(map(float, value))
        if len(bounds) != 2 or bounds[0] > bounds[1]:
            raise ValueError(f"{name}_bounds must be increasing")
        return False, bounds

    cost_from_optimal, numeric_cost_bounds = resolve_bounds(
        cost_bounds, "cost", (0.0, 3.0)
    )
    gamma_from_optimal, numeric_gamma_bounds = resolve_bounds(
        gamma_bounds, "gamma", (0.0, 5.0)
    )
    reference_parameters = models["no_learning"]["parameters"]
    if grid_shape is None:
        grid_shape = int(reference_parameters["grid_shape"])
    grid_shape = rewlearn._square_grid_size(grid_shape)
    prior_mean_px = reference_parameters["prior_mean_px"]
    prior_sd_deg = float(reference_parameters["prior_sd_deg"])
    min_tracking_probability = float(rw_config["min_tracking_probability"])
    hard_state_probability = float(rw_config["hard_state_probability"])
    max_gap_sec = float(rw_config["max_gap_sec"])
    latency_spread_ms = float(rw_config["latency_spread_ms"])
    transition_args = (
        min_tracking_probability, hard_state_probability,
        max_gap_sec, latency_spread_ms,
    )

    initial_kalman = build_positive_event_kalman_belief(
        session_data["ex"], session_data["steps"], session_data["events"],
        grid_shape=grid_shape, prior_mean_px=prior_mean_px,
        prior_sd_deg=prior_sd_deg,
        internal_observation_sd_deg=initial_pair[0],
        process_sd_deg_sqrt_sec=initial_pair[1],
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec,
        return_prepared=True,
        reward_model=reward_model,
    )
    prepared = initial_kalman.pop("_kalman_prepared")
    kalman_reference = _cost_sensory_transition_table(
        initial_kalman, *transition_args
    )
    no_learning = _cost_sensory_transition_table(
        models["no_learning"], *transition_args
    )
    ideal = rw_comparison["models"]["ideal_observer"]["transitions"]
    key_columns = ["trial", "step", "step_onset_abs", "switch_direction"]
    reference_keys = pd.MultiIndex.from_frame(kalman_reference[key_columns])
    for name, table in (("no_learning", no_learning), ("ideal_observer", ideal)):
        if not pd.MultiIndex.from_frame(table[key_columns]).equals(reference_keys):
            raise RuntimeError(f"Kalman and {name} transition rows do not align")

    kalman_steps = initial_kalman["steps"].sort_values(
        ["trial", "step_onset_abs", "step"], kind="stable"
    ).reset_index(drop=True)
    step_keys = pd.MultiIndex.from_frame(
        kalman_steps[["trial", "step", "step_onset_abs"]]
    )
    transition_keys = pd.MultiIndex.from_frame(
        kalman_reference[["trial", "step", "step_onset_abs"]]
    )
    transition_position = step_keys.get_indexer(transition_keys)
    if np.any(transition_position < 0):
        raise RuntimeError("Kalman transitions do not map to belief steps")
    direction_sign = np.where(
        kalman_reference["switch_direction"].astype(str).eq(
            "TLeft_to_TRight"
        ), -1.0, 1.0,
    )
    alignment = _build_latency_value_alignment(
        kalman_steps, latency_spread_ms
    )
    advantages, value_deltas = {}, {}

    def pair_key(pair):
        return tuple(float(np.round(value, 9)) for value in pair)

    def ensure_candidate(pair):
        pair = pair_key(pair)
        if pair in advantages:
            return pair
        if pair == pair_key(initial_pair):
            result = initial_kalman
        else:
            result = build_positive_event_kalman_belief(
                session_data["ex"], session_data["steps"],
                session_data["events"], grid_shape=grid_shape,
                prior_mean_px=prior_mean_px, prior_sd_deg=prior_sd_deg,
                internal_observation_sd_deg=pair[0],
                process_sd_deg_sqrt_sec=pair[1],
                eligibility_time_constant_sec=eligibility_time_constant_sec,
                refractory_period_sec=refractory_period_sec,
                store_belief_diagnostics=False, value_only=True,
                prepared=prepared,
                reward_model=reward_model,
            )
        delta = result["steps"][
            "belief_value_delta_left_minus_right"
        ].to_numpy(dtype=float)
        if len(delta) != len(step_keys):
            raise RuntimeError("Kalman candidate changed the number of steps")
        value_deltas[pair] = delta
        aligned = _apply_latency_value_alignment(delta, alignment)
        advantages[pair] = direction_sign*aligned[transition_position]
        return pair

    ensure_candidate(initial_pair)
    outcome = kalman_reference["soft_switch_probability"].to_numpy(float)
    weights = kalman_reference["transition_weight"].to_numpy(float)
    duration = kalman_reference["transition_duration_sec"].to_numpy(float)
    uncertainty = kalman_reference["sensory_sd_other_deg"].to_numpy(float)
    controls = kalman_reference.loc[:, SWITCH_CONTROL_COLUMNS].to_numpy(float)
    no_learning_advantage = no_learning[
        "value_advantage_other_minus_current"
    ].to_numpy(float)
    ideal_parameters = rw_comparison["models"]["ideal_observer"][
        "fold_parameters"
    ].set_index("fold")
    fold_vector = ideal["cv_fold"].to_numpy(dtype=int)
    fold_numbers = sorted(int(value) for value in np.unique(fold_vector) if value > 0)
    if not fold_numbers:
        raise ValueError("rw_comparison has no held-out fold assignments")

    output_kalman = kalman_reference.copy()
    output_no_learning = no_learning.copy()
    for table in (output_kalman, output_no_learning):
        table["cv_fold"] = fold_vector
        table["cv_probability_cost_sensory"] = np.nan
    output_kalman["value_advantage_other_minus_current"] = np.nan
    parameter_rows, profile_rows = [], []

    def fit_advantage(
        advantage, train, control_z, uncertainty_ratio, fold_parameter,
        initial_theta=None,
    ):
        if value_scaling == "none":
            mean, sd = 0.0, 1.0
        elif value_scaling == "optimal_learner":
            mean = float(fold_parameter["advantage_mean"])
            sd = float(fold_parameter["advantage_sd"])
        else:
            mean = float(np.average(advantage[train], weights=weights[train]))
            sd = float(np.sqrt(np.average(
                (advantage[train]-mean)**2, weights=weights[train]
            )))
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        advantage_z = (advantage-mean)/sd
        fitted_cost_bounds = (
            (float(fold_parameter["switch_cost_z"]),)*2
            if cost_from_optimal else numeric_cost_bounds
        )
        fitted_gamma_bounds = (
            (float(fold_parameter["sensory_gamma"]),)*2
            if gamma_from_optimal else numeric_gamma_bounds
        )
        theta = _fit_switch_extension(
            "cost_sensory", advantage_z[train], uncertainty_ratio[train],
            outcome[train], weights[train], duration[train],
            threshold_smoothness, fitted_cost_bounds, fitted_gamma_bounds,
            l2, maxiter, controls_z=control_z[train],
            control_bounds=control_bounds, initial_theta=initial_theta,
        )
        rate = _switch_extension_rate(
            "cost_sensory", theta, advantage_z,
            uncertainty_ratio, threshold_smoothness, control_z,
        )
        probability = np.clip(
            -np.expm1(-rate*duration), 1e-9, 1-1e-9
        )
        train_nll = float(-np.sum(weights[train]*(
            outcome[train]*np.log(probability[train])
            +(1-outcome[train])*np.log(1-probability[train])
        ))/np.sum(weights[train]))
        return theta, mean, sd, probability, train_nll

    def fit_one_fold(fold):
        fold_parameter_rows, fold_profile_rows = [], []
        test = fold_vector == fold
        train = ~test
        optimal = ideal_parameters.loc[fold]
        control_mean = np.asarray([
            optimal[f"{column}_mean"] for column in SWITCH_CONTROL_COLUMNS
        ], dtype=float)
        control_sd = np.asarray([
            optimal[f"{column}_sd"] for column in SWITCH_CONTROL_COLUMNS
        ], dtype=float)
        control_z = (controls-control_mean)/control_sd
        uncertainty_reference = float(optimal["sensory_sd_reference_deg"])
        uncertainty_ratio = uncertainty/uncertainty_reference
        candidate_fits = {}
        theta_cache = {}

        def evaluate(pair):
            pair = ensure_candidate(pair)
            if pair in candidate_fits:
                return candidate_fits[pair]
            initial_theta = None
            if theta_cache:
                nearest = min(theta_cache, key=lambda known:
                    (np.log(known[0])-np.log(pair[0]))**2
                    +(np.log(known[1])-np.log(pair[1]))**2)
                initial_theta = theta_cache[nearest]
            fitted = fit_advantage(
                advantages[pair], train, control_z, uncertainty_ratio,
                optimal, initial_theta,
            )
            candidate_fits[pair] = fitted
            theta_cache[pair] = fitted[0]
            fold_profile_rows.append({
                "fold": fold,
                "kalman_internal_observation_sd_deg": pair[0],
                "kalman_process_sd_deg_sqrt_sec": pair[1],
                "training_nll": fitted[-1],
            })
            return fitted

        log_start = np.log(np.asarray(initial_pair))
        log_bounds = tuple(
            (np.log(bounds[0]), np.log(bounds[1]))
            for bounds in (internal_sd_bounds, process_bounds)
        )

        def objective(log_pair):
            return evaluate(np.exp(np.asarray(log_pair, dtype=float)))[-1]

        objective(log_start)
        optimizer = _optimize_profile_learning_rates(
            objective, log_start, log_bounds, method=parameter_optimizer,
            maxiter=parameter_optimizer_maxiter,
            block_cycles=parameter_block_cycles,
            block_xatol=parameter_block_xatol,
            block_tol=parameter_block_tol,
        )
        selected_pair = ensure_candidate(np.exp(optimizer.x))
        kalman_fit = evaluate(selected_pair)
        no_learning_fit = fit_advantage(
            no_learning_advantage, train, control_z, uncertainty_ratio,
            optimal,
        )
        heldout_predictions = {}
        for model_name, pair, advantage, fitted in (
            ("positive_event_kalman", selected_pair, advantages[selected_pair],
             kalman_fit),
            ("no_learning", (np.nan, np.nan), no_learning_advantage,
             no_learning_fit),
        ):
            theta, mean, sd, probability, training_nll = fitted
            heldout_predictions[model_name] = {
                "probability": probability[test],
                "advantage": (
                    advantage[test]
                    if model_name == "positive_event_kalman" else None
                ),
            }
            row = {
                "model": model_name, "variant": "cost_sensory", "fold": fold,
                "kalman_internal_observation_sd_deg": pair[0],
                "kalman_process_sd_deg_sqrt_sec": pair[1],
                "training_nll": training_nll,
                "kalman_optimizer_method": (
                    parameter_optimizer if model_name == "positive_event_kalman"
                    else np.nan
                ),
                "kalman_optimizer_success": (
                    bool(optimizer.success) if model_name == "positive_event_kalman"
                    else np.nan
                ),
                "kalman_optimizer_n_evaluations": (
                    len(candidate_fits) if model_name == "positive_event_kalman"
                    else 0
                ),
                "advantage_mean": mean, "advantage_sd": sd,
                "value_scaling": value_scaling,
                "sensory_sd_reference_deg": uncertainty_reference,
                "baseline_rate_per_s": float(np.exp(theta[0])),
                "linear_beta": float(theta[1]),
                "beta_switch_value": float(theta[1]),
                "guided_rate_scale": float(np.exp(theta[1])),
                "switch_cost_z": float(theta[2]),
                "sensory_gamma": float(theta[3]),
                "cost_parameter_source": (
                    "optimal_learner" if cost_from_optimal else "fitted"
                ),
                "gamma_parameter_source": (
                    "optimal_learner" if gamma_from_optimal else "fitted"
                ),
                "optimal_learner_switch_cost_z": float(optimal["switch_cost_z"]),
                "optimal_learner_sensory_gamma": float(optimal["sensory_gamma"]),
            }
            # Preserve the exact names consumed by recursive rollout.
            row.update({
                "beta_gaze_error_z": float(theta[4]),
                "beta_gaze_to_other_z": float(theta[5]),
                "beta_target_separation_z": float(theta[6]),
                "beta_target_ambiguity_z": float(theta[7]),
                "beta_trial_time_z": float(theta[8]),
            })
            for column, value in zip(SWITCH_CONTROL_COLUMNS, control_mean):
                row[f"{column}_mean"] = float(value)
            for column, value in zip(SWITCH_CONTROL_COLUMNS, control_sd):
                row[f"{column}_sd"] = float(value)
            fold_parameter_rows.append(row)
        return {
            "fold": fold,
            "test_indices": np.flatnonzero(test),
            "predictions": heldout_predictions,
            "parameter_rows": fold_parameter_rows,
            "profile_rows": fold_profile_rows,
        }

    print(
        f"Fitting Kalman folds with n_jobs={n_jobs}: 0/{len(fold_numbers)}",
        flush=True,
    )
    if n_jobs == 1:
        fitted_folds = []
        for finished, fold in enumerate(fold_numbers, start=1):
            fitted_folds.append(fit_one_fold(fold))
            print(
                f"Kalman folds finished: {finished}/{len(fold_numbers)}",
                flush=True,
            )
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError(
                "Parallel Kalman folds require joblib; install it in this kernel."
            ) from exc
        fitted_folds = Parallel(
            n_jobs=n_jobs, prefer="processes", verbose=5,
        )(delayed(fit_one_fold)(fold) for fold in fold_numbers)
        print(
            f"Kalman folds finished: {len(fitted_folds)}/{len(fold_numbers)}",
            flush=True,
        )

    for fitted_fold in fitted_folds:
        indices = fitted_fold["test_indices"]
        kalman_prediction = fitted_fold["predictions"][
            "positive_event_kalman"
        ]
        no_learning_prediction = fitted_fold["predictions"]["no_learning"]
        output_kalman.loc[
            indices, "cv_probability_cost_sensory"
        ] = kalman_prediction["probability"]
        output_kalman.loc[
            indices, "value_advantage_other_minus_current"
        ] = kalman_prediction["advantage"]
        output_no_learning.loc[
            indices, "cv_probability_cost_sensory"
        ] = no_learning_prediction["probability"]
        parameter_rows.extend(fitted_fold["parameter_rows"])
        profile_rows.extend(fitted_fold["profile_rows"])

    new_parameters = pd.DataFrame(parameter_rows)
    controls_probability = np.asarray(
        rw_comparison["ceiling_diagnostics"]["controls_probability"], dtype=float
    )
    oracle_probability = np.asarray(
        rw_comparison["ceiling_diagnostics"]["oracle_probability"], dtype=float
    )
    controls_valid = np.isfinite(controls_probability)
    controls_nll = float(-np.sum(weights[controls_valid]*(
        outcome[controls_valid]*np.log(controls_probability[controls_valid])
        +(1-outcome[controls_valid])*np.log(1-controls_probability[controls_valid])
    ))/np.sum(weights[controls_valid]))
    controls_brier = float(np.average(
        (controls_probability[controls_valid]-outcome[controls_valid])**2,
        weights=weights[controls_valid],
    ))
    oracle_nll = float(-np.sum(weights*(
        outcome*np.log(oracle_probability)
        +(1-outcome)*np.log(1-oracle_probability)
    ))/np.sum(weights))
    reducible_nll = controls_nll-oracle_nll
    new_metric_rows = []
    for model_name, table in (
        ("no_learning", output_no_learning),
        ("positive_event_kalman", output_kalman),
    ):
        probability = table["cv_probability_cost_sensory"].to_numpy(float)
        valid = np.isfinite(probability)
        nll = float(-np.sum(weights[valid]*(
            outcome[valid]*np.log(probability[valid])
            +(1-outcome[valid])*np.log(1-probability[valid])
        ))/np.sum(weights[valid]))
        brier = float(np.average(
            (probability[valid]-outcome[valid])**2, weights=weights[valid]
        ))
        hard = table["hard_transition_available"].to_numpy(bool)&valid
        ap, auc, n_switch, n_stay = _hard_transition_metrics(
            table.loc[hard, "hard_switch"], probability[hard]
        )
        new_metric_rows.append({
            "model": model_name, "variant": "cost_sensory",
            "cv_nll": nll, "cv_brier": brier,
            "trial_switch_count_r2": _table_trial_switch_count_r2(
                table, "cv_probability_cost_sensory"
            ),
            "hard_switch_average_precision": ap,
            "hard_switch_roc_auc": auc,
            "n_hard_switch": n_switch, "n_hard_stay": n_stay,
            "controls_only_cv_nll": controls_nll,
            "posterior_oracle_nll": oracle_nll,
            "nll_gap_to_oracle": nll-oracle_nll,
            "fraction_reducible_nll_captured": (
                (controls_nll-nll)/reducible_nll
                if reducible_nll > 0 else np.nan
            ),
            "controls_only_cv_brier": controls_brier,
            "posterior_oracle_brier": 0.0,
            "brier_skill_vs_controls": (
                1-brier/controls_brier if controls_brier > 0 else np.nan
            ),
        })
    metrics = pd.concat([
        pd.DataFrame(new_metric_rows), rw_comparison["metrics"],
    ], ignore_index=True)
    metrics = metrics.drop_duplicates(["model", "variant"], keep="first")
    kalman_rows = new_parameters.loc[
        new_parameters["model"].eq("positive_event_kalman")
    ]
    representative_internal_sd = float(np.exp(np.median(np.log(
        kalman_rows["kalman_internal_observation_sd_deg"].to_numpy(float)
    ))))
    representative_process = float(np.exp(np.median(np.log(
        kalman_rows["kalman_process_sd_deg_sqrt_sec"].to_numpy(float)
    ))))
    representative_kalman = build_positive_event_kalman_belief(
        session_data["ex"], session_data["steps"], session_data["events"],
        grid_shape=grid_shape, prior_mean_px=prior_mean_px,
        prior_sd_deg=prior_sd_deg,
        internal_observation_sd_deg=representative_internal_sd,
        process_sd_deg_sqrt_sec=representative_process,
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec, prepared=prepared,
        reward_model=reward_model,
    )
    trial_to_fold = {
        int(trial): int(fold)
        for trial, fold in ideal.groupby("trial")["cv_fold"].first().items()
    }
    model_outputs = dict(rw_comparison["models"])
    model_outputs["no_learning"] = {
        "transitions": output_no_learning,
        "fold_parameters": new_parameters.loc[
            new_parameters["model"].eq("no_learning")
        ].reset_index(drop=True),
    }
    model_outputs["positive_event_kalman"] = {
        "transitions": output_kalman,
        "fold_parameters": kalman_rows.reset_index(drop=True),
    }
    model_outputs["no_learning"]["rollout"] = _cost_sensory_recursive_rollout(
        models["no_learning"], model_outputs["no_learning"]["fold_parameters"],
        trial_to_fold, min_tracking_probability=min_tracking_probability,
        latency_spread_ms=latency_spread_ms,
        threshold_smoothness=threshold_smoothness,
    )
    model_outputs["positive_event_kalman"]["rollout"] = (
        _cost_sensory_recursive_rollout(
            representative_kalman,
            model_outputs["positive_event_kalman"]["fold_parameters"],
            trial_to_fold, min_tracking_probability=min_tracking_probability,
            latency_spread_ms=latency_spread_ms,
            threshold_smoothness=threshold_smoothness,
        )
    )
    representative_models = dict(rw_comparison["representative_models"])
    representative_models["no_learning"] = models["no_learning"]
    representative_models["positive_event_kalman"] = representative_kalman
    config = dict(rw_config)
    config.update({
        "variants": ("cost_sensory",),
        "kalman_internal_observation_sd_deg_bounds": internal_sd_bounds,
        "kalman_process_sd_deg_sqrt_sec_bounds": process_bounds,
        "kalman_parameter_optimizer": parameter_optimizer,
        "kalman_n_jobs": n_jobs,
        "kalman_representative_internal_observation_sd_deg": representative_internal_sd,
        "kalman_representative_process_sd_deg_sqrt_sec": representative_process,
        "kalman_eligibility_time_constant_sec": float(
            eligibility_time_constant_sec
        ),
        "kalman_refractory_period_sec": float(refractory_period_sec),
        "reward_model": reward_model,
    })
    print("Positive-event Kalman comparison")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    return {
        "models": model_outputs, "metrics": metrics,
        "fold_parameters": pd.concat([
            rw_comparison["fold_parameters"], new_parameters,
        ], ignore_index=True, sort=False),
        "kalman_profile": pd.DataFrame(profile_rows),
        "representative_models": representative_models,
        "ceiling_diagnostics": rw_comparison["ceiling_diagnostics"],
        "config": config,
    }


def fit_model_free_learning_comparison(
    session_data, models, task_informed_comparison, *,
    rw_kwargs=None, kalman_kwargs=None,
):
    """Fit model-free RW/Kalman learners and append them to a comparison.

    The model-free learners retain the same causal SM3 state and sensory
    evidence, CV folds, hazard model, and optimizers.  They differ only in
    excluding the programmed physical reward-field width from event evidence
    and target-value readout.
    """
    rw_kwargs = dict(rw_kwargs or {})
    kalman_kwargs = dict(kalman_kwargs or {})
    reference = models["no_learning"]["parameters"]
    informed_rw = models["rescorla_wagner"]["parameters"]
    initial_reward_probability = rw_kwargs.get(
        "initial_reward_probability",
        informed_rw["initial_reward_probability"],
    )
    initial_rw = build_rescorla_wagner_belief(
        session_data["ex"], session_data["steps"], session_data["events"],
        grid_shape=rw_kwargs.get("grid_shape", reference["grid_shape"]),
        prior_mean_px=reference["prior_mean_px"],
        prior_sd_deg=reference["prior_sd_deg"],
        learning_rate=rw_kwargs.get("initial_positive_learning_rate", .4),
        negative_learning_rate=rw_kwargs.get(
            "initial_negative_learning_rate", .2
        ),
        eligibility_time_constant_sec=rw_kwargs.get(
            "eligibility_time_constant_sec", .9
        ),
        refractory_period_sec=rw_kwargs.get("refractory_period_sec", .25),
        initial_reward_probability=initial_reward_probability,
        reward_model="model-free",
    )
    model_free_inputs = dict(models)
    model_free_inputs["rescorla_wagner"] = initial_rw
    rw_kwargs["reward_model"] = "model-free"
    model_free_rw = fit_rw_learning_rate_comparison(
        session_data, model_free_inputs, **rw_kwargs
    )
    kalman_kwargs["reward_model"] = "model-free"
    model_free = fit_positive_event_kalman_comparison(
        session_data, model_free_inputs, model_free_rw, **kalman_kwargs
    )

    rename = {
        "rescorla_wagner": "rescorla_wagner_model_free",
        "positive_event_kalman": "positive_event_kalman_model_free",
    }
    combined = dict(task_informed_comparison)
    combined["models"] = dict(task_informed_comparison["models"])
    combined["representative_models"] = dict(
        task_informed_comparison["representative_models"]
    )
    for old, new in rename.items():
        combined["models"][new] = model_free["models"][old]
        combined["representative_models"][new] = (
            model_free["representative_models"][old]
        )
        combined["models"][new]["fold_parameters"] = combined["models"][
            new
        ]["fold_parameters"].assign(model=new)

    extra_metrics = model_free["metrics"].loc[
        model_free["metrics"]["model"].isin(rename)
    ].copy()
    extra_metrics["model"] = extra_metrics["model"].replace(rename)
    combined["metrics"] = pd.concat(
        [task_informed_comparison["metrics"], extra_metrics],
        ignore_index=True, sort=False,
    ).drop_duplicates(["model", "variant"], keep="last")
    extra_parameters = model_free["fold_parameters"].loc[
        model_free["fold_parameters"]["model"].isin(rename)
    ].copy()
    extra_parameters["model"] = extra_parameters["model"].replace(rename)
    combined["fold_parameters"] = pd.concat(
        [task_informed_comparison["fold_parameters"], extra_parameters],
        ignore_index=True, sort=False,
    )
    combined["model_free_alpha_profile"] = model_free_rw["alpha_profile"]
    combined["model_free_kalman_profile"] = model_free["kalman_profile"]
    combined["config"] = dict(task_informed_comparison["config"])
    combined["config"]["model_free_reward_model"] = "point-reward"
    print("Task-informed + model-free learning comparison")
    print(combined["metrics"].to_string(
        index=False, float_format=lambda value: f"{value:.5f}"
    ))
    return combined


def plot_kalman_learning_comparison(comparison):
    """Plot held-out fit and fold-specific Kalman and switch parameters."""
    order = [
        name for name in (
            "no_learning", "rescorla_wagner_model_free",
            "rescorla_wagner", "positive_event_kalman_model_free",
            "positive_event_kalman", "ideal_observer",
        ) if name in set(comparison["metrics"]["model"])
    ]
    labels = {
        "no_learning": "no learning", "positive_event_kalman": "Kalman",
        "rescorla_wagner": "RW", "ideal_observer": "ideal",
        "rescorla_wagner_model_free": "RW model-free",
        "positive_event_kalman_model_free": "Kalman model-free",
    }
    colors = {
        "no_learning": "#7f7f7f", "positive_event_kalman": "#CC79A7",
        "rescorla_wagner": "#009E73", "ideal_observer": "#0072B2",
        "rescorla_wagner_model_free": "#56B4A9",
        "positive_event_kalman_model_free": "#E69FC5",
    }
    metrics = comparison["metrics"].drop_duplicates("model").set_index("model")
    trial_r2 = pd.Series({
        name: _table_trial_switch_count_r2(
            comparison["models"][name]["transitions"],
            "cv_probability_cost_sensory",
        ) for name in order
    })
    figure, axes = plt.subplots(
        1, 5, figsize=(19.5, 4), constrained_layout=True
    )
    for axis, values, title in (
        (axes[0], metrics.loc[order, "cv_nll"].to_numpy(float),
         "held-out NLL (lower is better)"),
        (axes[1], trial_r2.loc[order].to_numpy(float),
         r"trial switch-count $R^2$ (higher is better)"),
    ):
        axis.bar(
            [labels[name] for name in order], values,
            color=[colors[name] for name in order], alpha=.85,
        )
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=.2)
    parameters = comparison["fold_parameters"]
    kalman = parameters.loc[
        parameters["model"].isin((
            "positive_event_kalman", "positive_event_kalman_model_free"
        ))
    ]
    for axis, column, title in (
        (axes[2], "kalman_internal_observation_sd_deg",
         "extra internal observation SD (deg)"),
        (axes[3], "kalman_process_sd_deg_sqrt_sec", "process SD (deg/√s)"),
        (axes[4], "beta_switch_value", "directional value coefficient"),
    ):
        groups = (
            ("positive_event_kalman", 0, "task-informed"),
            ("positive_event_kalman_model_free", 1, "model-free"),
        )
        shown = []
        for model_name, x_position, label in groups:
            values = kalman.loc[
                kalman["model"].eq(model_name), column
            ].to_numpy(float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            jitter = np.linspace(-.06, .06, len(values))
            axis.scatter(
                x_position+jitter, values, color=colors[model_name],
                s=42, alpha=.75,
            )
            axis.plot(
                [x_position-.18, x_position+.18],
                [np.median(values)]*2, color="black", lw=2,
            )
            shown.append((x_position, label))
        axis.set(
            xlim=(-.5, 1.5), xticks=[item[0] for item in shown],
            xticklabels=[item[1] for item in shown], title=title,
        )
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=.2)
    return figure, axes


def plot_rw_ideal_fit_comparison(comparison):
    """Plot held-out fit scores and fold-specific RW learning rates."""
    metrics = comparison["metrics"].set_index("model")
    order = ["rescorla_wagner", "ideal_observer"]
    labels = ["RW (fitted alpha)", "ideal observer"]
    colors = ["#009E73", "#1f77b4"]
    figure, axes = plt.subplots(
        1, 3, figsize=(12.5, 4.0), constrained_layout=True
    )
    trial_r2 = np.asarray([
        _table_trial_switch_count_r2(
            comparison["models"][name]["transitions"],
            "cv_probability_cost_sensory",
        ) for name in order
    ])
    for axis, values, title in (
        (axes[0], metrics.loc[order, "cv_nll"].to_numpy(dtype=float),
         "held-out NLL (lower is better)"),
        (axes[1], trial_r2,
         r"trial switch-count $R^2$ (higher is better)"),
    ):
        bars = axis.bar(labels, values, color=colors, alpha=.85)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x()+bar.get_width()/2, value,
                f"{value:.4f}", ha="center", va="bottom", fontsize=9,
            )
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=.2)
    rw_parameters = comparison["fold_parameters"].loc[
        comparison["fold_parameters"]["model"] == "rescorla_wagner"
    ]
    for x_position, (column, color) in enumerate((
        ("rw_positive_learning_rate", "#009E73"),
        ("rw_negative_learning_rate", "#cc79a7"),
    ), start=1):
        rates = rw_parameters[column].to_numpy(dtype=float)
        jitter = np.linspace(-.06, .06, len(rates)) if len(rates) > 1 else 0
        axes[2].scatter(
            x_position+jitter, rates, color=color, alpha=.6, s=34
        )
        center = (
            float(np.exp(np.mean(np.log(rates))))
            if np.all(rates > 0) else float(np.mean(rates))
        )
        lower_error = max(0.0, center-float(np.min(rates)))
        upper_error = max(0.0, float(np.max(rates))-center)
        axes[2].errorbar(
            x_position, center,
            yerr=[[lower_error], [upper_error]],
            fmt="o", color=color, capsize=4, lw=1.4,
        )
    axes[2].set(
        xticks=[1, 2], xticklabels=["positive", "negative"],
        ylabel="learning rate", title="training-selected alphas by fold",
    )
    if np.all(rw_parameters[
        ["rw_positive_learning_rate", "rw_negative_learning_rate"]
    ].to_numpy(dtype=float) > 0):
        axes[2].set_yscale("log")
    axes[2].grid(axis="y", alpha=.2)
    return figure, axes


def plot_rw_learning_rate_profile(comparison):
    """Plot held-out fit across positive/negative RW learning-rate pairs."""
    profile = comparison["alpha_profile"].copy()
    required = {
        "positive_learning_rate", "negative_learning_rate", "fold",
        "heldout_nll", "heldout_trial_switch_count_r2",
    }
    missing = sorted(required.difference(profile.columns))
    if missing:
        raise ValueError(
            "The RW comparison predates the held-out alpha profile; rerun its "
            "fit cell. Missing: " + ", ".join(missing)
        )
    summary = profile.groupby([
        "positive_learning_rate", "negative_learning_rate"
    ], sort=True).agg(
        n_folds=("fold", "nunique"),
        heldout_nll_mean=("heldout_nll", "mean"),
        heldout_nll_sd=("heldout_nll", "std"),
        heldout_trial_r2_mean=("heldout_trial_switch_count_r2", "mean"),
        heldout_trial_r2_sd=("heldout_trial_switch_count_r2", "std"),
    ).reset_index()
    figure, axes = plt.subplots(
        2, 2, figsize=(11.5, 8.0), constrained_layout=True
    )
    specifications = (
        ("heldout_nll", "heldout_nll_mean", "heldout_nll_sd",
         "held-out NLL", False),
        (
            "heldout_trial_switch_count_r2", "heldout_trial_r2_mean",
            "heldout_trial_r2_sd", r"held-out trial switch-count $R^2$", True,
        ),
    )
    def draw(axis, specification, *, x_column, line_column, line_symbol):
        raw, mean, sd, ylabel, higher_is_better = specification
        line_values = np.sort(profile[line_column].unique())
        colors = plt.cm.viridis(np.linspace(.12, .88, len(line_values)))
        for color, line_value in zip(colors, line_values):
            current_summary = summary.loc[np.isclose(
                summary[line_column], line_value
            )].sort_values(x_column)
            current_raw = profile.loc[np.isclose(
                profile[line_column], line_value
            )]
            axis.scatter(
                current_raw[x_column], current_raw[raw],
                color=color, alpha=.16, s=13, linewidths=0,
            )
            axis.errorbar(
                current_summary[x_column], current_summary[mean],
                yerr=current_summary[sd].fillna(0), color=color,
                marker="o", lw=1.8, ms=4, capsize=2,
                label=fr"${line_symbol}={line_value:g}$",
            )
        summary_values = summary[mean].to_numpy(dtype=float)
        best = int(
            np.nanargmax(summary_values) if higher_is_better
            else np.nanargmin(summary_values)
        )
        axis.scatter(
            [summary.loc[best, x_column]], [summary.loc[best, mean]],
            marker="*", s=150, color="#d55e00", edgecolor="white",
            linewidth=.7, zorder=4, label="best mean held-out fit",
        )
        axis.set_xscale("log")
        x_label = (
            r"positive RW learning rate $\alpha_+$"
            if x_column == "positive_learning_rate"
            else r"negative RW learning rate $\alpha_-$"
        )
        axis.set(
            xlabel=x_label, ylabel=ylabel,
            title=ylabel + (
                " (higher is better)" if higher_is_better
                else " (lower is better)"
            ),
        )
        axis.grid(alpha=.2)

    for column, specification in enumerate(specifications):
        draw(
            axes[0, column], specification,
            x_column="positive_learning_rate",
            line_column="negative_learning_rate", line_symbol=r"\alpha_-",
        )
        draw(
            axes[1, column], specification,
            x_column="negative_learning_rate",
            line_column="positive_learning_rate", line_symbol=r"\alpha_+",
        )
    axes[0, -1].legend(frameon=False, fontsize=8, title="fixed negative rate")
    axes[1, -1].legend(frameon=False, fontsize=8, title="fixed positive rate")
    figure.suptitle(
        "RW held-out fit across positive and negative learning rates\n"
        "fold points; mean +/- fold SD",
        fontsize=12,
    )
    return figure, axes, summary


def plot_rw_profile_optimization(comparison):
    """Visualize continuous fold-wise RW profile-likelihood optimization."""
    trace = comparison.get("alpha_optimization_trace", pd.DataFrame()).copy()
    if trace.empty:
        raise ValueError(
            "No continuous alpha-optimization trace is available. Rerun "
            "fit_rw_learning_rate_comparison with optimize_learning_rates=True."
        )
    parameters = comparison["fold_parameters"]
    parameters = parameters.loc[
        parameters["model"] == "rescorla_wagner"
    ].sort_values("fold")
    figure, axes = plt.subplots(
        1, 3, figsize=(14.0, 4.2), constrained_layout=True
    )
    config = comparison.get("config", {})
    positive_bounds = tuple(config.get(
        "positive_learning_rate_bounds", (0.0, 1.0)
    ))
    negative_bounds = tuple(config.get(
        "negative_learning_rate_bounds", (0.0, 1.0)
    ))
    colors = plt.cm.tab10(np.linspace(0, .9, trace["fold"].nunique()))
    line_styles = ("-", "--", "-.", ":")
    for fold_index, (color, (fold, current)) in enumerate(zip(
        colors, trace.groupby("fold", sort=True)
    )):
        current = current.sort_values("evaluation")
        axes[0].plot(
            current["positive_learning_rate"],
            current["negative_learning_rate"],
            marker="o", linestyle=line_styles[fold_index % len(line_styles)],
            color=color, alpha=.65, ms=3, lw=1,
            label=f"fold {int(fold)}",
        )
        selected = current.loc[current["selected"]]
        axes[0].scatter(
            selected["positive_learning_rate"],
            selected["negative_learning_rate"],
            marker="*", s=120, color=color, edgecolor="black", zorder=4,
        )
        best_so_far = np.minimum.accumulate(
            current["training_nll"].to_numpy(dtype=float)
        )
        axes[1].plot(
            current["evaluation"], best_so_far,
            color=color, lw=1.7, label=f"fold {int(fold)}",
        )
    axes[0].set(
        xlabel=r"positive learning rate $\alpha_+$",
        ylabel=r"negative learning rate $\alpha_-$",
        title="Profile-likelihood query path",
        xlim=positive_bounds,
        ylim=negative_bounds,
    )
    axes[1].set(
        xlabel="profile evaluations",
        ylabel="best training NLL so far",
        title="Within-fold optimizer convergence",
    )
    axes[0].legend(frameon=False, fontsize=8)
    for x_position, (column, color) in enumerate((
        ("rw_positive_learning_rate", "#009E73"),
        ("rw_negative_learning_rate", "#CC79A7"),
    ), start=1):
        values = parameters[column].to_numpy(dtype=float)
        jitter = np.linspace(-.06, .06, len(values)) if len(values) > 1 else 0
        axes[2].scatter(
            x_position+jitter, values, color=color, alpha=.7, s=38,
        )
        center = (
            float(np.exp(np.mean(np.log(values))))
            if np.all(values > 0) else float(np.mean(values))
        )
        axes[2].scatter(
            x_position, center, marker="D", color=color,
            edgecolor="black", s=58, zorder=4,
        )
    axes[2].set(
        xticks=[1, 2], xticklabels=[r"$\alpha_+$", r"$\alpha_-$"],
        ylabel="fitted learning rate",
        title="Profiled estimates across folds",
        ylim=(0.0, 1.0),
    )
    for axis in axes:
        axis.grid(alpha=.2)
    figure.suptitle(
        "Continuous RW learning-rate estimation from switch behavior",
        fontsize=12,
    )
    return figure, axes


def plot_rw_heldout_nll_by_alpha(comparison):
    """Plot held-out NLL at alpha pairs queried by each training-fold fit."""
    trace = comparison.get("alpha_optimization_trace", pd.DataFrame()).copy()
    required = {
        "fold", "positive_learning_rate", "negative_learning_rate",
        "heldout_nll", "selected",
    }
    missing = sorted(required.difference(trace.columns))
    if missing:
        raise ValueError(
            "Rerun the RW fitting cell to record held-out alpha diagnostics. "
            "Missing: " + ", ".join(missing)
        )
    config = comparison.get("config", {})
    specifications = (
        (
            "positive_learning_rate", "positive",
            r"positive learning rate $\alpha_+$",
            tuple(config.get("positive_learning_rate_bounds", (0.0, 1.0))),
        ),
        (
            "negative_learning_rate", "negative",
            r"negative learning rate $\alpha_-$",
            tuple(config.get("negative_learning_rate_bounds", (0.0, 1.0))),
        ),
    )
    folds = sorted(trace["fold"].unique())
    colors = plt.cm.tab10(np.linspace(0, .9, len(folds)))
    figure, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.3), constrained_layout=True,
        sharey=True,
    )
    is_block = config.get("alpha_optimizer") == "block-coordinate"
    for axis, (x_column, coordinate, xlabel, bounds) in zip(
        axes, specifications
    ):
        for color, fold in zip(colors, folds):
            fold_rows = trace.loc[trace["fold"] == fold].copy()
            if is_block and "block_coordinate" in fold_rows:
                plotted = fold_rows.loc[
                    fold_rows["block_coordinate"] == coordinate
                ]
                groups = plotted.groupby("block_cycle", sort=True)
            else:
                groups = [(0, fold_rows)]
            labelled = False
            for _, segment in groups:
                if segment.empty:
                    continue
                segment = segment.sort_values(x_column)
                axis.plot(
                    segment[x_column], segment["heldout_nll"],
                    marker="o", ms=3, lw=1.2, alpha=.7, color=color,
                    label=f"fold {int(fold)}" if not labelled else None,
                )
                labelled = True
            selected = fold_rows.loc[fold_rows["selected"]]
            axis.scatter(
                selected[x_column], selected["heldout_nll"],
                marker="*", s=115, color=color, edgecolor="black",
                linewidth=.6, zorder=4,
            )
        axis.set(
            xlabel=xlabel, xlim=bounds,
            title="Held-out NLL vs " + (
                r"$\alpha_+$" if coordinate == "positive" else r"$\alpha_-$"
            ),
        )
        axis.grid(alpha=.2)
    axes[0].set_ylabel("held-out NLL (lower is better)")
    axes[1].legend(frameon=False, fontsize=8, title="outer fold")
    figure.suptitle(
        "Held-out performance at training-optimizer queries\n"
        "other learning rate is fixed only within each block segment",
        fontsize=11,
    )
    return figure, axes


def plot_rw_ideal_belief_time(comparison):
    """Compare representative learner beliefs across trials."""
    models = comparison["representative_models"]
    colors = {
        "no_learning": "#7f7f7f",
        "positive_event_kalman": "#CC79A7",
        "rescorla_wagner": "#009E73",
        "ideal_observer": "#1f77b4",
    }
    labels = {
        "no_learning": "no learning",
        "positive_event_kalman": "positive-event Kalman",
        "rescorla_wagner": "RW (representative fitted alphas)",
        "ideal_observer": "ideal observer",
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.2), constrained_layout=True
    )
    for name, result in models.items():
        snapshots = _map_snapshot_table(result)
        snapshots = snapshots.loc[
            snapshots["phase"] == "trial_end"
        ].sort_values("trial")
        trial = snapshots["trial"].to_numpy(dtype=float)
        px_per_degree = _px_per_degree(result)
        uncertainty = np.sqrt(
            snapshots["belief_sd_x_px"].to_numpy(float)**2
            + snapshots["belief_sd_y_px"].to_numpy(float)**2
        ) / px_per_degree
        axes[0].plot(
            trial, snapshots["belief_map_error_deg"],
            color=colors.get(name), lw=2,
            label=labels.get(name, name.replace("_", " ")),
        )
        axes[1].plot(
            trial, uncertainty, color=colors.get(name), lw=2,
            label=labels.get(name, name.replace("_", " ")),
        )
    axes[0].set(
        xlabel="trial", ylabel="MAP center error (deg)",
        title="reward-center belief error",
    )
    axes[1].set(
        xlabel="trial", ylabel="radial posterior SD (deg)",
        title="reward-center belief uncertainty",
    )
    for axis in axes:
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    return figure, axes


def plot_rw_ideal_gaze_distance(
    comparison, *, smooth_trials=5, show_raw=True,
):
    """Plot RW/ideal held-out target-distance rollouts against measured gaze."""
    required = {"rescorla_wagner", "ideal_observer"}
    missing = sorted(required.difference(comparison.get("models", {})))
    if missing:
        raise ValueError("Missing comparison models: " + ", ".join(missing))
    if any(
        "rollout" not in comparison["models"][name] for name in required
    ):
        raise ValueError(
            "The comparison predates recursive distance rollouts; rerun its fit cell"
        )
    figure, axis, trial_table, metrics = plot_value_switch_rollout_distance(
        comparison,
        comparison["representative_models"],
        smooth_trials=smooth_trials,
        show_raw=show_raw,
        lines={
            "measured_gaze", "rescorla_wagner", "ideal_observer",
            "random_target", "perfect_nearest",
        },
    )
    axis.set_title(
        "Held-out cost-sensory target-selection predictions\n"
        "RW versus ideal observer"
    )
    return figure, axis, trial_table, metrics


def plot_rw_ideal_explanatory_ceiling(comparison, *, n_bins=10):
    """Compare held-out fit with controls and a soft-posterior oracle ceiling."""
    diagnostics = comparison.get("ceiling_diagnostics")
    if diagnostics is None:
        raise ValueError(
            "The comparison predates ceiling diagnostics; rerun its fit cell"
        )
    outcome = np.asarray(diagnostics["outcome"], dtype=float)
    weights = np.asarray(diagnostics["weights"], dtype=float)
    duration = np.asarray(diagnostics["duration"], dtype=float)
    trial = comparison["models"]["rescorla_wagner"]["transitions"][
        "trial"
    ].to_numpy()
    predictions = {
        "controls only": np.asarray(
            diagnostics["controls_probability"], dtype=float
        ),
        "RW": comparison["models"]["rescorla_wagner"]["transitions"][
            "cv_probability_cost_sensory"
        ].to_numpy(dtype=float),
        "ideal observer": comparison["models"]["ideal_observer"][
            "transitions"
        ]["cv_probability_cost_sensory"].to_numpy(dtype=float),
        "posterior oracle": np.asarray(
            diagnostics["oracle_probability"], dtype=float
        ),
    }
    controls = predictions["controls only"]

    def score(probability):
        valid = (
            np.isfinite(probability) & np.isfinite(outcome)
            & np.isfinite(weights) & (weights > 0)
        )
        probability = np.clip(probability[valid], 1e-9, 1-1e-9)
        selected_outcome = outcome[valid]
        selected_weights = weights[valid]
        nll = float(-np.sum(selected_weights * (
            selected_outcome*np.log(probability)
            + (1-selected_outcome)*np.log(1-probability)
        )) / np.sum(selected_weights))
        brier = float(np.average(
            (probability-selected_outcome)**2, weights=selected_weights
        ))
        return nll, brier

    controls_nll, controls_brier = score(controls)
    oracle_nll, oracle_brier = score(predictions["posterior oracle"])
    reducible_nll = controls_nll-oracle_nll
    rows = []
    calibration_rows = []
    for name, probability in predictions.items():
        nll, brier = score(probability)
        valid = (
            np.isfinite(probability) & np.isfinite(outcome)
            & np.isfinite(weights) & (weights > 0)
            & np.isfinite(duration) & (duration > 0)
        )
        frame = pd.DataFrame({
            "prediction": probability[valid],
            "outcome": outcome[valid],
            "weight": weights[valid],
            "duration": duration[valid],
        })
        bin_count = min(int(n_bins), len(frame))
        frame["bin"] = pd.qcut(
            frame["prediction"].rank(method="first"),
            q=bin_count, labels=False,
        ).astype(int)
        model_calibration = []
        for bin_number, current in frame.groupby("bin", sort=True):
            exposure = float(np.sum(current["weight"]*current["duration"]))
            predicted_rate = float(np.sum(
                current["weight"]*current["prediction"]
            )/exposure)
            observed_rate = float(np.sum(
                current["weight"]*current["outcome"]
            )/exposure)
            record = {
                "prediction": name,
                "bin": int(bin_number)+1,
                "predicted_switch_rate_per_s": predicted_rate,
                "observed_switch_rate_per_s": observed_rate,
                "exposure_sec": exposure,
            }
            calibration_rows.append(record)
            model_calibration.append(record)
        calibration_frame = pd.DataFrame(model_calibration)
        calibration_weight = calibration_frame["exposure_sec"].to_numpy(float)
        observed_rate = calibration_frame[
            "observed_switch_rate_per_s"
        ].to_numpy(float)
        predicted_rate = calibration_frame[
            "predicted_switch_rate_per_s"
        ].to_numpy(float)
        observed_mean = float(np.average(
            observed_rate, weights=calibration_weight
        ))
        denominator = float(np.sum(
            calibration_weight*(observed_rate-observed_mean)**2
        ))
        calibration_r2 = (
            1.0-float(np.sum(
                calibration_weight*(predicted_rate-observed_rate)**2
            ))/denominator if denominator > 0 else np.nan
        )
        rows.append({
            "prediction": name,
            "cv_nll": nll,
            "nll_gap_to_oracle": nll-oracle_nll,
            "fraction_reducible_nll_captured": (
                (controls_nll-nll)/reducible_nll
                if reducible_nll > 0 else np.nan
            ),
            "cv_brier": brier,
            "brier_skill_vs_controls": (
                1.0-brier/controls_brier if controls_brier > 0 else np.nan
            ),
            "trial_switch_count_r2": _trial_switch_count_r2(
                trial, outcome, probability, weights
            ),
            "binned_calibration_r2": calibration_r2,
        })
    score_table = pd.DataFrame(rows)
    calibration_table = pd.DataFrame(calibration_rows)

    order = ["controls only", "RW", "ideal observer", "posterior oracle"]
    colors = ["#7f7f7f", "#009E73", "#1f77b4", "#d55e00"]
    ordered = score_table.set_index("prediction").loc[order]
    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.4), constrained_layout=True
    )
    axes[0].bar(order, ordered["cv_nll"], color=colors, alpha=.85)
    axes[0].set(
        ylabel="held-out NLL per transition",
        title="absolute fit and posterior ceiling",
    )
    axes[0].tick_params(axis="x", rotation=25)
    x = np.arange(len(order)); width = .36
    axes[1].bar(
        x-width/2, 100*ordered["fraction_reducible_nll_captured"],
        width, color="#4c78a8", label="reducible NLL captured",
    )
    axes[1].bar(
        x+width/2, 100*ordered["trial_switch_count_r2"],
        width, color="#f58518", label=r"trial switch-count $R^2$",
    )
    axes[1].axhline(0, color="black", lw=.8)
    axes[1].axhline(100, color="0.6", lw=.8, ls="--")
    axes[1].set(
        xticks=x, xticklabels=order, ylabel="score (%)",
        title="NLL headroom and trial-level prediction",
    )
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(frameon=False, fontsize=8)
    maximum_rate = 0.0
    for name, color in zip(order[:-1], colors[:-1]):
        current = calibration_table.loc[
            calibration_table["prediction"] == name
        ]
        axes[2].plot(
            current["predicted_switch_rate_per_s"],
            current["observed_switch_rate_per_s"],
            "o-", color=color, ms=4, lw=1.4, label=name,
        )
        maximum_rate = max(
            maximum_rate,
            float(current[[
                "predicted_switch_rate_per_s", "observed_switch_rate_per_s"
            ]].to_numpy().max()),
        )
    axes[2].plot(
        [0, maximum_rate], [0, maximum_rate], "k--", lw=1,
        label="perfect calibration",
    )
    axes[2].set(
        xlabel="predicted switch rate (s$^{-1}$)",
        ylabel="observed posterior switch rate (s$^{-1}$)",
        title="held-out absolute calibration",
    )
    axes[2].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    return figure, axes, score_table, calibration_table


def _weibull_cost_sensory_probability(
    theta, bout_age, advantage_z, uncertainty_ratio, controls_z, duration, tau,
):
    """Discrete interval probability under a symmetric Weibull value hazard."""
    theta = np.asarray(theta, dtype=float)
    bout_age = np.maximum(np.asarray(bout_age, dtype=float), 0.0)
    duration = np.asarray(duration, dtype=float)
    power = float(theta[1])
    shape = power + 1.0
    coefficient = np.exp(theta[0])
    stop_age = bout_age + duration
    baseline_cumulative = coefficient / shape * (
        np.power(stop_age, shape) - np.power(bout_age, shape)
    )
    effective_beta = theta[2]/(
        1.0+theta[3]*np.asarray(uncertainty_ratio)
    )
    log_multiplier = (
        effective_beta*np.asarray(advantage_z)
        +np.asarray(controls_z, dtype=float) @ theta[4:]
    )
    cumulative = baseline_cumulative*np.exp(np.clip(log_multiplier, -15, 15))
    return np.clip(-np.expm1(-cumulative), 1e-9, 1-1e-9)


def fit_cost_sensory_weibull_comparison(
    extension_fit, *, power_bounds=(-0.9, 5.0), l2=1e-3, maxiter=300,
):
    """Compare constant and Weibull baselines for symmetric value hazards.

    The comparison reuses the exact held-out folds and standardized predictors
    from ``fit_value_switch_extensions``. Weibull power zero is the nested
    constant-hazard case. Bout age is the posterior expected run length
    conditional on each directional origin state.
    """
    variant = "symmetric_sensory"
    if variant not in extension_fit["config"]["variants"]:
        raise ValueError("The extension fit must include symmetric_sensory")
    tau = None
    gamma_bounds = tuple(extension_fit["config"]["gamma_bounds"])
    control_bounds = tuple(extension_fit["config"]["control_bounds"])
    model_results = {}
    metric_rows = []
    fold_metric_rows = []
    parameter_rows = []
    for model_name, fitted in extension_fit["models"].items():
        transitions = fitted["transitions"].copy()
        probability_column = f"cv_probability_{variant}"
        required = {"bout_age_sec", "cv_fold", probability_column}
        missing = sorted(required.difference(transitions.columns))
        if missing:
            raise ValueError(
                "Rerun the four-model fit before the Weibull comparison; "
                "missing " + ", ".join(missing)
            )
        constant_parameters = fitted["fold_parameters"].loc[
            fitted["fold_parameters"]["variant"] == variant
        ].set_index("fold")
        outcome = transitions["soft_switch_probability"].to_numpy(float)
        weights = transitions["transition_weight"].to_numpy(float)
        duration = transitions["transition_duration_sec"].to_numpy(float)
        bout_age = transitions["bout_age_sec"].to_numpy(float)
        advantage = transitions[
            "value_advantage_other_minus_current"
        ].to_numpy(float)
        uncertainty = transitions["sensory_sd_other_deg"].to_numpy(float)
        controls = transitions.loc[
            :, SWITCH_CONTROL_COLUMNS
        ].to_numpy(float)
        transitions["cv_probability_constant_baseline"] = transitions[
            probability_column
        ].to_numpy(float)
        transitions["cv_probability_weibull_baseline"] = np.nan
        fold_rows = []
        for fold in sorted(transitions["cv_fold"].astype(int).unique()):
            if fold < 1:
                continue
            test = transitions["cv_fold"].to_numpy(int) == fold
            train = ~test
            row = constant_parameters.loc[fold]
            advantage_z = (
                advantage-float(row["advantage_mean"])
            ) / float(row["advantage_sd"])
            uncertainty_ratio = uncertainty / float(
                row["sensory_sd_reference_deg"]
            )
            control_mean = np.asarray([
                float(row[f"{column}_mean"])
                for column in SWITCH_CONTROL_COLUMNS
            ])
            control_sd = np.asarray([
                float(row[f"{column}_sd"])
                for column in SWITCH_CONTROL_COLUMNS
            ])
            controls_z = (controls-control_mean)/control_sd
            constant_common = np.asarray([
                float(row["linear_beta"]),
                float(row["sensory_gamma"]),
                float(row["beta_gaze_error_z"]),
                float(row["beta_gaze_to_other_z"]),
                float(row["beta_target_separation_z"]),
                float(row["beta_target_ambiguity_z"]),
                float(row["beta_trial_time_z"]),
            ])
            initial = np.r_[
                np.log(float(row["baseline_rate_per_s"])), 0.0,
                constant_common,
            ]
            bounds = [
                (-12, 5), tuple(map(float, power_bounds)), (0, 5),
                tuple(map(float, gamma_bounds)),
                *[tuple(map(float, control_bounds))] * len(SWITCH_CONTROL_COLUMNS),
            ]

            def objective(theta):
                probability = _weibull_cost_sensory_probability(
                    theta, bout_age[train], advantage_z[train],
                    uncertainty_ratio[train], controls_z[train],
                    duration[train], tau,
                )
                nll = -np.sum(weights[train] * (
                    outcome[train]*np.log(probability)
                    + (1-outcome[train])*np.log(1-probability)
                ))
                return float(
                    nll + .5*float(l2)*np.sum(np.asarray(theta[2:])**2)
                )

            fit = minimize(
                objective, initial, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": int(maxiter)},
            )
            if not fit.success:
                raise RuntimeError(
                    f"{model_name} fold {fold} Weibull fit failed: {fit.message}"
                )
            theta = np.asarray(fit.x, dtype=float)
            transitions.loc[test, "cv_probability_weibull_baseline"] = (
                _weibull_cost_sensory_probability(
                    theta, bout_age[test], advantage_z[test],
                    uncertainty_ratio[test], controls_z[test], duration[test], tau,
                )
            )
            shape = float(theta[1] + 1.0)
            coefficient = float(np.exp(theta[0]))
            scale = float((shape/coefficient) ** (1.0/shape))
            common_names = (
                "beta_switch_value", "sensory_gamma",
                "beta_gaze_error_z", "beta_gaze_to_other_z",
                "beta_target_separation_z", "beta_target_ambiguity_z",
                "beta_trial_time_z",
            )
            constant_values = (
                float(row["linear_beta"]), float(row["sensory_gamma"]),
                float(row["beta_gaze_error_z"]),
                float(row["beta_gaze_to_other_z"]),
                float(row["beta_target_separation_z"]),
                float(row["beta_target_ambiguity_z"]),
                float(row["beta_trial_time_z"]),
            )
            constant_record = {
                "model": model_name, "fold": fold,
                "baseline": "constant", "weibull_power": 0.0,
                "weibull_shape": 1.0,
                "weibull_scale_sec": 1.0/float(row["baseline_rate_per_s"]),
                "baseline_coefficient": float(row["baseline_rate_per_s"]),
            }
            weibull_record = {
                "model": model_name, "fold": fold,
                "baseline": "weibull", "weibull_power": float(theta[1]),
                "weibull_shape": shape, "weibull_scale_sec": scale,
                "baseline_coefficient": coefficient,
            }
            constant_record.update(dict(zip(common_names, constant_values)))
            weibull_record.update(dict(zip(common_names, (
                float(theta[2]), float(theta[3]), *map(float, theta[4:]),
            ))))
            fold_rows.extend([constant_record, weibull_record])
            parameter_rows.extend([constant_record, weibull_record])

        for fold in sorted(transitions["cv_fold"].astype(int).unique()):
            if fold < 1:
                continue
            selected_fold = transitions["cv_fold"].to_numpy(int) == fold
            for baseline in ("constant", "weibull"):
                probability = transitions.loc[
                    selected_fold, f"cv_probability_{baseline}_baseline"
                ].to_numpy(float)
                fold_outcome = outcome[selected_fold]
                fold_weights = weights[selected_fold]
                fold_metric_rows.append({
                    "model": model_name, "fold": fold, "baseline": baseline,
                    "cv_nll": float(-np.sum(fold_weights * (
                        fold_outcome*np.log(probability)
                        + (1-fold_outcome)*np.log(1-probability)
                    )) / np.sum(fold_weights)),
                    "cv_brier": float(np.average(
                        (probability-fold_outcome)**2, weights=fold_weights
                    )),
                    "trial_switch_count_r2": _trial_switch_count_r2(
                        transitions.loc[selected_fold, "trial"], fold_outcome,
                        probability, fold_weights,
                    ),
                })
        for baseline in ("constant", "weibull"):
            probability = transitions[
                f"cv_probability_{baseline}_baseline"
            ].to_numpy(float)
            nll = float(-np.sum(weights * (
                outcome*np.log(probability)
                + (1-outcome)*np.log(1-probability)
            )) / np.sum(weights))
            brier = float(np.average((probability-outcome)**2, weights=weights))
            metric_rows.append({
                "model": model_name, "baseline": baseline,
                "cv_nll": nll, "cv_brier": brier,
                "trial_switch_count_r2": _table_trial_switch_count_r2(
                    transitions, f"cv_probability_{baseline}_baseline"
                ),
            })
        model_results[model_name] = {
            "transitions": transitions,
            "fold_parameters": pd.DataFrame(fold_rows),
        }
    metrics = pd.DataFrame(metric_rows)
    for model_name in metrics["model"].unique():
        selected = metrics["model"] == model_name
        reference = metrics.loc[
            selected & metrics["baseline"].eq("constant")
        ].iloc[0]
        metrics.loc[selected, "delta_nll_vs_constant"] = (
            metrics.loc[selected, "cv_nll"] - float(reference["cv_nll"])
        )
        metrics.loc[selected, "delta_brier_vs_constant"] = (
            metrics.loc[selected, "cv_brier"] - float(reference["cv_brier"])
        )
        metrics.loc[selected, "delta_trial_r2_vs_constant"] = (
            metrics.loc[selected, "trial_switch_count_r2"]
            - float(reference["trial_switch_count_r2"])
        )
        metrics.loc[selected, "gain_bits_per_transition"] = (
            float(reference["cv_nll"])-metrics.loc[selected, "cv_nll"]
        ) / np.log(2)
    print("Symmetric value+sensory constant versus Weibull baseline")
    print(metrics.to_string(index=False, float_format=lambda value:f"{value:.6f}"))
    return {
        "models": model_results, "metrics": metrics,
        "fold_metrics": pd.DataFrame(fold_metric_rows),
        "fold_parameters": pd.DataFrame(parameter_rows),
        "config": {
            "power_bounds": tuple(power_bounds), "l2": float(l2),
            "maxiter": int(maxiter), "switch_link": "symmetric_log_hazard",
        },
    }


def plot_cost_sensory_weibull_fit_comparison(comparison):
    """Plot paired held-out score improvements from the Weibull baseline."""
    fold_metrics = comparison["fold_metrics"]
    models = list(fold_metrics["model"].drop_duplicates())
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4), constrained_layout=True)
    specifications = (
        ("cv_nll", "CV NLL improvement", False),
        ("trial_switch_count_r2", r"trial switch-count $R^2$ improvement", True),
    )
    x = np.arange(len(models), dtype=float)
    for axis, (metric, ylabel, higher_is_better) in zip(axes, specifications):
        for model_index, model in enumerate(models):
            current = fold_metrics.loc[
                fold_metrics["model"] == model
            ].pivot(index="fold", columns="baseline", values=metric)
            improvement = (
                current["weibull"]-current["constant"]
                if higher_is_better else current["constant"]-current["weibull"]
            ).dropna().to_numpy(float)
            jitter = (
                np.linspace(-.035, .035, len(improvement))
                if len(improvement) > 1 else np.zeros(1)
            )
            axis.scatter(
                x[model_index]+jitter, improvement, color="#cc79a7",
                alpha=.45, s=26,
            )
            axis.errorbar(
                x[model_index], np.mean(improvement),
                yerr=(np.std(improvement, ddof=1)
                      if len(improvement) > 1 else 0.0),
                fmt="o", color="#cc79a7", capsize=4, lw=1.5,
            )
        axis.axhline(0, color="black", lw=.8)
        axis.set_xticks(
            x, [value.replace("_", " ") for value in models],
            rotation=20, ha="right",
        )
        axis.set_ylabel(ylabel + " (positive favors Weibull)")
        axis.grid(axis="y", alpha=.2)
    figure.suptitle("Positive values favor the Weibull bout-age baseline\nfold dots; mean +/- fold SD")
    return figure, axes


def cost_sensory_weibull_bout_table(comparison, *, n_bins=10):
    """Aggregate observed and held-out hazards over posterior bout age."""
    rows = []
    for model_name, fitted in comparison["models"].items():
        table = fitted["transitions"].copy()
        valid = (
            np.isfinite(table["bout_age_sec"])
            & np.isfinite(table["transition_duration_sec"])
            & (table["transition_duration_sec"] > 0)
            & np.isfinite(table["transition_weight"])
            & (table["transition_weight"] > 0)
        )
        table = table.loc[valid].copy()
        upper = float(table["bout_age_sec"].quantile(.99))
        table = table.loc[table["bout_age_sec"] <= upper].copy()
        table["bout_bin"] = pd.qcut(
            table["bout_age_sec"].rank(method="first"),
            q=min(int(n_bins), len(table)), labels=False,
        ).astype(int)
        for bin_number, current in table.groupby("bout_bin", sort=True):
            exposure = float(np.sum(
                current["transition_weight"]*current["transition_duration_sec"]
            ))
            record = {
                "model": model_name,
                "bout_bin": int(bin_number)+1,
                "mean_bout_age_sec": float(np.average(
                    current["bout_age_sec"],
                    weights=(current["transition_weight"]
                             * current["transition_duration_sec"]),
                )),
                "posterior_target_exposure_s": exposure,
                "observed_hazard_per_s": float(np.sum(
                    current["transition_weight"]
                    * current["soft_switch_probability"]
                ) / exposure),
            }
            for baseline in ("constant", "weibull"):
                record[f"predicted_{baseline}_hazard_per_s"] = float(np.sum(
                    current["transition_weight"]
                    * current[f"cv_probability_{baseline}_baseline"]
                ) / exposure)
            rows.append(record)
    return pd.DataFrame(rows)


def plot_cost_sensory_weibull_bout_hazard(comparison, *, n_bins=10):
    """Plot held-out total hazards and fitted baseline components by bout age."""
    table = cost_sensory_weibull_bout_table(comparison, n_bins=n_bins)
    models = list(comparison["models"])
    figure, axes = plt.subplots(
        len(models), 2, figsize=(10.5, 3.5*len(models)),
        squeeze=False, constrained_layout=True,
    )
    for row_index, model_name in enumerate(models):
        current = table.loc[table["model"] == model_name].sort_values("bout_bin")
        axis = axes[row_index, 0]
        axis.plot(
            current["mean_bout_age_sec"], current["observed_hazard_per_s"],
            "o-", color="black", lw=1.7, ms=5, label="observed posterior",
        )
        axis.plot(
            current["mean_bout_age_sec"],
            current["predicted_constant_hazard_per_s"],
            "--", color="#7f7f7f", lw=1.8, label="constant baseline model",
        )
        axis.plot(
            current["mean_bout_age_sec"],
            current["predicted_weibull_hazard_per_s"],
            "-", color="#cc79a7", lw=2.0, label="Weibull baseline model",
        )
        axis.set_title(model_name.replace("_", " ") + ": held-out total hazard")
        axis.set_ylabel("switch mass / exposure (s$^{-1}$)")
        axis.grid(alpha=.2)
        parameters = comparison["models"][model_name]["fold_parameters"]
        maximum_age = max(float(current["mean_bout_age_sec"].max()), .05)
        minimum_age = max(
            .001, float(current["mean_bout_age_sec"].min())*.5
        )
        age = np.linspace(minimum_age, maximum_age, 250)
        baseline_axis = axes[row_index, 1]
        for baseline, color, linestyle in (
            ("constant", "#7f7f7f", "--"),
            ("weibull", "#cc79a7", "-"),
        ):
            curves = []
            for parameter in parameters.loc[
                parameters["baseline"] == baseline
            ].itertuples(index=False):
                curves.append(
                    float(parameter.baseline_coefficient)
                    * np.power(age, float(parameter.weibull_power))
                )
            curves = np.asarray(curves)
            mean = np.mean(curves, axis=0)
            sd = np.std(curves, axis=0, ddof=1)
            baseline_axis.plot(
                age, mean, color=color, ls=linestyle, lw=2,
                label=baseline + " baseline",
            )
            baseline_axis.fill_between(
                age, np.maximum(mean-sd, 0), mean+sd,
                color=color, alpha=.16, linewidth=0,
            )
        baseline_axis.set_title("baseline component at neutral covariates")
        baseline_axis.set_ylabel("baseline hazard (s$^{-1}$)")
        baseline_axis.grid(alpha=.2)
        for column in range(2):
            axes[row_index, column].set_xlabel("posterior expected bout age (s)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].legend(frameon=False, fontsize=8)
    return figure, axes, table


def plot_cost_sensory_weibull_parameter_comparison(comparison):
    """Compare common symmetric value parameters under both baselines."""
    parameters = comparison["fold_parameters"]
    models = list(parameters["model"].drop_duplicates())
    specifications = (
        ("weibull_shape", "Weibull shape", False, 1.0),
        ("weibull_scale_sec", "Weibull scale (s)", True, None),
        ("beta_switch_value", "directional value coefficient", False, 0.0),
        ("sensory_gamma", "sensory attenuation", False, 0.0),
        ("beta_gaze_error_z", "tracked-target gaze error", False, 0.0),
        ("beta_gaze_to_other_z", "gaze distance to alternative", False, 0.0),
        ("beta_target_separation_z", "target separation", False, 0.0),
        ("beta_target_ambiguity_z", "target ambiguity", False, 0.0),
        ("beta_trial_time_z", "within-trial time", False, 0.0),
    )
    figure, axes = plt.subplots(2, 5, figsize=(17, 7), constrained_layout=True)
    axes = axes.reshape(-1)
    colors = {"constant":"#7f7f7f", "weibull":"#cc79a7"}
    offsets = {"constant":-.10, "weibull":.10}
    x = np.arange(len(models), dtype=float)
    for axis, (column, title, log_scale, reference) in zip(axes, specifications):
        for model_index, model in enumerate(models):
            model_rows = parameters.loc[parameters["model"] == model]
            wide = model_rows.pivot(index="fold", columns="baseline", values=column)
            for _, pair in wide.dropna().iterrows():
                axis.plot(
                    [x[model_index]+offsets["constant"],
                     x[model_index]+offsets["weibull"]],
                    [pair["constant"], pair["weibull"]],
                    color="0.8", lw=.8, zorder=1,
                )
            for baseline in ("constant", "weibull"):
                values = wide[baseline].dropna().to_numpy(float)
                position = x[model_index]+offsets[baseline]
                axis.scatter(
                    np.full(len(values), position), values,
                    color=colors[baseline], alpha=.35, s=20, zorder=2,
                )
                axis.errorbar(
                    position, np.mean(values),
                    yerr=np.std(values, ddof=1), fmt="o",
                    color=colors[baseline], capsize=3, zorder=3,
                    label=(baseline if model_index == 0 else None),
                )
        if log_scale:
            axis.set_yscale("log")
        elif reference is not None:
            axis.axhline(reference, color="0.55", lw=.8, ls="--")
        axis.set_xticks(
            x, [value.replace("_", " ") for value in models],
            rotation=20, ha="right",
        )
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Weibull baseline and its effect on other parameters\npaired CV folds")
    return figure, axes.reshape(2, 5)


def summarize_cost_sensory_weibull_parameters(comparison):
    """Return mean and fold SD for baseline-specific and common parameters."""
    parameters = comparison["fold_parameters"]
    columns = (
        "weibull_shape", "weibull_scale_sec", "baseline_coefficient",
        "beta_switch_value", "sensory_gamma",
        "beta_gaze_error_z", "beta_gaze_to_other_z",
        "beta_target_separation_z", "beta_target_ambiguity_z",
        "beta_trial_time_z",
    )
    rows = []
    for (model, baseline), group in parameters.groupby(
        ["model", "baseline"], sort=False
    ):
        for column in columns:
            values = group[column].to_numpy(float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            rows.append({
                "model": model, "baseline": baseline, "parameter": column,
                "mean": float(np.mean(values)),
                "fold_sd": (
                    float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
                ),
                "n_folds": len(values),
            })
    return pd.DataFrame(rows)


def _switch_rollout_distance_table(switch_fit, models):
    first_name = next(iter(switch_fit["models"]))
    reference = switch_fit["models"][first_name]["rollout"].copy()
    px_per_degree = _px_per_degree(models[first_name])
    center = reference[["reward_center_x_px", "reward_center_y_px"]].to_numpy(float)
    left = reference[["t_left_x_px", "t_left_y_px"]].to_numpy(float)
    right = reference[["t_right_x_px", "t_right_y_px"]].to_numpy(float)
    gaze = reference[["gaze_x_px", "gaze_y_px"]].to_numpy(float)
    d_left = np.linalg.norm(left-center, axis=1)/px_per_degree
    d_right = np.linalg.norm(right-center, axis=1)/px_per_degree
    reference["measured_gaze_deg"] = np.linalg.norm(gaze-center, axis=1)/px_per_degree
    observed = reference["choice_left_conditional"].to_numpy(float)
    reference["hmm_selected_target_deg"] = observed*d_left + (1-observed)*d_right
    reference["random_target_deg"] = 0.5*(d_left+d_right)
    reference["perfect_nearest_deg"] = np.minimum(d_left, d_right)
    key = pd.MultiIndex.from_frame(reference[["trial", "step"]])
    for name, fitted in switch_fit["models"].items():
        current = fitted["rollout"].set_index(["trial", "step"])
        probability = current.reindex(key)["cv_recursive_p_left"].to_numpy(float)
        reference[f"predicted_{name}_deg"] = probability*d_left + (1-probability)*d_right
    valid = (
        reference["gaze_valid"].fillna(False).to_numpy(bool)
        & (reference["choice_tracking_probability"].to_numpy(float)
           >= switch_fit["config"]["min_tracking_probability"])
    )
    reference = reference.loc[valid].copy()
    columns = ["measured_gaze_deg", "hmm_selected_target_deg", "random_target_deg",
               "perfect_nearest_deg"] + [
        f"predicted_{name}_deg" for name in switch_fit["models"]
    ]
    rows = []
    for trial, group in reference.groupby("trial", sort=True):
        weights = group["choice_tracking_probability"].to_numpy(float)
        row = {"trial": int(trial), "n_steps": len(group)}
        for column in columns:
            values = group[column].to_numpy(float)
            ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
            row[column] = float(np.average(values[ok], weights=weights[ok])) if np.any(ok) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_value_switch_rollout_distance(
    switch_fit, models, *, smooth_trials=5, show_raw=True, lines=None
):
    """Plot free-running held-out switch-model reward-distance rollouts."""
    trial_table = _switch_rollout_distance_table(switch_fit, models)
    available = {"measured_gaze", "hmm_target", "random_target", "perfect_nearest",
                 *switch_fit["models"].keys()}
    selected = available if lines is None else set(lines)
    window = int(smooth_trials)
    if window < 1:
        raise ValueError("smooth_trials must be at least one")
    def smooth(column):
        return trial_table[column] if window == 1 else trial_table[column].rolling(
            window, center=True, min_periods=max(1, window//2)
        ).mean()
    figure, axis = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    if "measured_gaze" in selected:
        if show_raw and window > 1:
            axis.plot(trial_table["trial"], trial_table["measured_gaze_deg"],
                      color="green", lw=.8, alpha=.2, label="measured gaze (raw)")
        axis.plot(trial_table["trial"], smooth("measured_gaze_deg"),
                  color="green", lw=2.4, label="measured gaze")
    if "hmm_target" in selected:
        axis.plot(trial_table["trial"], smooth("hmm_selected_target_deg"),
                  color=".45", lw=1.3, label="HMM-inferred tracked target")
    default_colors = plt.cm.viridis(np.linspace(.15, .85, max(2, len(switch_fit["models"]))))
    fixed_colors = {"no_learning":"#d62728", "positive_event":"#9467bd",
                    "rescorla_wagner":"#009E73",
                    "ideal_observer":"#1f77b4"}
    for color, name in zip(default_colors, switch_fit["models"]):
        if name in selected:
            axis.plot(trial_table["trial"], smooth(f"predicted_{name}_deg"),
                      color=fixed_colors.get(name, color),
                      lw=2.3 if name == "no_learning" else 1.8,
                      label=name.replace("_", " ")+" recursive")
    if "random_target" in selected:
        axis.plot(trial_table["trial"], smooth("random_target_deg"), "k--",
                  lw=1.7, label="random target")
    if "perfect_nearest" in selected:
        axis.plot(trial_table["trial"], smooth("perfect_nearest_deg"), "k:",
                  lw=2, label="perfect reward-nearest")
    axis.set(xlabel="trial", ylabel="mean distance from true reward center (deg)",
             title="Free-running value-dependent switch predictions")
    axis.grid(alpha=.2); axis.legend(frameon=False, fontsize=8, ncol=2)
    metric_rows = []
    for name, column in {
        **{name:f"predicted_{name}_deg" for name in switch_fit["models"]},
        "random_target":"random_target_deg", "perfect_nearest":"perfect_nearest_deg"
    }.items():
        prediction = trial_table[column].to_numpy(float)
        measured = trial_table["measured_gaze_deg"].to_numpy(float)
        hmm = trial_table["hmm_selected_target_deg"].to_numpy(float)
        def metrics(observed):
            ok = np.isfinite(prediction) & np.isfinite(observed)
            residual = prediction[ok]-observed[ok]
            denominator = np.sum((observed[ok]-np.mean(observed[ok]))**2)
            return (float(np.sqrt(np.mean(residual**2))),
                    float(1-np.sum(residual**2)/denominator) if denominator > 0 else np.nan)
        rmse_gaze, r2_gaze = metrics(measured)
        rmse_hmm, r2_hmm = metrics(hmm)
        metric_rows.append({"prediction":name,
                            "trial_rmse_to_measured_gaze_deg":rmse_gaze,
                            "trial_r2_to_measured_gaze":r2_gaze,
                            "trial_rmse_to_hmm_target_deg":rmse_hmm,
                            "trial_r2_to_hmm_target":r2_hmm})
    return figure, axis, trial_table, pd.DataFrame(metric_rows)


def explore_value_switch_rollout_distance(
    switch_fit, models, *, smooth_trials=5, max_smoothing=25
):
    """Interactive free-running switch-model reward-distance viewer."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError("The interactive plot requires ipywidgets") from exc
    items = [("measured_gaze","Measured gaze"), ("hmm_target","HMM tracked target")]
    items += [(name, name.replace("_", " ")) for name in switch_fit["models"]]
    items += [("random_target","Random target"),
              ("perfect_nearest","Perfect reward-nearest")]
    checks = {name:widgets.Checkbox(value=True, description=label, indent=False)
              for name, label in items}
    smoothing = widgets.IntSlider(value=int(smooth_trials), min=1,
        max=int(max_smoothing), step=1, description="Smooth trials:",
        continuous_update=False, style={"description_width":"100px"},
        layout=widgets.Layout(width="380px"))
    raw = widgets.Checkbox(value=True, description="Show raw measured gaze", indent=False)
    output = widgets.Output()
    def render(change=None):
        selected = [name for name, widget in checks.items() if widget.value]
        with output:
            clear_output(wait=True)
            figure, _, _, metrics = plot_value_switch_rollout_distance(
                switch_fit, models, smooth_trials=smoothing.value,
                show_raw=raw.value, lines=selected)
            metric_names = [name for name in selected if name in set(metrics["prediction"])]
            if metric_names:
                display(metrics.loc[metrics["prediction"].isin(metric_names)].round(4))
            display(figure); plt.close(figure)
    for widget in [*checks.values(), smoothing, raw]:
        widget.observe(render, names="value")
    controls = widgets.VBox([widgets.HBox(list(checks.values())[:4]),
                             widgets.HBox(list(checks.values())[4:]),
                             widgets.HBox([smoothing, raw])])
    render()
    return widgets.VBox([controls, output])


def validate_value_models(models, *, credible_mass=0.95):
    """Summarize center recovery, calibration, and event reconstruction.

    These are internal/recovery checks using the known task center. They are
    not a held-out gaze likelihood and should not be interpreted as one.
    """
    uncertainty = value_uncertainty_table(models, credible_mass=credible_mass)
    rows = []
    for name, result in models.items():
        group = uncertainty.loc[
            (uncertainty["model"] == name)
            & (uncertainty["phase"] == "trial_end")
        ]
        final = group.iloc[-1]
        reached = group.loc[
            group["map_center_error_deg"] <= 1.0, "completed_trials"
        ]
        event_bias = event_rmse = event_mae = np.nan
        event_rows = result.get("events", pd.DataFrame()).copy()
        if "accumulator_at_map_center" in event_rows.columns:
            if "threshold_points" not in event_rows.columns:
                steps = result.get("steps", pd.DataFrame())
                if {"trial", "step", "reward_threshold"}.issubset(steps.columns):
                    thresholds = steps[["trial", "step", "reward_threshold"]]
                    thresholds = thresholds.drop_duplicates(["trial", "step"])
                    event_rows = event_rows.merge(
                        thresholds, on=["trial", "step"], how="left"
                    )
                    event_rows["threshold_points"] = event_rows["reward_threshold"]
            if "threshold_points" in event_rows.columns:
                residual = (
                    event_rows["accumulator_at_map_center"].to_numpy(dtype=float)
                    - event_rows["threshold_points"].to_numpy(dtype=float)
                )
                residual = residual[np.isfinite(residual)]
                if residual.size:
                    event_bias = float(np.mean(residual))
                    event_rmse = float(np.sqrt(np.mean(residual ** 2)))
                    event_mae = float(np.mean(np.abs(residual)))
        rows.append({
            "model": name,
            "final_map_error_deg": float(final["map_center_error_deg"]),
            "final_radial_sd_deg": float(final["radial_sd_deg"]),
            f"final_hpd{int(100 * credible_mass)}_area_deg2": float(
                final["hpd_area_deg2"]
            ),
            "final_true_center_hpd_level": float(
                final["true_center_hpd_level"]
            ),
            f"trial_end_coverage_{int(100 * credible_mass)}": float(
                np.mean(group["true_center_in_hpd"].astype(float))
            ),
            "map_center_rmse_deg": float(np.sqrt(np.mean(
                group["map_center_error_deg"] ** 2
            ))),
            "first_trial_within_1deg": (
                int(reached.iloc[0]) if len(reached) else np.nan
            ),
            "event_threshold_bias_points": event_bias,
            "event_threshold_rmse_points": event_rmse,
            "event_threshold_mae_points": event_mae,
        })
    table = pd.DataFrame(rows)
    print("Value-model recovery and calibration diagnostics")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nNote: center/HPD diagnostics use the known task center; event residuals are")
    print("in-sample reconstruction checks, not held-out behavioral fit metrics.")
    return table


def plot_value_model_validation(models, *, credible_mass=0.95):
    """Plot recovery calibration and reward-threshold reconstruction."""
    uncertainty = value_uncertainty_table(models, credible_mass=credible_mass)
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    for name, group in uncertainty.groupby("model", sort=False):
        group = group.loc[group["phase"] == "trial_end"]
        axes[0].plot(
            group["radial_sd_deg"], group["map_center_error_deg"], marker="o",
            ms=4, label=name.replace("_", " "),
        )
    limit = np.nanmax([
        uncertainty["radial_sd_deg"].max(),
        uncertainty["map_center_error_deg"].max(),
    ])
    axes[0].plot([0, limit], [0, limit], "k--", lw=1, label="error = radial SD")
    axes[0].set(
        xlabel="belief radial SD (deg)", ylabel="MAP center error (deg)",
        title="Spatial recovery calibration",
    )
    axes[0].legend(frameon=False, fontsize=8)

    plotted = False
    for name, result in models.items():
        events = result.get("events", pd.DataFrame()).copy()
        if "accumulator_at_map_center" not in events.columns:
            continue
        if "threshold_points" not in events.columns:
            steps = result.get("steps", pd.DataFrame())
            if {"trial", "step", "reward_threshold"}.issubset(steps.columns):
                thresholds = steps[["trial", "step", "reward_threshold"]]
                thresholds = thresholds.drop_duplicates(["trial", "step"])
                events = events.merge(thresholds, on=["trial", "step"], how="left")
                events["threshold_points"] = events["reward_threshold"]
        if "threshold_points" not in events.columns:
            continue
        x_values = events["threshold_points"].to_numpy(dtype=float)
        y_values = events["accumulator_at_map_center"].to_numpy(dtype=float)
        valid = np.isfinite(x_values) & np.isfinite(y_values)
        axes[1].scatter(x_values[valid], y_values[valid], s=13, alpha=0.45,
                        label=name.replace("_", " "))
        plotted |= bool(np.any(valid))
    if plotted:
        low, high = axes[1].get_xlim()
        y_low, y_high = axes[1].get_ylim()
        low, high = min(low, y_low), max(high, y_high)
        axes[1].plot([low, high], [low, high], "k--", lw=1,
                     label="perfect reconstruction")
        axes[1].set_xlim(low, high)
        axes[1].set_ylim(low, high)
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No event-reconstruction data", ha="center",
                     va="center", transform=axes[1].transAxes)
    axes[1].set(
        xlabel="task reward threshold (points)",
        ylabel="accumulator at posterior MAP (points)",
        title="Reward-event reconstruction",
    )
    for axis in axes:
        axis.grid(alpha=0.2)
    return figure, axes


def _contiguous_true_runs(mask):
    """Return inclusive index runs from a one-dimensional boolean mask."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(np.diff(padded.astype(int)) == 1)
    stops = np.flatnonzero(np.diff(padded.astype(int)) == -1) - 1
    return zip(starts, stops)


def _reward_pull_design(table):
    """Design matrix for the descriptive reward-evidence trend."""
    continuous = pd.DataFrame(index=table.index)
    continuous["reward_evidence"] = np.log1p(
        table["reward_count_before"].to_numpy(dtype=float)
    )
    continuous["amplitude"] = table["saccade_amplitude_deg"].to_numpy(dtype=float)
    continuous["pre_error"] = table["pre_target_error_deg"].to_numpy(dtype=float)
    continuous["within_trial_time"] = table[
        "landing_time_stim_sec"
    ].to_numpy(dtype=float)
    for column in continuous:
        values = continuous[column].to_numpy(dtype=float)
        scale = np.nanstd(values)
        continuous[column] = (
            (values - np.nanmean(values)) / scale
            if np.isfinite(scale) and scale > 0 else np.zeros(len(values))
        )
    categories = pd.get_dummies(
        table[["background_noise", "target_visibility", "selected_target"]]
        .astype(str), drop_first=True, dtype=float,
    )
    design = pd.concat([continuous, categories], axis=1)
    design.insert(0, "intercept", 1.0)
    return design


def _reward_pull_regression(table):
    design = _reward_pull_design(table)
    y = table["reward_pull_deg"].to_numpy(dtype=float)
    x = design.to_numpy(dtype=float)
    valid = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if np.sum(valid) <= x.shape[1]:
        raise ValueError("Too few usable saccades for the reward-pull regression")
    coefficients = np.linalg.lstsq(x[valid], y[valid], rcond=None)[0]
    prediction = x[valid] @ coefficients
    residual = y[valid] - prediction
    denominator = np.sum((y[valid] - np.mean(y[valid])) ** 2)
    r_squared = (
        1.0 - np.sum(residual ** 2) / denominator
        if denominator > 0 else np.nan
    )
    return {
        "columns": list(design.columns),
        "coefficients": coefficients,
        "reward_evidence_slope_deg_per_sd": float(
            coefficients[design.columns.get_loc("reward_evidence")]
        ),
        "r_squared": float(r_squared),
    }


def _require_legacy_step_saccades(detector, remodnav_settings=None):
    """Keep old model-step pilots explicit under the native detector default."""
    name = str(detector).strip().lower().replace("_", "-")
    if name == "remodnav":
        raise ValueError(
            "This historical reward-pull helper only has modeling-step gaze. "
            "For native REMoDNaV endpoints use vlendpoint_data.build_endpoint_events "
            "with high-resolution raw_events; explicitly set detector='legacy' "
            "only to reproduce the step-sampled pilot."
        )
    if name not in {"legacy", "manual", "step-pilot"}:
        raise ValueError("detector must be 'remodnav' or explicit 'legacy'")
    if remodnav_settings:
        raise ValueError("remodnav_settings are not used by detector='legacy'")
    return "legacy"


def build_saccade_reward_pull_diagnostic(
    value_session,
    *,
    detector="remodnav",
    remodnav_settings=None,
    hard_state_probability=0.9,
    latency_spread_ms=25.0,
    speed_threshold_deg_per_sec=30.0,
    min_amplitude_deg=1.0,
    max_saccade_duration_sec=0.20,
    min_direction_cosine=0.8,
    n_gain_folds=5,
    n_evidence_bins=8,
    n_bootstrap=1000,
    seed=2026,
    gain_bounds=(0.0, 1.5),
):
    """Measure target-directed endpoint residuals toward the reward center.

    This is an explicitly selected legacy step-sampled pilot, not native-eye
    REMoDNaV. Set ``detector='legacy'`` to use it; the default requires the
    native endpoint workflow instead. Consecutive >= ``speed_threshold_deg_per_sec`` gaze
    transitions are collapsed into one saccade-like event. A movement is kept
    only when its landing state confidently identifies TLeft/TRight and its
    direction points toward that target around the fitted sensorimotor latency.
    Target position is Gaussian-averaged over latency +/- ``latency_spread_ms``;
    as in the switch model, the Gaussian SD is half that spread.

    Condition-specific axial motor gain is estimated out of fold by trial.
    ``reward_pull_deg`` is the residual endpoint error projected from the
    no-reward gain prediction toward the true reward center. Positive values
    therefore indicate attraction toward reward beyond ordinary gain.
    """
    detector = _require_legacy_step_saccades(detector, remodnav_settings)
    steps = value_session["steps"].copy()
    required = {
        "trial", "step", "gaze_t_rel_sec", "gaze_x_px", "gaze_y_px",
        "choice_p_left", "choice_p_right", "choice_p_nontracking",
        "sm3_sensorimotor_latency_ms", "t_left_x_px", "t_left_y_px",
        "t_right_x_px", "t_right_y_px", "reward_center_x_px",
        "reward_center_y_px", "reward_sigma_px", "reward_sigma_deg",
        "reward_count_before_step", "reward_event_count_in_step",
        "step_onset_abs", "step_onset_stim_sec",
        "background_noise", "target_visibility",
    }
    missing = required.difference(steps.columns)
    if missing:
        raise ValueError(
            "value_session is missing reward-pull fields: "
            + ", ".join(sorted(missing))
        )
    px_per_degree = np.nanmedian(
        steps["reward_sigma_px"].to_numpy(dtype=float)
        / steps["reward_sigma_deg"].to_numpy(dtype=float)
    )
    if not np.isfinite(px_per_degree) or px_per_degree <= 0:
        raise ValueError("Could not determine pixels per visual degree")
    latency_spread_sec = float(latency_spread_ms) / 1000.0
    if not np.isfinite(latency_spread_sec) or latency_spread_sec <= 0:
        raise ValueError("latency_spread_ms must be finite and positive")
    latency_gaussian_sd_sec = latency_spread_sec / 2.0

    chronological = steps.sort_values(
        ["step_onset_abs", "trial", "step"], kind="stable"
    )
    event_count = np.nan_to_num(
        chronological["reward_event_count_in_step"].to_numpy(dtype=float),
        nan=0.0,
    )
    session_count_before = np.r_[0.0, np.cumsum(event_count)[:-1]]
    steps["_session_reward_count_before"] = pd.Series(
        session_count_before, index=chronological.index
    ).reindex(steps.index).to_numpy(dtype=float)

    event_rows = []
    for trial, group in steps.groupby("trial", sort=True):
        group = group.sort_values("gaze_t_rel_sec", kind="stable").reset_index()
        time = group["gaze_t_rel_sec"].to_numpy(dtype=float)
        gaze = group[["gaze_x_px", "gaze_y_px"]].to_numpy(dtype=float)
        dt = np.diff(time)
        displacement = np.linalg.norm(np.diff(gaze, axis=0), axis=1)
        edge_valid = (
            np.isfinite(dt) & (dt > 0) & (dt <= 0.075)
            & np.all(np.isfinite(gaze[:-1]), axis=1)
            & np.all(np.isfinite(gaze[1:]), axis=1)
        )
        speed = displacement / px_per_degree / dt
        candidate = edge_valid & (speed >= float(speed_threshold_deg_per_sec))
        for first_edge, last_edge in _contiguous_true_runs(candidate):
            start_index = int(first_edge)
            stop_index = int(last_edge + 1)
            duration = time[stop_index] - time[start_index]
            vector = gaze[stop_index] - gaze[start_index]
            amplitude_deg = np.linalg.norm(vector) / px_per_degree
            if (
                not np.isfinite(duration) or duration <= 0
                or duration > float(max_saccade_duration_sec)
                or not np.isfinite(amplitude_deg)
                or amplitude_deg < float(min_amplitude_deg)
            ):
                continue
            landing = group.iloc[stop_index]
            probabilities = np.asarray([
                landing["choice_p_left"], landing["choice_p_right"]
            ], dtype=float)
            if (
                not np.all(np.isfinite(probabilities))
                or not np.isfinite(landing["choice_p_nontracking"])
                or landing["choice_p_nontracking"] >= 0.5
                or np.max(probabilities) < float(hard_state_probability)
            ):
                continue
            selected = int(np.argmax(probabilities))
            latency_sec = float(landing["sm3_sensorimotor_latency_ms"]) / 1000.0
            if not np.isfinite(latency_sec):
                continue
            reference_time = time[stop_index] - latency_sec
            reference_start = int(np.searchsorted(
                time, reference_time - latency_spread_sec, side="left"
            ))
            reference_stop = int(np.searchsorted(
                time, min(reference_time + latency_spread_sec, time[stop_index]),
                side="right",
            ))
            if reference_stop <= reference_start:
                continue
            prefix = "t_left" if selected == 0 else "t_right"
            target_window = group.loc[
                reference_start:reference_stop - 1,
                [f"{prefix}_x_px", f"{prefix}_y_px"],
            ].to_numpy(dtype=float)
            time_window = time[reference_start:reference_stop]
            weights = np.exp(-0.5 * (
                (time_window - reference_time) / latency_gaussian_sd_sec
            ) ** 2)
            valid_target = np.all(np.isfinite(target_window), axis=1)
            if not np.any(valid_target):
                continue
            target = np.average(
                target_window[valid_target], axis=0, weights=weights[valid_target]
            )
            nearest_local = int(np.argmin(np.abs(time_window - reference_time)))
            reference = group.iloc[reference_start + nearest_local]
            start = gaze[start_index]
            target_vector = target - start
            pre_error_px = np.linalg.norm(target_vector)
            if not np.isfinite(pre_error_px) or pre_error_px <= 0:
                continue
            direction_cosine = float(
                np.dot(vector, target_vector)
                / (np.linalg.norm(vector) * pre_error_px)
            )
            if (
                not np.isfinite(direction_cosine)
                or direction_cosine < float(min_direction_cosine)
            ):
                continue
            axial_gain = float(np.dot(vector, target_vector) / pre_error_px ** 2)
            reward = np.asarray([
                landing["reward_center_x_px"], landing["reward_center_y_px"]
            ], dtype=float)
            if not np.all(np.isfinite(reward)):
                continue
            event_rows.append({
                "trial": int(trial),
                "landing_step": int(landing["step"]),
                "reference_step": int(reference["step"]),
                "latency_center_ms": float(latency_sec * 1000.0),
                "latency_spread_ms": float(latency_spread_ms),
                "latency_gaussian_sd_ms": float(latency_spread_ms) / 2.0,
                "latency_window_n_steps": int(reference_stop - reference_start),
                "start_time_sec": float(time[start_index]),
                "landing_time_sec": float(time[stop_index]),
                "landing_time_stim_sec": float(landing["step_onset_stim_sec"]),
                "duration_sec": float(duration),
                "saccade_amplitude_deg": float(amplitude_deg),
                "peak_step_speed_deg_per_sec": float(
                    np.nanmax(speed[first_edge:last_edge + 1])
                ),
                "selected_target": "TLeft" if selected == 0 else "TRight",
                "selected_target_index": selected + 1,
                "state_probability": float(probabilities[selected]),
                "direction_cosine": direction_cosine,
                "pre_target_error_deg": float(pre_error_px / px_per_degree),
                "raw_axial_gain": axial_gain,
                "reward_count_before": float(
                    landing["_session_reward_count_before"]
                ),
                "reward_count_before_in_trial": float(
                    landing["reward_count_before_step"]
                ),
                "background_noise": float(landing["background_noise"]),
                "target_visibility": float(landing["target_visibility"]),
                "start_x_px": float(start[0]), "start_y_px": float(start[1]),
                "landing_x_px": float(gaze[stop_index, 0]),
                "landing_y_px": float(gaze[stop_index, 1]),
                "target_x_px": float(target[0]), "target_y_px": float(target[1]),
                "reward_x_px": float(reward[0]), "reward_y_px": float(reward[1]),
            })
    events = pd.DataFrame(event_rows)
    if events.empty:
        raise ValueError("No target-directed saccade-like events passed the criteria")

    trials = events["trial"].drop_duplicates().to_numpy(dtype=int).copy()
    rng = np.random.default_rng(int(seed))
    rng.shuffle(trials)
    folds = np.array_split(trials, min(int(n_gain_folds), len(trials)))
    events["gain_fold"] = 0
    events["motor_gain_oof"] = np.nan
    low_gain, high_gain = map(float, gain_bounds)
    condition_columns = ["background_noise", "target_visibility"]
    for fold_number, test_trials in enumerate(folds, start=1):
        test = events["trial"].isin(test_trials)
        train = ~test
        train_gain = events.loc[train, "raw_axial_gain"].to_numpy(dtype=float)
        train_gain = train_gain[np.isfinite(train_gain)]
        if train_gain.size == 0:
            raise ValueError("A gain fold has no usable training saccades")
        global_gain = float(np.clip(np.median(train_gain), low_gain, high_gain))
        condition_gain = {}
        for condition, subset in events.loc[train].groupby(condition_columns):
            values = subset["raw_axial_gain"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size >= 10:
                condition_gain[tuple(condition)] = float(np.clip(
                    np.median(values), low_gain, high_gain
                ))
        events.loc[test, "gain_fold"] = fold_number
        for row_index in events.index[test]:
            key = tuple(events.loc[row_index, condition_columns].to_numpy())
            events.loc[row_index, "motor_gain_oof"] = condition_gain.get(
                key, global_gain
            )

    start = events[["start_x_px", "start_y_px"]].to_numpy(dtype=float)
    landing = events[["landing_x_px", "landing_y_px"]].to_numpy(dtype=float)
    target = events[["target_x_px", "target_y_px"]].to_numpy(dtype=float)
    reward = events[["reward_x_px", "reward_y_px"]].to_numpy(dtype=float)
    gain = events["motor_gain_oof"].to_numpy(dtype=float)[:, None]
    no_reward_prediction = start + gain * (target - start)
    residual = landing - no_reward_prediction
    toward_reward = reward - no_reward_prediction
    reward_distance = np.linalg.norm(toward_reward, axis=1)
    valid_direction = np.isfinite(reward_distance) & (reward_distance > 0)
    unit_reward = np.full_like(toward_reward, np.nan)
    unit_reward[valid_direction] = (
        toward_reward[valid_direction] / reward_distance[valid_direction, None]
    )
    unit_perpendicular = np.column_stack([-unit_reward[:, 1], unit_reward[:, 0]])
    events["predicted_x_px"] = no_reward_prediction[:, 0]
    events["predicted_y_px"] = no_reward_prediction[:, 1]
    events["reward_pull_deg"] = np.sum(residual * unit_reward, axis=1) / px_per_degree
    events["perpendicular_residual_deg"] = (
        np.sum(residual * unit_perpendicular, axis=1) / px_per_degree
    )
    events = events.loc[
        np.isfinite(events["reward_pull_deg"])
        & np.isfinite(events["perpendicular_residual_deg"])
    ].reset_index(drop=True)
    if events.empty:
        raise ValueError("No finite reward-pull residuals were available")

    regression = _reward_pull_regression(events)
    trial_values = events["trial"].drop_duplicates().to_numpy(dtype=int)
    bootstrap_mean = np.empty(int(n_bootstrap), dtype=float)
    bootstrap_slope = np.empty(int(n_bootstrap), dtype=float)
    rng = np.random.default_rng(int(seed) + 1)
    by_trial = {trial: events.loc[events["trial"] == trial] for trial in trial_values}
    for iteration in range(int(n_bootstrap)):
        sampled = rng.choice(trial_values, size=len(trial_values), replace=True)
        sample = pd.concat(
            [by_trial[trial].assign(_bootstrap_trial=index)
             for index, trial in enumerate(sampled)],
            ignore_index=True,
        )
        # Keep resampled copies as distinct regression clusters/identities.
        sample["trial"] = sample["_bootstrap_trial"]
        bootstrap_mean[iteration] = sample["reward_pull_deg"].mean()
        try:
            bootstrap_slope[iteration] = _reward_pull_regression(sample)[
                "reward_evidence_slope_deg_per_sd"
            ]
        except (ValueError, np.linalg.LinAlgError):
            bootstrap_slope[iteration] = np.nan

    evidence = np.log1p(events["reward_count_before"].to_numpy(dtype=float))
    edges = np.unique(np.quantile(
        evidence, np.linspace(0, 1, int(n_evidence_bins) + 1)
    ))
    if edges.size < 3:
        edges = np.linspace(np.nanmin(evidence), np.nanmax(evidence) + 1e-9, 3)
    events["evidence_bin"] = pd.cut(
        evidence, bins=edges, include_lowest=True, duplicates="drop"
    )
    trial_bin = events.groupby(
        ["trial", "evidence_bin"], observed=True
    ).agg(
        reward_count_before=("reward_count_before", "mean"),
        reward_pull_deg=("reward_pull_deg", "mean"),
        n_saccades=("reward_pull_deg", "size"),
    ).reset_index()
    binned = trial_bin.groupby("evidence_bin", observed=True).agg(
        reward_count_before=("reward_count_before", "mean"),
        reward_pull_deg=("reward_pull_deg", "mean"),
        reward_pull_sd=("reward_pull_deg", "std"),
        n_trials=("trial", "nunique"),
        n_saccades=("n_saccades", "sum"),
    ).reset_index()
    binned["reward_pull_sem"] = (
        binned["reward_pull_sd"] / np.sqrt(binned["n_trials"])
    )
    binned["reward_pull_ci_low"] = (
        binned["reward_pull_deg"] - 1.96 * binned["reward_pull_sem"]
    )
    binned["reward_pull_ci_high"] = (
        binned["reward_pull_deg"] + 1.96 * binned["reward_pull_sem"]
    )
    mean_pull = float(events["reward_pull_deg"].mean())
    summary = pd.DataFrame([{
        "n_saccades": int(len(events)),
        "n_trials": int(events["trial"].nunique()),
        "mean_reward_pull_deg": mean_pull,
        "mean_reward_pull_ci_low": float(np.nanquantile(bootstrap_mean, 0.025)),
        "mean_reward_pull_ci_high": float(np.nanquantile(bootstrap_mean, 0.975)),
        "evidence_slope_deg_per_sd": regression[
            "reward_evidence_slope_deg_per_sd"
        ],
        "evidence_slope_ci_low": float(np.nanquantile(bootstrap_slope, 0.025)),
        "evidence_slope_ci_high": float(np.nanquantile(bootstrap_slope, 0.975)),
        "descriptive_regression_r2": regression["r_squared"],
        "median_oof_motor_gain": float(np.nanmedian(events["motor_gain_oof"])),
        "sampling_note": "30-Hz step-sampled saccade-like transitions",
    }])
    return {
        "events": events,
        "binned": binned,
        "summary": summary,
        "regression": regression,
        "bootstrap_mean_reward_pull": bootstrap_mean,
        "bootstrap_evidence_slope": bootstrap_slope,
        "px_per_degree": float(px_per_degree),
        "options": {
            "detector": detector,
            "detector_sampling": "explicit legacy step-sampled pilot, not native REMoDNaV",
            "hard_state_probability": float(hard_state_probability),
            "latency_spread_ms": float(latency_spread_ms),
            "latency_gaussian_sd_ms": float(latency_spread_ms) / 2.0,
            "speed_threshold_deg_per_sec": float(speed_threshold_deg_per_sec),
            "min_amplitude_deg": float(min_amplitude_deg),
            "max_saccade_duration_sec": float(max_saccade_duration_sec),
            "min_direction_cosine": float(min_direction_cosine),
            "n_gain_folds": int(n_gain_folds),
        },
    }


def plot_saccade_reward_pull(diagnostic):
    """Plot reward-directed endpoint bias and its reward-evidence trend."""
    events = diagnostic["events"]
    binned = diagnostic["binned"]
    summary = diagnostic["summary"].iloc[0]
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    trial_means = events.groupby("trial")[
        ["reward_pull_deg", "perpendicular_residual_deg"]
    ].mean()
    rng = np.random.default_rng(17)
    for index, column in enumerate([
        "reward_pull_deg", "perpendicular_residual_deg"
    ]):
        values = trial_means[column].to_numpy(dtype=float)
        axes[0].scatter(
            index + rng.uniform(-0.10, 0.10, len(values)), values,
            s=13, alpha=0.28, color=("#8c2d04" if index == 0 else "#636363"),
        )
        axes[0].errorbar(
            index, np.nanmean(values),
            yerr=1.96 * np.nanstd(values, ddof=1) / np.sqrt(np.sum(np.isfinite(values))),
            fmt="o", ms=8, capsize=4, color="black", zorder=4,
        )
    axes[0].axhline(0, color="black", ls="--", lw=1)
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["toward reward", "perpendicular control"],
        ylabel="out-of-fold endpoint residual (deg)",
        title="Residual saccade endpoint bias",
    )

    x = binned["reward_count_before"].to_numpy(dtype=float)
    y = binned["reward_pull_deg"].to_numpy(dtype=float)
    low = binned["reward_pull_ci_low"].to_numpy(dtype=float)
    high = binned["reward_pull_ci_high"].to_numpy(dtype=float)
    axes[1].fill_between(x, low, high, color="#756bb1", alpha=0.20)
    axes[1].plot(x, y, "o-", color="#54278f", lw=2, ms=5)
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set(
        xlabel="session reward releases before saccade (bin mean)",
        ylabel="reward-directed residual (deg)",
        title=(
            "Reward attraction over accumulated evidence\n"
            f"slope={summary.evidence_slope_deg_per_sd:+.3f} deg/SD "
            f"[{summary.evidence_slope_ci_low:+.3f}, "
            f"{summary.evidence_slope_ci_high:+.3f}]"
        ),
    )
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle(
        f"Target-directed reward pull: n={int(summary.n_saccades)} transitions, "
        f"{int(summary.n_trials)} trials; 30-Hz pilot",
        fontsize=12,
    )
    return figure, axes


def _fit_reward_pull_vector_baseline(table, feature_names, ridge):
    """Fit shared x/y vector coefficients without a spatial intercept."""
    n_rows = len(table)
    design = np.empty((2 * n_rows, len(feature_names)), dtype=float)
    response = np.empty(2 * n_rows, dtype=float)
    for column, name in enumerate(feature_names):
        design[0::2, column] = table[f"{name}_x_px"].to_numpy(dtype=float)
        design[1::2, column] = table[f"{name}_y_px"].to_numpy(dtype=float)
    response[0::2] = table["gaze_dx_px"].to_numpy(dtype=float)
    response[1::2] = table["gaze_dy_px"].to_numpy(dtype=float)
    valid = np.isfinite(response) & np.all(np.isfinite(design), axis=1)
    design = design[valid]
    response = response[valid]
    if len(response) <= len(feature_names):
        raise ValueError("Too few transitions for the spatial movement baseline")
    scale = np.sqrt(np.mean(design ** 2, axis=0))
    scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
    standardized = design / scale
    penalty = float(ridge) * np.eye(len(feature_names))
    coefficients_standardized = np.linalg.solve(
        standardized.T @ standardized + penalty,
        standardized.T @ response,
    )
    return coefficients_standardized / scale


def _predict_reward_pull_vector_baseline(table, feature_names, coefficients):
    coefficients = np.asarray(coefficients, dtype=float)
    prediction = np.zeros((len(table), 2), dtype=float)
    for coefficient, name in zip(coefficients, feature_names):
        prediction[:, 0] += coefficient * table[
            f"{name}_x_px"
        ].to_numpy(dtype=float)
        prediction[:, 1] += coefficient * table[
            f"{name}_y_px"
        ].to_numpy(dtype=float)
    return prediction


def build_all_transition_reward_pull_diagnostic(
    value_session,
    *,
    detector="remodnav",
    remodnav_settings=None,
    latency_spread_ms=25.0,
    nontracking_probability_threshold=0.5,
    max_gap_sec=0.075,
    speed_threshold_deg_per_sec=30.0,
    min_saccade_amplitude_deg=1.0,
    max_saccade_duration_sec=0.20,
    n_folds=5,
    ridge=1e-3,
    min_stratum_steps=250,
    n_evidence_bins=8,
    n_bootstrap=1000,
    seed=2026,
):
    """Estimate reward-directed residual movement for all detected saccades.

    The neutral movement baseline is trained on every valid gaze transition,
    out of fold by trial. It contains
    separate probability-weighted vectors toward TLeft and TRight, the target
    midpoint, the screen center, and previous gaze displacement. Target
    positions are Gaussian-averaged around the fitted sensorimotor latency.
    Whenever enough training data exist, coefficients are estimated separately
    by difficulty condition and prior-step tracking/nontracking state.

    Consecutive high-speed transitions are then collapsed into saccade-like
    events. State grouping uses the *previous* step's filtered/nontracking
    probability at saccade onset, so the saccade does not assign itself to a
    group. Reported reward pull is therefore in degrees per saccade.
    """
    detector = _require_legacy_step_saccades(detector, remodnav_settings)
    steps = value_session["steps"].copy()
    required = {
        "trial", "step", "gaze_t_rel_sec", "gaze_x_px", "gaze_y_px",
        "choice_p_left", "choice_p_right", "choice_p_nontracking",
        "sm3_sensorimotor_latency_ms", "t_left_x_px", "t_left_y_px",
        "t_right_x_px", "t_right_y_px", "reward_center_x_px",
        "reward_center_y_px", "reward_sigma_px", "reward_sigma_deg",
        "background_noise", "target_visibility", "step_onset_abs",
        "reward_event_count_in_step",
    }
    missing = required.difference(steps.columns)
    if missing:
        raise ValueError(
            "value_session is missing all-transition fields: "
            + ", ".join(sorted(missing))
        )
    px_per_degree = np.nanmedian(
        steps["reward_sigma_px"].to_numpy(dtype=float)
        / steps["reward_sigma_deg"].to_numpy(dtype=float)
    )
    if not np.isfinite(px_per_degree) or px_per_degree <= 0:
        raise ValueError("Could not determine pixels per visual degree")
    spread_sec = float(latency_spread_ms) / 1000.0
    if not np.isfinite(spread_sec) or spread_sec <= 0:
        raise ValueError("latency_spread_ms must be finite and positive")
    gaussian_sd_sec = spread_sec / 2.0
    screen_rect = np.asarray(
        rewlearn._screen_rect(value_session["ex"]), dtype=float
    ).reshape(-1)
    if screen_rect.size < 4 or not np.all(np.isfinite(screen_rect[:4])):
        raise ValueError("Could not resolve the experiment screen rectangle")
    screen_center = np.asarray([
        (screen_rect[0] + screen_rect[2]) / 2.0,
        (screen_rect[1] + screen_rect[3]) / 2.0,
    ])
    chronological = steps.sort_values(
        ["step_onset_abs", "trial", "step"], kind="stable"
    )
    reward_event_count = np.nan_to_num(
        chronological["reward_event_count_in_step"].to_numpy(dtype=float),
        nan=0.0,
    )
    steps["_session_reward_count_before"] = pd.Series(
        np.r_[0.0, np.cumsum(reward_event_count)[:-1]],
        index=chronological.index,
    ).reindex(steps.index).to_numpy(dtype=float)

    rows = []
    for trial, group in steps.groupby("trial", sort=True):
        group = group.sort_values("gaze_t_rel_sec", kind="stable").reset_index()
        time = group["gaze_t_rel_sec"].to_numpy(dtype=float)
        gaze = group[["gaze_x_px", "gaze_y_px"]].to_numpy(dtype=float)
        left = group[["t_left_x_px", "t_left_y_px"]].to_numpy(dtype=float)
        right = group[["t_right_x_px", "t_right_y_px"]].to_numpy(dtype=float)
        reward = group[[
            "reward_center_x_px", "reward_center_y_px"
        ]].to_numpy(dtype=float)
        p_left = group["choice_p_left"].to_numpy(dtype=float)
        p_right = group["choice_p_right"].to_numpy(dtype=float)
        p_nontracking = group["choice_p_nontracking"].to_numpy(dtype=float)
        latency_ms = group["sm3_sensorimotor_latency_ms"].to_numpy(dtype=float)
        background = group["background_noise"].to_numpy(dtype=float)
        visibility = group["target_visibility"].to_numpy(dtype=float)
        reward_count_before = group[
            "_session_reward_count_before"
        ].to_numpy(dtype=float)
        step_number = group["step"].to_numpy(dtype=int)
        for index in range(1, len(group)):
            dt = time[index] - time[index - 1]
            if (
                not np.isfinite(dt) or dt <= 0 or dt > float(max_gap_sec)
                or not np.all(np.isfinite(gaze[index - 1:index + 1]))
                or not np.all(np.isfinite(reward[index]))
                or not np.isfinite(latency_ms[index])
                or not np.all(np.isfinite([
                    p_left[index - 1], p_right[index - 1],
                    p_nontracking[index - 1],
                ]))
            ):
                continue
            center_time = time[index] - latency_ms[index] / 1000.0
            start = int(np.searchsorted(
                time, center_time - spread_sec, side="left"
            ))
            stop = int(np.searchsorted(
                time, min(center_time + spread_sec, time[index]), side="right"
            ))
            if stop <= start:
                continue
            candidate_time = time[start:stop]
            weights = np.exp(-0.5 * (
                (candidate_time - center_time) / gaussian_sd_sec
            ) ** 2)
            valid_targets = (
                np.all(np.isfinite(left[start:stop]), axis=1)
                & np.all(np.isfinite(right[start:stop]), axis=1)
            )
            if not np.any(valid_targets):
                continue
            target_left = np.average(
                left[start:stop][valid_targets], axis=0,
                weights=weights[valid_targets],
            )
            target_right = np.average(
                right[start:stop][valid_targets], axis=0,
                weights=weights[valid_targets],
            )
            gaze_start = gaze[index - 1]
            gaze_delta = gaze[index] - gaze_start
            previous_delta = (
                gaze[index - 1] - gaze[index - 2]
                if index >= 2 and np.all(np.isfinite(gaze[index - 2]))
                else np.zeros(2)
            )
            tracking_state = (
                "nontracking"
                if p_nontracking[index - 1]
                >= float(nontracking_probability_threshold)
                else "tracking"
            )
            left_vector = p_left[index - 1] * (target_left - gaze_start)
            right_vector = p_right[index - 1] * (target_right - gaze_start)
            midpoint_vector = (
                0.5 * (target_left + target_right) - gaze_start
            )
            center_vector = screen_center - gaze_start
            reward_vector = reward[index] - gaze_start
            reward_distance = np.linalg.norm(reward_vector)
            if not np.isfinite(reward_distance) or reward_distance <= 0:
                continue
            rows.append({
                "trial": int(trial), "step": int(step_number[index]),
                "dt_sec": float(dt),
                "background_noise": float(background[index]),
                "target_visibility": float(visibility[index]),
                "reward_count_before": float(reward_count_before[index]),
                "state_group": tracking_state,
                "prior_p_left": float(p_left[index - 1]),
                "prior_p_right": float(p_right[index - 1]),
                "prior_p_nontracking": float(p_nontracking[index - 1]),
                "gaze_dx_px": float(gaze_delta[0]),
                "gaze_dy_px": float(gaze_delta[1]),
                "left_state_x_px": float(left_vector[0]),
                "left_state_y_px": float(left_vector[1]),
                "right_state_x_px": float(right_vector[0]),
                "right_state_y_px": float(right_vector[1]),
                "target_midpoint_x_px": float(midpoint_vector[0]),
                "target_midpoint_y_px": float(midpoint_vector[1]),
                "screen_center_x_px": float(center_vector[0]),
                "screen_center_y_px": float(center_vector[1]),
                "previous_movement_x_px": float(previous_delta[0]),
                "previous_movement_y_px": float(previous_delta[1]),
                "reward_unit_x": float(reward_vector[0] / reward_distance),
                "reward_unit_y": float(reward_vector[1] / reward_distance),
                "step_displacement_deg": float(
                    np.linalg.norm(gaze_delta) / px_per_degree
                ),
                "step_speed_deg_per_sec": float(
                    np.linalg.norm(gaze_delta) / px_per_degree / dt
                ),
                "latency_center_ms": float(latency_ms[index]),
                "latency_window_n_steps": int(stop - start),
            })
    transitions = pd.DataFrame(rows)
    if transitions.empty:
        raise ValueError("No valid consecutive gaze transitions were available")

    feature_names = (
        "left_state", "right_state", "target_midpoint",
        "screen_center", "previous_movement",
    )
    trials = transitions["trial"].drop_duplicates().to_numpy(dtype=int).copy()
    np.random.default_rng(int(seed)).shuffle(trials)
    folds = np.array_split(trials, min(int(n_folds), len(trials)))
    prediction = np.full((len(transitions), 2), np.nan)
    fold_rows = []
    strata_columns = ["background_noise", "target_visibility", "state_group"]
    for fold_number, test_trials in enumerate(folds, start=1):
        test = transitions["trial"].isin(test_trials)
        train = ~test
        global_coefficients = _fit_reward_pull_vector_baseline(
            transitions.loc[train], feature_names, ridge
        )
        stratum_coefficients = {}
        for stratum, subset in transitions.loc[train].groupby(strata_columns):
            if len(subset) >= int(min_stratum_steps):
                stratum_coefficients[tuple(stratum)] = (
                    _fit_reward_pull_vector_baseline(
                        subset, feature_names, ridge
                    )
                )
        for stratum, subset in transitions.loc[test].groupby(strata_columns):
            indices = subset.index.to_numpy(dtype=int)
            coefficients = stratum_coefficients.get(
                tuple(stratum), global_coefficients
            )
            prediction[indices] = _predict_reward_pull_vector_baseline(
                subset, feature_names, coefficients
            )
        for name, coefficient in zip(feature_names, global_coefficients):
            fold_rows.append({
                "fold": fold_number, "scope": "global",
                "predictor": name, "coefficient": float(coefficient),
            })
    observed = transitions[["gaze_dx_px", "gaze_dy_px"]].to_numpy(dtype=float)
    residual = observed - prediction
    reward_unit = transitions[["reward_unit_x", "reward_unit_y"]].to_numpy(
        dtype=float
    )
    perpendicular_unit = np.column_stack([-reward_unit[:, 1], reward_unit[:, 0]])
    transitions["predicted_dx_px"] = prediction[:, 0]
    transitions["predicted_dy_px"] = prediction[:, 1]
    transitions["residual_dx_px"] = residual[:, 0]
    transitions["residual_dy_px"] = residual[:, 1]
    transitions["reward_pull_deg"] = (
        np.sum(residual * reward_unit, axis=1) / px_per_degree
    )
    transitions["perpendicular_residual_deg"] = (
        np.sum(residual * perpendicular_unit, axis=1) / px_per_degree
    )
    transitions = transitions.loc[
        np.isfinite(transitions["reward_pull_deg"])
        & np.isfinite(transitions["perpendicular_residual_deg"])
    ].reset_index(drop=True)

    saccade_rows = []
    for trial, group in transitions.groupby("trial", sort=True):
        group = group.sort_values("step", kind="stable").reset_index(drop=True)
        candidate = (
            group["step_speed_deg_per_sec"].to_numpy(dtype=float)
            >= float(speed_threshold_deg_per_sec)
        )
        runs = []
        current = []
        previous_step = None
        for local_index, is_candidate in enumerate(candidate):
            step = int(group.iloc[local_index]["step"])
            continues = (
                current and previous_step is not None
                and step == previous_step + 1
            )
            if is_candidate:
                if current and not continues:
                    runs.append(current)
                    current = []
                current.append(local_index)
                previous_step = step
            else:
                if current:
                    runs.append(current)
                    current = []
                previous_step = None
        if current:
            runs.append(current)

        for saccade_number, run in enumerate(runs, start=1):
            event = group.iloc[run]
            duration = float(event["dt_sec"].sum())
            observed_vector = event[[
                "gaze_dx_px", "gaze_dy_px"
            ]].sum().to_numpy(dtype=float)
            amplitude_deg = float(
                np.linalg.norm(observed_vector) / px_per_degree
            )
            if (
                not np.isfinite(duration) or duration <= 0
                or duration > float(max_saccade_duration_sec)
                or not np.isfinite(amplitude_deg)
                or amplitude_deg < float(min_saccade_amplitude_deg)
            ):
                continue
            residual_vector = event[[
                "residual_dx_px", "residual_dy_px"
            ]].sum().to_numpy(dtype=float)
            first = event.iloc[0]
            reward_direction = np.asarray([
                first["reward_unit_x"], first["reward_unit_y"]
            ], dtype=float)
            perpendicular_direction = np.asarray([
                -reward_direction[1], reward_direction[0]
            ])
            saccade_rows.append({
                "trial": int(trial),
                "saccade_number": int(saccade_number),
                "start_step": int(event.iloc[0]["step"] - 1),
                "end_step": int(event.iloc[-1]["step"]),
                "n_transition_steps": int(len(event)),
                "duration_sec": duration,
                "saccade_amplitude_deg": amplitude_deg,
                "state_group": str(first["state_group"]),
                "prior_p_nontracking": float(first["prior_p_nontracking"]),
                "background_noise": float(first["background_noise"]),
                "target_visibility": float(first["target_visibility"]),
                "reward_count_before": float(first["reward_count_before"]),
                "reward_pull_deg": float(
                    np.dot(residual_vector, reward_direction) / px_per_degree
                ),
                "perpendicular_residual_deg": float(
                    np.dot(residual_vector, perpendicular_direction)
                    / px_per_degree
                ),
            })
    saccades = pd.DataFrame(saccade_rows)
    if saccades.empty:
        raise ValueError("No saccade-like events passed the all-state criteria")

    rng = np.random.default_rng(int(seed) + 1)
    summary_rows = []
    bootstrap = {}
    bootstrap_evidence_slope = {}
    evidence_rows = []
    log_evidence = np.log1p(
        saccades["reward_count_before"].to_numpy(dtype=float)
    )
    evidence_edges = np.unique(np.quantile(
        log_evidence, np.linspace(0, 1, int(n_evidence_bins) + 1)
    ))
    if evidence_edges.size < 3:
        evidence_edges = np.linspace(
            np.nanmin(log_evidence), np.nanmax(log_evidence) + 1e-9, 3
        )
    saccades["evidence_bin"] = pd.cut(
        log_evidence, bins=evidence_edges, include_lowest=True,
        duplicates="drop",
    )
    selections = {
        "all": np.ones(len(saccades), dtype=bool),
        "tracking": saccades["state_group"].eq("tracking").to_numpy(),
        "nontracking": saccades["state_group"].eq("nontracking").to_numpy(),
    }
    for label, selected in selections.items():
        subset = saccades.loc[selected]
        trial_means = subset.groupby("trial")[[
            "reward_pull_deg", "perpendicular_residual_deg"
        ]].mean()
        trial_array = trial_means.to_numpy(dtype=float)
        if len(trial_array) == 0:
            continue
        boot = np.empty((int(n_bootstrap), 2), dtype=float)
        for iteration in range(int(n_bootstrap)):
            sampled = rng.integers(0, len(trial_array), size=len(trial_array))
            boot[iteration] = np.nanmean(trial_array[sampled], axis=0)
        bootstrap[label] = boot
        trial_evidence = subset.groupby("trial").agg(
            reward_pull_deg=("reward_pull_deg", "mean"),
            reward_count_before=("reward_count_before", "mean"),
        ).reset_index()
        evidence_x = np.log1p(
            trial_evidence["reward_count_before"].to_numpy(dtype=float)
        )
        evidence_sd = np.nanstd(evidence_x)
        evidence_z = (
            (evidence_x - np.nanmean(evidence_x)) / evidence_sd
            if np.isfinite(evidence_sd) and evidence_sd > 0
            else np.zeros_like(evidence_x)
        )
        evidence_y = trial_evidence["reward_pull_deg"].to_numpy(dtype=float)
        slope = float(np.linalg.lstsq(
            np.column_stack([np.ones(len(evidence_z)), evidence_z]),
            evidence_y, rcond=None,
        )[0][1])
        slope_boot = np.empty(int(n_bootstrap), dtype=float)
        for iteration in range(int(n_bootstrap)):
            sampled = rng.integers(
                0, len(trial_evidence), size=len(trial_evidence)
            )
            sampled_x = evidence_z[sampled]
            sampled_y = evidence_y[sampled]
            slope_boot[iteration] = np.linalg.lstsq(
                np.column_stack([np.ones(len(sampled_x)), sampled_x]),
                sampled_y, rcond=None,
            )[0][1]
        bootstrap_evidence_slope[label] = slope_boot

        trial_bin = subset.groupby(
            ["trial", "evidence_bin"], observed=True
        ).agg(
            reward_count_before=("reward_count_before", "mean"),
            reward_pull_deg=("reward_pull_deg", "mean"),
            n_saccades=("reward_pull_deg", "size"),
        ).reset_index()
        for evidence_bin, values in trial_bin.groupby(
            "evidence_bin", observed=True
        ):
            pull = values["reward_pull_deg"].to_numpy(dtype=float)
            sem = (
                np.nanstd(pull, ddof=1) / np.sqrt(np.sum(np.isfinite(pull)))
                if np.sum(np.isfinite(pull)) > 1 else np.nan
            )
            mean_pull = float(np.nanmean(pull))
            evidence_rows.append({
                "period": label,
                "evidence_bin": evidence_bin,
                "reward_count_before": float(
                    values["reward_count_before"].mean()
                ),
                "reward_pull_deg_per_saccade": mean_pull,
                "reward_pull_ci_low": mean_pull - 1.96 * sem,
                "reward_pull_ci_high": mean_pull + 1.96 * sem,
                "n_trials": int(values["trial"].nunique()),
                "n_saccades": int(values["n_saccades"].sum()),
            })
        summary_rows.append({
            "period": label,
            "n_saccades": int(len(subset)),
            "n_trials": int(subset["trial"].nunique()),
            "mean_reward_pull_deg_per_saccade": float(
                trial_means["reward_pull_deg"].mean()
            ),
            "reward_pull_ci_low": float(np.nanquantile(boot[:, 0], 0.025)),
            "reward_pull_ci_high": float(np.nanquantile(boot[:, 0], 0.975)),
            "mean_perpendicular_deg_per_saccade": float(
                trial_means["perpendicular_residual_deg"].mean()
            ),
            "perpendicular_ci_low": float(np.nanquantile(boot[:, 1], 0.025)),
            "perpendicular_ci_high": float(np.nanquantile(boot[:, 1], 0.975)),
            "evidence_slope_deg_per_sd": slope,
            "evidence_slope_ci_low": float(
                np.nanquantile(slope_boot, 0.025)
            ),
            "evidence_slope_ci_high": float(
                np.nanquantile(slope_boot, 0.975)
            ),
        })
    return {
        "transitions": transitions,
        "saccades": saccades,
        "summary": pd.DataFrame(summary_rows),
        "baseline_coefficients": pd.DataFrame(fold_rows),
        "bootstrap": bootstrap,
        "bootstrap_evidence_slope": bootstrap_evidence_slope,
        "evidence_binned": pd.DataFrame(evidence_rows),
        "feature_names": feature_names,
        "px_per_degree": float(px_per_degree),
        "options": {
            "detector": detector,
            "detector_sampling": "explicit legacy step-sampled pilot, not native REMoDNaV",
            "latency_spread_ms": float(latency_spread_ms),
            "latency_gaussian_sd_ms": float(latency_spread_ms) / 2.0,
            "nontracking_probability_threshold": float(
                nontracking_probability_threshold
            ),
            "max_gap_sec": float(max_gap_sec),
            "speed_threshold_deg_per_sec": float(
                speed_threshold_deg_per_sec
            ),
            "min_saccade_amplitude_deg": float(min_saccade_amplitude_deg),
            "max_saccade_duration_sec": float(max_saccade_duration_sec),
            "n_folds": int(n_folds),
            "ridge": float(ridge),
            "n_evidence_bins": int(n_evidence_bins),
        },
    }


def plot_all_transition_reward_pull(diagnostic):
    """Plot reward residual per saccade overall and by prior HMM state."""
    summary = diagnostic["summary"].set_index("period")
    order = [name for name in ("all", "tracking", "nontracking") if name in summary.index]
    figure, axis = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    x = np.arange(len(order), dtype=float)
    reward_mean = summary.loc[
        order, "mean_reward_pull_deg_per_saccade"
    ].to_numpy(float)
    reward_low = summary.loc[order, "reward_pull_ci_low"].to_numpy(float)
    reward_high = summary.loc[order, "reward_pull_ci_high"].to_numpy(float)
    axis.bar(
        x, reward_mean, 0.58, color="#8c2d04", alpha=0.85,
    )
    axis.errorbar(
        x, reward_mean,
        yerr=np.vstack([reward_mean - reward_low, reward_high - reward_mean]),
        fmt="none", ecolor="black", capsize=4, lw=1.2,
    )
    labels = [
        f"{name}\n{int(summary.loc[name, 'n_saccades']):,} saccades"
        for name in order
    ]
    axis.axhline(0, color="black", ls="--", lw=1)
    axis.set(
        xticks=x, xticklabels=labels,
        ylabel="reward-directed residual (deg / saccade)",
        title="Reward-directed residual for all detected saccades",
    )
    axis.grid(axis="y", alpha=0.2)
    return figure, axis


def plot_all_transition_reward_pull_by_evidence(diagnostic):
    """Plot residual reward pull over cumulative session reward evidence."""
    binned = diagnostic["evidence_binned"]
    summary = diagnostic["summary"].set_index("period")
    colors = {
        "all": "#252525", "tracking": "#2b8cbe",
        "nontracking": "#e6550d",
    }
    periods = [
        period for period in ("all", "tracking", "nontracking")
        if period in summary.index
    ]
    figure, axes = plt.subplots(
        1, len(periods), figsize=(4.8 * len(periods), 4.5),
        sharex=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, period in zip(axes, periods):
        current = binned.loc[binned["period"] == period].sort_values(
            "reward_count_before"
        )
        if current.empty:
            continue
        color = colors[period]
        x = current["reward_count_before"].to_numpy(dtype=float)
        y = current["reward_pull_deg_per_saccade"].to_numpy(dtype=float)
        low = current["reward_pull_ci_low"].to_numpy(dtype=float)
        high = current["reward_pull_ci_high"].to_numpy(dtype=float)
        slope = summary.loc[period, "evidence_slope_deg_per_sd"]
        slope_low = summary.loc[period, "evidence_slope_ci_low"]
        slope_high = summary.loc[period, "evidence_slope_ci_high"]
        axis.fill_between(x, low, high, color=color, alpha=0.10)
        axis.plot(
            x, y, marker="o", color=color, lw=2, ms=5,
        )
        axis.axhline(0, color="black", ls=":", lw=1)
        axis.set(
            xlabel="prior session reward releases",
            ylabel="reward-directed residual (deg / saccade)",
            title=(
                f"{period}\n"
                f"slope {slope:+.3f} [{slope_low:+.3f}, "
                f"{slope_high:+.3f}] deg/SD"
            ),
        )
        axis.grid(alpha=0.2)
    figure.suptitle(
        "Does reward-directed gaze pull increase with accumulated evidence?\n"
        "Panels use independent y-axis scales",
        fontsize=12,
    )
    return figure, axes


def build_reward_pull_by_belief_error(
    reward_pull_diagnostic,
    belief_models,
    *,
    n_bins=8,
    n_bootstrap=1000,
    seed=2026,
):
    """Relate reward pull per saccade to each model's center-belief error.

    Belief error is the Euclidean distance between the causal grid-MAP reward
    center at saccade onset and the task's true reward center. The same
    out-of-fold reward-pull residual is used for every learner, so only the
    x-axis changes across models.
    """
    saccades = reward_pull_diagnostic["saccades"].copy()
    px_per_degree = float(reward_pull_diagnostic["px_per_degree"])
    required_saccade = {"trial", "start_step", "reward_pull_deg"}
    missing = required_saccade.difference(saccades.columns)
    if missing:
        raise ValueError(
            "reward-pull saccades are missing: " + ", ".join(sorted(missing))
        )
    model_order = (
        "no_learning", "ideal_observer", "rescorla_wagner"
    )
    missing_models = [name for name in model_order if name not in belief_models]
    if missing_models:
        raise ValueError(
            "belief_models is missing: " + ", ".join(missing_models)
        )
    aligned_tables = {}
    binned_rows = []
    summary_rows = []
    bootstrap_slopes = {}
    rng = np.random.default_rng(int(seed))
    for model_name in model_order:
        model_steps = belief_models[model_name]["steps"]
        required_steps = {
            "trial", "step", "belief_map_x_px", "belief_map_y_px",
            "reward_center_x_px", "reward_center_y_px",
        }
        missing_steps = required_steps.difference(model_steps.columns)
        if missing_steps:
            raise ValueError(
                f"{model_name} belief steps are missing: "
                + ", ".join(sorted(missing_steps))
            )
        belief = model_steps[list(required_steps)].copy().rename(
            columns={"step": "start_step"}
        )
        belief = belief.drop_duplicates(["trial", "start_step"])
        aligned = saccades.merge(
            belief, on=["trial", "start_step"], how="inner",
            validate="many_to_one",
        )
        belief_xy = aligned[[
            "belief_map_x_px", "belief_map_y_px"
        ]].to_numpy(dtype=float)
        true_xy = aligned[[
            "reward_center_x_px", "reward_center_y_px"
        ]].to_numpy(dtype=float)
        aligned["belief_map_error_deg"] = (
            np.linalg.norm(belief_xy - true_xy, axis=1) / px_per_degree
        )
        aligned = aligned.loc[
            np.isfinite(aligned["belief_map_error_deg"])
            & np.isfinite(aligned["reward_pull_deg"])
        ].reset_index(drop=True)
        if aligned.empty:
            raise ValueError(f"No saccades aligned to {model_name} beliefs")
        aligned["model"] = model_name
        aligned_tables[model_name] = aligned

        error = aligned["belief_map_error_deg"].to_numpy(dtype=float)
        unique_error = np.unique(np.round(error, decimals=10))
        if unique_error.size < 2:
            aligned["belief_error_bin"] = "constant"
        else:
            edges = np.unique(np.quantile(
                error, np.linspace(0, 1, int(n_bins) + 1)
            ))
            if edges.size < 3:
                edges = np.linspace(np.nanmin(error), np.nanmax(error), 3)
            aligned["belief_error_bin"] = pd.cut(
                error, bins=edges, include_lowest=True, duplicates="drop"
            )
        trial_bin = aligned.groupby(
            ["trial", "belief_error_bin"], observed=True
        ).agg(
            belief_map_error_deg=("belief_map_error_deg", "mean"),
            reward_pull_deg=("reward_pull_deg", "mean"),
            n_saccades=("reward_pull_deg", "size"),
        ).reset_index()
        for belief_bin, values in trial_bin.groupby(
            "belief_error_bin", observed=True
        ):
            pull = values["reward_pull_deg"].to_numpy(dtype=float)
            n_finite = np.sum(np.isfinite(pull))
            sem = (
                np.nanstd(pull, ddof=1) / np.sqrt(n_finite)
                if n_finite > 1 else np.nan
            )
            mean_pull = float(np.nanmean(pull))
            binned_rows.append({
                "model": model_name,
                "belief_error_bin": belief_bin,
                "belief_map_error_deg": float(
                    values["belief_map_error_deg"].mean()
                ),
                "reward_pull_deg_per_saccade": mean_pull,
                "reward_pull_ci_low": mean_pull - 1.96 * sem,
                "reward_pull_ci_high": mean_pull + 1.96 * sem,
                "n_trials": int(values["trial"].nunique()),
                "n_saccades": int(values["n_saccades"].sum()),
            })

        error_sd = np.nanstd(error)
        if not np.isfinite(error_sd) or error_sd <= 1e-10:
            slope = slope_low = slope_high = np.nan
            bootstrap_slopes[model_name] = np.full(int(n_bootstrap), np.nan)
        else:
            error_z = (error - np.nanmean(error)) / error_sd
            pull = aligned["reward_pull_deg"].to_numpy(dtype=float)
            slope = float(np.linalg.lstsq(
                np.column_stack([np.ones(len(error_z)), error_z]),
                pull, rcond=None,
            )[0][1])
            trial_values = aligned["trial"].drop_duplicates().to_numpy(int)
            by_trial = {
                trial: aligned.index[aligned["trial"] == trial].to_numpy()
                for trial in trial_values
            }
            slope_boot = np.empty(int(n_bootstrap), dtype=float)
            for iteration in range(int(n_bootstrap)):
                sampled_trials = rng.choice(
                    trial_values, size=len(trial_values), replace=True
                )
                sampled_indices = np.concatenate([
                    by_trial[trial] for trial in sampled_trials
                ])
                sampled_x = error_z[sampled_indices]
                sampled_y = pull[sampled_indices]
                if np.nanstd(sampled_x) < 0.05:
                    slope_boot[iteration] = np.nan
                else:
                    slope_boot[iteration] = np.linalg.lstsq(
                        np.column_stack([
                            np.ones(len(sampled_x)), sampled_x
                        ]), sampled_y, rcond=None,
                    )[0][1]
            bootstrap_slopes[model_name] = slope_boot
            slope_low = float(np.nanquantile(slope_boot, 0.025))
            slope_high = float(np.nanquantile(slope_boot, 0.975))
        summary_rows.append({
            "model": model_name,
            "n_saccades": int(len(aligned)),
            "n_trials": int(aligned["trial"].nunique()),
            "mean_belief_map_error_deg": float(np.nanmean(error)),
            "belief_error_sd_deg": float(np.nanstd(error)),
            "pull_slope_deg_per_error_sd": slope,
            "slope_ci_low": slope_low,
            "slope_ci_high": slope_high,
        })
    return {
        "aligned": pd.concat(aligned_tables.values(), ignore_index=True),
        "binned": pd.DataFrame(binned_rows),
        "summary": pd.DataFrame(summary_rows),
        "bootstrap_slopes": bootstrap_slopes,
        "model_order": model_order,
        "options": {
            "n_bins": int(n_bins), "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
        },
    }


def plot_reward_pull_by_belief_error(diagnostic):
    """Plot reward pull against posterior reward-center error by learner."""
    binned = diagnostic["binned"]
    summary = diagnostic["summary"].set_index("model")
    model_order = diagnostic["model_order"]
    colors = {
        "no_learning": "#d62728",
        "ideal_observer": "#1f77b4",
        "rescorla_wagner": "#009E73",
    }
    figure, axes = plt.subplots(
        1, len(model_order), figsize=(4.8 * len(model_order), 4.5),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, model_name in zip(axes, model_order):
        current = binned.loc[binned["model"] == model_name].sort_values(
            "belief_map_error_deg"
        )
        x = current["belief_map_error_deg"].to_numpy(dtype=float)
        y = current["reward_pull_deg_per_saccade"].to_numpy(dtype=float)
        low = current["reward_pull_ci_low"].to_numpy(dtype=float)
        high = current["reward_pull_ci_high"].to_numpy(dtype=float)
        axis.fill_between(x, low, high, color=colors[model_name], alpha=0.15)
        axis.plot(x, y, "o-", color=colors[model_name], lw=2, ms=5)
        axis.axhline(0, color="black", ls=":", lw=1)
        slope = summary.loc[model_name, "pull_slope_deg_per_error_sd"]
        if np.isfinite(slope):
            slope_text = (
                f"slope {slope:+.3f} "
                f"[{summary.loc[model_name, 'slope_ci_low']:+.3f}, "
                f"{summary.loc[model_name, 'slope_ci_high']:+.3f}]"
            )
        else:
            slope_text = "constant belief error; slope undefined"
        axis.set(
            xlabel="MAP center error (deg)",
            title=model_name.replace("_", " ") + "\n" + slope_text,
        )
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("reward-directed residual (deg / saccade)")
    figure.suptitle(
        "Reward-directed saccade pull as a function of MAP center error",
        fontsize=12,
    )
    return figure, axes


def plot_value_trial_belief_inspector(
    value_session, model, trial, *, model_label=None,
    show_rewarded_locations=False, figsize=(14.0, 8.5),
):
    """Plot an initial or post-trial belief with trial trajectories."""
    trial = int(trial)
    snapshots = model.get("snapshots", pd.DataFrame()).reset_index(drop=True)
    beliefs = np.asarray(model.get("snapshot_beliefs", []), dtype=float)
    if len(snapshots) == 0 or len(beliefs) != len(snapshots):
        raise ValueError(
            "The selected model does not contain aligned spatial belief snapshots"
        )
    initial_snapshot = trial == 0
    if initial_snapshot:
        matches = snapshots.index[
            snapshots["phase"] == "initial"
        ].to_numpy(dtype=int)
    else:
        matches = snapshots.index[
            (snapshots["trial"].astype(int) == trial)
            & (snapshots["phase"] == "trial_end")
        ].to_numpy(dtype=int)
    if len(matches) != 1:
        raise ValueError(
            "The selected model has no unique initial belief"
            if initial_snapshot else
            f"The selected model has no unique trial-end belief for trial {trial}"
        )
    snapshot_index = int(matches[0])
    snapshot = snapshots.iloc[snapshot_index]
    belief = np.asarray(beliefs[snapshot_index], dtype=float)
    total = float(np.nansum(belief))
    if belief.ndim != 2 or not np.isfinite(total) or total <= 0:
        raise ValueError("The selected spatial belief is invalid")
    belief = belief / total

    steps = value_session["steps"]
    first_trial = int(np.nanmin(steps["trial"].to_numpy(dtype=float)))
    trajectory_trial = first_trial if initial_snapshot else trial
    trial_steps = steps.loc[
        steps["trial"].astype(int) == trajectory_trial
    ].sort_values(["step_onset_abs", "step"], kind="stable")
    if trial_steps.empty:
        raise ValueError(
            f"No trajectory samples were found for trial {trajectory_trial}"
        )
    uses_relative_gaze_time = (
        "gaze_t_rel_sec" in trial_steps
        and np.any(np.isfinite(trial_steps["gaze_t_rel_sec"]))
    )
    if uses_relative_gaze_time:
        time = trial_steps["gaze_t_rel_sec"].to_numpy(dtype=float)
    else:
        time = trial_steps["step_onset_abs"].to_numpy(dtype=float)
        time = time - np.nanmin(time)

    reward_times = np.asarray([], dtype=float)
    events = value_session.get("events", pd.DataFrame())
    if not events.empty and "trial" in events:
        trial_events = events.loc[
            events["trial"].astype(int) == trajectory_trial
        ].copy()
        if not trial_events.empty:
            if (
                uses_relative_gaze_time
                and {"step", "reward_offset_from_step_sec"}.issubset(
                    trial_events.columns
                )
            ):
                step_time = (
                    trial_steps.drop_duplicates("step")
                    .set_index("step")["gaze_t_rel_sec"]
                )
                reward_times = (
                    trial_events["step"].map(step_time).to_numpy(dtype=float)
                    + trial_events[
                        "reward_offset_from_step_sec"
                    ].to_numpy(dtype=float)
                )
            elif uses_relative_gaze_time and "reward_time_trial_sec" in trial_events:
                reward_times = trial_events[
                    "reward_time_trial_sec"
                ].to_numpy(dtype=float)
            elif "reward_time_abs" in trial_events:
                reward_times = (
                    trial_events["reward_time_abs"].to_numpy(dtype=float)
                    - float(np.nanmin(trial_steps["step_onset_abs"]))
                )
            reward_times = np.sort(reward_times[np.isfinite(reward_times)])

    x_axis = np.asarray(model["x_axis_px"], dtype=float)
    y_axis = np.asarray(model["y_axis_px"], dtype=float)
    if belief.shape != (len(y_axis), len(x_axis)):
        raise ValueError("Belief grid shape disagrees with its spatial axes")
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    map_index = int(np.nanargmax(belief))
    map_x = float(grid_x.ravel()[map_index])
    map_y = float(grid_y.ravel()[map_index])
    center_columns = ["reward_center_x_px", "reward_center_y_px"]
    if not set(center_columns).issubset(steps.columns):
        raise ValueError("The loaded session has no true reward-center metadata")
    session_centers = steps.loc[:, center_columns].dropna().to_numpy(dtype=float)
    if len(session_centers) == 0:
        raise ValueError("The loaded session has no finite true reward center")
    true_center = np.median(session_centers, axis=0)
    center_spread = np.max(np.linalg.norm(
        session_centers - true_center[None, :], axis=1
    ))
    if center_spread > 1e-3:
        raise ValueError(
            "The loaded session contains more than one true reward center"
        )
    model_center = model.get("true_center_px")
    if model_center is not None:
        model_center = np.asarray(model_center, dtype=float).reshape(-1)
        if (
            model_center.size >= 2
            and np.all(np.isfinite(model_center[:2]))
            and np.linalg.norm(model_center[:2] - true_center) > 1e-3
        ):
            raise ValueError(
                "The selected model's reward center does not match the "
                "currently loaded session. Rerun that model fit for this "
                "value_session before inspecting it."
            )

    figure = plt.figure(figsize=figsize, constrained_layout=True)
    outer_layout = figure.add_gridspec(
        1, 2, width_ratios=(1.05, 1.45)
    )
    left_layout = outer_layout[0].subgridspec(
        2, 1, height_ratios=(1.0, 1.0)
    )
    right_layout = outer_layout[1].subgridspec(
        3, 1, height_ratios=(1.0, 1.0, 0.12)
    )
    spatial_axis = figure.add_subplot(left_layout[0])
    trajectory_axis = figure.add_subplot(
        left_layout[1], sharex=spatial_axis, sharey=spatial_axis
    )
    x_axis_plot = figure.add_subplot(right_layout[0])
    y_axis_plot = figure.add_subplot(right_layout[1], sharex=x_axis_plot)
    reward_axis = figure.add_subplot(right_layout[2], sharex=x_axis_plot)
    axes = np.asarray(
        [spatial_axis, trajectory_axis, x_axis_plot, y_axis_plot, reward_axis],
        dtype=object,
    )

    field_kind = model.get("parameters", {}).get(
        "spatial_field_kind", "center_belief"
    )
    is_rate_field = field_kind == "reward_rate_field"
    image = spatial_axis.imshow(
        belief,
        extent=[x_axis[0], x_axis[-1], y_axis[-1], y_axis[0]],
        origin="upper", aspect="equal", cmap="magma",
    )
    _plot_map_marker(
        spatial_axis, map_x, map_y,
        label="peak local rate" if is_rate_field else "MAP center",
    )
    if true_center is not None:
        true_center = np.asarray(true_center, dtype=float).reshape(-1)
        if true_center.size >= 2 and np.all(np.isfinite(true_center[:2])):
            _plot_reward_marker(
                spatial_axis, true_center,
                radius_px=_reward_sigma_px(value_session["steps"]),
            )
    if bool(show_rewarded_locations) and not initial_snapshot:
        events = value_session.get("events", pd.DataFrame())
        required = {
            "trial", "gaze_x_px", "gaze_y_px", "t_left_x_px",
            "t_left_y_px", "t_right_x_px", "t_right_y_px",
        }
        if not events.empty and required.issubset(events.columns):
            rewarded = events.loc[events["trial"].astype(int) <= trial]
            gaze = rewarded[["gaze_x_px", "gaze_y_px"]].to_numpy(float)
            left = rewarded[["t_left_x_px", "t_left_y_px"]].to_numpy(float)
            right = rewarded[["t_right_x_px", "t_right_y_px"]].to_numpy(float)
            gaze_valid = np.all(np.isfinite(gaze), axis=1)
            left_valid = np.all(np.isfinite(left), axis=1)
            right_valid = np.all(np.isfinite(right), axis=1)
            locations = np.full_like(left, np.nan)
            locations[left_valid & ~right_valid] = left[
                left_valid & ~right_valid
            ]
            locations[right_valid & ~left_valid] = right[
                right_valid & ~left_valid
            ]
            both = gaze_valid & left_valid & right_valid
            if np.any(both):
                choose_right = (
                    np.linalg.norm(gaze[both]-right[both], axis=1)
                    < np.linalg.norm(gaze[both]-left[both], axis=1)
                )
                both_locations = left[both].copy()
                both_locations[choose_right] = right[both][choose_right]
                locations[both] = both_locations
            valid_locations = np.all(np.isfinite(locations), axis=1)
            if np.any(valid_locations):
                locations = locations[valid_locations]
                spatial_axis.scatter(
                    locations[:, 0], locations[:, 1], s=20,
                    marker="o", facecolor="#56B4E9", edgecolor="black",
                    linewidth=.35, alpha=.55, zorder=6,
                    label=f"rewarded target locations (n={len(locations)})",
                )
    spatial_axis.set(
        xlabel="horizontal position (px)", ylabel="vertical position (px)",
        title=(
            (
                "Initial normalized reward-rate field before trial 1"
                if is_rate_field else "Initial spatial belief before trial 1"
            )
            if initial_snapshot else
            (
                f"Normalized reward-rate field after trial {trial}"
                if is_rate_field else f"Spatial center belief after trial {trial}"
            )
        ),
    )
    spatial_axis.legend(frameon=False, fontsize=8, loc="upper right")
    figure.colorbar(
        image, ax=spatial_axis, shrink=0.78,
        label=(
            "normalized local reward rate"
            if is_rate_field else "normalized center weight"
        ),
    )

    trajectory_specs = (
        ("t_left", "#E69F00", "target left"),
        ("t_right", "#0072B2", "target right"),
        ("gaze", "#009E73", "gaze"),
    )
    for prefix, color, label in trajectory_specs:
        trajectory_axis.plot(
            trial_steps[f"{prefix}_x_px"],
            trial_steps[f"{prefix}_y_px"],
            color=color, lw=1.7 if prefix != "gaze" else 1.4,
            alpha=0.95 if prefix != "gaze" else 0.85, label=label,
        )
        x_axis_plot.plot(
            time, trial_steps[f"{prefix}_x_px"], color=color,
            lw=1.7 if prefix != "gaze" else 1.4,
            alpha=0.95 if prefix != "gaze" else 0.85, label=label,
        )
        y_axis_plot.plot(
            time, trial_steps[f"{prefix}_y_px"], color=color,
            lw=1.7 if prefix != "gaze" else 1.4,
            alpha=0.95 if prefix != "gaze" else 0.85, label=label,
        )
    if true_center is not None and true_center.size >= 2:
        _plot_reward_marker(
            trajectory_axis, true_center,
            radius_px=_reward_sigma_px(value_session["steps"]),
            label="reward center",
        )
        x_axis_plot.axhline(
            true_center[0], color="#00A65A", ls=":", lw=1,
            label="reward center",
        )
        y_axis_plot.axhline(
            true_center[1], color="#00A65A", ls=":", lw=1,
            label="reward center",
        )
    trajectory_axis.set(
        xlabel="horizontal position (px)",
        ylabel="vertical position (px)",
        title=(
            "Trial 1 trajectories (after this initial snapshot)"
            if initial_snapshot else "2D target and gaze trajectories"
        ),
    )
    trajectory_axis.set_aspect("equal", adjustable="box")
    trajectory_axis.grid(alpha=0.2)
    trajectory_axis.legend(frameon=False, fontsize=8, ncol=2)
    x_axis_plot.set(
        ylabel="horizontal position (px)", title="Horizontal trajectory",
    )
    y_axis_plot.set(
        ylabel="vertical position (px; down positive)",
        title="Vertical trajectory",
    )
    y_axis_plot.tick_params(labelbottom=False)
    if reward_times.size:
        reward_axis.eventplot(
            reward_times, orientation="horizontal", lineoffsets=0.5,
            linelengths=0.82, linewidths=1.7, colors="#CC79A7",
        )
    reward_axis.set(
        xlabel="time from trial onset (s)", yticks=[], ylim=(0.0, 1.0),
        ylabel="reward",
    )
    reward_axis.spines[["top", "right", "left"]].set_visible(False)
    reward_axis.grid(False)
    x_axis_plot.legend(frameon=False, fontsize=8, ncol=2)
    for axis in (x_axis_plot, y_axis_plot):
        axis.grid(alpha=0.2)
    if model_label is None:
        model_label = str(model.get("name", "value model"))
    figure.suptitle(
        (
            f"{model_label} — Trial 0: before trial 1"
            if initial_snapshot else f"{model_label} — after trial {trial}"
        ),
        fontsize=12,
    )
    return figure, axes


def make_value_trial_belief_inspector(
    value_session, models, *, default_model=None, default_trial=None,
    default_show_rewarded_locations=False,
):
    """Compatibility wrapper for the shared interactive implementation."""
    from vallearn_interactive import make_value_trial_belief_inspector as make
    return make(
        value_session, models, default_model=default_model,
        default_trial=default_trial,
        default_show_rewarded_locations=default_show_rewarded_locations,
        plotter=plot_value_trial_belief_inspector,
    )


def plot_value_reward_event_inspector(
    value_session, model, trial, event_in_trial, phase="pre_reward",
    *, model_label=None, figsize=(14.0, 9.0),
):
    """Plot a spatial field immediately before or after one reward release."""
    trial = int(trial)
    event_in_trial = int(event_in_trial)
    phase = str(phase).strip().lower()
    if phase not in {"pre_reward", "post_reward"}:
        raise ValueError("phase must be 'pre_reward' or 'post_reward'")
    snapshots = model.get(
        "reward_event_snapshots", pd.DataFrame()
    ).reset_index(drop=True)
    beliefs = np.asarray(
        model.get("reward_event_snapshot_beliefs", []), dtype=float
    )
    if snapshots.empty or len(snapshots) != len(beliefs):
        raise ValueError(
            "The selected model has no aligned reward-event snapshots. "
            "Rebuild the inspector models with event snapshots enabled."
        )
    matches = snapshots.index[
        (snapshots["trial"].astype(int) == trial)
        & (snapshots["event_in_trial"].astype(int) == event_in_trial)
        & (snapshots["phase"] == phase)
    ].to_numpy(dtype=int)
    if len(matches) != 1:
        raise ValueError(
            f"No unique {phase} snapshot exists for trial {trial}, "
            f"reward {event_in_trial}."
        )
    selected = snapshots.iloc[int(matches[0])]
    belief = np.asarray(beliefs[int(matches[0])], dtype=float)
    total = float(np.nansum(belief))
    if belief.ndim != 2 or not np.isfinite(total) or total <= 0:
        raise ValueError("The selected reward-event spatial field is invalid")
    belief = belief/total

    steps = value_session["steps"]
    trial_steps = steps.loc[
        steps["trial"].astype(int) == trial
    ].sort_values(["step_onset_abs", "step"], kind="stable")
    if trial_steps.empty:
        raise ValueError(f"No trajectory samples were found for trial {trial}")
    uses_relative_time = (
        "gaze_t_rel_sec" in trial_steps
        and np.any(np.isfinite(trial_steps["gaze_t_rel_sec"]))
    )
    trial_start_abs = float(np.nanmin(trial_steps["step_onset_abs"]))
    time = (
        trial_steps["gaze_t_rel_sec"].to_numpy(float)
        if uses_relative_time
        else trial_steps["step_onset_abs"].to_numpy(float)-trial_start_abs
    )
    step_lookup = trial_steps.drop_duplicates("step").set_index("step")

    def event_plot_time(event):
        absolute = float(event.reward_time_abs)
        step = int(event.step)
        if uses_relative_time and step in step_lookup.index:
            step_row = step_lookup.loc[step]
            return float(
                step_row["gaze_t_rel_sec"]
                + absolute-step_row["step_onset_abs"]
            )
        return absolute-trial_start_abs

    events = value_session.get("events", pd.DataFrame())
    trial_events = (
        events.loc[events["trial"].astype(int) == trial]
        .sort_values("reward_time_abs", kind="stable")
        if not events.empty and "trial" in events else pd.DataFrame()
    )
    reward_times = np.asarray([
        event_plot_time(row)
        for row in trial_events.itertuples(index=False)
    ], dtype=float)
    selected_time = event_plot_time(selected)
    selected_reward_location = None
    if event_in_trial > 0 and event_in_trial <= len(trial_events):
        selected_reward_location = _rewarded_target_location(
            trial_events.iloc[event_in_trial-1]
        )

    x_axis = np.asarray(model["x_axis_px"], dtype=float)
    y_axis = np.asarray(model["y_axis_px"], dtype=float)
    if belief.shape != (len(y_axis), len(x_axis)):
        raise ValueError("Spatial field shape disagrees with its axes")
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    peak = int(np.nanargmax(belief))
    peak_x, peak_y = float(grid_x.ravel()[peak]), float(grid_y.ravel()[peak])
    centers = steps[["reward_center_x_px", "reward_center_y_px"]].dropna()
    true_center = centers.median(axis=0).to_numpy(float)
    field_kind = model.get("parameters", {}).get(
        "spatial_field_kind", "center_belief"
    )
    is_rate_field = field_kind == "reward_rate_field"

    figure = plt.figure(figsize=figsize, constrained_layout=True)
    outer = figure.add_gridspec(1, 2, width_ratios=(1.05, 1.45))
    left = outer[0].subgridspec(3, 1, height_ratios=(1.0, .16, 1.0))
    right = outer[1].subgridspec(2, 1)
    spatial_axis = figure.add_subplot(left[0])
    reward_axis = figure.add_subplot(left[1])
    trajectory_axis = figure.add_subplot(left[2])
    x_plot = figure.add_subplot(right[0])
    y_plot = figure.add_subplot(right[1], sharex=x_plot)
    axes = np.asarray(
        [spatial_axis, reward_axis, trajectory_axis, x_plot, y_plot],
        dtype=object,
    )

    image = spatial_axis.imshow(
        belief, extent=[x_axis[0], x_axis[-1], y_axis[-1], y_axis[0]],
        origin="upper", aspect="equal", cmap="magma",
    )
    _plot_map_marker(
        spatial_axis, peak_x, peak_y,
        label="peak local rate" if is_rate_field else "MAP center",
    )
    _plot_reward_marker(
        spatial_axis, true_center,
        radius_px=_reward_sigma_px(value_session["steps"]),
    )
    is_trial_start = event_in_trial == 0
    phase_label = (
        "trial start" if is_trial_start
        else "before" if phase == "pre_reward" else "after"
    )
    marker_color = "#0072B2" if phase == "pre_reward" else "#D55E00"
    if selected_reward_location is not None:
        # A black outer ring keeps the phase-colored circle visible across
        # both dark and high-density regions of the belief heatmap.
        spatial_axis.scatter(
            selected_reward_location[0], selected_reward_location[1],
            s=175, marker="o", facecolors="none", edgecolors="black",
            linewidths=4.2, zorder=9,
        )
        spatial_axis.scatter(
            selected_reward_location[0], selected_reward_location[1],
            s=175, marker="o", facecolors="none", edgecolors=marker_color,
            linewidths=2.3, zorder=10,
            label=f"current reward location ({phase_label})",
        )
    spatial_axis.set(
        xlabel="horizontal position (px)", ylabel="vertical position (px)",
        title=(
            ("Normalized reward-rate field" if is_rate_field
             else "Spatial center belief")
            + (
                " at trial start"
                if is_trial_start else f" {phase_label} reward {event_in_trial}"
            )
        ),
    )
    spatial_axis.legend(frameon=False, fontsize=8, loc="upper right")
    figure.colorbar(
        image, ax=spatial_axis, shrink=.77,
        label=("normalized local reward rate" if is_rate_field
               else "normalized center weight"),
    )

    if reward_times.size:
        reward_axis.eventplot(
            reward_times, orientation="horizontal", lineoffsets=.5,
            linelengths=.72, linewidths=1.4, colors="#CC79A7",
        )
    reward_axis.axvline(selected_time, color=marker_color, lw=2.4)
    reward_axis.set(
        xlabel="time from trial onset (s)", yticks=[], ylim=(0, 1),
        ylabel="reward",
    )
    reward_axis.spines[["top", "right", "left"]].set_visible(False)
    reward_axis.grid(False)

    specs = (
        ("t_left", "#E69F00", "target left"),
        ("t_right", "#0072B2", "target right"),
        ("gaze", "#009E73", "gaze"),
    )
    for prefix, color, label in specs:
        trajectory_axis.plot(
            trial_steps[f"{prefix}_x_px"], trial_steps[f"{prefix}_y_px"],
            color=color, lw=1.7 if prefix != "gaze" else 1.4,
            alpha=.95 if prefix != "gaze" else .85, label=label,
        )
        x_plot.plot(
            time, trial_steps[f"{prefix}_x_px"], color=color,
            lw=1.7 if prefix != "gaze" else 1.4,
            alpha=.95 if prefix != "gaze" else .85, label=label,
        )
        y_plot.plot(
            time, trial_steps[f"{prefix}_y_px"], color=color,
            lw=1.7 if prefix != "gaze" else 1.4,
            alpha=.95 if prefix != "gaze" else .85, label=label,
        )
    gaze_x = trial_steps["gaze_x_px"].to_numpy(float)
    gaze_y = trial_steps["gaze_y_px"].to_numpy(float)
    valid_snapshot_gaze = (
        np.isfinite(time) & np.isfinite(gaze_x) & np.isfinite(gaze_y)
    )
    if np.any(valid_snapshot_gaze):
        valid_indices = np.flatnonzero(valid_snapshot_gaze)
        snapshot_index = valid_indices[
            np.argmin(np.abs(time[valid_indices]-selected_time))
        ]
        # Avoid placing a misleading marker across a substantial missing-gaze
        # interval. Reward times and gaze samples are normally within one 30-Hz
        # sample; 100 ms permits small timestamp/alignment discrepancies.
        if abs(float(time[snapshot_index])-selected_time) <= .10:
            trajectory_axis.scatter(
                gaze_x[snapshot_index], gaze_y[snapshot_index],
                s=115, marker="o", facecolor="#009E73",
                edgecolor="black", linewidth=2.0, zorder=9,
                label="gaze at snapshot",
            )
    _plot_reward_marker(
        trajectory_axis, true_center,
        radius_px=_reward_sigma_px(value_session["steps"]),
        label="reward center",
    )
    x_plot.axhline(true_center[0], color="#00A65A", ls=":", lw=1)
    y_plot.axhline(true_center[1], color="#00A65A", ls=":", lw=1)
    for axis in (x_plot, y_plot):
        axis.axvline(selected_time, color=marker_color, lw=1.4, alpha=.9)
        axis.grid(alpha=.2)
    trajectory_axis.set(
        xlabel="horizontal position (px)", ylabel="vertical position (px)",
        title="2D target and gaze trajectories",
    )
    trajectory_axis.set_aspect("equal", adjustable="box")
    trajectory_axis.grid(alpha=.2)
    trajectory_axis.legend(frameon=False, fontsize=8, ncol=2)
    x_plot.set(ylabel="horizontal position (px)", title="Horizontal trajectory")
    y_plot.set(
        xlabel="time from trial onset (s)",
        ylabel="vertical position (px; down positive)",
        title="Vertical trajectory",
    )
    x_plot.legend(frameon=False, fontsize=8, ncol=2)
    if model_label is None:
        model_label = str(model.get("name", "value model"))
    figure.suptitle(
        (
            f"{model_label} — trial {trial}, Reward 0: trial start "
            if is_trial_start else
            f"{model_label} — trial {trial}, reward {event_in_trial} "
            f"{phase_label} "
        )
        + f"({selected_time:.2f} s)", fontsize=12,
    )
    return figure, axes


def make_value_reward_event_inspector(
    value_session, models, *, default_model=None, default_trial=None,
    default_phase="pre_reward",
):
    """Compatibility wrapper for the shared interactive implementation."""
    from vallearn_interactive import make_value_reward_event_inspector as make
    return make(
        value_session, models, default_model=default_model,
        default_trial=default_trial, default_phase=default_phase,
        plotter=plot_value_reward_event_inspector,
    )


def recover_rw_tied_alpha(
    value_session, comparison, *, generating_alphas=None,
    candidate_alphas=None, n_reps=12, seed=2026, n_jobs=1,
    maxiter=None, value_scaling="inherit",
):
    """Recover known tied RW rates from simulated conditional switches.

    The observed session supplies reward/gaze exposure and plausible nuisance
    parameters. For each known tied alpha, binary switch outcomes are drawn
    from the fitted hazard. Every candidate alpha then rebuilds the causal RW
    belief and refits the permitted hazard nuisance parameters. Selection uses
    simulated switch likelihood only; the true reward center is never scored.
    This is conditional-on-exposure recovery, not a fully generative gaze/HMM
    simulation.

    ``value_scaling`` is independent of the earlier behavioral fit. Use
    ``"optimal_learner"`` to put every recovery candidate on the ideal
    observer's common scale, ``"candidate"`` for separate candidate-wise
    standardization, or ``"none"`` for raw value advantages. ``"inherit"``
    reproduces the comparison model's setting.
    """
    if generating_alphas is None:
        generating_alphas = np.asarray([.03, .1, .2, .4, .7, 1.0])
    generating_alphas = np.unique(np.asarray(generating_alphas, dtype=float))
    if candidate_alphas is None:
        candidate_alphas = generating_alphas.copy()
    candidate_alphas = np.unique(np.asarray(candidate_alphas, dtype=float))
    for name, values in (
        ("generating_alphas", generating_alphas),
        ("candidate_alphas", candidate_alphas),
    ):
        if (
            values.size == 0 or np.any(~np.isfinite(values))
            or np.any(values <= 0) or np.any(values > 1)
        ):
            raise ValueError(f"{name} must contain values in (0, 1]")
    n_reps = int(n_reps)
    n_jobs = int(n_jobs)
    if n_reps < 1:
        raise ValueError("n_reps must be positive")
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero")

    config = comparison["config"]
    requested_value_scaling = str(value_scaling).strip().lower().replace(
        "-", "_"
    )
    requested_value_scaling = {
        "ideal": "optimal_learner",
        "optimal": "optimal_learner",
        "candidate_specific": "candidate",
        "raw": "none",
        "fitted_model": "inherit",
    }.get(requested_value_scaling, requested_value_scaling)
    if requested_value_scaling == "inherit":
        value_scaling = config.get("value_scaling", "candidate")
        value_scaling_source = "comparison"
    else:
        value_scaling = requested_value_scaling
        value_scaling_source = "recovery_argument"
    if value_scaling not in {"candidate", "optimal_learner", "none"}:
        raise ValueError(
            "value_scaling must be 'inherit', 'candidate', "
            "'optimal_learner', or 'none'"
        )
    reference = comparison["representative_models"]["rescorla_wagner"]
    parameters = reference["parameters"]
    grid_shape = rewlearn._square_grid_size(config.get(
        "grid_shape", parameters["grid_shape"]
    ))
    all_alphas = np.unique(np.r_[generating_alphas, candidate_alphas])
    key_columns = ["trial", "step", "step_onset_abs", "switch_direction"]
    base = None
    base_keys = None
    advantage_by_alpha = {}
    prepared = None
    print(f"Building tied-alpha recovery predictors: 0/{len(all_alphas)}", end="")
    for index, alpha in enumerate(all_alphas, start=1):
        result = build_rescorla_wagner_belief(
            value_session["ex"], value_session["steps"],
            value_session["events"], grid_shape=grid_shape,
            prior_mean_px=parameters["prior_mean_px"],
            prior_sd_deg=parameters["prior_sd_deg"],
            learning_rate=float(alpha), negative_learning_rate=float(alpha),
            eligibility_time_constant_sec=config[
                "eligibility_time_constant_sec"
            ],
            refractory_period_sec=config["refractory_period_sec"],
            initial_reward_probability=config["initial_reward_probability"],
            prepared=prepared, return_prepared=prepared is None,
        )
        if prepared is None:
            prepared = result["_rw_prepared"]
        transitions = _cost_sensory_transition_table(
            result,
            config.get("min_tracking_probability", .5),
            config.get("hard_state_probability", .9),
            config.get("max_gap_sec", .1),
            config.get("latency_spread_ms", 25.0),
        )
        keys = pd.MultiIndex.from_frame(transitions[key_columns])
        if base is None:
            base = transitions.copy()
            base_keys = keys
        elif not keys.equals(base_keys):
            raise RuntimeError("Tied-alpha recovery transition rows do not align")
        advantage_by_alpha[float(alpha)] = transitions[
            "value_advantage_other_minus_current"
        ].to_numpy(dtype=float)
        print(
            f"\rBuilding tied-alpha recovery predictors: "
            f"{index}/{len(all_alphas)}", end="",
        )
    print()

    weights = base["transition_weight"].to_numpy(dtype=float)
    duration = base["transition_duration_sec"].to_numpy(dtype=float)
    real_outcome = base["soft_switch_probability"].to_numpy(dtype=float)
    uncertainty = base["sensory_sd_other_deg"].to_numpy(dtype=float)
    uncertainty_reference = float(np.median(uncertainty))
    uncertainty_ratio = uncertainty/uncertainty_reference
    controls = base.loc[:, SWITCH_CONTROL_COLUMNS].to_numpy(dtype=float)
    control_mean = np.average(controls, axis=0, weights=weights)
    control_sd = np.sqrt(np.average(
        (controls-control_mean)**2, axis=0, weights=weights
    ))
    control_sd[~np.isfinite(control_sd) | (control_sd < 1e-12)] = 1.0
    controls_z = (controls-control_mean)/control_sd

    fold_parameters = comparison["fold_parameters"]
    rw_parameters = fold_parameters.loc[
        fold_parameters["model"] == "rescorla_wagner"
    ]

    def recovery_bounds(setting, optimal_column, default):
        if isinstance(setting, str):
            if setting != "optimal_learner" or optimal_column not in rw_parameters:
                raise ValueError(
                    "Rerun the RW fit before optimal-learner alpha recovery"
                )
            value = float(np.nanmedian(
                rw_parameters[optimal_column].to_numpy(dtype=float)
            ))
            return (value, value)
        return tuple(map(float, setting if setting is not None else default))

    cost_bounds = recovery_bounds(
        config.get("cost_bounds", (0.0, 3.0)),
        "optimal_learner_switch_cost_z", (0.0, 3.0),
    )
    gamma_bounds = recovery_bounds(
        config.get("gamma_bounds", (0.0, 5.0)),
        "optimal_learner_sensory_gamma", (0.0, 5.0),
    )
    control_bounds = tuple(config.get("control_bounds", (-5.0, 5.0)))
    tau = float(config.get("threshold_smoothness", .25))
    l2 = float(config.get("l2", 1e-3))
    maxiter = int(config.get("maxiter", 80) if maxiter is None else maxiter)

    reference_mean, reference_sd = None, None
    if value_scaling == "optimal_learner":
        ideal_transitions = _cost_sensory_transition_table(
            comparison["representative_models"]["ideal_observer"],
            config.get("min_tracking_probability", .5),
            config.get("hard_state_probability", .9),
            config.get("max_gap_sec", .1),
            config.get("latency_spread_ms", 25.0),
        )
        ideal_keys = pd.MultiIndex.from_frame(ideal_transitions[key_columns])
        if not ideal_keys.equals(base_keys):
            raise RuntimeError(
                "Optimal-learner and RW recovery rows do not align"
            )
        ideal_advantage = ideal_transitions[
            "value_advantage_other_minus_current"
        ].to_numpy(dtype=float)
        reference_mean = float(np.average(ideal_advantage, weights=weights))
        reference_sd = float(np.sqrt(np.average(
            (ideal_advantage-reference_mean)**2, weights=weights
        )))
        if not np.isfinite(reference_sd) or reference_sd < 1e-12:
            reference_sd = 1.0

    standardized_advantage = {}
    for alpha, advantage in advantage_by_alpha.items():
        if value_scaling == "none":
            mean, sd = 0.0, 1.0
        elif value_scaling == "optimal_learner":
            mean, sd = reference_mean, reference_sd
        else:
            mean = float(np.average(advantage, weights=weights))
            sd = float(np.sqrt(np.average(
                (advantage-mean)**2, weights=weights
            )))
            if not np.isfinite(sd) or sd < 1e-12:
                sd = 1.0
        standardized_advantage[alpha] = (advantage-mean)/sd

    generating_theta = {}
    generating_probability = {}
    for alpha in generating_alphas:
        alpha = float(alpha)
        theta = _fit_switch_extension(
            "cost_sensory", standardized_advantage[alpha], uncertainty_ratio,
            real_outcome, weights, duration, tau, cost_bounds, gamma_bounds,
            l2, maxiter, controls_z=controls_z,
            control_bounds=control_bounds,
        )
        rate = _switch_extension_rate(
            "cost_sensory", theta, standardized_advantage[alpha],
            uncertainty_ratio, tau, controls_z,
        )
        generating_theta[alpha] = theta
        generating_probability[alpha] = np.clip(
            -np.expm1(-rate*duration), 1e-9, 1-1e-9
        )

    random_seeds = np.random.default_rng(int(seed)).integers(
        0, np.iinfo(np.uint32).max,
        size=(len(generating_alphas), n_reps), dtype=np.uint32,
    )

    def recover_one(generating_alpha, repetition, random_seed):
        generating_alpha = float(generating_alpha)
        simulated = np.random.default_rng(int(random_seed)).binomial(
            1, generating_probability[generating_alpha]
        ).astype(float)
        candidate_rows = []
        warm_theta = generating_theta[generating_alpha]
        for candidate_alpha in candidate_alphas:
            candidate_alpha = float(candidate_alpha)
            theta = _fit_switch_extension(
                "cost_sensory", standardized_advantage[candidate_alpha],
                uncertainty_ratio, simulated, weights, duration, tau,
                cost_bounds, gamma_bounds, l2, maxiter,
                controls_z=controls_z, control_bounds=control_bounds,
                initial_theta=warm_theta,
            )
            rate = _switch_extension_rate(
                "cost_sensory", theta,
                standardized_advantage[candidate_alpha], uncertainty_ratio,
                tau, controls_z,
            )
            probability = np.clip(
                -np.expm1(-rate*duration), 1e-9, 1-1e-9
            )
            nll = float(-np.sum(weights*(
                simulated*np.log(probability)
                + (1-simulated)*np.log(1-probability)
            )) / np.sum(weights))
            candidate_rows.append({
                "generating_alpha": generating_alpha,
                "repetition": int(repetition),
                "candidate_alpha": candidate_alpha,
                "nll": nll,
            })
        candidate_table = pd.DataFrame(candidate_rows)
        order = np.argsort(candidate_table["nll"].to_numpy(dtype=float))
        best = candidate_table.iloc[int(order[0])]
        margin = (
            float(candidate_table.iloc[int(order[1])]["nll"]-best["nll"])
            if len(order) > 1 else np.nan
        )
        summary = {
            "generating_alpha": generating_alpha,
            "repetition": int(repetition),
            "recovered_alpha": float(best["candidate_alpha"]),
            "signed_error": float(best["candidate_alpha"]-generating_alpha),
            "absolute_error": float(abs(best["candidate_alpha"]-generating_alpha)),
            "exact_recovery": bool(np.isclose(
                best["candidate_alpha"], generating_alpha
            )),
            "nll_margin_to_second": margin,
            "simulated_switch_rate": float(np.average(
                simulated, weights=weights
            )),
        }
        return summary, candidate_rows

    jobs = [
        (float(alpha), repetition + 1, random_seeds[alpha_index, repetition])
        for alpha_index, alpha in enumerate(generating_alphas)
        for repetition in range(n_reps)
    ]
    if n_jobs == 1:
        fitted = [recover_one(*job) for job in jobs]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel alpha recovery requires joblib") from exc
        fitted = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(
            delayed(recover_one)(*job) for job in jobs
        )
    recovery = pd.DataFrame([result[0] for result in fitted])
    candidate_nll = pd.DataFrame([
        row for result in fitted for row in result[1]
    ])
    summary = recovery.groupby("generating_alpha", sort=True).agg(
        recovered_alpha_median=("recovered_alpha", "median"),
        recovered_alpha_mean=("recovered_alpha", "mean"),
        recovered_alpha_sd=("recovered_alpha", "std"),
        mean_absolute_error=("absolute_error", "mean"),
        exact_recovery_rate=("exact_recovery", "mean"),
        median_nll_margin=("nll_margin_to_second", "median"),
    ).reset_index()
    return {
        "recovery": recovery,
        "candidate_nll": candidate_nll,
        "summary": summary,
        "config": {
            "generating_alphas": generating_alphas,
            "candidate_alphas": candidate_alphas,
            "n_reps": n_reps, "seed": int(seed), "n_jobs": n_jobs,
            "cost_bounds": cost_bounds, "gamma_bounds": gamma_bounds,
            "value_scaling": value_scaling,
            "value_scaling_source": value_scaling_source,
            "conditional_on_observed_exposure": True,
        },
    }


def plot_rw_tied_alpha_recovery(recovery_result):
    """Plot true-versus-recovered tied alpha and discrete recovery matrix."""
    recovery = recovery_result["recovery"]
    summary = recovery_result["summary"]
    generating = np.asarray(
        recovery_result["config"]["generating_alphas"], dtype=float
    )
    candidates = np.asarray(
        recovery_result["config"]["candidate_alphas"], dtype=float
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.4), constrained_layout=True
    )
    jitter_scale = .012 * max(1.0, np.ptp(generating))
    rng = np.random.default_rng(17)
    axes[0].scatter(
        recovery["generating_alpha"]
        + rng.normal(0, jitter_scale, len(recovery)),
        recovery["recovered_alpha"], color="#009E73", alpha=.35, s=24,
    )
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect recovery")
    axes[0].errorbar(
        summary["generating_alpha"], summary["recovered_alpha_mean"],
        yerr=summary["recovered_alpha_sd"].fillna(0), fmt="o-",
        color="#D55E00", capsize=3, lw=1.6, label="mean +/- SD",
    )
    axes[0].set(
        xlim=(0, 1.02), ylim=(0, 1.02), xlabel="generating tied alpha",
        ylabel="recovered tied alpha", title="True vs recovered alpha",
    )
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(
        summary["generating_alpha"], summary["mean_absolute_error"],
        "o-", color="#0072B2", lw=1.8, label="mean absolute error",
    )
    axes[1].plot(
        summary["generating_alpha"],
        1-summary["exact_recovery_rate"], "s--", color="#CC79A7",
        lw=1.5, label="non-recovery fraction",
    )
    axes[1].set(
        xlim=(0, 1.02), ylim=(0, 1.02), xlabel="generating tied alpha",
        title="Recovery error",
    )
    axes[1].legend(frameon=False, fontsize=8)

    matrix = np.zeros((len(generating), len(candidates)), dtype=float)
    for row_index, alpha in enumerate(generating):
        current = recovery.loc[np.isclose(
            recovery["generating_alpha"], alpha
        ), "recovered_alpha"].to_numpy(dtype=float)
        for column_index, candidate in enumerate(candidates):
            matrix[row_index, column_index] = np.mean(np.isclose(
                current, candidate
            ))
    image = axes[2].imshow(
        matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto",
        origin="lower",
    )
    axes[2].set(
        xticks=np.arange(len(candidates)),
        xticklabels=[f"{value:g}" for value in candidates],
        yticks=np.arange(len(generating)),
        yticklabels=[f"{value:g}" for value in generating],
        xlabel="recovered alpha", ylabel="generating alpha",
        title="Recovery probability",
    )
    figure.colorbar(image, ax=axes[2], shrink=.8, label="fraction of repetitions")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes[2].text(
                column, row, f"{matrix[row, column]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if matrix[row, column] < .55 else "black",
            )
    for axis in axes[:2]:
        axis.grid(alpha=.2)
    figure.suptitle(
        "Tied RW learning-rate parameter recovery from simulated switches",
        fontsize=12,
    )
    return figure, axes


def profile_rw_single_learning_rate_recovery(
    value_session,
    *,
    learning_rates=None,
    eligibility_time_constant_sec=0.9,
    refractory_period_sec=0.25,
    initial_reward_probability="estimate_by_threshold",
    prior_mean_px=None,
    prior_sd_deg=12.0,
    profile_grid_shape=15,
    refit_grid_shape=31,
    tail_fraction=0.25,
):
    """Oracle-profile one tied RW learning rate against the known center.

    The same ``alpha`` is used for reward and omission prediction errors.
    Selection minimizes the RMS grid-MAP center error over the final
    ``tail_fraction`` of trials. Because the true center selects alpha, this is
    a model-capacity diagnostic and not a behavioral fit or generalization
    estimate.
    """
    if learning_rates is None:
        learning_rates = np.geomspace(1e-3, 1.0, 13)
    profile_grid_shape = rewlearn._square_grid_size(profile_grid_shape)
    refit_grid_shape = rewlearn._square_grid_size(refit_grid_shape)
    learning_rates = np.unique(np.asarray(learning_rates, dtype=float))
    if (
        learning_rates.size == 0
        or np.any(~np.isfinite(learning_rates))
        or np.any(learning_rates <= 0)
        or np.any(learning_rates > 1)
    ):
        raise ValueError("learning_rates must contain values in (0, 1]")
    tail_fraction = float(tail_fraction)
    if not 0 < tail_fraction <= 1:
        raise ValueError("tail_fraction must be in (0, 1]")

    ex = value_session["ex"]
    steps = value_session["steps"]
    events = value_session["events"]
    rows = []
    print(f"RW tied-alpha recovery profile: 0/{len(learning_rates)}", end="")
    for index, alpha in enumerate(learning_rates, start=1):
        result = build_rescorla_wagner_belief(
            ex, steps, events,
            grid_shape=profile_grid_shape,
            prior_mean_px=prior_mean_px,
            prior_sd_deg=prior_sd_deg,
            learning_rate=float(alpha),
            negative_learning_rate=float(alpha),
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=refractory_period_sec,
            initial_reward_probability=initial_reward_probability,
            store_steps=False,
            store_snapshot_beliefs=False,
        )
        trial_end = result["snapshots"].loc[
            result["snapshots"]["phase"] == "trial_end"
        ].reset_index(drop=True)
        map_error = trial_end["belief_map_error_deg"].to_numpy(dtype=float)
        valid = np.isfinite(map_error)
        trial_end = trial_end.loc[valid].reset_index(drop=True)
        map_error = map_error[valid]
        if map_error.size == 0:
            raise ValueError("RW recovery profile produced no finite errors")
        tail_count = max(1, int(np.ceil(tail_fraction * len(map_error))))
        tail_map_error = map_error[-tail_count:]
        px_per_degree = _px_per_degree(result)
        true_center = np.asarray(result.get("true_center_px"), dtype=float)
        map_x = trial_end["belief_map_x_px"].to_numpy(dtype=float)
        map_y = trial_end["belief_map_y_px"].to_numpy(dtype=float)
        if true_center.size < 2 or np.any(~np.isfinite(true_center[:2])):
            raise ValueError("RW recovery requires one finite true reward center")
        map_x_error = (map_x-true_center[0])/px_per_degree
        map_y_error = (map_y-true_center[1])/px_per_degree
        within_one = np.flatnonzero(map_error <= 1.0)
        within_two = np.flatnonzero(map_error <= 2.0)
        rows.append({
            "learning_rate": float(alpha),
            "positive_learning_rate": float(alpha),
            "negative_learning_rate": float(alpha),
            "final_map_error_deg": float(map_error[-1]),
            "minimum_map_error_deg": float(np.min(map_error)),
            "mean_map_error_deg": float(np.mean(map_error)),
            "tail_mean_map_error_deg": float(np.mean(tail_map_error)),
            "tail_rmse_map_error_deg": float(np.sqrt(np.mean(
                tail_map_error ** 2
            ))),
            "tail_sd_map_error_deg": float(np.std(tail_map_error)),
            "final_map_x_error_deg": float(map_x_error[-1]),
            "final_map_y_error_deg": float(map_y_error[-1]),
            "tail_mean_map_x_error_deg": float(np.mean(
                map_x_error[-tail_count:]
            )),
            "tail_mean_map_y_error_deg": float(np.mean(
                map_y_error[-tail_count:]
            )),
            "tail_rmse_map_x_error_deg": float(np.sqrt(np.mean(
                map_x_error[-tail_count:]**2
            ))),
            "tail_rmse_map_y_error_deg": float(np.sqrt(np.mean(
                map_y_error[-tail_count:]**2
            ))),
            "first_trial_within_1deg": (
                int(trial_end.loc[within_one[0], "trial"])
                if within_one.size else np.nan
            ),
            "first_trial_within_2deg": (
                int(trial_end.loc[within_two[0], "trial"])
                if within_two.size else np.nan
            ),
            "n_trials": int(len(map_error)),
            "tail_n_trials": int(tail_count),
        })
        print(
            f"\rRW tied-alpha recovery profile: {index}/{len(learning_rates)}",
            end="",
        )
    print()
    profile = pd.DataFrame(rows).sort_values("learning_rate").reset_index(drop=True)
    best_index = int(profile["tail_rmse_map_error_deg"].idxmin())
    best_alpha = float(profile.loc[best_index, "learning_rate"])
    worst_index = int(profile["tail_rmse_map_error_deg"].idxmax())
    worst_alpha = float(profile.loc[worst_index, "learning_rate"])
    best_model = build_rescorla_wagner_belief(
        ex, steps, events,
        grid_shape=refit_grid_shape,
        prior_mean_px=prior_mean_px,
        prior_sd_deg=prior_sd_deg,
        learning_rate=best_alpha,
        negative_learning_rate=best_alpha,
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec,
        initial_reward_probability=initial_reward_probability,
        store_steps=False,
        store_snapshot_beliefs=True,
    )
    worst_model = build_rescorla_wagner_belief(
        ex, steps, events,
        grid_shape=refit_grid_shape,
        prior_mean_px=prior_mean_px,
        prior_sd_deg=prior_sd_deg,
        learning_rate=worst_alpha,
        negative_learning_rate=worst_alpha,
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=refractory_period_sec,
        initial_reward_probability=initial_reward_probability,
        store_steps=False,
        store_snapshot_beliefs=False,
    )
    best_trial_end = best_model["snapshots"].loc[
        best_model["snapshots"]["phase"] == "trial_end"
    ]
    best_map_error = best_trial_end[
        "belief_map_error_deg"
    ].to_numpy(dtype=float)
    tail_count = max(1, int(np.ceil(tail_fraction * len(best_map_error))))
    best_refit_metrics = pd.DataFrame([{
        "learning_rate": best_alpha,
        "final_map_error_deg": float(best_map_error[-1]),
        "minimum_map_error_deg": float(np.nanmin(best_map_error)),
        "tail_mean_map_error_deg": float(np.nanmean(
            best_map_error[-tail_count:]
        )),
        "tail_rmse_map_error_deg": float(np.sqrt(np.nanmean(
            best_map_error[-tail_count:] ** 2
        ))),
        "profile_grid_shape": profile_grid_shape,
        "refit_grid_shape": refit_grid_shape,
    }])
    print("Best tied-alpha RW recovery (oracle-selected on known center)")
    print(best_refit_metrics.to_string(index=False))
    return {
        "profile": profile,
        "best_learning_rate": best_alpha,
        "best_model": best_model,
        "worst_learning_rate": worst_alpha,
        "worst_model": worst_model,
        "best_refit_metrics": best_refit_metrics,
        "config": {
            "eligibility_time_constant_sec": float(
                eligibility_time_constant_sec
            ),
            "refractory_period_sec": float(refractory_period_sec),
            "initial_reward_probability": initial_reward_probability,
            "prior_sd_deg": float(prior_sd_deg),
            "profile_grid_shape": profile_grid_shape,
            "refit_grid_shape": refit_grid_shape,
            "tail_fraction": tail_fraction,
            "selection_metric": "tail_rmse_map_error_deg",
        },
    }


def plot_rw_single_learning_rate_recovery(profile_result, ideal_model=None):
    """Plot tied-alpha recovery capacity and the oracle-selected RW belief."""
    profile = profile_result["profile"]
    best_alpha = float(profile_result["best_learning_rate"])
    best_model = profile_result["best_model"]
    worst_alpha = float(profile_result["worst_learning_rate"])
    worst_model = profile_result["worst_model"]
    figure, axes = plt.subplots(
        1, 3, figsize=(15.0, 4.5), constrained_layout=True
    )

    axes[0].plot(
        profile["learning_rate"], profile["tail_rmse_map_error_deg"],
        "o-", color="#009E73", lw=2, label="late MAP RMSE",
    )
    axes[0].plot(
        profile["learning_rate"], profile["final_map_error_deg"],
        "o--", color="#7570b3", lw=1.5, label="final MAP error",
    )
    axes[0].plot(
        profile["learning_rate"], profile["minimum_map_error_deg"],
        "o:", color="#666666", lw=1.4, label="minimum MAP error",
    )
    axes[0].axvline(best_alpha, color="black", ls="--", lw=1)
    axes[0].set_xscale("log")
    axes[0].set(
        xlabel="tied RW learning rate alpha",
        ylabel="MAP center error (deg)",
        title=f"Oracle recovery profile\nbest alpha={best_alpha:g}",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)

    best_trials = best_model["snapshots"].loc[
        best_model["snapshots"]["phase"] == "trial_end"
    ]
    axes[1].plot(
        best_trials["trial"], best_trials["belief_map_error_deg"],
        color="#009E73", lw=2, label="best RW: MAP",
    )
    worst_trials = worst_model["snapshots"].loc[
        worst_model["snapshots"]["phase"] == "trial_end"
    ]
    axes[1].plot(
        worst_trials["trial"], worst_trials["belief_map_error_deg"],
        color="#D55E00", lw=1.6, ls="--",
        label=f"worst RW: MAP (alpha={worst_alpha:g})",
    )
    if ideal_model is not None:
        ideal_trials = _map_snapshot_table(ideal_model)
        ideal_trials = ideal_trials.loc[ideal_trials["phase"] == "trial_end"]
        axes[1].plot(
            ideal_trials["trial"], ideal_trials["belief_map_error_deg"],
            color="#1f77b4", lw=1.8, alpha=0.85, label="ideal observer",
        )
    axes[1].axhline(1.0, color="0.4", ls=":", lw=1, label="1 deg")
    axes[1].set(
        xlabel="trial", ylabel="MAP center error (deg)",
        title="Best achievable recovery through session",
    )
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)

    belief = np.asarray(best_model["snapshot_beliefs"][-1], dtype=float)
    extent = [
        best_model["x_axis_px"][0], best_model["x_axis_px"][-1],
        best_model["y_axis_px"][-1], best_model["y_axis_px"][0],
    ]
    image = axes[2].imshow(
        belief, extent=extent, origin="upper", aspect="equal", cmap="magma"
    )
    final = best_model["snapshots"].iloc[-1]
    _plot_map_marker(
        axes[2], final["belief_map_x_px"], final["belief_map_y_px"],
    )
    true_center = best_model.get("true_center_px")
    if true_center is not None:
        _plot_reward_marker(
            axes[2], true_center, radius_px=_reward_sigma_px(best_model),
        )
    axes[2].set(
        xlabel="x (px)", ylabel="y (px)",
        title="Final best-case RW spatial belief",
    )
    axes[2].legend(frameon=False, fontsize=8)
    figure.colorbar(image, ax=axes[2], shrink=0.78, label="probability")
    figure.suptitle(
        "Tied-rate RW capacity test (true center used only for scoring)",
        fontsize=12,
    )
    return figure, axes


def plot_rw_reward_center_parameter_recovery(profile_result):
    """Plot signed reward-center coordinate recovery across tied RW rates."""
    profile = profile_result["profile"].sort_values("learning_rate")
    required = {
        "learning_rate", "final_map_x_error_deg", "final_map_y_error_deg",
        "tail_mean_map_x_error_deg", "tail_mean_map_y_error_deg",
    }
    missing = sorted(required.difference(profile.columns))
    if missing:
        raise ValueError(
            "Rerun the best-case RW recovery cell with the updated code. "
            "Missing: " + ", ".join(missing)
        )
    best_alpha = float(profile_result["best_learning_rate"])
    figure, axes = plt.subplots(
        1, 3, figsize=(14.2, 4.3), constrained_layout=True
    )
    specifications = (
        (
            "final_map_x_error_deg", "tail_mean_map_x_error_deg",
            "horizontal center error (deg)",
        ),
        (
            "final_map_y_error_deg", "tail_mean_map_y_error_deg",
            "vertical center error (deg)",
        ),
    )
    for axis, (final_column, tail_column, ylabel) in zip(
        axes[:2], specifications
    ):
        axis.plot(
            profile["learning_rate"], profile[tail_column], "o-",
            color="#009E73", lw=2, label="late-trial mean MAP error",
        )
        axis.plot(
            profile["learning_rate"], profile[final_column], "o--",
            color="#7570B3", lw=1.4, label="final MAP error",
        )
        axis.axhline(0.0, color="black", ls=":", lw=1, label="true center")
        axis.axvline(best_alpha, color="0.35", ls="--", lw=1)
        axis.set_xscale("log")
        axis.set(
            xlabel="tied RW learning rate alpha", ylabel=ylabel,
            title=("x-coordinate recovery" if "horizontal" in ylabel
                   else "y-coordinate recovery"),
        )
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)

    x_error = profile["tail_mean_map_x_error_deg"].to_numpy(dtype=float)
    y_error = profile["tail_mean_map_y_error_deg"].to_numpy(dtype=float)
    color_values = np.log10(profile["learning_rate"].to_numpy(dtype=float))
    points = axes[2].scatter(
        x_error, y_error, c=color_values, cmap="viridis", s=55,
        edgecolor="black", linewidth=.5,
    )
    for row in profile.itertuples(index=False):
        axes[2].annotate(
            f"{row.learning_rate:g}",
            (row.tail_mean_map_x_error_deg, row.tail_mean_map_y_error_deg),
            xytext=(4, 4), textcoords="offset points", fontsize=7,
        )
    axes[2].scatter(
        [0], [0], marker="+", s=150, color="#00A651", linewidth=2.2,
        label="true center",
    )
    axes[2].axhline(0.0, color="0.7", lw=.8)
    axes[2].axvline(0.0, color="0.7", lw=.8)
    axes[2].set(
        xlabel="late mean x error (deg)",
        ylabel="late mean y error (deg)",
        title="joint reward-center bias",
        aspect="equal",
    )
    axes[2].grid(alpha=.2)
    axes[2].legend(frameon=False, fontsize=8)
    colorbar = figure.colorbar(points, ax=axes[2], shrink=.78)
    ticks = colorbar.get_ticks()
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{10**tick:.3g}" for tick in ticks])
    colorbar.set_label("tied learning rate alpha")
    figure.suptitle(
        "Reward-center parameter recovery (true center used for scoring)",
        fontsize=12,
    )
    return figure, axes
