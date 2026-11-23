"""Experimental surprise-gated RW on the standard empirical VL2 histories.

This is a separate learner, not a change to PH or the default model set.
The ordinary and high-surprise gains are fitted; persistence is fixed by the
caller (default10 seconds of observed non-refractory exposure with nonzero
tracking cue mass). Initial Z=0 means ordinary, not maximal, learning.

Contradiction is prequential log predictive evidence for a spatially uniform
field having the SAME current mean rate, versus the current spatial field:
    dL = dN*log(lambda_flat/lambda_current)
         -(lambda_flat-lambda_current)*dt
    dZ=-Z*dt/tau_A+dL with reflection at zero, A=1-exp(-Z).
Survival drift is integrated exactly for frozen pre-update rates on each
original exposure segment; reward evidence produces instantaneous jumps.
Rate updates use PRE-update gain and intensities. Event evidence only affects
subsequent learning; earlier omissions can change gain before the next reward.
This is a leaky evidence detector, not an exact Bayesian change posterior.

Only the detector and gain mapping are new. Spatial sensory kernels, soft
tracking probabilities, eligibility, reward refractory, raw-rate clipping,
pre-step normalized-field values and original-row order follow the frozen RW.
No jump labels/true centers are used. Z persists across trials; missing inputs,
ITI and forced refractory supply neither evidence nor detector decay.
"""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np

SCHEMA = "empirical-vl2-surprise-gated-rw-v1"
MODEL = "surprise_gated_rw"
DEFAULT_PERSISTENCE_SEC = 10.
RATE_EPSILON = np.finfo(float).tiny


def _parameters(parameters):
    if not isinstance(parameters, dict) or not {"gain_base", "gain_high"} <= parameters.keys():
        raise ValueError("Supply gain_base and gain_high")
    base, high = float(parameters["gain_base"]), float(parameters["gain_high"])
    if not np.isfinite([base, high]).all() or not 0 <= base <= high:
        raise ValueError("Gains must be finite and 0 <= gain_base <= gain_high")
    return np.array([base, high], dtype=float)


def readiness(z):
    """Bounded readiness; one unit of positive evidence is one natural-log unit."""
    z = np.asarray(z)
    if np.any(~np.isfinite(z)) or np.any(z < 0):
        raise ValueError("Detector evidence must be finite and nonnegative")
    return -np.expm1(-z)


def detector_increment(rate_current, rate_flat, duration, event_count=0):
    """Log predictive evidence for the flat reference; both-zero is neutral.

    The floor is solely a finite log guard. In real replay, strictly positive
    field cells imply positive current/flat rates whenever cue mass is positive.
    """
    cur, flat, dt, count = map(float, (rate_current, rate_flat, duration, event_count))
    if not np.isfinite([cur, flat, dt, count]).all() or min(cur, flat, dt, count) < 0:
        raise ValueError("Finite nonnegative intensities, duration and count are required")
    if cur == 0 and flat == 0:
        return 0.
    return count*(math.log(max(flat, RATE_EPSILON))-math.log(max(cur, RATE_EPSILON)))+(cur-flat)*dt


def _persistence(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("persistence_sec must be finite and positive")
    return value


def replay_numpy(parameters, prepared, *, persistence_sec=DEFAULT_PERSISTENCE_SEC,
                 state_callback=None, clip_callback=None):
    """Independent float64 reference, optionally observing existing boundaries.

    Borrowed callback arrays must be copied by a consumer retaining them.
    Only O(grid) latent state and O(T*2) output are retained.
    """
    base, high = _parameters(parameters)
    persistence = _persistence(persistence_sec)
    rate = np.asarray(prepared["initial_shape"], dtype=float).copy()
    trace = np.zeros_like(rate)
    z, until = 0., -np.inf
    n_steps = int(prepared["n_steps"])
    values = np.empty((n_steps, 2), dtype=float)

    def gain():
        return float(base+(high-base)*(-np.expm1(-z)))

    def publish(phase, row, at, event_index=-1):
        if state_callback is not None:
            state_callback(dict(schema=SCHEMA, family=MODEL, phase=phase,
                ordered_row=int(row), original_row=int(prepared["order"][row]),
                time_abs=float(at), event_index=int(event_index), rate=rate,
                fast=rate, eligibility=trace, z=float(z),
                associability=float(-np.expm1(-z)), gain=gain(),
                refractory_until=float(until)))

    def clip(raw, event):
        if clip_callback is not None:
            clip_callback(dict(component="rate", event=event,
                lower_hits=int(np.count_nonzero(raw < 1e-9)),
                upper_hits=int(np.count_nonzero(raw > prepared["maximum_rate"])),
                evaluated_cells=int(raw.size), update_count=1))
        return np.clip(raw, 1e-9, prepared["maximum_rate"])

    def segment(start, stop, cue):
        nonlocal rate, trace, z
        duration = max(float(stop)-max(float(start), until), 0.)
        if duration <= 0:
            return
        decay = np.exp(-duration/prepared["eligibility_tau"])
        trace = decay*trace+(1-decay)*cue*prepared["credit_scale"]
        current = float(cue @ rate)
        flat = float(cue.sum()*rate.mean())
        previous_gain = gain()
        # Match RW's update arithmetic, including the nonnegative rate floor.
        rate = clip(rate-previous_gain*trace*(current*duration), "omission")
        if cue.sum() > 0:
            survival_weight = -persistence*np.expm1(-duration/persistence)
            z = max(0., np.exp(-duration/persistence)*z+
                    detector_increment(current, flat, survival_weight))

    for i in range(n_steps):
        if prepared["trial_start"][i]:
            trace[:] = 0.
            until = -np.inf
            # Do NOT reset the detector at experimenter-defined boundaries.
        publish("pre_step", i, prepared["onset"][i])
        fx, fy = prepared["factor_x"][i], prepared["factor_y"][i]
        kernels = (fy.T[:, None, :]*fx.T[None, :, :]).reshape(-1, 2)
        values[i] = ((rate/rate.sum()) @ kernels)*prepared["readout_scale"]/prepared["value_scale"]
        count = int(prepared["event_count"][i])
        events = prepared["event_times"][i, :count]
        if not prepared["learning_interval_observed"][i]:
            trace[:] = 0.
            for j, event in enumerate(events):
                publish("pre_reward", i, event, j)
                until = float(event)+prepared["refractory_period"]
                publish("post_reward", i, event, j)
            publish("post_step", i, prepared["offset"][i])
            continue
        cue = kernels @ prepared["probabilities"][i]
        cursor = float(prepared["onset"][i])
        for j, event in enumerate(events):
            segment(cursor, float(event), cue)
            publish("pre_reward", i, event, j)
            current = float(cue @ rate)
            flat = float(cue.sum()*rate.mean())
            previous_gain = gain()
            informative = float(event) >= until and cue.sum() > 0
            # Tracking mass cancels from the release likelihood ratio. Cancel
            # it BEFORE taking logs, avoiding underflow for tiny soft masses.
            if informative:
                event_evidence = detector_increment(float((cue/cue.sum()) @ rate),
                    float(rate.mean()), 0., 1)
            rate = clip(rate+previous_gain*trace, "reward")
            if informative:
                z = max(0., z+event_evidence)
            trace[:] = 0.
            until = float(event)+prepared["refractory_period"]
            cursor = float(event)
            publish("post_reward", i, event, j)
        segment(cursor, float(prepared["offset"][i]), cue)
        publish("post_step", i, prepared["offset"][i])
    return values[prepared["inverse_order"]]


@lru_cache(maxsize=8)
def _jax_function(persistence_sec):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    def replay(vector, arrays):
        initial, fx_all, fy_all, probabilities, onset, offset, resets, events_all, counts, observed, constants = arrays
        credit, readout, tau, _, maximum, scale = constants.astype(initial.dtype)
        refractory = constants[3].astype(onset.dtype)
        base, high = vector[0], vector[1]

        def gain(z):
            return (base+(high-base)*(-jnp.expm1(-z))).astype(initial.dtype)

        def rates(rate, cue):
            return jnp.sum(cue*rate), jnp.sum(cue)*jnp.mean(rate)

        def segment(carry, start, stop, cue):
            rate, trace, until, z = carry
            duration_clock = jnp.maximum(stop-jnp.maximum(start, until), 0.)
            duration = duration_clock.astype(rate.dtype)
            decay = jnp.exp(-duration/tau)
            trace = decay*trace+(1.-decay)*cue*credit
            current, flat = rates(rate, cue)
            updated = jnp.clip(rate-gain(z)*trace*current*duration, 1e-9, maximum)
            survival_weight = -persistence_sec*jnp.expm1(-duration_clock/persistence_sec)
            evidence = (current-flat).astype(z.dtype)*survival_weight
            next_z = jnp.maximum(0., jnp.exp(-duration_clock/persistence_sec)*z+evidence)
            next_z = jnp.where((duration_clock > 0)&(jnp.sum(cue) > 0), next_z, z)
            return updated, trace, until, next_z

        def step(carry, inputs):
            fx, fy, probability, start, stop, reset, events, count, known = inputs
            rate, trace, until, z = carry
            carry = rate, jnp.where(reset, 0., trace), jnp.where(reset, -jnp.inf, until), z
            kernels = (fy.T[:, None, :]*fx.T[None, :, :]).reshape(-1, 2)
            values = ((rate/jnp.sum(rate)) @ kernels)*readout/scale
            cue = kernels @ probability

            def event_step(j, state):
                def release(state):
                    current_carry, cursor = state
                    current_carry = segment(current_carry, cursor, events[j], cue)
                    rate, trace, until, z = current_carry
                    current, flat = rates(rate, cue)
                    mass = jnp.sum(cue)
                    normalized_cue = cue/jnp.where(mass > 0, mass, jnp.asarray(1., mass.dtype))
                    conditional_current = jnp.sum(normalized_cue*rate)
                    tiny = jnp.finfo(rate.dtype).tiny
                    evidence = (jnp.log(jnp.maximum(jnp.mean(rate), tiny))-
                                jnp.log(jnp.maximum(conditional_current, tiny))).astype(z.dtype)
                    informative = (events[j] >= until)&(mass > 0)
                    next_z = jnp.where(informative, jnp.maximum(0., z+evidence), z)
                    updated = jnp.clip(rate+gain(z)*trace, 1e-9, maximum)
                    return ((updated, jnp.zeros_like(trace), events[j]+refractory, next_z), events[j])
                return jax.lax.cond(j < count, release, lambda x:x, state)

            def observed_step(carry):
                carry, cursor = jax.lax.fori_loop(0, events.shape[0], event_step, (carry, start))
                return segment(carry, cursor, stop, cue)

            def censored_step(carry):
                rate, trace, until, z = carry
                last = events[jnp.maximum(count-1, 0)]
                return rate, jnp.zeros_like(trace), jnp.where(count > 0, last+refractory, until), z
            return jax.lax.cond(known, observed_step, censored_step, carry), values

        carry = (initial, jnp.zeros_like(initial), jnp.asarray(-jnp.inf, onset.dtype),
                 jnp.asarray(0., onset.dtype))
        return jax.lax.scan(step, carry, (fx_all, fy_all, probabilities, onset, offset,
            resets, events_all, counts, observed))[1]
    return jax.jit(replay)


def replay_jax(vector, arrays, inverse_order, *, persistence_sec=DEFAULT_PERSISTENCE_SEC):
    """Differentiable low-level physical-gain replay; histories stay dynamic."""
    import jax.numpy as jnp
    persistence = _persistence(persistence_sec)
    values = _jax_function(persistence)(jnp.asarray(vector, dtype=arrays[0].dtype), arrays)
    return values[jnp.asarray(inverse_order)]


def replay_values(parameters, prepared, *, persistence_sec=DEFAULT_PERSISTENCE_SEC,
                  engine="numpy", state_callback=None, clip_callback=None):
    """Pre-step target values in original row order, on the shared VL2 units."""
    vector = _parameters(parameters)
    persistence = _persistence(persistence_sec)
    if engine == "numpy":
        return replay_numpy(parameters, prepared, persistence_sec=persistence,
            state_callback=state_callback, clip_callback=clip_callback)
    if engine != "jax":
        raise ValueError("engine must be numpy or jax")
    if state_callback is not None or clip_callback is not None:
        raise ValueError("Use engine='numpy' for diagnostic callbacks")
    import vlfitting_learners as shared
    return replay_jax(vector, shared.prepare_jax_arrays(prepared), prepared["inverse_order"],
                      persistence_sec=persistence)
