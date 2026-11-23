"""Empirical VL2 fitting for the five validated associative learner families.

Learning histories are replayed once per physical session, not per reward
block. The readout is shared across families: competing acquisition, loss and
switch hazards with directional value effects and a 5/s switch hazard cap.
SM3 pairwise posteriors are expected transition counts, not hard ground truth.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time
import threading
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import vltransition_likelihood as likelihoods
from cops_artifacts import load_joblib_portable
from vlfitting_checkpoint_compat import checkpoint_source_bytes

MODELS = ("no_learning", "positive_evidence", "rescorla_wagner", "pearce_hall", "dual_timescale")
SCHEMA = "empirical-vl2-associative-v1"
READOUT_NAMES = (
    "log_acquisition_total_rate", "beta_acquisition_value",
    "gamma_acquisition_sensory", "beta_acquisition_ambiguity",
    "log_loss_pair_mean_rate", "beta_loss_value", "gamma_loss_sensory",
    "beta_loss_gaze_error", "beta_loss_ambiguity", "log_switch_baseline_rate",
    "beta_switch_value", "gamma_switch_sensory", "beta_switch_gaze_error",
    "beta_switch_gaze_to_other", "beta_switch_target_separation",
    "beta_switch_target_ambiguity", "beta_switch_trial_time",
)
XI = tuple("choice_xi_"+a+b for a in "LRN" for b in "LRN")


def normalize_models(models=None):
    if models is None or isinstance(models, str) and models in {"all", "both"}:
        return MODELS
    aliases = {"rw": "rescorla_wagner", "ph": "pearce_hall", "dt": "dual_timescale",
               "accumulator": "positive_evidence", "no-learning": "no_learning"}
    models = (models,) if isinstance(models, str) else tuple(models)
    result = tuple(dict.fromkeys(aliases.get(str(m).lower(), str(m).lower()) for m in models))
    if not result or set(result)-set(MODELS):
        raise ValueError(f"models must select from {MODELS}")
    return result


def transition_rates(theta, arrays, values, *, xp=np, switch_cap=5.0):
    """Normalized directional readout; rows/columns are fixed L,R,N identities.

    Value reallocates a fixed total acquisition hazard and an opposing pair of
    loss hazards. Sensory/geometric controls may change engagement. Switches
    have symmetric signed value modulation, not a one-sided extra guide rate.
    """
    theta, values = xp.asarray(theta), xp.asarray(values)
    sl, sr = arrays["sensory_left"], arrays["sensory_right"]
    gl, gr = arrays["gaze_left_z"], arrays["gaze_right_z"]
    ambiguity = arrays["ambiguity"]
    delta = values[:, 1]-values[:, 0]
    directional_delta = xp.where(arrays.get("clip_acquisition_loss", True), xp.clip(delta, -1, 1), delta)
    mean_sensory = (sl+sr)/2
    sigmoid = lambda x: 1/(1+xp.exp(-xp.clip(x, -50, 50)))
    acquisition_total = xp.exp(xp.clip(
        theta[0]-theta[2]*mean_sensory-theta[3]*ambiguity, -20, 8))
    acquire_right = sigmoid(theta[1]*directional_delta/(1+theta[2]*mean_sensory)-theta[2]*(sr-sl))
    loss_mean = xp.exp(xp.clip(
        theta[4]+theta[6]*mean_sensory+theta[7]*(gl+gr)/2+theta[8]*ambiguity, -20, 8))
    loss_left_fraction = sigmoid(theta[5]*directional_delta+theta[6]*(sl-sr)+theta[7]*(gl-gr))
    switch_lr = xp.minimum(switch_cap, xp.exp(xp.clip(
        theta[9]+theta[10]*delta/(1+theta[11]*sr)
        +arrays["switch_lr_controls"] @ theta[12:17], -20, 12)))
    switch_rl = xp.minimum(switch_cap, xp.exp(xp.clip(
        theta[9]-theta[10]*delta/(1+theta[11]*sl)
        +arrays["switch_rl_controls"] @ theta[12:17], -20, 12)))
    zero = xp.zeros_like(delta)
    return xp.stack((
        xp.stack((zero, switch_lr, 2*loss_mean*loss_left_fraction), axis=-1),
        xp.stack((switch_rl, zero, 2*loss_mean*(1-loss_left_fraction)), axis=-1),
        xp.stack((acquisition_total*(1-acquire_right), acquisition_total*acquire_right, zero), axis=-1),
    ), axis=-2)


def objective(theta, arrays, values, weight, *, likelihood="event_exposure", l2=1e-5, xp=np):
    loss = likelihoods.transition_nll(transition_rates(theta, arrays, values, xp=xp),
        arrays["xi"], arrays["duration"], weight=weight, likelihood=likelihood, xp=xp)
    penalized = xp.asarray(theta)[xp.asarray([i for i in range(17) if i not in (0, 4, 9)])]
    return loss+l2*xp.sum(penalized**2)


_JAX_OBJECTIVE = None


def _readout_objective(backend):
    global _JAX_OBJECTIVE
    if backend not in {"auto", "jax", "numpy"}:
        raise ValueError("readout_backend must be auto, jax or numpy")
    if backend != "numpy":
        try:
            import jax
            import jax.numpy as jnp
            jax.config.update("jax_enable_x64", True)
            if _JAX_OBJECTIVE is None:
                def fn(theta, arrays, values, weight, l2, likelihood):
                    return objective(theta, arrays, values, weight, likelihood=likelihood, l2=l2, xp=jnp)
                _JAX_OBJECTIVE = jax.jit(jax.value_and_grad(fn), static_argnums=(5,))
            return _JAX_OBJECTIVE, "jax"
        except ImportError:
            if backend == "jax":
                raise
    return None, "numpy"


def _standardize(values, train):
    values = np.asarray(values, float)
    mean = np.nanmean(values[train], axis=0)
    sd = np.nanstd(values[train], axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-10), sd, 1)
    return np.nan_to_num((values-mean)/sd), {"mean": np.asarray(mean).tolist(), "sd": np.asarray(sd).tolist()}


def static_arrays(frame, train):
    """Training-only nuisance scaling, NEVER per-candidate value z-scoring."""
    train = np.asarray(train, bool)
    if not np.any(train):
        raise ValueError("No training intervals")
    sensory = frame[["latency_aligned_sensory_sd_left_deg", "latency_aligned_sensory_sd_right_deg"]].to_numpy(float)
    ref = max(float(np.nanmedian(sensory[train])), 1e-6)
    gaze = frame[["latency_aligned_gaze_distance_left_deg", "latency_aligned_gaze_distance_right_deg"]].to_numpy(float)
    # A shared target-exchange-invariant normalization, not separate L/R scales.
    pooled = gaze[train].ravel()
    gm, gs = np.nanmean(pooled), max(float(np.nanstd(pooled)), 1e-6)
    gaze = np.nan_to_num((gaze-gm)/gs)
    common, scaling = _standardize(frame[["latency_aligned_target_separation_deg",
        "latency_aligned_target_ambiguity", "latency_aligned_trial_time_sec"]].to_numpy(float), train)
    return {"sensory_left": sensory[:, 0]/ref, "sensory_right": sensory[:, 1]/ref,
        "gaze_left_z": gaze[:, 0], "gaze_right_z": gaze[:, 1],
        "ambiguity": frame.latency_aligned_target_ambiguity.to_numpy(float),
        "switch_lr_controls": np.column_stack((gaze[:, 0], gaze[:, 1], common)),
        "switch_rl_controls": np.column_stack((gaze[:, 1], gaze[:, 0], common)),
        "duration": frame.duration_sec.to_numpy(float),
        "xi": frame.loc[:, XI].to_numpy(float).reshape(-1, 3, 3)}, {
        "sensory_reference_deg": ref, "gaze_mean_deg": float(gm), "gaze_sd_deg": gs, "common": scaling}


def _initial_theta(arrays, weight):
    xi, dt = arrays["xi"], arrays["duration"]
    origin = xi.sum(axis=2)
    def rate(events, risk):
        return np.clip(np.sum(weight*events)/max(np.sum(weight*risk*dt), 1e-10), 1e-4, 5)
    initial = np.zeros(17)
    initial[[0, 4, 9]] = np.log([rate(xi[:, 2, :2].sum(axis=1), origin[:, 2]),
        rate(xi[:, :2, 2].sum(axis=1), origin[:, :2].sum(axis=1)),
        rate(xi[:, 0, 1]+xi[:, 1, 0], origin[:, :2].sum(axis=1))])
    initial[[1, 5, 10]] = .5
    initial[[2, 6, 11]] = .1
    return initial


def fit_readout(arrays, values, weight, *, initial=None, no_value=False, maxiter=120,
                readout_backend="auto", likelihood="event_exposure", l2=1e-5):
    compiled, backend = _readout_objective(readout_backend)
    bounds = [(-12, 5), (0, 5), (0, 5), (0, 5), (-12, 5), (0, 5), (0, 5),
              (0, 5), (0, 5), (-12, np.log(5)), (0, 5), (0, 5), *[(-5, 5)]*5]
    if no_value:
        for i in (1, 5, 10):
            bounds[i] = (0, 0)
    initial = _initial_theta(arrays, weight) if initial is None else np.array(initial, copy=True)
    initial = np.clip(initial, np.asarray(bounds)[:, 0], np.asarray(bounds)[:, 1])
    started = time.perf_counter()
    if compiled is not None:
        import jax.numpy as jnp
        ja = {key: jnp.asarray(value) for key, value in arrays.items()}
        jv, jw = jnp.asarray(values), jnp.asarray(weight)
        def fun(theta):
            value, gradient = compiled(theta, ja, jv, jw, l2, likelihood)
            return float(value), np.asarray(gradient, float)
        result = minimize(fun, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7})
    else:
        result = minimize(lambda t: objective(t, arrays, values, weight, likelihood=likelihood, l2=l2),
            initial, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7})
    gradient = np.asarray(result.jac, float).copy()
    limits = np.asarray(bounds)
    gradient[limits[:, 0] == limits[:, 1]] = 0
    gradient[((result.x <= limits[:, 0]+1e-7) & (gradient > 0)) |
             ((result.x >= limits[:, 1]-1e-7) & (gradient < 0))] = 0
    return {"theta": result.x, "objective": float(result.fun), "success": bool(result.success),
        "message": str(result.message), "iterations": int(result.nit), "evaluations": int(result.nfev),
        "readout_projected_gradient_max": float(np.max(np.abs(gradient))),
        "readout_backend": backend, "seconds": time.perf_counter()-started}


def learner_coordinates(model, gain_bounds=(0., 5.), eta_bounds=(0., 1.),
                        slow_bounds=(.2, 4.), fast_min=1.5, min_gap=1., weight_bounds=(.25, .75),
                        fast_max=None):
    """Return optimizer bounds/starts; DT fraction decoding enforces ALL bounds."""
    gain_bounds, eta_bounds = tuple(gain_bounds), tuple(eta_bounds)
    if not 0 <= gain_bounds[0] < gain_bounds[1] <= 5 or not 0 <= eta_bounds[0] < eta_bounds[1] <= 1:
        raise ValueError("Invalid learning gain/eta bounds")
    if model == "no_learning":
        return [], [np.empty(0)]
    if model == "dual_timescale":
        ceiling = float(gain_bounds[1] if fast_max is None else fast_max)
        if (not np.isfinite([*slow_bounds, fast_min, ceiling, min_gap, *weight_bounds]).all()
                or slow_bounds[0] < .2 or slow_bounds[0] > slow_bounds[1]
                or fast_min < 1.5 or min_gap < 1 or not 0 <= weight_bounds[0] < weight_bounds[1] <= 1):
            raise ValueError("DT configured bounds require finite slow>=.2, fast>=1.5, gap>=1 and weight within [0,1]")
        upper = min(float(slow_bounds[1]), ceiling-float(min_gap))
        if upper < slow_bounds[0] or fast_min > ceiling:
            raise ValueError("DT slow/fast/gap constraints have no feasible solution")
        bounds = [(float(slow_bounds[0]), upper), (0., 1.), tuple(weight_bounds)]
        return bounds, [np.array([np.clip(s, *bounds[0]), f, np.clip(w, *weight_bounds)])
                        for s, f, w in ((.5, .5, .5), (.25, .1, .3), (1.5, .9, .7))]
    points = [.2, 2., 4.8]
    if model == "pearce_hall":
        return [gain_bounds, eta_bounds], [np.array([np.clip(g, *gain_bounds), np.clip(e, *eta_bounds)])
            for g, e in zip(points, (.05, .5, .95))]
    return [gain_bounds], [np.array([np.clip(g, *gain_bounds)]) for g in points]


def decode_parameters(model, coordinates, *, gain_bounds=(0., 5.), fast_min=1.5, min_gap=1.,
                      fast_max=None, **unused):
    if model == "no_learning":
        return {"alpha": 0.}
    if model == "dual_timescale":
        slow, fraction, weight = map(float, coordinates)
        lower = max(float(fast_min), slow+float(min_gap))
        ceiling = float(gain_bounds[1] if fast_max is None else fast_max)
        return {"alpha_slow": slow, "alpha_fast": lower+fraction*(ceiling-lower),
                "fast_weight": weight}
    return {"alpha": float(coordinates[0]), **({"eta": float(coordinates[1])} if model == "pearce_hall" else {})}


def _alignment_values(values, alignment, rows):
    """Cached sparse Gaussian average; missing values propagate, never become zero."""
    dst, src, weights = (alignment[k] for k in ("destination_rows", "source_rows", "weights"))
    output = np.full((int(alignment["n_rows"]), 2), np.nan)
    if len(dst):
        valid = np.all(np.isfinite(values[src]), axis=1)
        coverage = np.bincount(dst[valid], weights=weights[valid], minlength=len(output))
        for target in range(2):
            numerator = np.bincount(dst[valid], weights=weights[valid]*values[src[valid], target], minlength=len(output))
            np.divide(numerator, coverage, out=output[:, target], where=coverage > 0)
    return output[rows]


def _validate_history_coverage(session, history, frame, alignments, policy):
    from vlfitting_history import validate_history_coverage
    return validate_history_coverage(session, history, frame, alignments, policy)


def prepare_dataset(dataset, *, grid_shape=31, latency_spread_ms=25., min_bout_age_sec=.10,
                    max_gap_sec=.10, sensory_representation="sm3_undelayed", initial_rate=.5,
                    eligibility_tau=.9, engine="auto", jax_precision="mixed",
                    value_scaling="uniform_density", missing_history_policy="error"):
    """Cache histories, controls and latency operators on retained block scores.

    Earlier history is preserved even when unscored. Missing rewards can be
    ignored only after every retained outcome and its latency dependencies.
    """
    import vallearn_joint
    import vlfitting_learners as learners
    if engine == "auto":
        import importlib.util
        engine = "jax" if importlib.util.find_spec("jax") is not None else "numpy"
    if engine not in {"jax", "numpy"}:
        raise ValueError("engine must be auto, jax or numpy")
    frames, histories, operators, session_ranges, coverage_parts = [], [], [], [], []
    if missing_history_policy not in {"error", "pause"}:
        raise ValueError("missing_history_policy must be error or pause")
    started = time.perf_counter()
    offset = 0
    for number, session in enumerate(dataset["sessions"], 1):
        session = dict(session)
        steps = session["steps"].sort_values(["trial", "step_onset_abs", "step"], kind="stable").reset_index(drop=True).copy()
        if "sm3_block_included" in steps:
            steps["vl_score_mask"] = (steps.get("vl_score_mask", pd.Series(True, index=steps.index)).fillna(False)
                                      & steps.sm3_block_included.fillna(False))
        if "sm3_history_only" in steps:
            steps["vl_score_mask"] = (steps.get("vl_score_mask", pd.Series(True, index=steps.index)).fillna(False)
                                      & ~steps.sm3_history_only.fillna(False).astype(bool))
        session["steps"] = steps
        history = learners.prepare_history(session, grid_shape=grid_shape, initial_rate=initial_rate,
            eligibility_tau=eligibility_tau, sensory_representation=sensory_representation,
            jax_precision=jax_precision)
        if history.get("n_reward_events_unassigned", 0):
            raise ValueError(f"{session.get('session_id')}: reward onsets are not all assigned to learning intervals; audit reward clocks/step coverage before fitting")
        if value_scaling == "uniform_density":
            history["value_scale"] = 1/(history["grid_cell_area"]*len(history["grid"]))
        elif value_scaling == "cluster_reference":
            history["value_scale"] = .0009285976169652917
        elif np.isscalar(value_scaling) and not isinstance(value_scaling, str) and value_scaling > 0:
            history["value_scale"] = float(value_scaling)
        else:
            raise ValueError("value_scaling must be uniform_density, cluster_reference or a fixed positive density")
        sd = history.get("sensory_sd_deg")
        if sd is not None:
            steps["sensory_sd_TLeft_deg"] = np.asarray(sd)[:, 0]
            steps["sensory_sd_TRight_deg"] = np.asarray(sd)[:, 1]
        steps["belief_value_left"] = 0.
        steps["belief_value_right"] = 0.
        steps["belief_value_delta_left_minus_right"] = 0.
        steps["_source_row"] = np.arange(len(steps))
        session["parameters"] = {**session.get("parameters", {}),
            "px_per_degree": history.get("px_per_degree", session.get("px_per_degree", np.nan))}
        frame, left, right = vallearn_joint._joint_transition_frame(session,
            latency_spread_ms=latency_spread_ms, min_bout_age_sec=min_bout_age_sec, max_gap_sec=max_gap_sec)
        if "vl_score_mask" in frame:
            frame = frame.loc[frame.vl_score_mask.fillna(False)].reset_index(drop=True)
        if "target_num" in frame:
            # One-target trials update beliefs but supply no VL2 transition
            # outcomes, even if an external input has populated their xi.
            frame = frame.loc[~pd.to_numeric(frame.target_num, errors="coerce").eq(1)].reset_index(drop=True)
        coverage_parts.append(_validate_history_coverage(
            session, history, frame, (left, right), missing_history_policy))
        if frame.empty:
            warnings.warn(f"{session.get('session_id')}: no eligible transition intervals", stacklevel=2)
            continue
        for key, default in (("animal", dataset.get("animal", "unknown")), ("dataset", "exp1"),
                             ("session_id", f"session_{number}"), ("date", ""), ("block", number)):
            frame[key] = session.get(key, default)
        frames.append(frame)
        histories.append(history)
        operators.append((left, frame["_source_row"].to_numpy(int)))
        session_ranges.append((offset, offset+len(frame)))
        offset += len(frame)
        print(f"VL2 histories ready: {number}/{len(dataset['sessions'])}; {len(frame):,} scored intervals", flush=True)
    if not frames:
        raise ValueError("No usable two-target joint SM3 transition rows; inspect loader failures and trial filters")
    return {"frame": pd.concat(frames, ignore_index=True), "histories": histories,
        "operators": operators, "session_ranges": session_ranges,
        "seconds": time.perf_counter()-started, "engine": engine, "history_coverage": pd.DataFrame(coverage_parts)}


def audit_inputs(dataset):
    """Cheap per-trial state/reward coverage audit, before sensory reconstruction."""
    from vlfitting_learners import learning_state_probabilities
    parts = []
    for session in dataset["sessions"]:
        steps = session["steps"]
        probabilities, _, slots = learning_state_probabilities(steps, session)
        temporary = steps[["trial"]].copy()
        temporary["state_available"] = np.all(np.isfinite(probabilities), axis=1)
        temporary["history_only"] = steps.get("sm3_history_only", pd.Series(False, index=steps.index)).fillna(False).to_numpy(bool)
        temporary["assumed_single_target_tracking"] = (slots >= 0) & temporary.state_available.to_numpy()
        temporary["censored_single_target_gaze"] = (slots >= 0) & ~temporary.state_available.to_numpy()
        grouped = temporary.groupby("trial", sort=False).state_available.agg(["size", "sum"]).reset_index()
        grouped["n_steps_with_assumed_single_target_tracking"] = grouped.trial.map(
            temporary.groupby("trial", sort=False).assumed_single_target_tracking.sum())
        grouped["n_steps_censored_single_target_gaze"] = grouped.trial.map(
            temporary.groupby("trial", sort=False).censored_single_target_gaze.sum())
        grouped["state_coverage"] = grouped["sum"]/grouped["size"]
        grouped["n_steps_history_only_inferred"] = grouped.trial.map(
            temporary.groupby("trial", sort=False).history_only.sum()).astype(int)
        events = session.get("events", pd.DataFrame())
        reward_counts = events.groupby("trial").size() if len(events) else pd.Series(dtype=int)
        grouped["n_rewards"] = grouped.trial.map(reward_counts).fillna(0).astype(int)
        for key in ("target_num", "background_noise", "target_visibility"):
            if key in steps:
                grouped[key] = grouped.trial.map(steps.groupby("trial")[key].first())
        for key in ("animal", "dataset", "session_id"):
            grouped[key] = session.get(key, dataset.get(key, ""))
        parts.append(grouped.rename(columns={"size": "n_steps", "sum": "n_steps_with_state"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def replay_aligned(prepared, model, parameters, active_sessions=None):
    import vlfitting_learners as learners
    parts = []
    for i, (history, (alignment, rows)) in enumerate(zip(prepared["histories"], prepared["operators"])):
        if active_sessions is not None and not active_sessions[i]:
            parts.append(np.zeros((len(rows), 2)))
            continue
        values = learners.replay_values(model, parameters, history, engine=prepared["engine"])
        parts.append(_alignment_values(np.asarray(values), alignment, rows))
    result = np.concatenate(parts)
    if np.any(~np.isfinite(result)):
        raise ValueError("Candidate learner produced missing values on the common likelihood rows")
    return result


def _forward_learner_objective(model, prepared, arrays, weight, bounds_config, likelihood, l2):
    """Forward-mode gradients through replay, without storing T x grid maps.

    Histories and alignment operators are DYNAMIC arguments. Capturing a large
    session as a Python closure would embed it in HLO and cause recompilation.
    There are <=3 learning parameters, so forward mode is memory appropriate.
    """
    import jax
    import jax.numpy as jnp
    import vlfitting_learners as learners
    active = [bool(np.any(weight[start:stop] > 0)) for start, stop in prepared["session_ranges"]]
    histories = tuple(learners.prepare_jax_arrays(h) for i, h in enumerate(prepared["histories"]) if active[i])
    operators = tuple((jnp.asarray(h["inverse_order"]),
        jnp.asarray(op["destination_rows"]), jnp.asarray(op["source_rows"]),
        jnp.asarray(op["weights"]), jnp.asarray(rows))
        for i, (h, (op, rows)) in enumerate(zip(prepared["histories"], prepared["operators"])) if active[i])
    ja = {key: jnp.asarray(value) for key, value in arrays.items()}
    jw = jnp.asarray(weight)
    def function(x, theta, histories, operators, static, weights):
        if model == "dual_timescale":
            lower = jnp.maximum(bounds_config["fast_min"], x[0]+bounds_config["min_gap"])
            ceiling = float(bounds_config["gain_bounds"][1] if bounds_config.get("fast_max") is None else bounds_config["fast_max"])
            vector = jnp.array([lower+x[1]*(ceiling-lower), x[0], x[2]])
        else:
            vector = jnp.array([x[0], x[1] if model == "pearce_hall" else 0., 0.])
        all_values = jnp.zeros((len(weight), 2))
        active_ranges = [r for i, r in enumerate(prepared["session_ranges"]) if active[i]]
        for history, (inverse, dst, src, aw, rows), (start, stop) in zip(histories, operators, active_ranges):
            values = learners.jax_replay_arrays(model, vector, history, inverse)
            # Prepared kernels give finite values for missing observations too;
            # missing outcomes were removed once from the common score rows.
            # Match JAX's current promote-accumulate-cast behavior explicitly.
            updates = aw[:, None]*values[src]
            numerator = jnp.zeros_like(values, dtype=updates.dtype).at[dst].add(updates).astype(values.dtype)
            denominator = jnp.zeros(values.shape[0]).at[dst].add(aw)
            all_values = all_values.at[start:stop].set((numerator/jnp.maximum(denominator[:, None], 1e-20))[rows])
        return objective(theta, static, all_values, weights,
                         likelihood=likelihood, l2=l2, xp=jnp)
    both = jax.jit(lambda x, theta, h, o, a, w:
        (function(x, theta, h, o, a, w), jax.jacfwd(function, argnums=0)(x, theta, h, o, a, w)))
    def evaluate(x, theta):
        value, gradient = both(jnp.asarray(x), jnp.asarray(theta), histories, operators, ja, jw)
        return float(value), np.asarray(gradient, float)
    return evaluate


def make_folds(frame, n_folds=5, cv_unit="auto", seed=2026):
    if cv_unit == "auto":
        cv_unit = "session" if frame.session_id.nunique() >= 2 else "trial"
    if cv_unit not in {"session", "trial"}:
        raise ValueError("cv_unit must be auto, session or trial")
    groups = (frame.session_id.astype(str) if cv_unit == "session" else
              frame.session_id.astype(str)+"/t"+frame.trial.astype(str))
    unique = np.asarray(pd.unique(groups))
    count = min(int(n_folds), len(unique))
    if count < 2:
        raise ValueError("Cross-validation requires at least two sessions or trials")
    # Session folds are balanced random groups. Trial folds are contiguous
    # chronological blocks: do not randomly split neighboring timepoints.
    if cv_unit == "session":
        unique = np.random.default_rng(seed).permutation(unique)
    return [(i+1, ~groups.isin(test).to_numpy(), groups.isin(test).to_numpy(), test.tolist())
            for i, test in enumerate(np.array_split(unique, count))], cv_unit


def _prediction_table(frame, arrays, values, theta, selected, model, fold, weights):
    part = frame.loc[selected, [k for k in ("animal", "dataset", "session_id", "date", "block",
        "trial", "step", "step_onset_abs", "duration_sec", "target_visibility") if k in frame]].copy()
    part["model"], part["fold"], part["weight"] = model, fold, weights[selected]
    part["value_left_z"], part["value_right_z"] = values[selected, 0], values[selected, 1]
    mapping = {"bout_age_left_sec": "previous_bout_age_left_sec", "bout_age_right_sec": "previous_bout_age_right_sec"}
    for stem in ("reward_distance", "gaze_distance"):
        for target in ("left", "right"):
            mapping[f"{stem}_{target}_deg"] = f"latency_aligned_{stem}_{target}_deg"
    for key, source in mapping.items():
        if source in frame:
            part[key] = frame.loc[selected, source].to_numpy()
    probability = likelihoods.competing_probabilities(transition_rates(theta, arrays, values), arrays["duration"])[selected]
    xi = arrays["xi"][selected]
    origin = xi.sum(axis=2)
    for i, a in enumerate("LRN"):
        for j, b in enumerate("LRN"):
            part[f"observed_xi_{a+b}"] = xi[:, i, j]
            part[f"conditional_xi_{a+b}"] = probability[:, i, j]
            part[f"predicted_xi_{a+b}"] = origin[:, i]*probability[:, i, j]
    return part.reset_index(drop=True)


def _fit_family(model, arrays, weight, values_for, *, nested, bounds_config, n_starts,
                block_cycles, maxiter, learner_maxiter, optimizer, readout_backend, likelihood, l2,
                prepared=None):
    bounds, starts = learner_coordinates(model, **bounds_config)
    if n_starts > len(starts) and bounds:
        rng = np.random.default_rng(2026)
        starts += [np.array([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(n_starts-len(starts))]
    starts = starts[:max(1, int(n_starts))]
    traces, candidates = [], []
    started = time.perf_counter()
    forward_objective = (_forward_learner_objective(model, prepared, arrays, weight,
        bounds_config, likelihood, l2) if bounds and prepared is not None
        and prepared["engine"] == "jax" and optimizer == "block_coordinate" else None)
    def evaluate(x, theta=None):
        parameters = decode_parameters(model, x, **bounds_config)
        values = values_for(model, parameters)
        fit = fit_readout(arrays, values, weight, initial=theta, no_value=model == "no_learning",
            maxiter=maxiter, readout_backend=readout_backend, likelihood=likelihood, l2=l2)
        return {**fit, "parameters": parameters, "coordinates": np.asarray(x), "values": values}
    for start_no, start in enumerate(starts, 1):
        current = evaluate(start, nested.get("theta") if nested else None)
        learner_results = []
        for cycle in range(int(block_cycles) if bounds else 0):
            theta = current["theta"]
            def fixed_loss(x):
                values = values_for(model, decode_parameters(model, x, **bounds_config))
                return float(objective(theta, arrays, values, weight, likelihood=likelihood, l2=l2))
            if optimizer == "joint":
                def profiled_loss(x):
                    return evaluate(x, theta)["objective"]
                fn = profiled_loss
            elif forward_objective is not None:
                fn = lambda x: forward_objective(x, theta)
            else:
                fn = fixed_loss
            optimized = minimize(fn, current["coordinates"], method="L-BFGS-B", bounds=bounds,
                options={"maxiter": int(learner_maxiter), "ftol": 1e-10, "gtol": 1e-6,
                         "finite_diff_rel_step": 1e-4},
                jac=True if forward_objective is not None else "3-point")
            learner_results.append({"success": bool(optimized.success), "message": str(optimized.message),
                                    "evaluations": int(optimized.nfev), "iterations": int(optimized.nit)})
            proposed = evaluate(optimized.x, theta)
            improvement = current["objective"]-proposed["objective"]
            if proposed["objective"] <= current["objective"]:
                current = proposed
            if improvement < 1e-9:
                break
        current["start"] = start_no
        current["learner_results"] = learner_results
        candidates.append(current)
        traces.append({"start": start_no, "objective": current["objective"], **current["parameters"]})
        print(f"  {model} start {start_no}/{len(starts)}: NLL={current['objective']:.8f}", flush=True)
    # These exact copied candidates GUARANTEE the known nested solutions.
    # Never let optimizer failure make PH's training optimum worse than RW.
    allowed_nested = (bounds_config["eta_bounds"][0] == 0 if model == "pearce_hall"
                      else bounds_config["gain_bounds"][0] == 0)
    if nested is not None and allowed_nested and model in {"positive_evidence", "rescorla_wagner", "pearce_hall"}:
        params = ({**nested["parameters"], "eta": 0.} if model == "pearce_hall" else {"alpha": 0.})
        values = values_for(model, params)
        candidate = {**nested, "parameters": params, "values": values, "start": "nested",
            "objective": float(objective(nested["theta"], arrays, values, weight, likelihood=likelihood, l2=l2))}
        candidates.append(candidate)
    best = min(candidates, key=lambda c: c["objective"])
    return {**best, "seconds": time.perf_counter()-started, "starts": traces}


def _fingerprint(dataset, config, prepared=None):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode())
    for session in dataset["sessions"]:
        digest.update(str(session.get("session_id")).encode())
        steps = session["steps"]
        # Include ALL history predictors/outcomes, not only timestamps. A new
        # SM3 export must never silently resume an obsolete fit.
        digest.update(pd.util.hash_pandas_object(steps, index=True).to_numpy().tobytes())
        events = session.get("events", pd.DataFrame())
        digest.update(pd.util.hash_pandas_object(events, index=True).to_numpy().tobytes())
        for column in ("raw_file", "predictions_path", "prediction_path"):
            digest.update(str(session.get(column, "")).encode())
    if prepared is not None:
        digest.update(pd.util.hash_pandas_object(prepared["frame"], index=True).to_numpy().tobytes())
        for history in prepared["histories"]:
            # These include reconstructed SM3 means/SD, geometry, exact event
            # timing, refractory and fixed scaling. A replaced joblib at the
            # same filename cannot accidentally reuse an obsolete checkpoint.
            for key, value in sorted(history.items()):
                if key.startswith("_jax"):
                    continue
                digest.update(key.encode())
                if isinstance(value, np.ndarray):
                    digest.update(str((value.shape, value.dtype)).encode())
                    digest.update(np.ascontiguousarray(value).tobytes())
                else:
                    digest.update(json.dumps(value, sort_keys=True, default=str).encode())
    for filename in ("vlfitting.py", "vlfitting_learners.py", "vlfitting_data.py", "vlfitting_history.py"):
        source = Path(__file__).with_name(filename).read_bytes()
        digest.update(checkpoint_source_bytes(filename, source))
    return digest.hexdigest()[:20]


def fit_models(dataset, *, models=None, n_folds=5, cv_unit="auto", seed=2026,
               grid_shape=31, engine="auto", sensory_representation="sm3_undelayed",
               jax_precision="mixed", value_scaling="uniform_density",
               initial_rate=.5, eligibility_tau=.9, latency_spread_ms=25.,
               min_bout_age_sec=.10, max_gap_sec=.10, likelihood="event_exposure",
               optimizer="block_coordinate", n_starts=3, block_cycles=4, maxiter=120,
               learner_maxiter=80, gain_bounds=(0., 5.), eta_bounds=(0., 1.),
               slow_bounds=(.2, 4.), fast_min=1.5, min_gap=1., weight_bounds=(.25, .75), fast_max=None,
               readout_backend="auto", l2=1e-5, session_weighting="equal",
               checkpoint_dir=None, resume=True, fit_by_animal=True, clip_acquisition_loss=True,
               n_jobs=1, missing_history_policy="error"):
    """Cross-validated fit; default independent fits for each loaded animal.

    ``joint`` profiles/refits the readout at every learner evaluation (SciPy),
    not an advertised fully differentiable JAX optimizer. ``block_coordinate``
    alternates learner and readout, with three dispersed starts by default.
    There is no hard-state thresholding, composite saccade score, or new SM3 fit.
    """
    selected_models = normalize_models(models)
    likelihood = likelihoods.normalize_likelihood(likelihood)
    if optimizer not in {"block_coordinate", "joint"}:
        raise ValueError("optimizer must be block_coordinate or joint")
    if session_weighting not in {"equal", "intervals"}:
        raise ValueError("session_weighting must be equal or intervals")
    if int(n_starts) < 1 or int(block_cycles) < 1:
        raise ValueError("n_starts and block_cycles must be positive")
    if int(n_jobs) != n_jobs or int(n_jobs) < 1:
        raise ValueError("n_jobs must be a positive fold-worker count")
    if engine == "auto":
        try:
            import jax
            engine = "jax"
        except ImportError:
            engine = "numpy"
    if engine not in {"jax", "numpy"}:
        raise ValueError("engine must be auto, jax or numpy")
    config = dict(models=list(selected_models), n_folds=n_folds, cv_unit=cv_unit, seed=seed,
        grid_shape=grid_shape, engine=engine, sensory_representation=sensory_representation,
        jax_precision=jax_precision, value_scaling=value_scaling,
        initial_rate=initial_rate, eligibility_tau=eligibility_tau, latency_spread_ms=latency_spread_ms,
        min_bout_age_sec=min_bout_age_sec, max_gap_sec=max_gap_sec, likelihood=likelihood,
        optimizer=optimizer, n_starts=n_starts, block_cycles=block_cycles, maxiter=maxiter,
        learner_maxiter=learner_maxiter, gain_bounds=gain_bounds, eta_bounds=eta_bounds,
        slow_bounds=slow_bounds, fast_min=fast_min, min_gap=min_gap, weight_bounds=weight_bounds, fast_max=fast_max,
        readout_backend=readout_backend, l2=l2, session_weighting=session_weighting,
        clip_acquisition_loss=bool(clip_acquisition_loss),
        n_jobs=int(n_jobs),
        missing_history_policy=missing_history_policy,
        fit_by_animal=fit_by_animal, evaluation="cross_validated",
        readout_parameter_names=list(READOUT_NAMES), value_scale="physical_density_fixed",
        ph_variant="reward_triggered_release_timing", state_order="LRN")
    animals = sorted(set(str(s.get("animal", dataset.get("animal", "unknown"))) for s in dataset["sessions"]))
    if len(animals) > 1 and fit_by_animal:
        outputs = []
        args = {k: v for k, v in config.items() if k in fit_models.__kwdefaults__}
        for animal in animals:
            subset = {**dataset, "animal": animal, "sessions": [s for s in dataset["sessions"] if s.get("animal") == animal]}
            print(f"Fitting animal independently: {animal}", flush=True)
            outputs.append(fit_models(subset, **{**args, "fit_by_animal": False},
                checkpoint_dir=Path(checkpoint_dir)/animal if checkpoint_dir else None, resume=resume))
        return {"schema": SCHEMA, "config": config, "animal": "both",
            "predictions": pd.concat([o["predictions"] for o in outputs], ignore_index=True),
            "fold_parameters": pd.concat([o["fold_parameters"] for o in outputs], ignore_index=True),
            "metrics": pd.concat([o["metrics"] for o in outputs], ignore_index=True),
            "history_coverage": pd.concat([o["history_coverage"] for o in outputs], ignore_index=True),
            "animal_fits": outputs, "timing": {"animal_totals_seconds": {a: o["timing"]["total_seconds"] for a, o in zip(animals, outputs)}}}
    start_time = time.perf_counter()
    prepared = prepare_dataset(dataset, grid_shape=grid_shape, engine=engine,
        sensory_representation=sensory_representation, initial_rate=initial_rate, eligibility_tau=eligibility_tau,
        latency_spread_ms=latency_spread_ms, min_bout_age_sec=min_bout_age_sec, max_gap_sec=max_gap_sec,
        jax_precision=jax_precision, value_scaling=value_scaling, missing_history_policy=missing_history_policy)
    fingerprint = _fingerprint(dataset, config, prepared=prepared)
    directory = Path(checkpoint_dir)/fingerprint if checkpoint_dir else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    frame = prepared["frame"]
    folds, actual_unit = make_folds(frame, n_folds=n_folds, cv_unit=cv_unit, seed=seed)
    config["actual_cv_unit"] = actual_unit
    cache = OrderedDict()
    cache_lock = threading.RLock()
    def values_for_all(model, params, active=None):
        key = (model, tuple(sorted(params.items())), tuple(active) if active is not None else None)
        with cache_lock:
            if key in cache:
                value = cache[key]
                cache.move_to_end(key)
                return value
        value = replay_aligned(prepared, model, params, active_sessions=active)
        with cache_lock:
            cache[key] = value
            while len(cache) > 12:
                cache.popitem(last=False)
        return value
    bounds_config = dict(gain_bounds=gain_bounds, eta_bounds=eta_bounds, slow_bounds=slow_bounds,
                         fast_min=fast_min, min_gap=min_gap, weight_bounds=weight_bounds, fast_max=fast_max)
    parameter_rows, predictions, convergence = [], [], []
    # RW is an internal nested reference when fitting PH, even if not plotted.
    internal_models = [m for m in MODELS if m in selected_models or m == "no_learning" or
                       m == "rescorla_wagner" and "pearce_hall" in selected_models]
    import joblib
    def run_fold(job):
        fold, train, test, heldout = job
        local_predictions, local_parameters, local_convergence = [], [], []
        arrays, scaling = static_arrays(frame, train)
        arrays["clip_acquisition_loss"] = np.asarray(bool(clip_acquisition_loss))
        weights = np.ones(len(frame))
        if session_weighting == "equal":
            sizes = frame.groupby("session_id")["session_id"].transform("size").to_numpy(float)
            weights = 1/sizes
            weights /= np.mean(weights[train])
        fit_weight = weights*train
        active = tuple(bool(np.any(train[start:stop])) for start, stop in prepared["session_ranges"])
        # Held-out sessions are replayed only for the selected parameters, not
        # for every optimizer candidate. Trial-fold histories stay continuous.
        values_for = lambda model, params: values_for_all(model, params, active)
        fitted = {}
        for model in internal_models:
            path = directory/f"fold_{fold:02d}_{model}.joblib" if directory else None
            if resume and path and path.is_file():
                saved = load_joblib_portable(path)
                current = saved["fit"]
                current["values"] = values_for(model, current["parameters"])
                print(f"VL2 fold {fold}/{len(folds)}: {model} resumed", flush=True)
            else:
                print(f"VL2 fold {fold}/{len(folds)}: fitting {model}", flush=True)
                nested = fitted.get("rescorla_wagner" if model == "pearce_hall" else "no_learning")
                current = _fit_family(model, arrays, fit_weight, values_for, nested=nested,
                    bounds_config=bounds_config, n_starts=n_starts, block_cycles=block_cycles,
                    maxiter=maxiter, learner_maxiter=learner_maxiter, optimizer=optimizer,
                    readout_backend=readout_backend, likelihood=likelihood, l2=l2, prepared=prepared)
                if path:
                    compact = {k: v for k, v in current.items() if k != "values"}
                    _atomic_dump({"fingerprint": fingerprint, "fit": compact, "scaling": scaling}, path)
            fitted[model] = current
            if model not in selected_models:
                continue
            values = values_for_all(model, current["parameters"])
            local_predictions.append(_prediction_table(frame, arrays, values, current["theta"], test, model, fold, weights))
            nll = float(likelihoods.transition_nll(transition_rates(current["theta"], arrays, values),
                arrays["xi"], arrays["duration"], weight=fit_weight, likelihood=likelihood))
            flags = []
            if not current["success"]:
                flags.append("readout_optimizer")
            if any(not item["success"] for item in current.get("learner_results", [])):
                flags.append("learner_optimizer")
            if model == "pearce_hall" and current["parameters"]["alpha"] < .75:
                flags.append("low_gain_eta_weak_identification")
            for name, value in current["parameters"].items():
                domains = {"eta": eta_bounds, "fast_weight": weight_bounds,
                           "alpha_slow": slow_bounds,
                           "alpha_fast": (fast_min, gain_bounds[1] if fast_max is None else fast_max)}
                domain = domains.get(name, gain_bounds)
                if model != "no_learning" and min(abs(value-domain[0]), abs(value-domain[1])) < 1e-4:
                    flags.append(name+"_at_boundary")
            local_parameters.append({"animal": ",".join(animals), "model": model, "fold": fold,
                **current["parameters"], **dict(zip(READOUT_NAMES, current["theta"])),
                "training_nll": nll, "penalized_objective": current["objective"],
                "optimizer_success": current["success"], "optimizer_message": current["message"],
                "readout_backend": current["readout_backend"],
                "readout_projected_gradient_max": current.get("readout_projected_gradient_max", np.nan),
                "learner_optimizer_success": all(r["success"] for r in current.get("learner_results", [])),
                "learner_cycles": len(current.get("learner_results", [])),
                "selected_start": current.get("start"), "model_fit_seconds": current["seconds"],
                "heldout_groups": heldout, "review_flags": ";".join(flags), "scaling": scaling})
            local_convergence.append({"animal": ",".join(animals), "model": model, "fold": fold,
                "starts": current.get("starts", []), "learner_results": current.get("learner_results", [])})
        return local_predictions, local_parameters, local_convergence
    if n_jobs == 1:
        completed = []
        for index, job in enumerate(folds, 1):
            completed.append(run_fold(job))
            print(f"VL2 folds finished: {index}/{len(folds)}", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        completed = []
        # Threads share immutable histories; do not duplicate GB-sized caches
        # in child processes. No nested model/start parallelism is created.
        with ThreadPoolExecutor(max_workers=min(n_jobs, len(folds))) as executor:
            jobs = [executor.submit(run_fold, job) for job in folds]
            for future in as_completed(jobs):
                completed.append(future.result())
                print(f"VL2 folds finished: {len(completed)}/{len(folds)}", flush=True)
    for current_predictions, current_parameters, current_convergence in completed:
        predictions.extend(current_predictions)
        parameter_rows.extend(current_parameters)
        convergence.extend(current_convergence)
    output = {"schema": SCHEMA, "config": config, "animal": ",".join(animals), "fingerprint": fingerprint,
        "predictions": pd.concat(predictions, ignore_index=True).sort_values(["fold", "model", "session_id", "trial", "step"], kind="stable").reset_index(drop=True),
        "fold_parameters": pd.DataFrame(parameter_rows).sort_values(["fold", "model"], kind="stable").reset_index(drop=True),
        "convergence": convergence, "timing": {"total_seconds": time.perf_counter()-start_time,
            "preprocessing_seconds": prepared["seconds"]}, "checkpoint_dir": str(directory) if directory else None,
        "history_coverage": prepared["history_coverage"]}
    import vlfitting_plot
    output["metrics"] = vlfitting_plot.cross_entropy_table(output)
    return output


def _atomic_dump(value, path, compress=3):
    import joblib
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        joblib.dump(value, temporary, compress=compress)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_fit(fit, path, *, overwrite=False, compress=3):
    """Save compact fit/OOF predictions, not raw ex or per-step belief maps."""
    path = Path(path)
    if path.suffix.lower() != ".joblib":
        raise ValueError("path must name a .joblib file, not a directory")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Fit already exists: {path}; use overwrite=True explicitly")
    _atomic_dump(fit, path, compress=compress)
    return path


def load_fit(path):
    """Load trusted local joblib artifacts only: pickle can execute code."""
    result = load_joblib_portable(path)
    if result.get("schema") != SCHEMA:
        raise ValueError("Not an empirical vlfitting artifact")
    return result
