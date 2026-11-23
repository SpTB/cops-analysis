"""Modern associative VL2 learners on empirical, soft-SM3 histories.

The recurrence is a small, self-contained extraction of the frozen validated
``artifacts/family_cluster_recovery/src/vlrecover.py`` replay, SHA256
adc8ea9452e3d8e5b2f74e0b5d3c9d6b3a3ff9aac356940c46f084cbae47143d.
It uses rate_shared credit, physical cell-integrated sensory distributions,
release-timing PH surprise, and independent-error dual fields. Its empirical
extensions are a soft current-target cue:
``p_left * kernel_left + p_right * kernel_right``.  Missing/N mass is not
renormalized away.  This is a conditional behavioral model, not a generative
likelihood for the SM3 labels themselves. One-target evidence assumes tracking
only with valid on-screen gaze. Unobserved learning intervals are censored:
no field/associability updates, eligibility is cleared, and timing-based PH
surprise resumes after the first subsequent observed release. Physical reward
timestamps still determine refractory intervals.

Values are normalized-field spatial DENSITIES (deg^-2), not reward rates.
The unnormalized fields used for prediction errors are reward rates (s^-1).
Values are returned in the original session['steps'] row order, BEFORE the
separate behavioral Gaussian sensorimotor-latency alignment.
"""
from __future__ import annotations

from functools import lru_cache
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtr
from cops_artifacts import load_joblib_portable
from vlfitting_data import platform_path

SCHEMA = "empirical-vl2-associative-v1"
FAMILIES = ("no_learning", "positive_evidence", "rescorla_wagner", "pearce_hall", "dual_timescale")
SOURCE_SHA256 = "adc8ea9452e3d8e5b2f74e0b5d3c9d6b3a3ff9aac356940c46f084cbae47143d"
DUAL_SLOW_MIN, DUAL_FAST_MIN, DUAL_MIN_GAP = .2, 1.5, 1.
# The fitter owns the configured gain/mixing domain. Raw replay also supports
# explicitly requested extended fits and exact single-component limits; it
# must not silently clip those parameters back to an older fitting default.
DUAL_WEIGHT_BOUNDS = (0., 1.)
SINGLE_TARGET_TRACKING_POLICY = "sole_target_tracked_only_with_valid_on_screen_gaze"
HISTORY_MEAN_COLUMNS = (
    "sm3_history_mean_left_x_deg", "sm3_history_mean_left_y_deg",
    "sm3_history_mean_right_x_deg", "sm3_history_mean_right_y_deg",
)
HISTORY_SD_COLUMNS = ("sm3_history_sd_left_deg", "sm3_history_sd_right_deg")
HISTORY_TARGET_COLUMNS = (
    "sm3_history_target_left_x_deg", "sm3_history_target_left_y_deg",
    "sm3_history_target_right_x_deg", "sm3_history_target_right_y_deg",
)


def single_target_slots(steps):
    """Canonical slot of the sole displayed target; -1 on two-target rows.

    Raw exports may retain an undisplayed targ2 position. In that case use
    the trial-onset identity permutation, never proximity to gaze/reward.
    """
    slots = np.full(len(steps), -1, dtype=int)
    if "target_num" not in steps:
        return slots
    single = pd.to_numeric(steps.target_num, errors="coerce").eq(1).to_numpy()
    slots[single] = 0
    if not single.any():
        return slots
    targets = steps[["t_left_x_px", "t_left_y_px", "t_right_x_px", "t_right_y_px"]].to_numpy(float).reshape(-1, 2, 2)
    finite = np.all(np.isfinite(targets), axis=2)
    known_order = np.zeros(len(steps), dtype=bool)
    if "target_order_swapped_at_start" in steps:
        swap = steps.target_order_swapped_at_start
        known_order = swap.notna().to_numpy()
        slots[single & known_order] = swap.loc[single & known_order].astype(bool).to_numpy(int)
    unknown = single & ~known_order
    slots[unknown & ~finite[:, 0] & finite[:, 1]] = 1
    different = np.any(~np.isclose(targets[:, 0], targets[:, 1], atol=1e-8, rtol=0), axis=1)
    if np.any(unknown & finite.all(axis=1) & different):
        raise ValueError("One-target history has two distinct stored positions but no target_order_swapped_at_start identity metadata")
    return slots


def single_target_gaze_observed(steps, session=None):
    """Finite, valid gaze inside the actual display, not the reward texture.

    An explicit gaze_on_screen column is accepted as precomputed geometry.
    Otherwise require screen_rect_px or ex.setup.screenRect in pixel units.
    """
    observed = np.zeros(len(steps), dtype=bool)
    if "target_num" not in steps or not pd.to_numeric(steps.target_num, errors="coerce").eq(1).any():
        return observed
    columns = ("gaze_x_px", "gaze_y_px")
    if not all(c in steps for c in columns):
        return observed
    gaze = steps[list(columns)].to_numpy(float)
    recorded = np.all(np.isfinite(gaze), axis=1)
    if "gaze_valid" in steps:
        recorded &= steps.gaze_valid.fillna(False).to_numpy(bool)
    if "gaze_on_screen" in steps:
        return recorded & steps.gaze_on_screen.fillna(False).to_numpy(bool)
    session = {} if session is None else session
    rect = session.get("screen_rect_px")
    if rect is None:
        ex = session.get("ex")
        setup = ex.get("setup") if isinstance(ex, dict) else getattr(ex, "setup", None)
        rect = setup.get("screenRect") if isinstance(setup, dict) else getattr(setup, "screenRect", None)
    if rect is None:
        raise ValueError("Single-target gaze gating requires actual screen_rect_px or ex.setup.screenRect (not reward_map_rect_px), or an explicit gaze_on_screen flag")
    rect = np.asarray(rect, float).reshape(-1)
    if rect.size < 4 or not np.isfinite(rect[:4]).all() or np.any(rect[2:4] <= rect[:2]):
        raise ValueError("Actual screen rectangle must be finite [left, top, right, bottom] in pixels")
    return recorded & np.all(gaze >= rect[:2], axis=1) & np.all(gaze < rect[2:4], axis=1)


def learning_state_probabilities(steps, session=None):
    """Predictor-only states: sole target tracked for valid, on-screen gaze.

    Never modify choice probabilities or pairwise transition outcomes. Missing
    two-target states remain missing; unobserved one-target rows remain unknown,
    NOT confirmed nontracking. Their learning/timing intervals are censored.
    """
    evidence = ("evidence_p_left", "evidence_p_right")
    if any(c in steps for c in evidence) and not all(c in steps for c in evidence):
        raise ValueError("Supply both explicit evidence_p_left/right predictor columns")
    columns = evidence if all(c in steps for c in evidence) else ("choice_p_left", "choice_p_right")
    probabilities = steps.loc[:, columns].to_numpy(float, copy=True)
    slots = single_target_slots(steps)
    rows = np.flatnonzero(slots >= 0)
    observed = single_target_gaze_observed(steps, session)
    probabilities[rows] = np.nan
    observed_rows = rows[observed[rows]]
    probabilities[observed_rows] = 0.
    probabilities[observed_rows, slots[observed_rows]] = 1.
    return probabilities, columns, slots


def _family(value):
    aliases = {"rw": "rescorla_wagner", "ph": "pearce_hall", "dt": "dual_timescale",
               "accumulator": "positive_evidence", "no-learning": "no_learning"}
    name = str(value).lower().replace("-", "_")
    name = aliases.get(name, name)
    if name not in FAMILIES:
        raise ValueError(f"Unknown learner {value!r}; expected {FAMILIES}")
    return name


def _parameters(family, parameters):
    p = {} if parameters is None else dict(parameters)
    gain = float(p.get("learning_gain", p.get("gain", p.get("alpha", 0.))))
    eta = float(p.get("eta", 0.))
    if not np.isfinite(gain) or not 0 <= gain <= 5:
        raise ValueError("Learning gain must be in [0, 5]")
    if family == "dual_timescale":
        slow = float(p.get("slow_gain", p.get("alpha_slow", np.nan)))
        fast = float(p.get("fast_gain", p.get("alpha_fast", np.nan)))
        weight = float(p.get("fast_weight", p.get("weight", .5)))
        if (not np.isfinite([slow, fast, weight]).all() or not DUAL_SLOW_MIN <= slow <= fast
                or fast < DUAL_FAST_MIN or fast-slow < DUAL_MIN_GAP-1e-12
                or not DUAL_WEIGHT_BOUNDS[0] <= weight <= DUAL_WEIGHT_BOUNDS[1]):
            raise ValueError("Dual replay domain: finite slow >= .2, fast >= 1.5, fast-slow >= 1, weight in [0,1]; fit bounds are configured separately")
        return np.array([fast, slow, weight])
    if not np.isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError("Eta must be in [0, 1]")
    return np.array([0. if family == "no_learning" else gain,
                     eta if family == "pearce_hall" else 0., 0.])


def _gaussian_axis_masses(axis, means, sd):
    """Exact truncated Gaussian cell integrals; never broaden tiny SDs."""
    half = .5*float(axis[1]-axis[0])
    factors = []
    for coordinate in range(2):
        delta = axis-means[..., coordinate, None]
        upper, lower = (delta+half)/sd[..., None], (delta-half)/sd[..., None]
        mass = np.maximum(np.where(lower > 0, ndtr(-lower)-ndtr(-upper),
                                   ndtr(upper)-ndtr(lower)), 0.)
        total = mass.sum(axis=-1, keepdims=True)
        if np.any(total <= np.finfo(float).tiny):
            raise ValueError("Sensory distribution cannot be resolved inside texture grid")
        factors.append(mass/total)
    return tuple(factors)


def _filter(target, available, times, speed, zero_sd, beta, q, median_dt, initial_sd):
    """Unshifted SM3 sensory recursion; identical to sm._sensory_filter_python."""
    mean = np.full_like(target, np.nan, dtype=float)
    variance = np.full(target.shape[:2], np.nan)
    for i in range(len(target)):
        valid = np.asarray(available[i], bool) & np.all(np.isfinite(target[i]), axis=1)
        indices = np.flatnonzero(valid)
        if not len(indices):
            continue
        start, stop = int(indices[0]), int(indices[-1])+1
        mu, v = target[i, start].copy(), float(initial_sd)**2
        mean[i, start], variance[i, start] = mu, v
        for j in range(start+1, stop):
            dt = float(times[i, j]-times[i, j-1])
            ratio = dt/median_dt if np.isfinite(dt) and dt > 0 and median_dt > 0 else 1.
            minus = v+q*ratio
            if valid[j]:
                r = zero_sd**2*np.exp(np.clip(beta*max(float(speed[i, j]), 0.), 0., 30.))
                k = minus/(minus+r)
                mu, v = (1-k)*mu+k*target[i, j], (1-k)*minus
            else:
                v = minus
            mean[i, j], variance[i, j] = mu, v
    return mean, np.sqrt(np.maximum(variance, 0.))


@lru_cache(maxsize=1)
def _saved_sensory_table(path, size, mtime_ns):
    """Reconstruct held-out, PRE-latency target posteriors, without new fits."""
    saved = load_joblib_portable(path)  # Only trusted, user-owned analysis artifacts.
    independent, random_cv = saved["independent"], saved["random_cv"]
    pooled = float(independent["two_stage"]["pooled_speed_scale"])
    records = []

    def evaluate(model, data, rows, fit, default_block, speed_ratio=1., typical=False):
        config = model["config"]
        rows = np.asarray(rows, int)
        zero = (float(fit["sensory_sd_typical_speed"])*np.exp(-.5*float(fit["beta_velocity"]))
                if typical else float(fit["sensory_sd_zero_speed"]))
        outputs = []
        for target_name, speed_name in (("x1", "sensory_speed_normalized_1"),
                                        ("x2", "sensory_speed_normalized_2")):
            outputs.append(_filter(np.asarray(data[target_name])[rows],
                np.asarray(data["target_available"])[rows], np.asarray(data["t_rel"])[rows],
                np.asarray(data[speed_name])[rows]*speed_ratio, zero, float(fit["beta_velocity"]),
                float(config["process_q"]), float(config["median_dt"]), float(config["initial_sensory_sd"])))
        means = np.stack([v[0] for v in outputs], axis=2)
        sds = np.stack([v[1] for v in outputs], axis=2)
        blocks = np.asarray(data.get("source_block", np.full(len(data["trial_idx"]), default_block)), int)
        for local, row in enumerate(rows):
            steps = np.asarray(data["step"])[row]
            valid = (np.isfinite(steps) & np.all(np.isfinite(means[local]), axis=(1, 2))
                     & np.all(np.isfinite(sds[local]) & (sds[local] > 0), axis=1))
            for j in np.flatnonzero(valid):
                target = np.stack((data["x1"][row, j], data["x2"][row, j]))
                records.append((int(blocks[row]), int(data["trial_idx"][row]), int(round(steps[j])),
                                *means[local, j].reshape(-1), *sds[local, j], *target.reshape(-1)))

    for block in independent["block_results"]:
        model = block["model"]
        base, data = model["sensory_model"], model["sensory_model"]["_data"]
        if str(data.get("position_unit")) != "deg":
            raise ValueError("Saved SM3 targets must be expressed in degrees")
        ratio = float(base["config"]["speed_scale"])/pooled
        for fold in model["fold_results"]:
            random_fold = next(v for v in random_cv["fold_results"] if int(v["fold"]) == int(fold["fold"]))
            for fit in fold["condition_fits"]:
                table = random_fold["block_parameter_table"]
                chosen = table.loc[(table.block.astype(int) == int(block["block"]))
                    & np.isclose(table.backgroundNoiseLvl, float(fit["backgroundNoiseLvl"]))
                    & np.isclose(table.targetVisibility, float(fit["targetVisibility"]))]
                if len(chosen) != 1:
                    raise ValueError("Ambiguous saved SM3 held-out condition parameters")
                evaluate(model, data, fit["test_rows"], chosen.iloc[0], int(block["block"]), ratio, True)
    for condition in (saved.get("no_background") or {}).get("condition_results", []):
        model = condition["model"]
        data = model["sensory_model"]["_data"]
        if "source_block" not in data:
            raise ValueError("No-background SM3 artifact lacks source-block identifiers")
        for fold in model["fold_results"]:
            for fit in fold["condition_fits"]:
                evaluate(model, data, fit["test_rows"], fit, -1)
    columns = ["block", "trial", "step", "mx0", "my0", "mx1", "my1", "sd0", "sd1",
               "tx0", "ty0", "tx1", "ty1"]
    table = pd.DataFrame.from_records(records, columns=columns)
    if table.duplicated(["block", "trial", "step"]).any():
        raise ValueError("Reconstructed SM3 posterior keys are duplicated")
    table.attrs["one_target_calibration"] = independent.get("calibration") or independent.get("two_stage", {}).get("calibration")
    return table


def _single_target_sensory(steps, targets_deg, means, sd, calibration):
    """Replay the paired saved one-target sensory calibration, without a fit.

    The tracking assumption removes identity uncertainty, NOT sensory noise.
    The same causal velocity-dependent filter is used before any latency shift.
    """
    slots = single_target_slots(steps)
    if not np.any(slots >= 0):
        return 0
    if not calibration:
        raise ValueError("One-target learning history needs the paired saved one-target sensory calibration; perfect tracking does not imply perfect perception")
    required = ("beta_velocity", "speed_scale", "process_q", "median_dt")
    if any(k not in calibration for k in required):
        raise ValueError("Saved one-target sensory calibration is incomplete")
    beta, speed_scale, q, median_dt = (float(calibration[k]) for k in required)
    initial_sd = float(calibration.get("initial_sensory_sd", 1e-3))
    if not np.isfinite([beta, speed_scale, q, median_dt, initial_sd]).all() or beta < 0 or min(speed_scale, q, median_dt, initial_sd) <= 0:
        raise ValueError("Invalid saved one-target sensory calibration")
    count = 0
    for trial, trial_rows in steps.loc[slots >= 0].groupby("trial", sort=False):
        rows = trial_rows.sort_values(["step_onset_abs", "step"], kind="stable").index.to_numpy(int)
        slot = slots[rows]
        if len(np.unique(slot)) != 1:
            raise ValueError(f"One-target identity changes within trial {trial}")
        bg = pd.to_numeric(trial_rows.background_noise, errors="coerce").unique()
        vis = pd.to_numeric(trial_rows.target_visibility, errors="coerce").unique()
        if len(bg) != 1 or len(vis) != 1:
            raise ValueError(f"One-target condition changes within trial {trial}")
        matches = [f for f in calibration.get("condition_fits", [])
                   if np.isclose(float(f["backgroundNoiseLvl"]), bg[0])
                   and np.isclose(float(f["targetVisibility"]), vis[0])]
        if len(matches) != 1:
            raise ValueError(f"No unique saved one-target sensory calibration for bg={bg[0]}, vis={vis[0]}")
        zero_sd = float(matches[0]["sensory_sd_zero_speed"])
        if not np.isfinite(zero_sd) or zero_sd <= 0:
            raise ValueError("Invalid one-target sensory SD")
        target = targets_deg[rows, slot]
        times = steps.step_onset_abs.to_numpy(float)[rows]
        available = np.all(np.isfinite(target), axis=1)
        speed = np.zeros(len(rows))
        dt = np.diff(times)
        valid = available[1:] & available[:-1] & np.isfinite(dt) & (dt > 0)
        indices = np.flatnonzero(valid)+1
        speed[indices] = np.linalg.norm(target[indices]-target[indices-1], axis=1)/dt[valid]/speed_scale
        mu, sensory_sd = _filter(target[None], available[None], times[None], speed[None],
            zero_sd, beta, q, median_dt, initial_sd)
        means[rows], sd[rows] = np.nan, np.nan
        means[rows, slot], sd[rows, slot] = mu[0], sensory_sd[0]
        count += len(rows)
    return count


def _sensory_inputs(session, steps, targets_deg, representation):
    if representation == "provided":
        means = np.asarray(session["sensory_mean_deg"], float)
        sd = np.asarray(session["sensory_sd_deg"], float)
        return means, sd, {"representation": representation, "latency_shifted": False}
    if representation == "exported_sd_true_positions":
        warnings.warn("Explicit approximation: true target positions and latency-shifted exported SM3 SD; not canonical unshifted sensory replay", RuntimeWarning)
        sd = steps[["sensory_sd_TLeft_deg", "sensory_sd_TRight_deg"]].to_numpy(float)
        return targets_deg, sd, {"representation": representation, "latency_shifted": True, "approximation": True}
    if representation != "sm3_undelayed":
        raise ValueError("sensory_representation must be sm3_undelayed, provided, or exported_sd_true_positions")
    prediction = session.get("predictions_path")
    fit_path = session.get("sm3_fit_path")
    if fit_path is None and prediction is not None:
        prediction = platform_path(prediction)
        stem = prediction.stem.removesuffix("_predictions")
        fit_path = prediction.parent.parent/"fits"/(stem+".joblib")
    if fit_path is None or not platform_path(fit_path).is_file():
        raise FileNotFoundError("Canonical sensory inputs require the matching saved SM3 joblib; supply sm3_fit_path or explicitly select the documented approximation")
    path = platform_path(fit_path).resolve()
    stat = path.stat()
    table = _saved_sensory_table(str(path), stat.st_size, stat.st_mtime_ns)
    if "prediction_block" in steps:
        block_key = steps["prediction_block"].to_numpy(int)
    elif "sm3_prediction_block" in steps:
        block_key = steps["sm3_prediction_block"].to_numpy(int)
    else:
        block_key = np.full(len(steps), int(session.get("prediction_block") or session.get("session", 1)))
    trial_key = steps.get("prediction_trial", steps.get("source_trial", steps["trial"]))
    keys = pd.DataFrame({"block": block_key, "trial": trial_key.to_numpy(int),
                         "step": steps["step"].to_numpy(int)})
    joined = keys.merge(table, on=["block", "trial", "step"], how="left", validate="many_to_one", sort=False)
    means = joined[["mx0", "my0", "mx1", "my1"]].to_numpy(float, copy=True).reshape(-1, 2, 2)
    sd = joined[["sd0", "sd1"]].to_numpy(float, copy=True)
    observed_targets = joined[["tx0", "ty0", "tx1", "ty1"]].to_numpy(float, copy=True).reshape(-1, 2, 2)
    history_only = steps.get("sm3_history_only", pd.Series(False, index=steps.index)).fillna(False).to_numpy(bool)
    if history_only.any():
        required = (*HISTORY_MEAN_COLUMNS, *HISTORY_SD_COLUMNS,
                    *HISTORY_TARGET_COLUMNS, "sm3_history_observed")
        missing = [column for column in required if column not in steps]
        if missing:
            raise ValueError("Inference-only SM3 history is missing canonical undelayed inputs: "+", ".join(missing))
        if "target_num" in steps and pd.to_numeric(steps.loc[history_only, "target_num"], errors="coerce").eq(1).any():
            raise ValueError("Inference-only two-target SM3 rows cannot replace one-target calibration")
        local_means = steps.loc[history_only, list(HISTORY_MEAN_COLUMNS)].to_numpy(float).reshape(-1, 2, 2)
        local_sd = steps.loc[history_only, list(HISTORY_SD_COLUMNS)].to_numpy(float)
        local_targets = steps.loc[history_only, list(HISTORY_TARGET_COLUMNS)].to_numpy(float).reshape(-1, 2, 2)
        observed = steps.loc[history_only, "sm3_history_observed"].fillna(False).to_numpy(bool)
        finite_inputs = (np.all(np.isfinite(local_means), axis=(1, 2))
                         & np.all(np.isfinite(local_sd) & (local_sd > 0), axis=1)
                         & np.all(np.isfinite(local_targets), axis=(1, 2)))
        if np.any(observed & ~finite_inputs):
            raise ValueError("Observed inference-only SM3 history has invalid canonical sensory inputs")
        # Sidecar values are already condition-calibrated BEFORE latency. Do
        # not substitute latency-shifted CSV SDs or overwrite retained rows.
        means[history_only] = np.where(observed[:, None, None], local_means, np.nan)
        sd[history_only] = np.where(observed[:, None], local_sd, np.nan)
        observed_targets[history_only] = local_targets
    finite = np.all(np.isfinite(observed_targets), axis=(1, 2)) & np.all(np.isfinite(targets_deg), axis=(1, 2))
    if finite.any() and not np.allclose(observed_targets[finite], targets_deg[finite], rtol=0., atol=1e-3):
        raise ValueError("Empirical target identities/coordinates disagree with saved SM3 targets")
    single_steps = _single_target_sensory(steps, targets_deg, means, sd,
                                        table.attrs.get("one_target_calibration"))
    return means, sd, {"representation": representation, "latency_shifted": False,
                       "fit_path": str(path), "fit_size": stat.st_size, "fit_mtime_ns": stat.st_mtime_ns,
                       "one_target_calibrated_steps": single_steps,
                       "history_only_inferred_steps": int(history_only.sum()),
                       "history_only_parameter_source": "saved_fold_population_zero_block_random_effects"}


def _learning_input_mask(steps, probabilities, state_available, sensory_valid):
    """Observed exposure is independent of likelihood/block eligibility.

    A known nontracking posterior [0, 0] is observed, not missing. Conversely,
    stale finite filtered states do not make an interval with missing gaze or
    required sensory kernels an observed omission. Explicit synthetic inputs
    can omit raw gaze columns, but supplied observation flags remain binding.
    """
    needed = np.isfinite(probabilities) & (probabilities > 0)
    sensory_known = sensory_valid.any(axis=1) & np.all(~needed | sensory_valid, axis=1)
    observed = np.asarray(state_available, bool) & sensory_known
    gaze_columns = ("gaze_x_px", "gaze_y_px")
    if any(column in steps for column in gaze_columns):
        if not all(column in steps for column in gaze_columns):
            raise ValueError("Learning gaze requires both gaze_x_px and gaze_y_px")
        observed &= np.all(np.isfinite(steps[list(gaze_columns)].to_numpy(float)), axis=1)
    for column in ("gaze_valid", "gaze_on_screen"):
        if column in steps:
            observed &= steps[column].fillna(False).to_numpy(bool)
    history_only = steps.get("sm3_history_only", pd.Series(False, index=steps.index)).fillna(False).to_numpy(bool)
    if history_only.any():
        if "sm3_history_observed" not in steps:
            raise ValueError("Inference-only history requires an explicit observation mask")
        observed[history_only] &= steps.loc[history_only, "sm3_history_observed"].fillna(False).to_numpy(bool)
    return observed


def prepare_history(session, grid_shape=31, initial_rate=.5, eligibility_tau=.9,
                    refractory=None, *, sensory_representation="sm3_undelayed",
                    prior_type="uniform", prior_sd_deg=12., max_rate=30.,
                    reference_area_deg2=1., value_scale=1., jax_precision="float64"):
    """Prepare one PH/RW/DT learning history; reset only per physical session.

    No true reward-center, point accumulator, or programmed threshold is used
    for learning. Session['reward_map_rect_px'] and ['px_per_degree'] may be
    supplied explicitly; otherwise task geometry is read with rewlearn.
    One-target trials assume the sole target is tracked only with valid,
    on-screen gaze, with saved one-target sensory uncertainty. Missing gaze
    censors learning/timing evidence, not the physical reward timestamps.
    Missing two-target SM3/state/sensory/gaze evidence is also censored; it
    never becomes a forced nontracking label or a surprising omission.
    """
    steps = session["steps"].copy().reset_index(drop=True)
    if not len(steps):
        raise ValueError("No steps in learning history")
    n = int(grid_shape)
    if n != grid_shape or n < 3:
        raise ValueError("grid_shape must be an integer >=3")
    if jax_precision not in {"float64", "mixed"}:
        raise ValueError("jax_precision must be float64 or mixed")
    if not np.isfinite([initial_rate, eligibility_tau, max_rate, reference_area_deg2, value_scale]).all() or not 0 < initial_rate < max_rate or min(eligibility_tau, reference_area_deg2, value_scale) <= 0:
        raise ValueError("Invalid rate, eligibility, physical area, or value scale")
    rect = session.get("reward_map_rect_px")
    if rect is None:
        import rewlearn
        rect = rewlearn._reward_map_rect(session["ex"])
    rect = np.asarray(rect, float)
    ppd = session.get("px_per_degree")
    if ppd is None:
        ppd = np.nanmedian(steps["reward_sigma_px"].to_numpy(float)/steps["reward_sigma_deg"].to_numpy(float))
    ppd = float(ppd)
    if rect.shape != (4,) or not np.isfinite(rect).all() or not np.isfinite(ppd) or ppd <= 0:
        raise ValueError("Finite texture rectangle and positive pixels/degree required")
    if not np.isclose(rect[2]-rect[0], rect[3]-rect[1]):
        raise ValueError("Associative physical grid requires a square texture")
    center = .5*(rect[:2]+rect[2:])
    half = .5*(rect[2]-rect[0])/ppd
    axis = -half+(np.arange(n)+.5)*(2*half/n)
    gx, gy = np.meshgrid(axis, axis)
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    area = float((2*half/n)**2)
    if prior_type == "uniform":
        prior = np.ones(n*n)
    elif prior_type == "gaussian":
        if not np.isfinite(prior_sd_deg) or prior_sd_deg <= 0:
            raise ValueError("prior_sd_deg must be positive")
        prior = np.exp(-.5*np.sum(grid*grid, axis=1)/float(prior_sd_deg)**2)
    else:
        raise ValueError("prior_type must be uniform or gaussian")
    initial = np.clip(initial_rate*prior/prior.max(), 1e-9, max_rate)
    raw_target = steps[["t_left_x_px", "t_left_y_px", "t_right_x_px", "t_right_y_px"]].to_numpy(float).reshape(-1, 2, 2)
    target = (raw_target-center)/ppd
    means, sd, provenance = _sensory_inputs(session, steps, target, sensory_representation)
    if means.shape != (len(steps), 2, 2) or sd.shape != (len(steps), 2):
        raise ValueError("Sensory inputs must match original step rows, targets and coordinates")
    probabilities, probability_columns, single_slots = learning_state_probabilities(steps, session)
    state_available = np.all(np.isfinite(probabilities), axis=1)
    if np.any(np.isfinite(probabilities) & ((probabilities < -1e-8) | (probabilities > 1+1e-8))):
        raise ValueError("SM3 target probabilities must be in [0,1]")
    if np.any(np.nansum(probabilities, axis=1) > 1+1e-6):
        raise ValueError("SM3 target probability sum exceeds one")
    valid = np.all(np.isfinite(means), axis=-1) & np.isfinite(sd) & (sd > 0)
    single_rows = np.flatnonzero(single_slots >= 0)
    valid[single_rows, 1-single_slots[single_rows]] = False
    input_observed = _learning_input_mask(steps, probabilities, state_available, valid)
    probabilities = np.where(valid & np.isfinite(probabilities), np.maximum(probabilities, 0.), 0.)
    safe_means = np.where(valid[..., None], means, 0.)
    safe_sd = np.where(valid, sd, 1.)
    order = steps.sort_values(["trial", "step_onset_abs", "step"], kind="stable").index.to_numpy(int)
    inverse = np.argsort(order)
    onset = steps["step_onset_abs"].to_numpy(float)[order]
    offset = steps["step_offset_abs"].to_numpy(float)[order]
    if not np.isfinite(onset).all() or not np.isfinite(offset).all() or np.any(offset <= onset):
        raise ValueError("Every learning interval needs finite increasing onset/offset")
    trial = steps["trial"].to_numpy(int)[order]
    trial_start = np.r_[True, trial[1:] != trial[:-1]]
    if refractory is None:
        if "reward_duration_sec" in session:
            refractory = float(session["reward_duration_sec"])
        else:
            import vallearn
            refractory = vallearn.reward_refractory_period_sec(session)
    refractory = float(refractory)
    if not np.isfinite(refractory) or refractory < 0:
        raise ValueError("Refractory period must be finite and nonnegative")
    events = session.get("events", pd.DataFrame())
    lookup = {}
    if len(events):
        if events.duplicated(["trial", "reward_time_abs"]).any():
            raise ValueError("Duplicate physical reward onsets in empirical history")
        for (tr, step), group in events.groupby(["trial", "step"], sort=False):
            lookup[(int(tr), int(step))] = np.sort(group["reward_time_abs"].to_numpy(float))
    # Event joins use ordered integer arrays, not two mixed-type pandas row
    # materializations per step (hundreds of thousands per physical file).
    # The empty event array is read-only here and safe to share across rows.
    no_events = np.empty(0)
    ordered_steps = steps["step"].to_numpy(np.int64)[order]
    event_lists = [lookup.get((int(tr), int(st)), no_events)
                   for tr, st in zip(trial, ordered_steps)]
    slots = max(1, max(map(len, event_lists)))
    event_times = np.zeros((len(steps), slots))
    event_count = np.array([len(v) for v in event_lists], int)
    for i, values in enumerate(event_lists):
        if not np.isfinite(values).all() or np.any(values < onset[i]-1e-9) or np.any(values > offset[i]+1e-9):
            raise ValueError("Reward onsets must lie inside their assigned step intervals")
        event_times[i, :len(values)] = values
    prepared = dict(schema=SCHEMA, grid=grid, axis=axis, grid_cell_area=area,
        initial_shape=initial, initial_rate=float(initial_rate), maximum_rate=float(max_rate),
        eligibility_tau=float(eligibility_tau), refractory_period=refractory,
        credit_scale=float(reference_area_deg2)/area, readout_scale=1./area,
        value_scale=float(value_scale), order=order, inverse_order=inverse,
        onset=onset, offset=offset, trial_start=trial_start, event_times=event_times,
        event_count=event_count, probabilities=probabilities[order], sensory_valid=valid,
        sensory_means_deg=means.copy(), sensory_sd_deg=sd.copy(), px_per_degree=ppd,
        reward_map_rect_px=rect, texture_center_px=center, sensory_provenance=provenance,
        source_sha256=SOURCE_SHA256, n_steps=len(steps), prior_type=prior_type)
    prepared["predictor_probability_columns"] = probability_columns
    prepared["state_probability_available"] = state_available
    single = single_slots >= 0
    prepared["single_target_tracking_assumed"] = single & state_available
    prepared["single_target_tracking_censored"] = single & ~state_available
    prepared["learning_input_available"] = input_observed.copy()
    prepared["learning_interval_observed"] = input_observed[order]
    prepared["learning_observation_policy"] = "finite_state_required_sensory_and_recorded_gaze"
    prepared["missing_input_censoring_policy"] = "pause_updates_clear_eligibility_censor_first_subsequent_reward_timing"
    prepared["single_target_tracking_policy"] = SINGLE_TARGET_TRACKING_POLICY
    prepared["single_target_censoring_policy"] = "pause_updates_clear_eligibility_censor_first_subsequent_reward_timing"
    prepared["n_reward_events_censored_single_target_gaze"] = int(event_count[prepared["single_target_tracking_censored"][order]].sum())
    prepared["n_reward_events_censored_missing_inputs"] = int(event_count[~prepared["learning_interval_observed"]].sum())
    prepared["jax_precision"] = jax_precision
    prepared["n_reward_events_total"] = len(events)
    prepared["n_reward_events_assigned"] = int(event_count.sum())
    prepared["n_reward_events_unassigned"] = len(events)-int(event_count.sum())
    # Only O(T * targets * grid_side) cache; no dense T x locations tensor.
    fx, fy = _gaussian_axis_masses(axis, safe_means[order], safe_sd[order])
    prepared["factor_x"], prepared["factor_y"] = fx, fy
    prepared["coverage"] = history_coverage(session, prepared)
    return prepared


def history_coverage(session, prepared):
    """Per-trial audit of observed learning inputs, NOT a likelihood filter.

    Missing state/sensory/gaze inputs differ from known nontracking (zero
    tracking mass). Physical rewards remain in the history for refractory
    bookkeeping, but unobserved intervals do not update fields, associability
    or reward-timing surprise.
    This table makes that limitation explicit, especially for one-target or
    no-background controls absent from a particular saved SM3 artifact.
    """
    steps = session["steps"].reset_index(drop=True)
    if len(steps) != prepared["n_steps"]:
        raise ValueError("Coverage audit session differs from prepared history")
    inverse = prepared["inverse_order"]
    event_count = prepared["event_count"][inverse]
    state = np.asarray(prepared["state_probability_available"], bool)
    sensory = np.asarray(prepared["sensory_valid"], bool)
    observed = np.asarray(prepared["learning_interval_observed"], bool)[inverse]
    duration = (np.asarray(prepared["offset"])-np.asarray(prepared["onset"]))[inverse]
    history_only = steps.get("sm3_history_only", pd.Series(False, index=steps.index)).fillna(False).to_numpy(bool)
    mass = prepared["probabilities"][inverse].sum(axis=1)
    table = pd.DataFrame(dict(trial=steps.trial.to_numpy(int),
        n_steps=1, n_steps_with_state=state.astype(int),
        n_steps_with_any_sensory=sensory.any(axis=1).astype(int),
        n_steps_with_both_sensory=sensory.all(axis=1).astype(int),
        n_steps_with_learning_inputs=observed.astype(int),
        n_steps_censored_missing_inputs=(~observed).astype(int),
        n_steps_history_only_inferred=history_only.astype(int),
        observed_learning_exposure_sec=duration*observed,
        unobserved_learning_exposure_sec=duration*(~observed),
        n_steps_with_assumed_single_target_tracking=np.asarray(prepared["single_target_tracking_assumed"], int),
        n_steps_censored_single_target_gaze=np.asarray(prepared["single_target_tracking_censored"], int),
        n_reward_events_censored_single_target_gaze=event_count*np.asarray(prepared["single_target_tracking_censored"], int),
        n_reward_events=event_count,
        n_reward_events_without_state=event_count*(~state),
        n_reward_events_without_sensory=event_count*(~sensory.any(axis=1)),
        n_reward_events_without_learning_inputs=event_count*(~observed),
        n_reward_events_with_zero_tracking_mass=event_count*(mass <= 0)))
    columns = list(table.columns[1:])
    result = table.groupby("trial", sort=False)[columns].sum().reset_index()
    for column in ("target_num", "background_noise", "target_visibility", "joint_block"):
        if column in steps:
            first = steps.groupby("trial", sort=False)[column].first()
            result[column] = result.trial.map(first)
    result["learning_input_coverage"] = result.n_steps_with_learning_inputs/result.n_steps
    result["session_id"] = session.get("session_id", "")
    result["predictor_state_estimate"] = session.get("predictor_state_estimate", session.get("state_estimate", "unspecified"))
    result["sensory_representation"] = prepared["sensory_provenance"]["representation"]
    return result


def _numpy_replay(family, vector, prepared, snapshot_indices, *, initial_state=None,
                  start_ordered=0, stop_ordered=None, state_callback=None, clip_callback=None):
    """Reference recurrence, with optional raw-state observations/resume.

    The default call is unchanged. State callbacks observe existing numerical
    boundaries only and never insert exposure segments. Restarts are supported
    at pre-step and post-step boundaries; event-boundary states are observable
    but intentionally not accepted as a restart cursor inside a step.
    Optional clip callbacks receive scalar counts of strict pre-clip bound
    violations from the original update calls, not field-bound occupancy.
    Neither callback changes the original update arithmetic or subdivisions.
    """
    fast = prepared["initial_shape"].copy()
    slow = fast.copy()
    trace = np.zeros_like(fast)
    associability, hazard, refractory_until = 1., 0., -np.inf
    timing_known = True
    start_ordered = int(start_ordered)
    stop_ordered = prepared["n_steps"] if stop_ordered is None else int(stop_ordered)
    if not 0 <= start_ordered <= stop_ordered <= prepared["n_steps"]:
        raise IndexError("Replay range lies outside ordered history")
    if initial_state is not None:
        if initial_state.get("phase") not in {"pre_step", "post_step"}:
            raise ValueError("Raw-state restart must be at an original step boundary")
        if int(initial_state["next_ordered_row"]) != start_ordered:
            raise ValueError("Raw-state cursor disagrees with replay start")
        if initial_state.get("family", family) != family:
            raise ValueError("Raw state belongs to a different learner family")
        fast = np.asarray(initial_state["fast"]).copy()
        slow = np.asarray(initial_state.get("slow", prepared["initial_shape"])).copy()
        trace = np.asarray(initial_state["eligibility"]).copy()
        if any(value.shape != prepared["initial_shape"].shape for value in (fast, slow, trace)):
            raise ValueError("Raw-state spatial shape disagrees with history")
        if any(not np.isfinite(value).all() for value in (fast, slow, trace)):
            raise ValueError("Raw-state fields must be finite")
        associability, hazard = float(initial_state["associability"]), float(initial_state["hazard"])
        refractory_until = float(initial_state["refractory_until"])
        timing_known = bool(initial_state["timing_known"])
    is_dual, is_positive = family == "dual_timescale", family in {"positive_evidence", "no_learning"}
    positive = vector[0]
    negative = 0. if is_positive else positive
    eta = vector[1] if family == "pearce_hall" else 0.
    slow_gain, weight = (vector[1], vector[2]) if is_dual else (0., 0.)
    values = (np.empty((prepared["n_steps"], 2)) if start_ordered == 0 and stop_ordered == prepared["n_steps"]
              else np.full((prepared["n_steps"], 2), np.nan))
    snapshots = {}

    def field():
        return weight*fast+(1-weight)*slow if is_dual else fast

    def clip_update(raw, component, event):
        if clip_callback is not None:
            # Bounded summaries only: the observer cannot alter the raw field.
            clip_callback(dict(component=component, event=event,
                lower_hits=int(np.count_nonzero(raw < 1e-9)),
                upper_hits=int(np.count_nonzero(raw > prepared["maximum_rate"])),
                evaluated_cells=int(raw.size), update_count=1))
        return np.clip(raw, 1e-9, prepared["maximum_rate"])

    def publish(phase, i, at, event_index=-1):
        if state_callback is not None:
            # Arrays are borrowed read-only during the callback. A consumer
            # retaining a state must copy them before the recurrence continues.
            state_callback(dict(schema="vl2-raw-state-v1", family=family,
                engine="numpy_float64_reference", phase=phase, ordered_row=int(i),
                original_row=int(prepared["order"][i]),
                next_ordered_row=int(i+1 if phase == "post_step" else i),
                event_index=int(event_index), time_abs=float(at), fast=fast, slow=slow,
                eligibility=trace, associability=float(associability), hazard=float(hazard),
                refractory_until=float(refractory_until), timing_known=bool(timing_known)))

    def segment(start, stop, cue):
        nonlocal fast, slow, trace, hazard
        duration = max(stop-max(start, refractory_until), 0.)
        if duration <= 0:
            return
        decay = np.exp(-duration/prepared["eligibility_tau"])
        trace = decay*trace+(1-decay)*cue*prepared["credit_scale"]
        # Compute hazard BEFORE either own-field negative update.
        hazard += float(cue @ field())*duration
        expected_fast = float(cue @ fast)*duration
        expected_slow = float(cue @ slow)*duration
        fast = clip_update(fast-negative*associability*trace*expected_fast, "fast", "omission")
        if is_dual:
            slow = clip_update(slow-slow_gain*trace*expected_slow, "slow", "omission")

    for i in range(start_ordered, stop_ordered):
        if prepared["trial_start"][i]:
            trace[:] = 0.
            refractory_until, hazard = -np.inf, 0.
            timing_known = True
        publish("pre_step", i, prepared["onset"][i])
        fx, fy = prepared["factor_x"][i], prepared["factor_y"][i]
        kernels = (fy.T[:, None, :]*fx.T[None, :, :]).reshape(-1, 2)
        belief = field()/field().sum()
        values[i] = (belief @ kernels)*prepared["readout_scale"]/prepared["value_scale"]
        original_i = int(prepared["order"][i])
        if original_i in snapshot_indices:
            snapshots[original_i] = belief.copy()
        if not prepared["learning_interval_observed"][i]:
            # Missing state/sensory/gaze is unobserved evidence, not
            # zero expected reward. Do not learn from a stale trace or count
            # the unknown interval as a surprising omission/release.
            trace[:] = 0.
            hazard, timing_known = 0., False
            if state_callback is not None:
                for event_index, event in enumerate(prepared["event_times"][i, :prepared["event_count"][i]]):
                    publish("pre_reward", i, event, event_index)
                    refractory_until = float(event)+prepared["refractory_period"]
                    publish("post_reward", i, event, event_index)
            elif prepared["event_count"][i]:
                refractory_until = float(prepared["event_times"][i, prepared["event_count"][i]-1])+prepared["refractory_period"]
            publish("post_step", i, prepared["offset"][i])
            continue
        cue = kernels @ prepared["probabilities"][i]
        start = float(prepared["onset"][i])
        for event_index, event in enumerate(prepared["event_times"][i, :prepared["event_count"][i]]):
            segment(start, float(event), cue)
            publish("pre_reward", i, event, event_index)
            surprise = abs(1.-2.*np.exp(-hazard))
            fast = clip_update(fast+positive*associability*trace, "fast", "reward")
            if is_dual:
                slow = clip_update(slow+slow_gain*trace, "slow", "reward")
            if family == "pearce_hall" and timing_known:
                associability += eta*(surprise-associability)
            timing_known = True
            trace[:] = 0.
            hazard = 0.
            refractory_until = float(event)+prepared["refractory_period"]
            start = float(event)
            publish("post_reward", i, event, event_index)
        segment(start, float(prepared["offset"][i]), cue)
        publish("post_step", i, prepared["offset"][i])
    return values[prepared["inverse_order"]], snapshots


@lru_cache(maxsize=5)
def _jax_function(family):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    def replay(vector, arrays):
        initial, factors_x, factors_y, probabilities, onset, offset, trial_start, event_times, counts, observed, constants = arrays
        # Small clock arithmetic stays float64 even in mixed precision. Cast
        # spatial/learning constants explicitly so grid states remain float32.
        credit, readout, tau, _, maximum, scale = constants.astype(initial.dtype)
        clock_dtype = onset.dtype
        refractory = constants[3].astype(clock_dtype)
        dual = family == "dual_timescale"
        positive = vector[0]
        negative = 0. if family in {"positive_evidence", "no_learning"} else positive
        eta = vector[1] if family == "pearce_hall" else 0.
        slow_gain, weight = (vector[1], vector[2]) if dual else (0., 0.)

        def field(fast, slow):
            return weight*fast+(1-weight)*slow if dual else fast

        def segment(carry, start, stop, cue):
            fast, slow, trace, until, associability, hazard, timing_known = carry
            clock_duration = jnp.maximum(stop-jnp.maximum(start, until), 0.)
            duration = clock_duration.astype(fast.dtype)
            decay = jnp.exp(-duration/tau)
            trace = decay*trace+(1.-decay)*cue*credit
            hazard = hazard+jnp.sum(cue*field(fast, slow)).astype(clock_dtype)*clock_duration
            updated_fast = jnp.clip(fast-negative*associability*trace*jnp.sum(cue*fast)*duration, 1e-9, maximum)
            updated_slow = jnp.clip(slow-slow_gain*trace*jnp.sum(cue*slow)*duration, 1e-9, maximum) if dual else slow
            return updated_fast, updated_slow, trace, until, associability, hazard, timing_known

        def step(carry, inputs):
            fx, fy, probability, start, stop, reset, events, count, observation_known = inputs
            fast, slow, trace, until, associability, hazard, timing_known = carry
            carry = (fast, slow, jnp.where(reset, 0., trace), jnp.where(reset, -jnp.inf, until),
                     associability, jnp.where(reset, 0., hazard), jnp.where(reset, True, timing_known))
            kernels = (fy.T[:, None, :]*fx.T[None, :, :]).reshape(-1, 2)
            value_field = field(fast, slow)
            belief = value_field/jnp.sum(value_field)
            values = (belief @ kernels)*readout/scale
            cue = kernels @ probability

            def event_step(j, state):
                current, cursor = state
                def update(state):
                    current, cursor = state
                    current = segment(current, cursor, events[j], cue)
                    fast, slow, trace, until, associability, hazard, timing_known = current
                    surprise = jnp.abs(1.-2.*jnp.exp(-hazard)).astype(associability.dtype)
                    fast = jnp.clip(fast+positive*associability*trace, 1e-9, maximum)
                    if dual:
                        slow = jnp.clip(slow+slow_gain*trace, 1e-9, maximum)
                    if family == "pearce_hall":
                        associability = jnp.where(timing_known, associability+eta*(surprise-associability), associability)
                    return ((fast, slow, jnp.zeros_like(trace), events[j]+refractory,
                             associability, jnp.asarray(0., clock_dtype), jnp.asarray(True)), events[j])
                return jax.lax.cond(j < count, update, lambda state: state, (current, cursor))

            def observed_step(carry):
                carry, cursor = jax.lax.fori_loop(0, events.shape[0], event_step, (carry, start))
                return segment(carry, cursor, stop, cue)

            def censored_step(carry):
                fast, slow, trace, until, associability, hazard, timing_known = carry
                last_event = events[jnp.maximum(count-1, 0)]
                return (fast, slow, jnp.zeros_like(trace), jnp.where(count > 0, last_event+refractory, until),
                        associability, jnp.asarray(0., clock_dtype), jnp.asarray(False))
            return jax.lax.cond(observation_known, observed_step, censored_step, carry), values

        carry = (initial, initial, jnp.zeros_like(initial), jnp.asarray(-jnp.inf, clock_dtype),
                 jnp.asarray(1., initial.dtype), jnp.asarray(0., clock_dtype), jnp.asarray(True))
        return jax.lax.scan(step, carry, (factors_x, factors_y, probabilities, onset, offset,
                                         trial_start, event_times, counts, observed))[1]
    return jax.jit(replay)


def _relative_device_clocks(prepared, dtype):
    """Rebase epoch clocks in float64 before any device-precision conversion.

    Keep original clocks for NumPy replay, provenance and plotting. Only valid
    event slots represent clocks; padded slots must remain zero. Rebasing is
    once per physical session, not at reward-block changes or trial boundaries.
    """
    onset = np.asarray(prepared["onset"], dtype=np.float64)
    offset = np.asarray(prepared["offset"], dtype=np.float64)
    events = np.asarray(prepared["event_times"], dtype=np.float64)
    counts = np.asarray(prepared["event_count"])
    if (onset.ndim != 1 or not len(onset) or offset.shape != onset.shape
            or events.ndim != 2 or len(events) != len(onset) or counts.shape != onset.shape
            or np.any(counts < 0) or np.any(counts > events.shape[1])):
        raise ValueError("Invalid learning-clock array shapes or reward counts")
    valid = np.arange(events.shape[1])[None, :] < counts[:, None]
    if (not np.isfinite(onset).all() or not np.isfinite(offset).all()
            or not np.isfinite(events[valid]).all() or np.any(offset < onset)):
        raise ValueError("Learning clocks must be finite with nonnegative intervals")
    origin = float(onset[0])
    event_relative = np.zeros_like(events)
    np.subtract(events, origin, out=event_relative, where=valid)
    clocks = {"onset": np.asarray(onset-origin, dtype=dtype),
              "offset": np.asarray(offset-origin, dtype=dtype),
              "event_times": np.asarray(event_relative, dtype=dtype)}
    if any(not np.isfinite(value).all() for value in clocks.values()):
        raise ValueError("Relative learning clocks exceed device precision; use jax_precision='float64'")
    duration = clocks["offset"]-clocks["onset"]
    positive = offset > onset
    if np.any(positive & (duration <= 0)):
        raise ValueError("Device precision collapses positive learning intervals; use jax_precision='float64'")
    reward_times = clocks["event_times"]
    if np.any(valid & ((reward_times < clocks["onset"][:, None])
                       | (reward_times > clocks["offset"][:, None]))):
        raise ValueError("Relative reward times fall outside their assigned learning intervals")
    refractory = float(prepared["refractory_period"])
    if refractory > 0 and np.any(reward_times[valid]+np.asarray(refractory, dtype=dtype)
                                  <= reward_times[valid]):
        raise ValueError("Device precision loses the reward refractory period; use jax_precision='float64'")
    audit = dict(policy="physical-session-relative-float64-v3", time_origin_abs=origin,
        device_dtype=str(np.dtype(dtype)), n_intervals=len(onset),
        collapsed_positive_intervals=int(np.count_nonzero(positive & (duration <= 0))),
        min_positive_duration_sec=float(np.min(duration[positive])) if positive.any() else None,
        max_duration_sec=float(np.max(duration)),
        max_duration_abs_error_sec=float(np.max(np.abs(duration.astype(np.float64)-(offset-onset)))))
    return clocks, audit


def prepare_jax_arrays(prepared):
    """Cache compact device arrays without embedding them in a JIT closure.

    The last tuple entry is [credit_scale,readout_scale,tau,refractory,
    maximum_rate,value_scale]. Metadata scaling is checked when reusing the
    cache, so explicitly changing common value units before fitting is safe.
    Absolute clocks are rebased and retained in float64 in BOTH modes. Spatial
    fields remain float32 in mixed mode; only small clock arithmetic uses
    float64. This preserves subsecond timing even for Unix epoch inputs.
    Array-valued history inputs must be treated as immutable after preparation.
    """
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    constants = [prepared["credit_scale"], prepared["readout_scale"], prepared["eligibility_tau"],
                 prepared["refractory_period"], prepared["maximum_rate"], prepared["value_scale"]]
    origin = float(np.asarray(prepared["onset"], dtype=np.float64)[0])
    signature = ("session-relative-float64-clock-v3", prepared.get("jax_precision", "float64"), origin, *constants)
    if prepared.get("_jax_arrays_signature") != signature:
        names = ("initial_shape", "factor_x", "factor_y", "probabilities", "onset", "offset",
                 "trial_start", "event_times", "event_count", "learning_interval_observed")
        dtype = jnp.float32 if prepared.get("jax_precision") == "mixed" else jnp.float64
        clocks, audit = _relative_device_clocks(prepared, np.float64)
        prepared["_jax_arrays"] = tuple(
            jnp.asarray(clocks[name], dtype=jnp.float64) if name in clocks else
            jnp.asarray(prepared[name], dtype=(
                dtype if np.issubdtype(np.asarray(prepared[name]).dtype, np.floating) else None))
            for name in names)+(jnp.asarray(constants, dtype=jnp.float64),)
        prepared["_jax_arrays_signature"] = signature
        prepared["_jax_clock_audit"] = audit
    return prepared["_jax_arrays"]


def jax_replay_arrays(family, vector, arrays, inverse_order):
    """Differentiable replay with all history arrays passed dynamically.

    Optimizer vectors use physical parameters [gain,eta,0] or
    [fast_gain,slow_gain,fast_weight]. Family is static/Python metadata;
    arrays and inverse_order can be JAX tracers passed to an outer JIT.
    No bound clipping or validation is performed inside this low-level API.
    """
    import jax.numpy as jnp
    values = _jax_function(_family(family))(jnp.asarray(vector, dtype=arrays[0].dtype), arrays)
    return values[jnp.asarray(inverse_order)]


def jax_replay_values(family, vector, prepared):
    """Differentiable physical-parameter replay, in ORIGINAL step-row order."""
    return jax_replay_arrays(family, vector, prepare_jax_arrays(prepared), prepared["inverse_order"])


def replay_values(family, parameters, prepared, *, engine="numpy", snapshot_indices=None):
    """Return pre-step target spatial densities; optional maps are also PRE-step.

    snapshot_indices refer to original step rows, and return a dictionary
    ``{original_row: normalized_grid_mass}``. JAX snapshots deliberately use
    the independent NumPy reference to avoid retaining full spatial histories.
    """
    family = _family(family)
    vector = _parameters(family, parameters)
    indices = set() if snapshot_indices is None else set(int(i) for i in snapshot_indices)
    if any(i < 0 or i >= prepared["n_steps"] for i in indices):
        raise IndexError("Snapshot row outside prepared history")
    if engine == "numpy":
        values, maps = _numpy_replay(family, vector, prepared, indices)
    elif engine == "jax":
        values = np.asarray(jax_replay_values(family, vector, prepared))
        maps = _numpy_replay(family, vector, prepared, indices)[1] if indices else {}
    else:
        raise ValueError("engine must be numpy or jax")
    return values if snapshot_indices is None else (values, maps)
