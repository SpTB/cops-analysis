"""Compact fitting and plotting API for the two-target identity HMM.

The public workflow is:

    model = fit_tid(data_file)
    save_tid(model)
    plot_tid_params(model)
    plot_tid_trial(33, preds="single", model=model)

Target identities are canonicalized once per trial: TLeft is whichever target
starts on the left.  They are never re-ordered later in the trial.
"""

from __future__ import annotations

import csv
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, logsumexp

import sm as _sm


_ACTIVE_MODEL = None
DEFAULT_TID_ROOT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health\cops_project\output\exp1\hmm\tid"
)


def _switch_probability_to_log_rate(probability, dt):
    """Convert a per-step switch probability to log hazard (1/s)."""
    probability = np.clip(np.asarray(probability, dtype=float), 1e-12, 1.0 - 1e-12)
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive when converting switch probability")
    return np.log(-np.log1p(-probability) / dt)


def _switch_log_rate_to_probability(log_rate, dt):
    """Convert an unconstrained log switch hazard to probability per step."""
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive when converting switch rate")
    return -np.expm1(-np.exp(np.asarray(log_rate, dtype=float)) * dt)


def select_tid_file(initial_dir=None):
    """Open a native file chooser for a MATLAB target-ID export."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("The optional file chooser requires tkinter") from exc
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select two-target LQG export",
        initialdir=str(Path(initial_dir or ".").expanduser().resolve()),
        filetypes=[("MATLAB files", "*.mat"), ("All files", "*.*")],
    )
    root.destroy()
    if not selected:
        raise RuntimeError("No data file was selected")
    return Path(selected)


def _field(container, name, default=None):
    if isinstance(container, dict):
        return container.get(name, default)
    return getattr(container, name, default)


def _as_positions(value, name):
    value = np.asarray(value, dtype=float)
    if value.ndim != 3 or value.shape[-1] != 2:
        raise ValueError(f"{name} must have shape (trials, time, 2); got {value.shape}")
    return value


def _trial_vector(export, base, n_trials):
    candidates = (
        _field(base, "trialIdx"),
        _field(_field(export, "trialMeta", {}), "trialIdx"),
        _field(export, "trialIdx"),
    )
    for value in candidates:
        if value is not None and np.asarray(value).size == n_trials:
            return np.asarray(value).reshape(-1).astype(int)
    return np.arange(1, n_trials + 1)


def _time_matrix(export, base, n_trials, n_time, name, default):
    for value in (_field(base, name), _field(export, name)):
        if value is not None and np.asarray(value).shape == (n_trials, n_time):
            return np.asarray(value, dtype=float)
    return np.tile(default(n_time), (n_trials, 1))


def _meta_vector(meta, name, n_trials, default=np.nan):
    value = np.asarray(_field(meta, name, np.full(n_trials, default)), dtype=float).reshape(-1)
    if value.size != n_trials:
        raise ValueError(f"trialMeta.{name} must contain {n_trials} values; got {value.size}")
    return value


def _canonicalize_once(x1, x2):
    """Make TLeft the leftmost target at the first finite sample of each trial."""
    x1 = np.array(x1, dtype=float, copy=True)
    x2 = np.array(x2, dtype=float, copy=True)
    swapped = np.zeros(x1.shape[0], dtype=bool)
    for trial in range(x1.shape[0]):
        finite = np.all(np.isfinite(x1[trial]), axis=1) & np.all(np.isfinite(x2[trial]), axis=1)
        indices = np.flatnonzero(finite)
        if not indices.size:
            continue
        t = indices[0]
        left_is_2 = (x2[trial, t, 0] < x1[trial, t, 0]) or (
            x2[trial, t, 0] == x1[trial, t, 0]
            and x2[trial, t, 1] < x1[trial, t, 1]
        )
        if left_is_2:
            temp = x1[trial].copy()
            x1[trial] = x2[trial]
            x2[trial] = temp
            swapped[trial] = True
    return x1, x2, swapped


def load_tid_data(
    data_file, background_noise_gt=0.0, convert_to_degrees=True,
    background_values=None,
):
    """Load a two-target MATLAB export and return fitting-ready arrays."""
    data_file = Path(data_file).expanduser().resolve()
    raw = {k: v for k, v in loadmat(data_file, simplify_cells=True).items() if not k.startswith("__")}
    export = raw
    base = export
    x1 = _as_positions(_field(base, "x1"), "x1")
    x2 = _as_positions(_field(base, "x2"), "x2")
    gaze = _as_positions(_field(base, "gaze"), "gaze")
    if x1.shape != x2.shape or x1.shape != gaze.shape:
        raise ValueError("x1, x2, and gaze must have identical shapes")

    n_trials, n_time, _ = x1.shape
    mask_value = _field(base, "mask", np.ones((n_trials, n_time), dtype=bool))
    base_mask = np.asarray(mask_value, dtype=bool)
    if base_mask.shape != (n_trials, n_time):
        raise ValueError(f"mask must have shape {(n_trials, n_time)}; got {base_mask.shape}")

    meta = _field(export, "trialMeta", {})
    target_num = _meta_vector(meta, "targetNum", n_trials)
    background = _meta_vector(meta, "backgroundNoiseLvl", n_trials)
    visibility = _meta_vector(meta, "targetVisibility", n_trials)
    joint_block = _meta_vector(meta, "jointBlockIdx", n_trials)
    joint_block_trial = _meta_vector(meta, "jointBlockTrialIdx", n_trials)
    reward_center_all = _field(meta, "rewardCenterPx")
    if reward_center_all is not None:
        reward_center_all = np.asarray(reward_center_all, dtype=float)
        if reward_center_all.shape != (n_trials, 2):
            reward_center_all = None
    trial_idx_all = _trial_vector(export, base, n_trials)
    t_rel_all = _time_matrix(export, base, n_trials, n_time, "tRelSec", lambda n: np.arange(n))
    step_all = _time_matrix(export, base, n_trials, n_time, "step", lambda n: np.arange(1, n + 1))

    target_present = _field(base, "targetPresent")
    target_available = (
        np.all(np.isfinite(x1), axis=2) & np.all(np.isfinite(x2), axis=2)
    )
    if target_present is not None:
        target_present = np.asarray(target_present, dtype=bool)
        if target_present.shape == (n_trials, n_time, 2):
            target_available &= np.all(target_present, axis=2)
    gaze_available = base_mask & np.all(np.isfinite(gaze), axis=2)
    mask = (
        gaze_available
        & target_available
    )

    keep = (target_num >= 2) & (np.sum(mask, axis=1) >= 2)
    if background_noise_gt is not None:
        keep &= np.isfinite(background) & (background > float(background_noise_gt))
    if background_values is not None:
        requested = np.asarray(background_values, dtype=float).reshape(-1)
        keep &= np.isin(background, requested)
    keep &= np.isfinite(background) & np.isfinite(visibility)
    if not np.any(keep):
        raise ValueError("No usable two-target trials remain after the requested filters")

    x1, x2, swapped = _canonicalize_once(x1[keep], x2[keep])
    gaze = gaze[keep]
    reward_center = reward_center_all[keep] if reward_center_all is not None else None
    geometry = _field(export, "geometry", {})
    deg_per_px = float(np.asarray(_field(geometry, "degPerPx", np.nan)).squeeze())
    center = np.asarray(_field(geometry, "centerPx", [np.nan, np.nan]), dtype=float).reshape(-1)
    converted = bool(
        convert_to_degrees
        and np.isfinite(deg_per_px)
        and center.size >= 2
        and np.all(np.isfinite(center[:2]))
    )
    if converted:
        center = center[:2]
        x1 = (x1 - center) * deg_per_px
        x2 = (x2 - center) * deg_per_px
        gaze = (gaze - center) * deg_per_px
        if reward_center is not None:
            reward_center = (reward_center - center) * deg_per_px

    screen_rect_px = np.asarray(
        _field(geometry, "screenRect", [np.nan] * 4), dtype=float
    ).reshape(-1)
    screen_geometry_source = "screenRect"
    if (
        (screen_rect_px.size < 4 or not np.all(np.isfinite(screen_rect_px[:4])))
        and center.size >= 2
        and np.all(np.isfinite(center[:2]))
        and np.all(center[:2] > 0)
    ):
        screen_rect_px = np.asarray([0.0, 0.0, 2.0 * center[0], 2.0 * center[1]])
        screen_geometry_source = "inferred from centerPx"
    if screen_rect_px.size >= 4 and np.all(np.isfinite(screen_rect_px[:4])):
        bounds_px = screen_rect_px[:4]
        width_px = max(bounds_px[2] - bounds_px[0], 0.0)
        height_px = max(bounds_px[3] - bounds_px[1], 0.0)
        if converted:
            screen_bounds = (
                bounds_px
                - np.array([center[0], center[1], center[0], center[1]])
            ) * deg_per_px
            screen_area = width_px * height_px * deg_per_px ** 2
        else:
            screen_bounds = bounds_px
            screen_area = width_px * height_px
    else:
        screen_bounds = np.full(4, np.nan)
        screen_area = np.nan
        screen_geometry_source = "missing"

    return {
        "source_path": str(data_file),
        "x1": x1,
        "x2": x2,
        "gaze": gaze,
        "mask": mask[keep],
        "target_available": target_available[keep],
        "gaze_available": gaze_available[keep],
        "trial_idx": trial_idx_all[keep],
        "t_rel": t_rel_all[keep],
        "step": step_all[keep],
        "background": background[keep],
        "visibility": visibility[keep],
        "joint_block": joint_block[keep],
        "joint_block_trial": joint_block_trial[keep],
        "reward_center": reward_center,
        "source_rows": np.flatnonzero(keep),
        "canonical_order_swapped": swapped,
        "position_unit": "deg" if converted else "px",
        "screen_bounds": np.asarray(screen_bounds, dtype=float),
        "screen_area": float(screen_area),
        "screen_geometry_source": screen_geometry_source,
        "conversion": {
            "converted": converted,
            "deg_per_px": deg_per_px if converted else None,
            "center_px": center.tolist() if converted else None,
        },
    }


def _condition_key(bg, visibility):
    # Explicit experimental ordering: background takes precedence; within it,
    # greater visibility is easier.
    return float(bg), -float(visibility)


def _make_conditions(data):
    pairs = sorted(
        {(float(bg), float(vis)) for bg, vis in zip(data["background"], data["visibility"])},
        key=lambda pair: _condition_key(*pair),
    )
    conditions = []
    condition_for_row = np.full(len(data["trial_idx"]), -1, dtype=int)
    for index, (bg, vis) in enumerate(pairs):
        rows = np.flatnonzero((data["background"] == bg) & (data["visibility"] == vis))
        condition_for_row[rows] = index
        conditions.append(
            {
                "index": index + 1,
                "backgroundNoiseLvl": bg,
                "targetVisibility": vis,
                "rows": rows,
                "label": f"{index + 1}: bg={bg:g}, vis={vis:g}",
            }
        )
    return conditions, condition_for_row


def _estimate_dt(t_rel):
    delta = np.diff(np.asarray(t_rel, dtype=float), axis=1).ravel()
    delta = delta[np.isfinite(delta) & (delta > 0)]
    return float(np.median(delta)) if delta.size else 1.0


def _estimate_q(x1, x2, mask):
    values = []
    for target in (x1, x2):
        valid = mask[:, 1:] & mask[:, :-1]
        delta = np.diff(target, axis=1)
        values.append((np.sum(delta * delta, axis=2) / 2.0)[valid])
    values = np.concatenate([v for v in values if v.size])
    if not values.size:
        raise ValueError("Cannot estimate target process noise Q")
    return float(np.nanmedian(values))


def _r_from_gain(q, k):
    k = float(np.clip(k, 1e-12, 1 - 1e-12))
    return float(q) * (1.0 - k) / (k * k)


def _observed(data):
    return (
        data["mask"]
        & np.all(np.isfinite(data["gaze"]), axis=2)
        & np.all(np.isfinite(data["x1"]), axis=2)
        & np.all(np.isfinite(data["x2"]), axis=2)
    )


def _filter_target(target, k, observed):
    mu = np.full_like(target, np.nan, dtype=float)
    for trial in range(target.shape[0]):
        indices = np.flatnonzero(observed[trial])
        if not indices.size:
            continue
        start, stop = int(indices[0]), int(indices[-1]) + 1
        previous = target[trial, start].copy()
        for t in range(start, stop):
            if np.all(np.isfinite(target[trial, t])):
                previous = (1.0 - k) * previous + k * target[trial, t]
                mu[trial, t] = previous
    return mu


def _emissions(data, k, sigma):
    observed = _observed(data)
    mu1 = _filter_target(data["x1"], k, observed)
    mu2 = _filter_target(data["x2"], k, observed)
    score = observed & np.all(np.isfinite(mu1), axis=2) & np.all(np.isfinite(mu2), axis=2)
    variance = max(float(sigma), 1e-12) ** 2
    log_em = np.full((*score.shape, 2), np.nan)
    norm = 2.0 * np.log(2.0 * np.pi * variance)
    for state, mu in enumerate((mu1, mu2)):
        residual = data["gaze"] - mu
        log_em[score, state] = -0.5 * (
            np.sum(residual[score] ** 2, axis=1) / variance + norm
        )
    return log_em, score, np.stack((mu1, mu2), axis=2)


def _transition(p_switch):
    p = float(np.clip(p_switch, 1e-8, 1 - 1e-8))
    return np.array([[1 - p, p], [p, 1 - p]])


def _trial_interval(row):
    values = np.flatnonzero(row)
    return None if not values.size else (int(values[0]), int(values[-1]) + 1)


def _state_posteriors(emissions, p_switch, p_init_tleft=0.5):
    transition = _transition(p_switch)
    log_pi = np.log([p_init_tleft, 1.0 - p_init_tleft])
    log_transition = np.log(transition)
    n = emissions.shape[0]
    alpha = np.empty((n, 2))
    beta = np.zeros((n, 2))
    alpha[0] = log_pi + emissions[0]
    for t in range(1, n):
        alpha[t] = emissions[t] + logsumexp(alpha[t - 1][:, None] + log_transition, axis=0)
    for t in range(n - 2, -1, -1):
        beta[t] = logsumexp(
            log_transition + emissions[t + 1][None, :] + beta[t + 1][None, :], axis=1
        )
    loglik = float(logsumexp(alpha[-1]))
    gamma = np.exp(alpha + beta - loglik)
    gamma /= np.sum(gamma, axis=1, keepdims=True)

    predictive = np.empty((n, 2))
    filtered = np.empty((n, 2))
    predictive[0] = np.exp(log_pi)
    for t in range(n):
        weights = predictive[t] * np.exp(emissions[t] - np.max(emissions[t]))
        filtered[t] = weights / np.sum(weights)
        if t + 1 < n:
            predictive[t + 1] = filtered[t] @ transition
    return predictive, filtered, gamma, loglik


def _forward_backward(emissions, p_switch, p_init_tleft=0.5):
    _, _, gamma, loglik = _state_posteriors(emissions, p_switch, p_init_tleft)
    return gamma, loglik


def _evaluate(data, k, sigma, p_switch, return_posterior=False):
    log_em, score, mu = _emissions(data, k, sigma)
    predictive = np.full_like(log_em, np.nan)
    filtered = np.full_like(log_em, np.nan)
    gamma = np.full_like(log_em, np.nan)
    loglik = 0.0
    found = False
    for trial in range(score.shape[0]):
        interval = _trial_interval(score[trial])
        if interval is None:
            continue
        start, stop = interval
        local = np.zeros((stop - start, 2))
        valid = score[trial, start:stop]
        local[valid] = log_em[trial, start:stop][valid]
        prior, online, posterior, trial_loglik = _state_posteriors(local, p_switch)
        predictive[trial, start:stop] = prior
        filtered[trial, start:stop] = online
        gamma[trial, start:stop] = posterior
        loglik += trial_loglik
        found = True
    n_obs = int(np.sum(score))
    result = {
        "nll_per_obs": float(-loglik / n_obs) if found and n_obs else np.inf,
        "n_obs": n_obs,
    }
    if return_posterior:
        result.update(
            {
                "predictive": predictive,
                "filtered": filtered,
                "gamma": gamma,
                "mu": mu,
                "score_mask": score,
                "log_em": log_em,
            }
        )
    return result


def _subset(data, rows):
    rows = np.asarray(rows, dtype=int)
    return {name: data[name][rows] for name in ("x1", "x2", "gaze", "mask")}


def _fit_single(
    data,
    p_switch_value,
    fit_p_switch,
    start_k,
    start_sigma,
    k_bounds,
    sigma_bounds,
    p_switch_bounds,
    maxiter,
):
    def objective(theta):
        k = float(expit(theta[0]))
        sigma = float(np.exp(theta[1]))
        p = float(expit(theta[2])) if fit_p_switch else p_switch_value
        return _evaluate(data, k, sigma, p)["nll_per_obs"]

    x0 = [logit(np.clip(start_k, *k_bounds)), np.log(np.clip(start_sigma, *sigma_bounds))]
    bounds = [(logit(k_bounds[0]), logit(k_bounds[1])), tuple(np.log(sigma_bounds))]
    if fit_p_switch:
        x0.append(logit(np.clip(p_switch_value, *p_switch_bounds)))
        bounds.append((logit(p_switch_bounds[0]), logit(p_switch_bounds[1])))
    result = minimize(
        objective,
        np.asarray(x0),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-8},
    )
    k = float(expit(result.x[0]))
    sigma = float(np.exp(result.x[1]))
    p = float(expit(result.x[2])) if fit_p_switch else float(p_switch_value)
    return {
        "K": k,
        "sigma_motor": sigma,
        "p_switch": p,
        "train_nll_per_obs": float(result.fun),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_nfev": int(result.nfev),
    }


def _fit_joint(
    datasets,
    q_values,
    p_switch_value,
    fit_p_switch,
    start_k,
    start_sigma,
    k_bounds,
    sigma_bounds,
    p_switch_bounds,
    maxiter,
    block_cycles,
    block_tol,
):
    count = len(datasets)
    k_values = np.full(count, float(start_k))
    p_values = np.full(count, float(p_switch_value))
    sigma = float(start_sigma)
    n_obs = np.asarray([np.sum(_observed(data)) for data in datasets], dtype=float)

    def condition_nll(index, k, sigma_value, p):
        return _evaluate(datasets[index], k, sigma_value, p)["nll_per_obs"]

    def total_nll(k_set, sigma_value, p_set):
        values = np.asarray(
            [condition_nll(i, k_set[i], sigma_value, p_set[i]) for i in range(count)]
        )
        return float(np.average(values, weights=n_obs)), values

    previous, _ = total_nll(k_values, sigma, p_values)
    success = True
    nfev = 0
    history = [{"cycle": 0, "nll_per_obs": previous, "sigma_motor": sigma}]
    for cycle in range(1, block_cycles + 1):
        for index in range(count):
            def objective(theta, condition_index=index):
                k = float(expit(theta[0]))
                p = float(expit(theta[1])) if fit_p_switch else p_switch_value
                return condition_nll(condition_index, k, sigma, p)

            x0 = [logit(np.clip(k_values[index], *k_bounds))]
            bounds = [(logit(k_bounds[0]), logit(k_bounds[1]))]
            if fit_p_switch:
                x0.append(logit(np.clip(p_values[index], *p_switch_bounds)))
                bounds.append((logit(p_switch_bounds[0]), logit(p_switch_bounds[1])))
            result = minimize(
                objective,
                np.asarray(x0),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter, "ftol": 1e-8},
            )
            k_values[index] = float(expit(result.x[0]))
            if fit_p_switch:
                p_values[index] = float(expit(result.x[1]))
            success &= bool(result.success)
            nfev += int(result.nfev)

        sigma_result = minimize_scalar(
            lambda log_sigma: total_nll(k_values, float(np.exp(log_sigma)), p_values)[0],
            bounds=tuple(np.log(sigma_bounds)),
            method="bounded",
            options={"maxiter": maxiter, "xatol": 1e-5},
        )
        sigma = float(np.exp(sigma_result.x))
        success &= bool(sigma_result.success)
        nfev += int(sigma_result.nfev)
        current, values = total_nll(k_values, sigma, p_values)
        history.append({"cycle": cycle, "nll_per_obs": current, "sigma_motor": sigma})
        if 0 <= previous - current <= block_tol * max(1.0, abs(previous)):
            break
        previous = current

    _, values = total_nll(k_values, sigma, p_values)
    fits = []
    for index in range(count):
        fits.append(
            {
                "K": float(k_values[index]),
                "R": _r_from_gain(q_values[index], k_values[index]),
                "Q": float(q_values[index]),
                "sigma_motor": sigma,
                "p_switch": float(p_values[index]),
                "train_nll_per_obs": float(values[index]),
                "optimizer_success": success,
                "optimizer_nfev": nfev,
            }
        )
    return fits, history


def _fold_worker(
    fold_index,
    folds,
    data,
    conditions,
    config,
):
    train_rows_by_condition = []
    test_rows_by_condition = []
    datasets = []
    q_values = []
    for condition, condition_folds in zip(conditions, folds):
        test = condition_folds[fold_index]
        train = np.setdiff1d(condition["rows"], test)
        train_rows_by_condition.append(train)
        test_rows_by_condition.append(test)
        subset = _subset(data, train)
        datasets.append(subset)
        q_values.append(_estimate_q(subset["x1"], subset["x2"], subset["mask"]))

    fits, history = _fit_joint(
        datasets,
        q_values,
        config["p_switch_initial"],
        config["fit_p_switch"],
        config["start_k"],
        config["start_sigma"],
        config["k_bounds"],
        config["sigma_bounds"],
        config["p_switch_bounds"],
        config["maxiter"],
        config["block_cycles"],
        config["block_tol"],
    )
    for condition, fit, train, test in zip(
        conditions, fits, train_rows_by_condition, test_rows_by_condition
    ):
        fit["condition_index"] = condition["index"]
        fit["backgroundNoiseLvl"] = condition["backgroundNoiseLvl"]
        fit["targetVisibility"] = condition["targetVisibility"]
        fit["train_rows"] = train
        fit["test_rows"] = test
        test_eval = _evaluate(_subset(data, test), fit["K"], fit["sigma_motor"], fit["p_switch"])
        fit["test_nll_per_obs"] = test_eval["nll_per_obs"]
        fit["test_n_obs"] = test_eval["n_obs"]

    pooled_fit = None
    if config["fit_pooled"]:
        pooled_rows = np.concatenate(train_rows_by_condition)
        pooled_data = _subset(data, pooled_rows)
        pooled_fit = _fit_single(
            pooled_data,
            config["p_switch_initial"],
            config["fit_p_switch"],
            config["start_k"],
            config["start_sigma"],
            config["k_bounds"],
            config["sigma_bounds"],
            config["p_switch_bounds"],
            config["maxiter"],
        )
    return {
        "fold": fold_index + 1,
        "condition_fits": fits,
        "pooled_fit": pooled_fit,
        "block_history": history,
    }


def fit_tid(
    data_file,
    *,
    n_folds=5,
    seed=13,
    background_noise_gt=0.0,
    fit_p_switch=True,
    mean_switch_sec=2.0,
    p_switch=None,
    k_bounds=(1e-4, 0.5),
    sigma_bounds=(1e-3, 15.0),
    p_switch_bounds=(1e-4, 0.5),
    start_k=0.05,
    start_sigma=2.5,
    maxiter=80,
    block_cycles=4,
    block_tol=1e-6,
    n_jobs=1,
    fit_pooled=False,
):
    """Fit leakage-free condition-specific target-ID HMMs by trial CV.

    K and (optionally) p_switch vary by condition; sigma_motor is shared across
    conditions within each fold.  Returned predictions for a trial always use
    the parameter estimates from the fold in which that trial was held out.
    """
    global _ACTIVE_MODEL
    data = load_tid_data(data_file, background_noise_gt=background_noise_gt)
    conditions, condition_for_row = _make_conditions(data)
    if len(conditions) < 1:
        raise ValueError("No difficulty conditions were found")
    if any(len(condition["rows"]) < n_folds for condition in conditions):
        counts = {condition["label"]: len(condition["rows"]) for condition in conditions}
        raise ValueError(f"Every condition needs at least n_folds trials; counts={counts}")

    dt = _estimate_dt(data["t_rel"])
    p_initial = float(p_switch) if p_switch is not None else float(
        np.clip(dt / mean_switch_sec, *p_switch_bounds)
    )
    rng = np.random.default_rng(seed)
    folds = [
        [np.asarray(part, dtype=int) for part in np.array_split(rng.permutation(c["rows"]), n_folds)]
        for c in conditions
    ]
    config = {
        "n_folds": int(n_folds),
        "seed": int(seed),
        "background_noise_gt": background_noise_gt,
        "fit_p_switch": bool(fit_p_switch),
        "mean_switch_sec": float(mean_switch_sec),
        "p_switch_initial": p_initial,
        "k_bounds": tuple(map(float, k_bounds)),
        "sigma_bounds": tuple(map(float, sigma_bounds)),
        "p_switch_bounds": tuple(map(float, p_switch_bounds)),
        "start_k": float(start_k),
        "start_sigma": float(start_sigma),
        "maxiter": int(maxiter),
        "block_cycles": int(block_cycles),
        "block_tol": float(block_tol),
        "n_jobs": int(n_jobs),
        "fit_pooled": bool(fit_pooled),
    }

    print(
        f"Fitting {len(conditions)} ordered conditions × {n_folds} folds "
        f"({len(data['trial_idx'])} trials, n_jobs={n_jobs})"
    )
    if n_jobs == 1:
        fold_results = []
        for fold_index in range(n_folds):
            fold_results.append(_fold_worker(fold_index, folds, data, conditions, config))
            print(f"CV folds completed: {fold_index + 1}/{n_folds}", flush=True)
    else:
        fold_results = joblib.Parallel(n_jobs=n_jobs, verbose=10)(
            joblib.delayed(_fold_worker)(i, folds, data, conditions, config)
            for i in range(n_folds)
        )
        fold_results.sort(key=lambda value: value["fold"])

    fold_for_row = np.full(len(data["trial_idx"]), -1, dtype=int)
    for result in fold_results:
        for fit in result["condition_fits"]:
            fold_for_row[np.asarray(fit["test_rows"], dtype=int)] = result["fold"]
    if np.any(fold_for_row < 1):
        raise RuntimeError("Internal error: some trials were not assigned a held-out fold")

    serial_conditions = [{k: v for k, v in c.items() if k != "rows"} for c in conditions]
    model = {
        "schema": "tid-condition-cv-v1",
        "source_path": data["source_path"],
        "position_unit": data["position_unit"],
        "conversion": data["conversion"],
        "dt": dt,
        "conditions": serial_conditions,
        "condition_for_row": condition_for_row,
        "fold_for_row": fold_for_row,
        "trial_idx": data["trial_idx"],
        "source_rows": data["source_rows"],
        "canonical_order_swapped": data["canonical_order_swapped"],
        "config": config,
        "fold_results": fold_results,
        "_data": data,
    }
    _ACTIVE_MODEL = model
    return model


def _prepare_targetidsens_data(data):
    """Add shared motion scaling and per-target normalized step speed."""
    available = np.asarray(data["target_available"], dtype=bool)
    t_rel = np.asarray(data["t_rel"], dtype=float)
    speeds = []
    positive_speed = []
    increments = []
    positive_dt = []
    for target in (data["x1"], data["x2"]):
        speed = np.full(target.shape[:2], np.nan)
        for trial in range(target.shape[0]):
            for time in range(1, target.shape[1]):
                dt = float(t_rel[trial, time] - t_rel[trial, time - 1])
                if not np.isfinite(dt) or dt <= 0:
                    continue
                positive_dt.append(dt)
                if available[trial, time] and available[trial, time - 1]:
                    delta = target[trial, time] - target[trial, time - 1]
                    if np.all(np.isfinite(delta)):
                        value = float(np.linalg.norm(delta) / dt)
                        speed[trial, time] = value
                        if value > 0:
                            positive_speed.append(value)
                        increments.append(float(np.sum(delta * delta) / 2.0))
        speeds.append(speed)
    speed_scale = float(np.median(positive_speed)) if positive_speed else 1.0
    median_dt = float(np.median(positive_dt)) if positive_dt else 1.0
    process_q = max(float(np.median(increments)) if increments else 1e-6, 1e-8)
    data["sensory_speed_normalized_1"] = np.nan_to_num(
        speeds[0] / speed_scale, nan=0.0, posinf=0.0, neginf=0.0
    )
    data["sensory_speed_normalized_2"] = np.nan_to_num(
        speeds[1] / speed_scale, nan=0.0, posinf=0.0, neginf=0.0
    )
    return {
        "speed_scale": speed_scale,
        "median_dt": median_dt,
        "process_q": process_q,
    }


def _targetidsens_subset(data, rows):
    rows = np.asarray(rows, dtype=int)
    names = (
        "x1", "x2", "gaze", "mask", "target_available", "t_rel",
        "sensory_speed_normalized_1", "sensory_speed_normalized_2",
    )
    return {name: np.asarray(data[name])[rows] for name in names}


def _targetidsens_emissions(
    data,
    sensory_sd_zero_speed,
    beta_velocity,
    sigma_motor,
    process_q,
    median_dt,
    initial_sensory_sd,
    sensorimotor_latency_seconds,
):
    filter_outputs = []
    for target_name, speed_name in (
        ("x1", "sensory_speed_normalized_1"),
        ("x2", "sensory_speed_normalized_2"),
    ):
        filtered = _sm._sensory_filter(
            data[target_name],
            data["target_available"],
            data["t_rel"],
            data[speed_name],
            sensory_sd_zero_speed,
            beta_velocity,
            process_q,
            median_dt,
            initial_sensory_sd,
        )
        filter_outputs.append(
            _sm._apply_sensory_latency(
                filtered, data["t_rel"], sensorimotor_latency_seconds
            )
        )
    means = [output[0] for output in filter_outputs]
    sensory_variances = [output[1] for output in filter_outputs]
    gains = [output[2] for output in filter_outputs]
    score = (
        np.asarray(data["mask"], dtype=bool)
        & np.all(np.isfinite(means[0]), axis=2)
        & np.all(np.isfinite(means[1]), axis=2)
        & np.isfinite(sensory_variances[0])
        & np.isfinite(sensory_variances[1])
        & np.all(np.isfinite(data["gaze"]), axis=2)
    )
    log_emission = np.full((*score.shape, 2), np.nan)
    total_variances = []
    for state, (mean, sensory_variance) in enumerate(
        zip(means, sensory_variances)
    ):
        total_variance = sensory_variance + float(sigma_motor) ** 2
        total_variances.append(total_variance)
        residual = data["gaze"] - mean
        squared_distance = np.sum(residual * residual, axis=2)
        log_emission[score, state] = -(
            np.log(2.0 * np.pi * total_variance[score])
            + squared_distance[score] / (2.0 * total_variance[score])
        )
    return {
        "log_emission": log_emission,
        "score": score,
        "mu": np.stack(means, axis=2),
        "sensory_variance": np.stack(sensory_variances, axis=2),
        "total_variance": np.stack(total_variances, axis=2),
        "gain": np.stack(gains, axis=2),
    }


def _targetidsens_hmm_nll_core(log_emission, score, p_switch):
    """Fast two-state forward likelihood; missing samples have neutral emission."""
    p = min(max(float(p_switch), 1e-8), 1.0 - 1e-8)
    log_stay = np.log(1.0 - p)
    log_switch = np.log(p)
    log_half = np.log(0.5)
    total_log_likelihood = 0.0
    n_observations = 0
    for trial in range(score.shape[0]):
        start = -1
        stop = -1
        for time in range(score.shape[1]):
            if score[trial, time]:
                if start < 0:
                    start = time
                stop = time + 1
                n_observations += 1
        if start < 0:
            continue
        alpha_left = log_half + log_emission[trial, start, 0]
        alpha_right = log_half + log_emission[trial, start, 1]
        for time in range(start + 1, stop):
            emission_left = log_emission[trial, time, 0] if score[trial, time] else 0.0
            emission_right = log_emission[trial, time, 1] if score[trial, time] else 0.0
            left_stay = alpha_left + log_stay
            left_switch = alpha_right + log_switch
            maximum = max(left_stay, left_switch)
            next_left = emission_left + maximum + np.log(
                np.exp(left_stay - maximum) + np.exp(left_switch - maximum)
            )
            right_switch = alpha_left + log_switch
            right_stay = alpha_right + log_stay
            maximum = max(right_switch, right_stay)
            next_right = emission_right + maximum + np.log(
                np.exp(right_switch - maximum) + np.exp(right_stay - maximum)
            )
            alpha_left = next_left
            alpha_right = next_right
        maximum = max(alpha_left, alpha_right)
        total_log_likelihood += maximum + np.log(
            np.exp(alpha_left - maximum) + np.exp(alpha_right - maximum)
        )
    return -total_log_likelihood, n_observations


if _sm._NUMBA_AVAILABLE:
    _targetidsens_hmm_nll = _sm.njit(cache=True)(_targetidsens_hmm_nll_core)
else:
    _targetidsens_hmm_nll = _targetidsens_hmm_nll_core


def _evaluate_targetidsens(
    data,
    sensory_sd_zero_speed,
    beta_velocity,
    sigma_motor,
    p_switch,
    process_q,
    median_dt,
    initial_sensory_sd,
    sensorimotor_latency_seconds,
    return_posterior=False,
):
    emissions = _targetidsens_emissions(
        data,
        sensory_sd_zero_speed,
        beta_velocity,
        sigma_motor,
        process_q,
        median_dt,
        initial_sensory_sd,
        sensorimotor_latency_seconds,
    )
    log_emission = emissions["log_emission"]
    score = emissions["score"]
    if not return_posterior:
        nll_sum, n_observations = _targetidsens_hmm_nll(
            np.asarray(log_emission, dtype=np.float64),
            np.asarray(score, dtype=np.bool_),
            float(p_switch),
        )
        return {
            "nll_per_obs": (
                float(nll_sum / n_observations) if n_observations else np.inf
            ),
            "n_obs": int(n_observations),
        }
    predictive = np.full_like(log_emission, np.nan)
    filtered = np.full_like(log_emission, np.nan)
    gamma = np.full_like(log_emission, np.nan)
    log_likelihood = 0.0
    found = False
    for trial in range(score.shape[0]):
        interval = _trial_interval(score[trial])
        if interval is None:
            continue
        start, stop = interval
        local = np.zeros((stop - start, 2))
        valid = score[trial, start:stop]
        local[valid] = log_emission[trial, start:stop][valid]
        prior, online, posterior, trial_log_likelihood = _state_posteriors(
            local, p_switch
        )
        predictive[trial, start:stop] = prior
        filtered[trial, start:stop] = online
        gamma[trial, start:stop] = posterior
        log_likelihood += trial_log_likelihood
        found = True
    n_observations = int(np.sum(score))
    result = {
        "nll_per_obs": (
            float(-log_likelihood / n_observations)
            if found and n_observations else np.inf
        ),
        "n_obs": n_observations,
    }
    effective_gain = np.clip(
        np.sum(gamma * emissions["gain"], axis=2), 0.0, 1.0
    )
    result.update({
        "predictive": predictive,
        "filtered": filtered,
        "gamma": gamma,
        "mu": emissions["mu"],
        "score_mask": score,
        "log_em": log_emission,
        "gain": emissions["gain"],
        "effective_gain": effective_gain,
        "mean_effective_gain": float(np.nanmean(effective_gain[score])),
    })
    return result


def _fit_targetidsens_joint(datasets, config):
    count = len(datasets)
    sensory_sd = np.full(count, float(config["start_sensory_sd"]))
    p_switch = np.full(count, float(config["p_switch_initial"]))
    beta_velocity = float(config["start_beta_velocity"])
    sigma_motor = float(config["start_sigma"])
    latency_seconds = float(config["initial_sensorimotor_latency_ms"]) / 1000.0
    n_obs = np.asarray([np.sum(data["mask"]) for data in datasets], dtype=float)
    latency_bounds_seconds = tuple(
        value / 1000.0 for value in config["sensorimotor_latency_bounds_ms"]
    )

    def condition_nll(index, sd, beta, sigma, p, latency):
        return _evaluate_targetidsens(
            datasets[index], sd, beta, sigma, p,
            config["process_q"], config["median_dt"],
            config["initial_sensory_sd"], latency,
        )["nll_per_obs"]

    def total_nll(sd_values, beta, sigma, p_values, latency):
        values = np.asarray([
            condition_nll(i, sd_values[i], beta, sigma, p_values[i], latency)
            for i in range(count)
        ])
        return float(np.average(values, weights=n_obs)), values

    previous, _ = total_nll(
        sensory_sd, beta_velocity, sigma_motor, p_switch, latency_seconds
    )
    success = True
    nfev = 0
    history = []
    for cycle in range(1, config["block_cycles"] + 1):
        for index in range(count):
            def condition_objective(theta, condition_index=index):
                sd = float(np.exp(theta[0]))
                p = (
                    float(_switch_log_rate_to_probability(
                        theta[1], config["median_dt"]
                    ))
                    if config["fit_p_switch"] else config["p_switch_initial"]
                )
                return condition_nll(
                    condition_index, sd, beta_velocity, sigma_motor, p,
                    latency_seconds,
                )

            x0 = [np.log(np.clip(
                sensory_sd[index], *config["sensory_sd_bounds"]
            ))]
            bounds = [tuple(np.log(config["sensory_sd_bounds"]))]
            if config["fit_p_switch"]:
                x0.append(float(_switch_probability_to_log_rate(
                    np.clip(p_switch[index], *config["p_switch_bounds"]),
                    config["median_dt"],
                )))
                bounds.append(tuple(_switch_probability_to_log_rate(
                    np.asarray(config["p_switch_bounds"]), config["median_dt"]
                )))
            result = minimize(
                condition_objective, np.asarray(x0), method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": config["maxiter"], "ftol": 1e-8},
            )
            sensory_sd[index] = float(np.exp(result.x[0]))
            if config["fit_p_switch"]:
                p_switch[index] = float(_switch_log_rate_to_probability(
                    result.x[1], config["median_dt"]
                ))
            success &= bool(result.success)
            nfev += int(result.nfev)

        def shared_objective(theta):
            beta = float(theta[0])
            sigma = float(np.exp(theta[1]))
            latency = (
                float(theta[2])
                if config["fit_sensorimotor_latency"] else latency_seconds
            )
            return total_nll(sensory_sd, beta, sigma, p_switch, latency)[0]

        shared_x0 = [beta_velocity, np.log(sigma_motor)]
        shared_bounds = [
            config["beta_velocity_bounds"],
            tuple(np.log(config["sigma_bounds"])),
        ]
        if config["fit_sensorimotor_latency"]:
            shared_x0.append(latency_seconds)
            shared_bounds.append(latency_bounds_seconds)
        result = minimize(
            shared_objective, np.asarray(shared_x0), method="L-BFGS-B",
            bounds=shared_bounds,
            options={"maxiter": config["maxiter"], "ftol": 1e-8},
        )
        beta_velocity = float(result.x[0])
        sigma_motor = float(np.exp(result.x[1]))
        if config["fit_sensorimotor_latency"]:
            latency_seconds = float(result.x[2])
        success &= bool(result.success)
        nfev += int(result.nfev)
        current, values = total_nll(
            sensory_sd, beta_velocity, sigma_motor, p_switch, latency_seconds
        )
        history.append({
            "cycle": cycle,
            "nll_per_obs": current,
            "beta_velocity": beta_velocity,
            "sigma_motor": sigma_motor,
            "sensorimotor_latency_ms": 1000.0 * latency_seconds,
        })
        if 0 <= previous - current <= config["block_tol"] * max(1.0, abs(previous)):
            break
        previous = current

    _, values = total_nll(
        sensory_sd, beta_velocity, sigma_motor, p_switch, latency_seconds
    )
    fits = []
    for index in range(count):
        fits.append({
            "sensory_sd_zero_speed": float(sensory_sd[index]),
            "beta_velocity": beta_velocity,
            "sigma_motor": sigma_motor,
            "sensorimotor_latency_ms": 1000.0 * latency_seconds,
            "p_switch": float(p_switch[index]),
            "switch_rate_per_s": float(
                -np.log1p(-p_switch[index]) / config["median_dt"]
            ),
            "Q": float(config["process_q"]),
            "train_nll_per_obs": float(values[index]),
            "optimizer_success": success,
            "optimizer_nfev": nfev,
        })
    return fits, history


def _targetidsens_fold_worker(fold_index, folds, data, conditions, config):
    train_rows_by_condition = []
    test_rows_by_condition = []
    datasets = []
    for condition, condition_folds in zip(conditions, folds):
        test = condition_folds[fold_index]
        train = np.setdiff1d(condition["rows"], test)
        train_rows_by_condition.append(train)
        test_rows_by_condition.append(test)
        datasets.append(_targetidsens_subset(data, train))
    fits, history = _fit_targetidsens_joint(datasets, config)
    for condition, fit, train, test in zip(
        conditions, fits, train_rows_by_condition, test_rows_by_condition
    ):
        fit.update({
            "condition_index": condition["index"],
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "train_rows": train,
            "test_rows": test,
        })
        evaluated = _evaluate_targetidsens(
            _targetidsens_subset(data, test),
            fit["sensory_sd_zero_speed"], fit["beta_velocity"],
            fit["sigma_motor"], fit["p_switch"], config["process_q"],
            config["median_dt"], config["initial_sensory_sd"],
            fit["sensorimotor_latency_ms"] / 1000.0,
            return_posterior=True,
        )
        fit["test_nll_per_obs"] = evaluated["nll_per_obs"]
        fit["test_n_obs"] = evaluated["n_obs"]
        fit["test_mean_effective_gain"] = evaluated["mean_effective_gain"]
    return {
        "fold": fold_index + 1,
        "condition_fits": fits,
        "block_history": history,
    }


def fit_targetidsens(
    data_file,
    *,
    n_folds=5,
    seed=13,
    background_noise_gt=0.0,
    fit_p_switch=True,
    mean_switch_sec=2.0,
    p_switch=None,
    sensory_sd_bounds=(1e-3, 30.0),
    beta_velocity_bounds=(0.0, 3.0),
    sigma_bounds=(1e-3, 15.0),
    p_switch_bounds=(1e-4, 0.5),
    initial_sensory_sd=1e-3,
    start_sensory_sd=1.0,
    start_beta_velocity=0.15,
    start_sigma=2.5,
    fit_sensorimotor_latency=True,
    sensorimotor_latency_bounds_ms=(60.0, 200.0),
    initial_sensorimotor_latency_ms=130.0,
    process_q=None,
    maxiter=80,
    block_cycles=4,
    block_tol=1e-6,
    n_jobs=1,
    optimize=True,
    allow_sparse_conditions=False,
    fold_for_row=None,
):
    """Fit the two-state target-ID HMM with time-varying sensory gain.

    ``data_file`` may be either an export path or a fitting-ready dictionary
    returned by :func:`load_tid_data`.  Accepting an in-memory dictionary lets
    day-level fits combine physical blocks and remove underpowered conditions
    without writing a synthetic MATLAB export.
    Sparse cells are supported only for initialization of a pooled day
    hierarchy, with externally assigned day-level folds. They are never
    independently optimized or presented as independent fitted predictions.
    """
    global _ACTIVE_MODEL
    if isinstance(data_file, dict):
        data = data_file
    else:
        data = load_tid_data(data_file, background_noise_gt=background_noise_gt)
    motion = _prepare_targetidsens_data(data)
    if process_q is not None:
        motion["process_q"] = float(process_q)
    conditions, condition_for_row = _make_conditions(data)
    n_folds = int(n_folds)
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs must be nonzero; use -1 for all cores")
    if allow_sparse_conditions and optimize:
        raise ValueError("Sparse condition cells require initialization-only mode and a pooled day hierarchy")
    if allow_sparse_conditions and fold_for_row is None:
        raise ValueError("Sparse condition initialization requires externally assigned day-level folds")
    if not allow_sparse_conditions and any(len(condition["rows"]) < n_folds for condition in conditions):
        counts = {condition["label"]: len(condition["rows"]) for condition in conditions}
        raise ValueError(f"Every condition needs at least n_folds trials; counts={counts}")
    bounds_ms = tuple(float(value) for value in sensorimotor_latency_bounds_ms)
    if len(bounds_ms) != 2 or bounds_ms[0] < 0 or bounds_ms[1] <= bounds_ms[0]:
        raise ValueError("sensorimotor_latency_bounds_ms must be increasing")
    initial_latency_ms = float(np.clip(
        initial_sensorimotor_latency_ms, *bounds_ms
    ))
    dt = _estimate_dt(data["t_rel"])
    p_initial = float(p_switch) if p_switch is not None else float(np.clip(
        -np.expm1(-dt / mean_switch_sec), *p_switch_bounds
    ))
    rng = np.random.default_rng(seed)
    folds = [
        [np.asarray(part, dtype=int) for part in np.array_split(
            rng.permutation(condition["rows"]), n_folds
        )]
        for condition in conditions
    ]
    external_folds = fold_for_row is not None
    if external_folds:
        assigned = np.asarray(fold_for_row, dtype=float)
        if (assigned.shape != (len(data["trial_idx"]),) or not np.all(np.isfinite(assigned))
                or np.any(assigned != np.floor(assigned)) or np.any(assigned < 1)
                or np.any(assigned > n_folds)):
            raise ValueError("fold_for_row must assign every trial an integer in 1..n_folds")
        folds = [[condition["rows"][assigned[condition["rows"]] == fold]
                  for fold in range(1, n_folds+1)] for condition in conditions]
    config = {
        "n_folds": n_folds,
        "seed": int(seed),
        "background_noise_gt": background_noise_gt,
        "fit_p_switch": bool(fit_p_switch),
        "mean_switch_sec": float(mean_switch_sec),
        "p_switch_initial": p_initial,
        "sensory_sd_bounds": tuple(map(float, sensory_sd_bounds)),
        "beta_velocity_bounds": tuple(map(float, beta_velocity_bounds)),
        "sigma_bounds": tuple(map(float, sigma_bounds)),
        "p_switch_bounds": tuple(map(float, p_switch_bounds)),
        "switch_parameterization": "log_rate_per_s",
        "initial_sensory_sd": float(initial_sensory_sd),
        "start_sensory_sd": float(start_sensory_sd),
        "start_beta_velocity": float(start_beta_velocity),
        "start_sigma": float(start_sigma),
        "fit_sensorimotor_latency": bool(fit_sensorimotor_latency),
        "sensorimotor_latency_bounds_ms": bounds_ms,
        "initial_sensorimotor_latency_ms": initial_latency_ms,
        "process_q": float(motion["process_q"]),
        "median_dt": float(motion["median_dt"]),
        "speed_scale": float(motion["speed_scale"]),
        "maxiter": int(maxiter),
        "block_cycles": int(block_cycles),
        "block_tol": float(block_tol),
        "n_jobs": n_jobs,
        "optimize_independent": bool(optimize),
        "allow_sparse_conditions": bool(allow_sparse_conditions),
        "external_day_folds": bool(external_folds),
    }
    if bool(optimize):
        _sm._warmup_sensory_backend()
        print(
            f"Fitting targetIDsens: {len(conditions)} conditions x {n_folds} folds "
            f"({len(data['trial_idx'])} trials, n_jobs={n_jobs})"
        )
        if n_jobs == 1:
            fold_results = []
            for fold_index in range(n_folds):
                fold_results.append(_targetidsens_fold_worker(
                    fold_index, folds, data, conditions, config
                ))
                print(f"targetIDsens folds completed: {fold_index + 1}/{n_folds}")
        else:
            fold_results = joblib.Parallel(n_jobs=n_jobs, verbose=10)(
                joblib.delayed(_targetidsens_fold_worker)(
                    fold_index, folds, data, conditions, config
                )
                for fold_index in range(n_folds)
            )
            fold_results.sort(key=lambda value: value["fold"])
    else:
        print(
            f"Initializing targetIDsens folds without independent fitting: "
            f"{len(conditions)} conditions x {n_folds} folds"
        )
        fold_results = []
        for fold_index in range(n_folds):
            condition_fits = []
            for condition, condition_folds in zip(conditions, folds):
                test = np.asarray(condition_folds[fold_index], dtype=int)
                train = np.setdiff1d(condition["rows"], test)
                condition_fits.append({
                    "condition_index": condition["index"],
                    "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                    "targetVisibility": condition["targetVisibility"],
                    "train_rows": train, "test_rows": test,
                    "sensory_sd_zero_speed": float(start_sensory_sd),
                    "beta_velocity": float(start_beta_velocity),
                    "sigma_motor": float(start_sigma),
                    "sensorimotor_latency_ms": initial_latency_ms,
                    "p_switch": p_initial,
                    "optimizer_success": True,
                    "initialization_only": True,
                })
            fold_results.append({
                "fold": fold_index + 1,
                "condition_fits": condition_fits,
                "block_history": [],
                "initialization_only": True,
            })
    fold_for_row = np.full(len(data["trial_idx"]), -1, dtype=int)
    for result in fold_results:
        for fit in result["condition_fits"]:
            fold_for_row[np.asarray(fit["test_rows"], dtype=int)] = result["fold"]
    if np.any(fold_for_row < 1):
        raise RuntimeError("Some targetIDsens trials lack held-out predictions")
    model = {
        "schema": "targetidsens-condition-cv-v1",
        "source_path": data["source_path"],
        "position_unit": data["position_unit"],
        "conversion": data["conversion"],
        "dt": dt,
        "conditions": [
            {key: value for key, value in condition.items() if key != "rows"}
            for condition in conditions
        ],
        "condition_for_row": condition_for_row,
        "fold_for_row": fold_for_row,
        "trial_idx": data["trial_idx"],
        "source_rows": data["source_rows"],
        "canonical_order_swapped": data["canonical_order_swapped"],
        "config": config,
        "fold_results": fold_results,
        "_data": data,
    }
    _ACTIVE_MODEL = model
    return model


def _active(model):
    value = _ACTIVE_MODEL if model is None else model
    if value is None:
        raise ValueError("No active model. Run fit_tid(...) or load_tid(...) first.")
    return value


def predict_tid(model=None):
    """Generate time-aligned out-of-fold state probabilities for every trial."""
    model = _active(model)
    if str(model.get("schema", "")).startswith("targetidsens-"):
        return predict_targetidsens(model)
    data = _plot_data(model)
    shape = data["mask"].shape
    output = {
        "predictive_pTLeft": np.full(shape, np.nan),
        "filtered_pTLeft": np.full(shape, np.nan),
        "smoothed_pTLeft": np.full(shape, np.nan),
        "score_mask": np.zeros(shape, dtype=bool),
    }
    for fold_result in model["fold_results"]:
        for fit in fold_result["condition_fits"]:
            rows = np.asarray(fit["test_rows"], dtype=int)
            evaluated = _evaluate(
                _subset(data, rows),
                fit["K"],
                fit["sigma_motor"],
                fit["p_switch"],
                return_posterior=True,
            )
            output["predictive_pTLeft"][rows] = evaluated["predictive"][:, :, 0]
            output["filtered_pTLeft"][rows] = evaluated["filtered"][:, :, 0]
            output["smoothed_pTLeft"][rows] = evaluated["gamma"][:, :, 0]
            output["score_mask"][rows] = evaluated["score_mask"]

    reward_center = data.get("reward_center")
    p_left = output["smoothed_pTLeft"]
    if reward_center is None:
        output["pCloser"] = np.full(shape, np.nan)
    else:
        distance_left = np.linalg.norm(data["x1"] - reward_center[:, None, :], axis=2)
        distance_right = np.linalg.norm(data["x2"] - reward_center[:, None, :], axis=2)
        defined = np.isfinite(distance_left) & np.isfinite(distance_right) & np.isfinite(p_left)
        left_is_closer = distance_left <= distance_right
        output["pCloser"] = np.where(left_is_closer, p_left, 1.0 - p_left)
        output["pCloser"][~defined] = np.nan
    return output


def predict_targetidsens(model=None):
    """Generate leakage-free targetIDsens state probabilities and gains."""
    model = _active(model)
    data = _plot_data(model)
    if "sensory_speed_normalized_1" not in data:
        _prepare_targetidsens_data(data)
    shape = data["mask"].shape
    output = {
        "predictive_pTLeft": np.full(shape, np.nan),
        "filtered_pTLeft": np.full(shape, np.nan),
        "smoothed_pTLeft": np.full(shape, np.nan),
        "effective_K": np.full(shape, np.nan),
        "score_mask": np.zeros(shape, dtype=bool),
    }
    config = model["config"]
    for fold_result in model["fold_results"]:
        for fit in fold_result["condition_fits"]:
            rows = np.asarray(fit["test_rows"], dtype=int)
            evaluated = _evaluate_targetidsens(
                _targetidsens_subset(data, rows),
                fit["sensory_sd_zero_speed"],
                fit["beta_velocity"],
                fit["sigma_motor"],
                fit["p_switch"],
                config["process_q"],
                config["median_dt"],
                config["initial_sensory_sd"],
                fit["sensorimotor_latency_ms"] / 1000.0,
                return_posterior=True,
            )
            output["predictive_pTLeft"][rows] = evaluated["predictive"][:, :, 0]
            output["filtered_pTLeft"][rows] = evaluated["filtered"][:, :, 0]
            output["smoothed_pTLeft"][rows] = evaluated["gamma"][:, :, 0]
            output["effective_K"][rows] = evaluated["effective_gain"]
            output["score_mask"][rows] = evaluated["score_mask"]
    reward_center = data.get("reward_center")
    p_left = output["smoothed_pTLeft"]
    if reward_center is None:
        output["pCloser"] = np.full(shape, np.nan)
    else:
        distance_left = np.linalg.norm(
            data["x1"] - reward_center[:, None, :], axis=2
        )
        distance_right = np.linalg.norm(
            data["x2"] - reward_center[:, None, :], axis=2
        )
        defined = (
            np.isfinite(distance_left) & np.isfinite(distance_right)
            & np.isfinite(p_left)
        )
        output["pCloser"] = np.where(
            distance_left <= distance_right, p_left, 1.0 - p_left
        )
        output["pCloser"][~defined] = np.nan
    return output


def _hard_state(probability, threshold):
    probability = np.asarray(probability, dtype=float)
    hard = np.full(probability.shape, np.nan)
    hard[np.isfinite(probability)] = 0.0
    hard[probability > threshold] = 1.0
    hard[(1.0 - probability) > threshold] = 2.0
    return hard


def _write_prediction_csv(path, model, predictions, hard_threshold):
    data = _plot_data(model)
    smoothed = predictions["smoothed_pTLeft"]
    p_closer = predictions["pCloser"]
    hard_left = _hard_state(smoothed, hard_threshold)
    hard_closer = _hard_state(p_closer, hard_threshold)
    effective_gain = predictions.get("effective_K", np.full_like(smoothed, np.nan))
    valid = predictions["score_mask"] & np.isfinite(smoothed)
    fields = [
        "trial_no",
        "step",
        "time_sec",
        "fold",
        "condition",
        "backgroundNoiseLvl",
        "targetVisibility",
        "predictive_pTLeft",
        "filtered_pTLeft",
        "smoothed_pTLeft",
        "pTLeft",
        "pCloser",
        "p_reward_nearest",
        "effective_K",
        "hardTLeft",
        "hardCloser",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for trial_row, time_index in zip(*np.where(valid)):
            p_close = p_closer[trial_row, time_index]
            writer.writerow(
                {
                    "trial_no": int(data["trial_idx"][trial_row]),
                    "step": data["step"][trial_row, time_index],
                    "time_sec": data["t_rel"][trial_row, time_index],
                    "fold": int(model["fold_for_row"][trial_row]),
                    "condition": int(model["condition_for_row"][trial_row]) + 1,
                    "backgroundNoiseLvl": data["background"][trial_row],
                    "targetVisibility": data["visibility"][trial_row],
                    "predictive_pTLeft": predictions["predictive_pTLeft"][trial_row, time_index],
                    "filtered_pTLeft": predictions["filtered_pTLeft"][trial_row, time_index],
                    "smoothed_pTLeft": smoothed[trial_row, time_index],
                    "pTLeft": smoothed[trial_row, time_index],
                    "pCloser": p_close,
                    "p_reward_nearest": p_close,
                    "effective_K": effective_gain[trial_row, time_index],
                    "hardTLeft": hard_left[trial_row, time_index],
                    "hardCloser": hard_closer[trial_row, time_index],
                }
            )


def save_tid(model=None, save_path=None, compress=3, hard_threshold=0.9):
    """Save the fit under ``fits/`` and out-of-fold predictions under ``preds/``."""
    model = _active(model)
    root = DEFAULT_TID_ROOT if save_path is None else Path(save_path)
    root = root.expanduser().resolve()
    fit_dir = root / "fits"
    prediction_dir = root / "preds"
    fit_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(model["source_path"]).stem
    suffix = (
        "targetidsens_cv"
        if str(model.get("schema", "")).startswith("targetidsens-")
        else "tid_cv"
    )
    fit_path = fit_dir / f"{stem}_{suffix}.joblib"
    prediction_path = prediction_dir / f"{stem}_{suffix}_predictions.csv"
    artifact = {key: value for key, value in model.items() if key != "_data"}
    joblib.dump(artifact, fit_path, compress=compress)
    predictions = predict_tid(model)
    _write_prediction_csv(prediction_path, model, predictions, hard_threshold)
    print(f"Saved target-ID CV model: {fit_path}")
    print(f"Saved out-of-fold predictions: {prediction_path}")
    return {"fit": fit_path, "predictions": prediction_path}


def load_tid(path):
    """Load a saved model and make it active for the plotting helpers."""
    global _ACTIVE_MODEL
    _ACTIVE_MODEL = joblib.load(Path(path).expanduser().resolve())
    return _ACTIVE_MODEL


def _condition_fit(model, fold, condition_index):
    result = next(item for item in model["fold_results"] if item["fold"] == fold)
    return next(
        item for item in result["condition_fits"] if item["condition_index"] == condition_index
    )


def _plot_data(model):
    if "_data" not in model:
        data = load_tid_data(
            model["source_path"],
            background_noise_gt=model["config"].get("background_noise_gt", 0.0),
            convert_to_degrees=model.get("position_unit", "deg") == "deg",
        )
        if not np.array_equal(data["trial_idx"], model["trial_idx"]):
            raise ValueError("The source export no longer matches the saved model's trial ordering")
        if str(model.get("schema", "")).startswith("targetidsens-"):
            _prepare_targetidsens_data(data)
        model["_data"] = data
    data = model["_data"]
    # Models fitted before screen geometry was added can remain alive in a
    # notebook kernel. Refresh only the missing metadata from the source file;
    # fitted parameters and cached sensory arrays are left untouched.
    screen_area = float(data.get("screen_area", np.nan))
    screen_bounds = np.asarray(
        data.get("screen_bounds", np.full(4, np.nan)), dtype=float
    )
    if (
        not np.isfinite(screen_area)
        or screen_area <= 0
        or screen_bounds.shape != (4,)
        or not np.all(np.isfinite(screen_bounds))
    ):
        refreshed = load_tid_data(
            model["source_path"],
            background_noise_gt=model["config"].get("background_noise_gt", 0.0),
            convert_to_degrees=model.get("position_unit", "deg") == "deg",
        )
        if not np.array_equal(refreshed["trial_idx"], model["trial_idx"]):
            raise ValueError(
                "The source export no longer matches the saved model's trial ordering"
            )
        data["screen_area"] = refreshed["screen_area"]
        data["screen_bounds"] = refreshed["screen_bounds"]
        data["screen_geometry_source"] = refreshed["screen_geometry_source"]
    return data


def plot_tid_params(model=None):
    """Plot fold estimates from easiest to most difficult condition."""
    model = _active(model)
    conditions = model["conditions"]
    n = len(conditions)
    values = {"K": [[] for _ in range(n)], "p_switch": [[] for _ in range(n)]}
    sigma_by_fold = []
    for result in model["fold_results"]:
        sigma_by_fold.append(result["condition_fits"][0]["sigma_motor"])
        for fit in result["condition_fits"]:
            i = fit["condition_index"] - 1
            values["K"][i].append(fit["K"])
            values["p_switch"][i].append(fit["p_switch"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    x = np.arange(1, n + 1)
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, n))
    for ax, name, ylabel in zip(
        axes[:2], ("K", "p_switch"), ("Tracking gain K", "Switch probability / step")
    ):
        for i, samples in enumerate(values[name]):
            samples = np.asarray(samples)
            jitter = np.linspace(-0.08, 0.08, len(samples))
            ax.scatter(np.full(len(samples), x[i]) + jitter, samples, color=colors[i], alpha=0.55)
            ax.errorbar(
                x[i], np.mean(samples), yerr=np.std(samples, ddof=1) if len(samples) > 1 else 0,
                fmt="o", color=colors[i], capsize=3, markersize=7,
            )
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in x])
        ax.set_xlabel("Condition (easy → difficult)")
        ax.grid(alpha=0.2)

    sigma_by_fold = np.asarray(sigma_by_fold, dtype=float)
    sigma_jitter = np.linspace(-0.08, 0.08, len(sigma_by_fold))
    axes[2].scatter(
        np.ones(len(sigma_by_fold)) + sigma_jitter,
        sigma_by_fold,
        color="tab:purple",
        alpha=0.55,
    )
    axes[2].errorbar(
        1,
        np.mean(sigma_by_fold),
        yerr=np.std(sigma_by_fold, ddof=1) if len(sigma_by_fold) > 1 else 0,
        fmt="o",
        color="tab:purple",
        capsize=3,
        markersize=7,
    )
    axes[2].set(
        xticks=[1],
        xticklabels=["shared"],
        xlabel="Parameter set",
        ylabel=f"Shared motor σ ({model['position_unit']})",
        xlim=(0.65, 1.35),
    )
    axes[2].grid(alpha=0.2)
    fig.suptitle("Target-ID model parameters (dots: folds; error bars: mean ± SD)")
    return fig, axes


def _selected_conditions(preds, actual_index, n_conditions):
    if isinstance(preds, str):
        if preds == "single":
            return [actual_index]
        if preds == "all":
            return list(range(1, n_conditions + 1))
        if preds == "range":
            return sorted({1, actual_index, n_conditions})
        raise ValueError(
            "preds must be 'single', 'range', 'all', or a 0/1 list "
            "with one entry per condition"
        )
    flags = np.asarray(preds).reshape(-1)
    if flags.size != n_conditions:
        raise ValueError(
            f"preds has length {flags.size}; expected {n_conditions} (one flag per condition)"
        )
    selected = list(np.flatnonzero(flags.astype(bool)) + 1)
    if not selected:
        raise ValueError("preds selects no conditions")
    return selected


def plot_tid_trial(trial_no, preds="single", model=None, reward_sd_deg=3.5):
    """Plot held-out smoothed predictions for one experimental trial number.

    preds='single' uses the trial's own condition; preds='range' shows the
    easiest, hardest, and actual condition (two curves when actual is an
    endpoint); preds='all' overlays every condition. A 0/1 list selects
    conditions by the displayed easy-to-difficult order.
    """
    model = _active(model)
    data = _plot_data(model)
    rows = np.flatnonzero(np.asarray(model["trial_idx"]) == int(trial_no))
    if rows.size != 1:
        raise ValueError(f"Expected one fitted row for trial {trial_no}; found {rows.size}")
    row = int(rows[0])
    actual_index = int(model["condition_for_row"][row]) + 1
    fold = int(model["fold_for_row"][row])
    selected = _selected_conditions(preds, actual_index, len(model["conditions"]))
    trial_data = _subset(data, [row])
    t = np.asarray(data["t_rel"][row], dtype=float)
    if not np.any(np.isfinite(t)):
        t = np.arange(len(t)) * model["dt"]
    plot_valid = np.asarray(
        data.get("gaze_available", data["mask"])[row], dtype=bool
    )

    predictions = []
    difficulty_colors = plt.cm.Purples(
        np.linspace(0.45, 0.90, len(model["conditions"]))
    )
    for condition_index in selected:
        color = difficulty_colors[condition_index - 1]
        fit = _condition_fit(model, fold, condition_index)
        evaluated = _evaluate(
            trial_data, fit["K"], fit["sigma_motor"], fit["p_switch"], return_posterior=True
        )
        p_left = np.array(evaluated["gamma"][0, :, 0], copy=True)
        mu = evaluated["mu"][0]
        expected = p_left[:, None] * mu[:, 0] + (1.0 - p_left[:, None]) * mu[:, 1]
        p_left[~plot_valid] = np.nan
        expected[~plot_valid] = np.nan
        predictions.append((condition_index, fit, p_left, expected, color))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    ax_xy, ax_x, ax_y, ax_p = axes.ravel()
    left, right, gaze = data["x1"][row], data["x2"][row], data["gaze"][row]
    target1_color = "tab:orange"
    target2_color = "tab:blue"
    gaze_color = "tab:green"
    ax_xy.plot(left[:, 0], left[:, 1], "-", color=target1_color, label="Target 1 (TLeft)")
    ax_xy.plot(right[:, 0], right[:, 1], "-", color=target2_color, label="Target 2 (TRight)")
    ax_xy.plot(gaze[:, 0], gaze[:, 1], "-", color=gaze_color, alpha=0.65, label="Gaze")

    reward_center = data.get("reward_center")
    if reward_center is not None and np.all(np.isfinite(reward_center[row])):
        center = reward_center[row]
        if model["position_unit"] == "deg":
            reward_radius = float(reward_sd_deg)
        else:
            deg_per_px = model.get("conversion", {}).get("deg_per_px")
            reward_radius = (
                float(reward_sd_deg) / float(deg_per_px)
                if deg_per_px is not None and np.isfinite(deg_per_px) and deg_per_px > 0
                else float(reward_sd_deg)
            )
        ax_xy.plot(
            center[0],
            center[1],
            marker="x",
            color="black",
            markersize=9,
            markeredgewidth=2,
            linestyle="none",
            label="Reward center",
        )
        ax_xy.add_patch(
            plt.Circle(
                center,
                reward_radius,
                fill=False,
                color="black",
                linestyle=":",
                linewidth=1.5,
                label=f"Reward ±1 SD ({reward_sd_deg:g}°)",
            )
        )

    for condition_index, fit, p_left, expected, color in predictions:
        label = model["conditions"][condition_index - 1]["label"]
        is_actual = condition_index == actual_index
        style = "--" if is_actual else ":"
        width = 2.2 if is_actual else 1.7
        prediction_label = f"{label} ({'true' if is_actual else 'other'})"
        ax_x.plot(t, expected[:, 0], color=color, linestyle=style, lw=width, label=prediction_label)
        ax_y.plot(t, expected[:, 1], color=color, linestyle=style, lw=width, label=prediction_label)
        ax_p.plot(t, p_left, color=color, linestyle=style, lw=width, label=prediction_label)

    for axis, component, ylabel in ((ax_x, 0, "x"), (ax_y, 1, "y")):
        axis.plot(t, gaze[:, component], "-", color=gaze_color, alpha=0.65, label="Gaze")
        axis.plot(t, left[:, component], "-", color=target1_color, label="Target 1 (TLeft)")
        axis.plot(t, right[:, component], "-", color=target2_color, label="Target 2 (TRight)")
        axis.set(xlabel="Time from trial start (s)", ylabel=f"{ylabel} ({model['position_unit']})")
        axis.grid(alpha=0.2)
    ax_xy.set(
        xlabel=f"x ({model['position_unit']})",
        ylabel=f"y ({model['position_unit']})",
        aspect="equal",
    )
    ax_xy.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        frameon=False,
        fontsize=8,
    )
    ax_p.axhline(0.5, color="0.5", ls="--", lw=1)
    ax_p.set(xlabel="Time from trial start (s)", ylabel="Smoothed P(TLeft)", ylim=(-0.02, 1.02))
    ax_p.grid(alpha=0.2)
    ax_p.legend(frameon=False, fontsize=8)
    actual = model["conditions"][actual_index - 1]["label"]
    fig.suptitle(f"Trial {trial_no}: held-out fold {fold}; actual condition {actual}")
    return fig, axes


def explore_tid_trial(trial_no=None, model=None):
    """Display sliders for exploring K, p_switch, and sigma_motor on one trial."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError(
            "The interactive explorer requires ipywidgets in the notebook environment."
        ) from exc

    model = _active(model)
    data = _plot_data(model)
    trial_numbers = np.asarray(model["trial_idx"], dtype=int)
    if trial_no is None:
        trial_no = int(trial_numbers[0])
    if int(trial_no) not in trial_numbers:
        raise ValueError(f"Trial {trial_no} is not present in this fitted model")

    def row_and_fit(selected_trial):
        row = int(np.flatnonzero(trial_numbers == int(selected_trial))[0])
        condition_index = int(model["condition_for_row"][row]) + 1
        fold = int(model["fold_for_row"][row])
        return row, condition_index, fold, _condition_fit(model, fold, condition_index)

    trial_options = []
    for row, number in enumerate(trial_numbers):
        condition_index = int(model["condition_for_row"][row]) + 1
        condition = model["conditions"][condition_index - 1]
        label = (
            f"Trial {number} — condition {condition_index}: "
            f"bg={condition['backgroundNoiseLvl']:g}, "
            f"vis={condition['targetVisibility']:g}"
        )
        trial_options.append((label, int(number)))

    _, _, _, initial_fit = row_and_fit(trial_no)
    k_min, k_max = model["config"]["k_bounds"]
    sigma_min, sigma_max = model["config"]["sigma_bounds"]
    p_min, p_max = model["config"]["p_switch_bounds"]
    trial_widget = widgets.Dropdown(
        options=trial_options,
        value=int(trial_no),
        description="Trial:",
        layout=widgets.Layout(width="520px"),
        style={"description_width": "70px"},
    )
    state_widget = widgets.Dropdown(
        options=[
            ("Smoothed (retrospective)", "smoothed"),
            ("Filtered (through current gaze)", "filtered"),
            ("Predictive (before current gaze)", "predictive"),
        ],
        value="smoothed",
        description="States:",
        layout=widgets.Layout(width="320px"),
        style={"description_width": "70px"},
    )
    k_widget = widgets.FloatSlider(
        value=initial_fit["K"],
        min=k_min,
        max=k_max,
        step=max((k_max - k_min) / 250.0, 1e-4),
        description="K:",
        readout_format=".3f",
        continuous_update=False,
        style={"description_width": "70px"},
        layout=widgets.Layout(width="500px"),
    )
    p_widget = widgets.FloatLogSlider(
        value=np.clip(initial_fit["p_switch"], p_min, p_max),
        base=10,
        min=np.log10(p_min),
        max=np.log10(p_max),
        step=0.02,
        description="p_switch:",
        readout_format=".4f",
        continuous_update=False,
        style={"description_width": "70px"},
        layout=widgets.Layout(width="500px"),
    )
    sigma_widget = widgets.FloatSlider(
        value=initial_fit["sigma_motor"],
        min=sigma_min,
        max=sigma_max,
        step=max((sigma_max - sigma_min) / 250.0, 0.01),
        description="sigma:",
        readout_format=".3f",
        continuous_update=False,
        style={"description_width": "70px"},
        layout=widgets.Layout(width="500px"),
    )

    def load_fitted_values(change):
        if change["name"] != "value":
            return
        _, _, _, fitted = row_and_fit(change["new"])
        redraw_suspended["value"] = True
        try:
            k_widget.value = fitted["K"]
            p_widget.value = np.clip(fitted["p_switch"], p_min, p_max)
            sigma_widget.value = fitted["sigma_motor"]
        finally:
            redraw_suspended["value"] = False
        render()

    def draw(trial, state_estimate, K, p_switch, sigma_motor):
        row, condition_index, fold, fitted = row_and_fit(trial)
        trial_data = _subset(data, [row])
        evaluated = _evaluate(
            trial_data, K, sigma_motor, p_switch, return_posterior=True
        )
        t = np.asarray(data["t_rel"][row], dtype=float)
        if not np.any(np.isfinite(t)):
            t = np.arange(len(t)) * model["dt"]
        left, right, gaze = data["x1"][row], data["x2"][row], data["gaze"][row]
        plot_valid = np.asarray(
            data.get("gaze_available", data["mask"])[row], dtype=bool
        )

        posterior_key = {
            "smoothed": "gamma",
            "filtered": "filtered",
            "predictive": "predictive",
        }[state_estimate]
        p_left = np.array(evaluated[posterior_key][0, :, 0], copy=True)
        mu = evaluated["mu"][0]
        prediction = p_left[:, None] * mu[:, 0] + (1.0 - p_left[:, None]) * mu[:, 1]
        p_left[~plot_valid] = np.nan
        prediction[~plot_valid] = np.nan
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
        colors = {
            "target1": "tab:orange",
            "target2": "tab:blue",
            "gaze": "tab:green",
            "prediction": "#7b3294",
        }
        for axis, component, coordinate in zip(axes, (0, 1), ("x", "y")):
            axis.plot(t, left[:, component], color=colors["target1"], label="Target 1 (TLeft)")
            axis.plot(t, right[:, component], color=colors["target2"], label="Target 2 (TRight)")
            axis.plot(t, gaze[:, component], color=colors["gaze"], alpha=0.65, label="Gaze")
            axis.plot(
                t, prediction[:, component], "--",
                color=colors["prediction"], lw=2.2, label="Model prediction",
            )
            axis.set_ylabel(f"{coordinate} ({model['position_unit']})")
            axis.grid(alpha=0.2)
        axes[0].legend(ncol=4, frameon=False, fontsize=8, loc="upper center")
        axes[1].set_xlabel("Time from trial start (s)")
        condition = model["conditions"][condition_index - 1]
        fig.suptitle(
            f"Trial {trial}, held-out fold {fold}, condition {condition_index} "
            f"(bg={condition['backgroundNoiseLvl']:g}, vis={condition['targetVisibility']:g})\n"
            f"{state_estimate} states; K={K:.3f}, p_switch={p_switch:.4f}, "
            f"sigma_motor={sigma_motor:.3f}"
        )
        plt.show()
        plt.close(fig)

    output = widgets.Output()
    redraw_suspended = {"value": False}

    def render(change=None):
        if redraw_suspended["value"]:
            return
        with output:
            clear_output(wait=True)
            draw(
                trial_widget.value,
                state_widget.value,
                k_widget.value,
                p_widget.value,
                sigma_widget.value,
            )

    trial_widget.observe(load_fitted_values, names="value")
    for control in (state_widget, k_widget, p_widget, sigma_widget):
        control.observe(render, names="value")
    controls = widgets.VBox(
        [
            widgets.HBox([trial_widget, state_widget]),
            widgets.HBox([k_widget, p_widget]),
            sigma_widget,
        ]
    )
    interface = widgets.VBox([controls, output])
    display(interface)
    render()
    return interface


def explore_targetidsens_trial(trial_no=None, model=None):
    """Interactively explore a targetIDsens prediction for one held-out trial.

    Controls start at the parameter values fitted without the selected trial.
    Changing the trial loads the matching condition and outer-fold estimates.
    """
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError(
            "The interactive explorer requires ipywidgets in the notebook environment."
        ) from exc

    model = _active(model)
    if not str(model.get("schema", "")).startswith("targetidsens-"):
        raise ValueError("explore_targetidsens_trial requires a targetIDsens model")
    data = _plot_data(model)
    trial_numbers = np.asarray(model["trial_idx"], dtype=int)
    if trial_no is None:
        trial_no = int(trial_numbers[0])
    if int(trial_no) not in trial_numbers:
        raise ValueError(f"Trial {trial_no} is not present in this fitted model")

    def row_and_fit(selected_trial):
        row = int(np.flatnonzero(trial_numbers == int(selected_trial))[0])
        condition_index = int(model["condition_for_row"][row]) + 1
        fold = int(model["fold_for_row"][row])
        return row, condition_index, fold, _condition_fit(
            model, fold, condition_index
        )

    trial_options = []
    for row, number in enumerate(trial_numbers):
        condition_index = int(model["condition_for_row"][row]) + 1
        condition = model["conditions"][condition_index - 1]
        trial_options.append((
            f"Trial {number} - condition {condition_index}: "
            f"bg={condition['backgroundNoiseLvl']:g}, "
            f"vis={condition['targetVisibility']:g}",
            int(number),
        ))

    _, _, _, initial_fit = row_and_fit(trial_no)
    config = model["config"]
    sensory_min, sensory_max = config["sensory_sd_bounds"]
    beta_min, beta_max = config["beta_velocity_bounds"]
    sigma_min, sigma_max = config["sigma_bounds"]
    p_min, p_max = config["p_switch_bounds"]
    latency_min, latency_max = config["sensorimotor_latency_bounds_ms"]

    trial_widget = widgets.Dropdown(
        options=trial_options,
        value=int(trial_no),
        description="Trial:",
        layout=widgets.Layout(width="520px"),
        style={"description_width": "80px"},
    )
    state_widget = widgets.Dropdown(
        options=[
            ("Smoothed (retrospective)", "smoothed"),
            ("Filtered (through current gaze)", "filtered"),
            ("Predictive (before current gaze)", "predictive"),
        ],
        value="smoothed",
        description="States:",
        layout=widgets.Layout(width="330px"),
        style={"description_width": "80px"},
    )
    sensory_widget = widgets.FloatLogSlider(
        value=np.clip(
            initial_fit["sensory_sd_zero_speed"], sensory_min, sensory_max
        ),
        base=10,
        min=np.log10(sensory_min),
        max=np.log10(sensory_max),
        step=0.02,
        description="sensory SD:",
        readout_format=".3f",
        continuous_update=False,
        layout=widgets.Layout(width="500px"),
        style={"description_width": "100px"},
    )
    beta_widget = widgets.FloatSlider(
        value=np.clip(initial_fit["beta_velocity"], beta_min, beta_max),
        min=beta_min,
        max=beta_max,
        step=max((beta_max - beta_min) / 250.0, 1e-3),
        description="beta velocity:",
        readout_format=".3f",
        continuous_update=False,
        layout=widgets.Layout(width="500px"),
        style={"description_width": "100px"},
    )
    p_widget = widgets.FloatLogSlider(
        value=np.clip(initial_fit["p_switch"], p_min, p_max),
        base=10,
        min=np.log10(p_min),
        max=np.log10(p_max),
        step=0.02,
        description="p_switch:",
        readout_format=".4f",
        continuous_update=False,
        layout=widgets.Layout(width="500px"),
        style={"description_width": "100px"},
    )
    sigma_widget = widgets.FloatSlider(
        value=np.clip(initial_fit["sigma_motor"], sigma_min, sigma_max),
        min=sigma_min,
        max=sigma_max,
        step=max((sigma_max - sigma_min) / 250.0, 0.01),
        description="sigma motor:",
        readout_format=".3f",
        continuous_update=False,
        layout=widgets.Layout(width="500px"),
        style={"description_width": "100px"},
    )
    latency_widget = widgets.FloatSlider(
        value=np.clip(
            initial_fit["sensorimotor_latency_ms"], latency_min, latency_max
        ),
        min=latency_min,
        max=latency_max,
        step=5.0,
        description="latency (ms):",
        readout_format=".0f",
        continuous_update=False,
        layout=widgets.Layout(width="500px"),
        style={"description_width": "100px"},
    )

    output = widgets.Output()
    redraw_suspended = {"value": False}

    def draw(
        trial, state_estimate, sensory_sd, beta_velocity,
        p_switch, sigma_motor, latency_ms,
    ):
        row, condition_index, fold, _ = row_and_fit(trial)
        evaluated = _evaluate_targetidsens(
            _targetidsens_subset(data, [row]),
            sensory_sd,
            beta_velocity,
            sigma_motor,
            p_switch,
            config["process_q"],
            config["median_dt"],
            config["initial_sensory_sd"],
            latency_ms / 1000.0,
            return_posterior=True,
        )
        posterior_key = {
            "smoothed": "gamma",
            "filtered": "filtered",
            "predictive": "predictive",
        }[state_estimate]
        p_left = np.array(evaluated[posterior_key][0, :, 0], copy=True)
        sensory_means = evaluated["mu"][0]
        prediction = (
            p_left[:, None] * sensory_means[:, 0, :]
            + (1.0 - p_left[:, None]) * sensory_means[:, 1, :]
        )
        t = np.asarray(data["t_rel"][row], dtype=float)
        if not np.any(np.isfinite(t)):
            t = np.arange(len(t)) * model["dt"]
        left, right, gaze = data["x1"][row], data["x2"][row], data["gaze"][row]
        plot_valid = np.asarray(
            data.get("gaze_available", data["mask"])[row], dtype=bool
        )
        p_left[~plot_valid] = np.nan
        prediction[~plot_valid] = np.nan
        fig, axes = plt.subplots(
            3, 1, figsize=(12, 8), sharex=True, constrained_layout=True,
            gridspec_kw={"height_ratios": (1.0, 1.0, 0.65)},
        )
        for axis, component, coordinate in zip(axes[:2], (0, 1), ("x", "y")):
            axis.plot(t, left[:, component], color="tab:orange", label="TLeft")
            axis.plot(t, right[:, component], color="tab:blue", label="TRight")
            axis.plot(
                t, gaze[:, component], color="tab:green", alpha=0.65, label="Gaze"
            )
            axis.plot(
                t, prediction[:, component], "--", color="#7b3294",
                lw=2.2, label="Model prediction",
            )
            axis.set_ylabel(f"{coordinate} ({model['position_unit']})")
            axis.grid(alpha=0.2)
        axes[0].legend(ncol=4, frameon=False, fontsize=8, loc="upper center")
        axes[2].plot(t, p_left, color="#7b3294", lw=2.0)
        axes[2].axhline(0.5, color="0.5", linestyle="--", linewidth=1.0)
        axes[2].set(
            xlabel="Time from trial start (s)",
            ylabel="P(TLeft)",
            ylim=(-0.02, 1.02),
        )
        axes[2].grid(alpha=0.2)
        condition = model["conditions"][condition_index - 1]
        fig.suptitle(
            f"targetIDsens trial {trial}, held-out fold {fold}, condition "
            f"{condition_index} (bg={condition['backgroundNoiseLvl']:g}, "
            f"vis={condition['targetVisibility']:g})\n"
            f"{state_estimate} states; sensory SD={sensory_sd:.3f}, "
            f"beta_velocity={beta_velocity:.3f}, p_switch={p_switch:.4f}, "
            f"sigma_motor={sigma_motor:.3f}, latency={latency_ms:.0f} ms"
        )
        plt.show()
        plt.close(fig)

    def render(change=None):
        if redraw_suspended["value"]:
            return
        with output:
            clear_output(wait=True)
            draw(
                trial_widget.value,
                state_widget.value,
                sensory_widget.value,
                beta_widget.value,
                p_widget.value,
                sigma_widget.value,
                latency_widget.value,
            )

    def load_fitted_values(change):
        if change["name"] != "value":
            return
        _, _, _, fitted = row_and_fit(change["new"])
        redraw_suspended["value"] = True
        try:
            sensory_widget.value = np.clip(
                fitted["sensory_sd_zero_speed"], sensory_min, sensory_max
            )
            beta_widget.value = np.clip(
                fitted["beta_velocity"], beta_min, beta_max
            )
            p_widget.value = np.clip(fitted["p_switch"], p_min, p_max)
            sigma_widget.value = np.clip(
                fitted["sigma_motor"], sigma_min, sigma_max
            )
            latency_widget.value = np.clip(
                fitted["sensorimotor_latency_ms"], latency_min, latency_max
            )
        finally:
            redraw_suspended["value"] = False
        render()

    trial_widget.observe(load_fitted_values, names="value")
    for control in (
        state_widget, sensory_widget, beta_widget, p_widget,
        sigma_widget, latency_widget,
    ):
        control.observe(render, names="value")
    controls = widgets.VBox([
        widgets.HBox([trial_widget, state_widget]),
        widgets.HBox([sensory_widget, beta_widget]),
        widgets.HBox([p_widget, sigma_widget]),
        latency_widget,
    ])
    interface = widgets.VBox([controls, output])
    display(interface)
    render()
    return interface


def summarize_tid(model=None):
    """Print and return fold-aggregated fitted parameters and held-out NLL."""
    model = _active(model)
    rows = []
    for condition in model["conditions"]:
        fits = [
            _condition_fit(model, result["fold"], condition["index"])
            for result in model["fold_results"]
        ]
        weights = np.asarray([fit["test_n_obs"] for fit in fits], dtype=float)
        row = {
            "condition": condition["index"],
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "K": float(np.mean([fit["K"] for fit in fits])),
            "sigma_motor": float(np.mean([fit["sigma_motor"] for fit in fits])),
            "p_switch": float(np.mean([fit["p_switch"] for fit in fits])),
            "test_nll_per_obs": float(
                np.average([fit["test_nll_per_obs"] for fit in fits], weights=weights)
            ),
            "test_n_obs": int(np.sum(weights)),
        }
        rows.append(row)
    print("cond  bg   vis      K   sigma    pSw  heldout NLL/obs")
    for row in rows:
        print(
            f"{row['condition']:>4d} {row['backgroundNoiseLvl']:>4g} "
            f"{row['targetVisibility']:>5g} {row['K']:6.3f} "
            f"{row['sigma_motor']:7.3f} {row['p_switch']:6.4f} "
            f"{row['test_nll_per_obs']:16.3f}"
        )
    return rows


def summarize_targetidsens(model=None):
    """Print condition and shared parameters for the targetIDsens model."""
    model = _active(model)
    if not str(model.get("schema", "")).startswith("targetidsens-"):
        raise TypeError("model was not returned by fit_targetidsens")
    rows = []
    total_nll = 0.0
    total_observations = 0
    for condition in model["conditions"]:
        fits = [
            _condition_fit(model, result["fold"], condition["index"])
            for result in model["fold_results"]
        ]
        weights = np.asarray([fit["test_n_obs"] for fit in fits], dtype=float)
        nll = float(np.average(
            [fit["test_nll_per_obs"] for fit in fits], weights=weights
        ))
        total_nll += nll * np.sum(weights)
        total_observations += int(np.sum(weights))
        rows.append({
            "condition": condition["index"],
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "sensorySD0_mean": float(np.mean([
                fit["sensory_sd_zero_speed"] for fit in fits
            ])),
            "sensorySD0_foldSD": float(np.std([
                fit["sensory_sd_zero_speed"] for fit in fits
            ], ddof=1)),
            "effectiveK_mean": float(np.mean([
                fit["test_mean_effective_gain"] for fit in fits
            ])),
            "pSwitch_mean": float(np.mean([fit["p_switch"] for fit in fits])),
            "pSwitch_foldSD": float(np.std([
                fit["p_switch"] for fit in fits
            ], ddof=1)),
            "heldoutNLLperObs": nll,
            "testN": int(np.sum(weights)),
        })
    table = pd.DataFrame(rows)
    beta = np.asarray([
        result["condition_fits"][0]["beta_velocity"]
        for result in model["fold_results"]
    ])
    sigma = np.asarray([
        result["condition_fits"][0]["sigma_motor"]
        for result in model["fold_results"]
    ])
    latency = np.asarray([
        result["condition_fits"][0]["sensorimotor_latency_ms"]
        for result in model["fold_results"]
    ])
    print("targetIDsens: two target-identity states; no non-tracking state")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "shared fold parameters (mean +/- SD): "
        f"beta_velocity={beta.mean():.4f} +/- {beta.std(ddof=1):.4f}; "
        f"sigma_motor={sigma.mean():.4f} +/- {sigma.std(ddof=1):.4f}; "
        f"sensorimotor_latency={latency.mean():.1f} +/- "
        f"{latency.std(ddof=1):.1f} ms"
    )
    print(
        f"aggregate held-out NLL/obs="
        f"{total_nll / total_observations:.5f}; n={total_observations}"
    )
    return table


def plot_targetidsens_params(model=None):
    """Plot condition and shared fold parameters for targetIDsens."""
    model = _active(model)
    conditions = model["conditions"]
    n_conditions = len(conditions)
    sensory_sd = [[] for _ in conditions]
    effective_gain = [[] for _ in conditions]
    p_switch = [[] for _ in conditions]
    beta, sigma, latency = [], [], []
    for result in model["fold_results"]:
        beta.append(result["condition_fits"][0]["beta_velocity"])
        sigma.append(result["condition_fits"][0]["sigma_motor"])
        latency.append(result["condition_fits"][0]["sensorimotor_latency_ms"])
        for fit in result["condition_fits"]:
            index = fit["condition_index"] - 1
            sensory_sd[index].append(fit["sensory_sd_zero_speed"])
            effective_gain[index].append(fit["test_mean_effective_gain"])
            p_switch[index].append(fit["p_switch"])
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    positions = np.arange(1, n_conditions + 1)
    labels = [
        f"bg={condition['backgroundNoiseLvl']:g}\nvis={condition['targetVisibility']:g}"
        for condition in conditions
    ]
    for axis, values, title, ylabel in (
        (axes[0, 0], sensory_sd, "Zero-speed sensory SD", model["position_unit"]),
        (axes[0, 1], effective_gain, "Held-out effective Kalman gain", "mean K(t)"),
        (axes[0, 2], p_switch, "Switch probability", "p_switch / step"),
    ):
        means = np.asarray([np.mean(value) for value in values])
        errors = np.asarray([np.std(value, ddof=1) for value in values])
        axis.errorbar(positions, means, yerr=errors, fmt="o-", capsize=3)
        axis.set_xticks(positions, labels)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
    for axis, values, title, ylabel in (
        (axes[1, 0], beta, "Shared velocity dependence", "beta_velocity"),
        (axes[1, 1], sigma, "Shared motor SD", model["position_unit"]),
        (axes[1, 2], latency, "Shared sensorimotor latency", "ms"),
    ):
        values = np.asarray(values)
        axis.scatter(np.zeros(len(values)), values, alpha=0.65)
        axis.errorbar(
            0, values.mean(), yerr=values.std(ddof=1), fmt="o", capsize=4,
            color="black",
        )
        axis.set_xticks([0], ["all conditions"])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
    return figure, axes


def compare_tid_targetidsens(tid_model, targetidsens_model):
    """Compare aggregate held-out likelihood on identical folds and trials."""
    if not np.array_equal(tid_model["trial_idx"], targetidsens_model["trial_idx"]):
        raise ValueError("Models do not contain identical retained trials")
    if not np.array_equal(
        tid_model["fold_for_row"], targetidsens_model["fold_for_row"]
    ):
        raise ValueError("Models do not use identical outer folds")
    rows = []
    for label, model in (("fixed-K TID", tid_model), ("targetIDsens", targetidsens_model)):
        nll_sum = 0.0
        observations = 0
        for result in model["fold_results"]:
            for fit in result["condition_fits"]:
                count = int(fit["test_n_obs"])
                nll_sum += float(fit["test_nll_per_obs"]) * count
                observations += count
        rows.append({
            "model": label,
            "heldoutNLLperObs": nll_sum / observations,
            "nObservations": observations,
        })
    table = pd.DataFrame(rows)
    improvement = (
        table.loc[0, "heldoutNLLperObs"] - table.loc[1, "heldoutNLLperObs"]
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    print(
        "held-out NLL improvement in favor of targetIDsens: "
        f"{improvement:+.5f} per observation"
    )
    return table


def _targetidsens3_difficulty(model):
    """Return condition predictors whose positive direction means harder."""
    background = np.asarray([
        item["backgroundNoiseLvl"] for item in model["conditions"]
    ], dtype=float)
    visibility = np.asarray([
        item["targetVisibility"] for item in model["conditions"]
    ], dtype=float)
    background_scale = float(np.std(background)) or 1.0
    visibility_scale = float(np.std(visibility)) or 1.0
    return {
        "background": (background - background.mean()) / background_scale,
        "visibility": -(visibility - visibility.mean()) / visibility_scale,
        "background_center": float(background.mean()),
        "background_scale": background_scale,
        "visibility_center": float(visibility.mean()),
        "visibility_scale": visibility_scale,
    }


def _targetidsens3_hazards(theta, difficulty_background, difficulty_visibility):
    theta = np.asarray(theta, dtype=float)
    acquisition = np.exp(
        theta[0] - theta[1] * difficulty_background
        - theta[2] * difficulty_visibility
    )
    loss = np.exp(
        theta[3] + theta[4] * difficulty_background
        + theta[5] * difficulty_visibility
    )
    return float(acquisition), float(loss)


def _targetidsens3_n_emission(data, emissions, screen_area, gate=None):
    """Construct the uniform or two-target distance-sensitive N emission."""
    score = emissions["score"]
    log_n = np.full(score.shape, np.nan)
    if gate is None or gate.get("kind") == "uniform":
        log_n[score] = -np.log(float(screen_area))
        return log_n
    if gate.get("kind") != "distance-gated":
        raise ValueError(f"Unknown N emission kind: {gate.get('kind')}")

    means = emissions["mu"]
    residual = np.asarray(data["gaze"], dtype=float)[:, :, None, :] - means
    distance = np.sqrt(np.sum(residual * residual, axis=3))
    nearest_distance = np.min(
        np.where(np.isfinite(distance), distance, np.inf), axis=2
    )
    nearest_distance[~np.isfinite(nearest_distance)] = np.nan
    weight = (
        gate["near_target_floor"]
        + (1.0 - gate["near_target_floor"])
        * expit(
            (nearest_distance - gate["exclusion_radius"])
            / gate["transition_width"]
        )
    )

    # Approximate the screen-truncated union of the two soft exclusion holes.
    # Edge losses are taken from the exact one-hole lookup; overlap is adjusted
    # from the targets' separation so nearby targets do not remove area twice.
    normalizer_1 = _sm._bilinear_gate_normalizer(means[:, :, 0, :], gate)
    normalizer_2 = _sm._bilinear_gate_normalizer(means[:, :, 1, :], gate)
    removed_1 = np.maximum(float(screen_area) - normalizer_1, 0.0)
    removed_2 = np.maximum(float(screen_area) - normalizer_2, 0.0)
    separation = np.sqrt(np.sum(
        (means[:, :, 0, :] - means[:, :, 1, :]) ** 2, axis=2
    ))
    radius = float(gate["exclusion_radius"])
    ratio = np.clip(separation / (2.0 * radius), 0.0, 1.0)
    overlap_fraction = (
        2.0 * np.arccos(ratio)
        - 2.0 * ratio * np.sqrt(np.maximum(1.0 - ratio * ratio, 0.0))
    ) / np.pi
    overlap = overlap_fraction * np.minimum(removed_1, removed_2)
    normalizer = np.maximum(
        float(screen_area) - removed_1 - removed_2 + overlap,
        float(screen_area) * 1e-12,
    )
    valid = score & np.isfinite(weight) & np.isfinite(normalizer)
    log_n[valid] = np.log(weight[valid]) - np.log(normalizer[valid])
    return log_n


def _targetidsens3_emissions(
    data,
    sensory_sd_zero_speed,
    beta_velocity,
    sigma_motor,
    process_q,
    median_dt,
    initial_sensory_sd,
    sensorimotor_latency_seconds,
    screen_area,
    gate=None,
):
    emissions = _targetidsens_emissions(
        data,
        sensory_sd_zero_speed,
        beta_velocity,
        sigma_motor,
        process_q,
        median_dt,
        initial_sensory_sd,
        sensorimotor_latency_seconds,
    )
    log_n = _targetidsens3_n_emission(data, emissions, screen_area, gate)
    emissions["log_emission_3"] = np.concatenate(
        [emissions["log_emission"], log_n[:, :, None]], axis=2
    )
    return emissions


def _targetidsens3_nll_core(
    log_emission,
    score,
    t_rel,
    p_switch,
    acquisition_rate,
    loss_rate,
    initial_tracking_probability,
    fallback_dt,
):
    total_log_likelihood = 0.0
    n_observations = 0
    p_switch = min(max(float(p_switch), 1e-8), 1.0 - 1e-8)
    for trial in range(score.shape[0]):
        start = -1
        stop = -1
        for time in range(score.shape[1]):
            if score[trial, time]:
                if start < 0:
                    start = time
                stop = time + 1
                n_observations += 1
        if start < 0:
            continue
        alpha_left = 0.5 * initial_tracking_probability
        alpha_right = 0.5 * initial_tracking_probability
        alpha_n = 1.0 - initial_tracking_probability
        for time in range(start, stop):
            if time > start:
                dt = t_rel[trial, time] - t_rel[trial, time - 1]
                if not np.isfinite(dt) or dt <= 0.0:
                    dt = fallback_dt
                p_acquire = 1.0 - np.exp(-acquisition_rate * dt)
                p_loss = 1.0 - np.exp(-loss_rate * dt)
                remain = 1.0 - p_loss
                next_left = (
                    alpha_left * remain * (1.0 - p_switch)
                    + alpha_right * remain * p_switch
                    + alpha_n * p_acquire * 0.5
                )
                next_right = (
                    alpha_right * remain * (1.0 - p_switch)
                    + alpha_left * remain * p_switch
                    + alpha_n * p_acquire * 0.5
                )
                next_n = (alpha_left + alpha_right) * p_loss + alpha_n * (1.0 - p_acquire)
                alpha_left = next_left
                alpha_right = next_right
                alpha_n = next_n
            if score[trial, time]:
                maximum = max(
                    log_emission[trial, time, 0],
                    log_emission[trial, time, 1],
                    log_emission[trial, time, 2],
                )
                weight_left = alpha_left * np.exp(log_emission[trial, time, 0] - maximum)
                weight_right = alpha_right * np.exp(log_emission[trial, time, 1] - maximum)
                weight_n = alpha_n * np.exp(log_emission[trial, time, 2] - maximum)
                normalizer = weight_left + weight_right + weight_n
                if not np.isfinite(normalizer) or normalizer <= 0.0:
                    return np.inf, n_observations
                total_log_likelihood += maximum + np.log(normalizer)
                alpha_left = weight_left / normalizer
                alpha_right = weight_right / normalizer
                alpha_n = weight_n / normalizer
    return -total_log_likelihood, n_observations


if _sm._NUMBA_AVAILABLE:
    _targetidsens3_nll = _sm.njit(cache=True)(_targetidsens3_nll_core)
else:
    _targetidsens3_nll = _targetidsens3_nll_core


def _targetidsens3_transition(
    dt, p_switch, acquisition_rate, loss_rate
):
    p_acquire = 1.0 - np.exp(-acquisition_rate * dt)
    p_loss = 1.0 - np.exp(-loss_rate * dt)
    remain = 1.0 - p_loss
    return np.asarray([
        [remain * (1.0 - p_switch), remain * p_switch, p_loss],
        [remain * p_switch, remain * (1.0 - p_switch), p_loss],
        [0.5 * p_acquire, 0.5 * p_acquire, 1.0 - p_acquire],
    ])


def _targetidsens3_posteriors(
    log_emission,
    score,
    t_rel,
    p_switch,
    acquisition_rate,
    loss_rate,
    initial_tracking_probability,
    fallback_dt,
):
    shape = log_emission.shape
    predictive = np.full(shape, np.nan)
    filtered = np.full(shape, np.nan)
    smoothed = np.full(shape, np.nan)
    pairwise_shape = (*shape[:2], shape[2], shape[2])
    predictive_pairwise = np.full(pairwise_shape, np.nan)
    filtered_pairwise = np.full(pairwise_shape, np.nan)
    smoothed_pairwise = np.full(pairwise_shape, np.nan)
    total_log_likelihood = 0.0
    for trial in range(shape[0]):
        interval = _trial_interval(score[trial])
        if interval is None:
            continue
        start, stop = interval
        length = stop - start
        local_predictive = np.zeros((length, 3))
        local_filtered = np.zeros((length, 3))
        transitions = np.zeros((length, 3, 3))
        alpha = np.asarray([
            0.5 * initial_tracking_probability,
            0.5 * initial_tracking_probability,
            1.0 - initial_tracking_probability,
        ])
        for local_time, time in enumerate(range(start, stop)):
            if local_time > 0:
                dt = t_rel[trial, time] - t_rel[trial, time - 1]
                if not np.isfinite(dt) or dt <= 0:
                    dt = fallback_dt
                transition = _targetidsens3_transition(
                    dt, p_switch, acquisition_rate, loss_rate
                )
                transitions[local_time] = transition
                alpha = alpha @ transition
            else:
                transitions[local_time] = np.eye(3)
            local_predictive[local_time] = alpha
            if score[trial, time]:
                maximum = np.max(log_emission[trial, time])
                weights = np.exp(log_emission[trial, time] - maximum)
                normalizer = float(np.dot(alpha, weights))
                total_log_likelihood += maximum + np.log(normalizer)
                alpha = alpha * weights / normalizer
            local_filtered[local_time] = alpha
        beta = np.ones((length, 3))
        local_smoothed = np.zeros((length, 3))
        local_smoothed[-1] = local_filtered[-1]
        for local_time in range(length - 2, -1, -1):
            next_time = start + local_time + 1
            if score[trial, next_time]:
                maximum = np.max(log_emission[trial, next_time])
                weights = np.exp(log_emission[trial, next_time] - maximum)
            else:
                weights = np.ones(3)
            beta[local_time] = transitions[local_time + 1] @ (
                weights * beta[local_time + 1]
            )
            beta[local_time] /= np.sum(beta[local_time])
            posterior = local_filtered[local_time] * beta[local_time]
            local_smoothed[local_time] = posterior / np.sum(posterior)
        for local_time in range(1, length):
            time = start + local_time
            predictive_joint = (
                local_filtered[local_time - 1, :, None]
                * transitions[local_time]
            )
            predictive_joint /= np.sum(predictive_joint)
            if score[trial, time]:
                maximum = np.max(log_emission[trial, time])
                emission_weight = np.exp(
                    log_emission[trial, time] - maximum
                )
            else:
                emission_weight = np.ones(3)
            filtered_joint = predictive_joint * emission_weight[None, :]
            filtered_joint /= np.sum(filtered_joint)
            smoothed_joint = filtered_joint * beta[local_time][None, :]
            smoothed_joint /= np.sum(smoothed_joint)
            predictive_pairwise[trial, time] = predictive_joint
            filtered_pairwise[trial, time] = filtered_joint
            smoothed_pairwise[trial, time] = smoothed_joint
        predictive[trial, start:stop] = local_predictive
        filtered[trial, start:stop] = local_filtered
        smoothed[trial, start:stop] = local_smoothed
    pairwise = {
        "predictive": predictive_pairwise,
        "filtered": filtered_pairwise,
        "smoothed": smoothed_pairwise,
    }
    return predictive, filtered, smoothed, pairwise, total_log_likelihood


def _evaluate_targetidsens3(
    data,
    sensory_sd_zero_speed,
    beta_velocity,
    sigma_motor,
    p_switch,
    acquisition_rate,
    loss_rate,
    config,
    gate=None,
    return_posterior=False,
):
    emissions = _targetidsens3_emissions(
        data,
        sensory_sd_zero_speed,
        beta_velocity,
        sigma_motor,
        config["process_q"],
        config["median_dt"],
        config["initial_sensory_sd"],
        config["current_latency_seconds"],
        config["screen_area"],
        gate,
    )
    log_emission = emissions["log_emission_3"]
    score = emissions["score"]
    if not return_posterior:
        nll_sum, n_observations = _targetidsens3_nll(
            np.asarray(log_emission, dtype=np.float64),
            np.asarray(score, dtype=np.bool_),
            np.asarray(data["t_rel"], dtype=np.float64),
            float(p_switch),
            float(acquisition_rate),
            float(loss_rate),
            float(config["initial_tracking_probability"]),
            float(config["median_dt"]),
        )
        return {
            "nll_per_obs": float(nll_sum / n_observations) if n_observations else np.inf,
            "n_obs": int(n_observations),
        }
    predictive, filtered, smoothed, pairwise, log_likelihood = (
        _targetidsens3_posteriors(
        log_emission,
        score,
        data["t_rel"],
        p_switch,
        acquisition_rate,
        loss_rate,
        config["initial_tracking_probability"],
        config["median_dt"],
        )
    )
    tracking_probability = np.sum(smoothed[:, :, :2], axis=2)
    conditional_left = np.divide(
        smoothed[:, :, 0], tracking_probability,
        out=np.full(score.shape, np.nan), where=tracking_probability > 0,
    )
    prediction = (
        conditional_left[:, :, None] * emissions["mu"][:, :, 0, :]
        + (1.0 - conditional_left[:, :, None]) * emissions["mu"][:, :, 1, :]
    )
    n_observations = int(np.sum(score))
    return {
        "nll_per_obs": -log_likelihood / n_observations if n_observations else np.inf,
        "n_obs": n_observations,
        "predictive": predictive,
        "filtered": filtered,
        "smoothed": smoothed,
        "predictive_pairwise": pairwise["predictive"],
        "filtered_pairwise": pairwise["filtered"],
        "smoothed_pairwise": pairwise["smoothed"],
        "score_mask": score,
        "log_emission": log_emission,
        "mu": emissions["mu"],
        "sensory_variance": emissions["sensory_variance"],
        "total_variance": emissions["total_variance"],
        "gain": emissions["gain"],
        "prediction": prediction,
    }


def _fit_targetidsens3_joint(
    datasets, initial_fits, difficulty_background, difficulty_visibility,
    config, gate,
):
    count = len(datasets)
    sensory_sd = np.asarray([
        fit["sensory_sd_zero_speed"] for fit in initial_fits
    ], dtype=float)
    p_switch = np.asarray([fit["p_switch"] for fit in initial_fits], dtype=float)
    beta_velocity = float(initial_fits[0]["beta_velocity"])
    sigma_motor = float(initial_fits[0]["sigma_motor"])
    latency_seconds = float(initial_fits[0]["sensorimotor_latency_ms"]) / 1000.0
    theta = np.asarray(config["hazard_start_theta"], dtype=float).copy()
    n_obs = np.asarray([np.sum(data["mask"]) for data in datasets], dtype=float)
    latency_bounds = np.asarray(config["sensorimotor_latency_bounds_ms"]) / 1000.0

    def condition_nll(index, sd, beta, sigma, p, latency, hazard_theta):
        acquisition, loss = _targetidsens3_hazards(
            hazard_theta,
            difficulty_background[index],
            difficulty_visibility[index],
        )
        local_config = dict(config)
        local_config["current_latency_seconds"] = float(latency)
        return _evaluate_targetidsens3(
            datasets[index], sd, beta, sigma, p, acquisition, loss,
            local_config, gate,
        )["nll_per_obs"]

    def total_nll(sd_values, beta, sigma, p_values, latency, hazard_theta):
        values = np.asarray([
            condition_nll(
                index, sd_values[index], beta, sigma, p_values[index],
                latency, hazard_theta,
            )
            for index in range(count)
        ])
        return float(np.average(values, weights=n_obs)), values

    previous, _ = total_nll(
        sensory_sd, beta_velocity, sigma_motor, p_switch, latency_seconds, theta
    )
    history = []
    success = True
    nfev = 0
    for cycle in range(1, config["block_cycles"] + 1):
        for index in range(count):
            def condition_objective(values, condition_index=index):
                sd = float(np.exp(values[0]))
                p = float(_switch_log_rate_to_probability(
                    values[1], config["median_dt"]
                ))
                return condition_nll(
                    condition_index, sd, beta_velocity, sigma_motor, p,
                    latency_seconds, theta,
                )

            result = minimize(
                condition_objective,
                np.asarray([
                    np.log(np.clip(sensory_sd[index], *config["sensory_sd_bounds"])),
                    _switch_probability_to_log_rate(
                        np.clip(p_switch[index], *config["p_switch_bounds"]),
                        config["median_dt"],
                    ),
                ]),
                method="L-BFGS-B",
                bounds=[
                    tuple(np.log(config["sensory_sd_bounds"])),
                    tuple(_switch_probability_to_log_rate(
                        np.asarray(config["p_switch_bounds"]), config["median_dt"]
                    )),
                ],
                options={"maxiter": config["maxiter"], "ftol": 1e-8},
            )
            sensory_sd[index] = float(np.exp(result.x[0]))
            p_switch[index] = float(_switch_log_rate_to_probability(
                result.x[1], config["median_dt"]
            ))
            success &= bool(result.success)
            nfev += int(result.nfev)

        def shared_objective(values):
            beta = float(values[0])
            sigma = float(np.exp(values[1]))
            latency = float(values[2])
            return total_nll(
                sensory_sd, beta, sigma, p_switch, latency, theta
            )[0]

        result = minimize(
            shared_objective,
            np.asarray([beta_velocity, np.log(sigma_motor), latency_seconds]),
            method="L-BFGS-B",
            bounds=[
                config["beta_velocity_bounds"],
                tuple(np.log(config["sigma_bounds"])),
                tuple(latency_bounds),
            ],
            options={"maxiter": config["maxiter"], "ftol": 1e-8},
        )
        beta_velocity = float(result.x[0])
        sigma_motor = float(np.exp(result.x[1]))
        latency_seconds = float(result.x[2])
        success &= bool(result.success)
        nfev += int(result.nfev)

        result = minimize(
            lambda values: total_nll(
                sensory_sd, beta_velocity, sigma_motor, p_switch,
                latency_seconds, values,
            )[0],
            theta,
            method="L-BFGS-B",
            bounds=[
                tuple(np.log(config["hazard_rate_bounds"])),
                config["difficulty_slope_bounds"],
                config["difficulty_slope_bounds"],
                tuple(np.log(config["hazard_rate_bounds"])),
                config["difficulty_slope_bounds"],
                config["difficulty_slope_bounds"],
            ],
            options={"maxiter": config["maxiter"], "ftol": 1e-8},
        )
        theta = np.asarray(result.x, dtype=float)
        success &= bool(result.success)
        nfev += int(result.nfev)
        current, _ = total_nll(
            sensory_sd, beta_velocity, sigma_motor, p_switch,
            latency_seconds, theta,
        )
        history.append({
            "cycle": cycle,
            "nll_per_obs": current,
            "beta_velocity": beta_velocity,
            "sigma_motor": sigma_motor,
            "sensorimotor_latency_ms": latency_seconds * 1000.0,
            "theta": theta.copy(),
        })
        if 0 <= previous - current <= config["block_tol"] * max(1.0, abs(previous)):
            break
        previous = current

    _, condition_values = total_nll(
        sensory_sd, beta_velocity, sigma_motor, p_switch,
        latency_seconds, theta,
    )
    fits = []
    for index in range(count):
        acquisition, loss = _targetidsens3_hazards(
            theta, difficulty_background[index], difficulty_visibility[index]
        )
        fits.append({
            "condition_index": index + 1,
            "sensory_sd_zero_speed": float(sensory_sd[index]),
            "p_switch": float(p_switch[index]),
            "switch_rate_per_s": float(
                -np.log1p(-p_switch[index]) / config["median_dt"]
            ),
            "acquisition_rate_per_s": acquisition,
            "loss_rate_per_s": loss,
            "beta_velocity": beta_velocity,
            "sigma_motor": sigma_motor,
            "sensorimotor_latency_ms": latency_seconds * 1000.0,
            "train_nll_per_obs": float(condition_values[index]),
            "optimizer_success": success,
            "optimizer_nfev": nfev,
        })
    return fits, theta, history


def _targetidsens3_fold_worker(
    fold_index, base_model, difficulty, config, gate
):
    base_result = base_model["fold_results"][fold_index]
    initial_fits = sorted(
        base_result["condition_fits"], key=lambda value: value["condition_index"]
    )
    data = _plot_data(base_model)
    datasets = []
    for fit in initial_fits:
        datasets.append(_targetidsens_subset(data, fit["train_rows"]))
    fits, theta, history = _fit_targetidsens3_joint(
        datasets,
        initial_fits,
        difficulty["background"],
        difficulty["visibility"],
        config,
        gate,
    )
    for fit, initial in zip(fits, initial_fits):
        condition = base_model["conditions"][fit["condition_index"] - 1]
        fit.update({
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "train_rows": np.asarray(initial["train_rows"], dtype=int),
            "test_rows": np.asarray(initial["test_rows"], dtype=int),
        })
    return {
        "fold": fold_index + 1,
        "condition_fits": fits,
        "theta": theta,
        "block_history": history,
    }


def fit_targetidsens3(
    targetidsens_model,
    *,
    nontracking_emission="uniform",
    exclusion_radius=4.0,
    transition_width=0.5,
    near_target_floor=0.01,
    integration_step=0.2,
    initial_tracking_probability=0.99,
    hazard_rate_bounds=(1e-3, 20.0),
    difficulty_slope_bounds=(0.0, 3.0),
    initial_acquisition_rate=2.0,
    initial_loss_rate=0.10,
    maxiter=80,
    block_cycles=4,
    block_tol=1e-6,
    n_jobs=-1,
    optimize=True,
):
    """Jointly fit TLeft/TRight/non-tracking HMMs on the existing CV folds."""
    if not str(targetidsens_model.get("schema", "")).startswith("targetidsens-"):
        raise TypeError("targetidsens_model must be returned by fit_targetidsens")
    if nontracking_emission not in ("uniform", "distance-gated"):
        raise ValueError("nontracking_emission must be 'uniform' or 'distance-gated'")
    initial_tracking_probability = float(initial_tracking_probability)
    if not 0 < initial_tracking_probability < 1:
        raise ValueError("initial_tracking_probability must lie between 0 and 1")
    data = _plot_data(targetidsens_model)
    screen_area = float(data.get("screen_area", np.nan))
    if not np.isfinite(screen_area) or screen_area <= 0:
        raise ValueError(
            "The export needs geometry.screenRect to define the N-state density"
        )
    gate = None
    if nontracking_emission == "distance-gated":
        gate = _sm._make_distance_gate(
            data, exclusion_radius, transition_width,
            near_target_floor, integration_step,
        )
    base_config = targetidsens_model["config"]
    difficulty = _targetidsens3_difficulty(targetidsens_model)
    config = {
        "process_q": base_config["process_q"],
        "median_dt": base_config["median_dt"],
        "initial_sensory_sd": base_config["initial_sensory_sd"],
        "sensory_sd_bounds": base_config["sensory_sd_bounds"],
        "beta_velocity_bounds": base_config["beta_velocity_bounds"],
        "sigma_bounds": base_config["sigma_bounds"],
        "p_switch_bounds": base_config["p_switch_bounds"],
        "switch_parameterization": "log_rate_per_s",
        "sensorimotor_latency_bounds_ms": base_config[
            "sensorimotor_latency_bounds_ms"
        ],
        "screen_area": screen_area,
        "initial_tracking_probability": initial_tracking_probability,
        "hazard_rate_bounds": tuple(float(value) for value in hazard_rate_bounds),
        "difficulty_slope_bounds": tuple(
            float(value) for value in difficulty_slope_bounds
        ),
        "hazard_start_theta": np.asarray([
            np.log(initial_acquisition_rate), 0.1, 0.1,
            np.log(initial_loss_rate), 0.1, 0.1,
        ]),
        "maxiter": int(maxiter),
        "block_cycles": int(block_cycles),
        "block_tol": float(block_tol),
        "nontracking_emission": nontracking_emission,
    }
    n_folds = len(targetidsens_model["fold_results"])
    n_jobs = _sm._validate_n_jobs(n_jobs)
    config["optimize_independent"] = bool(optimize)
    if bool(optimize):
        print(
            f"Fitting targetIDsens3 ({nontracking_emission} N): "
            f"{n_folds} outer folds; n_jobs={n_jobs}"
        )
        if n_jobs == 1:
            fold_results = []
            for fold_index in range(n_folds):
                fold_results.append(_targetidsens3_fold_worker(
                    fold_index, targetidsens_model, difficulty, config, gate
                ))
                print(f"targetIDsens3 folds completed: {fold_index + 1}/{n_folds}")
        else:
            fold_results = joblib.Parallel(n_jobs=n_jobs)(
                joblib.delayed(_targetidsens3_fold_worker)(
                    fold_index, targetidsens_model, difficulty, config, gate
                )
                for fold_index in range(n_folds)
            )
            fold_results.sort(key=lambda value: value["fold"])
    else:
        print(
            f"Initializing targetIDsens3 folds without independent fitting: "
            f"{n_folds} folds"
        )
        fold_results = []
        theta = np.asarray(config["hazard_start_theta"], dtype=float)
        for fold_index, base_result in enumerate(
            targetidsens_model["fold_results"]
        ):
            condition_fits = []
            for initial in sorted(
                base_result["condition_fits"],
                key=lambda value: value["condition_index"],
            ):
                index = int(initial["condition_index"]) - 1
                acquisition, loss = _targetidsens3_hazards(
                    theta, difficulty["background"][index],
                    difficulty["visibility"][index],
                )
                condition_fits.append({
                    "condition_index": index + 1,
                    "backgroundNoiseLvl": initial["backgroundNoiseLvl"],
                    "targetVisibility": initial["targetVisibility"],
                    "train_rows": np.asarray(initial["train_rows"], dtype=int),
                    "test_rows": np.asarray(initial["test_rows"], dtype=int),
                    "sensory_sd_zero_speed": initial["sensory_sd_zero_speed"],
                    "p_switch": initial["p_switch"],
                    "acquisition_rate_per_s": acquisition,
                    "loss_rate_per_s": loss,
                    "beta_velocity": initial["beta_velocity"],
                    "sigma_motor": initial["sigma_motor"],
                    "sensorimotor_latency_ms": initial[
                        "sensorimotor_latency_ms"
                    ],
                    "optimizer_success": True,
                    "initialization_only": True,
                })
            fold_results.append({
                "fold": fold_index + 1, "condition_fits": condition_fits,
                "theta": theta.copy(), "block_history": [],
                "initialization_only": True,
            })

    shape = data["mask"].shape
    cv_predictive = np.full((*shape, 3), np.nan)
    cv_filtered = np.full((*shape, 3), np.nan)
    cv_smoothed = np.full((*shape, 3), np.nan)
    cv_prediction = np.full((*shape, 2), np.nan)
    cv_mu = np.full((*shape, 2, 2), np.nan)
    cv_score = np.zeros(shape, dtype=bool)
    nll_sum = 0.0
    observations = 0
    if bool(optimize):
      for result in fold_results:
        for fit in result["condition_fits"]:
            rows = np.asarray(fit["test_rows"], dtype=int)
            local_config = dict(config)
            local_config["current_latency_seconds"] = (
                fit["sensorimotor_latency_ms"] / 1000.0
            )
            evaluated = _evaluate_targetidsens3(
                _targetidsens_subset(data, rows),
                fit["sensory_sd_zero_speed"], fit["beta_velocity"],
                fit["sigma_motor"], fit["p_switch"],
                fit["acquisition_rate_per_s"], fit["loss_rate_per_s"],
                local_config, gate, return_posterior=True,
            )
            cv_predictive[rows] = evaluated["predictive"]
            cv_filtered[rows] = evaluated["filtered"]
            cv_smoothed[rows] = evaluated["smoothed"]
            cv_prediction[rows] = evaluated["prediction"]
            cv_mu[rows] = evaluated["mu"]
            cv_score[rows] = evaluated["score_mask"]
            fit["test_nll_per_obs"] = evaluated["nll_per_obs"]
            fit["test_n_obs"] = evaluated["n_obs"]
            fit["test_mean_p_nontracking"] = float(np.nanmean(
                evaluated["smoothed"][:, :, 2][evaluated["score_mask"]]
            ))
            nll_sum += evaluated["nll_per_obs"] * evaluated["n_obs"]
            observations += evaluated["n_obs"]
    schema_suffix = "uniform" if gate is None else "distance-gated"
    return {
        "schema": f"targetidsens3-{schema_suffix}-cv-v1",
        "sensory_model": targetidsens_model,
        "conditions": targetidsens_model["conditions"],
        "condition_for_row": targetidsens_model["condition_for_row"],
        "fold_for_row": targetidsens_model["fold_for_row"],
        "trial_idx": targetidsens_model["trial_idx"],
        "position_unit": targetidsens_model["position_unit"],
        "config": config,
        "difficulty": difficulty,
        "nontracking_emission_model": gate,
        "fold_results": fold_results,
        "cv_predictive": cv_predictive,
        "cv_filtered": cv_filtered,
        "cv_smoothed": cv_smoothed,
        "cv_prediction": cv_prediction,
        "cv_mu": cv_mu,
        "cv_observation_mask": cv_score,
        "cv_metrics": {
            "nll_per_observation": (
                nll_sum / observations if observations else np.nan
            ),
            "n_observations": observations,
            "mean_p_nontracking": float(np.nanmean(
                cv_smoothed[:, :, 2][cv_score]
            )) if observations else np.nan,
        },
    }


def fit_targetidsens3_uniform(targetidsens_model, **kwargs):
    """Fit targetIDsens3 with a spatially uniform non-tracking state."""
    return fit_targetidsens3(
        targetidsens_model, nontracking_emission="uniform", **kwargs
    )


def fit_targetidsens3_distance_gated(targetidsens_model, **kwargs):
    """Fit targetIDsens3 with N suppressed near either predicted target."""
    return fit_targetidsens3(
        targetidsens_model, nontracking_emission="distance-gated", **kwargs
    )


def _targetidsens3_condition_table(model):
    rows = []
    for condition_index, condition in enumerate(model["conditions"]):
        fits = [
            next(
                fit for fit in result["condition_fits"]
                if fit["condition_index"] == condition_index + 1
            )
            for result in model["fold_results"]
        ]
        selected = np.flatnonzero(
            np.asarray(model["condition_for_row"]) == condition_index
        )
        valid = model["cv_observation_mask"][selected]
        p_n = model["cv_smoothed"][selected, :, 2]
        values = {
            "condition": condition_index + 1,
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "sensorySD_mean": np.mean([
                fit["sensory_sd_zero_speed"] for fit in fits
            ]),
            "sensorySD_foldSD": np.std([
                fit["sensory_sd_zero_speed"] for fit in fits
            ], ddof=1),
            "pSwitch_mean": np.mean([fit["p_switch"] for fit in fits]),
            "pSwitch_foldSD": np.std([fit["p_switch"] for fit in fits], ddof=1),
            "acquisitionRate_mean": np.mean([
                fit["acquisition_rate_per_s"] for fit in fits
            ]),
            "acquisitionRate_foldSD": np.std([
                fit["acquisition_rate_per_s"] for fit in fits
            ], ddof=1),
            "lossRate_mean": np.mean([
                fit["loss_rate_per_s"] for fit in fits
            ]),
            "lossRate_foldSD": np.std([
                fit["loss_rate_per_s"] for fit in fits
            ], ddof=1),
            "heldoutMeanPN": float(np.nanmean(p_n[valid])),
        }
        nll_sum = sum(
            fit["test_nll_per_obs"] * fit["test_n_obs"] for fit in fits
        )
        n_obs = sum(fit["test_n_obs"] for fit in fits)
        values["heldoutNLLperObs"] = nll_sum / n_obs
        rows.append(values)
    return pd.DataFrame(rows)


def summarize_targetidsens3(model):
    """Print condition and shared estimates for one targetIDsens3 model."""
    table = _targetidsens3_condition_table(model)
    beta = np.asarray([
        result["condition_fits"][0]["beta_velocity"]
        for result in model["fold_results"]
    ])
    sigma = np.asarray([
        result["condition_fits"][0]["sigma_motor"]
        for result in model["fold_results"]
    ])
    latency = np.asarray([
        result["condition_fits"][0]["sensorimotor_latency_ms"]
        for result in model["fold_results"]
    ])
    kind = model["config"]["nontracking_emission"]
    print(f"targetIDsens3: TLeft, TRight, N; {kind} N emission")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "shared fold parameters (mean +/- SD): "
        f"beta_velocity={beta.mean():.4f} +/- {beta.std(ddof=1):.4f}; "
        f"sigma_motor={sigma.mean():.4f} +/- {sigma.std(ddof=1):.4f}; "
        f"sensorimotor_latency={latency.mean():.1f} +/- "
        f"{latency.std(ddof=1):.1f} ms"
    )
    print(
        f"aggregate held-out NLL/obs="
        f"{model['cv_metrics']['nll_per_observation']:.5f}; "
        f"mean P(N)={model['cv_metrics']['mean_p_nontracking']:.4f}"
    )
    return table


def print_targetidsens3_transition_matrices(model, dt=None, fold=None):
    """Print condition transition matrices with rows=current, columns=next.

    When ``fold`` is omitted, matrices are averaged element-wise across outer
    folds. The default time interval is the model's median sample interval.
    """
    if not str(model.get("schema", "")).startswith("targetidsens3-"):
        raise TypeError("model must be returned by fit_targetidsens3")
    dt = float(model["config"]["median_dt"] if dt is None else dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite number of seconds")
    if fold is None:
        results = model["fold_results"]
        fold_label = f"mean across {len(results)} outer folds"
    else:
        fold = int(fold)
        results = [
            result for result in model["fold_results"]
            if result["fold"] == fold
        ]
        if not results:
            raise ValueError(f"fold {fold} is not present in this model")
        fold_label = f"outer fold {fold}"
    state_names = ("TLeft", "TRight", "N")
    matrices = {}
    kind = model["config"]["nontracking_emission"]
    print(
        f"targetIDsens3 transition matrices ({kind} N; dt={dt:.6f} s; "
        f"{fold_label})"
    )
    print("rows = current state; columns = next state")
    print("state order: TLeft, TRight, N")
    for condition_index, condition in enumerate(model["conditions"], start=1):
        fold_matrices = []
        for result in results:
            fit = next(
                item for item in result["condition_fits"]
                if item["condition_index"] == condition_index
            )
            fold_matrices.append(_targetidsens3_transition(
                dt,
                fit["p_switch"],
                fit["acquisition_rate_per_s"],
                fit["loss_rate_per_s"],
            ))
        matrix = np.mean(fold_matrices, axis=0)
        matrices[condition_index] = matrix
        frame = pd.DataFrame(matrix, index=state_names, columns=state_names)
        print(
            f"\ncondition {condition_index}: "
            f"bg={condition['backgroundNoiseLvl']:g}, "
            f"vis={condition['targetVisibility']:g}"
        )
        print(frame.to_string(float_format=lambda value: f"{value:.6f}"))
    return matrices


def summarize_targetidsens3_dwell_times(model, dt=None):
    """Print condition dwell times as mean and SD across outer folds.

    Identity dwell is the expected duration of one uninterrupted TLeft or
    TRight run, ending at either an identity switch or entry into N. Tracking
    bout dwell ignores identity switches and ends only upon entry into N.
    """
    if not str(model.get("schema", "")).startswith("targetidsens3-"):
        raise TypeError("model must be returned by fit_targetidsens3")
    dt = float(model["config"]["median_dt"] if dt is None else dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite number of seconds")
    rows = []
    for condition_index, condition in enumerate(model["conditions"], start=1):
        identity_dwell = []
        tracking_dwell = []
        nontracking_dwell = []
        for result in model["fold_results"]:
            fit = next(
                item for item in result["condition_fits"]
                if item["condition_index"] == condition_index
            )
            p_loss = 1.0 - np.exp(-fit["loss_rate_per_s"] * dt)
            p_acquire = 1.0 - np.exp(-fit["acquisition_rate_per_s"] * dt)
            p_leave_identity = 1.0 - (
                (1.0 - p_loss) * (1.0 - fit["p_switch"])
            )
            identity_dwell.append(dt / p_leave_identity)
            tracking_dwell.append(dt / p_loss)
            nontracking_dwell.append(dt / p_acquire)
        identity_dwell = np.asarray(identity_dwell)
        tracking_dwell = np.asarray(tracking_dwell)
        nontracking_dwell = np.asarray(nontracking_dwell)
        rows.append({
            "condition": condition_index,
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "TLeftOrTRightDwell_s_mean": identity_dwell.mean(),
            "TLeftOrTRightDwell_s_foldSD": identity_dwell.std(ddof=1),
            "trackedBoutDwell_s_mean": tracking_dwell.mean(),
            "trackedBoutDwell_s_foldSD": tracking_dwell.std(ddof=1),
            "nontrackingDwell_s_mean": nontracking_dwell.mean(),
            "nontrackingDwell_s_foldSD": nontracking_dwell.std(ddof=1),
        })
    table = pd.DataFrame(rows)
    kind = model["config"]["nontracking_emission"]
    print(
        f"targetIDsens3 dwell times ({kind} N; dt={dt:.6f} s; "
        "mean and SD across outer folds)"
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return table


def summarize_targetidsens_dwell_times(model, dt=None):
    """Print identity-state dwell times for the two-state targetIDsens model."""
    if not str(model.get("schema", "")).startswith("targetidsens-condition-"):
        raise TypeError("model must be returned by fit_targetidsens")
    dt = float(model["config"]["median_dt"] if dt is None else dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite number of seconds")
    rows = []
    for condition_index, condition in enumerate(model["conditions"], start=1):
        dwell = []
        for result in model["fold_results"]:
            fit = next(
                item for item in result["condition_fits"]
                if item["condition_index"] == condition_index
            )
            dwell.append(dt / fit["p_switch"])
        dwell = np.asarray(dwell)
        rows.append({
            "condition": condition_index,
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "TLeftOrTRightDwell_s_mean": dwell.mean(),
            "TLeftOrTRightDwell_s_foldSD": dwell.std(ddof=1),
        })
    table = pd.DataFrame(rows)
    print(
        f"targetIDsens two-state identity dwell times (dt={dt:.6f} s; "
        "mean and SD across outer folds)"
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return table


def compare_targetidsens3(uniform_model, distance_gated_model):
    """Compare held-out fit for uniform and distance-sensitive N emissions."""
    if not np.array_equal(
        uniform_model["fold_for_row"], distance_gated_model["fold_for_row"]
    ):
        raise ValueError("Models must use identical held-out folds")
    rows = []
    for label, model in (
        ("uniform", uniform_model),
        ("distance-gated", distance_gated_model),
    ):
        rows.append({
            "model": label,
            "heldoutNLLperObs": model["cv_metrics"]["nll_per_observation"],
            "meanPnontracking": model["cv_metrics"]["mean_p_nontracking"],
            "nObservations": model["cv_metrics"]["n_observations"],
        })
    table = pd.DataFrame(rows)
    improvement = (
        table.loc[0, "heldoutNLLperObs"]
        - table.loc[1, "heldoutNLLperObs"]
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    print(
        "held-out NLL improvement in favor of distance-gated: "
        f"{improvement:+.5f} per observation"
    )
    return table


def compare_targetidsens3_parameters(uniform_model, distance_gated_model):
    """Print fold-level and condition-level parameter comparisons."""
    global_rows = []
    condition_tables = []
    theta_names = (
        "logAcquireBaseline", "acquireBgSlope", "acquireVisSlope",
        "logLossBaseline", "lossBgSlope", "lossVisSlope",
    )
    for label, model in (
        ("uniform", uniform_model),
        ("distance-gated", distance_gated_model),
    ):
        beta = np.asarray([
            result["condition_fits"][0]["beta_velocity"]
            for result in model["fold_results"]
        ])
        sigma = np.asarray([
            result["condition_fits"][0]["sigma_motor"]
            for result in model["fold_results"]
        ])
        latency = np.asarray([
            result["condition_fits"][0]["sensorimotor_latency_ms"]
            for result in model["fold_results"]
        ])
        theta = np.asarray([result["theta"] for result in model["fold_results"]])
        row = {
            "model": label,
            "betaVelocity_mean": beta.mean(),
            "betaVelocity_foldSD": beta.std(ddof=1),
            "sigmaMotor_mean": sigma.mean(),
            "sigmaMotor_foldSD": sigma.std(ddof=1),
            "latencyMs_mean": latency.mean(),
            "latencyMs_foldSD": latency.std(ddof=1),
        }
        for name, values in zip(theta_names, theta.T):
            row[f"{name}_mean"] = values.mean()
            row[f"{name}_foldSD"] = values.std(ddof=1)
        global_rows.append(row)
        local = _targetidsens3_condition_table(model).copy()
        local.insert(0, "model", label)
        condition_tables.append(local)
    output = {
        "global": pd.DataFrame(global_rows),
        "by_condition": pd.concat(condition_tables, ignore_index=True),
    }
    print("Global parameter comparison (mean and SD across outer folds)")
    print(output["global"].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))
    print("\nCondition-specific parameter comparison")
    print(output["by_condition"].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))
    return output


def plot_targetidsens3_comparison(uniform_model, distance_gated_model):
    """Plot paired fit, occupancy, and fitted parameter comparisons."""
    models = (uniform_model, distance_gated_model)
    labels = ("uniform", "distance-gated")
    colors = ("0.45", "#6f4e9c")
    conditions = uniform_model["conditions"]
    positions = np.arange(len(conditions))
    condition_labels = [
        f"bg={item['backgroundNoiseLvl']:g}\nvis={item['targetVisibility']:g}"
        for item in conditions
    ]
    figure, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    fold_nll = []
    for model in models:
        values = []
        for result in model["fold_results"]:
            nll_sum = sum(
                fit["test_nll_per_obs"] * fit["test_n_obs"]
                for fit in result["condition_fits"]
            )
            n_obs = sum(fit["test_n_obs"] for fit in result["condition_fits"])
            values.append(nll_sum / n_obs)
        fold_nll.append(np.asarray(values))
    for fold in range(len(fold_nll[0])):
        axes[0, 0].plot(
            [0, 1], [fold_nll[0][fold], fold_nll[1][fold]],
            color="0.75", marker="o", lw=1,
        )
    axes[0, 0].scatter(
        [0, 1], [fold_nll[0].mean(), fold_nll[1].mean()],
        c=colors, s=65, edgecolor="black", zorder=3,
    )
    axes[0, 0].set_xticks([0, 1], labels)
    axes[0, 0].set_title("Paired held-out fit")
    axes[0, 0].set_ylabel("NLL / observation")

    tables = [_targetidsens3_condition_table(model) for model in models]
    condition_specs = (
        (axes[0, 1], "sensorySD_mean", "sensorySD_foldSD", "Sensory SD"),
        (axes[0, 2], "pSwitch_mean", "pSwitch_foldSD", "Identity switching"),
        (axes[1, 0], "heldoutMeanPN", None, "Held-out N occupancy"),
        (axes[1, 1], "acquisitionRate_mean", "acquisitionRate_foldSD", "Acquisition rate"),
        (axes[1, 2], "lossRate_mean", "lossRate_foldSD", "Loss rate"),
    )
    for axis, column, error_column, title in condition_specs:
        for model_index, (label, color, table) in enumerate(
            zip(labels, colors, tables)
        ):
            offset = -0.07 if model_index == 0 else 0.07
            errors = None if error_column is None else table[error_column]
            axis.errorbar(
                positions + offset, table[column], yerr=errors,
                fmt="o-", capsize=3, color=color, label=label,
            )
        axis.set_xticks(positions, condition_labels)
        axis.set_title(title)
        axis.legend(fontsize=8)
    axes[0, 2].set_ylabel("p_switch / step")
    axes[1, 0].set_ylabel("mean smoothed P(N)")
    axes[1, 1].set_ylabel("rate (1/s)")
    axes[1, 2].set_ylabel("rate (1/s)")

    for model_index, (model, label, color) in enumerate(zip(models, labels, colors)):
        beta = np.asarray([
            result["condition_fits"][0]["beta_velocity"]
            for result in model["fold_results"]
        ])
        sigma = np.asarray([
            result["condition_fits"][0]["sigma_motor"]
            for result in model["fold_results"]
        ])
        latency = np.asarray([
            result["condition_fits"][0]["sensorimotor_latency_ms"]
            for result in model["fold_results"]
        ])
        for axis, values in (
            (axes[2, 0], beta),
            (axes[2, 1], sigma),
            (axes[2, 2], latency),
        ):
            axis.scatter(np.full(len(values), model_index), values, color=color, alpha=0.65)
            axis.errorbar(
                model_index, values.mean(), yerr=values.std(ddof=1),
                fmt="o", capsize=4, color=color,
            )
    axes[2, 0].set_xticks([0, 1], labels)
    axes[2, 0].set_title("Velocity dependence")
    axes[2, 0].set_ylabel("beta_velocity")
    axes[2, 1].set_xticks([0, 1], labels)
    axes[2, 1].set_title("Motor SD")
    axes[2, 1].set_ylabel(uniform_model["position_unit"])
    axes[2, 2].set_xticks([0, 1], labels)
    axes[2, 2].set_title("Sensorimotor latency")
    axes[2, 2].set_ylabel("ms")
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
    return figure, axes


def plot_targetidsens3_trial(
    trial_no, uniform_model, distance_gated_model, state_estimate="smoothed",
    detail_model="distance-gated",
):
    """Compare uniform and distance-gated three-state predictions on a trial."""
    key = {
        "smoothed": "cv_smoothed",
        "filtered": "cv_filtered",
        "predictive": "cv_predictive",
    }.get(state_estimate)
    if key is None:
        raise ValueError("state_estimate must be smoothed, filtered, or predictive")
    if detail_model not in ("uniform", "distance-gated"):
        raise ValueError("detail_model must be 'uniform' or 'distance-gated'")
    detailed = (
        uniform_model if detail_model == "uniform" else distance_gated_model
    )
    data = _plot_data(distance_gated_model["sensory_model"])
    matches = np.flatnonzero(np.asarray(distance_gated_model["trial_idx"]) == int(trial_no))
    if matches.size != 1:
        raise ValueError(f"Expected one fitted row for trial {trial_no}; found {matches.size}")
    row = int(matches[0])
    time = np.asarray(data["t_rel"][row], dtype=float)
    plot_valid = np.asarray(
        data.get("gaze_available", data["mask"])[row], dtype=bool
    )
    displayed_predictions = []
    for model in (uniform_model, distance_gated_model):
        probabilities = np.array(model[key][row], copy=True)
        probabilities[~plot_valid] = np.nan
        tracked = probabilities[:, 0] + probabilities[:, 1]
        conditional_left = np.divide(
            probabilities[:, 0], tracked,
            out=np.full(len(time), np.nan), where=tracked > 0,
        )
        means = model["cv_mu"][row]
        prediction = (
            conditional_left[:, None] * means[:, 0, :]
            + (1.0 - conditional_left[:, None]) * means[:, 1, :]
        )
        prediction[~plot_valid] = np.nan
        displayed_predictions.append(prediction)
    figure, axes = plt.subplots(
        4, 1, figsize=(12, 10), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": (1.0, 1.0, 0.75, 0.65)},
    )
    for axis, component, coordinate in zip(axes[:2], (0, 1), ("x", "y")):
        axis.plot(time, data["x1"][row, :, component], color="tab:orange", label="TLeft")
        axis.plot(time, data["x2"][row, :, component], color="tab:blue", label="TRight")
        axis.plot(time, data["gaze"][row, :, component], color="tab:green", alpha=0.6, label="Gaze")
        axis.plot(
            time, displayed_predictions[0][:, component],
            ":", color="0.35", lw=1.7, label="Uniform N prediction",
        )
        axis.plot(
            time, displayed_predictions[1][:, component],
            "--", color="#6f4e9c", lw=2.0, label="Distance-gated prediction",
        )
        axis.set_ylabel(f"{coordinate} ({distance_gated_model['position_unit']})")
    axes[0].legend(ncol=5, frameon=False, fontsize=8)
    probabilities = np.array(detailed[key][row], copy=True)
    probabilities[~plot_valid] = np.nan
    for state, label, color in (
        (0, "P(TLeft)", "tab:orange"),
        (1, "P(TRight)", "tab:blue"),
        (2, "P(N)", "#6f4e9c"),
    ):
        axes[2].plot(time, probabilities[:, state], color=color, label=label)
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_ylabel(f"{state_estimate} probability")
    axes[2].set_title(f"Detailed states: {detail_model} N emission")
    axes[2].legend(ncol=3, frameon=False)
    axes[3].plot(
        time, np.where(plot_valid, uniform_model[key][row, :, 2], np.nan),
        color="0.45", label="Uniform P(N)"
    )
    axes[3].plot(
        time, np.where(
            plot_valid, distance_gated_model[key][row, :, 2], np.nan
        ),
        color="#6f4e9c", label="Distance-gated P(N)",
    )
    axes[3].set_ylim(-0.02, 1.02)
    axes[3].set_ylabel("P(N)")
    axes[3].set_xlabel("Time from trial start (s)")
    axes[3].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2)
    fold = int(distance_gated_model["fold_for_row"][row])
    figure.suptitle(
        f"targetIDsens3 trial {trial_no}; held-out fold {fold}; "
        f"{state_estimate} states; detail={detail_model}"
    )
    return figure, axes


def explore_targetidsens3_trial(
    uniform_model, distance_gated_model, trial_no=None
):
    """Interactively inspect held-out targetIDsens3 trial predictions."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError(
            "The interactive explorer requires ipywidgets in the notebook environment."
        ) from exc
    if not np.array_equal(
        uniform_model["trial_idx"], distance_gated_model["trial_idx"]
    ):
        raise ValueError("Models do not contain identical retained trials")
    if not np.array_equal(
        uniform_model["fold_for_row"], distance_gated_model["fold_for_row"]
    ):
        raise ValueError("Models do not use identical outer folds")

    trial_numbers = np.asarray(uniform_model["trial_idx"], dtype=int)
    condition_for_row = np.asarray(uniform_model["condition_for_row"], dtype=int)
    if trial_no is None:
        trial_no = int(trial_numbers[0])
    if int(trial_no) not in trial_numbers:
        raise ValueError(f"Trial {trial_no} is not present in these models")
    trial_options = []
    for row, number in enumerate(trial_numbers):
        condition_index = condition_for_row[row]
        condition = uniform_model["conditions"][condition_index]
        trial_options.append((
            f"Trial {number} - condition {condition_index + 1}: "
            f"bg={condition['backgroundNoiseLvl']:g}, "
            f"vis={condition['targetVisibility']:g}",
            int(number),
        ))
    trial_widget = widgets.Dropdown(
        options=trial_options,
        value=int(trial_no),
        description="Trial:",
        layout=widgets.Layout(width="540px"),
        style={"description_width": "75px"},
    )
    state_widget = widgets.Dropdown(
        options=[
            ("Smoothed (retrospective)", "smoothed"),
            ("Filtered (through current gaze)", "filtered"),
            ("Predictive (before current gaze)", "predictive"),
        ],
        value="smoothed",
        description="States:",
        layout=widgets.Layout(width="330px"),
        style={"description_width": "75px"},
    )
    detail_widget = widgets.ToggleButtons(
        options=[("Distance-gated detail", "distance-gated"), ("Uniform detail", "uniform")],
        value="distance-gated",
        description="Detail:",
        style={"description_width": "75px"},
    )
    output = widgets.Output()

    def render(change=None):
        with output:
            clear_output(wait=True)
            figure, _ = plot_targetidsens3_trial(
                trial_widget.value,
                uniform_model,
                distance_gated_model,
                state_estimate=state_widget.value,
                detail_model=detail_widget.value,
            )
            plt.show()
            plt.close(figure)

    for control in (trial_widget, state_widget, detail_widget):
        control.observe(render, names="value")
    interface = widgets.VBox([
        widgets.HBox([trial_widget, state_widget]),
        detail_widget,
        output,
    ])
    display(interface)
    render()
    return interface
