"""Compact one-target sensory-motor baseline.

The baseline has no latent target-identity transitions. For condition c,

    mu[t] = (1 - K[c]) * mu[t - 1] + K[c] * target[t]
    gaze[t] ~ Normal(mu[t], sigma_motor**2 I)

K varies by perceptual-difficulty condition and sigma_motor is shared. Trial
cross-validation produces leakage-free predictions for diagnostics and later
sensory-model extensions.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import fftconvolve
from scipy.special import expit

import cops_eye

try:
    from numba import njit
except ImportError:  # Keep the notebook usable in a minimal environment.
    njit = None


_NUMBA_AVAILABLE = njit is not None


_ACTIVE_MODEL = None
_ACTIVE_SENSORY_MODEL = None


def _validate_n_jobs(n_jobs):
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs must be nonzero (use -1 for all CPU cores)")
    return n_jobs


def _run_fold_jobs(worker, n_folds, worker_args, n_jobs):
    """Run independent fold workers and return results in fold order."""
    n_jobs = _validate_n_jobs(n_jobs)
    if n_jobs == 1:
        results = [worker(index, *worker_args) for index in range(n_folds)]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError(
                "Parallel fold fitting requires joblib; install it with "
                "`python -m pip install joblib`."
            ) from exc
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(worker)(index, *worker_args) for index in range(n_folds)
        )
    return sorted(results, key=lambda item: item["fold_index"])


def select_sm_file(initial_dir=None):
    """Open a native chooser for a MATLAB LQG export."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("The optional file chooser requires tkinter") from exc
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select one-target LQG export",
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


def _meta_vector(meta, name, n_trials, default=np.nan):
    value = np.asarray(
        _field(meta, name, np.full(n_trials, default)), dtype=float
    ).reshape(-1)
    if value.size != n_trials:
        raise ValueError(
            f"trialMeta.{name} must contain {n_trials} values; got {value.size}"
        )
    return value


def _trial_vector(export, n_trials):
    candidates = (
        _field(export, "trialIdx"),
        _field(_field(export, "trialMeta", {}), "trialIdx"),
    )
    for value in candidates:
        if value is not None and np.asarray(value).size == n_trials:
            return np.asarray(value).reshape(-1).astype(int)
    return np.arange(1, n_trials + 1)


def _time_matrix(export, n_trials, n_time, name, default):
    value = _field(export, name)
    if value is not None and np.asarray(value).shape == (n_trials, n_time):
        return np.asarray(value, dtype=float)
    return np.tile(default(n_time), (n_trials, 1))


def load_sm_data(data_file, *, background_values=None, convert_to_degrees=True):
    """Load one-target trials and select the channel marked targetPresent."""
    data_file = Path(data_file).expanduser().resolve()
    raw = {
        key: value
        for key, value in loadmat(data_file, simplify_cells=True).items()
        if not key.startswith("__")
    }
    x1 = _as_positions(_field(raw, "x1"), "x1")
    x2 = _as_positions(_field(raw, "x2"), "x2")
    gaze = _as_positions(_field(raw, "gaze"), "gaze")
    if x1.shape != x2.shape or x1.shape != gaze.shape:
        raise ValueError("x1, x2, and gaze must have identical shapes")
    n_trials, n_time, _ = x1.shape

    meta = _field(raw, "trialMeta", {})
    target_num = _meta_vector(meta, "targetNum", n_trials)
    background = _meta_vector(meta, "backgroundNoiseLvl", n_trials)
    visibility = _meta_vector(meta, "targetVisibility", n_trials)
    trial_idx = _trial_vector(raw, n_trials)
    t_rel = _time_matrix(raw, n_trials, n_time, "tRelSec", np.arange)
    step = _time_matrix(raw, n_trials, n_time, "step", lambda n: np.arange(1, n + 1))

    base_mask = np.asarray(
        _field(raw, "mask", np.ones((n_trials, n_time), dtype=bool)),
        dtype=bool,
    )
    if base_mask.shape != (n_trials, n_time):
        raise ValueError(
            f"mask must have shape {(n_trials, n_time)}; got {base_mask.shape}"
        )

    present_value = _field(raw, "targetPresent")
    if present_value is None:
        present = np.zeros((n_trials, n_time, 2), dtype=bool)
        present[..., 0] = True
    else:
        present = np.asarray(present_value, dtype=bool)
        if present.shape != (n_trials, n_time, 2):
            raise ValueError(
                "targetPresent must have shape "
                f"{(n_trials, n_time, 2)}; got {present.shape}"
            )
    exactly_one = np.sum(present, axis=2) == 1
    target = np.where(present[..., 0, None], x1, x2)
    target_available = exactly_one & np.all(np.isfinite(target), axis=2)
    sample_mask = (
        base_mask
        & target_available
        & np.all(np.isfinite(gaze), axis=2)
    )

    keep = (
        (target_num == 1)
        & np.isfinite(background)
        & np.isfinite(visibility)
        & (np.sum(sample_mask, axis=1) >= 2)
    )
    if background_values is not None:
        requested = np.asarray(background_values, dtype=float).reshape(-1)
        keep &= np.isin(background, requested)
    if not np.any(keep):
        raise ValueError("No usable one-target trials remain after filtering")

    target = target[keep]
    gaze = gaze[keep]
    mask = sample_mask[keep]
    geometry = _field(raw, "geometry", {})
    deg_per_px = float(np.asarray(_field(geometry, "degPerPx", np.nan)).squeeze())
    center = np.asarray(
        _field(geometry, "centerPx", [np.nan, np.nan]), dtype=float
    ).reshape(-1)
    screen_rect_px = np.asarray(
        _field(geometry, "screenRect", [np.nan] * 4), dtype=float
    ).reshape(-1)
    converted = bool(
        convert_to_degrees
        and np.isfinite(deg_per_px)
        and center.size >= 2
        and np.all(np.isfinite(center[:2]))
    )
    if converted:
        center = center[:2]
        target = (target - center) * deg_per_px
        gaze = (gaze - center) * deg_per_px
    if screen_rect_px.size >= 4 and np.all(np.isfinite(screen_rect_px[:4])):
        bounds_px = screen_rect_px[:4]
        width_px = max(bounds_px[2] - bounds_px[0], 0.0)
        height_px = max(bounds_px[3] - bounds_px[1], 0.0)
        if converted:
            screen_bounds = (
                bounds_px - np.array([center[0], center[1], center[0], center[1]])
            ) * deg_per_px
            screen_area = width_px * height_px * deg_per_px ** 2
        else:
            screen_bounds = bounds_px
            screen_area = width_px * height_px
    else:
        screen_bounds = np.full(4, np.nan)
        screen_area = np.nan

    return {
        "source_path": str(data_file),
        "target": target,
        "gaze": gaze,
        "mask": mask,
        "target_available": target_available[keep],
        "trial_idx": trial_idx[keep],
        "t_rel": t_rel[keep],
        "step": step[keep],
        "background": background[keep],
        "visibility": visibility[keep],
        "source_rows": np.flatnonzero(keep),
        "position_unit": "deg" if converted else "px",
        "screen_bounds": np.asarray(screen_bounds, dtype=float),
        "screen_area": float(screen_area),
        "conversion": {
            "converted": converted,
            "deg_per_px": deg_per_px if converted else None,
            "center_px": center.tolist() if converted else None,
        },
    }


def _condition_key(bg, visibility):
    return float(bg), -float(visibility)


def _make_conditions(data):
    pairs = sorted(
        {
            (float(bg), float(vis))
            for bg, vis in zip(data["background"], data["visibility"])
        },
        key=lambda pair: _condition_key(*pair),
    )
    conditions = []
    condition_for_row = np.full(len(data["trial_idx"]), -1, dtype=int)
    for index, (bg, visibility) in enumerate(pairs):
        rows = np.flatnonzero(
            (data["background"] == bg) & (data["visibility"] == visibility)
        )
        condition_for_row[rows] = index
        conditions.append(
            {
                "index": index + 1,
                "backgroundNoiseLvl": bg,
                "targetVisibility": visibility,
                "rows": rows,
                "label": f"{index + 1}: bg={bg:g}, vis={visibility:g}",
            }
        )
    return conditions, condition_for_row


def _predict_target(target, k):
    """Low-pass target trajectory without using gaze availability."""
    target = np.asarray(target, dtype=float)
    expected = np.full_like(target, np.nan)
    k = float(k)
    for trial in range(target.shape[0]):
        finite = np.all(np.isfinite(target[trial]), axis=1)
        indices = np.flatnonzero(finite)
        if not indices.size:
            continue
        previous = target[trial, indices[0]].copy()
        for time in range(int(indices[0]), int(indices[-1]) + 1):
            if finite[time]:
                previous = (1.0 - k) * previous + k * target[trial, time]
                expected[trial, time] = previous
    return expected


def _residual_stats(target, gaze, mask, k):
    expected = _predict_target(target, k)
    score = (
        np.asarray(mask, dtype=bool)
        & np.all(np.isfinite(expected), axis=2)
        & np.all(np.isfinite(gaze), axis=2)
    )
    residual = gaze - expected
    squared_distance = np.sum(residual * residual, axis=2)
    values = squared_distance[score]
    return {
        "expected": expected,
        "score": score,
        "residual": residual,
        "squared_distance": squared_distance,
        "sse": float(np.sum(values)) if values.size else np.inf,
        "n_obs": int(values.size),
    }


def _nll_from_stats(stats, sigma):
    if stats["n_obs"] < 1:
        return np.inf
    variance = max(float(sigma), 1e-12) ** 2
    return float(
        np.log(2.0 * np.pi * variance)
        + stats["sse"] / (2.0 * variance * stats["n_obs"])
    )


def _fit_rows(data, conditions, rows_by_condition, k_bounds, sigma_bounds, maxiter):
    k_values = []
    stats_by_condition = []
    for condition, rows in zip(conditions, rows_by_condition):
        rows = np.asarray(rows, dtype=int)
        if not rows.size:
            raise ValueError(f"No fitting trials for {condition['label']}")

        def objective(k):
            return _residual_stats(
                data["target"][rows], data["gaze"][rows], data["mask"][rows], k
            )["sse"]

        result = minimize_scalar(
            objective,
            bounds=tuple(float(value) for value in k_bounds),
            method="bounded",
            options={"maxiter": int(maxiter), "xatol": 1e-6},
        )
        k = float(result.x)
        stats = _residual_stats(
            data["target"][rows], data["gaze"][rows], data["mask"][rows], k
        )
        k_values.append(k)
        stats_by_condition.append(stats)

    total_sse = float(sum(item["sse"] for item in stats_by_condition))
    total_n = int(sum(item["n_obs"] for item in stats_by_condition))
    sigma = np.sqrt(total_sse / max(2 * total_n, 1))
    sigma = float(np.clip(sigma, *sigma_bounds))
    fits = []
    for condition, rows, k, stats in zip(
        conditions, rows_by_condition, k_values, stats_by_condition
    ):
        fits.append(
            {
                "condition_index": condition["index"],
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "K": k,
                "sigma_motor": sigma,
                "train_nll_per_obs": _nll_from_stats(stats, sigma),
                "train_n_obs": stats["n_obs"],
                "train_rows": np.asarray(rows, dtype=int),
            }
        )
    return fits, sigma


def _evaluate_rows(data, rows, k, sigma):
    rows = np.asarray(rows, dtype=int)
    stats = _residual_stats(
        data["target"][rows], data["gaze"][rows], data["mask"][rows], k
    )
    return {
        "nll_per_obs": _nll_from_stats(stats, sigma),
        "n_obs": stats["n_obs"],
        "rmse_2d": float(np.sqrt(stats["sse"] / stats["n_obs"])),
        "rmse_coordinate": float(
            np.sqrt(stats["sse"] / (2 * stats["n_obs"]))
        ),
    }


def _fit_sm_fold(
    fold_index, data, conditions, folds, k_bounds, sigma_bounds, maxiter
):
    train_rows = []
    test_rows = []
    for condition, condition_folds in zip(conditions, folds):
        test = condition_folds[fold_index]
        train = np.setdiff1d(condition["rows"], test)
        train_rows.append(train)
        test_rows.append(test)
    fits, sigma = _fit_rows(
        data, conditions, train_rows, k_bounds, sigma_bounds, maxiter
    )
    return {
        "fold_index": int(fold_index),
        "fits": fits,
        "sigma_motor": float(sigma),
        "test_rows": test_rows,
    }


def fit_sm(
    data_file,
    *,
    n_folds=5,
    seed=20260731,
    background_values=None,
    convert_to_degrees=True,
    k_bounds=(1e-4, 0.75),
    sigma_bounds=(1e-3, 15.0),
    maxiter=80,
    n_jobs=1,
):
    """Fit condition-specific K and one shared sigma by trial CV.

    Independent folds run concurrently when n_jobs != 1. The final all-trial
    fit runs once in the parent process.
    """
    global _ACTIVE_MODEL
    data = load_sm_data(
        data_file,
        background_values=background_values,
        convert_to_degrees=convert_to_degrees,
    )
    conditions, condition_for_row = _make_conditions(data)
    n_folds = int(n_folds)
    n_jobs = _validate_n_jobs(n_jobs)
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    counts = {condition["label"]: len(condition["rows"]) for condition in conditions}
    if any(count < n_folds for count in counts.values()):
        raise ValueError(
            f"Every condition needs at least n_folds trials; counts={counts}"
        )

    rng = np.random.default_rng(seed)
    folds = []
    for condition in conditions:
        folds.append(
            [np.asarray(part, dtype=int) for part in np.array_split(
                rng.permutation(condition["rows"]), n_folds
            )]
        )

    fold_for_row = np.full(len(data["trial_idx"]), -1, dtype=int)
    cv_expected = np.full_like(data["target"], np.nan)
    cv_score = np.zeros(data["mask"].shape, dtype=bool)
    fold_results = []
    print(
        f"Fitting one-target SM baseline: {len(conditions)} condition(s) × "
        f"{n_folds} folds; n_jobs={n_jobs}"
    )
    fitted_folds = _run_fold_jobs(
        _fit_sm_fold,
        n_folds,
        (data, conditions, folds, k_bounds, sigma_bounds, maxiter),
        n_jobs,
    )
    for fitted_fold in fitted_folds:
        fold_index = fitted_fold["fold_index"]
        fits = fitted_fold["fits"]
        sigma = fitted_fold["sigma_motor"]
        test_rows = fitted_fold["test_rows"]
        for fit, test in zip(fits, test_rows):
            evaluation = _evaluate_rows(data, test, fit["K"], sigma)
            fit.update(
                {
                    "test_rows": np.asarray(test, dtype=int),
                    "test_nll_per_obs": evaluation["nll_per_obs"],
                    "test_n_obs": evaluation["n_obs"],
                    "test_rmse_2d": evaluation["rmse_2d"],
                    "test_rmse_coordinate": evaluation["rmse_coordinate"],
                }
            )
            prediction = _predict_target(data["target"][test], fit["K"])
            cv_expected[test] = prediction
            cv_score[test] = (
                data["mask"][test]
                & np.all(np.isfinite(prediction), axis=2)
                & np.all(np.isfinite(data["gaze"][test]), axis=2)
            )
            fold_for_row[test] = fold_index + 1
        fold_results.append(
            {"fold": fold_index + 1, "sigma_motor": sigma, "condition_fits": fits}
        )
        print(f"  fold {fold_index + 1}/{n_folds} finished; sigma={sigma:.3f}")

    full_rows = [condition["rows"] for condition in conditions]
    full_fits, full_sigma = _fit_rows(
        data, conditions, full_rows, k_bounds, sigma_bounds, maxiter
    )
    if np.any(fold_for_row < 1):
        raise RuntimeError("Some trials did not receive held-out predictions")

    residual = data["gaze"] - cv_expected
    sq = np.sum(residual * residual, axis=2)
    cv_rmse_2d = float(np.sqrt(np.mean(sq[cv_score])))
    cv_rmse_coordinate = float(np.sqrt(np.mean(sq[cv_score]) / 2.0))
    cv_nll_numerator = 0.0
    cv_nll_denominator = 0
    for result in fold_results:
        for fit in result["condition_fits"]:
            cv_nll_numerator += fit["test_nll_per_obs"] * fit["test_n_obs"]
            cv_nll_denominator += fit["test_n_obs"]
    model = {
        "schema": "one-target-sm-cv-v1",
        "data": data,
        "conditions": [
            {key: value for key, value in condition.items() if key != "rows"}
            for condition in conditions
        ],
        "condition_for_row": condition_for_row,
        "fold_for_row": fold_for_row,
        "fold_results": fold_results,
        "full_fits": full_fits,
        "full_sigma_motor": full_sigma,
        "cv_expected": cv_expected,
        "cv_score_mask": cv_score,
        "cv_metrics": {
            "n_obs": int(np.sum(cv_score)),
            "nll_per_obs": float(cv_nll_numerator / cv_nll_denominator),
            "rmse_2d": cv_rmse_2d,
            "rmse_coordinate": cv_rmse_coordinate,
        },
        "config": {
            "n_folds": n_folds,
            "seed": int(seed),
            "background_values": background_values,
            "convert_to_degrees": bool(convert_to_degrees),
            "k_bounds": tuple(k_bounds),
            "sigma_bounds": tuple(sigma_bounds),
            "maxiter": int(maxiter),
            "n_jobs": n_jobs,
        },
    }
    _ACTIVE_MODEL = model
    return model


def _model_or_active(model):
    model = _ACTIVE_MODEL if model is None else model
    if model is None:
        raise ValueError("No active model. Run fit_sm(...) first.")
    return model


def summarize_sm(model=None):
    """Print and return fold parameter summaries and held-out RMSE."""
    model = _model_or_active(model)
    rows = []
    for condition in model["conditions"]:
        fits = [
            next(
                item
                for item in result["condition_fits"]
                if item["condition_index"] == condition["index"]
            )
            for result in model["fold_results"]
        ]
        rows.append(
            {
                "condition": condition["index"],
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "nTrials": int(
                    np.sum(model["condition_for_row"] == condition["index"] - 1)
                ),
                "K_mean": float(np.mean([fit["K"] for fit in fits])),
                "K_sd": float(np.std([fit["K"] for fit in fits], ddof=1)),
                "testNLL_mean": float(
                    np.average(
                        [fit["test_nll_per_obs"] for fit in fits],
                        weights=[fit["test_n_obs"] for fit in fits],
                    )
                ),
                "testRMSE2d_mean": float(
                    np.average(
                        [fit["test_rmse_2d"] for fit in fits],
                        weights=[fit["test_n_obs"] for fit in fits],
                    )
                ),
            }
        )
    table = pd.DataFrame(rows)
    sigma = np.asarray(
        [result["sigma_motor"] for result in model["fold_results"]], dtype=float
    )
    print("One-target sensory-motor baseline")
    print("condition-specific K; one shared sigma_motor; no latent transitions")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"shared sigma_motor across folds: {sigma.mean():.4f} ± "
        f"{sigma.std(ddof=1):.4f} {model['data']['position_unit']}"
    )
    metrics = model["cv_metrics"]
    print(
        f"aggregate held-out RMSE: {metrics['rmse_2d']:.4f} "
        f"{model['data']['position_unit']} (2D), "
        f"{metrics['rmse_coordinate']:.4f} per coordinate; "
        f"n={metrics['n_obs']} steps"
    )
    return table


def plot_sm_params(model=None):
    """Plot fold estimates of K, shared sigma, and held-out RMSE."""
    model = _model_or_active(model)
    conditions = model["conditions"]
    n_conditions = len(conditions)
    k_by_condition = [[] for _ in conditions]
    rmse_by_condition = [[] for _ in conditions]
    sigma = []
    for result in model["fold_results"]:
        sigma.append(result["sigma_motor"])
        for fit in result["condition_fits"]:
            index = fit["condition_index"] - 1
            k_by_condition[index].append(fit["K"])
            rmse_by_condition[index].append(fit["test_rmse_2d"])

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    rng = np.random.default_rng(4)
    positions = np.arange(1, n_conditions + 1)
    labels = [
        f"bg={item['backgroundNoiseLvl']:g}\nvis={item['targetVisibility']:g}"
        for item in conditions
    ]
    for axis, values, title, ylabel in (
        (axes[0], k_by_condition, "Sensory-motor gain", "K"),
        (
            axes[2],
            rmse_by_condition,
            "Held-out prediction error",
            f"2D RMSE ({model['data']['position_unit']})",
        ),
    ):
        means = np.asarray([np.mean(item) for item in values])
        errors = np.asarray([np.std(item, ddof=1) for item in values])
        axis.errorbar(positions, means, yerr=errors, fmt="o", color="black", capsize=4)
        for position, item in zip(positions, values):
            jitter = rng.normal(0, 0.045, len(item))
            axis.scatter(position + jitter, item, color="#4c78a8", alpha=0.65, s=28)
        axis.set_xticks(positions, labels)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2, axis="y")

    sigma = np.asarray(sigma)
    axes[1].errorbar(
        [1], [sigma.mean()], yerr=[sigma.std(ddof=1)],
        fmt="o", color="black", capsize=4,
    )
    axes[1].scatter(
        1 + rng.normal(0, 0.045, len(sigma)), sigma,
        color="#f58518", alpha=0.7, s=30,
    )
    axes[1].set_xticks([1], ["shared"])
    axes[1].set_title("Residual/motor noise")
    axes[1].set_ylabel(f"sigma_motor ({model['data']['position_unit']})")
    axes[1].grid(alpha=0.2, axis="y")
    return figure, axes


def plot_sm_trial(trial_no, model=None):
    """Plot held-out x/y predictions for one original trial number."""
    model = _model_or_active(model)
    data = model["data"]
    matches = np.flatnonzero(data["trial_idx"] == int(trial_no))
    if not matches.size:
        available = data["trial_idx"].tolist()
        raise ValueError(f"Trial {trial_no} is not a retained one-target trial; available={available}")
    row = int(matches[0])
    time = data["t_rel"][row]
    target = data["target"][row]
    gaze = data["gaze"][row]
    expected = model["cv_expected"][row]
    mask = model["cv_score_mask"][row]
    condition_index = int(model["condition_for_row"][row]) + 1
    fold = int(model["fold_for_row"][row])
    fit = next(
        item
        for item in model["fold_results"][fold - 1]["condition_fits"]
        if item["condition_index"] == condition_index
    )
    condition = model["conditions"][condition_index - 1]

    figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    for coordinate, axis in enumerate(axes):
        axis.plot(time, target[:, coordinate], color="#f28e2b", lw=2, label="target")
        axis.plot(time, gaze[:, coordinate], color="#2ca02c", lw=1.2, alpha=0.8, label="gaze")
        axis.plot(time, expected[:, coordinate], color="#6f4e9c", lw=2, ls="--", label="held-out model")
        if np.any(mask):
            bad = np.isfinite(time) & ~mask
            axis.scatter(time[bad], gaze[bad, coordinate], color="0.75", s=5, alpha=0.4)
        axis.set_ylabel(f"{'xy'[coordinate]} ({data['position_unit']})")
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=3)
    axes[-1].set_xlabel("time from trial start (s)")
    figure.suptitle(
        f"One-target trial {trial_no}; held-out fold {fold}; "
        f"bg={condition['backgroundNoiseLvl']:g}, vis={condition['targetVisibility']:g}; "
        f"K={fit['K']:.3f}, sigma={fit['sigma_motor']:.3f}"
    )
    return figure, axes


def _target_motion_features(data):
    """Return speed, a robust speed scale, median dt, and process Q."""
    target = data["target"]
    available = data["target_available"]
    t_rel = data["t_rel"]
    speed = np.full(target.shape[:2], np.nan)
    increments = []
    positive_dt = []
    for trial in range(target.shape[0]):
        for time in range(1, target.shape[1]):
            dt = float(t_rel[trial, time] - t_rel[trial, time - 1])
            if not np.isfinite(dt) or dt <= 0:
                continue
            positive_dt.append(dt)
            if available[trial, time] and available[trial, time - 1]:
                delta = target[trial, time] - target[trial, time - 1]
                if np.all(np.isfinite(delta)):
                    speed[trial, time] = np.linalg.norm(delta) / dt
                    increments.append(float(np.sum(delta * delta) / 2.0))
    finite_speed = speed[np.isfinite(speed) & (speed > 0)]
    speed_scale = float(np.median(finite_speed)) if finite_speed.size else 1.0
    median_dt = float(np.median(positive_dt)) if positive_dt else 1.0
    process_q = float(np.median(increments)) if increments else 1e-6
    process_q = max(process_q, 1e-8)
    speed_normalized = np.nan_to_num(speed / speed_scale, nan=0.0, posinf=0.0)
    return speed, speed_normalized, speed_scale, median_dt, process_q


def _sensory_filter_python(
    target,
    target_available,
    t_rel,
    speed_normalized,
    sensory_sd_zero_speed,
    beta_velocity,
    process_q,
    median_dt,
    initial_sensory_sd,
):
    """Expected internal target estimate and its step-wise uncertainty."""
    target = np.asarray(target, dtype=float)
    available = np.asarray(target_available, dtype=bool)
    expected = np.full_like(target, np.nan)
    posterior_variance = np.full(target.shape[:2], np.nan)
    gain = np.full(target.shape[:2], np.nan)
    observation_variance = np.full(target.shape[:2], np.nan)
    base_variance = float(sensory_sd_zero_speed) ** 2
    initial_variance = float(initial_sensory_sd) ** 2

    for trial in range(target.shape[0]):
        indices = np.flatnonzero(
            available[trial] & np.all(np.isfinite(target[trial]), axis=1)
        )
        if not indices.size:
            continue
        start, stop = int(indices[0]), int(indices[-1]) + 1
        # The stationary pre-motion marker provides a precise initial location.
        previous_mean = target[trial, start].copy()
        previous_variance = initial_variance
        expected[trial, start] = previous_mean
        posterior_variance[trial, start] = previous_variance
        gain[trial, start] = 1.0
        observation_variance[trial, start] = base_variance

        for time in range(start + 1, stop):
            dt = float(t_rel[trial, time] - t_rel[trial, time - 1])
            dt_ratio = (
                dt / median_dt
                if np.isfinite(dt) and dt > 0 and median_dt > 0
                else 1.0
            )
            prior_variance = previous_variance + process_q * dt_ratio
            if available[trial, time] and np.all(np.isfinite(target[trial, time])):
                velocity_value = max(float(speed_normalized[trial, time]), 0.0)
                current_observation_variance = base_variance * np.exp(
                    np.clip(float(beta_velocity) * velocity_value, 0.0, 30.0)
                )
                current_gain = prior_variance / (
                    prior_variance + current_observation_variance
                )
                previous_mean = (
                    (1.0 - current_gain) * previous_mean
                    + current_gain * target[trial, time]
                )
                previous_variance = (1.0 - current_gain) * prior_variance
                observation_variance[trial, time] = current_observation_variance
                gain[trial, time] = current_gain
            else:
                # No visual target observation: retain the prediction and let
                # uncertainty grow. This is distinct from missing recorded gaze.
                previous_variance = prior_variance
                gain[trial, time] = 0.0
            expected[trial, time] = previous_mean
            posterior_variance[trial, time] = previous_variance
    return expected, posterior_variance, gain, observation_variance


def _sensory_filter_core(
    target,
    available,
    t_rel,
    speed_normalized,
    sensory_sd_zero_speed,
    beta_velocity,
    process_q,
    median_dt,
    initial_sensory_sd,
):
    """Loop-only implementation suitable for Numba compilation."""
    n_trials, n_time, _ = target.shape
    expected = np.full(target.shape, np.nan)
    posterior_variance = np.full((n_trials, n_time), np.nan)
    gain = np.full((n_trials, n_time), np.nan)
    observation_variance = np.full((n_trials, n_time), np.nan)
    base_variance = sensory_sd_zero_speed * sensory_sd_zero_speed
    initial_variance = initial_sensory_sd * initial_sensory_sd

    for trial in range(n_trials):
        start = -1
        stop = -1
        for time in range(n_time):
            valid = (
                available[trial, time]
                and np.isfinite(target[trial, time, 0])
                and np.isfinite(target[trial, time, 1])
            )
            if valid:
                if start < 0:
                    start = time
                stop = time + 1
        if start < 0:
            continue

        mean_x = target[trial, start, 0]
        mean_y = target[trial, start, 1]
        previous_variance = initial_variance
        expected[trial, start, 0] = mean_x
        expected[trial, start, 1] = mean_y
        posterior_variance[trial, start] = previous_variance
        gain[trial, start] = 1.0
        observation_variance[trial, start] = base_variance

        for time in range(start + 1, stop):
            dt = t_rel[trial, time] - t_rel[trial, time - 1]
            if np.isfinite(dt) and dt > 0.0 and median_dt > 0.0:
                dt_ratio = dt / median_dt
            else:
                dt_ratio = 1.0
            prior_variance = previous_variance + process_q * dt_ratio
            valid = (
                available[trial, time]
                and np.isfinite(target[trial, time, 0])
                and np.isfinite(target[trial, time, 1])
            )
            if valid:
                velocity_value = speed_normalized[trial, time]
                if velocity_value < 0.0:
                    velocity_value = 0.0
                exponent = beta_velocity * velocity_value
                if exponent < 0.0:
                    exponent = 0.0
                elif exponent > 30.0:
                    exponent = 30.0
                current_observation_variance = base_variance * np.exp(exponent)
                current_gain = prior_variance / (
                    prior_variance + current_observation_variance
                )
                mean_x = (
                    (1.0 - current_gain) * mean_x
                    + current_gain * target[trial, time, 0]
                )
                mean_y = (
                    (1.0 - current_gain) * mean_y
                    + current_gain * target[trial, time, 1]
                )
                previous_variance = (1.0 - current_gain) * prior_variance
                observation_variance[trial, time] = current_observation_variance
                gain[trial, time] = current_gain
            else:
                previous_variance = prior_variance
                gain[trial, time] = 0.0
            expected[trial, time, 0] = mean_x
            expected[trial, time, 1] = mean_y
            posterior_variance[trial, time] = previous_variance
    return expected, posterior_variance, gain, observation_variance


def _apply_sensory_latency_core(
    expected,
    posterior_variance,
    gain,
    observation_variance,
    t_rel,
    latency_seconds,
):
    """Interpolate internal estimates at t-latency onto the original grid."""
    n_trials, n_time, _ = expected.shape
    delayed_expected = np.full(expected.shape, np.nan)
    delayed_variance = np.full(posterior_variance.shape, np.nan)
    delayed_gain = np.full(gain.shape, np.nan)
    delayed_observation_variance = np.full(observation_variance.shape, np.nan)
    for trial in range(n_trials):
        start = -1
        stop = -1
        for time in range(n_time):
            if (
                np.isfinite(expected[trial, time, 0])
                and np.isfinite(expected[trial, time, 1])
                and np.isfinite(posterior_variance[trial, time])
            ):
                if start < 0:
                    start = time
                stop = time + 1
        if start < 0:
            continue

        left = start
        for time in range(start, stop):
            query_time = t_rel[trial, time] - latency_seconds
            if not np.isfinite(query_time):
                continue
            if query_time <= t_rel[trial, start]:
                left = start
                fraction = 0.0
            else:
                while (
                    left + 1 < stop
                    and np.isfinite(t_rel[trial, left + 1])
                    and t_rel[trial, left + 1] <= query_time
                ):
                    left += 1
                if left + 1 >= stop or not np.isfinite(t_rel[trial, left + 1]):
                    fraction = 0.0
                else:
                    interval = t_rel[trial, left + 1] - t_rel[trial, left]
                    if not np.isfinite(interval) or interval <= 0.0:
                        fraction = 0.0
                    else:
                        fraction = (query_time - t_rel[trial, left]) / interval
                        if fraction < 0.0:
                            fraction = 0.0
                        elif fraction > 1.0:
                            fraction = 1.0
            right = left + 1 if fraction > 0.0 and left + 1 < stop else left
            delayed_expected[trial, time, 0] = (
                (1.0 - fraction) * expected[trial, left, 0]
                + fraction * expected[trial, right, 0]
            )
            delayed_expected[trial, time, 1] = (
                (1.0 - fraction) * expected[trial, left, 1]
                + fraction * expected[trial, right, 1]
            )
            delayed_variance[trial, time] = (
                (1.0 - fraction) * posterior_variance[trial, left]
                + fraction * posterior_variance[trial, right]
            )
            delayed_gain[trial, time] = (
                (1.0 - fraction) * gain[trial, left]
                + fraction * gain[trial, right]
            )
            delayed_observation_variance[trial, time] = (
                (1.0 - fraction) * observation_variance[trial, left]
                + fraction * observation_variance[trial, right]
            )
    return (
        delayed_expected,
        delayed_variance,
        delayed_gain,
        delayed_observation_variance,
    )


def _sensory_objective_core(
    target,
    available,
    t_rel,
    speed_normalized,
    gaze,
    mask,
    row_condition,
    sensory_sd,
    beta_velocity,
    sigma_motor,
    process_q,
    median_dt,
    initial_sensory_sd,
):
    """Compute training NLL directly, without allocating prediction arrays."""
    n_trials, n_time, _ = target.shape
    initial_variance = initial_sensory_sd * initial_sensory_sd
    motor_variance = sigma_motor * sigma_motor
    total_nll = 0.0
    total_n = 0

    for trial in range(n_trials):
        condition = row_condition[trial]
        if condition < 0:
            continue
        base_variance = sensory_sd[condition] * sensory_sd[condition]
        start = -1
        stop = -1
        for time in range(n_time):
            valid = (
                available[trial, time]
                and np.isfinite(target[trial, time, 0])
                and np.isfinite(target[trial, time, 1])
            )
            if valid:
                if start < 0:
                    start = time
                stop = time + 1
        if start < 0:
            continue

        mean_x = target[trial, start, 0]
        mean_y = target[trial, start, 1]
        previous_variance = initial_variance
        if (
            mask[trial, start]
            and np.isfinite(gaze[trial, start, 0])
            and np.isfinite(gaze[trial, start, 1])
        ):
            variance = previous_variance + motor_variance
            dx = gaze[trial, start, 0] - mean_x
            dy = gaze[trial, start, 1] - mean_y
            total_nll += np.log(2.0 * np.pi * variance) + (
                dx * dx + dy * dy
            ) / (2.0 * variance)
            total_n += 1

        for time in range(start + 1, stop):
            dt = t_rel[trial, time] - t_rel[trial, time - 1]
            if np.isfinite(dt) and dt > 0.0 and median_dt > 0.0:
                dt_ratio = dt / median_dt
            else:
                dt_ratio = 1.0
            prior_variance = previous_variance + process_q * dt_ratio
            valid = (
                available[trial, time]
                and np.isfinite(target[trial, time, 0])
                and np.isfinite(target[trial, time, 1])
            )
            if valid:
                velocity_value = speed_normalized[trial, time]
                if velocity_value < 0.0:
                    velocity_value = 0.0
                exponent = beta_velocity * velocity_value
                if exponent < 0.0:
                    exponent = 0.0
                elif exponent > 30.0:
                    exponent = 30.0
                observation_variance = base_variance * np.exp(exponent)
                current_gain = prior_variance / (
                    prior_variance + observation_variance
                )
                mean_x = (
                    (1.0 - current_gain) * mean_x
                    + current_gain * target[trial, time, 0]
                )
                mean_y = (
                    (1.0 - current_gain) * mean_y
                    + current_gain * target[trial, time, 1]
                )
                previous_variance = (1.0 - current_gain) * prior_variance
            else:
                previous_variance = prior_variance

            if (
                mask[trial, time]
                and np.isfinite(gaze[trial, time, 0])
                and np.isfinite(gaze[trial, time, 1])
                and np.isfinite(mean_x)
                and np.isfinite(mean_y)
                and np.isfinite(previous_variance)
            ):
                variance = previous_variance + motor_variance
                dx = gaze[trial, time, 0] - mean_x
                dy = gaze[trial, time, 1] - mean_y
                total_nll += np.log(2.0 * np.pi * variance) + (
                    dx * dx + dy * dy
                ) / (2.0 * variance)
                total_n += 1
    return total_nll, total_n


def _sensory_objective_latency_core(
    target,
    available,
    t_rel,
    speed_normalized,
    gaze,
    mask,
    row_condition,
    sensory_sd,
    beta_velocity,
    sigma_motor,
    process_q,
    median_dt,
    initial_sensory_sd,
    latency_seconds,
):
    """Direct NLL for a continuously delayed internal sensory estimate."""
    n_trials, n_time, _ = target.shape
    initial_variance = initial_sensory_sd * initial_sensory_sd
    motor_variance = sigma_motor * sigma_motor
    total_nll = 0.0
    total_n = 0

    for trial in range(n_trials):
        condition = row_condition[trial]
        if condition < 0:
            continue
        base_variance = sensory_sd[condition] * sensory_sd[condition]
        start = -1
        stop = -1
        for time in range(n_time):
            valid = (
                available[trial, time]
                and np.isfinite(target[trial, time, 0])
                and np.isfinite(target[trial, time, 1])
            )
            if valid:
                if start < 0:
                    start = time
                stop = time + 1
        if start < 0:
            continue

        history_x = np.full(n_time, np.nan)
        history_y = np.full(n_time, np.nan)
        history_variance = np.full(n_time, np.nan)
        mean_x = target[trial, start, 0]
        mean_y = target[trial, start, 1]
        previous_variance = initial_variance
        history_x[start] = mean_x
        history_y[start] = mean_y
        history_variance[start] = previous_variance

        for time in range(start + 1, stop):
            dt = t_rel[trial, time] - t_rel[trial, time - 1]
            if np.isfinite(dt) and dt > 0.0 and median_dt > 0.0:
                dt_ratio = dt / median_dt
            else:
                dt_ratio = 1.0
            prior_variance = previous_variance + process_q * dt_ratio
            valid = (
                available[trial, time]
                and np.isfinite(target[trial, time, 0])
                and np.isfinite(target[trial, time, 1])
            )
            if valid:
                velocity_value = speed_normalized[trial, time]
                if velocity_value < 0.0:
                    velocity_value = 0.0
                exponent = beta_velocity * velocity_value
                if exponent < 0.0:
                    exponent = 0.0
                elif exponent > 30.0:
                    exponent = 30.0
                observation_variance = base_variance * np.exp(exponent)
                current_gain = prior_variance / (
                    prior_variance + observation_variance
                )
                mean_x = (
                    (1.0 - current_gain) * mean_x
                    + current_gain * target[trial, time, 0]
                )
                mean_y = (
                    (1.0 - current_gain) * mean_y
                    + current_gain * target[trial, time, 1]
                )
                previous_variance = (1.0 - current_gain) * prior_variance
            else:
                previous_variance = prior_variance
            history_x[time] = mean_x
            history_y[time] = mean_y
            history_variance[time] = previous_variance

        left = start
        for time in range(start, stop):
            if (
                not mask[trial, time]
                or not np.isfinite(gaze[trial, time, 0])
                or not np.isfinite(gaze[trial, time, 1])
            ):
                continue
            query_time = t_rel[trial, time] - latency_seconds
            if not np.isfinite(query_time):
                continue
            if query_time <= t_rel[trial, start]:
                left = start
                fraction = 0.0
            else:
                while (
                    left + 1 < stop
                    and np.isfinite(t_rel[trial, left + 1])
                    and t_rel[trial, left + 1] <= query_time
                ):
                    left += 1
                if left + 1 >= stop or not np.isfinite(t_rel[trial, left + 1]):
                    fraction = 0.0
                else:
                    interval = t_rel[trial, left + 1] - t_rel[trial, left]
                    if not np.isfinite(interval) or interval <= 0.0:
                        fraction = 0.0
                    else:
                        fraction = (query_time - t_rel[trial, left]) / interval
                        if fraction < 0.0:
                            fraction = 0.0
                        elif fraction > 1.0:
                            fraction = 1.0
            right = left + 1 if fraction > 0.0 and left + 1 < stop else left
            delayed_x = (
                (1.0 - fraction) * history_x[left]
                + fraction * history_x[right]
            )
            delayed_y = (
                (1.0 - fraction) * history_y[left]
                + fraction * history_y[right]
            )
            delayed_variance = (
                (1.0 - fraction) * history_variance[left]
                + fraction * history_variance[right]
            )
            if (
                not np.isfinite(delayed_x)
                or not np.isfinite(delayed_y)
                or not np.isfinite(delayed_variance)
            ):
                continue
            variance = delayed_variance + motor_variance
            dx = gaze[trial, time, 0] - delayed_x
            dy = gaze[trial, time, 1] - delayed_y
            total_nll += np.log(2.0 * np.pi * variance) + (
                dx * dx + dy * dy
            ) / (2.0 * variance)
            total_n += 1
    return total_nll, total_n


if _NUMBA_AVAILABLE:
    _sensory_filter_accelerated = njit(cache=True)(_sensory_filter_core)
    _apply_sensory_latency_accelerated = njit(cache=True)(
        _apply_sensory_latency_core
    )
    _sensory_objective_accelerated = njit(cache=True)(_sensory_objective_core)
    _sensory_objective_latency_accelerated = njit(cache=True)(
        _sensory_objective_latency_core
    )
else:
    _sensory_filter_accelerated = _sensory_filter_core
    _apply_sensory_latency_accelerated = _apply_sensory_latency_core
    _sensory_objective_accelerated = _sensory_objective_core
    _sensory_objective_latency_accelerated = _sensory_objective_latency_core


def _sensory_filter(
    target,
    target_available,
    t_rel,
    speed_normalized,
    sensory_sd_zero_speed,
    beta_velocity,
    process_q,
    median_dt,
    initial_sensory_sd,
):
    """Run the compiled filter when Numba is available."""
    return _sensory_filter_accelerated(
        np.asarray(target, dtype=np.float64),
        np.asarray(target_available, dtype=np.bool_),
        np.asarray(t_rel, dtype=np.float64),
        np.asarray(speed_normalized, dtype=np.float64),
        float(sensory_sd_zero_speed),
        float(beta_velocity),
        float(process_q),
        float(median_dt),
        float(initial_sensory_sd),
    )


def _apply_sensory_latency(filter_output, t_rel, latency_seconds):
    if float(latency_seconds) <= 0.0:
        return filter_output
    return _apply_sensory_latency_accelerated(
        np.asarray(filter_output[0], dtype=np.float64),
        np.asarray(filter_output[1], dtype=np.float64),
        np.asarray(filter_output[2], dtype=np.float64),
        np.asarray(filter_output[3], dtype=np.float64),
        np.asarray(t_rel, dtype=np.float64),
        float(latency_seconds),
    )


def _sensory_objective(data, row_condition, sensory_sd, beta_velocity,
                       sigma_motor, process_q, speed_normalized, median_dt,
                       initial_sensory_sd, latency_seconds=0.0):
    arguments = (
        np.asarray(data["target"], dtype=np.float64),
        np.asarray(data["target_available"], dtype=np.bool_),
        np.asarray(data["t_rel"], dtype=np.float64),
        np.asarray(speed_normalized, dtype=np.float64),
        np.asarray(data["gaze"], dtype=np.float64),
        np.asarray(data["mask"], dtype=np.bool_),
        np.asarray(row_condition, dtype=np.int64),
        np.asarray(sensory_sd, dtype=np.float64),
        float(beta_velocity),
        float(sigma_motor),
        float(process_q),
        float(median_dt),
        float(initial_sensory_sd),
    )
    if float(latency_seconds) <= 0.0:
        return _sensory_objective_accelerated(*arguments)
    return _sensory_objective_latency_accelerated(
        *arguments, float(latency_seconds)
    )


_SENSORY_BACKEND_WARMED = False


def _warmup_sensory_backend():
    """Compile kernels once before joblib launches fold workers."""
    global _SENSORY_BACKEND_WARMED
    if _SENSORY_BACKEND_WARMED or not _NUMBA_AVAILABLE:
        return
    target = np.zeros((1, 2, 2), dtype=np.float64)
    available = np.ones((1, 2), dtype=np.bool_)
    t_rel = np.array([[0.0, 0.01]], dtype=np.float64)
    speed = np.zeros((1, 2), dtype=np.float64)
    gaze = np.zeros((1, 2, 2), dtype=np.float64)
    mask = np.ones((1, 2), dtype=np.bool_)
    _sensory_filter_accelerated(
        target, available, t_rel, speed, 1.0, 0.0, 0.01, 0.01, 1e-3
    )
    _sensory_objective_accelerated(
        target, available, t_rel, speed, gaze, mask,
        np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.float64),
        0.0, 1.0, 0.01, 0.01, 1e-3,
    )
    _apply_sensory_latency_accelerated(
        target, np.zeros((1, 2)), np.ones((1, 2)), np.ones((1, 2)),
        t_rel, 0.01,
    )
    _sensory_objective_latency_accelerated(
        target, available, t_rel, speed, gaze, mask,
        np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.float64),
        0.0, 1.0, 0.01, 0.01, 1e-3, 0.01,
    )
    _SENSORY_BACKEND_WARMED = True


def _sensory_stats(
    data,
    rows,
    sensory_sd_zero_speed,
    beta_velocity,
    sigma_motor,
    process_q,
    speed_normalized,
    median_dt,
    initial_sensory_sd,
    latency_seconds=0.0,
):
    rows = np.asarray(rows, dtype=int)
    filter_output = _sensory_filter(
        data["target"][rows],
        data["target_available"][rows],
        data["t_rel"][rows],
        speed_normalized[rows],
        sensory_sd_zero_speed,
        beta_velocity,
        process_q,
        median_dt,
        initial_sensory_sd,
    )
    expected, sensory_variance, gain, observation_variance = (
        _apply_sensory_latency(
            filter_output, data["t_rel"][rows], latency_seconds
        )
    )
    score = (
        data["mask"][rows]
        & np.all(np.isfinite(expected), axis=2)
        & np.isfinite(sensory_variance)
        & np.all(np.isfinite(data["gaze"][rows]), axis=2)
    )
    residual = data["gaze"][rows] - expected
    squared_distance = np.sum(residual * residual, axis=2)
    total_variance = sensory_variance + float(sigma_motor) ** 2
    n_obs = int(np.sum(score))
    if n_obs:
        nll_values = (
            np.log(2.0 * np.pi * total_variance[score])
            + squared_distance[score] / (2.0 * total_variance[score])
        )
        nll_sum = float(np.sum(nll_values))
        sse = float(np.sum(squared_distance[score]))
        calibration = float(
            np.mean(squared_distance[score] / total_variance[score])
        )
    else:
        nll_sum = np.inf
        sse = np.inf
        calibration = np.nan
    return {
        "expected": expected,
        "sensory_variance": sensory_variance,
        "gain": gain,
        "observation_variance": observation_variance,
        "total_variance": total_variance,
        "score": score,
        "residual": residual,
        "squared_distance": squared_distance,
        "n_obs": n_obs,
        "nll_sum": nll_sum,
        "nll_per_obs": nll_sum / n_obs if n_obs else np.inf,
        "sse": sse,
        "rmse_2d": np.sqrt(sse / n_obs) if n_obs else np.nan,
        "rmse_coordinate": np.sqrt(sse / (2 * n_obs)) if n_obs else np.nan,
        "calibration_mean_chi2": calibration,
    }


def _fit_sensory_rows(
    data,
    conditions,
    rows_by_condition,
    process_q,
    speed_normalized,
    median_dt,
    initial_sensory_sd,
    sensory_sd_bounds,
    beta_velocity_bounds,
    sigma_bounds,
    maxiter,
    fit_latency=False,
    latency_bounds_seconds=(0.06, 0.2),
    initial_latency_seconds=0.1,
):
    n_conditions = len(conditions)
    row_condition = np.full(len(data["target"]), -1, dtype=np.int64)
    for index, rows in enumerate(rows_by_condition):
        row_condition[np.asarray(rows, dtype=int)] = index

    def unpack(theta):
        sensory_sd = np.exp(theta[:n_conditions])
        beta_velocity = float(theta[n_conditions])
        sigma_motor = float(np.exp(theta[n_conditions + 1]))
        latency_seconds = (
            float(theta[n_conditions + 2]) if fit_latency else 0.0
        )
        return sensory_sd, beta_velocity, sigma_motor, latency_seconds

    def objective(theta):
        sensory_sd, beta_velocity, sigma_motor, latency_seconds = unpack(theta)
        total_nll, total_n = _sensory_objective(
            data,
            row_condition,
            sensory_sd,
            beta_velocity,
            sigma_motor,
            process_q,
            speed_normalized,
            median_dt,
            initial_sensory_sd,
            latency_seconds,
        )
        return total_nll / total_n if total_n else np.inf

    initial_sensory = np.sqrt(
        float(sensory_sd_bounds[0]) * float(sensory_sd_bounds[1])
    )
    initial_sigma = min(max(1.0, sigma_bounds[0]), sigma_bounds[1])
    x0 = np.r_[
        np.full(n_conditions, np.log(initial_sensory)),
        0.15,
        np.log(initial_sigma),
    ]
    bounds = (
        [tuple(np.log(sensory_sd_bounds))] * n_conditions
        + [tuple(beta_velocity_bounds), tuple(np.log(sigma_bounds))]
    )
    if fit_latency:
        x0 = np.r_[x0, float(initial_latency_seconds)]
        bounds = bounds + [tuple(latency_bounds_seconds)]
    started = perf_counter()
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-9},
    )
    result.elapsed_seconds = float(perf_counter() - started)
    sensory_sd, beta_velocity, sigma_motor, latency_seconds = unpack(result.x)
    fits = []
    for index, (condition, rows) in enumerate(zip(conditions, rows_by_condition)):
        stats = _sensory_stats(
            data,
            rows,
            sensory_sd[index],
            beta_velocity,
            sigma_motor,
            process_q,
            speed_normalized,
            median_dt,
            initial_sensory_sd,
            latency_seconds,
        )
        fits.append(
            {
                "condition_index": condition["index"],
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "sensory_sd_zero_speed": float(sensory_sd[index]),
                "beta_velocity": beta_velocity,
                "sigma_motor": sigma_motor,
                "sensorimotor_latency_ms": 1000.0 * latency_seconds,
                "sensory_latency_ms": 1000.0 * latency_seconds,
                "mean_sensory_gain": float(np.nanmean(stats["gain"][stats["score"]])),
                "train_nll_per_obs": stats["nll_per_obs"],
                "train_n_obs": stats["n_obs"],
                "train_rows": np.asarray(rows, dtype=int),
                "optimizer_success": bool(result.success),
                "optimizer_message": str(result.message),
                "optimizer_nfev": int(result.nfev),
                "optimizer_elapsed_seconds": result.elapsed_seconds,
            }
        )
    return fits, beta_velocity, sigma_motor, latency_seconds, result


def _fit_sensory_fold(
    fold_index,
    data,
    conditions,
    folds,
    process_q,
    speed_normalized,
    median_dt,
    initial_sensory_sd,
    sensory_sd_bounds,
    beta_velocity_bounds,
    sigma_bounds,
    maxiter,
    fit_latency=False,
    latency_bounds_seconds=(0.06, 0.2),
    initial_latency_seconds=0.1,
):
    """Fit one CV fold without mutating shared prediction arrays."""
    train_rows = []
    test_rows = []
    for condition, condition_folds in zip(conditions, folds):
        test = condition_folds[fold_index]
        train = np.setdiff1d(condition["rows"], test)
        train_rows.append(train)
        test_rows.append(test)
    fits, beta_velocity, sigma_motor, latency_seconds, optimizer = (
        _fit_sensory_rows(
        data,
        conditions,
        train_rows,
        process_q,
        speed_normalized,
        median_dt,
        initial_sensory_sd,
        sensory_sd_bounds,
        beta_velocity_bounds,
        sigma_bounds,
        maxiter,
        fit_latency,
        latency_bounds_seconds,
        initial_latency_seconds,
        )
    )
    return {
        "fold_index": int(fold_index),
        "fits": fits,
        "test_rows": test_rows,
        "beta_velocity": beta_velocity,
        "sigma_motor": sigma_motor,
        "sensorimotor_latency_seconds": latency_seconds,
        "sensory_latency_seconds": latency_seconds,
        "optimizer": optimizer,
    }


def fit_sm_sensory(
    data_file,
    *,
    n_folds=5,
    seed=20260731,
    background_values=None,
    convert_to_degrees=True,
    process_q=None,
    initial_sensory_sd=1e-3,
    sensory_sd_bounds=(1e-3, 30.0),
    beta_velocity_bounds=(0.0, 3.0),
    sigma_bounds=(1e-3, 15.0),
    maxiter=120,
    n_jobs=1,
    fit_latency=False,
    latency_bounds_ms=(60.0, 200.0),
    initial_latency_ms=130.0,
):
    """Fit condition/step-dependent sensory uncertainty by trial CV.

    The initial target marker is treated as a precise observation. Thereafter,
    visual observation variance is condition-specific at zero speed and grows
    exponentially with normalized step velocity. Missing target observations
    skip the update and increase posterior uncertainty. Motor sigma is shared.
    Independent CV-fold fits run in parallel when n_jobs != 1; use n_jobs=-1
    to use all available CPU cores. The final all-trial fit runs afterward.
    With fit_latency=True, one continuous sensory delay is shared across all
    conditions and fitted within latency_bounds_ms.
    """
    global _ACTIVE_SENSORY_MODEL
    fit_started = perf_counter()
    data = load_sm_data(
        data_file,
        background_values=background_values,
        convert_to_degrees=convert_to_degrees,
    )
    conditions, condition_for_row = _make_conditions(data)
    speed, speed_normalized, speed_scale, median_dt, estimated_q = (
        _target_motion_features(data)
    )
    process_q = estimated_q if process_q is None else float(process_q)
    if not np.isfinite(process_q) or process_q <= 0:
        raise ValueError("process_q must be positive")
    n_folds = int(n_folds)
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs must be nonzero (use -1 for all CPU cores)")
    fit_latency = bool(fit_latency)
    latency_bounds_ms = tuple(float(value) for value in latency_bounds_ms)
    if (
        len(latency_bounds_ms) != 2
        or latency_bounds_ms[0] < 0.0
        or latency_bounds_ms[1] <= latency_bounds_ms[0]
    ):
        raise ValueError("latency_bounds_ms must be an increasing nonnegative pair")
    initial_latency_ms = float(np.clip(initial_latency_ms, *latency_bounds_ms))
    latency_bounds_seconds = tuple(value / 1000.0 for value in latency_bounds_ms)
    initial_latency_seconds = initial_latency_ms / 1000.0
    counts = {condition["label"]: len(condition["rows"]) for condition in conditions}
    if n_folds < 2 or any(count < n_folds for count in counts.values()):
        raise ValueError(
            f"Every condition needs at least n_folds >= 2 trials; counts={counts}"
        )

    rng = np.random.default_rng(seed)
    folds = [
        [np.asarray(part, dtype=int) for part in np.array_split(
            rng.permutation(condition["rows"]), n_folds
        )]
        for condition in conditions
    ]
    fold_for_row = np.full(len(data["trial_idx"]), -1, dtype=int)
    cv_expected = np.full_like(data["target"], np.nan)
    cv_sensory_variance = np.full(data["mask"].shape, np.nan)
    cv_total_variance = np.full(data["mask"].shape, np.nan)
    cv_gain = np.full(data["mask"].shape, np.nan)
    cv_observation_variance = np.full(data["mask"].shape, np.nan)
    cv_score = np.zeros(data["mask"].shape, dtype=bool)
    fold_results = []
    _warmup_sensory_backend()
    backend_name = "numba" if _NUMBA_AVAILABLE else "python"
    print(
        f"Fitting step-wise sensory model: {len(conditions)} condition(s) × "
        f"{n_folds} folds; n_jobs={n_jobs}; backend={backend_name}"
    )
    fold_args = (
        data,
        conditions,
        folds,
        process_q,
        speed_normalized,
        median_dt,
        initial_sensory_sd,
        sensory_sd_bounds,
        beta_velocity_bounds,
        sigma_bounds,
        maxiter,
        fit_latency,
        latency_bounds_seconds,
        initial_latency_seconds,
    )
    if n_jobs == 1:
        fitted_folds = [
            _fit_sensory_fold(fold_index, *fold_args)
            for fold_index in range(n_folds)
        ]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError(
                "Parallel fold fitting requires joblib; install it with "
                "`python -m pip install joblib`."
            ) from exc
        fitted_folds = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(_fit_sensory_fold)(fold_index, *fold_args)
            for fold_index in range(n_folds)
        )

    # Assemble in fold order in the parent process. This avoids concurrent
    # array writes and makes serial and parallel output directly comparable.
    for fitted_fold in sorted(fitted_folds, key=lambda item: item["fold_index"]):
        fold_index = fitted_fold["fold_index"]
        fits = fitted_fold["fits"]
        test_rows = fitted_fold["test_rows"]
        beta_velocity = fitted_fold["beta_velocity"]
        sigma_motor = fitted_fold["sigma_motor"]
        latency_seconds = fitted_fold["sensorimotor_latency_seconds"]
        optimizer = fitted_fold["optimizer"]
        for fit, test in zip(fits, test_rows):
            stats = _sensory_stats(
                data,
                test,
                fit["sensory_sd_zero_speed"],
                beta_velocity,
                sigma_motor,
                process_q,
                speed_normalized,
                median_dt,
                initial_sensory_sd,
                latency_seconds,
            )
            fit.update(
                {
                    "test_rows": np.asarray(test, dtype=int),
                    "test_nll_per_obs": stats["nll_per_obs"],
                    "test_n_obs": stats["n_obs"],
                    "test_rmse_2d": stats["rmse_2d"],
                    "test_calibration_mean_chi2": stats[
                        "calibration_mean_chi2"
                    ],
                    "test_mean_sensory_gain": float(
                        np.nanmean(stats["gain"][stats["score"]])
                    ),
                }
            )
            cv_expected[test] = stats["expected"]
            cv_sensory_variance[test] = stats["sensory_variance"]
            cv_total_variance[test] = stats["total_variance"]
            cv_gain[test] = stats["gain"]
            cv_observation_variance[test] = stats["observation_variance"]
            cv_score[test] = stats["score"]
            fold_for_row[test] = fold_index + 1
        fold_results.append(
            {
                "fold": fold_index + 1,
                "beta_velocity": beta_velocity,
                "sigma_motor": sigma_motor,
                "sensorimotor_latency_ms": 1000.0 * latency_seconds,
                "sensory_latency_ms": 1000.0 * latency_seconds,
                "condition_fits": fits,
                "optimizer_success": bool(optimizer.success),
                "optimizer_message": str(optimizer.message),
                "optimizer_nfev": int(optimizer.nfev),
                "optimizer_elapsed_seconds": float(optimizer.elapsed_seconds),
            }
        )
        status = (
            f"  fold {fold_index + 1}/{n_folds} finished; "
            f"beta_velocity={beta_velocity:.3f}, sigma={sigma_motor:.3f}"
        )
        if fit_latency:
            status += f", latency={1000.0 * latency_seconds:.1f} ms"
        status += f"; {optimizer.nfev} evals in {optimizer.elapsed_seconds:.1f}s"
        print(status)

    (
        full_fits,
        full_beta_velocity,
        full_sigma,
        full_latency_seconds,
        full_optimizer,
    ) = _fit_sensory_rows(
        data,
        conditions,
        [condition["rows"] for condition in conditions],
        process_q,
        speed_normalized,
        median_dt,
        initial_sensory_sd,
        sensory_sd_bounds,
        beta_velocity_bounds,
        sigma_bounds,
        maxiter,
        fit_latency,
        latency_bounds_seconds,
        initial_latency_seconds,
    )
    residual = data["gaze"] - cv_expected
    squared_distance = np.sum(residual * residual, axis=2)
    n_obs = int(np.sum(cv_score))
    cv_nll = float(
        np.mean(
            np.log(2.0 * np.pi * cv_total_variance[cv_score])
            + squared_distance[cv_score] / (2.0 * cv_total_variance[cv_score])
        )
    )
    model = {
        "schema": (
            "one-target-sm-sensorimotor-latency-cv-v1"
            if fit_latency else "one-target-sm-sensory-cv-v1"
        ),
        "data": data,
        "conditions": [
            {key: value for key, value in condition.items() if key != "rows"}
            for condition in conditions
        ],
        "condition_for_row": condition_for_row,
        "fold_for_row": fold_for_row,
        "fold_results": fold_results,
        "full_fits": full_fits,
        "full_beta_velocity": full_beta_velocity,
        "full_sigma_motor": full_sigma,
        "full_sensorimotor_latency_ms": 1000.0 * full_latency_seconds,
        "full_sensory_latency_ms": 1000.0 * full_latency_seconds,
        "cv_expected": cv_expected,
        "cv_sensory_variance": cv_sensory_variance,
        "cv_total_variance": cv_total_variance,
        "cv_gain": cv_gain,
        "cv_observation_variance": cv_observation_variance,
        "cv_score_mask": cv_score,
        "speed": speed,
        "speed_normalized": speed_normalized,
        "motion": {
            "speed_scale": speed_scale,
            "median_dt": median_dt,
            "process_q": process_q,
            "estimated_process_q": estimated_q,
        },
        "cv_metrics": {
            "n_obs": n_obs,
            "nll_per_obs": cv_nll,
            "rmse_2d": float(np.sqrt(np.mean(squared_distance[cv_score]))),
            "rmse_coordinate": float(
                np.sqrt(np.mean(squared_distance[cv_score]) / 2.0)
            ),
            "calibration_mean_chi2": float(
                np.mean(squared_distance[cv_score] / cv_total_variance[cv_score])
            ),
        },
        "config": {
            "n_folds": n_folds,
            "seed": int(seed),
            "background_values": background_values,
            "convert_to_degrees": bool(convert_to_degrees),
            "initial_sensory_sd": float(initial_sensory_sd),
            "sensory_sd_bounds": tuple(sensory_sd_bounds),
            "beta_velocity_bounds": tuple(beta_velocity_bounds),
            "sigma_bounds": tuple(sigma_bounds),
            "maxiter": int(maxiter),
            "n_jobs": n_jobs,
            "backend": backend_name,
            "fit_latency": fit_latency,
            "fit_sensorimotor_latency": fit_latency,
            "latency_bounds_ms": latency_bounds_ms,
            "sensorimotor_latency_bounds_ms": latency_bounds_ms,
            "initial_latency_ms": initial_latency_ms,
            "initial_sensorimotor_latency_ms": initial_latency_ms,
        },
        "fit_diagnostics": {
            "backend": backend_name,
            "numba_available": bool(_NUMBA_AVAILABLE),
            "fold_optimizer_nfev": [
                int(result["optimizer_nfev"]) for result in fold_results
            ],
            "fold_optimizer_seconds": [
                float(result["optimizer_elapsed_seconds"])
                for result in fold_results
            ],
            "full_optimizer_nfev": int(full_optimizer.nfev),
            "full_optimizer_seconds": float(full_optimizer.elapsed_seconds),
            "total_fit_seconds": float(perf_counter() - fit_started),
        },
        "optimizer_success": bool(full_optimizer.success),
    }
    print(
        f"  full-data fit finished; {full_optimizer.nfev} evals in "
        f"{full_optimizer.elapsed_seconds:.1f}s; total "
        f"{model['fit_diagnostics']['total_fit_seconds']:.1f}s"
    )
    _ACTIVE_SENSORY_MODEL = model
    return model


def fit_sm_sensorimotor_latency(data_file, **kwargs):
    """Fit the sensory model with one shared continuous sensorimotor delay."""
    kwargs = dict(kwargs)
    if "sensorimotor_latency_bounds_ms" in kwargs:
        kwargs["latency_bounds_ms"] = kwargs.pop(
            "sensorimotor_latency_bounds_ms"
        )
    if "initial_sensorimotor_latency_ms" in kwargs:
        kwargs["initial_latency_ms"] = kwargs.pop(
            "initial_sensorimotor_latency_ms"
        )
    kwargs["fit_latency"] = True
    return fit_sm_sensory(data_file, **kwargs)


def fit_sm_sensory_latency(data_file, **kwargs):
    """Compatibility alias for fit_sm_sensorimotor_latency."""
    return fit_sm_sensorimotor_latency(data_file, **kwargs)


def _fold_sensorimotor_latency_ms(result):
    return float(
        result.get(
            "sensorimotor_latency_ms", result.get("sensory_latency_ms", 0.0)
        )
    )


def _full_sensorimotor_latency_ms(model):
    return float(
        model.get(
            "full_sensorimotor_latency_ms",
            model.get("full_sensory_latency_ms", 0.0),
        )
    )


def _sensory_model_or_active(model):
    model = _ACTIVE_SENSORY_MODEL if model is None else model
    if model is None:
        raise ValueError("No active sensory model. Run fit_sm_sensory(...) first.")
    return model


def summarize_sm_sensory(model=None, baseline=None):
    """Print fold summaries for the step-wise sensory-uncertainty model."""
    model = _sensory_model_or_active(model)
    rows = []
    for condition in model["conditions"]:
        fits = [
            next(
                item
                for item in result["condition_fits"]
                if item["condition_index"] == condition["index"]
            )
            for result in model["fold_results"]
        ]
        rows.append(
            {
                "condition": condition["index"],
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "sensorySD0_mean": np.mean(
                    [fit["sensory_sd_zero_speed"] for fit in fits]
                ),
                "sensorySD0_sd": np.std(
                    [fit["sensory_sd_zero_speed"] for fit in fits], ddof=1
                ),
                "Kstep_mean": np.mean(
                    [fit["test_mean_sensory_gain"] for fit in fits]
                ),
                "testNLL_mean": np.average(
                    [fit["test_nll_per_obs"] for fit in fits],
                    weights=[fit["test_n_obs"] for fit in fits],
                ),
            }
        )
    table = pd.DataFrame(rows)
    beta = np.asarray(
        [result["beta_velocity"] for result in model["fold_results"]]
    )
    sigma = np.asarray(
        [result["sigma_motor"] for result in model["fold_results"]]
    )
    latency = np.asarray(
        [_fold_sensorimotor_latency_ms(result) for result in model["fold_results"]]
    )
    print("Step-wise sensory-uncertainty model")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"beta_velocity: {beta.mean():.4f} ± {beta.std(ddof=1):.4f}; "
        f"one unit = median positive speed "
        f"({model['motion']['speed_scale']:.3f} {model['data']['position_unit']}/s)"
    )
    print(
        f"shared sigma_motor: {sigma.mean():.4f} ± {sigma.std(ddof=1):.4f} "
        f"{model['data']['position_unit']}"
    )
    if model.get("config", {}).get("fit_latency", False):
        print(
            f"shared sensorimotor latency: {latency.mean():.1f} +/- "
            f"{latency.std(ddof=1):.1f} ms"
        )
        lower, upper = model["config"]["latency_bounds_ms"]
        span = upper - lower
        near_boundary = np.any(
            (latency <= lower + 0.01 * span)
            | (latency >= upper - 0.01 * span)
        )
        if near_boundary or np.ptp(latency) > 0.5 * span:
            print(
                "CAUTION: fold latency estimates are dispersed or touch a bound; "
                "treat latency as weakly identified and prioritize held-out NLL."
            )
    metrics = model["cv_metrics"]
    print(
        f"held-out NLL/step={metrics['nll_per_obs']:.4f}; "
        f"2D RMSE={metrics['rmse_2d']:.4f}; "
        f"mean normalized squared residual={metrics['calibration_mean_chi2']:.3f} "
        "(ideal Gaussian value: 2)"
    )
    if baseline is not None:
        improvement = baseline["cv_metrics"]["nll_per_obs"] - metrics["nll_per_obs"]
        if "fit_latency" not in baseline.get("config", {}):
            baseline_label = "fixed-K baseline"
        elif not baseline["config"]["fit_latency"]:
            baseline_label = "zero-latency sensory model"
        else:
            baseline_label = "comparison model"
        print(
            f"held-out NLL improvement over {baseline_label}: "
            f"{improvement:+.5f} per step (positive favors current model)"
        )
    return table


def plot_sm_sensory_params(model=None):
    """Plot fold sensory SD, velocity effect, and shared motor sigma."""
    model = _sensory_model_or_active(model)
    conditions = model["conditions"]
    sensory = [[] for _ in conditions]
    beta = []
    sigma = []
    latency = []
    for result in model["fold_results"]:
        beta.append(result["beta_velocity"])
        sigma.append(result["sigma_motor"])
        latency.append(_fold_sensorimotor_latency_ms(result))
        for fit in result["condition_fits"]:
            sensory[fit["condition_index"] - 1].append(
                fit["sensory_sd_zero_speed"]
            )
    show_latency = model.get("config", {}).get("fit_latency", False)
    n_panels = 4 if show_latency else 3
    figure, axes = plt.subplots(
        1, n_panels, figsize=(3.7 * n_panels, 3.6), constrained_layout=True
    )
    rng = np.random.default_rng(12)
    positions = np.arange(1, len(conditions) + 1)
    labels = [
        f"bg={item['backgroundNoiseLvl']:g}\nvis={item['targetVisibility']:g}"
        for item in conditions
    ]
    means = np.asarray([np.mean(item) for item in sensory])
    errors = np.asarray([np.std(item, ddof=1) for item in sensory])
    axes[0].errorbar(positions, means, yerr=errors, fmt="o", color="black", capsize=4)
    for position, item in zip(positions, sensory):
        axes[0].scatter(
            position + rng.normal(0, 0.04, len(item)), item,
            color="#4c78a8", alpha=0.7,
        )
    axes[0].set_xticks(positions, labels)
    axes[0].set_title("Zero-speed sensory uncertainty")
    axes[0].set_ylabel(f"sensory SD ({model['data']['position_unit']})")

    shared_panels = [
        (axes[1], beta, "Velocity dependence", "beta_velocity", "#54a24b"),
        (
            axes[2], sigma, "Shared motor noise",
            f"sigma_motor ({model['data']['position_unit']})", "#f58518",
        ),
    ]
    if show_latency:
        shared_panels.append(
            (
                axes[3], latency, "Shared sensorimotor latency",
                "latency (ms)", "#b279a2",
            )
        )
    for axis, values, title, ylabel, color in shared_panels:
        values = np.asarray(values)
        axis.errorbar(
            [1], [values.mean()], yerr=[values.std(ddof=1)],
            fmt="o", color="black", capsize=4,
        )
        axis.scatter(
            1 + rng.normal(0, 0.04, len(values)), values,
            color=color, alpha=0.7,
        )
        axis.set_xticks([1], ["shared"])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
    for axis in axes:
        axis.grid(alpha=0.2, axis="y")
    return figure, axes


def plot_sm_sensory_trial(trial_no, model=None):
    """Plot held-out gaze prediction and step-wise sensory uncertainty."""
    model = _sensory_model_or_active(model)
    data = model["data"]
    matches = np.flatnonzero(data["trial_idx"] == int(trial_no))
    if not matches.size:
        raise ValueError(
            f"Trial {trial_no} is not retained; available={data['trial_idx'].tolist()}"
        )
    row = int(matches[0])
    time = data["t_rel"][row]
    target = data["target"][row]
    gaze = data["gaze"][row]
    expected = model["cv_expected"][row]
    sensory_sd = np.sqrt(model["cv_sensory_variance"][row])
    predictive_sd = np.sqrt(model["cv_total_variance"][row])
    observation_sd = np.sqrt(model["cv_observation_variance"][row])
    gain = model["cv_gain"][row]
    speed = model["speed"][row]
    fold = int(model["fold_for_row"][row])
    condition_index = int(model["condition_for_row"][row]) + 1
    condition = model["conditions"][condition_index - 1]
    latency_ms = _fold_sensorimotor_latency_ms(model["fold_results"][fold - 1])
    prediction_label = (
        "delayed sensory model" if latency_ms > 0.0 else "sensory model"
    )

    figure, axes = plt.subplots(
        3, 1, figsize=(11, 8), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1, 0.75]},
    )
    for coordinate, axis in enumerate(axes[:2]):
        axis.plot(time, target[:, coordinate], color="#f28e2b", lw=2, label="target")
        axis.plot(time, gaze[:, coordinate], color="#2ca02c", lw=1.1, alpha=0.8, label="gaze")
        axis.plot(
            time, expected[:, coordinate], color="#6f4e9c", lw=2, ls="--",
            label=prediction_label,
        )
        axis.fill_between(
            time,
            expected[:, coordinate] - predictive_sd,
            expected[:, coordinate] + predictive_sd,
            color="#6f4e9c", alpha=0.15, label="±1 predictive SD" if coordinate == 0 else None,
        )
        axis.set_ylabel(f"{'xy'[coordinate]} ({data['position_unit']})")
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=4)

    axes[2].plot(time, gain, color="#4c78a8", label="aligned step K")
    axes[2].plot(time, sensory_sd, color="#e45756", label="posterior sensory SD")
    axes[2].plot(time, observation_sd, color="#b279a2", ls="--", label="observation SD")
    speed_scaled = speed / model["motion"]["speed_scale"]
    axes[2].plot(time, speed_scaled, color="0.35", alpha=0.6, label="speed / median speed")
    axes[2].set_ylabel("gain / scaled uncertainty")
    axes[2].set_xlabel("time from trial start (s)")
    axes[2].grid(alpha=0.2)
    axes[2].legend(loc="upper right", ncol=4)
    figure.suptitle(
        f"Step-wise sensory uncertainty: trial {trial_no}, held-out fold {fold}; "
        f"bg={condition['backgroundNoiseLvl']:g}, "
        f"vis={condition['targetVisibility']:g}, latency={latency_ms:.1f} ms"
    )
    return figure, axes


def _sensory_predictions_for_outer_fold(model, fold):
    """Generate outer-fold training predictions using that fold's parameters."""
    data = model["data"]
    prediction = np.full_like(data["target"], np.nan)
    result = model["fold_results"][int(fold) - 1]
    latency_seconds = _fold_sensorimotor_latency_ms(result) / 1000.0
    for fit in result["condition_fits"]:
        rows = np.asarray(fit["train_rows"], dtype=int)
        stats = _sensory_stats(
            data,
            rows,
            fit["sensory_sd_zero_speed"],
            result["beta_velocity"],
            result["sigma_motor"],
            model["motion"]["process_q"],
            model["speed_normalized"],
            model["motion"]["median_dt"],
            model["config"]["initial_sensory_sd"],
            latency_seconds,
        )
        prediction[rows] = stats["expected"]
    return prediction


def _detect_step_saccades(
    model,
    prediction,
    rows,
    *,
    speed_threshold_deg_s,
    min_amplitude_deg,
    min_duration_s,
    max_duration_s,
    min_direction_cosine,
    min_pre_error_deg,
    detector="remodnav",
    remodnav_settings=None,
):
    """Explicit legacy-only step-grid diagnostic, not native REMoDNaV."""
    detector = _step_saccade_detector(detector, remodnav_settings)
    data = model["data"]
    records = []
    for row in np.asarray(rows, dtype=int):
        gaze = np.asarray(data["gaze"][row], dtype=float)
        time = np.asarray(data["t_rel"][row], dtype=float)
        valid = (
            np.asarray(data["mask"][row], dtype=bool)
            & np.all(np.isfinite(gaze), axis=1)
            & np.isfinite(time)
        )
        detection = cops_eye.detect_saccades(
            time, gaze[:, 0], gaze[:, 1], valid=valid,
            detector="legacy",
            speed_threshold=speed_threshold_deg_s,
            min_amplitude=min_amplitude_deg,
            min_duration=min_duration_s, max_duration=max_duration_s,
        )
        speed = detection["speed"]
        for first, last in zip(detection["start_indices"], detection["stop_indices"]):
            first, last = int(first), int(last)
            pre = first - 1
            if pre < 0 or not valid[pre] or not valid[last]:
                continue
            duration = float(time[last] - time[pre])
            movement = gaze[last] - gaze[pre]
            amplitude = float(np.linalg.norm(movement))
            desired = prediction[row, last]
            if not np.all(np.isfinite(desired)):
                continue
            required = desired - gaze[pre]
            pre_error = float(np.linalg.norm(required))
            if not np.isfinite(pre_error) or pre_error <= min_pre_error_deg:
                continue
            direction_cosine = float(
                np.dot(movement, required) / (amplitude * pre_error)
            )
            if not np.isfinite(direction_cosine) or direction_cosine <= min_direction_cosine:
                continue
            unit = required / pre_error
            axial_movement = float(np.dot(movement, unit))
            records.append(
                {
                    "row": int(row),
                    "trial": int(data["trial_idx"][row]),
                    "condition": int(model["condition_for_row"][row]) + 1,
                    "start_index": pre,
                    "end_index": last,
                    "start_time": float(time[pre]),
                    "end_time": float(time[last]),
                    "duration_s": duration,
                    "peak_step_speed_deg_s": float(np.nanmax(speed[first:last + 1])),
                    "amplitude_deg": amplitude,
                    "pre_error_deg": pre_error,
                    "direction_cosine": direction_cosine,
                    "axial_movement_deg": axial_movement,
                    "individual_gain": axial_movement / pre_error,
                    "start_x": float(gaze[pre, 0]),
                    "start_y": float(gaze[pre, 1]),
                    "landing_x": float(gaze[last, 0]),
                    "landing_y": float(gaze[last, 1]),
                    "required_x": float(required[0]),
                    "required_y": float(required[1]),
                    "desired_x": float(desired[0]),
                    "desired_y": float(desired[1]),
                }
            )
    return pd.DataFrame.from_records(records)


def _fit_endpoint_gain(events, gain_bounds, sigma_bounds):
    if events.empty:
        raise ValueError("No usable training saccades were detected")
    required = events[["required_x", "required_y"]].to_numpy(float)
    movement = (
        events[["landing_x", "landing_y"]].to_numpy(float)
        - events[["start_x", "start_y"]].to_numpy(float)
    )
    denominator = float(np.sum(required * required))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("Training saccades have no usable target-directed error")
    gain = float(np.clip(np.sum(required * movement) / denominator, *gain_bounds))
    residual_fitted = movement - gain * required
    residual_unit = movement - required
    sigma_fitted = float(
        np.clip(np.sqrt(np.sum(residual_fitted ** 2) / (2 * len(events))), *sigma_bounds)
    )
    sigma_unit = float(
        np.clip(np.sqrt(np.sum(residual_unit ** 2) / (2 * len(events))), *sigma_bounds)
    )
    return gain, sigma_fitted, sigma_unit


def _endpoint_metrics(events, gain, sigma):
    if events.empty:
        return {
            "n_events": 0,
            "sse": 0.0,
            "nll_sum": 0.0,
            "rmse_2d": np.nan,
            "nll_per_event": np.nan,
        }
    required = events[["required_x", "required_y"]].to_numpy(float)
    movement = (
        events[["landing_x", "landing_y"]].to_numpy(float)
        - events[["start_x", "start_y"]].to_numpy(float)
    )
    residual = movement - float(gain) * required
    squared_error = np.sum(residual ** 2, axis=1)
    variance = max(float(sigma), 1e-12) ** 2
    nll = np.log(2.0 * np.pi * variance) + squared_error / (2.0 * variance)
    return {
        "n_events": int(len(events)),
        "sse": float(np.sum(squared_error)),
        "nll_sum": float(np.sum(nll)),
        "rmse_2d": float(np.sqrt(np.mean(squared_error))),
        "nll_per_event": float(np.mean(nll)),
    }


def _fit_saccade_gain_fold(
    fold_index,
    model,
    speed_threshold_deg_s,
    min_amplitude_deg,
    min_duration_s,
    max_duration_s,
    min_direction_cosine,
    min_pre_error_deg,
    gain_bounds,
    sigma_bounds,
    detector="remodnav",
    remodnav_settings=None,
):
    fold = int(fold_index) + 1
    train_rows = np.flatnonzero(model["fold_for_row"] != fold)
    test_rows = np.flatnonzero(model["fold_for_row"] == fold)
    train_prediction = _sensory_predictions_for_outer_fold(model, fold)
    event_kwargs = {
        "detector": detector,
        "remodnav_settings": remodnav_settings,
        "speed_threshold_deg_s": speed_threshold_deg_s,
        "min_amplitude_deg": min_amplitude_deg,
        "min_duration_s": min_duration_s,
        "max_duration_s": max_duration_s,
        "min_direction_cosine": min_direction_cosine,
        "min_pre_error_deg": min_pre_error_deg,
    }
    train_events = _detect_step_saccades(
        model, train_prediction, train_rows, **event_kwargs
    )
    test_events = _detect_step_saccades(
        model, model["cv_expected"], test_rows, **event_kwargs
    )
    gain, sigma_fitted, sigma_unit = _fit_endpoint_gain(
        train_events, gain_bounds, sigma_bounds
    )
    return {
        "fold_index": int(fold_index),
        "gain": gain,
        "sigma_fitted": sigma_fitted,
        "sigma_unit": sigma_unit,
        "train_events": train_events,
        "test_events": test_events,
    }


def _step_saccade_detector(detector, remodnav_settings=None):
    """Do not silently apply the native classifier to modeling-step gaze."""
    name = str(detector).strip().lower().replace("_", "-")
    if name == "remodnav":
        raise ValueError(
            "This diagnostic only has modeling-step gaze, not native eye samples. "
            "Use a native-eye REMoDNaV analysis, or explicitly set detector='legacy' "
            "to reproduce the historical step-sampled pilot."
        )
    if name not in {"legacy", "manual", "step-pilot"}:
        raise ValueError("detector must be 'remodnav' or explicit 'legacy'")
    if remodnav_settings:
        raise ValueError("remodnav_settings are not used by detector='legacy'")
    return "legacy"


def fit_sm_saccade_gain(
    sensory_model=None,
    *,
    detector="remodnav",
    remodnav_settings=None,
    speed_threshold_deg_s=10.0,
    min_amplitude_deg=1.0,
    min_duration_s=0.008,
    max_duration_s=1.0,
    min_direction_cosine=0.8,
    min_pre_error_deg=0.0,
    gain_bounds=(0.0, 2.0),
    sigma_bounds=(1e-3, 15.0),
    n_jobs=1,
):
    """Cross-validate a shared gain for step-resolved saccade endpoints.

    This is a conditional endpoint model: event timing and pre-saccadic gaze
    are observed, while the landing point is predicted from the outer-fold
    sensory estimate. It does not alter the continuous sensory-model fit.
    Independent outer folds run concurrently when n_jobs != 1.

    This historical helper only contains modeling-step gaze. The global native
    REMoDNaV default therefore requires a native-eye analysis instead; explicitly
    choose ``detector='legacy'`` to reproduce this step-sampled pilot. This
    post-hoc diagnostic does not change the sensory-model fit.
    """
    detector = _step_saccade_detector(detector, remodnav_settings)
    model = _sensory_model_or_active(sensory_model)
    if model["data"]["position_unit"] != "deg":
        raise ValueError("fit_sm_saccade_gain requires convert_to_degrees=True")
    gain_bounds = tuple(float(value) for value in gain_bounds)
    sigma_bounds = tuple(float(value) for value in sigma_bounds)
    n_jobs = _validate_n_jobs(n_jobs)
    fold_results = []
    heldout_events = []
    n_folds = int(model["config"]["n_folds"])
    fitted_folds = _run_fold_jobs(
        _fit_saccade_gain_fold,
        n_folds,
        (
            model,
            speed_threshold_deg_s,
            min_amplitude_deg,
            min_duration_s,
            max_duration_s,
            min_direction_cosine,
            min_pre_error_deg,
            gain_bounds,
            sigma_bounds,
            detector,
            remodnav_settings,
        ),
        n_jobs,
    )
    for fitted_fold in fitted_folds:
        fold = fitted_fold["fold_index"] + 1
        gain = fitted_fold["gain"]
        sigma_fitted = fitted_fold["sigma_fitted"]
        sigma_unit = fitted_fold["sigma_unit"]
        train_events = fitted_fold["train_events"]
        test_events = fitted_fold["test_events"]
        fitted_metrics = _endpoint_metrics(test_events, gain, sigma_fitted)
        unit_metrics = _endpoint_metrics(test_events, 1.0, sigma_unit)
        test_events = test_events.copy()
        test_events["fold"] = fold
        test_events["fitted_gain"] = gain
        heldout_events.append(test_events)
        fold_results.append(
            {
                "fold": fold,
                "gain": gain,
                "sigma_fitted": sigma_fitted,
                "sigma_unit": sigma_unit,
                "n_train_events": int(len(train_events)),
                "n_test_events": int(len(test_events)),
                "fitted_metrics": fitted_metrics,
                "unit_metrics": unit_metrics,
            }
        )
        print(
            f"  saccade-gain fold {fold}/{model['config']['n_folds']}: "
            f"gain={gain:.3f}; events train/test="
            f"{len(train_events)}/{len(test_events)}"
        )
    events = pd.concat(heldout_events, ignore_index=True)
    n_events = int(sum(result["n_test_events"] for result in fold_results))
    if n_events < 1:
        raise ValueError(
            "No held-out saccades passed the endpoint criteria; relax the "
            "speed, amplitude, or direction thresholds."
        )
    fitted_sse = float(sum(result["fitted_metrics"]["sse"] for result in fold_results))
    unit_sse = float(sum(result["unit_metrics"]["sse"] for result in fold_results))
    fitted_nll = float(sum(result["fitted_metrics"]["nll_sum"] for result in fold_results))
    unit_nll = float(sum(result["unit_metrics"]["nll_sum"] for result in fold_results))
    return {
        "schema": "one-target-sm-step-saccade-gain-cv-v1",
        "sensory_model": model,
        "fold_results": fold_results,
        "heldout_events": events,
        "cv_metrics": {
            "n_events": n_events,
            "fitted_rmse_2d": np.sqrt(fitted_sse / n_events),
            "unit_rmse_2d": np.sqrt(unit_sse / n_events),
            "rmse_improvement_deg": (
                np.sqrt(unit_sse / n_events) - np.sqrt(fitted_sse / n_events)
            ),
            "fitted_nll_per_event": fitted_nll / n_events,
            "unit_nll_per_event": unit_nll / n_events,
            "nll_improvement_per_event": (unit_nll - fitted_nll) / n_events,
        },
        "config": {
            "detector": detector,
            "detector_sampling": "explicit legacy modeling-step pilot, not native REMoDNaV",
            "speed_threshold_deg_s": float(speed_threshold_deg_s),
            "min_amplitude_deg": float(min_amplitude_deg),
            "min_duration_s": float(min_duration_s),
            "max_duration_s": float(max_duration_s),
            "min_direction_cosine": float(min_direction_cosine),
            "min_pre_error_deg": float(min_pre_error_deg),
            "gain_bounds": gain_bounds,
            "sigma_bounds": sigma_bounds,
            "n_jobs": n_jobs,
            "sampling_note": (
                "Events detected from step-median gaze at the export sampling rate; "
                "not raw-eye saccade timing."
            ),
        },
    }


def summarize_sm_saccade_gain(gain_model):
    gains = np.asarray([result["gain"] for result in gain_model["fold_results"]])
    metrics = gain_model["cv_metrics"]
    print("Step-resolved saccade-endpoint gain model")
    print(gain_model["config"]["sampling_note"])
    print(f"shared gain: {gains.mean():.3f} +/- {gains.std(ddof=1):.3f} across folds")
    print(
        f"held-out events={metrics['n_events']}; endpoint 2D RMSE "
        f"unit={metrics['unit_rmse_2d']:.3f}, fitted={metrics['fitted_rmse_2d']:.3f} deg; "
        f"improvement={metrics['rmse_improvement_deg']:+.3f} deg"
    )
    print(
        f"held-out NLL improvement={metrics['nll_improvement_per_event']:+.4f} "
        "per event (positive favors fitted gain)"
    )
    return pd.DataFrame(
        {
            "fold": [result["fold"] for result in gain_model["fold_results"]],
            "gain": gains,
            "nTrain": [result["n_train_events"] for result in gain_model["fold_results"]],
            "nTest": [result["n_test_events"] for result in gain_model["fold_results"]],
        }
    )


def plot_sm_saccade_gain(gain_model):
    gains = np.asarray([result["gain"] for result in gain_model["fold_results"]])
    events = gain_model["heldout_events"]
    metrics = gain_model["cv_metrics"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    rng = np.random.default_rng(18)
    axes[0].errorbar(
        [1], [gains.mean()], yerr=[gains.std(ddof=1)],
        fmt="o", color="black", capsize=4,
    )
    axes[0].scatter(1 + rng.normal(0, 0.035, len(gains)), gains, color="#4c78a8")
    axes[0].axhline(1.0, color="0.3", ls="--", label="unit gain")
    axes[0].set_xticks([1], ["shared"])
    axes[0].set_ylabel("saccade endpoint gain")
    axes[0].set_title("Outer-fold estimates")
    axes[0].legend()

    axes[1].bar(
        [0, 1], [metrics["unit_rmse_2d"], metrics["fitted_rmse_2d"]],
        color=["0.65", "#4c78a8"],
    )
    axes[1].set_xticks([0, 1], ["unit gain", "fitted gain"])
    axes[1].set_ylabel("held-out endpoint 2D RMSE (deg)")
    axes[1].set_title(f"n={metrics['n_events']} events")

    axes[2].scatter(
        events["pre_error_deg"], events["axial_movement_deg"],
        s=14, alpha=0.45, color="#59a14f",
    )
    limit = float(np.nanpercentile(
        np.r_[events["pre_error_deg"], events["axial_movement_deg"]], 99
    ))
    line = np.linspace(0, max(limit, 1.0), 100)
    axes[2].plot(line, line, color="0.3", ls="--", label="unit gain")
    axes[2].plot(line, gains.mean() * line, color="#4c78a8", label="mean fitted gain")
    axes[2].set_xlim(0, max(limit, 1.0))
    axes[2].set_ylim(0, max(limit, 1.0))
    axes[2].set_xlabel("pre-saccadic model error (deg)")
    axes[2].set_ylabel("axial gaze displacement (deg)")
    axes[2].set_title("Held-out endpoint movements")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    return figure, axes


def _difficulty_predictors(model):
    """Higher values always mean greater perceptual difficulty."""
    conditions = model["conditions"]
    background = np.asarray([item["backgroundNoiseLvl"] for item in conditions])
    visibility = np.asarray([item["targetVisibility"] for item in conditions])
    background_sd = float(np.std(background)) or 1.0
    visibility_sd = float(np.std(visibility)) or 1.0
    condition_background = (background - np.mean(background)) / background_sd
    condition_visibility = -(visibility - np.mean(visibility)) / visibility_sd
    condition_for_row = np.asarray(model["condition_for_row"], dtype=int)
    return {
        "condition_background": condition_background,
        "condition_visibility": condition_visibility,
        "row_background": condition_background[condition_for_row],
        "row_visibility": condition_visibility[condition_for_row],
        "background_center": float(np.mean(background)),
        "background_scale": background_sd,
        "visibility_center": float(np.mean(visibility)),
        "visibility_scale": visibility_sd,
    }


def _sensory_outputs_for_outer_fold(model, fold):
    data = model["data"]
    expected = np.full_like(data["target"], np.nan)
    total_variance = np.full(data["mask"].shape, np.nan)
    result = model["fold_results"][int(fold) - 1]
    latency_seconds = _fold_sensorimotor_latency_ms(result) / 1000.0
    for fit in result["condition_fits"]:
        rows = np.asarray(fit["train_rows"], dtype=int)
        stats = _sensory_stats(
            data,
            rows,
            fit["sensory_sd_zero_speed"],
            result["beta_velocity"],
            result["sigma_motor"],
            model["motion"]["process_q"],
            model["speed_normalized"],
            model["motion"]["median_dt"],
            model["config"]["initial_sensory_sd"],
            latency_seconds,
        )
        expected[rows] = stats["expected"]
        total_variance[rows] = stats["total_variance"]
    return expected, total_variance


def _sensory_outputs_full_fit(model):
    data = model["data"]
    expected = np.full_like(data["target"], np.nan)
    total_variance = np.full(data["mask"].shape, np.nan)
    latency_seconds = _full_sensorimotor_latency_ms(model) / 1000.0
    for fit in model["full_fits"]:
        rows = np.flatnonzero(
            np.asarray(model["condition_for_row"], dtype=int)
            == int(fit["condition_index"]) - 1
        )
        stats = _sensory_stats(
            data,
            rows,
            fit["sensory_sd_zero_speed"],
            model["full_beta_velocity"],
            model["full_sigma_motor"],
            model["motion"]["process_q"],
            model["speed_normalized"],
            model["motion"]["median_dt"],
            model["config"]["initial_sensory_sd"],
            latency_seconds,
        )
        expected[rows] = stats["expected"]
        total_variance[rows] = stats["total_variance"]
    return expected, total_variance


def _nontracking_log_emissions(data, expected, total_variance, screen_area):
    score = (
        np.asarray(data["mask"], dtype=bool)
        & np.all(np.isfinite(expected), axis=2)
        & np.isfinite(total_variance)
        & (total_variance > 0)
        & np.all(np.isfinite(data["gaze"]), axis=2)
    )
    tracked = np.zeros(score.shape, dtype=float)
    nontracking = np.zeros(score.shape, dtype=float)
    residual = np.asarray(data["gaze"], dtype=float) - expected
    squared_distance = np.sum(residual * residual, axis=2)
    tracked[score] = -(
        np.log(2.0 * np.pi * total_variance[score])
        + squared_distance[score] / (2.0 * total_variance[score])
    )
    nontracking[score] = -np.log(float(screen_area))
    return tracked, nontracking, score


def _make_distance_gate(
    data,
    exclusion_radius,
    transition_width,
    near_target_floor,
    integration_step,
):
    """Precompute the screen-truncated normalizer for a soft radial gate."""
    bounds = np.asarray(data.get("screen_bounds", np.full(4, np.nan)), dtype=float)
    if bounds.shape != (4,) or not np.all(np.isfinite(bounds)):
        raise ValueError("Distance-gated emissions require finite screen_bounds")
    x_min, y_min, x_max, y_max = bounds
    width = float(x_max - x_min)
    height = float(y_max - y_min)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("screen_bounds must have positive width and height")
    exclusion_radius = float(exclusion_radius)
    transition_width = float(transition_width)
    near_target_floor = float(near_target_floor)
    integration_step = float(integration_step)
    if exclusion_radius <= 0.0:
        raise ValueError("exclusion_radius must be positive")
    if transition_width <= 0.0:
        raise ValueError("transition_width must be positive")
    if not 0.0 < near_target_floor < 1.0:
        raise ValueError("near_target_floor must lie strictly between 0 and 1")
    if integration_step <= 0.0:
        raise ValueError("integration_step must be positive")

    n_x = max(2, int(np.ceil(width / integration_step)))
    n_y = max(2, int(np.ceil(height / integration_step)))
    dx = width / n_x
    dy = height / n_y
    x_centers = x_min + (np.arange(n_x) + 0.5) * dx
    y_centers = y_min + (np.arange(n_y) + 0.5) * dy
    # The omitted logistic-hole tail is below exp(-10) at this radius.
    support = exclusion_radius + 10.0 * transition_width
    half_x = int(np.ceil(support / dx))
    half_y = int(np.ceil(support / dy))
    offset_x = np.arange(-half_x, half_x + 1) * dx
    offset_y = np.arange(-half_y, half_y + 1) * dy
    radius = np.hypot(offset_y[:, None], offset_x[None, :])
    hole_kernel = (
        (1.0 - near_target_floor)
        * expit((exclusion_radius - radius) / transition_width)
    )
    removed_area = fftconvolve(
        np.ones((n_y, n_x), dtype=float), hole_kernel, mode="same"
    ) * dx * dy
    screen_area = float(data["screen_area"])
    normalizer = np.maximum(screen_area - removed_area, screen_area * 1e-12)
    return {
        "kind": "distance-gated",
        "exclusion_radius": exclusion_radius,
        "transition_width": transition_width,
        "near_target_floor": near_target_floor,
        "integration_step_requested": integration_step,
        "integration_dx": dx,
        "integration_dy": dy,
        "x_centers": x_centers,
        "y_centers": y_centers,
        "normalizer": normalizer,
    }


def _bilinear_gate_normalizer(expected, gate):
    x_grid = np.asarray(gate["x_centers"], dtype=float)
    y_grid = np.asarray(gate["y_centers"], dtype=float)
    table = np.asarray(gate["normalizer"], dtype=float)
    raw_x = np.asarray(expected[..., 0], dtype=float)
    raw_y = np.asarray(expected[..., 1], dtype=float)
    x = np.clip(np.where(np.isfinite(raw_x), raw_x, x_grid[0]), x_grid[0], x_grid[-1])
    y = np.clip(np.where(np.isfinite(raw_y), raw_y, y_grid[0]), y_grid[0], y_grid[-1])
    dx = float(x_grid[1] - x_grid[0])
    dy = float(y_grid[1] - y_grid[0])
    ix1 = np.clip(np.floor((x - x_grid[0]) / dx).astype(int) + 1, 1, len(x_grid) - 1)
    iy1 = np.clip(np.floor((y - y_grid[0]) / dy).astype(int) + 1, 1, len(y_grid) - 1)
    ix0 = ix1 - 1
    iy0 = iy1 - 1
    x_fraction = (x - x_grid[ix0]) / (x_grid[ix1] - x_grid[ix0])
    y_fraction = (y - y_grid[iy0]) / (y_grid[iy1] - y_grid[iy0])
    return (
        (1.0 - x_fraction) * (1.0 - y_fraction) * table[iy0, ix0]
        + x_fraction * (1.0 - y_fraction) * table[iy0, ix1]
        + (1.0 - x_fraction) * y_fraction * table[iy1, ix0]
        + x_fraction * y_fraction * table[iy1, ix1]
    )


def _joint_log_emissions(
    data, expected, total_variance, screen_area, emission_model=None
):
    tracked, nontracking, score = _nontracking_log_emissions(
        data, expected, total_variance, screen_area
    )
    if emission_model is None or emission_model.get("kind") == "uniform":
        return tracked, nontracking, score
    if emission_model.get("kind") != "distance-gated":
        raise ValueError(f"Unknown non-tracking emission: {emission_model.get('kind')}")
    residual = np.asarray(data["gaze"], dtype=float) - expected
    distance = np.sqrt(np.sum(residual * residual, axis=2))
    gate_weight = (
        emission_model["near_target_floor"]
        + (1.0 - emission_model["near_target_floor"])
        * expit(
            (distance - emission_model["exclusion_radius"])
            / emission_model["transition_width"]
        )
    )
    normalizer = _bilinear_gate_normalizer(expected, emission_model)
    valid = score & np.isfinite(gate_weight) & np.isfinite(normalizer) & (normalizer > 0)
    nontracking[valid] = np.log(gate_weight[valid]) - np.log(normalizer[valid])
    return tracked, nontracking, score


def _nontracking_hazards(theta, difficulty_background, difficulty_visibility):
    theta = np.asarray(theta, dtype=float)
    acquisition = np.exp(
        theta[0]
        - theta[1] * np.asarray(difficulty_background, dtype=float)
        - theta[2] * np.asarray(difficulty_visibility, dtype=float)
    )
    loss = np.exp(
        theta[3]
        + theta[4] * np.asarray(difficulty_background, dtype=float)
        + theta[5] * np.asarray(difficulty_visibility, dtype=float)
    )
    return acquisition, loss


def _nontracking_nll_core(
    log_emission_tracked,
    log_emission_nontracking,
    score,
    t_rel,
    rows,
    difficulty_background,
    difficulty_visibility,
    theta,
    initial_tracking_probability,
    fallback_dt,
):
    total_log_likelihood = 0.0
    n_observations = 0
    for row_index in range(len(rows)):
        row = rows[row_index]
        acquisition_rate = np.exp(
            theta[0]
            - theta[1] * difficulty_background[row]
            - theta[2] * difficulty_visibility[row]
        )
        loss_rate = np.exp(
            theta[3]
            + theta[4] * difficulty_background[row]
            + theta[5] * difficulty_visibility[row]
        )
        alpha_tracked = initial_tracking_probability
        alpha_nontracking = 1.0 - initial_tracking_probability
        for time in range(log_emission_tracked.shape[1]):
            if time > 0:
                dt = t_rel[row, time] - t_rel[row, time - 1]
                if not np.isfinite(dt) or dt <= 0.0:
                    dt = fallback_dt
                probability_acquire = 1.0 - np.exp(-acquisition_rate * dt)
                probability_loss = 1.0 - np.exp(-loss_rate * dt)
                prior_tracked = (
                    alpha_tracked * (1.0 - probability_loss)
                    + alpha_nontracking * probability_acquire
                )
                prior_nontracking = 1.0 - prior_tracked
            else:
                prior_tracked = alpha_tracked
                prior_nontracking = alpha_nontracking
            emission_tracked = log_emission_tracked[row, time]
            emission_nontracking = log_emission_nontracking[row, time]
            maximum = max(emission_tracked, emission_nontracking)
            weight_tracked = prior_tracked * np.exp(emission_tracked - maximum)
            weight_nontracking = (
                prior_nontracking * np.exp(emission_nontracking - maximum)
            )
            normalizer = weight_tracked + weight_nontracking
            if not np.isfinite(normalizer) or normalizer <= 0.0:
                return np.inf, 0
            total_log_likelihood += maximum + np.log(normalizer)
            alpha_tracked = weight_tracked / normalizer
            alpha_nontracking = weight_nontracking / normalizer
            if score[row, time]:
                n_observations += 1
    return -total_log_likelihood, n_observations


if _NUMBA_AVAILABLE:
    _nontracking_nll_accelerated = njit(cache=True)(_nontracking_nll_core)
else:
    _nontracking_nll_accelerated = _nontracking_nll_core


def _fit_nontracking_rows(
    model,
    rows,
    log_emission_tracked,
    log_emission_nontracking,
    score,
    difficulty,
    initial_tracking_probability,
    rate_bounds,
    difficulty_slope_bounds,
    maxiter,
    x0=None,
):
    rows = np.asarray(rows, dtype=np.int64)
    lower_rate, upper_rate = (float(value) for value in rate_bounds)
    default_x0 = np.asarray([
        np.log(1.0), 0.25, 0.25,
        np.log(0.1), 0.25, 0.25,
    ])
    bounds = [
        (np.log(lower_rate), np.log(upper_rate)),
        tuple(difficulty_slope_bounds),
        tuple(difficulty_slope_bounds),
        (np.log(lower_rate), np.log(upper_rate)),
        tuple(difficulty_slope_bounds),
        tuple(difficulty_slope_bounds),
    ]
    if x0 is None:
        x0 = default_x0
    else:
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (6,) or not np.all(np.isfinite(x0)):
            raise ValueError("non-tracking warm start must contain 6 finite values")
    x0 = np.asarray([
        np.clip(value, lower, upper)
        for value, (lower, upper) in zip(x0, bounds)
    ])
    fallback_dt = float(model["motion"]["median_dt"])

    def objective(theta):
        nll_sum, n_observations = _nontracking_nll_accelerated(
            np.asarray(log_emission_tracked, dtype=np.float64),
            np.asarray(log_emission_nontracking, dtype=np.float64),
            np.asarray(score, dtype=np.bool_),
            np.asarray(model["data"]["t_rel"], dtype=np.float64),
            rows,
            np.asarray(difficulty["row_background"], dtype=np.float64),
            np.asarray(difficulty["row_visibility"], dtype=np.float64),
            np.asarray(theta, dtype=np.float64),
            float(initial_tracking_probability),
            fallback_dt,
        )
        return nll_sum / n_observations if n_observations else np.inf

    started = perf_counter()
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-10},
    )
    result.elapsed_seconds = float(perf_counter() - started)
    return np.asarray(result.x, dtype=float), result


def _infer_nontracking_trial(
    log_emission_tracked,
    log_emission_nontracking,
    t_rel,
    acquisition_rate,
    loss_rate,
    initial_tracking_probability,
    fallback_dt,
):
    n_time = len(t_rel)
    filtered = np.full(n_time, np.nan)
    predictive = np.full(n_time, np.nan)
    alpha = np.full((n_time, 2), np.nan)
    transition_acquire = np.zeros(n_time)
    transition_loss = np.zeros(n_time)
    log_likelihood = 0.0
    previous = np.asarray(
        [initial_tracking_probability, 1.0 - initial_tracking_probability],
        dtype=float,
    )
    for time in range(n_time):
        if time == 0:
            prior = previous
        else:
            dt = float(t_rel[time] - t_rel[time - 1])
            if not np.isfinite(dt) or dt <= 0:
                dt = fallback_dt
            p_acquire = 1.0 - np.exp(-acquisition_rate * dt)
            p_loss = 1.0 - np.exp(-loss_rate * dt)
            transition_acquire[time] = p_acquire
            transition_loss[time] = p_loss
            prior = np.asarray([
                previous[0] * (1.0 - p_loss) + previous[1] * p_acquire,
                previous[0] * p_loss + previous[1] * (1.0 - p_acquire),
            ])
        predictive[time] = prior[0]
        emissions = np.asarray([
            log_emission_tracked[time], log_emission_nontracking[time]
        ])
        maximum = float(np.max(emissions))
        weights = prior * np.exp(emissions - maximum)
        normalizer = float(np.sum(weights))
        posterior = weights / normalizer
        log_likelihood += maximum + np.log(normalizer)
        alpha[time] = posterior
        filtered[time] = posterior[0]
        previous = posterior

    beta = np.ones((n_time, 2), dtype=float)
    for time in range(n_time - 2, -1, -1):
        p_acquire = transition_acquire[time + 1]
        p_loss = transition_loss[time + 1]
        emissions = np.asarray([
            log_emission_tracked[time + 1],
            log_emission_nontracking[time + 1],
        ])
        maximum = float(np.max(emissions))
        weighted_next = np.exp(emissions - maximum) * beta[time + 1]
        beta[time, 0] = (
            (1.0 - p_loss) * weighted_next[0]
            + p_loss * weighted_next[1]
        )
        beta[time, 1] = (
            p_acquire * weighted_next[0]
            + (1.0 - p_acquire) * weighted_next[1]
        )
        beta[time] /= max(float(np.sum(beta[time])), 1e-300)
    smoothed_weights = alpha * beta
    smoothed = smoothed_weights[:, 0] / np.sum(smoothed_weights, axis=1)
    return predictive, filtered, smoothed, log_likelihood


def _fit_nontracking_fold(
    fold_index,
    model,
    difficulty,
    screen_area,
    initial_tracking_probability,
    rate_bounds,
    difficulty_slope_bounds,
    maxiter,
):
    fold = int(fold_index) + 1
    train_rows = np.flatnonzero(model["fold_for_row"] != fold)
    test_rows = np.flatnonzero(model["fold_for_row"] == fold)
    train_expected, train_variance = _sensory_outputs_for_outer_fold(model, fold)
    train_t, train_n, train_score = _nontracking_log_emissions(
        model["data"], train_expected, train_variance, screen_area
    )
    theta, optimizer = _fit_nontracking_rows(
        model,
        train_rows,
        train_t,
        train_n,
        train_score,
        difficulty,
        initial_tracking_probability,
        rate_bounds,
        difficulty_slope_bounds,
        maxiter,
    )
    return {
        "fold_index": int(fold_index),
        "theta": theta,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "optimizer_success": bool(optimizer.success),
        "optimizer_message": str(optimizer.message),
        "optimizer_nfev": int(optimizer.nfev),
        "optimizer_elapsed_seconds": float(optimizer.elapsed_seconds),
    }


def fit_sm_nontracking(
    sensory_model=None,
    *,
    initial_tracking_probability=0.99,
    rate_bounds=(1.0 / 60.0, 10.0),
    difficulty_slope_bounds=(0.0, 5.0),
    hard_probability_threshold=0.9,
    screen_area=None,
    maxiter=200,
    n_jobs=1,
):
    """Fit a sign-constrained tracking/non-tracking HMM by outer-fold CV.

    Independent outer-fold transition fits run concurrently when n_jobs != 1;
    the final all-trial transition fit runs once afterward.
    """
    model = _sensory_model_or_active(sensory_model)
    data = model["data"]
    screen_area = data.get("screen_area", np.nan) if screen_area is None else screen_area
    screen_area = float(screen_area)
    if not np.isfinite(screen_area) or screen_area <= 0:
        raise ValueError(
            "A positive screen area is required for the uniform non-tracking emission"
        )
    initial_tracking_probability = float(initial_tracking_probability)
    if not 0 < initial_tracking_probability < 1:
        raise ValueError("initial_tracking_probability must lie strictly between 0 and 1")
    hard_probability_threshold = float(hard_probability_threshold)
    if not 0.5 < hard_probability_threshold < 1:
        raise ValueError("hard_probability_threshold must lie between 0.5 and 1")
    n_jobs = _validate_n_jobs(n_jobs)
    difficulty = _difficulty_predictors(model)
    n_trials, n_time = data["mask"].shape
    predictive = np.full((n_trials, n_time), np.nan)
    filtered = np.full((n_trials, n_time), np.nan)
    smoothed = np.full((n_trials, n_time), np.nan)
    fold_results = []
    total_log_likelihood = 0.0
    total_observations = 0
    fallback_dt = float(model["motion"]["median_dt"])

    n_folds = int(model["config"]["n_folds"])
    print(f"Fitting staged non-tracking HMM: {n_folds} folds; n_jobs={n_jobs}")
    fitted_folds = _run_fold_jobs(
        _fit_nontracking_fold,
        n_folds,
        (
            model,
            difficulty,
            screen_area,
            initial_tracking_probability,
            rate_bounds,
            difficulty_slope_bounds,
            maxiter,
        ),
        n_jobs,
    )
    test_t, test_n, test_score = _nontracking_log_emissions(
        data, model["cv_expected"], model["cv_total_variance"], screen_area
    )
    for fitted_fold in fitted_folds:
        fold = fitted_fold["fold_index"] + 1
        theta = fitted_fold["theta"]
        train_rows = fitted_fold["train_rows"]
        test_rows = fitted_fold["test_rows"]
        acquisition, loss = _nontracking_hazards(
            theta,
            difficulty["row_background"],
            difficulty["row_visibility"],
        )
        fold_log_likelihood = 0.0
        fold_observations = 0
        for row in test_rows:
            prior, filt, smooth, trial_log_likelihood = _infer_nontracking_trial(
                test_t[row],
                test_n[row],
                data["t_rel"][row],
                acquisition[row],
                loss[row],
                initial_tracking_probability,
                fallback_dt,
            )
            predictive[row] = prior
            filtered[row] = filt
            smoothed[row] = smooth
            fold_log_likelihood += trial_log_likelihood
            fold_observations += int(np.sum(test_score[row]))
        total_log_likelihood += fold_log_likelihood
        total_observations += fold_observations
        fold_results.append(
            {
                "fold": fold,
                "theta": theta,
                "train_rows": train_rows,
                "test_rows": test_rows,
                "test_log_likelihood": fold_log_likelihood,
                "test_n_observations": fold_observations,
                "test_nll_per_observation": -fold_log_likelihood / fold_observations,
                "optimizer_success": fitted_fold["optimizer_success"],
                "optimizer_message": fitted_fold["optimizer_message"],
                "optimizer_nfev": fitted_fold["optimizer_nfev"],
                "optimizer_elapsed_seconds": fitted_fold["optimizer_elapsed_seconds"],
            }
        )
        print(
            f"  non-tracking fold {fold}/{n_folds} finished; "
            f"NLL/obs={-fold_log_likelihood / fold_observations:.4f}; "
            f"{fitted_fold['optimizer_nfev']} evals in "
            f"{fitted_fold['optimizer_elapsed_seconds']:.2f}s"
        )

    full_expected, full_variance = _sensory_outputs_full_fit(model)
    full_t, full_n, full_score = _nontracking_log_emissions(
        data, full_expected, full_variance, screen_area
    )
    full_theta, full_optimizer = _fit_nontracking_rows(
        model,
        np.arange(n_trials),
        full_t,
        full_n,
        full_score,
        difficulty,
        initial_tracking_probability,
        rate_bounds,
        difficulty_slope_bounds,
        maxiter,
    )
    hard = np.full(smoothed.shape, np.nan)
    observed = np.asarray(data["mask"], dtype=bool)
    hard[observed & (smoothed >= hard_probability_threshold)] = 1.0
    hard[observed & (smoothed <= 1.0 - hard_probability_threshold)] = 0.0
    cv_nll = -total_log_likelihood / total_observations
    baseline_nll = float(model["cv_metrics"]["nll_per_obs"])
    return {
        "schema": "one-target-sm-nontracking-hmm-cv-v1",
        "sensory_model": model,
        "difficulty": difficulty,
        "fold_results": fold_results,
        "full_theta": full_theta,
        "full_optimizer_success": bool(full_optimizer.success),
        "cv_predictive_tracking": predictive,
        "cv_filtered_tracking": filtered,
        "cv_smoothed_tracking": smoothed,
        "cv_hard_tracking": hard,
        "cv_observation_mask": observed,
        "cv_metrics": {
            "n_observations": total_observations,
            "nll_per_observation": cv_nll,
            "single_state_nll_per_observation": baseline_nll,
            "nll_improvement_per_observation": baseline_nll - cv_nll,
            "mean_nontracking_probability": float(
                np.nanmean((1.0 - smoothed)[observed])
            ),
            "confident_tracking_fraction": float(
                np.mean(smoothed[observed] >= hard_probability_threshold)
            ),
            "confident_nontracking_fraction": float(
                np.mean(smoothed[observed] <= 1.0 - hard_probability_threshold)
            ),
        },
        "config": {
            "initial_tracking_probability": initial_tracking_probability,
            "rate_bounds": tuple(rate_bounds),
            "difficulty_slope_bounds": tuple(difficulty_slope_bounds),
            "hard_probability_threshold": hard_probability_threshold,
            "screen_area": screen_area,
            "maxiter": int(maxiter),
            "n_jobs": n_jobs,
            "difficulty_constraint": (
                "higher background/lower visibility cannot increase acquisition "
                "or decrease loss"
            ),
        },
    }


def _nontracking_condition_table(model):
    conditions = model["sensory_model"]["conditions"]
    difficulty = model["difficulty"]
    rows = []
    for index, condition in enumerate(conditions):
        acquisition_values = []
        loss_values = []
        occupancy_values = []
        condition_rows = np.flatnonzero(
            model["sensory_model"]["condition_for_row"] == index
        )
        observed = model["cv_observation_mask"][condition_rows]
        occupancy_values.append(float(np.nanmean(
            1.0 - model["cv_smoothed_tracking"][condition_rows][observed]
        )))
        for result in model["fold_results"]:
            acquisition, loss = _nontracking_hazards(
                result["theta"],
                np.asarray([difficulty["condition_background"][index]]),
                np.asarray([difficulty["condition_visibility"][index]]),
            )
            acquisition_values.append(float(acquisition[0]))
            loss_values.append(float(loss[0]))
        rows.append(
            {
                "condition": condition["index"],
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "acquisitionRate_mean_per_s": np.mean(acquisition_values),
                "acquisitionRate_sd": np.std(acquisition_values, ddof=1),
                "lossRate_mean_per_s": np.mean(loss_values),
                "lossRate_sd": np.std(loss_values, ddof=1),
                "meanNontrackingProbability": occupancy_values[0],
                "impliedNontrackingDuration_s": 1.0 / np.mean(acquisition_values),
                "impliedTrackingDuration_s": 1.0 / np.mean(loss_values),
            }
        )
    return pd.DataFrame(rows)


def summarize_sm_nontracking(model):
    table = _nontracking_condition_table(model)
    metrics = model["cv_metrics"]
    theta = np.asarray([result["theta"] for result in model["fold_results"]])
    print("Tracking/non-tracking HMM with sign-constrained difficulty effects")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "difficulty slopes (mean +/- SD): "
        f"acquire bg={theta[:, 1].mean():.3f}+/-{theta[:, 1].std(ddof=1):.3f}, "
        f"vis={theta[:, 2].mean():.3f}+/-{theta[:, 2].std(ddof=1):.3f}; "
        f"lose bg={theta[:, 4].mean():.3f}+/-{theta[:, 4].std(ddof=1):.3f}, "
        f"vis={theta[:, 5].mean():.3f}+/-{theta[:, 5].std(ddof=1):.3f}"
    )
    print(
        f"held-out NLL/obs={metrics['nll_per_observation']:.4f}; "
        f"single-state={metrics['single_state_nll_per_observation']:.4f}; "
        f"improvement={metrics['nll_improvement_per_observation']:+.5f}"
    )
    print(
        f"mean P(non-tracking)={metrics['mean_nontracking_probability']:.3f}; "
        f"confident tracking/non-tracking fractions="
        f"{metrics['confident_tracking_fraction']:.3f}/"
        f"{metrics['confident_nontracking_fraction']:.3f}"
    )
    return table


def plot_sm_nontracking_params(model):
    table = _nontracking_condition_table(model)
    labels = [
        f"bg={row.backgroundNoiseLvl:g}\nvis={row.targetVisibility:g}"
        for row in table.itertuples()
    ]
    positions = np.arange(len(table))
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    axes[0].errorbar(
        positions, table["acquisitionRate_mean_per_s"],
        yerr=table["acquisitionRate_sd"], fmt="o-", capsize=4,
        color="#59a14f",
    )
    axes[0].set_title("Acquisition rate")
    axes[0].set_ylabel("rate (1/s)")
    axes[1].errorbar(
        positions, table["lossRate_mean_per_s"],
        yerr=table["lossRate_sd"], fmt="o-", capsize=4,
        color="#e15759",
    )
    axes[1].set_title("Loss rate")
    axes[1].set_ylabel("rate (1/s)")
    axes[2].plot(
        positions, table["meanNontrackingProbability"], "o-", color="#4c78a8"
    )
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Held-out non-tracking occupancy")
    axes[2].set_ylabel("mean smoothed P(N)")
    for axis in axes:
        axis.set_xticks(positions, labels)
        axis.grid(alpha=0.2)
    return figure, axes


def plot_sm_nontracking_trial(trial_no, model):
    sensory_model = model["sensory_model"]
    data = sensory_model["data"]
    matches = np.flatnonzero(data["trial_idx"] == int(trial_no))
    if not matches.size:
        raise ValueError(f"Trial {trial_no} is not retained")
    row = int(matches[0])
    time = data["t_rel"][row]
    figure, axes = plt.subplots(
        3, 1, figsize=(11, 8), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1, 0.75]},
    )
    for coordinate, axis in enumerate(axes[:2]):
        axis.plot(time, data["target"][row, :, coordinate], color="#f28e2b", lw=2, label="target")
        axis.plot(time, data["gaze"][row, :, coordinate], color="#2ca02c", lw=1.1, alpha=0.8, label="gaze")
        prediction = model.get("cv_expected", sensory_model["cv_expected"])
        axis.plot(time, prediction[row, :, coordinate], color="#6f4e9c", ls="--", lw=1.8, label="sensory prediction")
        axis.set_ylabel(f"{'xy'[coordinate]} ({data['position_unit']})")
        axis.grid(alpha=0.2)
    axes[0].legend(ncol=3)
    axes[2].plot(time, model["cv_predictive_tracking"][row], color="0.5", ls=":", label="predictive P(T)")
    axes[2].plot(time, model["cv_filtered_tracking"][row], color="#4c78a8", lw=1.4, label="filtered P(T)")
    axes[2].plot(time, model["cv_smoothed_tracking"][row], color="#e15759", lw=1.8, label="smoothed P(T)")
    threshold = model["config"]["hard_probability_threshold"]
    axes[2].axhline(threshold, color="0.4", ls="--", lw=0.8)
    axes[2].axhline(1.0 - threshold, color="0.4", ls="--", lw=0.8)
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].set_ylabel("P(tracking)")
    axes[2].set_xlabel("time from trial start (s)")
    axes[2].legend(ncol=3)
    axes[2].grid(alpha=0.2)
    fold = int(sensory_model["fold_for_row"][row])
    figure.suptitle(f"Tracking-state inference: trial {trial_no}, held-out fold {fold}")
    return figure, axes


def _joint_sensory_outputs(
    model,
    rows,
    sensory_sd,
    beta_velocity,
    sigma_motor,
    latency_seconds,
):
    """Evaluate one sensory parameter set, preserving original row alignment."""
    data = model["data"]
    rows = np.asarray(rows, dtype=int)
    expected = np.full_like(data["target"], np.nan)
    sensory_variance = np.full(data["mask"].shape, np.nan)
    total_variance = np.full(data["mask"].shape, np.nan)
    score = np.zeros(data["mask"].shape, dtype=bool)
    condition_for_row = np.asarray(model["condition_for_row"], dtype=int)
    for condition_index in range(len(model["conditions"])):
        condition_rows = rows[condition_for_row[rows] == condition_index]
        if not condition_rows.size:
            continue
        stats = _sensory_stats(
            data,
            condition_rows,
            sensory_sd[condition_index],
            beta_velocity,
            sigma_motor,
            model["motion"]["process_q"],
            model["speed_normalized"],
            model["motion"]["median_dt"],
            model["config"]["initial_sensory_sd"],
            latency_seconds,
        )
        expected[condition_rows] = stats["expected"]
        sensory_variance[condition_rows] = stats["sensory_variance"]
        total_variance[condition_rows] = stats["total_variance"]
        score[condition_rows] = stats["score"]
    return expected, sensory_variance, total_variance, score


def _fit_joint_sensory_rows(
    model,
    rows,
    tracking_probability,
    initial_sensory_sd,
    initial_beta_velocity,
    initial_sigma_motor,
    latency_seconds,
    maxiter,
    fit_sensorimotor_latency=False,
    sensorimotor_latency_bounds_seconds=(0.06, 0.2),
):
    """Posterior-weighted tracked-state emission and optional delay update."""
    rows = np.asarray(rows, dtype=int)
    n_conditions = len(model["conditions"])
    sensory_bounds = tuple(model["config"]["sensory_sd_bounds"])
    beta_bounds = tuple(model["config"]["beta_velocity_bounds"])
    sigma_bounds = tuple(model["config"]["sigma_bounds"])
    x0 = np.r_[
        np.log(np.asarray(initial_sensory_sd, dtype=float)),
        float(initial_beta_velocity),
        np.log(float(initial_sigma_motor)),
    ]
    bounds = (
        [tuple(np.log(sensory_bounds))] * n_conditions
        + [beta_bounds, tuple(np.log(sigma_bounds))]
    )
    if fit_sensorimotor_latency:
        x0 = np.r_[x0, float(latency_seconds)]
        bounds = bounds + [tuple(sensorimotor_latency_bounds_seconds)]
    x0 = np.asarray([
        np.clip(value, lower, upper)
        for value, (lower, upper) in zip(x0, bounds)
    ])

    def unpack(theta):
        fitted_latency_seconds = (
            float(theta[n_conditions + 2])
            if fit_sensorimotor_latency else float(latency_seconds)
        )
        return (
            np.exp(theta[:n_conditions]),
            float(theta[n_conditions]),
            float(np.exp(theta[n_conditions + 1])),
            fitted_latency_seconds,
        )

    def objective(theta):
        sensory_sd, beta_velocity, sigma_motor, fitted_latency_seconds = unpack(theta)
        expected, _, total_variance, score = _joint_sensory_outputs(
            model,
            rows,
            sensory_sd,
            beta_velocity,
            sigma_motor,
            fitted_latency_seconds,
        )
        weights = np.asarray(tracking_probability, dtype=float)
        valid = score & np.isfinite(weights) & (weights > 0.0)
        weight_sum = float(np.sum(weights[valid]))
        if weight_sum <= 0.0:
            return np.inf
        residual = model["data"]["gaze"] - expected
        squared_distance = np.sum(residual * residual, axis=2)
        values = (
            np.log(2.0 * np.pi * total_variance[valid])
            + squared_distance[valid] / (2.0 * total_variance[valid])
        )
        return float(np.sum(weights[valid] * values) / weight_sum)

    started = perf_counter()
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-9},
    )
    result.elapsed_seconds = float(perf_counter() - started)
    sensory_sd, beta_velocity, sigma_motor, fitted_latency_seconds = unpack(result.x)
    return (
        sensory_sd, beta_velocity, sigma_motor, fitted_latency_seconds, result
    )


def _infer_joint_rows(
    model,
    rows,
    log_emission_tracked,
    log_emission_nontracking,
    theta,
    difficulty,
    initial_tracking_probability,
):
    data = model["data"]
    rows = np.asarray(rows, dtype=int)
    shape = data["mask"].shape
    predictive = np.full(shape, np.nan)
    filtered = np.full(shape, np.nan)
    smoothed = np.full(shape, np.nan)
    acquisition, loss = _nontracking_hazards(
        theta,
        difficulty["row_background"],
        difficulty["row_visibility"],
    )
    log_likelihood = 0.0
    fallback_dt = float(model["motion"]["median_dt"])
    for row in rows:
        prior, filt, smooth, trial_log_likelihood = _infer_nontracking_trial(
            log_emission_tracked[row],
            log_emission_nontracking[row],
            data["t_rel"][row],
            acquisition[row],
            loss[row],
            initial_tracking_probability,
            fallback_dt,
        )
        predictive[row] = prior
        filtered[row] = filt
        smoothed[row] = smooth
        log_likelihood += trial_log_likelihood
    return predictive, filtered, smoothed, float(log_likelihood)


def _joint_parameter_start(sensory_model, tracking_model, fold=None):
    if fold is None:
        fits = sensory_model["full_fits"]
        beta = sensory_model["full_beta_velocity"]
        sigma = sensory_model["full_sigma_motor"]
        latency_seconds = _full_sensorimotor_latency_ms(sensory_model) / 1000.0
        theta = tracking_model["full_theta"]
    else:
        sensory_result = sensory_model["fold_results"][int(fold) - 1]
        fits = sensory_result["condition_fits"]
        beta = sensory_result["beta_velocity"]
        sigma = sensory_result["sigma_motor"]
        latency_seconds = _fold_sensorimotor_latency_ms(sensory_result) / 1000.0
        theta = tracking_model["fold_results"][int(fold) - 1]["theta"]
    sensory_sd = np.full(len(sensory_model["conditions"]), np.nan)
    for fit in fits:
        sensory_sd[int(fit["condition_index"]) - 1] = fit["sensory_sd_zero_speed"]
    if not np.all(np.isfinite(sensory_sd)):
        raise ValueError("Could not resolve all condition sensory warm starts")
    return sensory_sd, float(beta), float(sigma), float(latency_seconds), np.asarray(theta, dtype=float)


def _fit_joint_blocks(
    sensory_model,
    rows,
    difficulty,
    screen_area,
    initial_tracking_probability,
    rate_bounds,
    difficulty_slope_bounds,
    sensory_sd,
    beta_velocity,
    sigma_motor,
    latency_seconds,
    theta,
    block_cycles,
    sensory_maxiter,
    transition_maxiter,
    tolerance,
    progress_label,
    nontracking_emission_model=None,
    fit_sensorimotor_latency=False,
    sensorimotor_latency_bounds_seconds=(0.06, 0.2),
):
    rows = np.asarray(rows, dtype=int)
    history = []
    previous_nll = np.inf
    for cycle in range(1, int(block_cycles) + 1):
        expected, _, total_variance, score = _joint_sensory_outputs(
            sensory_model, rows, sensory_sd, beta_velocity, sigma_motor,
            latency_seconds,
        )
        tracked, nontracking, _ = _joint_log_emissions(
            sensory_model["data"], expected, total_variance, screen_area,
            nontracking_emission_model,
        )
        _, _, tracking_probability, _ = _infer_joint_rows(
            sensory_model, rows, tracked, nontracking, theta, difficulty,
            initial_tracking_probability,
        )
        (
            sensory_sd,
            beta_velocity,
            sigma_motor,
            latency_seconds,
            sensory_optimizer,
        ) = (
            _fit_joint_sensory_rows(
                sensory_model,
                rows,
                tracking_probability,
                sensory_sd,
                beta_velocity,
                sigma_motor,
                latency_seconds,
                sensory_maxiter,
                fit_sensorimotor_latency,
                sensorimotor_latency_bounds_seconds,
            )
        )
        expected, sensory_variance, total_variance, score = (
            _joint_sensory_outputs(
                sensory_model, rows, sensory_sd, beta_velocity, sigma_motor,
                latency_seconds,
            )
        )
        tracked, nontracking, score = _joint_log_emissions(
            sensory_model["data"], expected, total_variance, screen_area,
            nontracking_emission_model,
        )
        theta, transition_optimizer = _fit_nontracking_rows(
            sensory_model,
            rows,
            tracked,
            nontracking,
            score,
            difficulty,
            initial_tracking_probability,
            rate_bounds,
            difficulty_slope_bounds,
            transition_maxiter,
            x0=theta,
        )
        nll_sum, n_observations = _nontracking_nll_accelerated(
            np.asarray(tracked, dtype=np.float64),
            np.asarray(nontracking, dtype=np.float64),
            np.asarray(score, dtype=np.bool_),
            np.asarray(sensory_model["data"]["t_rel"], dtype=np.float64),
            rows.astype(np.int64),
            np.asarray(difficulty["row_background"], dtype=np.float64),
            np.asarray(difficulty["row_visibility"], dtype=np.float64),
            np.asarray(theta, dtype=np.float64),
            float(initial_tracking_probability),
            float(sensory_model["motion"]["median_dt"]),
        )
        nll = float(nll_sum / n_observations)
        improvement = previous_nll - nll
        history.append({
            "cycle": cycle,
            "train_nll_per_observation": nll,
            "improvement": improvement,
            "sensory_sd": np.asarray(sensory_sd, dtype=float).copy(),
            "beta_velocity": float(beta_velocity),
            "sigma_motor": float(sigma_motor),
            "sensorimotor_latency_ms": 1000.0 * float(latency_seconds),
            "theta": np.asarray(theta, dtype=float).copy(),
            "sensory_optimizer_success": bool(sensory_optimizer.success),
            "sensory_optimizer_nfev": int(sensory_optimizer.nfev),
            "transition_optimizer_success": bool(transition_optimizer.success),
            "transition_optimizer_nfev": int(transition_optimizer.nfev),
        })
        if progress_label is not None:
            print(
                f"    {progress_label} block {cycle}/{block_cycles}: "
                f"NLL/obs={nll:.5f}, sigma={sigma_motor:.3f}, "
                f"beta={beta_velocity:.3f}, "
                f"delay={1000.0 * latency_seconds:.1f} ms"
            )
        if np.isfinite(previous_nll) and improvement >= 0.0 and improvement < tolerance:
            break
        previous_nll = nll
    return {
        "sensory_sd": np.asarray(sensory_sd, dtype=float),
        "beta_velocity": float(beta_velocity),
        "sigma_motor": float(sigma_motor),
        "sensorimotor_latency_seconds": float(latency_seconds),
        "latency_seconds": float(latency_seconds),
        "theta": np.asarray(theta, dtype=float),
        "history": history,
    }


def _fit_joint_fold(
    fold_index,
    sensory_model,
    tracking_model,
    difficulty,
    screen_area,
    initial_tracking_probability,
    rate_bounds,
    difficulty_slope_bounds,
    block_cycles,
    sensory_maxiter,
    transition_maxiter,
    tolerance,
    nontracking_emission_model,
    show_block_progress,
    fit_sensorimotor_latency,
    sensorimotor_latency_bounds_seconds,
):
    fold = int(fold_index) + 1
    train_rows = np.flatnonzero(sensory_model["fold_for_row"] != fold)
    test_rows = np.flatnonzero(sensory_model["fold_for_row"] == fold)
    sensory_sd, beta, sigma, latency_seconds, theta = _joint_parameter_start(
        sensory_model, tracking_model, fold
    )
    fitted = _fit_joint_blocks(
        sensory_model,
        train_rows,
        difficulty,
        screen_area,
        initial_tracking_probability,
        rate_bounds,
        difficulty_slope_bounds,
        sensory_sd,
        beta,
        sigma,
        latency_seconds,
        theta,
        block_cycles,
        sensory_maxiter,
        transition_maxiter,
        tolerance,
        f"fold {fold}" if show_block_progress else None,
        nontracking_emission_model,
        fit_sensorimotor_latency,
        sensorimotor_latency_bounds_seconds,
    )
    return {
        "fold_index": int(fold_index),
        "train_rows": train_rows,
        "test_rows": test_rows,
        "fitted": fitted,
    }


def fit_sm_joint_nontracking(
    tracking_model,
    *,
    block_cycles=4,
    sensory_maxiter=80,
    transition_maxiter=120,
    tolerance=1e-4,
    fit_full=True,
    n_jobs=1,
    refit_sensorimotor_latency=False,
    sensorimotor_latency_bounds_ms=None,
    _nontracking_emission_model=None,
):
    """Jointly fit sensory emissions and T/N transitions.

    Each outer training fold starts from the staged sensory and non-tracking
    fits. Block-coordinate generalized EM alternates a smoothed-state-weighted
    tracked emission update with a constrained transition update. No held-out
    samples enter either update. By default the existing fold-specific
    sensorimotor latency is fixed; set refit_sensorimotor_latency=True to
    include it in each posterior-weighted sensory block.
    Independent outer-fold block fits run concurrently when n_jobs != 1. The
    optional full-data block fit runs once afterward.
    """
    if "sensory_model" not in tracking_model:
        raise TypeError("tracking_model must be returned by fit_sm_nontracking")
    sensory_model = tracking_model["sensory_model"]
    data = sensory_model["data"]
    difficulty = tracking_model["difficulty"]
    config = tracking_model["config"]
    screen_area = float(config["screen_area"])
    initial_tracking_probability = float(config["initial_tracking_probability"])
    rate_bounds = tuple(config["rate_bounds"])
    difficulty_slope_bounds = tuple(config["difficulty_slope_bounds"])
    hard_threshold = float(config["hard_probability_threshold"])
    n_jobs = _validate_n_jobs(n_jobs)
    refit_sensorimotor_latency = bool(refit_sensorimotor_latency)
    if sensorimotor_latency_bounds_ms is None:
        sensorimotor_latency_bounds_ms = sensory_model["config"].get(
            "sensorimotor_latency_bounds_ms",
            sensory_model["config"].get("latency_bounds_ms", (60.0, 200.0)),
        )
    sensorimotor_latency_bounds_ms = tuple(
        float(value) for value in sensorimotor_latency_bounds_ms
    )
    if (
        len(sensorimotor_latency_bounds_ms) != 2
        or sensorimotor_latency_bounds_ms[0] < 0.0
        or sensorimotor_latency_bounds_ms[1]
        <= sensorimotor_latency_bounds_ms[0]
    ):
        raise ValueError(
            "sensorimotor_latency_bounds_ms must be an increasing "
            "nonnegative pair"
        )
    sensorimotor_latency_bounds_seconds = tuple(
        value / 1000.0 for value in sensorimotor_latency_bounds_ms
    )
    n_folds = int(sensory_model["config"]["n_folds"])
    n_trials, n_time = data["mask"].shape
    cv_expected = np.full_like(data["target"], np.nan)
    cv_sensory_variance = np.full((n_trials, n_time), np.nan)
    cv_total_variance = np.full((n_trials, n_time), np.nan)
    predictive = np.full((n_trials, n_time), np.nan)
    filtered = np.full((n_trials, n_time), np.nan)
    smoothed = np.full((n_trials, n_time), np.nan)
    cv_score = np.zeros((n_trials, n_time), dtype=bool)
    fold_results = []
    total_log_likelihood = 0.0
    total_observations = 0

    emission_kind = (
        "uniform" if _nontracking_emission_model is None
        else _nontracking_emission_model.get("kind", "unknown")
    )
    print(
        f"Joint sensory + tracking-state fit ({emission_kind} non-tracking); "
        f"sensorimotor latency "
        f"{'refitted' if refit_sensorimotor_latency else 'fixed'}; "
        f"n_jobs={n_jobs}"
    )
    fitted_folds = _run_fold_jobs(
        _fit_joint_fold,
        n_folds,
        (
            sensory_model,
            tracking_model,
            difficulty,
            screen_area,
            initial_tracking_probability,
            rate_bounds,
            difficulty_slope_bounds,
            block_cycles,
            sensory_maxiter,
            transition_maxiter,
            tolerance,
            _nontracking_emission_model,
            n_jobs == 1,
            refit_sensorimotor_latency,
            sensorimotor_latency_bounds_seconds,
        ),
        n_jobs,
    )
    for fitted_fold in fitted_folds:
        fold = fitted_fold["fold_index"] + 1
        train_rows = fitted_fold["train_rows"]
        test_rows = fitted_fold["test_rows"]
        fitted = fitted_fold["fitted"]
        test_expected, test_sensory_variance, test_total_variance, _ = (
            _joint_sensory_outputs(
                sensory_model,
                test_rows,
                fitted["sensory_sd"],
                fitted["beta_velocity"],
                fitted["sigma_motor"],
                fitted["latency_seconds"],
            )
        )
        test_tracked, test_nontracking, test_score = _joint_log_emissions(
            data, test_expected, test_total_variance, screen_area,
            _nontracking_emission_model,
        )
        prior, filt, smooth, fold_log_likelihood = _infer_joint_rows(
            sensory_model,
            test_rows,
            test_tracked,
            test_nontracking,
            fitted["theta"],
            difficulty,
            initial_tracking_probability,
        )
        cv_expected[test_rows] = test_expected[test_rows]
        cv_sensory_variance[test_rows] = test_sensory_variance[test_rows]
        cv_total_variance[test_rows] = test_total_variance[test_rows]
        cv_score[test_rows] = test_score[test_rows]
        predictive[test_rows] = prior[test_rows]
        filtered[test_rows] = filt[test_rows]
        smoothed[test_rows] = smooth[test_rows]
        fold_observations = int(np.sum(test_score[test_rows]))
        total_log_likelihood += fold_log_likelihood
        total_observations += fold_observations
        condition_fits = []
        for index, condition in enumerate(sensory_model["conditions"]):
            condition_fits.append({
                "condition_index": int(condition["index"]),
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "sensory_sd_zero_speed": float(fitted["sensory_sd"][index]),
            })
        fold_results.append({
            "fold": fold,
            "theta": fitted["theta"],
            "beta_velocity": fitted["beta_velocity"],
            "sigma_motor": fitted["sigma_motor"],
            "sensorimotor_latency_ms": 1000.0 * fitted["latency_seconds"],
            "sensory_latency_ms": 1000.0 * fitted["latency_seconds"],
            "condition_fits": condition_fits,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "history": fitted["history"],
            "test_log_likelihood": fold_log_likelihood,
            "test_n_observations": fold_observations,
            "test_nll_per_observation": -fold_log_likelihood / fold_observations,
        })
        print(
            f"  joint fold {fold}/{n_folds} held-out NLL/obs="
            f"{-fold_log_likelihood / fold_observations:.5f}; "
            f"sensorimotor latency="
            f"{1000.0 * fitted['latency_seconds']:.1f} ms"
        )

    full_result = None
    if fit_full:
        sensory_sd, beta, sigma, latency_seconds, theta = (
            _joint_parameter_start(sensory_model, tracking_model, None)
        )
        full_result = _fit_joint_blocks(
            sensory_model,
            np.arange(n_trials),
            difficulty,
            screen_area,
            initial_tracking_probability,
            rate_bounds,
            difficulty_slope_bounds,
            sensory_sd,
            beta,
            sigma,
            latency_seconds,
            theta,
            block_cycles,
            sensory_maxiter,
            transition_maxiter,
            tolerance,
            "full fit",
            _nontracking_emission_model,
            refit_sensorimotor_latency,
            sensorimotor_latency_bounds_seconds,
        )

    hard = np.full(smoothed.shape, np.nan)
    hard[cv_score & (smoothed >= hard_threshold)] = 1.0
    hard[cv_score & (smoothed <= 1.0 - hard_threshold)] = 0.0
    cv_nll = float(-total_log_likelihood / total_observations)
    staged_nll = float(tracking_model["cv_metrics"]["nll_per_observation"])
    latency_before = np.asarray([
        _fold_sensorimotor_latency_ms(result)
        for result in sensory_model["fold_results"]
    ])
    latency_after = np.asarray([
        _fold_sensorimotor_latency_ms(result) for result in fold_results
    ])
    if (
        not refit_sensorimotor_latency
        and not np.array_equal(latency_before, latency_after)
    ):
        raise RuntimeError(
            "Joint fit unexpectedly changed a fixed sensorimotor latency"
        )
    if (
        not refit_sensorimotor_latency
        and full_result is not None
        and not np.isclose(
        1000.0 * full_result["latency_seconds"],
        _full_sensorimotor_latency_ms(sensory_model),
        rtol=0.0,
        atol=0.0,
        )
    ):
        raise RuntimeError(
            "Joint full-data fit unexpectedly changed fixed sensorimotor latency"
        )
    return {
        "schema": "one-target-sm-joint-nontracking-hmm-cv-v1",
        "sensory_model": sensory_model,
        "staged_tracking_model": tracking_model,
        "difficulty": difficulty,
        "fold_results": fold_results,
        "full_fit": full_result,
        "full_theta": None if full_result is None else full_result["theta"],
        "cv_expected": cv_expected,
        "cv_sensory_variance": cv_sensory_variance,
        "cv_total_variance": cv_total_variance,
        "cv_predictive_tracking": predictive,
        "cv_filtered_tracking": filtered,
        "cv_smoothed_tracking": smoothed,
        "cv_hard_tracking": hard,
        "cv_observation_mask": cv_score,
        "cv_metrics": {
            "n_observations": total_observations,
            "nll_per_observation": cv_nll,
            "staged_nll_per_observation": staged_nll,
            "nll_improvement_over_staged": staged_nll - cv_nll,
            "single_state_nll_per_observation": float(
                sensory_model["cv_metrics"]["nll_per_obs"]
            ),
            "mean_nontracking_probability": float(
                np.nanmean((1.0 - smoothed)[cv_score])
            ),
            "confident_tracking_fraction": float(
                np.mean(smoothed[cv_score] >= hard_threshold)
            ),
            "confident_nontracking_fraction": float(
                np.mean(smoothed[cv_score] <= 1.0 - hard_threshold)
            ),
        },
        "config": {
            **config,
            "block_cycles": int(block_cycles),
            "sensory_maxiter": int(sensory_maxiter),
            "transition_maxiter": int(transition_maxiter),
            "tolerance": float(tolerance),
            "fit_full": bool(fit_full),
            "n_jobs": n_jobs,
            "refit_sensorimotor_latency": refit_sensorimotor_latency,
            "sensorimotor_latency_bounds_ms": sensorimotor_latency_bounds_ms,
            "latency_refit": refit_sensorimotor_latency,
            "nontracking_emission": emission_kind,
        },
        "nontracking_emission_model": _nontracking_emission_model,
    }


def fit_sm_joint_distance_gated_nontracking(
    tracking_model,
    *,
    exclusion_radius=2.5,
    transition_width=0.5,
    near_target_floor=0.01,
    integration_step=0.2,
    **joint_fit_kwargs,
):
    """Joint HMM whose N state is suppressed near the predicted target.

    The unnormalized non-tracking density is a uniform density multiplied by
    a soft radial gate. Its screen-truncated normalizer is precomputed on a
    regular grid, including edge effects, and bilinearly interpolated at each
    predicted target position. Gate parameters are fixed during fitting.
    """
    if "sensory_model" not in tracking_model:
        raise TypeError("tracking_model must be returned by fit_sm_nontracking")
    sensory_model = tracking_model["sensory_model"]
    gate = _make_distance_gate(
        sensory_model["data"],
        exclusion_radius,
        transition_width,
        near_target_floor,
        integration_step,
    )
    model = fit_sm_joint_nontracking(
        tracking_model,
        _nontracking_emission_model=gate,
        **joint_fit_kwargs,
    )
    model["schema"] = "one-target-sm-joint-distance-gated-nontracking-hmm-cv-v1"
    return model


def compare_sm_joint_nontracking(uniform_model, distance_gated_model):
    """Compare held-out metrics for joint uniform and distance-gated HMMs."""
    if uniform_model["config"].get("nontracking_emission") != "uniform":
        raise ValueError("uniform_model does not use the uniform N emission")
    if distance_gated_model["config"].get("nontracking_emission") != "distance-gated":
        raise ValueError("distance_gated_model does not use the distance-gated N emission")
    if not np.array_equal(
        uniform_model["sensory_model"]["fold_for_row"],
        distance_gated_model["sensory_model"]["fold_for_row"],
    ):
        raise ValueError("Models must use identical held-out folds")
    rows = []
    for label, model in (
        ("uniform", uniform_model),
        ("distance-gated", distance_gated_model),
    ):
        metrics = model["cv_metrics"]
        rows.append({
            "nontrackingEmission": label,
            "heldoutNLLperObs": metrics["nll_per_observation"],
            "meanPnontracking": metrics["mean_nontracking_probability"],
            "confidentTrackingFraction": metrics["confident_tracking_fraction"],
            "confidentNontrackingFraction": metrics["confident_nontracking_fraction"],
            "meanSigmaMotor": np.mean([
                result["sigma_motor"] for result in model["fold_results"]
            ]),
            "meanBetaVelocity": np.mean([
                result["beta_velocity"] for result in model["fold_results"]
            ]),
        })
    table = pd.DataFrame(rows)
    uniform_nll = float(table.loc[0, "heldoutNLLperObs"])
    gated_nll = float(table.loc[1, "heldoutNLLperObs"])
    print("Joint non-tracking emission comparison (same held-out folds)")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "held-out NLL improvement in favor of distance-gated: "
        f"{uniform_nll - gated_nll:+.5f} per observation"
    )
    gate = distance_gated_model["nontracking_emission_model"]
    print(
        "distance gate: "
        f"radius={gate['exclusion_radius']:.2f}, "
        f"width={gate['transition_width']:.2f}, "
        f"near-target floor={gate['near_target_floor']:.3f}"
    )
    return table


def plot_sm_joint_fit_comparison(uniform_model, distance_gated_model):
    """Compare held-out fit and inferred N occupancy for two joint HMMs."""
    if not np.array_equal(
        uniform_model["sensory_model"]["fold_for_row"],
        distance_gated_model["sensory_model"]["fold_for_row"],
    ):
        raise ValueError("Models must use identical held-out folds")
    labels = ["uniform", "distance-gated"]
    colors = ["0.45", "#6f4e9c"]
    uniform_nll = np.asarray([
        item["test_nll_per_observation"] for item in uniform_model["fold_results"]
    ])
    gated_nll = np.asarray([
        item["test_nll_per_observation"]
        for item in distance_gated_model["fold_results"]
    ])
    sensory = uniform_model["sensory_model"]
    conditions = sensory["conditions"]
    occupancy = np.zeros((2, len(conditions)))
    for model_index, model in enumerate((uniform_model, distance_gated_model)):
        for condition_index in range(len(conditions)):
            rows = np.flatnonzero(sensory["condition_for_row"] == condition_index)
            valid = model["cv_observation_mask"][rows]
            occupancy[model_index, condition_index] = np.nanmean(
                1.0 - model["cv_smoothed_tracking"][rows][valid]
            )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for fold_index in range(len(uniform_nll)):
        axes[0].plot(
            [0, 1], [uniform_nll[fold_index], gated_nll[fold_index]],
            color="0.75", marker="o", lw=1,
        )
    axes[0].scatter(
        [0, 1], [uniform_nll.mean(), gated_nll.mean()],
        color=colors, s=70, zorder=3, edgecolor="black", label="fold mean",
    )
    axes[0].set_xticks([0, 1], labels)
    axes[0].set_ylabel("held-out NLL per observation")
    axes[0].set_title("Paired outer-fold fit (lower is better)")
    axes[0].legend()
    positions = np.arange(len(conditions))
    condition_labels = [
        f"bg={item['backgroundNoiseLvl']:g}\nvis={item['targetVisibility']:g}"
        for item in conditions
    ]
    for model_index, (label, color) in enumerate(zip(labels, colors)):
        axes[1].plot(
            positions, occupancy[model_index], marker="o", color=color,
            label=label,
        )
    axes[1].set_xticks(positions, condition_labels)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("held-out mean smoothed P(N)")
    axes[1].set_title("Non-tracking occupancy by condition")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    return figure, axes


def compare_sm_joint_parameters(uniform_model, distance_gated_model):
    """Print fold-level parameter comparisons for uniform and gated HMMs."""
    if not np.array_equal(
        uniform_model["sensory_model"]["fold_for_row"],
        distance_gated_model["sensory_model"]["fold_for_row"],
    ):
        raise ValueError("Models must use identical held-out folds")
    sensory = uniform_model["sensory_model"]
    global_rows = []
    condition_rows = []
    theta_names = (
        "logAcquireBaseline", "acquireBgSlope", "acquireVisSlope",
        "logLossBaseline", "lossBgSlope", "lossVisSlope",
    )
    for label, model in (
        ("uniform", uniform_model),
        ("distance-gated", distance_gated_model),
    ):
        theta = np.asarray([item["theta"] for item in model["fold_results"]])
        beta = np.asarray([item["beta_velocity"] for item in model["fold_results"]])
        sigma = np.asarray([item["sigma_motor"] for item in model["fold_results"]])
        latency = np.asarray([
            _fold_sensorimotor_latency_ms(item)
            for item in model["fold_results"]
        ])
        global_row = {
            "model": label,
            "betaVelocity_mean": beta.mean(),
            "betaVelocity_foldSD": beta.std(ddof=1),
            "sigmaMotor_mean": sigma.mean(),
            "sigmaMotor_foldSD": sigma.std(ddof=1),
            "sensorimotorLatencyMs_mean": latency.mean(),
            "sensorimotorLatencyMs_foldSD": latency.std(ddof=1),
        }
        for column, values in zip(theta_names, theta.T):
            global_row[f"{column}_mean"] = values.mean()
            global_row[f"{column}_foldSD"] = values.std(ddof=1)
        global_rows.append(global_row)
        condition_table = _nontracking_condition_table(model)
        for condition_index, condition in enumerate(sensory["conditions"]):
            sensory_sd = np.asarray([
                next(
                    fit["sensory_sd_zero_speed"]
                    for fit in result["condition_fits"]
                    if fit["condition_index"] == condition["index"]
                )
                for result in model["fold_results"]
            ])
            rates = condition_table.iloc[condition_index]
            condition_rows.append({
                "model": label,
                "condition": condition["index"],
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "sensorySD_mean": sensory_sd.mean(),
                "sensorySD_foldSD": sensory_sd.std(ddof=1),
                "acquisitionRate_mean": rates["acquisitionRate_mean_per_s"],
                "acquisitionRate_foldSD": rates["acquisitionRate_sd"],
                "lossRate_mean": rates["lossRate_mean_per_s"],
                "lossRate_foldSD": rates["lossRate_sd"],
            })
    global_table = pd.DataFrame(global_rows)
    condition_table = pd.DataFrame(condition_rows)
    print("Global parameter comparison (mean and SD across outer folds)")
    print(global_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nCondition-specific parameter comparison")
    print(condition_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return {"global": global_table, "by_condition": condition_table}


def plot_sm_joint_parameter_comparison(uniform_model, distance_gated_model):
    """Plot uniform-versus-gated sensory and transition estimates."""
    sensory = uniform_model["sensory_model"]
    conditions = sensory["conditions"]
    models = (uniform_model, distance_gated_model)
    labels = ("uniform", "distance-gated")
    colors = ("0.45", "#6f4e9c")
    positions = np.arange(len(conditions))
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)

    for model_index, (model, label, color) in enumerate(zip(models, labels, colors)):
        offset = -0.08 if model_index == 0 else 0.08
        sensory_sd = np.asarray([
            [fit["sensory_sd_zero_speed"] for fit in result["condition_fits"]]
            for result in model["fold_results"]
        ])
        condition_table = _nontracking_condition_table(model)
        for axis, mean_values, sd_values in (
            (axes[0, 0], sensory_sd.mean(axis=0), sensory_sd.std(axis=0, ddof=1)),
            (
                axes[0, 1],
                condition_table["acquisitionRate_mean_per_s"].to_numpy(),
                condition_table["acquisitionRate_sd"].to_numpy(),
            ),
            (
                axes[0, 2],
                condition_table["lossRate_mean_per_s"].to_numpy(),
                condition_table["lossRate_sd"].to_numpy(),
            ),
        ):
            axis.errorbar(
                positions + offset, mean_values, yerr=sd_values,
                fmt="o", capsize=3, color=color, label=label,
            )
        beta = np.asarray([item["beta_velocity"] for item in model["fold_results"]])
        sigma = np.asarray([item["sigma_motor"] for item in model["fold_results"]])
        latency = np.asarray([
            _fold_sensorimotor_latency_ms(item)
            for item in model["fold_results"]
        ])
        for axis, values in (
            (axes[1, 0], beta),
            (axes[1, 1], sigma),
            (axes[1, 2], latency),
        ):
            x = model_index
            axis.scatter(np.full(len(values), x), values, color=color, alpha=0.65)
            axis.errorbar(
                x, values.mean(), yerr=values.std(ddof=1), fmt="o",
                capsize=4, color=color,
            )

    condition_labels = [
        f"bg={item['backgroundNoiseLvl']:g}\nvis={item['targetVisibility']:g}"
        for item in conditions
    ]
    for axis in axes[0]:
        axis.set_xticks(positions, condition_labels)
        axis.legend()
    axes[0, 0].set_title("Zero-speed sensory SD")
    axes[0, 0].set_ylabel(sensory["data"]["position_unit"])
    axes[0, 1].set_title("Acquisition rate")
    axes[0, 1].set_ylabel("rate (1/s)")
    axes[0, 2].set_title("Loss rate")
    axes[0, 2].set_ylabel("rate (1/s)")
    axes[1, 0].set_xticks([0, 1], labels)
    axes[1, 0].set_title("Velocity dependence")
    axes[1, 0].set_ylabel("beta_velocity")
    axes[1, 1].set_xticks([0, 1], labels)
    axes[1, 1].set_title("Motor / tracking SD")
    axes[1, 1].set_ylabel(sensory["data"]["position_unit"])
    axes[1, 2].set_xticks([0, 1], labels)
    axes[1, 2].set_title("Sensorimotor latency")
    axes[1, 2].set_ylabel("latency (ms)")
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
    return figure, axes


def plot_sm_joint_nontracking_comparison(
    trial_no, uniform_model, distance_gated_model
):
    """Show how the distance gate changes N-state inference on one trial."""
    sensory_model = distance_gated_model["sensory_model"]
    data = sensory_model["data"]
    matches = np.flatnonzero(data["trial_idx"] == int(trial_no))
    if not matches.size:
        raise ValueError(f"Trial {trial_no} is not retained")
    row = int(matches[0])
    time = data["t_rel"][row]
    prediction = distance_gated_model["cv_expected"][row]
    distance = np.sqrt(np.sum((data["gaze"][row] - prediction) ** 2, axis=1))
    gate = distance_gated_model["nontracking_emission_model"]
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 5.8), sharex=True, constrained_layout=True
    )
    axes[0].plot(time, distance, color="0.25", lw=1.2, label="gaze-prediction distance")
    axes[0].axhline(
        gate["exclusion_radius"], color="#e15759", ls="--",
        label="gate radius",
    )
    axes[0].axhspan(
        0.0, gate["exclusion_radius"], color="#59a14f", alpha=0.10,
        label="N suppressed",
    )
    axes[0].set_ylabel(f"distance ({data['position_unit']})")
    axes[0].legend(ncol=3)
    axes[1].plot(
        time, 1.0 - uniform_model["cv_smoothed_tracking"][row],
        color="0.45", lw=1.4, label="uniform P(N)",
    )
    axes[1].plot(
        time, 1.0 - distance_gated_model["cv_smoothed_tracking"][row],
        color="#6f4e9c", lw=1.8, label="distance-gated P(N)",
    )
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel("smoothed P(non-tracking)")
    axes[1].set_xlabel("time from trial start (s)")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    fold = int(sensory_model["fold_for_row"][row])
    figure.suptitle(
        f"Non-tracking emission comparison: trial {trial_no}, held-out fold {fold}"
    )
    return figure, axes


def summarize_sm_joint_nontracking(model):
    """Print held-out fit and parameter changes from staged to joint fitting."""
    table = _nontracking_condition_table(model)
    metrics = model["cv_metrics"]
    sensory = model["sensory_model"]
    joint_beta = np.asarray([item["beta_velocity"] for item in model["fold_results"]])
    staged_beta = np.asarray([item["beta_velocity"] for item in sensory["fold_results"]])
    joint_sigma = np.asarray([item["sigma_motor"] for item in model["fold_results"]])
    staged_sigma = np.asarray([item["sigma_motor"] for item in sensory["fold_results"]])
    staged_sd = np.asarray([
        [fit["sensory_sd_zero_speed"] for fit in item["condition_fits"]]
        for item in sensory["fold_results"]
    ])
    joint_sd = np.asarray([
        [fit["sensory_sd_zero_speed"] for fit in item["condition_fits"]]
        for item in model["fold_results"]
    ])
    delay_status = (
        "refitted" if model["config"].get("refit_sensorimotor_latency", False)
        else "fixed"
    )
    print(
        "Joint sensory + tracking/non-tracking HMM "
        f"(sensorimotor latency {delay_status})"
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    sensory_comparison = pd.DataFrame({
        "condition": [item["index"] for item in sensory["conditions"]],
        "backgroundNoiseLvl": [
            item["backgroundNoiseLvl"] for item in sensory["conditions"]
        ],
        "targetVisibility": [
            item["targetVisibility"] for item in sensory["conditions"]
        ],
        "stagedSensorySD": staged_sd.mean(axis=0),
        "jointSensorySD": joint_sd.mean(axis=0),
        "jointSensorySD_foldSD": joint_sd.std(axis=0, ddof=1),
    })
    print("\nSensory parameter comparison (fold means)")
    print(
        sensory_comparison.to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )
    print(
        f"held-out NLL/obs={metrics['nll_per_observation']:.4f}; "
        f"staged={metrics['staged_nll_per_observation']:.4f}; "
        f"improvement={metrics['nll_improvement_over_staged']:+.5f}"
    )
    print(
        "sigma_motor fold mean: "
        f"staged={staged_sigma.mean():.3f}, joint={joint_sigma.mean():.3f}; "
        "beta_velocity: "
        f"staged={staged_beta.mean():.3f}, joint={joint_beta.mean():.3f}"
    )
    latency = np.asarray([
        _fold_sensorimotor_latency_ms(item) for item in model["fold_results"]
    ])
    print(
        f"sensorimotor latency ({delay_status}): fold mean="
        f"{latency.mean():.1f} ms "
        f"(range {latency.min():.1f}-{latency.max():.1f})"
    )
    print(
        f"mean P(non-tracking)={metrics['mean_nontracking_probability']:.3f}; "
        f"confident tracking/non-tracking="
        f"{metrics['confident_tracking_fraction']:.3f}/"
        f"{metrics['confident_nontracking_fraction']:.3f}"
    )
    return table


def summarize_sm_sensorimotor_latency(model):
    """Print fold and full-data sensorimotor-delay estimates explicitly."""
    is_joint = "staged_tracking_model" in model
    sensory_model = model["sensory_model"] if is_joint else model
    fitted_results = model["fold_results"]
    initial_results = sensory_model["fold_results"]
    bounds = model.get("config", {}).get(
        "sensorimotor_latency_bounds_ms",
        sensory_model.get("config", {}).get(
            "sensorimotor_latency_bounds_ms",
            sensory_model.get("config", {}).get(
                "latency_bounds_ms", (np.nan, np.nan)
            ),
        ),
    )
    lower, upper = (float(value) for value in bounds)
    rows = []
    for fitted, initial in zip(fitted_results, initial_results):
        initial_ms = _fold_sensorimotor_latency_ms(initial)
        fitted_ms = _fold_sensorimotor_latency_ms(fitted)
        rows.append({
            "fold": int(fitted["fold"]),
            "stagedStartMs": initial_ms,
            "fittedMs": fitted_ms,
            "changeMs": fitted_ms - initial_ms,
            "atLowerBound": bool(np.isclose(fitted_ms, lower, atol=0.05)),
            "atUpperBound": bool(np.isclose(fitted_ms, upper, atol=0.05)),
        })
    table = pd.DataFrame(rows)
    if is_joint and model.get("full_fit") is not None:
        full_initial_ms = _full_sensorimotor_latency_ms(sensory_model)
        full_fitted_ms = 1000.0 * float(
            model["full_fit"].get(
                "sensorimotor_latency_seconds",
                model["full_fit"]["latency_seconds"],
            )
        )
    else:
        full_initial_ms = _full_sensorimotor_latency_ms(sensory_model)
        full_fitted_ms = full_initial_ms
    print("Sensorimotor latency estimates (ms)")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.1f}"))
    print(
        f"full-data: staged start={full_initial_ms:.1f} ms, "
        f"fitted={full_fitted_ms:.1f} ms, "
        f"change={full_fitted_ms - full_initial_ms:+.1f} ms"
    )
    return table


def plot_sm_joint_parameter_changes(model):
    """Compare staged and joint sensory estimates across held-out folds."""
    sensory = model["sensory_model"]
    n_conditions = len(sensory["conditions"])
    staged_sd = np.asarray([
        [fit["sensory_sd_zero_speed"] for fit in result["condition_fits"]]
        for result in sensory["fold_results"]
    ])
    joint_sd = np.asarray([
        [fit["sensory_sd_zero_speed"] for fit in result["condition_fits"]]
        for result in model["fold_results"]
    ])
    staged_beta = np.asarray([result["beta_velocity"] for result in sensory["fold_results"]])
    joint_beta = np.asarray([result["beta_velocity"] for result in model["fold_results"]])
    staged_sigma = np.asarray([result["sigma_motor"] for result in sensory["fold_results"]])
    joint_sigma = np.asarray([result["sigma_motor"] for result in model["fold_results"]])
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    positions = np.arange(n_conditions)
    for values, color, label, offset in (
        (staged_sd, "0.55", "staged", -0.08),
        (joint_sd, "#6f4e9c", "joint", 0.08),
    ):
        axes[0].errorbar(
            positions + offset, values.mean(axis=0),
            yerr=values.std(axis=0, ddof=1), fmt="o", capsize=3,
            color=color, label=label,
        )
    labels = [
        f"bg={condition['backgroundNoiseLvl']:g}\nvis={condition['targetVisibility']:g}"
        for condition in sensory["conditions"]
    ]
    axes[0].set_xticks(positions, labels)
    axes[0].set_title("Zero-speed sensory SD")
    axes[0].set_ylabel(sensory["data"]["position_unit"])
    axes[0].legend()
    for axis, staged_values, joint_values, title in (
        (axes[1], staged_beta, joint_beta, "Velocity dependence"),
        (axes[2], staged_sigma, joint_sigma, "Motor / tracking SD"),
    ):
        for x, values, color, label in (
            (0, staged_values, "0.55", "staged"),
            (1, joint_values, "#6f4e9c", "joint"),
        ):
            axis.scatter(np.full(len(values), x), values, color=color, alpha=0.65)
            axis.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt="o", capsize=4, color=color)
        axis.set_xticks([0, 1], ["staged", "joint"])
        axis.set_title(title)
        axis.grid(alpha=0.2)
    axes[1].set_ylabel("beta_velocity")
    axes[2].set_ylabel(sensory["data"]["position_unit"])
    axes[0].grid(alpha=0.2)
    return figure, axes
