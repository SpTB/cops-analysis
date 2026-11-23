"""Spatially varying transition extension for the two-target identity HMM."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp


def _reward_covariates(x1, x2, reward_center):
    reward_center = np.asarray(reward_center, dtype=float)
    if reward_center.shape != (x1.shape[0], 2):
        raise ValueError(
            f"reward_center must have shape {(x1.shape[0], 2)}; got {reward_center.shape}"
        )
    d1 = np.linalg.norm(x1 - reward_center[:, None, :], axis=2)
    d2 = np.linalg.norm(x2 - reward_center[:, None, :], axis=2)
    return 0.5 * (d1 + d2), d2 - d1


def _observation_intervals(score_mask):
    score_mask = np.asarray(score_mask, dtype=bool)
    first = np.full(score_mask.shape[0], -1, dtype=int)
    last = np.full(score_mask.shape[0], -1, dtype=int)
    for row in range(score_mask.shape[0]):
        observed = np.flatnonzero(score_mask[row])
        if observed.size:
            first[row] = int(observed[0])
            last[row] = int(observed[-1])
    return first, last


def _prepare_block(
    log_em,
    score_mask,
    mean_distance,
    signed_delta,
    condition_index,
    trial_number=None,
):
    log_em = np.asarray(log_em, dtype=float)
    score_mask = np.asarray(score_mask, dtype=bool)
    first, last = _observation_intervals(score_mask)
    keep = first >= 0
    log_em = log_em[keep]
    score_mask = score_mask[keep]
    first = first[keep]
    last = last[keep]
    mean_distance = np.asarray(mean_distance, dtype=float)[keep]
    signed_delta = np.asarray(signed_delta, dtype=float)[keep]
    condition_index = np.asarray(condition_index, dtype=int)[keep]
    if trial_number is None:
        trial_number = np.zeros(keep.size, dtype=float)
    trial_number = np.asarray(trial_number, dtype=float)[keep]

    emissions = np.zeros_like(log_em)
    emissions[score_mask] = log_em[score_mask]
    return {
        "emissions": emissions,
        "score_mask": score_mask,
        "first": first,
        "last": last,
        "mean_distance": mean_distance,
        "signed_delta": signed_delta,
        "condition_index": condition_index,
        "trial_number": trial_number,
        "n_obs": int(np.sum(score_mask)),
    }


def _combine_blocks(blocks):
    return {
        key: np.concatenate([block[key] for block in blocks], axis=0)
        for key in (
            "emissions",
            "score_mask",
            "first",
            "last",
            "mean_distance",
            "signed_delta",
            "condition_index",
            "trial_number",
        )
    } | {"n_obs": int(sum(block["n_obs"] for block in blocks))}


def _standardization(block):
    n_trials, n_time = block["score_mask"].shape
    time = np.arange(n_time)[None, :]
    interval = (
        (time >= block["first"][:, None])
        & (time <= block["last"][:, None])
        & np.isfinite(block["mean_distance"])
        & np.isfinite(block["signed_delta"])
    )

    def stats(values):
        selected = values[interval]
        center = float(np.mean(selected))
        scale = float(np.std(selected))
        if not np.isfinite(scale) or scale < 1e-12:
            scale = 1.0
        return center, scale

    mean_center, mean_scale = stats(block["mean_distance"])
    delta_center, delta_scale = stats(block["signed_delta"])
    return {
        "mean_center": mean_center,
        "mean_scale": mean_scale,
        "delta_center": delta_center,
        "delta_scale": delta_scale,
    }


def _apply_standardization(block, scaling):
    result = dict(block)
    result["z_mean"] = (
        block["mean_distance"] - scaling["mean_center"]
    ) / scaling["mean_scale"]
    result["z_delta"] = (
        block["signed_delta"] - scaling["delta_center"]
    ) / scaling["delta_scale"]
    result["z_mean"] = np.nan_to_num(result["z_mean"], nan=0.0)
    result["z_delta"] = np.nan_to_num(result["z_delta"], nan=0.0)
    return result


def _trial_standardization(block):
    values = np.asarray(block["trial_number"], dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("No finite trial numbers were available in a training fold")
    center = float(np.mean(values[finite]))
    scale = float(np.std(values[finite]))
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    return {"trial_center": center, "trial_scale": scale}


def _apply_trial_standardization(block, scaling):
    result = dict(block)
    result["z_trial"] = (
        block["trial_number"] - scaling["trial_center"]
    ) / scaling["trial_scale"]
    result["z_trial"] = np.nan_to_num(result["z_trial"], nan=0.0)
    return result


def _batch_loglik(block, condition_intercepts, beta_mean, beta_delta, p_init_t1=0.5):
    emissions = block["emissions"]
    first = block["first"]
    last = block["last"]
    condition_index = block["condition_index"]
    n_trials, n_time, _ = emissions.shape
    alpha = np.full((n_trials, 2), np.nan)
    log_pi = np.log(
        np.asarray(
            [np.clip(p_init_t1, 1e-8, 1 - 1e-8), np.clip(1 - p_init_t1, 1e-8, 1 - 1e-8)]
        )
    )
    total = 0.0
    for t in range(n_time):
        starting = first == t
        if np.any(starting):
            alpha[starting] = log_pi + emissions[starting, t]

        continuing = (first < t) & (last >= t)
        if np.any(continuing):
            rows = np.flatnonzero(continuing)
            eta_base = (
                condition_intercepts[condition_index[rows]]
                + beta_mean * block["z_mean"][rows, t]
            )
            directional = beta_delta * block["z_delta"][rows, t]
            p12 = np.clip(expit(eta_base - directional), 1e-8, 1 - 1e-8)
            p21 = np.clip(expit(eta_base + directional), 1e-8, 1 - 1e-8)
            previous = alpha[rows]
            next0 = logsumexp(
                np.column_stack(
                    (previous[:, 0] + np.log1p(-p12), previous[:, 1] + np.log(p21))
                ),
                axis=1,
            )
            next1 = logsumexp(
                np.column_stack(
                    (previous[:, 0] + np.log(p12), previous[:, 1] + np.log1p(-p21))
                ),
                axis=1,
            )
            alpha[rows] = emissions[rows, t] + np.column_stack((next0, next1))

        ending = last == t
        if np.any(ending):
            total += float(np.sum(logsumexp(alpha[ending], axis=1)))
    return total


def _batch_loglik_trial_progression(
    block,
    condition_intercepts,
    beta_mean,
    beta_delta,
    beta_trial,
    beta_delta_by_trial,
    p_init_t1=0.5,
):
    emissions = block["emissions"]
    first = block["first"]
    last = block["last"]
    condition_index = block["condition_index"]
    n_trials, n_time, _ = emissions.shape
    alpha = np.full((n_trials, 2), np.nan)
    log_pi = np.log(
        np.asarray(
            [np.clip(p_init_t1, 1e-8, 1 - 1e-8), np.clip(1 - p_init_t1, 1e-8, 1 - 1e-8)]
        )
    )
    total = 0.0
    for t in range(n_time):
        starting = first == t
        if np.any(starting):
            alpha[starting] = log_pi + emissions[starting, t]

        continuing = (first < t) & (last >= t)
        if np.any(continuing):
            rows = np.flatnonzero(continuing)
            z_trial = block["z_trial"][rows]
            eta_base = (
                condition_intercepts[condition_index[rows]]
                + beta_mean * block["z_mean"][rows, t]
                + beta_trial * z_trial
            )
            directional = (
                beta_delta + beta_delta_by_trial * z_trial
            ) * block["z_delta"][rows, t]
            p12 = np.clip(expit(eta_base - directional), 1e-8, 1 - 1e-8)
            p21 = np.clip(expit(eta_base + directional), 1e-8, 1 - 1e-8)
            previous = alpha[rows]
            next0 = logsumexp(
                np.column_stack(
                    (previous[:, 0] + np.log1p(-p12), previous[:, 1] + np.log(p21))
                ),
                axis=1,
            )
            next1 = logsumexp(
                np.column_stack(
                    (previous[:, 0] + np.log(p12), previous[:, 1] + np.log1p(-p21))
                ),
                axis=1,
            )
            alpha[rows] = emissions[rows, t] + np.column_stack((next0, next1))

        ending = last == t
        if np.any(ending):
            total += float(np.sum(logsumexp(alpha[ending], axis=1)))
    return total


def _build_fold_block(
    rows_for_fold,
    row_field,
    x1,
    x2,
    gaze,
    mask,
    mean_distance,
    signed_delta,
    emission_function,
    trial_number=None,
):
    blocks = []
    for condition_index, row in enumerate(rows_for_fold):
        selected_rows = np.asarray(row[row_field], dtype=int)
        emission = emission_function(
            x1=x1[selected_rows],
            x2=x2[selected_rows],
            gaze=gaze[selected_rows],
            mask=mask[selected_rows],
            R=float(row["R"]),
            Q=float(row["Q_train"]),
            sigma_motor=float(row["sigma_motor"]),
        )
        blocks.append(
            _prepare_block(
                emission["log_em"],
                emission["score_mask"],
                mean_distance[selected_rows],
                signed_delta[selected_rows],
                np.full(selected_rows.size, condition_index, dtype=int),
                (
                    np.asarray(trial_number, dtype=float)[selected_rows]
                    if trial_number is not None
                    else None
                ),
            )
        )
    return _combine_blocks(blocks)


def fit_spatial_switch_cv(
    *,
    x1,
    x2,
    gaze,
    mask,
    reward_center,
    cv_rows,
    emission_function,
    p_init_t1=0.5,
    maxiter=80,
    beta_bound=5.0,
):
    """Fit condition intercepts plus mean-distance and directional-distance effects.

    Existing fold-specific K and shared sigma estimates are held fixed. This
    isolates whether spatially varying transitions improve held-out likelihood.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    gaze = np.asarray(gaze, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if reward_center is None:
        raise ValueError("Reward centers are required for the spatial switching extension")
    mean_distance, signed_delta = _reward_covariates(x1, x2, reward_center)

    folds = sorted({int(row["fold"]) for row in cv_rows})
    condition_keys = sorted(
        {
            (float(row["backgroundNoiseLvl"]), float(row["targetVisibility"]))
            for row in cv_rows
        },
        key=lambda value: (value[0], -value[1]),
    )
    fold_results = []
    for fold in folds:
        lookup = {
            (float(row["backgroundNoiseLvl"]), float(row["targetVisibility"])): row
            for row in cv_rows
            if int(row["fold"]) == fold
        }
        rows_for_fold = [lookup[key] for key in condition_keys]
        train = _build_fold_block(
            rows_for_fold,
            "train_rows",
            x1,
            x2,
            gaze,
            mask,
            mean_distance,
            signed_delta,
            emission_function,
        )
        test = _build_fold_block(
            rows_for_fold,
            "test_rows",
            x1,
            x2,
            gaze,
            mask,
            mean_distance,
            signed_delta,
            emission_function,
        )
        scaling = _standardization(train)
        train = _apply_standardization(train, scaling)
        test = _apply_standardization(test, scaling)

        baseline_p = np.asarray([float(row["p_switch"]) for row in rows_for_fold])
        initial = np.r_[logit(np.clip(baseline_p, 1e-5, 1 - 1e-5)), 0.0, 0.0]
        bounds = [
            (logit(1e-5), logit(0.5))
            for _ in condition_keys
        ] + [(-float(beta_bound), float(beta_bound))] * 2

        def objective(theta):
            loglik = _batch_loglik(
                train,
                theta[: len(condition_keys)],
                theta[-2],
                theta[-1],
                p_init_t1=p_init_t1,
            )
            return float(-loglik / train["n_obs"])

        optimizer = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-9},
        )
        theta = optimizer.x
        spatial_train_nll = float(optimizer.fun)
        spatial_test_nll = float(
            -_batch_loglik(
                test,
                theta[: len(condition_keys)],
                theta[-2],
                theta[-1],
                p_init_t1=p_init_t1,
            )
            / test["n_obs"]
        )
        baseline_train_nll = float(
            np.average(
                [row["train_nll_per_obs"] for row in rows_for_fold],
                weights=[row["train_n_obs"] for row in rows_for_fold],
            )
        )
        baseline_test_nll = float(
            np.average(
                [row["test_nll_per_obs"] for row in rows_for_fold],
                weights=[row["test_n_obs"] for row in rows_for_fold],
            )
        )
        fold_results.append(
            {
                "fold": fold,
                "condition_keys": condition_keys,
                "condition_intercepts": theta[: len(condition_keys)].copy(),
                "p_switch_at_mean_geometry": expit(theta[: len(condition_keys)]),
                "baseline_p_switch": baseline_p,
                "beta_mean_distance": float(theta[-2]),
                "beta_directional_distance": float(theta[-1]),
                "scaling": scaling,
                "train_n_obs": int(train["n_obs"]),
                "test_n_obs": int(test["n_obs"]),
                "baseline_train_nll_per_obs": baseline_train_nll,
                "spatial_train_nll_per_obs": spatial_train_nll,
                "baseline_test_nll_per_obs": baseline_test_nll,
                "spatial_test_nll_per_obs": spatial_test_nll,
                "delta_test_nll": spatial_test_nll - baseline_test_nll,
                "optimizer_success": bool(optimizer.success),
                "optimizer_message": str(optimizer.message),
                "optimizer_nfev": int(optimizer.nfev),
            }
        )
        print(
            f"Spatial-switch folds completed: {len(fold_results)}/{len(folds)} "
            f"(fold {fold}; held-out dNLL={spatial_test_nll - baseline_test_nll:+.5f})",
            flush=True,
        )

    weights = np.asarray([row["test_n_obs"] for row in fold_results], dtype=float)
    baseline_overall = float(
        np.average([row["baseline_test_nll_per_obs"] for row in fold_results], weights=weights)
    )
    spatial_overall = float(
        np.average([row["spatial_test_nll_per_obs"] for row in fold_results], weights=weights)
    )
    return {
        "schema": "spatial-switch-cv-v1",
        "model": (
            "logit p12 = alpha_condition + beta_mean*z(mean distance) "
            "- beta_directional*z(d2-d1); "
            "logit p21 uses + beta_directional*z(d2-d1)"
        ),
        "condition_keys": condition_keys,
        "fold_results": fold_results,
        "overall": {
            "test_n_obs": int(np.sum(weights)),
            "baseline_test_nll_per_obs": baseline_overall,
            "spatial_test_nll_per_obs": spatial_overall,
            "delta_test_nll": spatial_overall - baseline_overall,
        },
    }


def fit_spatial_switch_trial_progression_cv(
    *,
    x1,
    x2,
    gaze,
    mask,
    reward_center,
    trial_number,
    cv_rows,
    emission_function,
    spatial_switch_result,
    p_init_t1=0.5,
    maxiter=80,
    beta_bound=5.0,
):
    """Add trial progression and trial-by-directional-distance effects.

    Step 2 supplies each fold's warm start. Emission parameters remain fixed,
    so the paired comparison tests only the two added transition coefficients.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    gaze = np.asarray(gaze, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    trial_number = np.asarray(trial_number, dtype=float)
    if trial_number.shape != (x1.shape[0],):
        raise ValueError(
            f"trial_number must have shape {(x1.shape[0],)}; got {trial_number.shape}"
        )
    if reward_center is None:
        raise ValueError("Reward centers are required for the trial-progression extension")
    mean_distance, signed_delta = _reward_covariates(x1, x2, reward_center)

    folds = sorted({int(row["fold"]) for row in cv_rows})
    condition_keys = list(spatial_switch_result["condition_keys"])
    spatial_by_fold = {
        int(row["fold"]): row for row in spatial_switch_result["fold_results"]
    }
    fold_results = []
    for fold in folds:
        if fold not in spatial_by_fold:
            raise ValueError(f"Step-2 spatial result is missing fold {fold}")
        spatial_fold = spatial_by_fold[fold]
        lookup = {
            (float(row["backgroundNoiseLvl"]), float(row["targetVisibility"])): row
            for row in cv_rows
            if int(row["fold"]) == fold
        }
        rows_for_fold = [lookup[key] for key in condition_keys]
        train = _build_fold_block(
            rows_for_fold, "train_rows", x1, x2, gaze, mask,
            mean_distance, signed_delta, emission_function,
            trial_number=trial_number,
        )
        test = _build_fold_block(
            rows_for_fold, "test_rows", x1, x2, gaze, mask,
            mean_distance, signed_delta, emission_function,
            trial_number=trial_number,
        )

        spatial_scaling = spatial_fold["scaling"]
        train = _apply_standardization(train, spatial_scaling)
        test = _apply_standardization(test, spatial_scaling)
        trial_scaling = _trial_standardization(train)
        train = _apply_trial_standardization(train, trial_scaling)
        test = _apply_trial_standardization(test, trial_scaling)

        initial = np.r_[
            np.asarray(spatial_fold["condition_intercepts"], dtype=float),
            float(spatial_fold["beta_mean_distance"]),
            float(spatial_fold["beta_directional_distance"]),
            0.0,
            0.0,
        ]
        bounds = [
            (logit(1e-5), logit(0.5)) for _ in condition_keys
        ] + [(-float(beta_bound), float(beta_bound))] * 4

        def objective(theta):
            loglik = _batch_loglik_trial_progression(
                train,
                theta[: len(condition_keys)],
                theta[-4],
                theta[-3],
                theta[-2],
                theta[-1],
                p_init_t1=p_init_t1,
            )
            return float(-loglik / train["n_obs"])

        optimizer = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-9},
        )
        theta = optimizer.x
        progression_test_nll = float(
            -_batch_loglik_trial_progression(
                test,
                theta[: len(condition_keys)],
                theta[-4],
                theta[-3],
                theta[-2],
                theta[-1],
                p_init_t1=p_init_t1,
            )
            / test["n_obs"]
        )
        spatial_test_nll = float(spatial_fold["spatial_test_nll_per_obs"])
        fold_results.append(
            {
                "fold": fold,
                "condition_keys": condition_keys,
                "condition_intercepts": theta[: len(condition_keys)].copy(),
                "p_switch_at_mean_geometry_and_trial": expit(
                    theta[: len(condition_keys)]
                ),
                "beta_mean_distance": float(theta[-4]),
                "beta_directional_distance": float(theta[-3]),
                "step2_beta_mean_distance": float(
                    spatial_fold["beta_mean_distance"]
                ),
                "step2_beta_directional_distance": float(
                    spatial_fold["beta_directional_distance"]
                ),
                "beta_trial": float(theta[-2]),
                "beta_directional_by_trial": float(theta[-1]),
                "beta_directional_early": float(theta[-3] - theta[-1]),
                "beta_directional_middle": float(theta[-3]),
                "beta_directional_late": float(theta[-3] + theta[-1]),
                "spatial_scaling": spatial_scaling,
                "trial_scaling": trial_scaling,
                "train_n_obs": int(train["n_obs"]),
                "test_n_obs": int(test["n_obs"]),
                "progression_train_nll_per_obs": float(optimizer.fun),
                "spatial_test_nll_per_obs": spatial_test_nll,
                "progression_test_nll_per_obs": progression_test_nll,
                "delta_test_nll": progression_test_nll - spatial_test_nll,
                "optimizer_success": bool(optimizer.success),
                "optimizer_message": str(optimizer.message),
                "optimizer_nfev": int(optimizer.nfev),
            }
        )
        print(
            f"Trial-progression folds completed: {len(fold_results)}/{len(folds)} "
            f"(fold {fold}; held-out dNLL vs spatial="
            f"{progression_test_nll - spatial_test_nll:+.5f})",
            flush=True,
        )

    weights = np.asarray([row["test_n_obs"] for row in fold_results], dtype=float)
    spatial_overall = float(
        np.average(
            [row["spatial_test_nll_per_obs"] for row in fold_results],
            weights=weights,
        )
    )
    progression_overall = float(
        np.average(
            [row["progression_test_nll_per_obs"] for row in fold_results],
            weights=weights,
        )
    )
    return {
        "schema": "spatial-switch-trial-progression-cv-v1",
        "model": (
            "logit p12 = alpha_condition + beta_mean*z(mean distance) "
            "+ beta_trial*z(trial) "
            "- (beta_directional + beta_directional_by_trial*z(trial))*z(d2-d1); "
            "logit p21 uses + the directional term"
        ),
        "condition_keys": condition_keys,
        "fold_results": fold_results,
        "overall": {
            "test_n_obs": int(np.sum(weights)),
            "spatial_test_nll_per_obs": spatial_overall,
            "progression_test_nll_per_obs": progression_overall,
            "delta_test_nll": progression_overall - spatial_overall,
        },
    }


def print_trial_progression_comparison(result):
    folds = result["fold_results"]
    print("Trial-progression extension; paired held-out comparison with spatial model")
    print(
        "fold  betaTrial  betaDirXTrial  spatialNLL  progressionNLL    delta  success"
    )
    for row in folds:
        print(
            f"{row['fold']:>4d} {row['beta_trial']:10.3f} "
            f"{row['beta_directional_by_trial']:14.3f} "
            f"{row['spatial_test_nll_per_obs']:11.4f} "
            f"{row['progression_test_nll_per_obs']:15.4f} "
            f"{row['delta_test_nll']:+8.4f} {str(row['optimizer_success']):>8s}"
        )

    def summarize(key):
        values = np.asarray([row[key] for row in folds], dtype=float)
        return float(np.mean(values)), float(np.std(values, ddof=1))

    beta_trial_mean, beta_trial_sd = summarize("beta_trial")
    interaction_mean, interaction_sd = summarize("beta_directional_by_trial")
    step2_mean_mean, step2_mean_sd = summarize("step2_beta_mean_distance")
    step3_mean_mean, step3_mean_sd = summarize("beta_mean_distance")
    step2_directional_mean, step2_directional_sd = summarize(
        "step2_beta_directional_distance"
    )
    step3_directional_mean, step3_directional_sd = summarize(
        "beta_directional_distance"
    )
    early_mean, early_sd = summarize("beta_directional_early")
    middle_mean, middle_sd = summarize("beta_directional_middle")
    late_mean, late_sd = summarize("beta_directional_late")
    print("\nFold parameter mean +/- SD")
    print(f"beta_trial:                 {beta_trial_mean:+.3f} +/- {beta_trial_sd:.3f}")
    print(
        "beta_directional_x_trial: "
        f"{interaction_mean:+.3f} +/- {interaction_sd:.3f}"
    )
    print(
        "  positive interaction = reward-directed switching strengthens "
        "over the session"
    )
    print("\nSpatial coefficients, step 2 -> step 3 (fold mean +/- SD)")
    print(
        f"beta_mean_distance:        {step2_mean_mean:+.3f} +/- {step2_mean_sd:.3f}"
        f" -> {step3_mean_mean:+.3f} +/- {step3_mean_sd:.3f}"
    )
    print(
        "beta_directional_distance: "
        f"{step2_directional_mean:+.3f} +/- {step2_directional_sd:.3f}"
        f" -> {step3_directional_mean:+.3f} +/- {step3_directional_sd:.3f}"
    )
    print("\nImplied reward-direction coefficient by session progress")
    print(f"early  (zTrial=-1): {early_mean:+.3f} +/- {early_sd:.3f}")
    print(f"middle (zTrial= 0): {middle_mean:+.3f} +/- {middle_sd:.3f}")
    print(f"late   (zTrial=+1): {late_mean:+.3f} +/- {late_sd:.3f}")

    overall = result["overall"]
    print("\nWeighted across held-out observations")
    print(f"spatial-switch model:        {overall['spatial_test_nll_per_obs']:.5f}")
    print(
        "spatial + trial progression: "
        f"{overall['progression_test_nll_per_obs']:.5f}"
    )
    print(f"progression - spatial:       {overall['delta_test_nll']:+.5f}")
    improvement = -100.0 * overall["delta_test_nll"] / abs(
        overall["spatial_test_nll_per_obs"]
    )
    print(f"relative NLL improvement:    {improvement:+.3f}%")


def print_spatial_switch_comparison(result):
    folds = result["fold_results"]
    print("Spatial switching extension; paired held-out comparison")
    print("fold  betaMean  betaDirectional  baseNLL  spatialNLL    delta  success")
    for row in folds:
        print(
            f"{row['fold']:>4d} {row['beta_mean_distance']:9.3f} "
            f"{row['beta_directional_distance']:16.3f} "
            f"{row['baseline_test_nll_per_obs']:8.4f} "
            f"{row['spatial_test_nll_per_obs']:10.4f} "
            f"{row['delta_test_nll']:+8.4f} {str(row['optimizer_success']):>8s}"
        )
    beta_mean = np.asarray([row["beta_mean_distance"] for row in folds])
    beta_directional = np.asarray([row["beta_directional_distance"] for row in folds])
    print("\nFold parameter mean ± SD")
    print(f"beta_mean_distance:        {np.mean(beta_mean):+.3f} ± {np.std(beta_mean, ddof=1):.3f}")
    print(
        "beta_directional_distance: "
        f"{np.mean(beta_directional):+.3f} ± {np.std(beta_directional, ddof=1):.3f}"
    )
    print("  positive betaDirectional = switching biased toward reward-closer target")

    overall = result["overall"]
    print("\nWeighted across held-out observations")
    print(f"current condition model: {overall['baseline_test_nll_per_obs']:.5f}")
    print(f"spatial-switch model:    {overall['spatial_test_nll_per_obs']:.5f}")
    print(f"spatial - current:       {overall['delta_test_nll']:+.5f}")
    improvement = -100.0 * overall["delta_test_nll"] / abs(
        overall["baseline_test_nll_per_obs"]
    )
    print(f"relative NLL improvement: {improvement:+.3f}%")

    print("\nCondition intercepts: switch probability at fold-standardized mean geometry")
    print("bg   vis   currentP(mean±SD)  spatialP(mean±SD)")
    for index, key in enumerate(result["condition_keys"]):
        current = np.asarray([row["baseline_p_switch"][index] for row in folds])
        spatial = np.asarray([row["p_switch_at_mean_geometry"][index] for row in folds])
        print(
            f"{key[0]:>3g} {key[1]:>5g} "
            f"{np.mean(current):8.4f}±{np.std(current, ddof=1):.4f} "
            f"{np.mean(spatial):8.4f}±{np.std(spatial, ddof=1):.4f}"
        )
