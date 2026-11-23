"""Day-level distance-gated three-state targetIDsens models."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import sm_day
import tid


DEFAULT_TIDSM_ROOT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health"
    r"\cops_project\output\exp1\hmm\tidSM"
)

# Target speed is divided by its median positive value upstream, so 1.0 is the
# typical observed moving-target speed in each block.
SENSORY_REFERENCE_SPEED_NORMALIZED = 1.0


def _typical_sensory_sd(zero_speed_sd, beta_velocity):
    """Convert the legacy zero-speed intercept to SD at normalized speed 1."""
    return float(zero_speed_sd) * np.exp(
        0.5 * float(beta_velocity) * SENSORY_REFERENCE_SPEED_NORMALIZED
    )


def _zero_speed_sensory_sd(typical_speed_sd, beta_velocity):
    """Convert the typical-speed parameter for the legacy filter evaluator."""
    return float(typical_speed_sd) * np.exp(
        -0.5 * float(beta_velocity) * SENSORY_REFERENCE_SPEED_NORMALIZED
    )


def _evaluate_typical_sm3(
    data, sensory_sd_typical_speed, beta_velocity, sigma_motor, p_switch,
    acquisition_rate, loss_rate, config, gate, return_posterior=False,
):
    return tid._evaluate_targetidsens3(
        data,
        _zero_speed_sensory_sd(sensory_sd_typical_speed, beta_velocity),
        beta_velocity, sigma_motor, p_switch, acquisition_rate, loss_rate,
        config, gate, return_posterior=return_posterior,
    )


def _pair(value):
    return (float(value["backgroundNoiseLvl"]), float(value["targetVisibility"]))


def _pair_key(value):
    return (value[0], -value[1])


def _difficulty(pairs):
    background = np.asarray([value[0] for value in pairs], dtype=float)
    visibility = np.asarray([value[1] for value in pairs], dtype=float)
    bg_scale = float(np.std(background)) or 1.0
    vis_scale = float(np.std(visibility)) or 1.0
    return {
        "background": (background - background.mean()) / bg_scale,
        "visibility": -(visibility - visibility.mean()) / vis_scale,
        "background_center": float(background.mean()),
        "background_scale": bg_scale,
        "visibility_center": float(visibility.mean()),
        "visibility_scale": vis_scale,
    }


def _fixed_calibration_base(model, calibration):
    output = dict(model)
    output["config"] = dict(model["config"])
    sigma = float(calibration["sigma_motor"])
    latency = float(calibration["sensorimotor_latency_ms"])
    output["config"]["sigma_bounds"] = (sigma, sigma)
    output["config"]["sensorimotor_latency_bounds_ms"] = (latency, latency)
    output["config"]["initial_sensorimotor_latency_ms"] = latency
    return output


def _fit_independent_block(result, calibration, kwargs):
    kwargs = dict(kwargs)
    base = _fixed_calibration_base(result["model"], calibration)
    optimize_independent = bool(kwargs.pop("optimize_independent", True))
    model = tid.fit_targetidsens3_distance_gated(
        base, n_jobs=1, optimize=optimize_independent, **kwargs
    )
    return {
        "block": int(result["block"]),
        "raw_path": result["raw_path"],
        "export_path": result["export_path"],
        "model": model,
    }


def _independent_tables(block_results, pooled_speed_scale):
    rows, block_rows = [], []
    for result in block_results:
        model = result["model"]
        block = int(result["block"])
        local_scale = float(model["sensory_model"]["config"]["speed_scale"])
        beta_multiplier = float(pooled_speed_scale) / local_scale
        theta = np.asarray([value["theta"] for value in model["fold_results"]])
        first_fits = [value["condition_fits"][0] for value in model["fold_results"]]
        block_rows.append({
            "block": block,
            "beta_velocity": np.mean([
                fit["beta_velocity"] * beta_multiplier for fit in first_fits
            ]),
            "sigma_motor": np.mean([fit["sigma_motor"] for fit in first_fits]),
            "sensorimotor_latency_ms": np.mean([
                fit["sensorimotor_latency_ms"] for fit in first_fits
            ]),
            "log_acquisition_baseline": theta[:, 0].mean(),
            "acquisition_background_slope": theta[:, 1].mean(),
            "acquisition_visibility_slope": theta[:, 2].mean(),
            "log_loss_baseline": theta[:, 3].mean(),
            "loss_background_slope": theta[:, 4].mean(),
            "loss_visibility_slope": theta[:, 5].mean(),
        })
        for condition in model["conditions"]:
            fits = [
                next(fit for fit in fold["condition_fits"]
                     if fit["condition_index"] == condition["index"])
                for fold in model["fold_results"]
            ]
            n_obs = sum(fit["test_n_obs"] for fit in fits)
            nll = sum(fit["test_nll_per_obs"] * fit["test_n_obs"] for fit in fits)
            selected = np.flatnonzero(
                np.asarray(model["condition_for_row"]) == condition["index"] - 1
            )
            valid = model["cv_observation_mask"][selected]
            p_n = model["cv_smoothed"][selected, :, 2]
            rows.append({
                "block": block,
                "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
                "targetVisibility": condition["targetVisibility"],
                "sensory_sd_typical_speed": np.mean([
                    _typical_sensory_sd(
                        fit["sensory_sd_zero_speed"],
                        fit["beta_velocity"] * beta_multiplier,
                    ) for fit in fits
                ]),
                "p_switch": np.mean([fit["p_switch"] for fit in fits]),
                "switch_rate_per_s": np.mean([
                    -np.log1p(-fit["p_switch"])
                    / model["config"]["median_dt"]
                    for fit in fits
                ]),
                "acquisition_rate_per_s": np.mean([
                    fit["acquisition_rate_per_s"] for fit in fits
                ]),
                "loss_rate_per_s": np.mean([
                    fit["loss_rate_per_s"] for fit in fits
                ]),
                "beta_velocity": np.mean([
                    fit["beta_velocity"] * beta_multiplier for fit in fits
                ]),
                "sigma_motor": np.mean([fit["sigma_motor"] for fit in fits]),
                "sensorimotor_latency_ms": np.mean([
                    fit["sensorimotor_latency_ms"] for fit in fits
                ]),
                "cv_nll_per_obs": nll / n_obs,
                "cv_n_obs": n_obs,
                "mean_p_nontracking": float(np.nanmean(p_n[valid])),
            })
    return pd.DataFrame(rows), pd.DataFrame(block_rows)


def fit_sm3_day_independent(
    two_stage, *, exclusion_radius=4.0, transition_width=0.5,
    near_target_floor=0.01, integration_step=0.2,
    initial_tracking_probability=0.99, hazard_rate_bounds=(1e-3, 20.0),
    difficulty_slope_bounds=(0.0, 3.0), initial_acquisition_rate=2.0,
    initial_loss_rate=0.1, maxiter=80, block_cycles=4,
    block_tol=1e-6, n_jobs=1,
    fit_independent=True,
):
    """Fit block models, or initialize the pooled-support day hierarchy."""
    calibration = two_stage.get("calibration")
    if two_stage.get("pooled_condition_support", False):
        fit_independent = False
    if calibration is None:
        raise ValueError("two_stage needs the pooled one-target calibration")
    kwargs = {
        "exclusion_radius": float(exclusion_radius),
        "transition_width": float(transition_width),
        "near_target_floor": float(near_target_floor),
        "integration_step": float(integration_step),
        "initial_tracking_probability": float(initial_tracking_probability),
        "hazard_rate_bounds": tuple(map(float, hazard_rate_bounds)),
        "difficulty_slope_bounds": tuple(map(float, difficulty_slope_bounds)),
        "initial_acquisition_rate": float(initial_acquisition_rate),
        "initial_loss_rate": float(initial_loss_rate),
        "maxiter": int(maxiter), "block_cycles": int(block_cycles),
        "block_tol": float(block_tol),
        "optimize_independent": bool(fit_independent),
    }
    base_results = two_stage["block_results"]
    action = ("Independent distance-gated SM3 block fits" if fit_independent
              else "Distance-gated SM3 random-only block initialization")
    print(f"{action}: 0/{len(base_results)} finished")
    if int(n_jobs) == 1:
        block_results = []
        for index, result in enumerate(base_results, start=1):
            block_results.append(_fit_independent_block(
                result, calibration, kwargs
            ))
            print(f"{action}: {index}/{len(base_results)} finished")
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel SM3 block fitting requires joblib") from exc
        block_results = Parallel(n_jobs=int(n_jobs), verbose=10)(
            delayed(_fit_independent_block)(result, calibration, kwargs)
            for result in base_results
        )
    block_results.sort(key=lambda value: value["block"])
    if fit_independent:
        parameter_table, block_parameter_table = _independent_tables(
            block_results, two_stage["pooled_speed_scale"]
        )
    else:
        parameter_rows, block_rows = [], []
        for result in block_results:
            model = result["model"]
            base = model["sensory_model"]
            multiplier = (
                float(two_stage["pooled_speed_scale"])
                / float(base["config"]["speed_scale"])
            )
            fold = model["fold_results"][0]
            theta = np.asarray(fold["theta"], dtype=float)
            first = fold["condition_fits"][0]
            block_rows.append({
                "block": int(result["block"]),
                "beta_velocity": first["beta_velocity"] * multiplier,
                "sigma_motor": first["sigma_motor"],
                "sensorimotor_latency_ms": first["sensorimotor_latency_ms"],
                "log_acquisition_baseline": theta[0],
                "acquisition_background_slope": theta[1],
                "acquisition_visibility_slope": theta[2],
                "log_loss_baseline": theta[3],
                "loss_background_slope": theta[4],
                "loss_visibility_slope": theta[5],
            })
            for fit in fold["condition_fits"]:
                parameter_rows.append({
                    "block": int(result["block"]),
                    "backgroundNoiseLvl": fit["backgroundNoiseLvl"],
                    "targetVisibility": fit["targetVisibility"],
                    "sensory_sd_typical_speed": _typical_sensory_sd(
                        fit["sensory_sd_zero_speed"],
                        fit["beta_velocity"] * multiplier,
                    ),
                    "p_switch": fit["p_switch"],
                    "switch_rate_per_s": float(
                        -np.log1p(-fit["p_switch"])
                        / model["config"]["median_dt"]
                    ),
                    "acquisition_rate_per_s": fit["acquisition_rate_per_s"],
                    "loss_rate_per_s": fit["loss_rate_per_s"],
                    "beta_velocity": fit["beta_velocity"] * multiplier,
                    "sigma_motor": fit["sigma_motor"],
                    "sensorimotor_latency_ms": fit[
                        "sensorimotor_latency_ms"
                    ],
                    "cv_nll_per_obs": np.nan, "cv_n_obs": 0,
                    "mean_p_nontracking": np.nan,
                })
        parameter_table = pd.DataFrame(parameter_rows)
        block_parameter_table = pd.DataFrame(block_rows)
    return {
        "schema": (
            "targetidsens3-distance-gated-day-independent-cv-v1"
            if fit_independent else
            "targetidsens3-distance-gated-day-random-only-initialization-v1"
        ),
        "two_stage": two_stage,
        "day_data": two_stage["day_data"],
        "calibration": calibration,
        "block_results": block_results,
        "parameter_table": parameter_table,
        "block_parameter_table": block_parameter_table,
        "config": dict(kwargs, n_jobs=int(n_jobs)),
    }


def check_sm3_day_independent_convergence(independent):
    """Summarize block-coordinate convergence for every block and fold."""
    requested = int(independent["config"]["block_cycles"])
    tolerance = float(independent["config"]["block_tol"])
    rows = []
    for block_result in independent["block_results"]:
        block = int(block_result["block"])
        for fold_result in block_result["model"]["fold_results"]:
            history = fold_result["block_history"]
            cycles = len(history)
            final_nll = float(history[-1]["nll_per_obs"])
            if cycles >= 2:
                previous_nll = float(history[-2]["nll_per_obs"])
                relative_improvement = (
                    (previous_nll - final_nll)
                    / max(1.0, abs(previous_nll))
                )
            else:
                relative_improvement = np.nan
            stopped_early = cycles < requested
            tolerance_met = stopped_early or (
                np.isfinite(relative_improvement)
                and 0.0 <= relative_improvement <= tolerance
            )
            optimizer_success = all(
                bool(fit.get("optimizer_success", False))
                for fit in fold_result["condition_fits"]
            )
            if tolerance_met and optimizer_success:
                status = "converged"
            elif tolerance_met:
                status = "outer converged; inner warning"
            elif not optimizer_success:
                status = "cycle limit; inner warning"
            else:
                status = "cycle limit reached"
            rows.append({
                "block": block,
                "fold": int(fold_result["fold"]),
                "status": status,
                "cycles_completed": cycles,
                "cycles_requested": requested,
                "final_nll_per_obs": final_nll,
                "last_relative_nll_improvement": relative_improvement,
                "required_tolerance": tolerance,
                "outer_tolerance_met": bool(tolerance_met),
                "inner_optimizer_success": bool(optimizer_success),
            })
    return pd.DataFrame(rows).sort_values(["block", "fold"]).reset_index(drop=True)


def _context(independent, fold=None):
    pairs = sorted({
        _pair(condition)
        for result in independent["block_results"]
        for condition in result["model"]["conditions"]
    }, key=_pair_key)
    pair_index = {pair: index for index, pair in enumerate(pairs)}
    difficulty = _difficulty(pairs)
    pooled_scale = float(independent["two_stage"]["pooled_speed_scale"])
    blocks, initial_rows, theta_rows = [], [], []
    for result in independent["block_results"]:
        model = result["model"]
        base = model["sensory_model"]
        data = dict(base["_data"])
        ratio = float(base["config"]["speed_scale"]) / pooled_scale
        beta_multiplier = pooled_scale / float(base["config"]["speed_scale"])
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            data[name] = np.asarray(data[name]) * ratio
        datasets = {}
        if fold is None:
            for condition in model["conditions"]:
                local = np.flatnonzero(
                    np.asarray(model["condition_for_row"]) == condition["index"] - 1
                )
                datasets[pair_index[_pair(condition)]] = tid._targetidsens_subset(
                    data, local
                )
            condition_rows = independent["parameter_table"]
            condition_rows = condition_rows[
                condition_rows.block == int(result["block"])
            ]
            theta_row = independent["block_parameter_table"]
            theta_row = theta_row[theta_row.block == int(result["block"])].iloc[0]
        else:
            fold_result = next(
                value for value in model["fold_results"]
                if int(value["fold"]) == int(fold)
            )
            for fit in fold_result["condition_fits"]:
                pair = (float(fit["backgroundNoiseLvl"]),
                        float(fit["targetVisibility"]))
                train_rows = np.asarray(fit["train_rows"], dtype=int)
                if len(train_rows):
                    datasets[pair_index[pair]] = tid._targetidsens_subset(data, train_rows)
                initial_rows.append(dict(
                    block=int(result["block"]),
                    backgroundNoiseLvl=pair[0], targetVisibility=pair[1],
                    sensory_sd_typical_speed=_typical_sensory_sd(
                        fit["sensory_sd_zero_speed"],
                        fit["beta_velocity"] * beta_multiplier,
                    ),
                    p_switch=fit["p_switch"],
                    acquisition_rate_per_s=fit["acquisition_rate_per_s"],
                    loss_rate_per_s=fit["loss_rate_per_s"],
                    beta_velocity=fit["beta_velocity"] * beta_multiplier,
                ))
            theta_value = np.asarray(fold_result["theta"], dtype=float)
            theta_rows.append(dict(
                block=int(result["block"]), beta_velocity=fold_result[
                    "condition_fits"
                ][0]["beta_velocity"] * beta_multiplier,
                log_acquisition_baseline=theta_value[0],
                acquisition_background_slope=theta_value[1],
                acquisition_visibility_slope=theta_value[2],
                log_loss_baseline=theta_value[3],
                loss_background_slope=theta_value[4],
                loss_visibility_slope=theta_value[5],
            ))
            condition_rows = None
            theta_row = None
        if fold is None:
            initial_rows.extend(condition_rows.to_dict("records"))
            theta_rows.append(theta_row.to_dict())
        config = dict(model["config"])
        config["current_latency_seconds"] = (
            float(independent["calibration"]["sensorimotor_latency_ms"]) / 1000.0
        )
        blocks.append({
            "block": int(result["block"]), "datasets": datasets,
            "data": data, "base_model": base, "config": config,
            "gate": model["nontracking_emission_model"],
            "condition_indices": tuple(pair_index[_pair(value)] for value in model["conditions"]),
        })
    return (
        pairs, difficulty, blocks, pd.DataFrame(initial_rows),
        pd.DataFrame(theta_rows),
    )


def _initial_joint(pairs, blocks, rows, block_rows, bounds):
    c_count, b_count = len(pairs), len(blocks)
    dt_by_block = {
        int(block["block"]): float(block["config"]["median_dt"])
        for block in blocks
    }
    log_sd, switch = np.zeros(c_count), np.zeros(c_count)
    for c, pair in enumerate(pairs):
        selected = rows[
            np.isclose(rows.backgroundNoiseLvl, pair[0])
            & np.isclose(rows.targetVisibility, pair[1])
        ]
        log_sd[c] = np.mean(np.log(np.clip(
            selected.sensory_sd_typical_speed, *bounds["sensory"]
        )))
        switch[c] = np.mean([
            float(tid._switch_probability_to_log_rate(
                np.clip(row.p_switch, *bounds["switch"]),
                dt_by_block[int(row.block)],
            ))
            for _, row in selected.iterrows()
        ])
    hazards = np.asarray([
        block_rows.log_acquisition_baseline.mean(),
        block_rows.acquisition_background_slope.mean(),
        block_rows.acquisition_visibility_slope.mean(),
        block_rows.log_loss_baseline.mean(),
        block_rows.loss_background_slope.mean(),
        block_rows.loss_visibility_slope.mean(),
    ])
    betas = block_rows.set_index("block").reindex(
        [block["block"] for block in blocks]
    ).beta_velocity.to_numpy(dtype=float)
    beta_latents = sm_day._to_bounded_latent(betas, bounds["beta"])
    beta_latent = float(np.mean(beta_latents))
    theta = np.r_[log_sd, switch, hazards, beta_latent]
    effects = np.zeros((b_count, 4))
    for b, block in enumerate(blocks):
        selected = rows[rows.block == block["block"]]
        sd_shift, switch_shift = [], []
        for _, row in selected.iterrows():
            c = pairs.index((float(row.backgroundNoiseLvl),
                             float(row.targetVisibility)))
            sd_shift.append(np.log(row.sensory_sd_typical_speed) - log_sd[c])
            switch_shift.append(float(tid._switch_probability_to_log_rate(
                np.clip(row.p_switch, *bounds["switch"]),
                dt_by_block[int(row.block)],
            )) - switch[c])
        hrow = block_rows[block_rows.block == block["block"]].iloc[0]
        effects[b] = [
            np.mean(sd_shift), np.mean(switch_shift),
            hrow.log_acquisition_baseline - hazards[0],
            hrow.log_loss_baseline - hazards[3],
        ]
    return theta, effects


def _rates(hazard, difficulty, c):
    acquisition = np.exp(
        hazard[0] - hazard[1] * difficulty["background"][c]
        - hazard[2] * difficulty["visibility"][c]
    )
    loss = np.exp(
        hazard[3] + hazard[4] * difficulty["background"][c]
        + hazard[5] * difficulty["visibility"][c]
    )
    return float(acquisition), float(loss)


def _fit_joint_context(
    pairs, difficulty, blocks, rows, block_rows, calibration, *,
    block_cycles, block_tol, maxiter, sensory_sd_bounds,
    p_switch_bounds, beta_velocity_bounds, hazard_rate_bounds,
    difficulty_slope_bounds, random_sd_bounds,
):
    c_count, b_count = len(pairs), len(blocks)
    switch_reference_dt = float(np.median([
        block["config"]["median_dt"] for block in blocks
    ]))
    bounds = {
        "sensory": sensory_sd_bounds, "switch": p_switch_bounds,
        "beta": tuple(map(float, beta_velocity_bounds)),
        "switch_reference_dt": switch_reference_dt,
    }
    theta, effects = _initial_joint(pairs, blocks, rows, block_rows, bounds)
    tau = np.clip(np.std(effects, axis=0, ddof=1), *random_sd_bounds)
    fixed_bounds = (
        [tuple(np.log(sensory_sd_bounds))] * c_count
        + [tuple(tid._switch_probability_to_log_rate(
            np.asarray(p_switch_bounds), switch_reference_dt
        ))] * c_count
        + [tuple(np.log(hazard_rate_bounds))]
        + [tuple(difficulty_slope_bounds)] * 2
        + [tuple(np.log(hazard_rate_bounds))]
        + [tuple(difficulty_slope_bounds)] * 2
        + [(-8.0, 8.0)]
    )
    sigma = float(calibration["sigma_motor"])

    def unpack(candidate, effect, block_index):
        sd = np.exp(candidate[:c_count] + effect[0])
        p_switch = tid._switch_log_rate_to_probability(
            candidate[c_count:2*c_count] + effect[1],
            blocks[block_index]["config"]["median_dt"],
        )
        hazard = np.asarray(candidate[2*c_count:2*c_count+6]).copy()
        hazard[0] += effect[2]
        hazard[3] += effect[3]
        beta = float(sm_day._from_bounded_latent(
            candidate[2*c_count+6], bounds["beta"]
        ))
        return sd, p_switch, hazard, beta

    def block_nll(block_index, candidate, effect, posterior=False):
        block = blocks[block_index]
        sd, p_switch, hazard, beta = unpack(candidate, effect, block_index)
        total, count = 0.0, 0
        details = []
        for c, dataset in block["datasets"].items():
            acquisition, loss = _rates(hazard, difficulty, c)
            evaluated = _evaluate_typical_sm3(
                dataset, sd[c], beta, sigma, p_switch[c], acquisition, loss,
                block["config"], block["gate"], return_posterior=posterior,
            )
            total += evaluated["nll_per_obs"] * evaluated["n_obs"]
            count += evaluated["n_obs"]
            details.append((c, acquisition, loss, evaluated))
        return total, count, details

    total_obs = sum(block_nll(b, theta, effects[b])[1] for b in range(b_count))
    history, started = [], perf_counter()
    for cycle in range(int(block_cycles)):
        previous = np.r_[theta, effects.ravel(), tau]
        for b in range(b_count):
            def random_objective(value):
                return (
                    block_nll(b, theta, value)[0]
                    + .5 * np.sum((np.asarray(value) / tau) ** 2)
                )
            result = minimize(
                random_objective, effects[b], method="L-BFGS-B",
                bounds=[(-3.0, 3.0)] * 4,
                options={"maxiter": int(maxiter), "ftol": 1e-9},
            )
            effects[b] = result.x
        def fixed_objective(value):
            return sum(
                block_nll(b, value, effects[b])[0] for b in range(b_count)
            ) / total_obs
        result = minimize(
            fixed_objective, theta, method="L-BFGS-B", bounds=fixed_bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-9},
        )
        theta = result.x
        posterior_variance = np.zeros_like(effects)
        for b in range(b_count):
            def posterior_objective(value):
                return (
                    block_nll(b, theta, value)[0]
                    + .5 * np.sum((np.asarray(value) / tau) ** 2)
                )
            hessian = sm_day._numeric_hessian(posterior_objective, effects[b])
            covariance = np.linalg.pinv(
                .5 * (hessian + hessian.T) + np.eye(4) * 1e-6
            )
            posterior_variance[b] = np.maximum(np.diag(covariance), 0.0)
        tau = np.clip(np.sqrt(np.mean(
            effects ** 2 + posterior_variance, axis=0
        )), *random_sd_bounds)
        change = float(np.max(np.abs(
            np.r_[theta, effects.ravel(), tau] - previous
        )))
        history.append({
            "cycle": cycle + 1, "nll_per_obs": fixed_objective(theta),
            "max_parameter_change": change,
            "tau_log_sensory": tau[0], "tau_log_switch_rate": tau[1],
            "tau_log_acquisition": tau[2], "tau_log_loss": tau[3],
        })
        print(f"SM3 joint cycle {cycle+1}/{block_cycles}: NLL/obs="
              f"{history[-1]['nll_per_obs']:.4f}, max change={change:.4g}")
        if change < block_tol:
            break
    parameter_rows, total, count = [], 0.0, 0
    for b, block in enumerate(blocks):
        value, n_obs, details = block_nll(b, theta, effects[b], posterior=True)
        total += value
        count += n_obs
        sd, p_switch, hazard, beta = unpack(theta, effects[b], b)
        switch_rate = np.exp(theta[c_count:2*c_count] + effects[b, 1])
        evaluated_for = {c: (acquisition, loss, evaluated) for c, acquisition, loss, evaluated in details}
        for c in block.get("condition_indices", evaluated_for):
            acquisition, loss = _rates(hazard, difficulty, c)
            evaluated = evaluated_for.get(c, (None, None, None))[2]
            mean_p_n = np.nan
            if evaluated is not None:
                mask = evaluated["score_mask"]
                p_n = evaluated["smoothed"][:, :, 2]
                mean_p_n = float(np.nanmean(p_n[mask]))
            parameter_rows.append({
                "block": block["block"],
                "backgroundNoiseLvl": pairs[c][0],
                "targetVisibility": pairs[c][1],
                "sensory_sd_typical_speed": sd[c], "p_switch": p_switch[c],
                "switch_rate_per_s": switch_rate[c],
                "acquisition_rate_per_s": acquisition,
                "loss_rate_per_s": loss, "beta_velocity": beta,
                "sigma_motor": sigma,
                "sensorimotor_latency_ms": calibration[
                    "sensorimotor_latency_ms"
                ],
                "train_nll_per_obs": evaluated["nll_per_obs"] if evaluated is not None else np.nan,
                "train_n_obs": evaluated["n_obs"] if evaluated is not None else 0,
                "mean_p_nontracking": mean_p_n,
                "random_log_sensory": effects[b, 0],
                "random_log_switch_rate": effects[b, 1],
                "random_log_acquisition": effects[b, 2],
                "random_log_loss": effects[b, 3],
            })
    hazard = theta[2*c_count:2*c_count+6]
    return {
        "schema": (
            "targetidsens3-distance-gated-day-block-re-shared-beta-v3"
        ),
        "condition_pairs": pairs, "difficulty": difficulty,
        "block_parameter_table": pd.DataFrame(parameter_rows),
        "fixed_sensory_sd_typical_speed": np.exp(theta[:c_count]),
        "fixed_switch_rate_per_s": np.exp(theta[c_count:2*c_count]),
        "fixed_p_switch": tid._switch_log_rate_to_probability(
            theta[c_count:2*c_count], switch_reference_dt
        ),
        "fixed_hazard_theta": hazard,
        "fixed_beta_velocity": float(sm_day._from_bounded_latent(
            theta[2*c_count+6], bounds["beta"]
        )),
        "block_beta_velocity": np.repeat(
            sm_day._from_bounded_latent(
                theta[2*c_count+6], bounds["beta"]
            ), b_count,
        ),
        "block_random_effects": effects,
        "random_effect_sd": {
            "log_sensory": tau[0], "log_switch_rate": tau[1],
            "log_acquisition": tau[2], "log_loss": tau[3],
        },
        "history": pd.DataFrame(history),
        "train_metrics": {"n_obs": count, "nll_per_obs": total / count},
        "config": {
            "block_cycles": int(block_cycles), "block_tol": float(block_tol),
            "maxiter": int(maxiter),
            "sensory_sd_bounds": tuple(map(float, sensory_sd_bounds)),
            "p_switch_bounds": tuple(map(float, p_switch_bounds)),
            "beta_velocity_bounds": tuple(map(float, beta_velocity_bounds)),
            "hazard_rate_bounds": tuple(map(float, hazard_rate_bounds)),
            "difficulty_slope_bounds": tuple(map(float, difficulty_slope_bounds)),
            "random_sd_bounds": tuple(map(float, random_sd_bounds)),
            "switch_parameterization": "log_rate_per_s",
            "switch_reference_dt": switch_reference_dt,
            "sensory_reference_speed_normalized": (
                SENSORY_REFERENCE_SPEED_NORMALIZED
            ),
            "block_random_effects": [
                "sensory_sd_typical_speed", "p_switch",
                "acquisition_rate_per_s", "loss_rate_per_s",
            ],
            "shared_parameters": ["beta_velocity"],
        },
        "elapsed_seconds": perf_counter() - started,
    }


def fit_sm3_day_joint(
    independent, *, block_cycles=15, block_tol=1e-3, maxiter=80,
    sensory_sd_bounds=(1e-3, 30.0), p_switch_bounds=(1e-4, 0.5),
    beta_velocity_bounds=(0.0, 3.0), hazard_rate_bounds=(1e-3, 20.0),
    difficulty_slope_bounds=(0.0, 3.0), random_sd_bounds=(0.02, 2.0),
):
    """Fit the full-data distance-gated three-state day hierarchy."""
    pairs, difficulty, blocks, rows, block_rows = _context(independent)
    model = _fit_joint_context(
        pairs, difficulty, blocks, rows, block_rows,
        independent["calibration"], block_cycles=block_cycles,
        block_tol=block_tol, maxiter=maxiter,
        sensory_sd_bounds=sensory_sd_bounds, p_switch_bounds=p_switch_bounds,
        beta_velocity_bounds=beta_velocity_bounds,
        hazard_rate_bounds=hazard_rate_bounds,
        difficulty_slope_bounds=difficulty_slope_bounds,
        random_sd_bounds=random_sd_bounds,
    )
    model["independent"] = independent
    model["calibration"] = independent["calibration"]
    return model


def _score_fold(independent, fitted, fold, compare_independent=True):
    output = []
    table = fitted["block_parameter_table"]
    pooled = float(independent["two_stage"]["pooled_speed_scale"])
    for result in independent["block_results"]:
        block = int(result["block"])
        model = result["model"]
        base = model["sensory_model"]
        data = dict(base["_data"])
        ratio = float(base["config"]["speed_scale"]) / pooled
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            data[name] = np.asarray(data[name]) * ratio
        fold_result = next(value for value in model["fold_results"]
                           if int(value["fold"]) == int(fold))
        config = dict(model["config"])
        config["current_latency_seconds"] = (
            float(independent["calibration"]["sensorimotor_latency_ms"]) / 1000.0
        )
        for independent_fit in fold_result["condition_fits"]:
            bg = float(independent_fit["backgroundNoiseLvl"])
            visibility = float(independent_fit["targetVisibility"])
            selected = table[
                (table.block.astype(int) == block)
                & np.isclose(table.backgroundNoiseLvl, bg)
                & np.isclose(table.targetVisibility, visibility)
            ]
            if len(selected) != 1:
                raise RuntimeError("Could not resolve matched SM3 parameters")
            fit = selected.iloc[0]
            rows = np.asarray(independent_fit["test_rows"], dtype=int)
            if not len(rows):
                continue
            evaluated = _evaluate_typical_sm3(
                tid._targetidsens_subset(data, rows),
                fit.sensory_sd_typical_speed, fit.beta_velocity,
                fit.sigma_motor, fit.p_switch,
                fit.acquisition_rate_per_s, fit.loss_rate_per_s,
                config, model["nontracking_emission_model"],
            )
            n_obs = int(evaluated["n_obs"])
            output.append({
                "fold": int(fold), "block": block,
                "backgroundNoiseLvl": bg, "targetVisibility": visibility,
                "n_obs": n_obs,
                "independent_nll_sum": (
                    independent_fit["test_nll_per_obs"] * n_obs
                    if compare_independent else np.nan
                ),
                "random_effect_nll_sum": evaluated["nll_per_obs"] * n_obs,
            })
    return pd.DataFrame(output)


def _fit_cv_fold(independent, fold, kwargs, compare_independent):
    pairs, difficulty, blocks, rows, block_rows = _context(independent, fold)
    fitted = _fit_joint_context(
        pairs, difficulty, blocks, rows, block_rows,
        independent["calibration"], **kwargs,
    )
    from sm3_history import population_parameter_table
    return {
        "fold": int(fold), "scores": _score_fold(
            independent, fitted, fold,
            compare_independent=compare_independent,
        ),
        "block_parameter_table": fitted["block_parameter_table"].copy(),
        "population_parameter_table": population_parameter_table(fitted),
        "history": fitted["history"].copy(),
        "random_effect_sd": dict(fitted["random_effect_sd"]),
        "converged": bool(
            fitted["history"].iloc[-1].max_parameter_change
            <= kwargs["block_tol"]
        ),
    }


def fit_sm3_day_random_effect_cv(
    independent, *, block_cycles=15, block_tol=1e-3, maxiter=80,
    n_jobs=1, sensory_sd_bounds=(1e-3, 30.0),
    p_switch_bounds=(1e-4, 0.5), beta_velocity_bounds=(0.0, 3.0),
    hazard_rate_bounds=(1e-3, 20.0), difficulty_slope_bounds=(0.0, 3.0),
    random_sd_bounds=(0.02, 2.0),
    compare_independent=True,
):
    """Matched held-out comparison of independent and random-effect SM3."""
    if independent["two_stage"].get("pooled_condition_support", False):
        compare_independent = False
    n_folds = len(independent["block_results"][0]["model"]["fold_results"])
    folds = list(range(1, n_folds + 1))
    kwargs = {
        "block_cycles": int(block_cycles), "block_tol": float(block_tol),
        "maxiter": int(maxiter),
        "sensory_sd_bounds": sensory_sd_bounds,
        "p_switch_bounds": p_switch_bounds,
        "beta_velocity_bounds": beta_velocity_bounds,
        "hazard_rate_bounds": hazard_rate_bounds,
        "difficulty_slope_bounds": difficulty_slope_bounds,
        "random_sd_bounds": random_sd_bounds,
    }
    print(f"Random-effect SM3 CV folds: 0/{n_folds} finished")
    if int(n_jobs) == 1:
        results = []
        for index, fold in enumerate(folds, start=1):
            results.append(_fit_cv_fold(
                independent, fold, kwargs, bool(compare_independent)
            ))
            print(f"Random-effect SM3 CV folds: {index}/{n_folds} finished")
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel SM3 CV requires joblib") from exc
        results = Parallel(n_jobs=int(n_jobs), verbose=10)(
            delayed(_fit_cv_fold)(
                independent, fold, kwargs, bool(compare_independent)
            ) for fold in folds
        )
        results.sort(key=lambda value: value["fold"])
    scores = pd.concat([value["scores"] for value in results], ignore_index=True)

    def summarize(group):
        n_obs = int(group.n_obs.sum())
        independent_nll = (
            group.independent_nll_sum.sum() / n_obs
            if bool(compare_independent) else np.nan
        )
        random_nll = group.random_effect_nll_sum.sum() / n_obs
        return pd.Series({
            "n_obs": n_obs,
            "independent_cv_nll_per_obs": independent_nll,
            "random_effect_cv_nll_per_obs": random_nll,
            "random_effect_nll_advantage": independent_nll - random_nll,
        })

    by_block = scores.groupby("block").apply(
        summarize, include_groups=False
    ).reset_index()
    aggregate = summarize(scores).to_frame().T
    aggregate.insert(0, "block", "all")
    convergence = pd.DataFrame([{
        "fold": value["fold"], "converged": value["converged"],
        "cycles": len(value["history"]),
        "final_max_parameter_change": float(
            value["history"].iloc[-1].max_parameter_change
        ),
    } for value in results])
    return {
        "schema": (
            "targetidsens3-distance-gated-day-random-effect-cv-"
            "shared-beta-v2"
        ),
        "fold_results": results, "scores": scores,
        "comparison_by_block": by_block,
        "comparison_aggregate": aggregate,
        "convergence": convergence,
        "includes_independent_comparison": bool(compare_independent),
        "config": dict(
            kwargs, n_folds=n_folds, n_jobs=int(n_jobs),
            shared_beta_velocity=True,
        ),
    }


def check_sm3_day_joint_convergence(model, tol=None, requested_cycles=None):
    history = model["history"]
    tolerance = float(model["config"]["block_tol"] if tol is None else tol)
    requested = int(
        model["config"]["block_cycles"]
        if requested_cycles is None else requested_cycles
    )
    final_change = float(history.iloc[-1].max_parameter_change)
    converged = final_change <= tolerance
    summary = pd.DataFrame([{
        "status": "converged" if converged else "cycle limit reached",
        "cycles_completed": len(history), "cycles_requested": requested,
        "final_max_parameter_change": final_change,
        "required_tolerance": tolerance,
        "final_nll_per_obs": float(history.iloc[-1].nll_per_obs),
    }])
    tau_columns = [column for column in history if column.startswith("tau_")]
    tau = pd.DataFrame({
        "random_effect": [column.removeprefix("tau_") for column in tau_columns],
        "initial_sd": [history[column].iloc[0] for column in tau_columns],
        "final_sd": [history[column].iloc[-1] for column in tau_columns],
    })
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.cycle, history.nll_per_obs, marker="o")
    axes[0].set(xlabel="cycle", ylabel="training NLL / observation")
    for column in tau_columns:
        axes[1].plot(history.cycle, history[column], marker="o",
                     label=column.removeprefix("tau_"))
    axes[1].set(xlabel="cycle", ylabel="random-effect SD")
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    figure.tight_layout()
    return {"summary": summary, "tau_summary": tau, "figure": figure,
            "converged": converged}


def plot_sm3_day_parameters(model, *, title=None):
    table = (model["parameter_table"] if "parameter_table" in model
             else model["block_parameter_table"])
    blocks = sorted(table.block.unique())
    colors = dict(zip(blocks, plt.cm.tab10(np.linspace(0, .8, len(blocks)))))
    conditions = sorted({_pair(row) for _, row in table.iterrows()}, key=_pair_key)
    x_for = {pair: index for index, pair in enumerate(conditions)}
    specs = [
        ("sensory_sd_typical_speed", "sensory SD at typical speed"),
        ("p_switch", "p_switch / step"),
        ("acquisition_rate_per_s", "acquisition rate (1/s)"),
        ("loss_rate_per_s", "loss rate (1/s)"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, (column, label) in zip(axes.ravel()[:4], specs):
        for block in blocks:
            selected = table[table.block == block]
            x = [x_for[_pair(row)] for _, row in selected.iterrows()]
            axis.plot(x, selected[column], "o-", color=colors[block],
                      label=f"block {int(block)}")
        axis.set_xticks(range(len(conditions)), [
            f"bg={pair[0]:g}\nvis={pair[1]:g}" for pair in conditions
        ])
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
    first = table.groupby("block").first().reset_index()
    if "shared-beta" in str(model.get("schema", "")):
        axes[1, 1].scatter(0, first.beta_velocity.mean(), s=65,
                           color="#4c78a8")
        axes[1, 1].set(
            xticks=[0], xticklabels=["shared"], xlim=(-.5, .5),
            ylabel="beta velocity",
        )
        axes[1, 1].grid(axis="y", alpha=.2)
    else:
        axes[1, 1].scatter(first.block, first.beta_velocity,
                           c=[colors[value] for value in first.block], s=65)
        axes[1, 1].set(xlabel="block", ylabel="beta velocity")
        axes[1, 1].grid(alpha=.2)
    axes[1, 2].axis("off")
    calibration = model["calibration"]
    axes[1, 2].text(
        .05, .8,
        f"Fixed one-target calibration\n\n"
        f"sigma motor = {calibration['sigma_motor']:.3f}\n"
        f"sensorimotor latency = "
        f"{calibration['sensorimotor_latency_ms']:.1f} ms",
        transform=axes[1, 2].transAxes, va="top",
    )
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle(title or "Distance-gated three-state day parameters")
    return figure, axes


def sm3_day_shrinkage_table(independent, joint):
    """Summarize across-block dispersion before and after partial pooling."""
    left = independent["parameter_table"]
    right = joint["block_parameter_table"]
    rows = []
    for column in (
        "sensory_sd_typical_speed", "p_switch", "acquisition_rate_per_s",
        "loss_rate_per_s",
    ):
        independent_sd = left.groupby(
            ["backgroundNoiseLvl", "targetVisibility"]
        )[column].std(ddof=1).mean()
        joint_sd = right.groupby(
            ["backgroundNoiseLvl", "targetVisibility"]
        )[column].std(ddof=1).mean()
        rows.append({
            "parameter": column,
            "independent_mean_between_block_sd": independent_sd,
            "random_effect_mean_between_block_sd": joint_sd,
            "shrinkage_percent": 100.0 * (1.0 - joint_sd / independent_sd)
            if independent_sd > 0 else np.nan,
        })
    independent_beta = left.groupby("block").beta_velocity.first()
    joint_beta = right.groupby("block").beta_velocity.first()
    independent_sd = independent_beta.std(ddof=1)
    joint_sd = joint_beta.std(ddof=1)
    rows.append({
        "parameter": "beta_velocity",
        "independent_mean_between_block_sd": independent_sd,
        "random_effect_mean_between_block_sd": joint_sd,
        "shrinkage_percent": 100.0 * (1.0 - joint_sd / independent_sd)
        if independent_sd > 0 else np.nan,
    })
    return pd.DataFrame(rows)


def plot_sm3_day_parameter_comparison(independent, joint):
    """Plot independent estimates against matched random-effect modes."""
    keys = ["block", "backgroundNoiseLvl", "targetVisibility"]
    columns = [
        "sensory_sd_typical_speed", "p_switch", "acquisition_rate_per_s",
        "loss_rate_per_s", "beta_velocity",
    ]
    merged = independent["parameter_table"][keys + columns].merge(
        joint["block_parameter_table"][keys + columns], on=keys,
        suffixes=("_independent", "_random_effect"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for axis, column in zip(axes.ravel(), columns):
        x = merged[f"{column}_independent"]
        y = merged[f"{column}_random_effect"]
        axis.scatter(x, y, c=merged.block, cmap="tab10", s=50, alpha=.8)
        lower = float(min(x.min(), y.min())); upper = float(max(x.max(), y.max()))
        axis.plot([lower, upper], [lower, upper], "--", color=".5")
        axis.set(xlabel="independent", ylabel="random-effect mode", title=column)
        axis.grid(alpha=.2)
    axes.ravel()[-1].axis("off")
    figure.suptitle("Distance-gated SM3 parameter shrinkage")
    return figure, axes


def plot_sm3_day_random_effect_cv(cv_result):
    table = cv_result["comparison_by_block"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(table)); width = .36
    axes[0].bar(x-width/2, table.independent_cv_nll_per_obs, width,
                label="independent")
    axes[0].bar(x+width/2, table.random_effect_cv_nll_per_obs, width,
                label="random effects")
    labels = [f"block {int(value)}" for value in table.block]
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("held-out NLL / observation")
    axes[0].legend(frameon=False)
    colors = ["#4c78a8" if value >= 0 else "#e45756"
              for value in table.random_effect_nll_advantage]
    axes[1].bar(x, table.random_effect_nll_advantage, color=colors)
    axes[1].axhline(0, color=".3", lw=1)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("independent NLL - random-effect NLL")
    axes[1].set_title("positive = random effects predict better")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    figure.suptitle("Matched held-out distance-gated SM3 comparison")
    figure.tight_layout()
    return figure, axes


def _resolve_trial(independent, random_cv, block, trial_no):
    result = next(value for value in independent["block_results"]
                  if int(value["block"]) == int(block))
    model = result["model"]
    base = model["sensory_model"]
    data = base["_data"]
    matches = np.flatnonzero(np.asarray(model["trial_idx"]) == int(trial_no))
    if len(matches) != 1:
        raise ValueError("Trial could not be resolved uniquely")
    row = int(matches[0]); fold = int(model["fold_for_row"][row])
    bg = float(data["background"][row]); vis = float(data["visibility"][row])
    random_fold = next(value for value in random_cv["fold_results"]
                       if int(value["fold"]) == fold)
    selected = random_fold["block_parameter_table"]
    selected = selected[
        (selected.block.astype(int) == int(block))
        & np.isclose(selected.backgroundNoiseLvl, bg)
        & np.isclose(selected.targetVisibility, vis)
    ]
    if len(selected) != 1:
        raise RuntimeError("Random-effect trial parameters are ambiguous")
    return model, base, data, row, fold, bg, vis, selected.iloc[0]


def _faded_prediction_line(
    axis, time, values, tracking_probability, *, color, linestyle, label,
    linewidth=2.2, minimum_alpha=0.10,
):
    """Plot line segments with opacity proportional to P(tracked)."""
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    tracking_probability = np.asarray(tracking_probability, dtype=float)
    valid = (
        np.isfinite(time[:-1]) & np.isfinite(time[1:])
        & np.isfinite(values[:-1]) & np.isfinite(values[1:])
    )
    points = np.column_stack([time, values])
    segments = np.stack([points[:-1], points[1:]], axis=1)[valid]
    if not len(segments):
        return None
    paired_probability = np.column_stack([
        tracking_probability[:-1], tracking_probability[1:]
    ])
    finite_probability = np.isfinite(paired_probability)
    probability_count = finite_probability.sum(axis=1)
    strength = np.zeros(len(paired_probability), dtype=float)
    has_probability = probability_count > 0
    strength[has_probability] = np.where(
        finite_probability[has_probability],
        paired_probability[has_probability],
        0.0,
    ).sum(axis=1) / probability_count[has_probability]
    strength = strength[valid]
    alpha = minimum_alpha + (1.0 - minimum_alpha) * np.clip(
        strength, 0.0, 1.0
    )
    rgba = np.tile(to_rgba(color), (len(segments), 1))
    rgba[:, 3] = alpha
    collection = LineCollection(
        segments, colors=rgba, linewidths=linewidth,
        linestyles=linestyle, label=label, zorder=4,
    )
    axis.add_collection(collection)
    return collection


def _shade_nontracking(axis, time, p_nontracking, threshold):
    """Shade contiguous intervals exceeding the selected P(N) threshold."""
    time = np.asarray(time, dtype=float)
    probability = np.asarray(p_nontracking, dtype=float)
    active = np.isfinite(time) & np.isfinite(probability) & (
        probability >= float(threshold)
    )
    changes = np.diff(np.r_[False, active, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    for start, stop in zip(starts, stops):
        local = probability[start:stop]
        strength = float(np.nanmean(local))
        fraction = np.clip(
            (strength - threshold) / max(1.0 - threshold, 1e-9), 0.0, 1.0
        )
        left = time[start]
        right = time[stop - 1]
        if stop < len(time) and np.isfinite(time[stop]):
            right = 0.5 * (right + time[stop])
        if start > 0 and np.isfinite(time[start - 1]):
            left = 0.5 * (left + time[start - 1])
        axis.axvspan(
            left, right, color="0.75", alpha=.08 + .18 * fraction,
            linewidth=0, zorder=0,
        )


def explore_sm3_day_random_effect_cv_trial(
    independent, random_cv, *, block=None, trial_no=None, show_reward_peak=False,
):
    """Compare matched held-out independent and random-effect SM3 trials."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError("The explorer requires ipywidgets") from exc
    show_independent = bool(random_cv.get(
        "includes_independent_comparison", True
    ))
    block_values = sorted(value["block"] for value in independent["block_results"])
    block = int(block_values[0] if block is None else block)

    def options(selected_block):
        result = next(value for value in independent["block_results"]
                      if int(value["block"]) == int(selected_block))
        model = result["model"]; data = model["sensory_model"]["_data"]
        return [(
            f"Trial {number}: bg={data['background'][row]:g}, "
            f"vis={data['visibility'][row]:g}", int(number)
        ) for row, number in enumerate(model["trial_idx"])]

    trial_options = options(block)
    available = [value for _, value in trial_options]
    trial_no = available[0] if trial_no not in available else int(trial_no)
    block_widget = widgets.Dropdown(
        options=[(f"Block {value}", value) for value in block_values],
        value=block, description="Block:", layout=widgets.Layout(width="190px")
    )
    trial_widget = widgets.Dropdown(
        options=trial_options, value=trial_no, description="Trial:",
        layout=widgets.Layout(width="460px")
    )
    state_widget = widgets.Dropdown(
        options=[("Smoothed", "smoothed"), ("Filtered", "filtered"),
                 ("Predictive", "predictive")],
        value="smoothed", description="States:",
        layout=widgets.Layout(width="240px")
    )
    show_random_prediction_widget = widgets.Checkbox(
        value=False, description="Show random-effects gaze prediction",
        indent=False, layout=widgets.Layout(width="290px"),
    )
    show_independent_prediction_widget = widgets.Checkbox(
        value=False, description="Show independent gaze prediction",
        indent=False, layout=widgets.Layout(width="270px"),
    )
    show_reward_peak_widget = widgets.Checkbox(
        value=bool(show_reward_peak), description="Show reward peak",
        indent=False, layout=widgets.Layout(width="180px"),
    )
    show_nontracking_background_widget = widgets.Checkbox(
        value=False, description="Show RE high-P(N) background",
        indent=False, layout=widgets.Layout(width="245px"),
    )
    show_target_switch_widget = widgets.Checkbox(
        value=False, description="Show RE TLeft ↔ TRight switches",
        indent=False, layout=widgets.Layout(width="245px"),
    )
    show_target_acquisition_widget = widgets.Checkbox(
        value=False, description="Show RE target acquisitions",
        indent=False, layout=widgets.Layout(width="225px"),
    )
    show_target_loss_widget = widgets.Checkbox(
        value=False, description="Show RE target losses",
        indent=False, layout=widgets.Layout(width="205px"),
    )
    n_threshold_widget = widgets.FloatSlider(
        value=.5, min=0.0, max=.95, step=.05,
        description="Shade P(N) >=",
        readout_format=".2f", continuous_update=False,
        layout=widgets.Layout(width="330px"),
        style={"description_width": "110px"},
    )
    output = widgets.Output()

    def render(change=None):
        with output:
            clear_output(wait=True)
            (model, base, data, row, fold, bg, vis,
             fit) = _resolve_trial(
                independent, random_cv, block_widget.value, trial_widget.value
            )
            evaluation_data = dict(data)
            ratio = float(base["config"]["speed_scale"]) / float(
                independent["two_stage"]["pooled_speed_scale"]
            )
            for name in ("sensory_speed_normalized_1",
                         "sensory_speed_normalized_2"):
                evaluation_data[name] = np.asarray(data[name]) * ratio
            config = dict(model["config"])
            config["current_latency_seconds"] = fit.sensorimotor_latency_ms / 1000.0
            evaluated = _evaluate_typical_sm3(
                tid._targetidsens_subset(evaluation_data, [row]),
                fit.sensory_sd_typical_speed, fit.beta_velocity, fit.sigma_motor,
                fit.p_switch, fit.acquisition_rate_per_s, fit.loss_rate_per_s,
                config, model["nontracking_emission_model"],
                return_posterior=True,
            )
            key = state_widget.value
            random_prob = np.asarray(evaluated[key][0]).copy()
            independent_prob = None
            if show_independent:
                independent_prob = np.asarray(model[f"cv_{key}"][row]).copy()
            valid = np.asarray(data.get("gaze_available", data["mask"])[row], bool)
            random_prob[~valid] = np.nan
            if show_independent:
                independent_prob[~valid] = np.nan
            random_tracking = np.sum(random_prob[:, :2], axis=1)
            independent_tracking = None
            shade_probability = random_prob[:, 2]
            if show_independent:
                independent_tracking = np.sum(independent_prob[:, :2], axis=1)

            def predicted(probability, means):
                tracked = probability[:, 0] + probability[:, 1]
                p_left = np.divide(probability[:, 0], tracked,
                    out=np.full(len(tracked), np.nan), where=tracked > 0)
                return (p_left[:, None] * means[:, 0, :]
                        + (1-p_left[:, None]) * means[:, 1, :])

            random_prediction = predicted(random_prob, evaluated["mu"][0])
            independent_prediction = None
            if show_independent:
                independent_prediction = predicted(
                    independent_prob, model["cv_mu"][row]
                )
            random_prediction[~valid] = np.nan
            if show_independent:
                independent_prediction[~valid] = np.nan
            step_data = data.get("step")
            step = None if step_data is None else np.asarray(step_data[row])
            t = sm_day._monotonic_plot_time(
                data["t_rel"][row], step, model["config"]["median_dt"]
            )
            figure, axes = plt.subplots(
                4, 1, figsize=(12, 10), sharex=True, constrained_layout=True,
                gridspec_kw={"height_ratios": (1, 1, .7, .6)}
            )
            for axis, component, label in zip(axes[:2], (0, 1), ("x", "y")):
                if show_nontracking_background_widget.value:
                    _shade_nontracking(
                        axis, t, shade_probability, n_threshold_widget.value
                    )
                axis.plot(t, data["x1"][row, :, component], color="tab:orange",
                          label="TLeft")
                axis.plot(t, data["x2"][row, :, component], color="tab:blue",
                          label="TRight")
                axis.plot(t, data["gaze"][row, :, component], color="black",
                          label="Gaze")
                if (show_independent
                        and show_independent_prediction_widget.value):
                    _faded_prediction_line(
                        axis, t, independent_prediction[:, component],
                        independent_tracking, color="#7b3294", linestyle="--",
                        linewidth=2, label="Independent CV",
                    )
                if show_random_prediction_widget.value:
                    _faded_prediction_line(
                        axis, t, random_prediction[:, component], random_tracking,
                        color="#d01c8b", linestyle=":", linewidth=2.4,
                        label="Random-effects CV",
                    )
                axis.set_ylabel(f"{label} ({model['position_unit']})")
            sm_day._plot_trial_reward_peak(
                axes[:2], data, row, show=show_reward_peak_widget.value
            )
            for state, label, color in ((0, "P(TLeft)", "tab:orange"),
                                        (1, "P(TRight)", "tab:blue")):
                axes[2].plot(
                    t, random_prob[:, state], color=color, label=label
                )
            if show_nontracking_background_widget.value:
                _shade_nontracking(
                    axes[2], t, shade_probability, n_threshold_widget.value
                )
            axes[2].set(
                ylabel="State probability", ylim=(-.02, 1.02),
                title="Target-state probabilities",
            )
            axes[2].legend(ncol=2, frameon=False)
            if show_independent:
                axes[3].plot(t, independent_prob[:, 2], "--", color="#7b3294",
                             lw=2, label="Independent P(N)")
            axes[3].plot(t, random_prob[:, 2], ":", color="#d01c8b",
                         lw=2.4, label="Random-effects P(N)")
            if show_nontracking_background_widget.value:
                _shade_nontracking(
                    axes[3], t, shade_probability, n_threshold_widget.value
                )
            axes[3].set(xlabel="Time from trial start (s)", ylabel="P(N)",
                        ylim=(-.02, 1.02))
            axes[3].legend(frameon=False)

            finite_state = np.all(np.isfinite(random_prob), axis=1)
            hard_state = np.full(len(t), -1, dtype=int)
            hard_state[finite_state] = np.argmax(
                random_prob[finite_state], axis=1
            )
            transitions = {
                "switch": [], "acquisition": [], "loss": [],
            }
            for time_index in range(1, len(t)):
                previous = hard_state[time_index - 1]
                current = hard_state[time_index]
                if previous < 0 or current < 0 or previous == current:
                    continue
                if previous < 2 and current < 2:
                    transitions["switch"].append(t[time_index])
                elif previous == 2 and current < 2:
                    transitions["acquisition"].append(t[time_index])
                elif previous < 2 and current == 2:
                    transitions["loss"].append(t[time_index])

            event_specs = [
                (
                    show_target_switch_widget.value, "switch", "0.15",
                    "TLeft ↔ TRight switch",
                ),
                (
                    show_target_acquisition_widget.value, "acquisition",
                    "#009E73", "Target acquisition",
                ),
                (
                    show_target_loss_widget.value, "loss", "#D55E00",
                    "Target loss",
                ),
            ]
            for enabled, event_name, color, event_label in event_specs:
                if not enabled:
                    continue
                for event_index, event_time in enumerate(
                    transitions[event_name]
                ):
                    for axis_index, axis in enumerate(axes):
                        label = (
                            event_label
                            if axis_index == 0 and event_index == 0
                            else "_nolegend_"
                        )
                        axis.axvline(
                            event_time, color=color, ls="--", lw=1.25,
                            alpha=.85, label=label,
                        )

            handles, labels = axes[0].get_legend_handles_labels()
            if show_nontracking_background_widget.value:
                handles.append(
                    Patch(facecolor="0.75", alpha=.2, edgecolor="none")
                )
                labels.append("Random-effects: high P(N)")
            axes[0].legend(
                handles, labels, ncol=3, frameon=False, fontsize=8
            )
            for axis in axes:
                axis.grid(alpha=.2)
            figure.suptitle(
                f"Held-out SM3 trial {trial_widget.value}, block "
                f"{block_widget.value}, fold {fold}; bg={bg:g}, vis={vis:g}; "
                f"{key} states; opacity = P(tracked)"
            )
            plt.show(); plt.close(figure)

    def change_block(change):
        if change["name"] == "value":
            new_options = options(change["new"])
            trial_widget.options = new_options
            trial_widget.value = new_options[0][1]
            render()

    block_widget.observe(change_block, names="value")
    trial_widget.observe(render, names="value")
    state_widget.observe(render, names="value")
    n_threshold_widget.observe(render, names="value")
    show_random_prediction_widget.observe(render, names="value")
    show_independent_prediction_widget.observe(render, names="value")
    show_reward_peak_widget.observe(render, names="value")
    show_nontracking_background_widget.observe(render, names="value")
    show_target_switch_widget.observe(render, names="value")
    show_target_acquisition_widget.observe(render, names="value")
    show_target_loss_widget.observe(render, names="value")
    prediction_controls = [show_random_prediction_widget]
    if show_independent:
        prediction_controls.append(show_independent_prediction_widget)
    interface = widgets.VBox([
        widgets.HBox([block_widget, trial_widget, state_widget]),
        widgets.HBox([*prediction_controls, show_reward_peak_widget]),
        widgets.HBox([
            show_nontracking_background_widget, show_target_switch_widget,
        ]),
        widgets.HBox([
            show_target_acquisition_widget, show_target_loss_widget,
        ]),
        n_threshold_widget, output
    ])
    display(interface); render()
    return interface


def _prediction_rows(independent, random_cv, hard_threshold):
    output = []
    animal = independent["day_data"]["animal"]
    date = independent["day_data"]["date"]
    pooled = float(independent["two_stage"]["pooled_speed_scale"])
    for result in independent["block_results"]:
        block = int(result["block"]); model = result["model"]
        base = model["sensory_model"]; data = base["_data"]
        evaluation_data = dict(data)
        ratio = float(base["config"]["speed_scale"]) / pooled
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            evaluation_data[name] = np.asarray(data[name]) * ratio
        centers = data.get("reward_center")
        for fold_result in model["fold_results"]:
            fold = int(fold_result["fold"])
            random_fold = next(value for value in random_cv["fold_results"]
                               if int(value["fold"]) == fold)
            for independent_fit in fold_result["condition_fits"]:
                bg = float(independent_fit["backgroundNoiseLvl"])
                vis = float(independent_fit["targetVisibility"])
                selected = random_fold["block_parameter_table"]
                selected = selected[
                    (selected.block.astype(int) == block)
                    & np.isclose(selected.backgroundNoiseLvl, bg)
                    & np.isclose(selected.targetVisibility, vis)
                ]
                fit = selected.iloc[0]
                rows = np.asarray(independent_fit["test_rows"], dtype=int)
                if not len(rows):
                    continue
                config = dict(model["config"])
                config["current_latency_seconds"] = fit.sensorimotor_latency_ms/1000
                evaluated = _evaluate_typical_sm3(
                    tid._targetidsens_subset(evaluation_data, rows),
                    fit.sensory_sd_typical_speed, fit.beta_velocity,
                    fit.sigma_motor, fit.p_switch,
                    fit.acquisition_rate_per_s, fit.loss_rate_per_s,
                    config, model["nontracking_emission_model"],
                    return_posterior=True,
                )
                predictive = evaluated["predictive"]
                filtered = evaluated["filtered"]
                smoothed = evaluated["smoothed"]
                switch_given_tracking = {}
                pairwise_by_estimate = {}
                for estimate in ("predictive", "filtered", "smoothed"):
                    pairwise = evaluated[f"{estimate}_pairwise"]
                    pairwise_by_estimate[estimate] = pairwise
                    tracking_pair_mass = np.sum(
                        pairwise[:, :, :2, :2], axis=(2, 3)
                    )
                    target_switch_mass = (
                        pairwise[:, :, 0, 1] + pairwise[:, :, 1, 0]
                    )
                    switch_given_tracking[estimate] = np.divide(
                        target_switch_mass,
                        tracking_pair_mass,
                        out=np.full(tracking_pair_mass.shape, np.nan),
                        where=tracking_pair_mass > 0,
                    )
                valid = evaluated["score_mask"]
                if centers is None:
                    p_closer = np.full(valid.shape, np.nan)
                else:
                    local_centers = np.asarray(centers)[rows]
                    d_left = np.linalg.norm(
                        data["x1"][rows] - local_centers[:, None, :], axis=2
                    )
                    d_right = np.linalg.norm(
                        data["x2"][rows] - local_centers[:, None, :], axis=2
                    )
                    p_closer = np.where(d_left <= d_right,
                                         smoothed[:, :, 0], smoothed[:, :, 1])
                    p_closer[~np.isfinite(d_left) | ~np.isfinite(d_right)] = np.nan
                hard_target = np.zeros(valid.shape)
                hard_target[smoothed[:, :, 0] > hard_threshold] = 1
                hard_target[smoothed[:, :, 1] > hard_threshold] = 2
                hard_target[~np.isfinite(smoothed[:, :, 0])] = np.nan
                hard_closer = tid._hard_state(p_closer, hard_threshold)
                effective_gain = np.sum(
                    smoothed[:, :, :2] * evaluated["gain"], axis=2
                )
                sensory_variance = evaluated.get("sensory_variance")
                if sensory_variance is None:
                    # Backward compatibility with tid evaluators loaded before
                    # sensory_variance became an explicit return field.
                    sensory_variance = (
                        np.asarray(evaluated["total_variance"], dtype=float)
                        - float(fit.sigma_motor) ** 2
                    )
                sensory_sd = np.sqrt(np.maximum(sensory_variance, 0.0))
                for local_row, time_index in zip(*np.where(valid)):
                    original = int(rows[local_row])
                    source_blocks = data.get("source_block")
                    output_block = (
                        block if source_blocks is None
                        else int(np.asarray(source_blocks)[original])
                    )
                    output.append({
                        "animal": animal, "date": date, "block": output_block,
                        "trial_no": int(data["trial_idx"][original]),
                        "step": data["step"][original, time_index],
                        "time_sec": data["t_rel"][original, time_index],
                        "fold": fold,
                        "condition": int(independent_fit["condition_index"]),
                        "backgroundNoiseLvl": bg, "targetVisibility": vis,
                        "sensorimotor_latency_ms": float(
                            fit.sensorimotor_latency_ms
                        ),
                        "predictive_pTLeft": predictive[local_row, time_index, 0],
                        "predictive_pTRight": predictive[local_row, time_index, 1],
                        "predictive_pNonTracking": predictive[local_row, time_index, 2],
                        "filtered_pTLeft": filtered[local_row, time_index, 0],
                        "filtered_pTRight": filtered[local_row, time_index, 1],
                        "filtered_pNonTracking": filtered[local_row, time_index, 2],
                        "smoothed_pTLeft": smoothed[local_row, time_index, 0],
                        "smoothed_pTRight": smoothed[local_row, time_index, 1],
                        "smoothed_pNonTracking": smoothed[local_row, time_index, 2],
                        "predictive_pSwitchGivenTracking": switch_given_tracking[
                            "predictive"
                        ][local_row, time_index],
                        "filtered_pSwitchGivenTracking": switch_given_tracking[
                            "filtered"
                        ][local_row, time_index],
                        "smoothed_pSwitchGivenTracking": switch_given_tracking[
                            "smoothed"
                        ][local_row, time_index],
                        "predictive_xiTLeftTLeft": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 0, 0],
                        "predictive_xiTLeftTRight": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 0, 1],
                        "predictive_xiTRightTLeft": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 1, 0],
                        "predictive_xiTRightTRight": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 1, 1],
                        "predictive_xiTLeftNonTracking": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 0, 2],
                        "predictive_xiTRightNonTracking": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 1, 2],
                        "predictive_xiNonTrackingTLeft": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 2, 0],
                        "predictive_xiNonTrackingTRight": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 2, 1],
                        "predictive_xiNonTrackingNonTracking": pairwise_by_estimate[
                            "predictive"
                        ][local_row, time_index, 2, 2],
                        "filtered_xiTLeftTLeft": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 0, 0],
                        "filtered_xiTLeftTRight": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 0, 1],
                        "filtered_xiTRightTLeft": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 1, 0],
                        "filtered_xiTRightTRight": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 1, 1],
                        "filtered_xiTLeftNonTracking": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 0, 2],
                        "filtered_xiTRightNonTracking": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 1, 2],
                        "filtered_xiNonTrackingTLeft": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 2, 0],
                        "filtered_xiNonTrackingTRight": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 2, 1],
                        "filtered_xiNonTrackingNonTracking": pairwise_by_estimate[
                            "filtered"
                        ][local_row, time_index, 2, 2],
                        "smoothed_xiTLeftTLeft": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 0, 0],
                        "smoothed_xiTLeftTRight": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 0, 1],
                        "smoothed_xiTRightTLeft": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 1, 0],
                        "smoothed_xiTRightTRight": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 1, 1],
                        "smoothed_xiTLeftNonTracking": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 0, 2],
                        "smoothed_xiTRightNonTracking": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 1, 2],
                        "smoothed_xiNonTrackingTLeft": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 2, 0],
                        "smoothed_xiNonTrackingTRight": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 2, 1],
                        "smoothed_xiNonTrackingNonTracking": pairwise_by_estimate[
                            "smoothed"
                        ][local_row, time_index, 2, 2],
                        "pTLeft": smoothed[local_row, time_index, 0],
                        "pCloser": p_closer[local_row, time_index],
                        "p_reward_nearest": p_closer[local_row, time_index],
                        "effective_K": effective_gain[local_row, time_index],
                        "sensory_sd_TLeft_deg": sensory_sd[
                            local_row, time_index, 0
                        ],
                        "sensory_sd_TRight_deg": sensory_sd[
                            local_row, time_index, 1
                        ],
                        "hardTLeft": hard_target[local_row, time_index],
                        "hardCloser": hard_closer[local_row, time_index],
                    })
    return pd.DataFrame(output)


def save_sm3_day_random_effect_cv(
    independent, random_cv, save_path=None, *, compress=3,
    hard_threshold=.9, overwrite=False, no_background_result=None,
    preserve_no_background=True, control_provenance=None, prediction_table=None,
):
    """Save complete SM3 fits and held-out predictions, including controls.

    Re-exports inherit compatible EXISTING isolated controls by default. This
    never refits controls or reverts the newer random-effects estimates.
    Incompatible existing controls raise instead of being silently dropped.
    """
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Saving SM3 requires joblib") from exc
    root = DEFAULT_TIDSM_ROOT if save_path is None else Path(save_path)
    fit_dir, pred_dir = root.expanduser().resolve()/"fits", root.expanduser().resolve()/"preds"
    fit_dir.mkdir(parents=True, exist_ok=True); pred_dir.mkdir(parents=True, exist_ok=True)
    animal = str(independent["day_data"]["animal"]).lower()
    date = str(independent["day_data"]["date"])
    stem = f"{animal}_{date}_targetidsens3_distance_gated_random_effect_cv"
    fit_path, pred_path = sm_day._available_sm_day_paths(
        fit_dir, pred_dir, stem, bool(overwrite)
    )
    artifact = {
        "schema": "targetidsens3-distance-gated-day-re-cv-export-v1",
        "animal": animal, "date": date, "independent": independent,
        "random_cv": random_cv, "hard_threshold": float(hard_threshold),
        "includes_independent_comparison": bool(random_cv.get(
            "includes_independent_comparison", True
        )),
        "no_background": no_background_result,
    }
    from sm3_exports import complete_prediction_rows, inherit_saved_controls, validate_precomputed_controls
    if preserve_no_background and no_background_result is None:
        artifact = inherit_saved_controls(artifact, fit_dir)
    if control_provenance is not None:
        artifact["no_background_provenance"] = dict(control_provenance)
    predictions = complete_prediction_rows(artifact) if prediction_table is None else prediction_table
    if prediction_table is not None:
        validate_precomputed_controls(artifact, predictions)
    artifact["prediction_coverage"] = sm_day.prediction_coverage_audit(
        independent["day_data"], predictions,
    )
    if (artifact.get("no_background") or {}).get("condition_results"):
        if predictions.empty or not np.isclose(predictions.backgroundNoiseLvl, -1).any():
            raise ValueError("Control fit exists but control predictions are absent; refusing incomplete SM3 export")
    elif preserve_no_background:
        import warnings
        warnings.warn("SM3 export has no fitted no-background controls and no compatible saved donor; control coverage remains incomplete", RuntimeWarning)
    # Build/validate both outputs before publishing the versioned pair. A
    # failed reconstruction must not leave a seemingly complete saved fit.
    temp_fit = fit_path.with_suffix(fit_path.suffix+".tmp")
    temp_pred = pred_path.with_suffix(pred_path.suffix+".tmp")
    try:
        joblib.dump(artifact, temp_fit, compress=int(compress))
        predictions.to_csv(temp_pred, index=False)
        temp_fit.replace(fit_path)
        temp_pred.replace(pred_path)
    finally:
        temp_fit.unlink(missing_ok=True)
        temp_pred.unlink(missing_ok=True)
    print(f"Saved day distance-gated SM3 CV fit: {fit_path}")
    print(f"Saved held-out SM3 random-effect predictions: {pred_path}")
    return {"fit": fit_path, "predictions": pred_path}


def load_sm3_day_fit(path):
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Loading SM3 requires joblib") from exc
    from cops_artifacts import load_joblib_portable
    artifact = load_joblib_portable(Path(path).expanduser().resolve())
    if artifact.get("schema") != "targetidsens3-distance-gated-day-re-cv-export-v1":
        raise TypeError("This is not a saved distance-gated SM3 day fit")
    return artifact
