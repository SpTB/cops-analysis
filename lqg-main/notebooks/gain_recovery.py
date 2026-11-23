"""Simulation-based parameter recovery for dynamic movement-gain models."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import least_squares

try:
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError:
    @contextmanager
    def threadpool_limits(*args, **kwargs):
        yield

import attract_lm


DEFAULT_SCENARIOS = (
    "fitted",
    "reward_coefficients_zero",
    "center_coefficients_zero",
    "reward_and_center_zero",
    "half_reward_center",
    "one_point_five_reward_center",
)


def load_two_stage_reference_models(
    directory, animals, *, model_name="linear_gain_coherence",
    stage_one_unit="day", paths=None,
):
    """Load saved two-stage fits and extract aggregate generating models.

    If explicit ``paths`` are omitted, the newest matching result for each
    animal is selected from ``directory``.
    """
    model_name = _validate_model_name(model_name)
    directory = Path(directory)
    animals = attract_lm.normalize_animals(animals)
    explicit = {} if paths is None else {
        str(animal): Path(path) for animal, path in dict(paths).items()
    }
    saved_results = {}
    reference_models = {}
    events = {}
    manifest_rows = []
    for animal in animals:
        if animal in explicit:
            path = explicit[animal]
        else:
            candidates = list(directory.glob(
                f"dynamic_stay_gain_{animal}_*.joblib"
            ))
            if not candidates:
                raise FileNotFoundError(
                    f"No saved dynamic stay/gain result for {animal!r} in "
                    f"{directory}"
                )
            path = max(candidates, key=lambda candidate: candidate.stat().st_mtime)
        if not path.is_file():
            raise FileNotFoundError(path)
        fitted = joblib.load(path)
        if fitted.get("schema") != "dynamic-stay-gain-comparison-v1":
            raise ValueError(f"{path} is not a dynamic stay/gain result")
        config = fitted.get("config", {})
        if config.get("model_type") != "2-stage":
            raise ValueError(f"{path} is not a two-stage result")
        if config.get("stage_one_unit") != stage_one_unit:
            raise ValueError(
                f"{path} uses stage_one_unit={config.get('stage_one_unit')!r}; "
                f"expected {stage_one_unit!r}"
            )
        if model_name not in fitted.get("fits", {}):
            available = ", ".join(fitted.get("fits", {}))
            raise KeyError(
                f"{path} lacks {model_name!r}; available models: {available}"
            )
        unit_fits = fitted.get("unit_fits", {}).get(model_name, {})
        if not unit_fits:
            raise ValueError(
                f"{path} does not contain saved {model_name} stage-one fits"
            )
        saved_results[animal] = fitted
        reference_models[animal] = fitted["fits"][model_name]
        events[animal] = fitted["events"].copy()
        manifest_rows.append({
            "animal": animal, "path": str(path), "model": model_name,
            "stage_one_unit": stage_one_unit,
            "n_saccades": int(len(fitted["events"])),
            "n_days": int(fitted["events"]["day_id"].nunique()),
            "n_blocks": int(
                fitted["events"][["day_id", "block"]]
                .drop_duplicates().shape[0]
            ),
            "n_stage_one_units": int(len(unit_fits)),
            "coefficient_source": fitted["fits"][model_name].get(
                "coefficient_source", "unknown"
            ),
        })
    return (
        saved_results, reference_models, events,
        pd.DataFrame(manifest_rows),
    )


def _validate_model_name(model_name):
    model_name = str(model_name)
    if model_name not in {"linear_gain", "linear_gain_coherence"}:
        raise ValueError(
            "model_name must be 'linear_gain' or 'linear_gain_coherence'"
        )
    return model_name


def fit_reference_model(
    events, *, model_name="linear_gain_coherence", weighting="saccade",
    gain_bounds=(0.1, 2.5),
):
    """Fit the single pooled model used to define recovery truths."""
    model_name = _validate_model_name(model_name)
    with threadpool_limits(limits=1):
        return attract_lm._fit_dynamic_linear_gain_one(
            events, weighting=weighting, gain_bounds=gain_bounds,
            active_attractors=attract_lm._DYNAMIC_ATTRACTORS,
            coherence_moderation=(model_name == "linear_gain_coherence"),
        )


def _parameter_bounds(parameter, gain_bounds):
    if parameter.startswith("alpha_"):
        return -12.0, 12.0
    if parameter.startswith("beta_"):
        return -2.0, 2.0
    if parameter.startswith("gamma_"):
        return -4.0, 4.0
    if parameter == "log_gain":
        return np.log(gain_bounds[0]), np.log(gain_bounds[1])
    return -np.inf, np.inf


def _copy_fit_with_overrides(reference_fit, overrides):
    fit = dict(reference_fit)
    parameters = reference_fit["parameters"].copy()
    lookup = dict(reference_fit["parameter_lookup"])
    gain_bounds = tuple(reference_fit.get("gain_bounds", (0.1, 2.5)))
    for parameter, value in overrides.items():
        if parameter not in set(parameters["parameter"]):
            raise KeyError(f"Unknown generating parameter {parameter!r}")
        lower, upper = _parameter_bounds(parameter, gain_bounds)
        value = float(np.clip(float(value), lower, upper))
        parameters.loc[
            parameters["parameter"].eq(parameter), "estimate"
        ] = value
        lookup[parameter] = value
    fit["parameters"] = parameters
    fit["parameter_lookup"] = lookup
    fit["gain"] = float(np.exp(lookup["log_gain"]))
    fit["parameter_lookup"]["gain"] = fit["gain"]
    return fit


def make_truth_scenarios(
    reference_fit, *, scenarios=DEFAULT_SCENARIOS, custom_overrides=None,
):
    """Construct fitted, null, weak, and strong reward/center truths.

    A zero coefficient means no reward/center difference from the tracked
    reference for that particular logit term; it does not remove the attractor.
    """
    scenarios = tuple(scenarios)
    if not scenarios or len(set(scenarios)) != len(scenarios):
        raise ValueError("scenarios must contain unique names")
    parameters = reference_fit["parameters"].set_index("parameter")[
        "estimate"
    ].astype(float)
    reward_parameters = [name for name in parameters.index if name.endswith("_reward")]
    center_parameters = [name for name in parameters.index if name.endswith("_center")]
    target_parameters = reward_parameters + center_parameters
    builtins = {
        "fitted": {},
        "reward_coefficients_zero": {
            name: 0.0 for name in reward_parameters
        },
        "center_coefficients_zero": {
            name: 0.0 for name in center_parameters
        },
        "reward_and_center_zero": {
            name: 0.0 for name in target_parameters
        },
        "half_reward_center": {
            name: 0.5 * parameters[name] for name in target_parameters
        },
        "one_point_five_reward_center": {
            name: 1.5 * parameters[name] for name in target_parameters
        },
    }
    custom_overrides = {} if custom_overrides is None else dict(custom_overrides)
    unknown = set(scenarios).difference(builtins).difference(custom_overrides)
    if unknown:
        raise KeyError(f"Unknown recovery scenarios: {sorted(unknown)}")
    fits = {}
    truth_rows = []
    for scenario in scenarios:
        overrides = dict(builtins.get(scenario, {}))
        overrides.update(custom_overrides.get(scenario, {}))
        fit = _copy_fit_with_overrides(reference_fit, overrides)
        fits[scenario] = fit
        for row in fit["parameters"].itertuples(index=False):
            truth_rows.append({
                "scenario": scenario, "parameter": row.parameter,
                "true_value": float(row.estimate),
            })
        truth_rows.append({
            "scenario": scenario, "parameter": "gain",
            "true_value": float(fit["gain"]),
        })
    return fits, pd.DataFrame(truth_rows)


def mean_attractor_weights(
    events, fitted, *, model_name="linear_gain_coherence",
    weighting="saccade",
):
    """Evaluate sample-weighted mean softmax weights on a common design."""
    model_name = _validate_model_name(model_name)
    events = attract_lm._add_dynamic_geometry(events).reset_index(drop=True)
    _, weights = attract_lm._predict_dynamic_endpoint_mean(
        events, fitted, model_name
    )
    sample_weight = attract_lm._dynamic_sample_weights(events, weighting)
    means = np.average(weights, axis=0, weights=sample_weight)
    return dict(zip(fitted["active_attractors"], means.astype(float)))


def _weight_scenario_name(reward_weight, center_weight):
    encode = lambda value: f"{float(value):g}".replace(".", "p")
    return f"reward_{encode(reward_weight)}_center_{encode(center_weight)}"


def make_weight_truth_scenarios(
    reference_fit, events, *,
    reward_weight_levels=(0.01, 0.05, 0.10, 0.25),
    center_weight_levels=(0.01, 0.05, 0.10, 0.25),
    model_name="linear_gain_coherence", weighting="saccade",
    tolerance=1e-7,
):
    """Calibrate reward/center alphas to a grid of desired mean weights."""
    model_name = _validate_model_name(model_name)
    reward_weight_levels = tuple(float(value) for value in reward_weight_levels)
    center_weight_levels = tuple(float(value) for value in center_weight_levels)
    for name, levels in (
        ("reward_weight_levels", reward_weight_levels),
        ("center_weight_levels", center_weight_levels),
    ):
        if (
            not levels or len(set(levels)) != len(levels)
            or any(not 0 < value < 1 for value in levels)
        ):
            raise ValueError(f"{name} must contain unique values between 0 and 1")
    if any(
        reward + center >= 1
        for reward in reward_weight_levels for center in center_weight_levels
    ):
        raise ValueError("Every reward-plus-center target must be below one")
    required = {"alpha_reward", "alpha_center"}
    available = set(reference_fit["parameters"]["parameter"])
    if not required.issubset(available):
        raise ValueError("Reference fit lacks reward/center alpha parameters")

    # Precompute every geometry-dependent logit term once. Calibration then
    # changes only two columns of this matrix, which avoids rebuilding the
    # 90k-row event frame at every optimizer evaluation.
    events = attract_lm._add_dynamic_geometry(events).reset_index(drop=True)
    active = tuple(reference_fit["active_attractors"])
    reward_index = active.index("reward")
    center_index = active.index("center")
    distances = events[[
        f"dynamic_distance_{name}_deg" for name in active
    ]].to_numpy(float)
    sample_weight = attract_lm._dynamic_sample_weights(events, weighting)
    features, _ = attract_lm._dynamic_distance_basis(
        distances, sample_weight, "linear", info=reference_fit["basis_info"]
    )
    lookup = reference_fit["parameter_lookup"]
    alpha = np.asarray([
        0.0 if name == reference_fit["reference_attractor"]
        else lookup[f"alpha_{name}"] for name in active
    ])
    beta = np.asarray([
        lookup[f"beta_linear_per_deg_{name}"] for name in active
    ])
    reference_logits = alpha[None, :] + features[:, :, 0] * beta[None, :]
    if reference_fit.get("coherence_moderation", False):
        coherence_info = reference_fit["coherence_info"]
        coherence = events[coherence_info["column"]].to_numpy(float)
        coherence_z = (
            coherence - float(coherence_info["center"])
        ) / float(coherence_info["scale"])
        gamma = np.asarray([
            0.0 if name == reference_fit["reference_attractor"]
            else lookup[f"gamma_coherence_sd_{name}"] for name in active
        ])
        reference_logits += coherence_z[:, None] * gamma[None, :]

    initial = np.asarray([
        reference_fit["parameter_lookup"]["alpha_reward"],
        reference_fit["parameter_lookup"]["alpha_center"],
    ], float)

    def evaluate_alpha(candidate_alpha):
        logits = reference_logits.copy()
        logits[:, reward_index] += candidate_alpha[0] - initial[0]
        logits[:, center_index] += candidate_alpha[1] - initial[1]
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        means = np.average(weights, axis=0, weights=sample_weight)
        return means

    fits = {}
    truth_rows = []
    weight_rows = []
    for reward_target in reward_weight_levels:
        for center_target in center_weight_levels:
            target = np.asarray([reward_target, center_target], float)

            def residual(alpha):
                means = evaluate_alpha(alpha)
                return means[[reward_index, center_index]] - target

            calibrated = least_squares(
                residual, initial, bounds=([-12.0, -12.0], [12.0, 12.0]),
                xtol=1e-10, ftol=1e-10, gtol=1e-10,
            )
            candidate = _copy_fit_with_overrides(reference_fit, {
                "alpha_reward": calibrated.x[0],
                "alpha_center": calibrated.x[1],
            })
            achieved_values = evaluate_alpha(calibrated.x)
            achieved = dict(zip(active, achieved_values))
            maximum_error = max(
                abs(achieved["reward"] - reward_target),
                abs(achieved["center"] - center_target),
            )
            if not calibrated.success or maximum_error > float(tolerance):
                raise RuntimeError(
                    "Could not calibrate reward/center mean weights to "
                    f"({reward_target:g}, {center_target:g}); maximum error "
                    f"was {maximum_error:.3g}"
                )
            scenario = _weight_scenario_name(reward_target, center_target)
            fits[scenario] = candidate
            for row in candidate["parameters"].itertuples(index=False):
                truth_rows.append({
                    "scenario": scenario, "parameter": row.parameter,
                    "true_value": float(row.estimate),
                })
            truth_rows.append({
                "scenario": scenario, "parameter": "gain",
                "true_value": float(candidate["gain"]),
            })
            for attractor, requested in (
                ("reward", reward_target), ("center", center_target)
            ):
                weight_rows.append({
                    "scenario": scenario, "attractor": attractor,
                    "target_weight": float(requested),
                    "achieved_weight": float(achieved[attractor]),
                    "alpha_reward": float(calibrated.x[0]),
                    "alpha_center": float(calibrated.x[1]),
                    "calibration_error": float(
                        achieved[attractor] - requested
                    ),
                })
    return fits, pd.DataFrame(truth_rows), pd.DataFrame(weight_rows)


def _residual_group_labels(events, residual_strata):
    residual_strata = str(residual_strata).strip().lower()
    if residual_strata == "all":
        return np.repeat("all", len(events))
    if residual_strata == "day":
        return events["day_id"].astype(str).to_numpy()
    if residual_strata == "block":
        return (
            events["day_id"].astype(str)
            + "|block=" + events["block"].astype(str)
        ).to_numpy()
    if residual_strata == "coherence":
        return events["targetVisibility"].astype(str).to_numpy()
    raise ValueError(
        "residual_strata must be 'all', 'day', 'block', or 'coherence'"
    )


def simulate_endpoints(
    events, generating_fit, *, model_name="linear_gain_coherence",
    noise_mode="parametric", reference_fit=None, residual_strata="day",
    random_state=2026,
):
    """Simulate endpoints while preserving every observed predictor geometry."""
    model_name = _validate_model_name(model_name)
    noise_mode = str(noise_mode).strip().lower()
    if noise_mode not in {"parametric", "residual"}:
        raise ValueError("noise_mode must be 'parametric' or 'residual'")
    events = attract_lm._add_dynamic_geometry(events).reset_index(drop=True)
    mean_endpoint, _ = attract_lm._predict_dynamic_endpoint_mean(
        events, generating_fit, model_name
    )
    rng = np.random.default_rng(random_state)
    if noise_mode == "parametric":
        noise = rng.normal(
            scale=float(generating_fit["sigma_deg"]),
            size=mean_endpoint.shape,
        )
    else:
        if reference_fit is None:
            raise ValueError("Residual noise requires reference_fit")
        reference_mean, _ = attract_lm._predict_dynamic_endpoint_mean(
            events, reference_fit, model_name
        )
        observed = events[["end_x", "end_y"]].to_numpy(float)
        residuals = observed - reference_mean
        labels = _residual_group_labels(events, residual_strata)
        global_centered = residuals - residuals.mean(axis=0, keepdims=True)
        noise = np.empty_like(residuals)
        for label in pd.unique(labels):
            selected = np.flatnonzero(labels == label)
            pool = residuals[selected]
            if len(pool) >= 5:
                pool = pool - pool.mean(axis=0, keepdims=True)
            else:
                pool = global_centered
            noise[selected] = pool[
                rng.integers(0, len(pool), size=len(selected))
            ]
    simulated = events.copy()
    simulated[["end_x", "end_y"]] = mean_endpoint + noise
    return simulated


def _eligible_units(events, stage_one_unit, min_saccades, min_trials):
    labels = events["day_id"].astype(str)
    if stage_one_unit == "block":
        labels = labels + "|block=" + events["block"].astype(str)
    eligible = []
    excluded = []
    for unit_id, index in labels.groupby(labels, sort=False).groups.items():
        frame = events.loc[index].reset_index(drop=True)
        n_trials = int(frame[["block", "trial"]].drop_duplicates().shape[0])
        reason = None
        if len(frame) < int(min_saccades):
            reason = "too_few_saccades"
        elif n_trials < int(min_trials):
            reason = "too_few_trials"
        if reason is None:
            eligible.append((str(unit_id), frame))
        else:
            excluded.append({
                "method": stage_one_unit, "unit_id": str(unit_id),
                "n_saccades": len(frame), "n_trials": n_trials,
                "reason": reason,
            })
    return eligible, excluded


def _shared_scaling(events, model_name, weighting):
    distances = events[[
        f"dynamic_distance_{name}_deg"
        for name in attract_lm._DYNAMIC_ATTRACTORS
    ]].to_numpy(float)
    weights = attract_lm._dynamic_sample_weights(events, weighting)
    _, basis_info = attract_lm._dynamic_distance_basis(
        distances, weights, "linear"
    )
    coherence_info = None
    if model_name == "linear_gain_coherence":
        coherence = events["targetVisibility"].to_numpy(float)
        center = float(np.average(coherence, weights=weights))
        scale = float(np.sqrt(np.average(
            (coherence - center) ** 2, weights=weights
        )))
        if not np.isfinite(scale) or scale <= 1e-8:
            raise ValueError("Coherence has insufficient within-sample variation")
        coherence_info = {
            "column": "targetVisibility", "center": center, "scale": scale,
        }
    return basis_info, coherence_info


def _near_boundary(parameter, estimate, gain_bounds, tolerance=1e-3):
    if parameter == "gain":
        lower, upper = gain_bounds
    else:
        lower, upper = _parameter_bounds(parameter, gain_bounds)
    if not np.isfinite(lower) or not np.isfinite(upper):
        return False
    margin = tolerance * max(1.0, upper - lower)
    return bool(estimate <= lower + margin or estimate >= upper - margin)


def _fit_stage_one_units(
    events, *, model_name, stage_one_unit, weighting, gain_bounds,
    min_saccades, min_trials,
):
    events = attract_lm._add_dynamic_geometry(events).reset_index(drop=True)
    eligible, excluded = _eligible_units(
        events, stage_one_unit, min_saccades, min_trials
    )
    if len(eligible) < 2:
        raise ValueError(
            f"Fewer than two eligible {stage_one_unit} units were available"
        )
    eligible_events = pd.concat(
        [frame for _, frame in eligible], ignore_index=True
    )
    basis_info, coherence_info = _shared_scaling(
        eligible_events, model_name, weighting
    )
    rows = []
    failures = []
    fit_template = None
    for unit_id, frame in eligible:
        try:
            with threadpool_limits(limits=1):
                fit = attract_lm._fit_dynamic_linear_gain_one(
                    frame, weighting=weighting, basis_info=basis_info,
                    gain_bounds=gain_bounds,
                    active_attractors=attract_lm._DYNAMIC_ATTRACTORS,
                    coherence_moderation=(
                        model_name == "linear_gain_coherence"
                    ),
                    coherence_info=coherence_info,
                )
        except Exception as error:
            failures.append({
                "method": stage_one_unit, "unit_id": unit_id,
                "reason": "fit_error", "message": repr(error),
            })
            continue
        if fit_template is None:
            fit_template = fit
        parameter_values = dict(zip(
            fit["parameters"]["parameter"], fit["parameters"]["estimate"]
        ))
        parameter_values["gain"] = fit["gain"]
        for parameter, estimate in parameter_values.items():
            rows.append({
                "method": stage_one_unit, "unit_id": unit_id,
                "parameter": parameter, "estimate": float(estimate),
                "n_saccades": int(len(frame)),
                "n_trials": int(
                    frame[["block", "trial"]].drop_duplicates().shape[0]
                ),
                "converged": bool(fit["converged"]),
                "at_boundary": _near_boundary(
                    parameter, float(estimate), gain_bounds
                ),
            })
    if not rows:
        raise RuntimeError(f"Every {stage_one_unit} fit failed")
    return pd.DataFrame(rows), pd.DataFrame(excluded + failures), fit_template


def _aggregate_units(unit_estimates, truth, confidence, n_bootstrap, rng):
    alpha = 1.0 - float(confidence)
    rows = []
    for parameter, group in unit_estimates.groupby("parameter", sort=False):
        values = group["estimate"].to_numpy(float)
        weights = group["n_saccades"].to_numpy(float)
        estimate = float(np.average(values, weights=weights))
        if len(group) >= 2 and int(n_bootstrap) > 0:
            sampled = rng.integers(
                0, len(group), size=(int(n_bootstrap), len(group))
            )
            boot_values = values[sampled]
            boot_weights = weights[sampled]
            boot = np.sum(boot_values * boot_weights, axis=1) / np.sum(
                boot_weights, axis=1
            )
            lower, upper = np.quantile(
                boot, [alpha / 2.0, 1.0 - alpha / 2.0]
            )
        else:
            lower = upper = np.nan
        true_value = float(truth[parameter])
        rows.append({
            "parameter": parameter, "true_value": true_value,
            "estimate": estimate, "error": estimate - true_value,
            "ci_lower": float(lower), "ci_upper": float(upper),
            "covered": bool(lower <= true_value <= upper)
            if np.isfinite(lower) else np.nan,
            "n_units": int(len(group)),
            "n_saccades": int(weights.sum()),
            "convergence_rate": float(group["converged"].mean()),
            "boundary_rate": float(group["at_boundary"].mean()),
        })
    return pd.DataFrame(rows)


def _recovery_summary(aggregate):
    rows = []
    keys = ["scenario", "noise_mode", "method", "parameter"]
    for key, group in aggregate.groupby(keys, sort=False):
        true_value = float(group["true_value"].iloc[0])
        errors = group["error"].to_numpy(float)
        significant = (
            (group["ci_lower"] > 0) | (group["ci_upper"] < 0)
        ).to_numpy(bool)
        if np.isclose(true_value, 0.0):
            sign_accuracy = np.nan
            sign_detection = np.nan
            false_positive = float(np.mean(significant))
        else:
            sign_accuracy = float(np.mean(
                np.sign(group["estimate"].to_numpy(float)) == np.sign(true_value)
            ))
            sign_detection = float(np.mean(
                significant & (
                    np.sign(group["estimate"].to_numpy(float))
                    == np.sign(true_value)
                )
            ))
            false_positive = np.nan
        rows.append({
            **dict(zip(keys, key)), "true_value": true_value,
            "n_repetitions": int(len(group)),
            "mean_estimate": float(group["estimate"].mean()),
            "bias": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "empirical_sd": float(group["estimate"].std(ddof=1)),
            "mean_ci_width": float(np.mean(
                group["ci_upper"] - group["ci_lower"]
            )),
            "coverage": float(pd.to_numeric(group["covered"]).mean()),
            "correct_sign_rate": sign_accuracy,
            "correct_sign_detection_rate": sign_detection,
            "false_positive_rate": false_positive,
            "mean_convergence_rate": float(group["convergence_rate"].mean()),
            "mean_boundary_rate": float(group["boundary_rate"].mean()),
        })
    return pd.DataFrame(rows)


def _recovery_calibration(aggregate):
    rows = []
    keys = ["noise_mode", "method", "parameter"]
    for key, group in aggregate.groupby(keys, sort=False):
        x = group["true_value"].to_numpy(float)
        y = group["estimate"].to_numpy(float)
        if len(np.unique(x)) >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            correlation = float(np.corrcoef(x, y)[0, 1])
        else:
            slope = intercept = correlation = np.nan
        rows.append({
            **dict(zip(keys, key)), "n_estimates": int(len(group)),
            "recovery_intercept": float(intercept),
            "recovery_slope": float(slope),
            "recovery_correlation": correlation,
        })
    return pd.DataFrame(rows)


def _weight_recovery_summary(weight_estimates, confidence):
    alpha = 1.0 - float(confidence)
    rows = []
    keys = ["scenario", "noise_mode", "method", "attractor"]
    for key, group in weight_estimates.groupby(keys, sort=False):
        true_weight = float(group["true_weight"].iloc[0])
        errors = group["error"].to_numpy(float)
        lower, upper = np.quantile(
            group["estimate"], [alpha / 2.0, 1.0 - alpha / 2.0]
        )
        rows.append({
            **dict(zip(keys, key)), "true_weight": true_weight,
            "n_repetitions": int(len(group)),
            "mean_estimate": float(group["estimate"].mean()),
            "bias": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "empirical_sd": float(group["estimate"].std(ddof=1)),
            "recovery_lower": float(lower),
            "recovery_upper": float(upper),
        })
    return pd.DataFrame(rows)


def _weight_recovery_calibration(weight_estimates):
    rows = []
    for key, group in weight_estimates.groupby(
        ["noise_mode", "method", "attractor"], sort=False
    ):
        x = group["true_weight"].to_numpy(float)
        y = group["estimate"].to_numpy(float)
        if len(np.unique(x)) >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            correlation = float(np.corrcoef(x, y)[0, 1])
        else:
            slope = intercept = correlation = np.nan
        rows.append({
            "noise_mode": key[0], "method": key[1],
            "attractor": key[2], "n_estimates": int(len(group)),
            "recovery_intercept": float(intercept),
            "recovery_slope": float(slope),
            "recovery_correlation": correlation,
        })
    return pd.DataFrame(rows)


def _weight_error_correlations(weight_estimates):
    index = ["scenario", "noise_mode", "method", "repetition"]
    wide = weight_estimates.pivot_table(
        index=index, columns="attractor", values="error"
    )
    rows = []
    for (noise_mode, method), group in wide.groupby(
        level=["noise_mode", "method"]
    ):
        valid = group[["reward", "center"]].dropna()
        rows.append({
            "noise_mode": noise_mode, "method": method,
            "n_pairs": int(len(valid)),
            "error_correlation": (
                float(valid.corr().iloc[0, 1])
                if len(valid) >= 3 else np.nan
            ),
        })
    return pd.DataFrame(rows)


def _reward_center_error_correlations(table, level):
    pairs = (
        ("intercept", "alpha_reward", "alpha_center"),
        (
            "distance", "beta_linear_per_deg_reward",
            "beta_linear_per_deg_center",
        ),
        (
            "coherence", "gamma_coherence_sd_reward",
            "gamma_coherence_sd_center",
        ),
    )
    id_columns = ["scenario", "noise_mode", "method", "repetition"]
    if level == "unit":
        id_columns.append("unit_id")
    rows = []
    available = set(table["parameter"])
    for family, reward, center in pairs:
        if reward not in available or center not in available:
            continue
        wide = table.loc[
            table["parameter"].isin((reward, center))
        ].pivot_table(index=id_columns, columns="parameter", values="error")
        for (noise_mode, method), group in wide.groupby(
            level=["noise_mode", "method"]
        ):
            valid = group[[reward, center]].dropna()
            correlation = (
                float(valid.corr().iloc[0, 1]) if len(valid) >= 3 else np.nan
            )
            rows.append({
                "level": level, "family": family,
                "noise_mode": noise_mode, "method": method,
                "n_pairs": int(len(valid)),
                "error_correlation": correlation,
            })
    return pd.DataFrame(rows)


def run_parameter_recovery(
    events, *, reference_fit=None, model_name="linear_gain_coherence",
    scenario_design="coefficient",
    scenarios=DEFAULT_SCENARIOS, custom_overrides=None,
    reward_weight_levels=(0.01, 0.05, 0.10, 0.25),
    center_weight_levels=(0.01, 0.05, 0.10, 0.25),
    noise_modes=("parametric", "residual"), n_repetitions=20,
    stage_one_units=("day", "block"), weighting="saccade",
    gain_bounds=(0.1, 2.5), min_saccades_per_unit=100,
    min_trials_per_unit=10, residual_strata="day", confidence=0.95,
    n_bootstrap=500, random_state=2026, n_jobs=1, verbose=10,
):
    """Run paired day/block recovery on identical simulated datasets."""
    model_name = _validate_model_name(model_name)
    noise_modes = tuple(str(value).lower() for value in noise_modes)
    if set(noise_modes).difference({"parametric", "residual"}):
        raise ValueError("noise_modes may contain parametric and residual")
    stage_one_units = tuple(str(value).lower() for value in stage_one_units)
    if set(stage_one_units).difference({"day", "block"}):
        raise ValueError("stage_one_units may contain day and block")
    if int(n_repetitions) < 1:
        raise ValueError("n_repetitions must be positive")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")
    events = attract_lm._add_dynamic_geometry(events).reset_index(drop=True)
    if reference_fit is None:
        reference_fit = fit_reference_model(
            events, model_name=model_name, weighting=weighting,
            gain_bounds=gain_bounds,
        )
    scenario_design = str(scenario_design).strip().lower().replace("_", "-")
    if scenario_design == "weight-grid":
        scenario_fits, truth_table, truth_weights = (
            make_weight_truth_scenarios(
                reference_fit, events,
                reward_weight_levels=reward_weight_levels,
                center_weight_levels=center_weight_levels,
                model_name=model_name, weighting=weighting,
            )
        )
    elif scenario_design == "coefficient":
        scenario_fits, truth_table = make_truth_scenarios(
            reference_fit, scenarios=scenarios,
            custom_overrides=custom_overrides,
        )
        truth_weights = []
        for scenario, scenario_fit in scenario_fits.items():
            means = mean_attractor_weights(
                events, scenario_fit, model_name=model_name,
                weighting=weighting,
            )
            for attractor in ("reward", "center"):
                truth_weights.append({
                    "scenario": scenario, "attractor": attractor,
                    "target_weight": means[attractor],
                    "achieved_weight": means[attractor],
                    "calibration_error": 0.0,
                })
        truth_weights = pd.DataFrame(truth_weights)
    else:
        raise ValueError(
            "scenario_design must be 'coefficient' or 'weight-grid'"
        )
    truth_lookup = {
        scenario: group.set_index("parameter")["true_value"].to_dict()
        for scenario, group in truth_table.groupby("scenario", sort=False)
    }
    weight_truth_lookup = {
        scenario: group.set_index("attractor")["achieved_weight"].to_dict()
        for scenario, group in truth_weights.groupby("scenario", sort=False)
    }
    tasks = [
        (scenario, noise_mode, repetition)
        for scenario in scenario_fits
        for noise_mode in noise_modes
        for repetition in range(1, int(n_repetitions) + 1)
    ]
    seeds = np.random.SeedSequence(int(random_state)).spawn(len(tasks))

    def run_one(task, seed):
        scenario, noise_mode, repetition = task
        seed_value = int(seed.generate_state(1, dtype=np.uint32)[0])
        simulated = simulate_endpoints(
            events, scenario_fits[scenario], model_name=model_name,
            noise_mode=noise_mode, reference_fit=reference_fit,
            residual_strata=residual_strata, random_state=seed_value,
        )
        aggregate_parts = []
        unit_parts = []
        weight_parts = []
        excluded_parts = []
        task_failures = []
        task_rng = np.random.default_rng(seed_value + 1)
        for method in stage_one_units:
            try:
                units, excluded, fit_template = _fit_stage_one_units(
                    simulated, model_name=model_name,
                    stage_one_unit=method, weighting=weighting,
                    gain_bounds=gain_bounds,
                    min_saccades=min_saccades_per_unit,
                    min_trials=min_trials_per_unit,
                )
                units["true_value"] = units["parameter"].map(
                    truth_lookup[scenario]
                )
                units["error"] = units["estimate"] - units["true_value"]
                aggregate = _aggregate_units(
                    units, truth_lookup[scenario], confidence,
                    n_bootstrap, task_rng,
                )
                aggregate["method"] = method
                units["method"] = method
                aggregate_lookup = (
                    aggregate.set_index("parameter")["estimate"].to_dict()
                )
                core_overrides = {
                    parameter: aggregate_lookup[parameter]
                    for parameter in fit_template["parameters"]["parameter"]
                }
                aggregate_fit = _copy_fit_with_overrides(
                    fit_template, core_overrides
                )
                recovered_weights = mean_attractor_weights(
                    events, aggregate_fit, model_name=model_name,
                    weighting=weighting,
                )
                weight_parts.append(pd.DataFrame([
                    {
                        "method": method, "attractor": attractor,
                        "true_weight": float(
                            weight_truth_lookup[scenario][attractor]
                        ),
                        "estimate": float(recovered_weights[attractor]),
                        "error": float(
                            recovered_weights[attractor]
                            - weight_truth_lookup[scenario][attractor]
                        ),
                    }
                    for attractor in ("reward", "center")
                ]))
                aggregate_parts.append(aggregate)
                unit_parts.append(units)
                if not excluded.empty:
                    excluded_parts.append(excluded)
            except Exception as error:
                task_failures.append({
                    "method": method, "reason": "method_error",
                    "message": repr(error),
                })
        common = {
            "scenario": scenario, "noise_mode": noise_mode,
            "repetition": int(repetition), "seed": seed_value,
        }
        for frames in (
            aggregate_parts, unit_parts, weight_parts, excluded_parts
        ):
            for frame in frames:
                for column, value in common.items():
                    frame[column] = value
        for row in task_failures:
            row.update(common)
        return {
            "aggregate": aggregate_parts, "units": unit_parts,
            "weights": weight_parts,
            "excluded": excluded_parts, "failures": task_failures,
        }

    workers = min(int(n_jobs), len(tasks)) if int(n_jobs) > 0 else int(n_jobs)
    if workers == 1:
        outputs = [run_one(task, seed) for task, seed in zip(tasks, seeds)]
    else:
        outputs = Parallel(
            n_jobs=workers, prefer="threads", verbose=int(verbose)
        )(
            delayed(run_one)(task, seed) for task, seed in zip(tasks, seeds)
        )
    aggregate_parts = [
        frame for output in outputs for frame in output["aggregate"]
    ]
    unit_parts = [frame for output in outputs for frame in output["units"]]
    weight_parts = [
        frame for output in outputs for frame in output["weights"]
    ]
    excluded_parts = [
        frame for output in outputs for frame in output["excluded"]
    ]
    failure_rows = [row for output in outputs for row in output["failures"]]
    if not aggregate_parts:
        raise RuntimeError("Every recovery fit failed")
    aggregate = pd.concat(aggregate_parts, ignore_index=True)
    units = pd.concat(unit_parts, ignore_index=True)
    weight_estimates = pd.concat(weight_parts, ignore_index=True)
    excluded = (
        pd.concat(excluded_parts, ignore_index=True)
        if excluded_parts else pd.DataFrame()
    )
    correlations = pd.concat([
        _reward_center_error_correlations(aggregate, "aggregate"),
        _reward_center_error_correlations(units, "unit"),
    ], ignore_index=True)
    return {
        "schema": "dynamic-gain-parameter-recovery-v1",
        "reference_fit": reference_fit,
        "truth_scenarios": truth_table,
        "truth_weights": truth_weights,
        "aggregate_estimates": aggregate,
        "unit_estimates": units,
        "weight_estimates": weight_estimates,
        "weight_summary": _weight_recovery_summary(
            weight_estimates, confidence
        ),
        "weight_calibration": _weight_recovery_calibration(
            weight_estimates
        ),
        "weight_error_correlations": _weight_error_correlations(
            weight_estimates
        ),
        "summary": _recovery_summary(aggregate),
        "calibration": _recovery_calibration(aggregate),
        "reward_center_error_correlations": correlations,
        "excluded_units": excluded,
        "failures": pd.DataFrame(failure_rows),
        "config": {
            "model_name": model_name,
            "scenario_design": scenario_design,
            "scenarios": tuple(scenario_fits),
            "reward_weight_levels": tuple(reward_weight_levels),
            "center_weight_levels": tuple(center_weight_levels),
            "noise_modes": noise_modes,
            "n_repetitions": int(n_repetitions),
            "stage_one_units": stage_one_units, "weighting": weighting,
            "gain_bounds": tuple(gain_bounds),
            "min_saccades_per_unit": int(min_saccades_per_unit),
            "min_trials_per_unit": int(min_trials_per_unit),
            "residual_strata": residual_strata,
            "confidence": float(confidence),
            "n_bootstrap": int(n_bootstrap),
            "random_state": int(random_state), "n_jobs": int(n_jobs),
        },
    }


def _default_focus_parameters(result):
    available = set(result["aggregate_estimates"]["parameter"])
    ordered = (
        "alpha_reward", "alpha_center",
        "beta_linear_per_deg_reward", "beta_linear_per_deg_center",
        "gamma_coherence_sd_reward", "gamma_coherence_sd_center",
    )
    return tuple(parameter for parameter in ordered if parameter in available)


def plot_parameter_recovery(
    result, *, parameters=None, noise_mode="parametric",
    method_colors=None, point_alpha=0.22,
):
    """Plot recovered against true reward/center parameters."""
    import matplotlib.pyplot as plt

    if result.get("schema") != "dynamic-gain-parameter-recovery-v1":
        raise ValueError("Expected a dynamic gain parameter-recovery result")
    parameters = (
        _default_focus_parameters(result) if parameters is None
        else tuple(parameters)
    )
    colors = {"day": "#0072B2", "block": "#D55E00"}
    if method_colors is not None:
        colors.update(method_colors)
    data = result["aggregate_estimates"].loc[
        lambda frame: frame["noise_mode"].eq(noise_mode)
        & frame["parameter"].isin(parameters)
    ]
    n_columns = min(3, len(parameters))
    n_rows = int(np.ceil(len(parameters) / n_columns))
    figure, axes = plt.subplots(
        n_rows, n_columns, figsize=(5.0 * n_columns, 4.2 * n_rows),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    for axis, parameter in zip(axes, parameters):
        selected = data.loc[data["parameter"].eq(parameter)]
        lower = min(selected["true_value"].min(), selected["estimate"].min())
        upper = max(selected["true_value"].max(), selected["estimate"].max())
        padding = 0.08 * max(upper - lower, 1e-3)
        limits = (lower - padding, upper + padding)
        axis.plot(limits, limits, "--", color="black", lw=1)
        for method, group in selected.groupby("method", sort=False):
            axis.scatter(
                group["true_value"], group["estimate"], s=20,
                alpha=float(point_alpha), color=colors.get(method, "#555555"),
            )
            means = group.groupby("true_value", as_index=False).agg(
                estimate=("estimate", "mean"),
                lower=("estimate", lambda value: np.quantile(value, 0.05)),
                upper=("estimate", lambda value: np.quantile(value, 0.95)),
            )
            axis.errorbar(
                means["true_value"], means["estimate"],
                yerr=np.vstack([
                    means["estimate"] - means["lower"],
                    means["upper"] - means["estimate"],
                ]), fmt="o", ms=6, capsize=3,
                color=colors.get(method, "#555555"), label=method,
            )
        axis.set(xlim=limits, ylim=limits, xlabel="True value",
                 ylabel="Recovered value", title=parameter)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for axis in axes[len(parameters):]:
        axis.set_visible(False)
    axes[0].legend(frameon=False, title="Stage-one unit")
    return figure, axes[:len(parameters)]


def plot_recovery_metrics(result, *, parameters=None, noise_mode="parametric"):
    """Compare day/block bias magnitude, RMSE, and interval coverage."""
    import matplotlib.pyplot as plt

    parameters = (
        _default_focus_parameters(result) if parameters is None
        else tuple(parameters)
    )
    summary = result["summary"].loc[
        lambda frame: frame["noise_mode"].eq(noise_mode)
        & frame["parameter"].isin(parameters)
    ]
    collapsed = summary.groupby(
        ["method", "parameter"], as_index=False
    ).agg(
        absolute_bias=("bias", lambda value: np.mean(np.abs(value))),
        rmse=("rmse", "mean"), coverage=("coverage", "mean"),
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(15, 4.4), constrained_layout=True
    )
    colors = {"day": "#0072B2", "block": "#D55E00"}
    x = np.arange(len(parameters), dtype=float)
    methods = [method for method in ("day", "block")
               if method in set(collapsed["method"])]
    offsets = np.linspace(-0.14, 0.14, len(methods))
    for offset, method in zip(offsets, methods):
        table = collapsed.loc[
            collapsed["method"].eq(method)
        ].set_index("parameter").reindex(parameters)
        for axis, metric in zip(axes, ("absolute_bias", "rmse", "coverage")):
            axis.plot(
                x + offset, table[metric], "o", ms=7,
                color=colors[method], label=method,
            )
    titles = ("Mean absolute bias", "RMSE", "Interval coverage")
    for axis, title in zip(axes, titles):
        axis.set_xticks(x, parameters, rotation=40, ha="right")
        axis.set_title(title)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    axes[2].axhline(
        result["config"]["confidence"], color="black", ls="--", lw=1
    )
    axes[0].legend(frameon=False, title="Stage-one unit")
    return figure, axes


def plot_reward_center_error_tradeoff(
    result, *, noise_mode="parametric", level="aggregate",
):
    """Plot reward estimation errors against matched center errors."""
    import matplotlib.pyplot as plt

    if level not in {"aggregate", "unit"}:
        raise ValueError("level must be 'aggregate' or 'unit'")
    table = (
        result["aggregate_estimates"] if level == "aggregate"
        else result["unit_estimates"]
    )
    pairs = (
        ("Intercept", "alpha_reward", "alpha_center"),
        (
            "Distance moderation", "beta_linear_per_deg_reward",
            "beta_linear_per_deg_center",
        ),
        (
            "Coherence moderation", "gamma_coherence_sd_reward",
            "gamma_coherence_sd_center",
        ),
    )
    pairs = [pair for pair in pairs if set(pair[1:]).issubset(set(table["parameter"]))]
    figure, axes = plt.subplots(
        1, len(pairs), figsize=(5.0 * len(pairs), 4.4),
        constrained_layout=True, squeeze=False,
    )
    axes = axes.ravel()
    colors = {"day": "#0072B2", "block": "#D55E00"}
    id_columns = ["scenario", "noise_mode", "method", "repetition"]
    if level == "unit":
        id_columns.append("unit_id")
    for axis, (title, reward, center) in zip(axes, pairs):
        selected = table.loc[
            table["noise_mode"].eq(noise_mode)
            & table["parameter"].isin((reward, center))
        ]
        wide = selected.pivot_table(
            index=id_columns, columns="parameter", values="error"
        ).reset_index()
        for method, group in wide.groupby("method", sort=False):
            correlation = group[[reward, center]].corr().iloc[0, 1]
            axis.scatter(
                group[reward], group[center], s=22, alpha=0.3,
                color=colors.get(method, "#555555"),
                label=f"{method} (r={correlation:.2f})",
            )
        axis.axhline(0, color="black", lw=1)
        axis.axvline(0, color="black", lw=1)
        axis.set(
            xlabel="Reward estimation error",
            ylabel="Center estimation error", title=title,
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False)
    return figure, axes


def plot_weight_recovery_grid(
    result, *, noise_mode="parametric", annotate="estimate",
    cmap="coolwarm", symmetric_bias=True,
):
    """Plot 4x4 reward/center weight recovery for day and block fits."""
    import matplotlib.pyplot as plt

    if annotate not in {"estimate", "bias"}:
        raise ValueError("annotate must be 'estimate' or 'bias'")
    summary = result["weight_summary"].loc[
        lambda frame: frame["noise_mode"].eq(noise_mode)
    ]
    truth = result["truth_weights"].pivot(
        index="scenario", columns="attractor", values="target_weight"
    ).rename(columns={"reward": "reward_target", "center": "center_target"})
    summary = summary.merge(truth, left_on="scenario", right_index=True)
    methods = [method for method in ("day", "block")
               if method in set(summary["method"])]
    attractors = ("reward", "center")
    figure, axes = plt.subplots(
        len(attractors), len(methods),
        figsize=(5.2 * len(methods), 4.6 * len(attractors)),
        constrained_layout=True, squeeze=False,
    )
    bias_limit = max(float(np.nanmax(np.abs(summary["bias"]))), 1e-9)
    for row, attractor in enumerate(attractors):
        for column, method in enumerate(methods):
            axis = axes[row, column]
            selected = summary.loc[
                summary["attractor"].eq(attractor)
                & summary["method"].eq(method)
            ]
            matrix = selected.pivot(
                index="center_target", columns="reward_target", values="bias"
            ).sort_index(ascending=False).sort_index(axis=1)
            if symmetric_bias:
                image = axis.imshow(
                    matrix, aspect="auto", cmap=cmap,
                    vmin=-bias_limit, vmax=bias_limit,
                )
            else:
                image = axis.imshow(matrix, aspect="auto", cmap=cmap)
            annotation_values = selected.pivot(
                index="center_target", columns="reward_target",
                values=("mean_estimate" if annotate == "estimate" else "bias"),
            ).reindex(index=matrix.index, columns=matrix.columns)
            for y in range(matrix.shape[0]):
                for x in range(matrix.shape[1]):
                    axis.text(
                        x, y, f"{annotation_values.iloc[y, x]:.3f}",
                        ha="center", va="center", fontsize=9,
                    )
            axis.set_xticks(
                np.arange(matrix.shape[1]),
                [f"{value:g}" for value in matrix.columns],
            )
            axis.set_yticks(
                np.arange(matrix.shape[0]),
                [f"{value:g}" for value in matrix.index],
            )
            axis.set_xlabel("True reward weight")
            axis.set_ylabel("True center weight")
            axis.set_title(f"{attractor.capitalize()} recovery — {method}")
            figure.colorbar(image, ax=axis, label="Recovery bias")
    return figure, axes


def plot_weight_parameter_recovery(result, *, noise_mode="parametric"):
    """Plot recovered against true mean reward and center weights."""
    import matplotlib.pyplot as plt

    data = result["weight_estimates"].loc[
        lambda frame: frame["noise_mode"].eq(noise_mode)
    ]
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.4), constrained_layout=True
    )
    colors = {"day": "#0072B2", "block": "#D55E00"}
    for axis, attractor in zip(axes, ("reward", "center")):
        selected = data.loc[data["attractor"].eq(attractor)]
        lower = min(selected["true_weight"].min(), selected["estimate"].min())
        upper = max(selected["true_weight"].max(), selected["estimate"].max())
        padding = 0.05 * max(upper - lower, 1e-3)
        limits = (max(0, lower - padding), upper + padding)
        axis.plot(limits, limits, "--", color="black", lw=1)
        for method, group in selected.groupby("method", sort=False):
            axis.scatter(
                group["true_weight"], group["estimate"], s=24, alpha=0.3,
                color=colors.get(method, "#555555"), label=method,
            )
        axis.set(
            xlim=limits, ylim=limits, xlabel="True mean weight",
            ylabel="Recovered mean weight",
            title=f"{attractor.capitalize()} attractor",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, title="Stage-one unit")
    return figure, axes


def plot_weight_error_tradeoff(result, *, noise_mode="parametric"):
    """Plot reward-weight recovery errors against center-weight errors."""
    import matplotlib.pyplot as plt

    data = result["weight_estimates"].loc[
        lambda frame: frame["noise_mode"].eq(noise_mode)
    ]
    wide = data.pivot_table(
        index=["scenario", "method", "repetition"],
        columns="attractor", values="error",
    ).reset_index()
    figure, axis = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    colors = {"day": "#0072B2", "block": "#D55E00"}
    for method, group in wide.groupby("method", sort=False):
        correlation = group[["reward", "center"]].corr().iloc[0, 1]
        axis.scatter(
            group["reward"], group["center"], s=28, alpha=0.35,
            color=colors.get(method, "#555555"),
            label=f"{method} (r={correlation:.2f})",
        )
    axis.axhline(0, color="black", lw=1)
    axis.axvline(0, color="black", lw=1)
    axis.set(
        xlabel="Reward-weight recovery error",
        ylabel="Center-weight recovery error",
        title="Reward–center weight substitution",
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False)
    return figure, axis
