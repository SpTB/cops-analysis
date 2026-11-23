"""Shared discrete-time hazard models for event-time analyses."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaincc
from scipy.stats import norm

try:
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError:
    @contextmanager
    def threadpool_limits(*args, **kwargs):
        yield


def _effect_group_columns(effect_group):
    if isinstance(effect_group, str):
        columns = (effect_group,)
    else:
        columns = tuple(effect_group)
    if not columns or not all(isinstance(value, str) and value for value in columns):
        raise ValueError("effect_group must be a column name or a nonempty tuple of names")
    return columns


def _effect_group_series(frame, effect_group, *, primary=False):
    """Return primary or fully nested labels without modifying the data."""
    columns = _effect_group_columns(effect_group)
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"effect_group columns are absent from the data: {missing}")
    if primary:
        return frame[columns[0]].astype(str).fillna("missing")
    if len(columns) == 1:
        return frame[columns[0]].astype(str).fillna("missing")
    return frame.loc[:, columns].astype(str).fillna("missing").agg("::".join, axis=1)


def _effect_design_from_spec(frame, specification):
    """Build a sum-coded nested design from a training-set specification."""
    columns = tuple(specification["columns"])
    if any(column not in frame for column in columns):
        return np.zeros((len(frame), int(specification["n_parameters"])))
    text = frame.loc[:, columns].astype(str).fillna("missing")
    pieces = []
    parent_labels = text[columns[0]]
    parent_groups = tuple(specification["parent_groups"])
    parent_codes = pd.Categorical(parent_labels, categories=parent_groups).codes
    pieces.append(_sum_contrast(parent_codes, len(parent_groups)))
    if len(columns) > 1:
        # Each deeper level is sum-coded separately inside every observed
        # parent path, so nested deviations cannot absorb the parent effect.
        for level in specification["nested_levels"]:
            child_column = level["column"]
            parent_columns = tuple(level["parent_columns"])
            parent_key = text.loc[:, parent_columns].agg("::".join, axis=1)
            child = text[child_column]
            for key, child_groups in level["groups"]:
                selected = parent_key.eq(key).to_numpy()
                codes = pd.Categorical(
                    child, categories=tuple(child_groups)
                ).codes.copy()
                codes[~selected] = -1
                pieces.append(_sum_contrast(codes, len(child_groups)))
    return np.column_stack(pieces) if pieces else np.empty((len(frame), 0))


def _resolve_effect_structure(frame, model_type="pooled", effect_group="day_id"):
    """Validate pooling mode and build identifiable nested sum contrasts."""
    requested = str(model_type).strip().lower()
    if requested not in {"pooled", "fixed", "random"}:
        raise ValueError("model_type must be pooled, fixed, or random")
    columns = _effect_group_columns(effect_group)
    missing = [column for column in columns if column not in frame]
    if missing:
        if requested == "pooled":
            spec = {"columns": columns, "parent_groups": ("all",),
                    "nested_levels": (), "n_parameters": 0}
            return requested, "pooled", np.empty((len(frame), 0)), spec, ("all",)
        raise ValueError(f"effect_group columns are absent from the data: {missing}")
    text = frame.loc[:, columns].astype(str).fillna("missing")
    parent_groups = tuple(pd.unique(text[columns[0]]))
    nested_levels = []
    for level_index, column in enumerate(columns[1:], start=1):
        parent_columns = columns[:level_index]
        parent_key = text.loc[:, parent_columns].agg("::".join, axis=1)
        groups = []
        for key in pd.unique(parent_key):
            children = tuple(pd.unique(text.loc[parent_key.eq(key), column]))
            groups.append((str(key), children))
        nested_levels.append({"column": column, "parent_columns": parent_columns,
                              "groups": tuple(groups)})
    spec = {"columns": columns, "parent_groups": parent_groups,
            "nested_levels": tuple(nested_levels)}
    design = _effect_design_from_spec(frame, {**spec, "n_parameters": 0})
    spec["n_parameters"] = int(design.shape[1])
    spec["level_parameter_counts"] = (
        max(len(parent_groups) - 1, 0),
        *tuple(sum(max(len(children) - 1, 0) for _, children in level["groups"])
               for level in nested_levels),
    )
    labels = tuple(pd.unique(_effect_group_series(frame, columns)))
    effective = "pooled" if design.shape[1] == 0 else requested
    return requested, effective, design, spec, labels


def _effect_design_for_fit(frame, fit):
    if fit.get("model_type", "pooled") == "pooled":
        return np.empty((len(frame), 0))
    return _effect_design_from_spec(frame, fit["effect_design_spec"])


def _random_effect_scales(specification, random_effect_sd):
    """Expand one SD per hierarchy level to one SD per design column."""
    values = np.asarray(random_effect_sd, float).reshape(-1)
    counts = tuple(specification.get(
        "level_parameter_counts", (specification["n_parameters"],)
    ))
    if values.size == 1:
        values = np.repeat(values, len(counts))
    if values.size != len(counts):
        raise ValueError(
            "random_effect_sd must be scalar or contain one value per "
            f"effect_group level ({len(counts)} expected)"
        )
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("random_effect_sd values must be finite and positive")
    return np.concatenate([
        np.full(int(count), value) for count, value in zip(counts, values)
    ])


def effect_group_offset_table(fit):
    """Evaluate fitted intercept offsets for every observed nested group."""
    spec = fit.get("effect_design_spec")
    if fit.get("model_type", "pooled") == "pooled" or not spec:
        return pd.DataFrame()
    columns = tuple(spec["columns"])
    rows = []
    if len(columns) == 1:
        rows = [{columns[0]: value} for value in spec["parent_groups"]]
    else:
        deepest = spec["nested_levels"][-1]
        parent_columns = tuple(deepest["parent_columns"])
        for parent_key, children in deepest["groups"]:
            parent_values = str(parent_key).split("::")
            base = dict(zip(parent_columns, parent_values))
            rows.extend([{**base, columns[-1]: child} for child in children])
    groups = pd.DataFrame(rows)
    design = _effect_design_from_spec(groups, spec)
    parameters = np.asarray(fit.get("group_effect_parameters", []), float)
    if parameters.ndim == 1:
        groups["group_offset"] = design @ parameters
    else:
        values = design @ parameters
        for index in range(values.shape[1]):
            groups[f"group_offset_{index}"] = values[:, index]
    groups["group"] = groups.loc[:, columns].astype(str).agg("::".join, axis=1)
    return groups


def _sum_contrast(codes, n_groups):
    """Return G-1 sum contrasts; an unseen group is represented by all zeros."""
    codes = np.asarray(codes, int)
    if n_groups < 2:
        return np.empty((len(codes), 0))
    design = np.zeros((len(codes), n_groups - 1))
    for group in range(n_groups - 1):
        design[codes == group, group] = 1.0
    design[codes == n_groups - 1, :] = -1.0
    design[codes < 0, :] = 0.0
    return design


def _timing_spline_basis(elapsed, specification=None, df=5):
    elapsed = np.asarray(elapsed, float)
    if specification is None:
        lo = float(np.nanquantile(elapsed, .01)); hi = float(np.nanquantile(elapsed, .99))
        knots = np.quantile(np.clip(elapsed, lo, hi), np.linspace(.2, .8, max(df - 4, 1)))
        specification = {"lo": lo, "hi": hi, "knots": np.asarray(knots, float)}
    x = np.clip((elapsed - specification["lo"]) /
                max(specification["hi"] - specification["lo"], 1e-6), 0, 1)
    columns = [np.ones_like(x), x, x*x, x*x*x]
    for knot in np.asarray(specification["knots"]):
        k = (knot - specification["lo"]) / max(specification["hi"] - specification["lo"], 1e-6)
        columns.append(np.maximum(x - k, 0) ** 3)
    return np.column_stack(columns), specification


def _fit_saccade_timing_one(
    risk, *, baseline="weibull", predictors=(), ridge=1e-3,
    refractory_bounds_s=(.02, .15), maxiter=300,
    model_type="pooled", effect_group="day_id", random_effect_sd=0.5,
    initial_fit=None, estimate_hessian_uncertainty=False,
    predictor_center=None, predictor_scale=None,
):
    baseline = str(baseline).strip().lower().replace("-", "_")
    if baseline in {"exponential_decay", "decay"}:
        baseline = "exp_decay"
    if baseline in {"lognorm", "log_normal"}:
        baseline = "lognormal"
    predictors = tuple(predictors)
    columns = list(predictors)
    clean = risk.dropna(subset=["elapsed_s", "exposure_s", "event", *columns]).copy()
    y = clean["event"].to_numpy(float); dt = clean["exposure_s"].to_numpy(float)
    elapsed = clean["elapsed_s"].to_numpy(float)
    xraw = clean.loc[:, columns].to_numpy(float) if columns else np.empty((len(clean), 0))
    if (predictor_center is None) != (predictor_scale is None):
        raise ValueError(
            "predictor_center and predictor_scale must be supplied together"
        )
    if columns and predictor_center is not None:
        center = np.asarray(predictor_center, float).reshape(-1)
        scale = np.asarray(predictor_scale, float).reshape(-1)
        if center.shape != (len(columns),) or scale.shape != (len(columns),):
            raise ValueError(
                "predictor_center and predictor_scale must match predictors"
            )
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
            raise ValueError("predictor scaling must be finite")
        if np.any(scale <= 0):
            raise ValueError("predictor_scale values must be greater than zero")
    else:
        center = np.nanmean(xraw, axis=0) if columns else np.empty(0)
        scale = np.nanstd(xraw, axis=0) if columns else np.empty(0)
        scale[scale < 1e-8] = 1.0
    x = (xraw - center) / scale if columns else xraw
    requested_type, effective_type, group_design, effect_design_spec, group_labels = (
        _resolve_effect_structure(clean, model_type, effect_group)
    )
    n_group_parameters = group_design.shape[1] if effective_type != "pooled" else 0
    spline_spec = None
    if baseline == "spline":
        base, spline_spec = _timing_spline_basis(elapsed)
        design = np.column_stack([base, x])
        initial = np.r_[np.zeros(design.shape[1]), np.zeros(n_group_parameters)]
        initial[0] = np.log(max(y.sum() / dt.sum(), 1e-4))
        bounds = [(None, None)] * len(initial); baseline_size = base.shape[1]
    elif baseline == "weibull":
        initial = np.r_[np.log(max(y.sum() / dt.sum(), 1e-4)), 0.0, .06,
                        np.zeros(x.shape[1] + n_group_parameters)]
        bounds = ([(None, None), (-.9, 5.0), tuple(refractory_bounds_s)]
                  + [(None, None)] * (x.shape[1] + n_group_parameters))
        baseline_size = 3
    elif baseline == "constant":
        initial = np.r_[np.log(max(y.sum() / dt.sum(), 1e-4)), .06,
                        np.zeros(x.shape[1] + n_group_parameters)]
        bounds = ([(None, None), tuple(refractory_bounds_s)]
                  + [(None, None)] * (x.shape[1] + n_group_parameters))
        baseline_size = 2
    elif baseline == "gamma":
        # shape = 1 + exp(log_shape_minus_one), so the post-refractory
        # gamma hazard rises toward a plateau rather than starting by falling.
        initial = np.r_[np.log(1.0), np.log(.20), .06,
                        np.zeros(x.shape[1] + n_group_parameters)]
        bounds = [(-7, 5), (np.log(.01), np.log(5.0)),
                  tuple(refractory_bounds_s)] + [(None, None)] * (x.shape[1] + n_group_parameters)
        baseline_size = 3
    elif baseline == "loglogistic":
        # shape > 1 gives a hazard that rises to a peak and then declines.
        initial = np.r_[np.log(1.0), np.log(.30), .06,
                        np.zeros(x.shape[1] + n_group_parameters)]
        bounds = [(-7, 5), (np.log(.01), np.log(5.0)),
                  tuple(refractory_bounds_s)] + [(None, None)] * (x.shape[1] + n_group_parameters)
        baseline_size = 3
    elif baseline == "lognormal":
        # Log-normal event-time distribution after an optional refractory
        # shift. mu is log median time and sigma is positive.
        initial = np.r_[np.log(.30), np.log(.60), .06,
                        np.zeros(x.shape[1] + n_group_parameters)]
        bounds = [(np.log(.01), np.log(10.0)), (np.log(.08), np.log(3.0)),
                  tuple(refractory_bounds_s)] + [(None, None)] * (x.shape[1] + n_group_parameters)
        baseline_size = 3
    elif baseline == "exp_decay":
        # lambda_0(t) = plateau + early * exp(-t / tau).  All components
        # remain positive through their log parameterization.
        empirical_rate = max(y.sum() / dt.sum(), 1e-4)
        initial = np.r_[
            np.log(empirical_rate / 2), np.log(empirical_rate / 2),
            np.log(.20), np.zeros(x.shape[1] + n_group_parameters),
        ]
        bounds = (
            [(-12, 8), (-12, 8), (np.log(.01), np.log(10.0))]
            + [(None, None)] * (x.shape[1] + n_group_parameters)
        )
        baseline_size = 3
    else:
        raise ValueError(
            "baseline must be constant, exp_decay, gamma, loglogistic, "
            "lognormal, weibull, or spline"
        )

    warm_started = False
    if initial_fit is not None:
        previous_parameters = np.asarray(
            initial_fit.get("parameters", []), dtype=float
        )
        previous_predictors = tuple(initial_fit.get("predictors", ()))
        previous_group_parameters = np.asarray(
            initial_fit.get("group_effect_parameters", []), dtype=float
        )
        previous_baseline_size = (
            len(previous_parameters)
            - len(previous_predictors)
            - len(previous_group_parameters)
        )
        if (
            initial_fit.get("baseline") == baseline
            and previous_baseline_size == baseline_size
            and np.all(np.isfinite(previous_parameters))
        ):
            initial[:baseline_size] = previous_parameters[:baseline_size]
            previous_index = {
                name: index for index, name in enumerate(previous_predictors)
            }
            for index, name in enumerate(predictors):
                if name in previous_index:
                    initial[baseline_size + index] = previous_parameters[
                        previous_baseline_size + previous_index[name]
                    ]
            if (
                n_group_parameters
                and len(previous_group_parameters) == n_group_parameters
                and initial_fit.get("model_type") == effective_type
                and initial_fit.get("effect_design_spec") == effect_design_spec
            ):
                initial[-n_group_parameters:] = previous_group_parameters
            for index, (lower, upper) in enumerate(bounds):
                if lower is not None:
                    initial[index] = max(initial[index], lower)
                if upper is not None:
                    initial[index] = min(initial[index], upper)
            warm_started = True

    def objective(parameters):
        group_effect = (
            group_design @ parameters[-n_group_parameters:]
            if n_group_parameters else 0.0
        )
        if baseline == "weibull":
            intercept, power, refractory = parameters[:3]
            active = elapsed > refractory
            if np.any((y > 0) & ~active):
                return 1e12 + 1e9 * np.sum((y > 0) & ~active)
            eta = np.full(len(y), -np.inf)
            eta[active] = intercept + power * np.log(np.maximum(elapsed[active] - refractory, 1e-6))
            if x.shape[1]: eta[active] += x[active] @ parameters[3:3+x.shape[1]]
            if n_group_parameters: eta[active] += group_effect[active]
            cumulative = np.exp(np.clip(eta, -40, 30)) * dt
        elif baseline == "constant":
            intercept, refractory = parameters[:2]
            active_dt = np.maximum(elapsed + dt - refractory, 0) - np.maximum(elapsed - refractory, 0)
            eta = intercept + (x @ parameters[2:2+x.shape[1]] if x.shape[1] else 0.0) + group_effect
            cumulative = np.exp(np.clip(eta, -40, 30)) * active_dt
        elif baseline == "gamma":
            shape = 1.0 + np.exp(parameters[0]); scale_gamma = np.exp(parameters[1])
            refractory = parameters[2]
            start = np.maximum(elapsed - refractory, 0.0)
            stop = np.maximum(elapsed + dt - refractory, 0.0)
            survival_start = np.maximum(gammaincc(shape, start / scale_gamma), 1e-300)
            survival_stop = np.maximum(gammaincc(shape, stop / scale_gamma), 1e-300)
            base_cumulative = np.maximum(np.log(survival_start) - np.log(survival_stop), 0.0)
            linear = (x @ parameters[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
            multiplier = np.exp(np.clip(linear, -40, 30))
            cumulative = base_cumulative * multiplier
        elif baseline == "loglogistic":
            shape = 1.0 + np.exp(parameters[0]); scale_ll = np.exp(parameters[1])
            refractory = parameters[2]
            start = np.maximum(elapsed - refractory, 0.0)
            stop = np.maximum(elapsed + dt - refractory, 0.0)
            log_start = shape * np.log(np.maximum(start / scale_ll, 1e-300))
            log_stop = shape * np.log(np.maximum(stop / scale_ll, 1e-300))
            base_cumulative = (
                np.logaddexp(0.0, log_stop)
                - np.logaddexp(0.0, log_start)
            )
            linear = (x @ parameters[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
            cumulative = base_cumulative * np.exp(np.clip(linear, -40, 30))
        elif baseline == "lognormal":
            mu = parameters[0]; sigma = np.exp(parameters[1])
            refractory = parameters[2]
            start = np.maximum(elapsed - refractory, 0.0)
            stop = np.maximum(elapsed + dt - refractory, 0.0)
            z_start = (np.log(np.maximum(start, 1e-300)) - mu) / sigma
            z_stop = (np.log(np.maximum(stop, 1e-300)) - mu) / sigma
            base_cumulative = np.maximum(
                norm.logsf(z_start) - norm.logsf(z_stop), 0.0
            )
            linear = (x @ parameters[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
            cumulative = base_cumulative * np.exp(np.clip(linear, -40, 30))
        elif baseline == "exp_decay":
            plateau = np.exp(parameters[0])
            early = np.exp(parameters[1])
            tau = np.exp(parameters[2])
            start = np.maximum(elapsed, 0.0)
            stop = np.maximum(elapsed + dt, start)
            base_cumulative = (
                plateau * (stop - start)
                + early * tau * (np.exp(-start / tau) - np.exp(-stop / tau))
            )
            linear = (x @ parameters[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
            cumulative = base_cumulative * np.exp(np.clip(linear, -40, 30))
        else:
            eta = design @ parameters[:design.shape[1]] + group_effect
            cumulative = np.exp(np.clip(eta, -40, 30)) * dt
        log_event = np.log(np.maximum(-np.expm1(-cumulative), 1e-300))
        loglik = y * log_event + (1 - y) * (-cumulative)
        predictor_stop = baseline_size + x.shape[1]
        penalty = .5 * float(ridge) * np.sum(parameters[baseline_size:predictor_stop] ** 2)
        if effective_type == "random" and n_group_parameters:
            scales = _random_effect_scales(effect_design_spec, random_effect_sd)
            penalty += .5 * np.sum(
                (parameters[-n_group_parameters:] / scales) ** 2
            )
        return float(-np.sum(loglik) + penalty)

    optimized_parameter_indices = np.arange(len(initial), dtype=int)
    with threadpool_limits(limits=1):
        if baseline in {"weibull", "constant", "gamma", "loglogistic", "lognormal"}:
            # The refractory boundary changes which bins have exactly zero
            # hazard, so profiling it is much more stable than differentiating
            # through that discontinuity.
            event_elapsed = elapsed[y > 0]
            maximum_refractory = min(float(refractory_bounds_s[1]),
                                     float(np.min(event_elapsed)) - 1e-6)
            minimum_refractory = float(refractory_bounds_s[0])
            if maximum_refractory < minimum_refractory:
                minimum_refractory = max(0.0, maximum_refractory)
            grid = np.linspace(minimum_refractory, maximum_refractory, 11)
            candidates = []
            refractory_index = {
                "weibull": 2, "constant": 1, "gamma": 2,
                "loglogistic": 2, "lognormal": 2,
            }[baseline]
            reduced_initial = np.delete(initial, refractory_index)
            reduced_bounds = bounds[:refractory_index] + bounds[refractory_index + 1:]
            optimized_parameter_indices = np.delete(
                optimized_parameter_indices, refractory_index
            )
            for refractory in np.unique(grid):
                def profiled(parameters, refractory=refractory):
                    return objective(np.insert(parameters, refractory_index, refractory))
                candidate = minimize(
                    profiled, reduced_initial, method="L-BFGS-B",
                    bounds=reduced_bounds,
                    options={"maxiter": int(maxiter), "ftol": 1e-10},
                )
                full = np.insert(candidate.x, refractory_index, refractory)
                candidates.append((float(profiled(candidate.x)), candidate, full))
                reduced_initial = candidate.x
            _, result, full_parameters = min(candidates, key=lambda value: value[0])
            result.x = full_parameters
        else:
            result = minimize(objective, initial, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": int(maxiter), "ftol": 1e-10})

    predictor_covariance = None
    predictor_standard_error = None
    hessian_uncertainty_message = None
    if estimate_hessian_uncertainty:
        try:
            predictor_full_indices = np.arange(
                baseline_size, baseline_size + len(predictors), dtype=int,
            )
            reduced_lookup = {
                full_index: reduced_index
                for reduced_index, full_index in enumerate(
                    optimized_parameter_indices
                )
            }
            predictor_reduced_indices = np.asarray([
                reduced_lookup[index] for index in predictor_full_indices
            ], dtype=int)
            selector = np.eye(
                len(optimized_parameter_indices), dtype=float,
            )[:, predictor_reduced_indices]
            inverse_hessian = result.hess_inv
            projected = (
                inverse_hessian.matmat(selector)
                if hasattr(inverse_hessian, "matmat")
                else np.asarray(inverse_hessian, float) @ selector
            )
            predictor_covariance = selector.T @ np.asarray(projected, float)
            predictor_covariance = .5 * (
                predictor_covariance + predictor_covariance.T
            )
            diagonal = np.diag(predictor_covariance)
            predictor_standard_error = np.sqrt(
                np.where(diagonal >= 0, diagonal, np.nan)
            )
            if not np.all(np.isfinite(predictor_standard_error)):
                hessian_uncertainty_message = (
                    "The inverse-Hessian approximation produced non-finite "
                    "standard errors for one or more predictors."
                )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            predictor_covariance = None
            predictor_standard_error = None
            hessian_uncertainty_message = str(exc)
    return {
        "baseline": baseline, "predictors": predictors, "parameters": result.x,
        "predictor_center": center, "predictor_scale": scale,
        "spline_spec": spline_spec, "ridge": float(ridge),
        "converged": bool(result.success), "message": str(result.message),
        "train_nll": float(objective(result.x)), "n_rows": int(len(clean)),
        "n_events": int(y.sum()), "refractory_bounds_s": tuple(refractory_bounds_s),
        "model_type_requested": requested_type, "model_type": effective_type,
        "effect_group": effect_group, "effect_groups": group_labels,
        "effect_design_spec": effect_design_spec,
        "group_effect_parameters": np.asarray(result.x[-n_group_parameters:], float) if n_group_parameters else np.empty(0),
        "random_effect_sd": tuple(np.asarray(random_effect_sd, float).reshape(-1)),
        "warm_started": warm_started,
        "hessian_uncertainty": bool(estimate_hessian_uncertainty),
        "hessian_uncertainty_method": "L-BFGS inverse-Hessian approximation",
        "hessian_uncertainty_message": hessian_uncertainty_message,
        "predictor_covariance": predictor_covariance,
        "predictor_standard_error": predictor_standard_error,
    }


def _predict_saccade_timing(model, risk):
    columns = list(model["predictors"])
    clean = risk.dropna(subset=["elapsed_s", "exposure_s", *columns]).copy()
    elapsed = clean["elapsed_s"].to_numpy(float); dt = clean["exposure_s"].to_numpy(float)
    raw = clean.loc[:, columns].to_numpy(float) if columns else np.empty((len(clean), 0))
    x = ((raw - model["predictor_center"]) / model["predictor_scale"]
         if columns else raw)
    if (
        model.get("model_type", "pooled") == "pooled"
        or not all(column in clean.columns for column in _effect_group_columns(
            model.get("effect_group", "day_id")
        ))
    ):
        # Synthetic prediction grids (e.g. the baseline-hazard plot) have no
        # group identity and therefore represent the population-level offset.
        group_effect = np.zeros(len(clean))
    else:
        group_effect = _effect_design_for_fit(clean, model) @ model["group_effect_parameters"]
    p = model["parameters"]
    if model["baseline"] == "weibull":
        active = elapsed > p[2]; eta = np.full(len(clean), -np.inf)
        eta[active] = p[0] + p[1] * np.log(np.maximum(elapsed[active] - p[2], 1e-6))
        if x.shape[1]: eta[active] += x[active] @ p[3:3+x.shape[1]]
        eta[active] += group_effect[active]
        cumulative = np.exp(np.clip(eta, -40, 30)) * dt
    elif model["baseline"] == "constant":
        active_dt = np.maximum(elapsed + dt - p[1], 0) - np.maximum(elapsed - p[1], 0)
        eta = p[0] + (x @ p[2:2+x.shape[1]] if x.shape[1] else 0.0) + group_effect
        cumulative = np.exp(np.clip(eta, -40, 30)) * active_dt
    elif model["baseline"] == "gamma":
        shape = 1.0 + np.exp(p[0]); scale_gamma = np.exp(p[1])
        start = np.maximum(elapsed - p[2], 0.0)
        stop = np.maximum(elapsed + dt - p[2], 0.0)
        survival_start = np.maximum(gammaincc(shape, start / scale_gamma), 1e-300)
        survival_stop = np.maximum(gammaincc(shape, stop / scale_gamma), 1e-300)
        cumulative = np.maximum(np.log(survival_start) - np.log(survival_stop), 0.0)
        linear = (x @ p[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
        cumulative *= np.exp(np.clip(linear, -40, 30))
    elif model["baseline"] == "loglogistic":
        shape = 1.0 + np.exp(p[0]); scale_ll = np.exp(p[1])
        start = np.maximum(elapsed - p[2], 0.0)
        stop = np.maximum(elapsed + dt - p[2], 0.0)
        log_start = shape * np.log(np.maximum(start / scale_ll, 1e-300))
        log_stop = shape * np.log(np.maximum(stop / scale_ll, 1e-300))
        cumulative = (
            np.logaddexp(0.0, log_stop)
            - np.logaddexp(0.0, log_start)
        )
        linear = (x @ p[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
        cumulative *= np.exp(np.clip(linear, -40, 30))
    elif model["baseline"] == "lognormal":
        mu = p[0]; sigma = np.exp(p[1])
        start = np.maximum(elapsed - p[2], 0.0)
        stop = np.maximum(elapsed + dt - p[2], 0.0)
        z_start = (np.log(np.maximum(start, 1e-300)) - mu) / sigma
        z_stop = (np.log(np.maximum(stop, 1e-300)) - mu) / sigma
        cumulative = np.maximum(norm.logsf(z_start) - norm.logsf(z_stop), 0.0)
        linear = (x @ p[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
        cumulative *= np.exp(np.clip(linear, -40, 30))
    elif model["baseline"] == "exp_decay":
        plateau = np.exp(p[0]); early = np.exp(p[1]); tau = np.exp(p[2])
        start = np.maximum(elapsed, 0.0)
        stop = np.maximum(elapsed + dt, start)
        cumulative = (
            plateau * (stop - start)
            + early * tau * (np.exp(-start / tau) - np.exp(-stop / tau))
        )
        linear = (x @ p[3:3+x.shape[1]] if x.shape[1] else 0.0) + group_effect
        cumulative *= np.exp(np.clip(linear, -40, 30))
    else:
        base, _ = _timing_spline_basis(elapsed, model["spline_spec"])
        design = np.column_stack([base, x])
        eta = design @ p[:design.shape[1]] + group_effect
        cumulative = np.exp(np.clip(eta, -40, 30)) * dt
    probability = -np.expm1(-cumulative)
    return clean.index.to_numpy(), probability


# Public analysis-neutral API.
fit_discrete_time_hazard = _fit_saccade_timing_one
predict_discrete_time_hazard = _predict_saccade_timing
resolve_effect_structure = _resolve_effect_structure
random_effect_scales = _random_effect_scales
effect_design_from_spec = _effect_design_from_spec
effect_design_for_fit = _effect_design_for_fit
