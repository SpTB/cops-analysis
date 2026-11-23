"""Family-independent diagnostics for modern empirical VL2 fits.

No learner/optimizer/JAX modules are imported. State order is always L, R, N.
Observed xi contains posterior *joint* transition mass; conditional xi contains
row-stochastic model transition probabilities. Predicted xi is their product
with observed origin mass, not an independently predicted state occupancy.

Plots are descriptive fits unless config['evaluation'] explicitly marks CV.
Raw posterior mass/exposure is used for calibration plots and trial counts;
fit row weights are used for cross-entropy and interval R2. Multiple animals
are never silently pooled in a plot: select animal=... when necessary.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FAMILIES = {
    "no_learning": ("No learning", "#777777"),
    "positive_evidence": ("Accumulator", "#D55E00"),
    "rescorla_wagner": ("RW", "#0072B2"),
    "pearce_hall": ("PH", "#AA4499"),
    "dual_timescale": ("Dual timescale", "#009E73"),
    "surprise_gated_rw": ("Surprise gain (SG)", "#CC6677"),
}
# The five fitted associative families remain the default 2.1 model contract.
# Task-informed references can share the same prediction/diagnostic contract
# without pretending to be another associative learning rule.
DISPLAY_FAMILIES = {
    "no_learning": FAMILIES["no_learning"],
    "ideal_observer": ("Perfect learner (ideal observer)", "#E6AB02"),
    **{name: value for name, value in FAMILIES.items() if name != "no_learning"},
}
CELLS = tuple(a+b for a in "LRN" for b in "LRN")
EVENTS = {"all": ("LR", "LN", "RL", "RN", "NL", "NR"),
          "acquisition": ("NL", "NR"), "loss": ("LN", "RN"),
          "switch": ("LR", "RL")}
GROUP_KEYS = ("animal", "dataset", "session_id", "date", "block", "trial")


def _models(frame, models=None):
    available = tuple(dict.fromkeys(frame["model"].astype(str)))
    if models is None or (isinstance(models, str) and models.lower() == "all"):
        return tuple(x for x in DISPLAY_FAMILIES if x in available) + tuple(
            x for x in available if x not in DISPLAY_FAMILIES)
    selected = (models,) if isinstance(models, str) else tuple(models)
    selected = tuple(dict.fromkeys(map(str, selected)))
    if not selected or set(selected)-set(available):
        raise ValueError(f"Select fitted models from {available}")
    return selected


def _label(model):
    return DISPLAY_FAMILIES.get(model, (model, "#444444"))[0]


def _color(model):
    return DISPLAY_FAMILIES.get(model, (model, "#444444"))[1]


def _tick_label(model):
    return {"ideal_observer": "Perfect", "positive_evidence": "Accum.",
            "dual_timescale": "DT", "surprise_gated_rw": "SG"}.get(model, _label(model))


def _evaluation(fit):
    value = str(fit.get("config", {}).get("evaluation", "in_sample")).lower()
    return "Held-out" if value in {"cross_validated", "cross-validation", "cv", "held_out", "held-out"} else "In-sample"


def _value_label(fit):
    scale = fit.get("config", {}).get("value_scale", "fit scale")
    unit = "fixed physical-density scale" if scale == "physical_density_fixed" else "fit scale"
    return f"Alternative value advantage\n({unit})"


def _tensor(frame, prefix):
    return frame[[f"{prefix}_xi_{c}" for c in CELLS]].to_numpy(float).reshape(-1, 3, 3)


def validate_predictions(fit):
    """Validate the generic prediction contract without changing the fit."""
    frame = fit["predictions"]
    required = {"model", "trial", "duration_sec"} | {
        f"{prefix}_xi_{c}" for prefix in ("observed", "conditional") for c in CELLS}
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("A nonempty predictions DataFrame is required")
    if required-set(frame):
        raise ValueError(f"Missing prediction columns: {sorted(required-set(frame))}")
    order = tuple(fit.get("config", {}).get("state_order", ("L", "R", "N")))
    if order != ("L", "R", "N"):
        raise ValueError("Prediction state order must be L, R, N")
    for model, current in frame.groupby("model", sort=False, observed=True):
        observed, conditional = _tensor(current, "observed"), _tensor(current, "conditional")
        if np.any(~np.isfinite(observed)) or np.any(observed < -1e-7):
            raise ValueError(f"{model}: observed xi must be finite nonnegative posterior mass")
        if np.any(observed.sum(axis=(1, 2)) <= 0):
            raise ValueError(f"{model}: zero posterior-mass rows must be excluded explicitly")
        if (np.any(~np.isfinite(conditional)) or np.any(conditional < -1e-7)
                or not np.allclose(conditional.sum(axis=2), 1., atol=2e-5)):
            raise ValueError(f"{model}: conditional xi rows must be finite probabilities summing to one")
        if np.any(~np.isfinite(current["duration_sec"])) or np.any(current["duration_sec"] <= 0):
            raise ValueError("All scored durations must be finite and positive")
        if "weight" in current and (np.any(~np.isfinite(current.weight)) or np.any(current.weight < 0)):
            raise ValueError("Fit weights must be finite and nonnegative")
        predicted_columns = {f"predicted_xi_{c}" for c in CELLS}
        if predicted_columns & set(current):
            if not predicted_columns.issubset(current):
                raise ValueError("Provide all nine predicted xi columns, or omit all to derive them")
            expected = observed.sum(axis=2)[:, :, None]*conditional
            if not np.allclose(_tensor(current, "predicted"), expected, atol=2e-5, rtol=2e-5):
                raise ValueError("Predicted xi must equal observed origin mass times conditional probability")
    return True


def _frame(fit, models=None, animal=None):
    validate_predictions(fit)
    frame = fit["predictions"]
    selected = _models(frame, models)
    keep = frame["model"].astype(str).isin(selected)
    if "animal" in frame:
        animals = tuple(frame.loc[keep, "animal"].dropna().astype(str).unique())
        if animal is None and len(animals) > 1:
            raise ValueError(f"Select animal=...; plots do not pool animals {animals}")
        if animal is not None:
            keep &= frame["animal"].astype(str).eq(str(animal))
    elif animal is not None:
        configured = fit.get("config", {}).get("animal")
        if configured is not None and str(configured) != str(animal):
            raise ValueError("Requested animal is not in this fit")
    if not keep.any():
        raise ValueError("No predictions match this animal/model selection")
    return frame.loc[keep], selected


def _weighted_r2(observed, predicted, weight=None, null=None):
    observed, predicted = np.broadcast_arrays(np.asarray(observed, float), np.asarray(predicted, float))
    weight = np.ones_like(observed) if weight is None else np.broadcast_to(weight, observed.shape)
    good = np.isfinite(observed) & np.isfinite(predicted) & np.isfinite(weight) & (weight > 0)
    if not np.any(good):
        return np.nan, np.nan, np.nan
    y, p, w = observed[good], predicted[good], weight[good]
    reference = np.full_like(y, np.sum(w*y)/np.sum(w)) if null is None else np.broadcast_to(null, observed.shape)[good]
    residual, denominator = float(np.sum(w*(y-p)**2)), float(np.sum(w*(y-reference)**2))
    return (1-residual/denominator if denominator > 1e-20 else np.nan), residual, denominator


def _metric_groups(frame):
    keys = (["animal"] if "animal" in frame else []) + ["model"]
    for identity, current in frame.groupby(keys, sort=False, observed=True, dropna=False):
        identity = identity if isinstance(identity, tuple) else (identity,)
        yield dict(zip(keys, identity)), current


def _event_arrays(current):
    observed, probability = _tensor(current, "observed"), _tensor(current, "conditional")
    origin = observed.sum(axis=2)
    predicted = origin[:, :, None]*probability
    weight = current["weight"].to_numpy(float) if "weight" in current else np.ones(len(current))
    return observed, probability, origin, predicted, weight


def _family_arrays(observed, predicted, origin, family):
    cells = [("LRN".index(c[0]), "LRN".index(c[1])) for c in EVENTS[family]]
    origins = sorted({i for i, _ in cells})
    risk = origin[:, origins].sum(axis=1)
    y = sum(observed[:, i, j] for i, j in cells)
    p = sum(predicted[:, i, j] for i, j in cells)
    return risk, y, p


def cross_entropy_table(fit):
    """Posterior-weighted cross-entropy; subfamilies are descriptive binary scores."""
    validate_predictions(fit)
    rows = []
    for identity, current in _metric_groups(fit["predictions"]):
        observed, probability, origin, predicted, weight = _event_arrays(current)
        for family in EVENTS:
            if family == "all":
                mass = float(np.sum(weight[:, None, None]*observed))
                total = float(-np.sum(weight[:, None, None]*observed*np.log(np.clip(probability, 1e-12, 1))))
                event = np.sum(observed, axis=(1, 2))-np.trace(observed, axis1=1, axis2=2)
            else:
                risk, event, pred = _family_arrays(observed, predicted, origin, family)
                q = np.divide(event, risk, out=np.zeros_like(risk), where=risk > 0)
                p = np.clip(np.divide(pred, risk, out=np.zeros_like(risk), where=risk > 0), 1e-12, 1-1e-12)
                mass = float(np.sum(weight*risk))
                total = float(-np.sum(weight*risk*(q*np.log(p)+(1-q)*np.log1p(-p))))
            rows.append({**identity, "transition_family": family, "cross_entropy": total/mass if mass > 0 else np.nan,
                         "nll_sum": total, "posterior_mass": mass, "event_mass": float(np.sum(weight*event)),
                         "n_intervals": len(current)})
    return pd.DataFrame(rows)


def interval_r2_table(fit):
    """Origin-conditioned Efron R2, not an occupancy-reconstruction statistic.

    The descriptive null is the observed constant conditional distribution
    (separately per origin). It is not a separately cross-fitted null model.
    """
    validate_predictions(fit)
    rows = []
    for identity, current in _metric_groups(fit["predictions"]):
        observed, probability, origin, predicted, weight = _event_arrays(current)
        q = np.divide(observed, origin[:, :, None], out=np.full_like(observed, np.nan), where=origin[:, :, None] > 0)
        w = np.broadcast_to(weight[:, None, None]*origin[:, :, None], q.shape)
        means = np.divide(np.nansum(w*q, axis=0), np.sum(w, axis=0), out=np.full((3, 3), np.nan), where=np.sum(w, axis=0) > 0)
        r2, residual, null = _weighted_r2(q, probability, w, means[None])
        rows.append({**identity, "transition_family": "all", "scope": "pooled", "r2": r2,
                     "residual_ss": residual, "null_ss": null, "n_intervals": len(current)})
        for family in tuple(EVENTS)[1:]:
            risk, event, pred = _family_arrays(observed, predicted, origin, family)
            q = np.divide(event, risk, out=np.full_like(risk, np.nan), where=risk > 0)
            p = np.divide(pred, risk, out=np.full_like(risk, np.nan), where=risk > 0)
            r2, residual, null = _weighted_r2(q, p, weight*risk)
            rows.append({**identity, "transition_family": family, "scope": "pooled", "r2": r2,
                         "residual_ss": residual, "null_ss": null, "n_intervals": int(np.sum(risk > 0))})
    return pd.DataFrame(rows)


def trial_count_r2_table(fit):
    """R2 of posterior event counts; retain animal/task/session/trial identities."""
    validate_predictions(fit)
    source, parts = fit["predictions"], []
    keys = ["model"]+[c for c in GROUP_KEYS if c in source]
    if "fold" in source:
        keys.append("fold")
    for identity, current in _metric_groups(source):
        observed, _, origin, predicted, _ = _event_arrays(current)
        for family in EVENTS:
            _, y, p = _family_arrays(observed, predicted, origin, family)
            part = current[keys].copy()
            part["observed_count"], part["predicted_count"] = y, p
            part = part.groupby(keys, as_index=False, observed=True, dropna=False)[["observed_count", "predicted_count"]].sum()
            part["transition_family"] = family
            parts.append(part)
    counts = pd.concat(parts, ignore_index=True)
    rows = []
    group_keys = (["animal"] if "animal" in counts else [])+["model", "transition_family"]
    for identity, current in counts.groupby(group_keys, sort=False, observed=True, dropna=False):
        r2, residual, null = _weighted_r2(current.observed_count, current.predicted_count)
        rows.append({**dict(zip(group_keys, identity)), "scope": "pooled", "r2": r2,
                     "residual_ss": residual, "null_ss": null, "n_trials": len(current)})
    return pd.DataFrame(rows), counts


def plot_fit(fit, *, models=None, animal=None):
    """Return (figure, axes[2,4], tables) for cross-entropy and trial-count R2."""
    frame, selected = _frame(fit, models, animal)
    subset = {**fit, "predictions": frame}
    entropy = cross_entropy_table(subset)
    r2, counts = trial_count_r2_table(subset)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    for col, family in enumerate(EVENTS):
        for row, table, metric, label in ((0, entropy, "cross_entropy", "Posterior cross-entropy (lower is better)"),
                                          (1, r2, "r2", "Trial event-count R²")):
            current = table.loc[table.transition_family.eq(family)].set_index("model")
            values = current.reindex(selected)[metric].to_numpy(float)
            axes[row, col].bar(np.arange(len(selected)), values, color=[_color(m) for m in selected])
            for position in np.flatnonzero(~np.isfinite(values)):
                axes[row, col].text(position, .03, "n.a.", ha="center", fontsize=8,
                                    transform=axes[row, col].get_xaxis_transform())
            axes[row, col].set(xticks=np.arange(len(selected)), xticklabels=[_tick_label(m) for m in selected],
                               title=family, ylabel=label)
            axes[row, col].tick_params(axis="x", rotation=35)
            for tick in axes[row, col].get_xticklabels():
                tick.set_horizontalalignment("right")
            axes[row, col].grid(axis="y", alpha=.2)
            if row:
                axes[row, col].axhline(0, color=".4", ls="--", lw=.8)
    fig.suptitle(f"{_evaluation(fit)} transition fit; trial counts are soft HMM posterior mass")
    return fig, axes, {"cross_entropy": entropy, "trial_r2": r2, "trial_counts": counts}


def plot_interval_r2(fit, *, models=None, animal=None):
    """Return (figure, four axes, table) for origin-conditioned interval R2."""
    frame, selected = _frame(fit, models, animal)
    table = interval_r2_table({**fit, "predictions": frame})
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), layout="constrained")
    for axis, family in zip(axes, EVENTS):
        current = table.loc[table.transition_family.eq(family)].set_index("model")
        values = current.reindex(selected).r2.to_numpy(float)
        axis.bar(np.arange(len(selected)), values, color=[_color(m) for m in selected])
        for position in np.flatnonzero(~np.isfinite(values)):
            axis.text(position, .03, "n.a.", ha="center", fontsize=8, transform=axis.get_xaxis_transform())
        axis.axhline(0, color=".4", ls="--", lw=.8)
        axis.set(title=family, ylabel="Origin-conditioned interval R²", xticks=range(len(selected)),
                 xticklabels=[_tick_label(m) for m in selected])
        axis.tick_params(axis="x", rotation=35)
        for tick in axis.get_xticklabels():
            tick.set_horizontalalignment("right")
        axis.grid(axis="y", alpha=.2)
    fig.suptitle(f"{_evaluation(fit)} interval R²; conditional destination probabilities, not state occupancy")
    return fig, axes, table


LEARNING_PARAMETERS = {
    "alpha": ("learning gain", "gain", ("positive_evidence", "rescorla_wagner", "pearce_hall")),
    "learning_gain": ("learning gain", "gain", ("positive_evidence", "rescorla_wagner", "pearce_hall")),
    "eta": ("associability update", "unitless", ("pearce_hall",)),
    "alpha_slow": ("slow learning gain", "gain", ("dual_timescale",)),
    "alpha_fast": ("fast learning gain", "gain", ("dual_timescale",)),
    "fast_weight": ("fast-component weight", "fraction", ("dual_timescale",)),
    "gain_base": ("baseline learning gain", "gain", ("surprise_gated_rw",)),
    "gain_high": ("high-surprise learning gain", "gain", ("surprise_gated_rw",)),
}


def parameter_table(fit, *, models=None, animal=None):
    """Wide fold_parameters to labeled long rows, using the fit's registry.

    config['readout_parameter_names'] identifies every readout column;
    config['parameter_registry'][name] may specify label, group, unit, families,
    or transform='exp'. No standard errors are invented for full-data fits.
    """
    source = fit["fold_parameters"]
    selected = _models(source, models)
    current = source.loc[source.model.astype(str).isin(selected)].copy()
    if "animal" in current:
        animals = current.animal.dropna().astype(str).unique()
        if animal is None and len(animals) > 1:
            raise ValueError("Select animal=... before plotting parameters")
        if animal is not None:
            current = current.loc[current.animal.astype(str).eq(str(animal))]
    config, rows = fit.get("config", {}), []
    registry = config.get("parameter_registry", {})
    detected = [c for c in current if c.startswith(("beta_", "gamma_", "log_")) or c.endswith("_rate_per_s")]
    names = list(dict.fromkeys(list(config.get("readout_parameter_names", ()))+
                               list(registry)+detected+list(LEARNING_PARAMETERS)))
    for name in names:
        if name not in current:
            continue
        spec = dict(registry.get(name, {}))
        learning = LEARNING_PARAMETERS.get(name)
        families = spec.get("families", learning[2] if learning else selected)
        group = spec.get("group", "Learning" if learning else
                         "Acquisition" if "acq" in name else "Loss" if "loss" in name else
                         "Switching" if "switch" in name else "Readout controls")
        transform = spec.get("transform", "exp" if name.startswith("log_") and "rate" in name else "identity")
        label = spec.get("label", learning[0] if learning else name.replace("log_", "").replace("_", " "))
        unit = spec.get("unit", learning[1] if learning else "s⁻¹" if transform == "exp" else "coefficient")
        for row in current.itertuples(index=False):
            if str(row.model) not in families:
                continue
            try:
                raw = float(getattr(row, name))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(raw):
                continue
            rows.append({"model": str(row.model), "fold": getattr(row, "fold", 0),
                         "animal": getattr(row, "animal", config.get("animal", "")),
                         "parameter": name, "raw_value": float(raw),
                         "value": float(np.exp(raw) if transform == "exp" else raw),
                         "group": group, "label": label, "unit": unit})
    return pd.DataFrame(rows)


def plot_parameters(fit, *, models=None, animal=None):
    """Plot every registered parameter; scatter fits, show mean ± SD, not CI."""
    table = parameter_table(fit, models=models, animal=animal)
    if table.empty:
        raise ValueError("No finite registered parameters to plot")
    groups = [g for g in ("Acquisition", "Loss", "Switching", "Readout controls", "Learning") if g in set(table.group)]
    groups += [g for g in table.group.unique() if g not in groups]
    rows_per_group = [int(np.ceil(table.loc[table.group.eq(g), "parameter"].nunique()/5)) for g in groups]
    fig = plt.figure(figsize=(18, 3.6*sum(rows_per_group)), layout="constrained")
    subfigures = np.atleast_1d(fig.subfigures(len(groups), 1, height_ratios=rows_per_group))
    axes_by_group = {}
    selected = _models(fit["fold_parameters"], models)
    for subfigure, group, nrows in zip(subfigures, groups, rows_per_group):
        part = table.loc[table.group.eq(group)]
        names = list(part.parameter.unique())
        ncols = min(5, len(names))
        axes = np.asarray(subfigure.subplots(nrows, ncols, squeeze=False)).ravel()
        subfigure.suptitle(group)
        axes_by_group[group] = axes[:len(names)]
        for axis, name in zip(axes, names):
            values = part.loc[part.parameter.eq(name)]
            shown = [m for m in selected if m in set(values.model)]
            for position, model in enumerate(shown):
                x = values.loc[values.model.eq(model), "value"].to_numpy(float)
                jitter = np.linspace(-.1, .1, len(x)) if len(x) > 1 else np.zeros(1)
                axis.scatter(position+jitter, x, color=_color(model), s=22)
                if len(x) > 1:
                    axis.errorbar(position, x.mean(), yerr=x.std(ddof=1), fmt="o", color="black", capsize=3)
            axis.set(title=values.label.iloc[0], ylabel=values.unit.iloc[0],
                     xticks=range(len(shown)), xticklabels=[_tick_label(m) for m in shown])
            axis.tick_params(axis="x", rotation=35)
            for tick in axis.get_xticklabels():
                tick.set_horizontalalignment("right")
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.grid(axis="y", alpha=.2)
        for axis in axes[len(names):]:
            axis.set_visible(False)
    fig.suptitle("Fitted parameters; repeated-fit scatter and mean ± SD are not confidence intervals")
    return fig, axes_by_group, table


def _common_observations(frame, models):
    keys = [c for c in GROUP_KEYS if c in frame]+[c for c in ("step",) if c in frame]
    if "step" not in keys:
        keys += [c for c in ("step_onset_abs", "time") if c in frame]
    columns = [f"observed_xi_{c}" for c in CELLS]+["duration_sec"]
    columns += [c for c in (
        "bout_age_left_sec", "bout_age_right_sec", "reward_distance_left_deg",
        "reward_distance_right_deg", "gaze_distance_left_deg", "gaze_distance_right_deg",
        "target_visibility") if c in frame]
    reference = None
    for model in models:
        current = frame.loc[frame.model.astype(str).eq(model)]
        current = current.sort_values(keys, kind="stable") if keys else current
        values = current[columns].to_numpy(float)
        labels = current[keys].astype(str).reset_index(drop=True) if keys else None
        if reference is None:
            reference = (values, labels)
        elif (values.shape != reference[0].shape or
              not np.allclose(values, reference[0], atol=1e-7, rtol=1e-6, equal_nan=True) or
              (labels is not None and not labels.equals(reference[1]))):
            return False
    return True


def _directional(frame):
    required = {f"value_{side}_z" for side in ("left", "right")}
    required |= {f"{kind}_{side}_{unit}" for kind, unit in
                 (("bout_age", "sec"), ("reward_distance", "deg"), ("gaze_distance", "deg"))
                 for side in ("left", "right")}
    missing = required-set(frame)
    if missing:
        raise ValueError(f"Directional diagnostics require {sorted(missing)}")
    parts = []
    for current, other in (("L", "R"), ("R", "L")):
        side, alternative = ("left", "right") if current == "L" else ("right", "left")
        origin = frame[[f"observed_xi_{current}{c}" for c in "LRN"]].sum(axis=1).to_numpy(float)
        probability = frame[f"conditional_xi_{current}{other}"].to_numpy(float)
        parts.append(pd.DataFrame({
            "model": frame.model.astype(str).to_numpy(), "origin_mass": origin,
            "duration_sec": frame.duration_sec.to_numpy(float),
            "observed_mass": frame[f"observed_xi_{current}{other}"].to_numpy(float),
            "predicted_mass": origin*probability,
            "value_advantage": (frame[f"value_{alternative}_z"]-frame[f"value_{side}_z"]).to_numpy(float),
            "closeness_advantage": (frame[f"reward_distance_{side}_deg"]-frame[f"reward_distance_{alternative}_deg"]).to_numpy(float),
            "gaze_distance": frame[f"gaze_distance_{alternative}_deg"].to_numpy(float),
            "bout_age": frame[f"bout_age_{side}_sec"].to_numpy(float),
        }))
    output = pd.concat(parts, ignore_index=True)
    return output.loc[output.origin_mass.gt(0)].reset_index(drop=True)


def _edges(values, n_bins, upper_quantile, *, symmetric=False):
    if int(n_bins) < 1 or not .5 < float(upper_quantile) <= 1:
        raise ValueError("Use n_bins >= 1 and .5 < upper_quantile <= 1")
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.array([-np.inf, np.inf]), np.nan, np.nan
    if np.ptp(values) <= 1e-12*max(1., float(np.max(np.abs(values)))):
        return np.array([-np.inf, np.inf]), float(values.min()), float(values.max())
    lower = float(np.quantile(values, 1-upper_quantile)) if symmetric else float(values.min())
    upper = float(np.quantile(values, upper_quantile))
    kept = values[(values >= lower) & (values <= upper)]
    interior = np.unique(np.quantile(kept, np.linspace(0, 1, int(n_bins)+1)))
    edges = np.r_[-np.inf, interior[1:-1], np.inf] if len(interior) > 1 else np.array([-np.inf, np.inf])
    return edges, lower, upper


def _aggregate(current, predictor, edges, lower, upper):
    current = current.loc[np.isfinite(current[predictor]) & current[predictor].between(lower, upper)].copy()
    if current.empty:
        return pd.DataFrame(columns=["bin", "predictor_mean", "observed_probability", "predicted_probability",
                                     "observed_rate_per_s", "predicted_rate_per_s", "exposure_sec"])
    current["bin"] = np.searchsorted(edges, current[predictor], side="right")-1
    current["weighted_predictor"] = current.origin_mass*current[predictor]
    current["exposure_sec"] = current.origin_mass*current.duration_sec
    table = current.groupby("bin", as_index=False, sort=True).agg(
        n_intervals=("origin_mass", "size"), risk_mass=("origin_mass", "sum"),
        exposure_sec=("exposure_sec", "sum"), weighted_predictor=("weighted_predictor", "sum"),
        observed_mass=("observed_mass", "sum"), predicted_mass=("predicted_mass", "sum"))
    table["predictor_mean"] = table.weighted_predictor/table.risk_mass
    indices = table["bin"].to_numpy(int)
    table["bin_lower"] = np.maximum(edges[indices], lower)
    table["bin_upper"] = np.minimum(edges[indices+1], upper)
    for prefix in ("observed", "predicted"):
        table[f"{prefix}_probability"] = table[f"{prefix}_mass"]/table.risk_mass
        table[f"{prefix}_rate_per_s"] = table[f"{prefix}_mass"]/table.exposure_sec
    return table.drop(columns="weighted_predictor")


def _diagnostic_input(fit, models, animal):
    frame, selected = _frame(fit, models, animal)
    common = _common_observations(frame, selected)
    if not common:
        warnings.warn("Observation support differs across models; observed curves are not pooled", stacklevel=2)
    return _directional(frame), selected, common


def plot_calibration(fit, *, models=None, animal=None, n_bins=8, upper_quantile=.99):
    """Switch mass/exposure versus each learner's directional value advantage."""
    data, selected, common = _diagnostic_input(fit, models, animal)
    fig, axes = plt.subplots(1, len(selected), figsize=(4.2*len(selected), 4), squeeze=False, layout="constrained")
    tables = []
    for axis, model in zip(axes.ravel(), selected):
        part = data.loc[data.model.eq(model)]
        edges, low, high = _edges(part.value_advantage, n_bins, upper_quantile, symmetric=True)
        table = _aggregate(part, "value_advantage", edges, low, high)
        table["model"], table["observations_common_across_models"] = model, common
        tables.append(table)
        axis.plot(table.predictor_mean, table.observed_rate_per_s, "ko--", label="HMM posterior observed")
        axis.plot(table.predictor_mean, table.predicted_rate_per_s, "o-", color=_color(model), label=f"{_evaluation(fit)} predicted")
        axis.axvline(0, color=".6", lw=.8, ls="--")
        axis.set(title=_label(model), xlabel=_value_label(fit), ylabel="Switch mass / risk exposure (s⁻¹)")
        axis.grid(alpha=.2)
    axes.ravel()[-1].legend(fontsize=8, frameon=False)
    fig.suptitle("Value calibration; each model has its own value bins, including a single bin for constant values")
    return fig, axes.ravel(), pd.concat(tables, ignore_index=True)


def _objective_plot(fit, predictor, xlabel, *, models, animal, n_bins, upper_quantile,
                    first_bin_min_sec=None):
    data, selected, common = _diagnostic_input(fit, models, animal)
    reference = data.loc[data.model.eq(selected[0])]
    edges, low, high = _edges(reference[predictor], n_bins, upper_quantile, symmetric=predictor == "closeness_advantage")
    if first_bin_min_sec is not None and np.isfinite(high):
        low = max(0., low)
        split = min(float(first_bin_min_sec), high)
        later = reference.loc[reference[predictor].between(split, high) & reference[predictor].gt(split), predictor]
        interior = np.quantile(later, np.linspace(0, 1, max(int(n_bins), 2))) if len(later) else []
        edges = np.r_[-np.inf, np.unique(np.r_[split, interior])[np.unique(np.r_[split, interior]) < high], np.inf]
    tables = []
    columns = 3 if first_bin_min_sec is not None else 2
    fig, axes = plt.subplots(1, columns, figsize=(5.2*columns, 4.3), layout="constrained")
    rate = predictor == "bout_age"
    observed_key = "observed_rate_per_s" if rate else "observed_probability"
    predicted_key = "predicted_rate_per_s" if rate else "predicted_probability"
    for index, model in enumerate(selected):
        table = _aggregate(data.loc[data.model.eq(model)], predictor, edges, low, high)
        table["model"], table["observations_common_across_models"] = model, common
        tables.append(table)
        if index == 0 or not common:
            axes[0].plot(table.predictor_mean, table[observed_key], "o--", color="black" if common else _color(model),
                         label="HMM posterior observed" if common else f"{_label(model)} observations")
        axes[0].plot(table.predictor_mean, table[predicted_key], "o-", color=_color(model), label=_label(model))
        axes[1].plot(table.predictor_mean, table[predicted_key]-table[observed_key], "o-", color=_color(model))
    axes[1].axhline(0, color=".4", lw=.8)
    if columns == 3 and tables and len(tables[0]):
        table = tables[0]
        display_edges = np.r_[low, edges[1:-1], high]
        for row in table.itertuples(index=False):
            a, b = display_edges[int(row.bin):int(row.bin)+2]
            axes[2].bar(a, row.exposure_sec, width=max(b-a, 1e-9), align="edge", color=".55", edgecolor="white")
        axes[2].set(title="Risk exposure per bin", ylabel="Posterior risk exposure (s)")
    axes[0].set(title=f"{_evaluation(fit)} comparison", ylabel="Switch mass / risk exposure (s⁻¹)" if rate else "P(switch | tracked origin)")
    axes[1].set(title="Calibration residual", ylabel="Predicted − observed")
    for axis in axes:
        axis.set_xlabel(xlabel)
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    if not common:
        fig.suptitle("Observation support differs across models")
    return fig, axes, pd.concat(tables, ignore_index=True)


def plot_bout_hazard(fit, *, models=None, animal=None, n_bins=12, upper_quantile=.99, first_bin_min_sec=.1):
    if not np.isfinite(first_bin_min_sec) or first_bin_min_sec <= 0:
        raise ValueError("first_bin_min_sec must be finite and positive")
    return _objective_plot(fit, "bout_age", "Posterior expected bout age (s)", models=models, animal=animal,
                           n_bins=n_bins, upper_quantile=upper_quantile, first_bin_min_sec=first_bin_min_sec)


def plot_reward_closer(fit, *, models=None, animal=None, n_bins=12, upper_quantile=.99):
    return _objective_plot(fit, "closeness_advantage", "Alternative closeness advantage: d(current) − d(other) (deg)",
                           models=models, animal=animal, n_bins=n_bins, upper_quantile=upper_quantile)


def _value_split_plot(fit, split, *, models, animal, n_bins, n_gaze_bins, upper_quantile):
    data, selected, common = _diagnostic_input(fit, models, animal)
    reference = data.loc[data.model.eq(selected[0])]
    gaze_edges, gaze_low, gaze_high = _edges(reference.gaze_distance, n_gaze_bins, upper_quantile)
    fig, axes = plt.subplots(1, len(selected), figsize=(4.3*len(selected), 4.2), squeeze=False, layout="constrained")
    tables = []
    for axis, model in zip(axes.ravel(), selected):
        part = data.loc[data.model.eq(model)].copy()
        if split == "direction":
            part["stratum"] = np.where(part.closeness_advantage > 0, "Alternative closer", "Alternative farther/equal")
        else:
            part = part.loc[part.gaze_distance.between(gaze_low, gaze_high)]
            part["stratum"] = np.searchsorted(gaze_edges, part.gaze_distance, side="right")-1
        edges, low, high = _edges(part.value_advantage, n_bins, upper_quantile, symmetric=True)
        strata = ([s for s in ("Alternative closer", "Alternative farther/equal") if s in set(part.stratum)]
                  if split == "direction" else sorted(part.stratum.unique()))
        colors = plt.cm.viridis(np.linspace(.1, .9, max(len(strata), 1)))
        for stratum, color in zip(strata, colors):
            table = _aggregate(part.loc[part.stratum.eq(stratum)], "value_advantage", edges, low, high)
            table["model"], table["stratum"], table["observations_common_across_models"] = model, str(stratum), common
            tables.append(table)
            axis.plot(table.predictor_mean, table.observed_probability, "o--", color=color, ms=3)
            if split == "direction":
                label = str(stratum)
            else:
                display = np.r_[gaze_low, gaze_edges[1:-1], gaze_high]
                a, b = display[int(stratum):int(stratum)+2]
                table["gaze_bin_lower_deg"], table["gaze_bin_upper_deg"] = a, b
                label = f"Gaze to other: {a:.2g}–{b:.2g}°"
            axis.plot(table.predictor_mean, table.predicted_probability, "o-", color=color, label=label)
        axis.set(title=_label(model), xlabel=_value_label(fit), ylabel="P(switch | tracked origin)")
        axis.axvline(0, color=".6", lw=.8, ls="--")
        axis.grid(alpha=.2)
        axis.legend(fontsize=7, frameon=False)
    fig.suptitle(f"{_evaluation(fit)} value calibration: dashed observed, solid predicted")
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return fig, axes.ravel(), table


def plot_value_direction(fit, *, models=None, animal=None, n_bins=10, upper_quantile=.99):
    return _value_split_plot(fit, "direction", models=models, animal=animal, n_bins=n_bins,
                            n_gaze_bins=3, upper_quantile=upper_quantile)


def plot_value_gaze(fit, *, models=None, animal=None, n_bins=10, n_gaze_bins=3, upper_quantile=.99):
    return _value_split_plot(fit, "gaze", models=models, animal=animal, n_bins=n_bins,
                            n_gaze_bins=n_gaze_bins, upper_quantile=upper_quantile)


# Short aliases for callers that use the statistic names rather than table names.
interval_r2 = interval_r2_table
trial_count_r2 = trial_count_r2_table
