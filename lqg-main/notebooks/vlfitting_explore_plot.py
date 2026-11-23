"""Shared six-learner exploratory VL2 diagnostics.

All standard figures delegate to vlfitting_plot's family-independent soft-xi
prediction contract. This module adds only the standalone trial-count R2
figure used by the exploratory notebooks. White dots are descriptive
individual-session R2 values, not standard errors or confidence intervals.
No fitting, learner, JAX, or raw-data code is imported here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import vlfitting_plot as core


MODEL_ORDER = tuple(core.DISPLAY_FAMILIES)
plot_fit = core.plot_fit
plot_parameters = core.plot_parameters
plot_interval_r2 = core.plot_interval_r2
plot_calibration = core.plot_calibration
plot_bout_hazard = core.plot_bout_hazard
plot_reward_closer = core.plot_reward_closer
plot_value_direction = core.plot_value_direction
plot_value_gaze = core.plot_value_gaze
cross_entropy_table = core.cross_entropy_table
interval_r2_table = core.interval_r2_table
parameter_table = core.parameter_table
validate_predictions = core.validate_predictions


def trial_count_r2_table(fit, *, models=None, animal=None):
    """Return pooled and per-session event-count R2, plus trial-level counts.

    Each denominator is the observed-count variance around the mean of the
    SAME group: pooled rows use the pooled mean; session rows use that
    session's mean. One-trial or constant-count groups have undefined R2.
    Counts remain separated by task, physical session, trial, and fold as in
    the core implementation. Animals are never silently pooled.
    """
    frame, _ = core._frame(fit, models=models, animal=animal)
    pooled, counts = core.trial_count_r2_table({**fit, "predictions": frame})
    pooled = pooled.copy()
    if "session_id" not in counts:
        return pooled, counts
    keys = [key for key in ("animal", "model", "transition_family", "dataset", "session_id")
            if key in counts]
    rows = []
    for identity, current in counts.groupby(keys, sort=False, observed=True, dropna=False):
        identity = identity if isinstance(identity, tuple) else (identity,)
        score, residual, null = core._weighted_r2(current.observed_count, current.predicted_count)
        rows.append({**dict(zip(keys, identity)), "scope": "session", "r2": score,
                     "residual_ss": residual, "null_ss": null, "n_trials": len(current)})
    metrics = pd.concat([pooled, pd.DataFrame(rows)], ignore_index=True, sort=False)
    return metrics, counts


def plot_trial_count_r2(fit, *, models=None, animal=None):
    """Return (figure, four axes, metrics, trial counts).

    Bars summarize pooled trial counts; white dots summarize each physical
    session. There is no within-animal averaging of per-session R2 to obtain
    the bars: R2 of pooled counts and mean session R2 answer different questions.
    """
    frame, selected = core._frame(fit, models=models, animal=animal)
    subset = {**fit, "predictions": frame}
    metrics, counts = trial_count_r2_table(subset)
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.7), layout="constrained")
    for axis, family in zip(axes, core.EVENTS):
        current = metrics.loc[metrics.transition_family.eq(family)]
        pooled = current.loc[current.scope.eq("pooled")].set_index("model")
        values = pooled.reindex(selected).r2.to_numpy(float)
        x = np.arange(len(selected), dtype=float)
        axis.bar(x, values, width=.72, alpha=.78, color=[core._color(model) for model in selected])
        sessions = current.loc[current.scope.eq("session")]
        for position, model in zip(x, selected):
            points = sessions.loc[sessions.model.eq(model), "r2"].to_numpy(float)
            points = points[np.isfinite(points)]
            if len(points):
                jitter = np.linspace(-.17, .17, len(points)) if len(points) > 1 else np.zeros(1)
                axis.scatter(position+jitter, points, s=21, facecolors="white", edgecolors="black",
                             linewidths=.65, alpha=.85, zorder=3)
        for position in np.flatnonzero(~np.isfinite(values)):
            axis.text(position, .03, "n.a.", ha="center", fontsize=8, transform=axis.get_xaxis_transform())
        axis.axhline(0, color=".35", linestyle="--", linewidth=.8)
        axis.set(title=family, ylabel="Trial event-count R²", xticks=x,
                 xticklabels=[core._tick_label(model) for model in selected])
        axis.tick_params(axis="x", rotation=35)
        for tick in axis.get_xticklabels():
            tick.set_horizontalalignment("right")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.grid(axis="y", alpha=.2)
    figure.suptitle(f"{core._evaluation(fit)} trial event-count R²; bars: pooled counts, white dots: individual sessions")
    return figure, axes, metrics, counts
