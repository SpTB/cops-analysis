"""Descriptive, exposure-corrected analyses of saccade timing.

This module deliberately stops short of fitting a hazard regression.  It
summarizes observed saccade onsets per second of valid tracking time and uses
direct standardization to compare reward-distance bins at a common tracking-
error distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DISTANCE_COLUMN = "tracked_target_reward_distance_deg"
ERROR_COLUMN = "tracking_error_deg"


def _risk_table(data):
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if not isinstance(data, dict):
        raise TypeError("Expected a risk-set DataFrame or prepared-range dictionary")
    risk = data.get("timing_risk_set", data.get("risk_set"))
    if risk is None:
        raise ValueError(
            "No timing risk set is present; load with build_timing_risk_set=True"
        )
    return risk.copy()


def summarize_tracking_segment_distribution(
    data, *, max_saccade_bridge_s=0.35,
):
    """Summarize stable-tracking segments by duration and saccade count.

    The timing risk set is split into inter-saccade risk intervals. Consecutive
    intervals are joined into one tracking segment only when the preceding
    interval ended in an included saccade, the tracked state did not change,
    and the gap is short enough to be the saccade itself. Censoring, missing
    exposure, trial boundaries, and tracked-state changes start new segments.

    ``estimated_duration_ms`` adds the configured presaccadic stability
    interval back to the observed eligible-risk span. It is consequently an
    estimate of the state-segment duration, not an exact raw-HMM duration.
    """
    risk = _risk_table(data)
    required = {
        "episode_id", "day_id", "block", "trial", "time_s",
        "exposure_s", "event", "censored", "tracked_state",
        "state_stability_ms",
    }
    missing = sorted(required.difference(risk.columns))
    if missing:
        raise ValueError(
            "The timing risk set is missing segment fields: "
            + ", ".join(missing)
            + ". Set REBUILD_RISK_SET=True and rerun the loading cell."
        )
    bridge = float(max_saccade_bridge_s)
    if not np.isfinite(bridge) or bridge <= 0:
        raise ValueError("max_saccade_bridge_s must be positive")
    risk = risk.loc[
        np.isfinite(risk["time_s"])
        & np.isfinite(risk["exposure_s"])
        & risk["exposure_s"].gt(0)
    ].copy()
    if risk.empty:
        raise ValueError("No finite tracking-risk rows are available")
    risk["risk_stop_s"] = risk["time_s"] + risk["exposure_s"]
    intervals = (
        risk.groupby("episode_id", observed=True, sort=False)
        .agg(
            day_id=("day_id", "first"),
            block=("block", "first"),
            trial=("trial", "first"),
            tracked_state=("tracked_state", "first"),
            start_time_s=("time_s", "min"),
            stop_time_s=("risk_stop_s", "max"),
            n_saccades=("event", "sum"),
            ended_in_saccade=("event", "max"),
            censored=("censored", "max"),
            eligible_exposure_s=("exposure_s", "sum"),
            state_stability_ms=("state_stability_ms", "max"),
        )
        .reset_index()
        .sort_values(
            ["day_id", "block", "trial", "start_time_s", "stop_time_s"]
        )
        .reset_index(drop=True)
    )
    group_columns = ["day_id", "block", "trial"]
    previous = intervals.shift()
    same_trial = np.ones(len(intervals), bool)
    for column in group_columns:
        same_trial &= intervals[column].eq(previous[column]).to_numpy()
    same_state = intervals["tracked_state"].eq(
        previous["tracked_state"]
    ).to_numpy()
    gap_s = (
        intervals["start_time_s"] - previous["stop_time_s"]
    ).to_numpy(float)
    joins_previous = (
        same_trial & same_state
        & previous["ended_in_saccade"].fillna(0).eq(1).to_numpy()
        & np.isfinite(gap_s) & (gap_s >= -1e-6) & (gap_s <= bridge)
    )
    intervals["segment_number"] = (~joins_previous).cumsum()
    segments = (
        intervals.groupby("segment_number", observed=True, sort=False)
        .agg(
            day_id=("day_id", "first"),
            block=("block", "first"),
            trial=("trial", "first"),
            tracked_state=("tracked_state", "first"),
            start_time_s=("start_time_s", "min"),
            stop_time_s=("stop_time_s", "max"),
            eligible_exposure_s=("eligible_exposure_s", "sum"),
            n_saccades=("n_saccades", "sum"),
            n_risk_intervals=("episode_id", "size"),
            terminal_censored=("censored", "last"),
            state_stability_ms=("state_stability_ms", "first"),
        )
        .reset_index(drop=True)
    )
    segments["eligible_span_ms"] = 1000.0 * (
        segments["stop_time_s"] - segments["start_time_s"]
    ).clip(lower=0)
    segments["estimated_duration_ms"] = (
        segments["eligible_span_ms"] + segments["state_stability_ms"]
    )
    contributing = segments.loc[segments["n_saccades"].gt(0)].copy()
    if contributing.empty:
        raise ValueError("No tracking segments contain an included saccade")

    count_edges = [-np.inf, 1.5, 2.5, 4.5, 9.5, np.inf]
    count_labels = ["1", "2", "3–4", "5–9", "10+"]
    duration_edges = [-np.inf, 100, 250, 500, 1000, np.inf]
    duration_labels = ["<100", "100–249", "250–499", "500–999", "1000+"]

    def distribution(values, edges, labels, measure):
        categories = pd.cut(values, edges, labels=labels, right=False)
        table = pd.DataFrame({
            "category": pd.Categorical(
                categories, categories=labels, ordered=True
            ),
            "n_saccades": contributing["n_saccades"].to_numpy(int),
        })
        rows = (
            table.groupby("category", observed=False)
            .agg(
                n_segments=("n_saccades", "size"),
                n_saccades=("n_saccades", "sum"),
            )
            .reset_index()
        )
        rows["percent_segments"] = 100 * rows["n_segments"] / len(table)
        rows["percent_saccades"] = (
            100 * rows["n_saccades"] / table["n_saccades"].sum()
        )
        rows.insert(0, "measure", measure)
        return rows

    distribution_table = pd.concat([
        distribution(
            contributing["n_saccades"], count_edges, count_labels,
            "Saccades per segment",
        ),
        distribution(
            contributing["estimated_duration_ms"], duration_edges,
            duration_labels, "Estimated duration (ms)",
        ),
    ], ignore_index=True)
    short = contributing["n_saccades"].le(2)
    duration = contributing["estimated_duration_ms"].to_numpy(float)
    summary = pd.DataFrame([{
        "n_segments_with_saccades": int(len(contributing)),
        "n_saccades": int(contributing["n_saccades"].sum()),
        "one_saccade_segments": int(
            contributing["n_saccades"].eq(1).sum()
        ),
        "two_saccade_segments": int(
            contributing["n_saccades"].eq(2).sum()
        ),
        "one_or_two_saccade_segments_percent": float(100 * short.mean()),
        "saccades_from_one_or_two_saccade_segments_percent": float(
            100 * contributing.loc[short, "n_saccades"].sum()
            / contributing["n_saccades"].sum()
        ),
        "duration_ms_q25": float(np.quantile(duration, 0.25)),
        "duration_ms_median": float(np.median(duration)),
        "duration_ms_q75": float(np.quantile(duration, 0.75)),
        "segments_under_250_ms_percent": float(
            100 * np.mean(duration < 250)
        ),
    }])
    return {
        "schema": "tracking-segment-distribution-v1",
        "segments": segments,
        "contributing_segments": contributing,
        "summary": summary,
        "distribution": distribution_table,
        "config": {
            "max_saccade_bridge_s": bridge,
            "duration_definition": (
                "eligible risk span plus the configured presaccadic "
                "state-stability interval"
            ),
        },
    }


def _weighted_quantile(values, quantiles, weights):
    values = np.asarray(values, float)
    quantiles = np.asarray(quantiles, float)
    weights = np.asarray(weights, float)
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[finite], weights[finite]
    if not len(values):
        raise ValueError("No finite, positively weighted observations")
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    positions = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(quantiles, positions, values)


def _quantile_edges(values, weights, n_bins, label):
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError(f"{label} bins must be at least 2")
    edges = _weighted_quantile(
        values, np.linspace(0, 1, n_bins + 1), weights
    )
    edges[0] = np.nanmin(values)
    edges[-1] = np.nanmax(values)
    edges = np.unique(edges)
    if len(edges) < 3:
        raise ValueError(f"{label} has too few distinct values to bin")
    # Include numerical values equal to the observed maximum.
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def _bootstrap_day_summary(
    table, *, group_columns, value_column="rate_per_s", n_bootstrap=2000,
    confidence=0.95, random_state=2026, min_day_fraction=0.60,
):
    group_columns = list(group_columns)
    days = pd.Index(pd.unique(table["day_id"]), name="day_id")
    groups = table.loc[:, group_columns].drop_duplicates().sort_values(
        group_columns
    )
    complete = (
        pd.MultiIndex.from_product(
            [days] + [pd.Index(groups[column].unique()) for column in group_columns],
            names=["day_id", *group_columns],
        ).to_frame(index=False)
        .merge(table[["day_id", *group_columns, value_column]],
               on=["day_id", *group_columns], how="left")
    )
    alpha = (1.0 - float(confidence)) / 2.0
    rng = np.random.default_rng(random_state)
    rows = []
    for key, group in complete.groupby(group_columns, sort=True, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        values = group.set_index("day_id").reindex(days)[value_column].to_numpy(float)
        finite = np.isfinite(values)
        minimum = max(1, int(np.ceil(float(min_day_fraction) * len(days))))
        if finite.sum() < minimum:
            mean = lower = upper = np.nan
        else:
            mean = float(np.nanmean(values))
            draws = np.empty(int(n_bootstrap), float)
            for draw in range(int(n_bootstrap)):
                sampled = values[rng.integers(0, len(values), len(values))]
                draws[draw] = np.nanmean(sampled)
            lower, upper = np.nanquantile(draws, [alpha, 1 - alpha])
        row = dict(zip(group_columns, key))
        row.update({
            "mean_rate_per_s": mean,
            "ci_lower": float(lower), "ci_upper": float(upper),
            "n_days": int(finite.sum()), "total_days": int(len(days)),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_saccade_rate_by_reward_distance(
    data, *, n_distance_bins=10, n_error_strata=5,
    min_cell_exposure_s=1.0, min_error_strata_fraction=0.80,
    min_day_fraction=0.60, n_bootstrap=2000, confidence=0.95,
    random_state=2026,
):
    """Describe saccade frequency over reward distance, controlling error.

    The raw rate is the number of observed saccade onsets divided by valid
    tracking exposure.  The adjusted rate is computed independently within
    each day by averaging distance-by-error cell rates with one common,
    exposure-derived tracking-error distribution.  Day-level curves are the
    inferential units for the bootstrap interval.
    """
    risk = _risk_table(data)
    required = {
        "day_id", "event", "exposure_s", DISTANCE_COLUMN, ERROR_COLUMN,
    }
    missing = sorted(required.difference(risk.columns))
    if missing:
        raise ValueError("Risk set is missing columns: " + ", ".join(missing))
    finite = (
        np.isfinite(risk["exposure_s"]) & (risk["exposure_s"] > 0)
        & np.isfinite(risk[DISTANCE_COLUMN])
        & np.isfinite(risk[ERROR_COLUMN])
        & np.isfinite(risk["event"])
    )
    risk = risk.loc[finite].copy().reset_index(drop=True)
    if risk.empty or risk["event"].sum() == 0:
        raise ValueError("The risk set has no usable exposure or saccade onsets")

    distance_edges = _quantile_edges(
        risk[DISTANCE_COLUMN], risk["exposure_s"], n_distance_bins,
        "reward distance",
    )
    error_edges = _quantile_edges(
        risk[ERROR_COLUMN], risk["exposure_s"], n_error_strata,
        "tracking error",
    )
    risk["distance_bin"] = pd.cut(
        risk[DISTANCE_COLUMN], distance_edges, labels=False, include_lowest=True
    ).astype(int)
    risk["error_stratum"] = pd.cut(
        risk[ERROR_COLUMN], error_edges, labels=False, include_lowest=True
    ).astype(int)

    distance_lookup = (
        risk.groupby("distance_bin", observed=True)
        .apply(lambda g: pd.Series({
            "distance_deg": np.average(
                g[DISTANCE_COLUMN], weights=g["exposure_s"]
            ),
            "distance_low_deg": distance_edges[int(g.name)],
            "distance_high_deg": distance_edges[int(g.name) + 1],
        }), include_groups=False)
        .reset_index()
    )
    error_exposure = risk.groupby("error_stratum", observed=True)[
        "exposure_s"
    ].sum()
    error_weights = (error_exposure / error_exposure.sum()).rename(
        "standardization_weight"
    ).reset_index()

    cells = (
        risk.groupby(["day_id", "distance_bin", "error_stratum"], observed=True)
        .agg(events=("event", "sum"), exposure_s=("exposure_s", "sum"),
             n_risk_rows=("event", "size"))
        .reset_index()
    )
    cells["rate_per_s"] = cells["events"] / cells["exposure_s"]
    pooled_cells = (
        cells.groupby(["distance_bin", "error_stratum"], observed=True)
        .agg(events=("events", "sum"), exposure_s=("exposure_s", "sum"),
             n_risk_rows=("n_risk_rows", "sum"),
             n_days=("day_id", "nunique"))
        .reset_index()
    )
    pooled_cells["rate_per_s"] = (
        pooled_cells["events"] / pooled_cells["exposure_s"]
    )

    raw_days = (
        cells.groupby(["day_id", "distance_bin"], observed=True)
        .agg(events=("events", "sum"), exposure_s=("exposure_s", "sum"))
        .reset_index()
    )
    raw_days["rate_per_s"] = raw_days["events"] / raw_days["exposure_s"]

    weights = error_weights.set_index("error_stratum")[
        "standardization_weight"
    ]
    required_strata = max(
        1, int(np.ceil(float(min_error_strata_fraction) * len(weights)))
    )
    adjusted_rows = []
    for (day_id, distance_bin), group in cells.groupby(
        ["day_id", "distance_bin"], observed=True, sort=False
    ):
        group = group.loc[group["exposure_s"] >= float(min_cell_exposure_s)].copy()
        group = group.loc[group["error_stratum"].isin(weights.index)]
        if group["error_stratum"].nunique() < required_strata:
            adjusted_rate = np.nan
        else:
            cell_weights = group["error_stratum"].map(weights).to_numpy(
                float, copy=True
            )
            cell_weights /= cell_weights.sum()
            adjusted_rate = float(np.average(group["rate_per_s"], weights=cell_weights))
        adjusted_rows.append({
            "day_id": day_id, "distance_bin": int(distance_bin),
            "rate_per_s": adjusted_rate,
            "n_error_strata": int(group["error_stratum"].nunique()),
        })
    adjusted_days = pd.DataFrame(adjusted_rows)

    bootstrap_options = dict(
        n_bootstrap=n_bootstrap, confidence=confidence,
        min_day_fraction=min_day_fraction,
    )
    raw_summary = _bootstrap_day_summary(
        raw_days, group_columns=["distance_bin"],
        random_state=random_state, **bootstrap_options,
    ).merge(distance_lookup, on="distance_bin", how="left")
    adjusted_summary = _bootstrap_day_summary(
        adjusted_days, group_columns=["distance_bin"],
        random_state=int(random_state) + 1, **bootstrap_options,
    ).merge(distance_lookup, on="distance_bin", how="left")
    strata_summary = _bootstrap_day_summary(
        cells, group_columns=["error_stratum", "distance_bin"],
        random_state=int(random_state) + 2, **bootstrap_options,
    ).merge(distance_lookup, on="distance_bin", how="left")

    return {
        "schema": "descriptive-saccade-timing-v1",
        "risk_set": risk, "cells_by_day": cells,
        "pooled_cells": pooled_cells,
        "raw_day_rates": raw_days,
        "adjusted_day_rates": adjusted_days,
        "strata_day_rates": cells,
        "raw_summary": raw_summary,
        "adjusted_summary": adjusted_summary,
        "strata_summary": strata_summary,
        "distance_lookup": distance_lookup,
        "error_weights": error_weights,
        "distance_edges": distance_edges,
        "error_edges": error_edges,
        "config": {
            "n_distance_bins": int(len(distance_edges) - 1),
            "n_error_strata": int(len(error_edges) - 1),
            "min_cell_exposure_s": float(min_cell_exposure_s),
            "min_error_strata_fraction": float(min_error_strata_fraction),
            "min_day_fraction": float(min_day_fraction),
            "n_bootstrap": int(n_bootstrap), "confidence": float(confidence),
            "random_state": int(random_state),
        },
    }


def _plot_rate_curve(axis, summary, day_rates, *, color, label, show_days=True):
    lookup = summary.set_index("distance_bin")["distance_deg"]
    if show_days:
        for _, group in day_rates.groupby("day_id", sort=False):
            x = group["distance_bin"].map(lookup)
            axis.plot(x, group["rate_per_s"], color="0.70", lw=0.8, alpha=0.45)
    selected = summary.loc[np.isfinite(summary["mean_rate_per_s"])].sort_values(
        "distance_deg"
    )
    axis.fill_between(
        selected["distance_deg"], selected["ci_lower"], selected["ci_upper"],
        color=color, alpha=0.20, linewidth=0,
    )
    axis.plot(
        selected["distance_deg"], selected["mean_rate_per_s"], "o-",
        color=color, lw=2.1, ms=4.5, label=label,
    )
    axis.set_xlabel("Tracked target ↔ reward distance (deg)")
    axis.set_ylabel("Saccade rate (s$^{-1}$)")
    axis.spines[["top", "right"]].set_visible(False)


def plot_saccade_rate_by_reward_distance(result, *, show_days=True):
    """Plot coverage, raw rates, and tracking-error-standardized rates."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    pooled = result["pooled_cells"]
    n_distance = result["config"]["n_distance_bins"]
    n_error = result["config"]["n_error_strata"]
    matrix = np.full((n_error, n_distance), np.nan)
    for row in pooled.itertuples(index=False):
        matrix[int(row.error_stratum), int(row.distance_bin)] = row.exposure_s / 60.0
    image = axes[0].imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
    figure.colorbar(image, ax=axes[0], label="Valid tracking exposure (min)")
    axes[0].set(
        xlabel="Tracked target ↔ reward distance bin",
        ylabel="Tracking-error stratum", title="Observed data coverage",
    )
    axes[0].set_xticks(range(n_distance), [str(x + 1) for x in range(n_distance)])
    error_edges = result["error_edges"]
    axes[0].set_yticks(
        range(n_error),
        [f"{error_edges[i]:.2f}–{error_edges[i+1]:.2f}" for i in range(n_error)],
    )
    axes[0].spines[["top", "right"]].set_visible(False)

    _plot_rate_curve(
        axes[1], result["raw_summary"], result["raw_day_rates"],
        color="#222222", label="Raw", show_days=show_days,
    )
    axes[1].set_title("Observed rate")
    _plot_rate_curve(
        axes[2], result["adjusted_summary"], result["adjusted_day_rates"],
        color="#7E2F8E", label="Error-standardized", show_days=show_days,
    )
    axes[2].set_title("Common tracking-error distribution")
    return figure, axes


def plot_saccade_rate_by_error_stratum(result):
    """Show the unmodelled rate-distance relation in each error stratum."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    summary = result["strata_summary"]
    strata = sorted(summary["error_stratum"].dropna().unique())
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(strata)))
    edges = result["error_edges"]
    for stratum, color in zip(strata, colors):
        group = summary.loc[
            summary["error_stratum"].eq(stratum)
            & np.isfinite(summary["mean_rate_per_s"])
        ].sort_values("distance_deg")
        label = f"{edges[int(stratum)]:.2f}–{edges[int(stratum)+1]:.2f}° error"
        axis.fill_between(
            group["distance_deg"], group["ci_lower"], group["ci_upper"],
            color=color, alpha=0.12, linewidth=0,
        )
        axis.plot(
            group["distance_deg"], group["mean_rate_per_s"], "o-",
            color=color, lw=1.8, ms=4, label=label,
        )
    axis.set(
        xlabel="Tracked target ↔ reward distance (deg)",
        ylabel="Saccade rate (s$^{-1}$)",
        title="Observed rates within tracking-error strata",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, title="Tracking error")
    return figure, axis


def descriptive_summary_table(result):
    """Return compact sample-size and rate diagnostics for display."""
    risk = result["risk_set"]
    return pd.DataFrame([{
        "days": int(risk["day_id"].nunique()),
        "blocks": int(risk[["day_id", "block"]].drop_duplicates().shape[0])
        if "block" in risk else np.nan,
        "trials": int(risk[["day_id", "block", "trial"]].drop_duplicates().shape[0])
        if {"block", "trial"}.issubset(risk) else np.nan,
        "saccade_onsets": int(risk["event"].sum()),
        "tracking_exposure_min": float(risk["exposure_s"].sum() / 60.0),
        "overall_rate_per_s": float(risk["event"].sum() / risk["exposure_s"].sum()),
    }])


def _match_risk_onsets_to_saccades(
    risk, events, *, match_tolerance_s=0.10, min_match_fraction=0.90,
):
    """Greedily match event-marked risk rows to detected saccade onsets."""
    keys = ["day_id", "block", "trial"]
    missing_risk = set([*keys, "time_s", "event"]).difference(risk.columns)
    missing_events = set([*keys, "start_time_s"]).difference(events.columns)
    if missing_risk or missing_events:
        raise ValueError(
            "Cannot match risk rows to saccades; missing risk columns "
            f"{sorted(missing_risk)} and event columns {sorted(missing_events)}"
        )
    onsets = risk.loc[risk["event"].eq(1)].copy()
    onsets["risk_index"] = onsets.index
    candidates = events.copy().reset_index().rename(columns={"index": "event_index"})
    if "start_state" in candidates:
        candidates = candidates.loc[candidates["start_state"].isin((1, 2))]
    candidate_groups = {
        key if isinstance(key, tuple) else (key,): group.sort_values("start_time_s")
        for key, group in candidates.groupby(keys, sort=False)
    }
    matches = []
    for key, group in onsets.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        available = candidate_groups.get(key)
        if available is None or available.empty:
            continue
        available = available.copy()
        used = np.zeros(len(available), bool)
        starts = available["start_time_s"].to_numpy(float)
        event_indices = available["event_index"].to_numpy(int)
        for row in group.sort_values("time_s").itertuples():
            difference = starts - float(row.time_s)
            eligible = (~used) & (np.abs(difference) <= float(match_tolerance_s))
            if not np.any(eligible):
                continue
            choices = np.flatnonzero(eligible)
            selected = choices[np.argmin(np.abs(difference[choices]))]
            used[selected] = True
            matches.append({
                "risk_index": int(row.risk_index),
                "event_index": int(event_indices[selected]),
                "onset_time_difference_s": float(difference[selected]),
            })
    matches = pd.DataFrame(matches)
    fraction = len(matches) / max(len(onsets), 1)
    if fraction < float(min_match_fraction):
        raise ValueError(
            f"Only {len(matches)}/{len(onsets)} risk-set onsets matched detected "
            f"saccades ({fraction:.1%}); increase match_tolerance_s only after "
            "checking the timing grids"
        )
    return matches, {
        "n_risk_onsets": int(len(onsets)),
        "n_matched_saccades": int(len(matches)),
        "match_fraction": float(fraction),
        "maximum_abs_time_difference_s": (
            float(matches["onset_time_difference_s"].abs().max())
            if len(matches) else np.nan
        ),
    }


def _reward_axis_bias(events):
    required = {
        "dx", "dy", "tracked_dx", "tracked_dy", "reward_dx", "reward_dy",
    }
    missing = sorted(required.difference(events.columns))
    if missing:
        raise ValueError("Saccade events are missing columns: " + ", ".join(missing))
    endpoint = events[["dx", "dy"]].to_numpy(float)
    tracked = events[["tracked_dx", "tracked_dy"]].to_numpy(float)
    reward = events[["reward_dx", "reward_dy"]].to_numpy(float)
    target_to_reward = reward - tracked
    distance = np.linalg.norm(target_to_reward, axis=1)
    direction = np.divide(
        target_to_reward, distance[:, None],
        out=np.full_like(target_to_reward, np.nan),
        where=distance[:, None] > 1e-12,
    )
    bias = np.sum((endpoint - tracked) * direction, axis=1)
    bias[~np.isfinite(distance) | (distance <= 1e-12)] = np.nan
    return bias


def _standardize_day_distance_metric(
    cells, *, value_column, eligible_column, error_weights,
    min_error_strata_fraction, bin_column="distance_bin",
):
    weights = error_weights.set_index("error_stratum")[
        "standardization_weight"
    ]
    required_strata = max(
        1, int(np.ceil(float(min_error_strata_fraction) * len(weights)))
    )
    rows = []
    for (day_id, bin_value), group in cells.groupby(
        ["day_id", bin_column], sort=False, observed=True
    ):
        selected = group.loc[
            group[eligible_column].astype(bool)
            & group["error_stratum"].isin(weights.index)
            & np.isfinite(group[value_column])
        ]
        if selected["error_stratum"].nunique() < required_strata:
            value = np.nan
        else:
            selected_weights = selected["error_stratum"].map(weights).to_numpy(
                float, copy=True
            )
            selected_weights /= selected_weights.sum()
            value = float(np.average(
                selected[value_column].to_numpy(float), weights=selected_weights
            ))
        rows.append({
            "day_id": day_id, bin_column: int(bin_value),
            value_column: value,
            "n_error_strata": int(selected["error_stratum"].nunique()),
        })
    return pd.DataFrame(rows)


def _metric_bootstrap_summary(
    day_table, *, value_column, mean_column, distance_lookup,
    n_bootstrap, confidence, random_state, min_day_fraction,
):
    temporary = day_table.rename(columns={value_column: "rate_per_s"})
    summary = _bootstrap_day_summary(
        temporary, group_columns=["distance_bin"],
        value_column="rate_per_s", n_bootstrap=n_bootstrap,
        confidence=confidence, random_state=random_state,
        min_day_fraction=min_day_fraction,
    ).rename(columns={"mean_rate_per_s": mean_column})
    return summary.merge(distance_lookup, on="distance_bin", how="left")


def _bootstrap_scalar_metrics(
    table, *, metrics, n_bootstrap, confidence, random_state,
):
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - float(confidence)) / 2.0
    rows = []
    for metric in metrics:
        values = table[metric].to_numpy(float)
        values = values[np.isfinite(values)]
        if not len(values):
            rows.append({
                "metric": metric, "mean": np.nan, "ci_lower": np.nan,
                "ci_upper": np.nan, "n_days": 0,
            })
            continue
        draws = np.asarray([
            np.mean(values[rng.integers(0, len(values), len(values))])
            for _ in range(int(n_bootstrap))
        ])
        lower, upper = np.quantile(draws, [alpha, 1 - alpha])
        rows.append({
            "metric": metric, "mean": float(np.mean(values)),
            "ci_lower": float(lower), "ci_upper": float(upper),
            "n_days": int(len(values)),
        })
    return pd.DataFrame(rows)


def summarize_timing_aware_reward_bias(
    prepared_range, timing_result, *, min_bias_events_per_cell=5,
    match_tolerance_s=0.10, min_match_fraction=0.90,
    n_bootstrap=None, confidence=None, random_state=None,
):
    """Combine observed onset frequency and reward-axis endpoint bias.

    Positive endpoint bias means that the saccade endpoint lies toward reward
    relative to the tracked target. The analysis returns bias per saccade and
    accumulated signed bias per second of valid tracking exposure.
    """
    if timing_result.get("schema") != "descriptive-saccade-timing-v1":
        raise ValueError("Expected a descriptive saccade-timing result")
    if not isinstance(prepared_range, dict) or "events" not in prepared_range:
        raise ValueError("prepared_range must contain detected saccade events")
    risk = timing_result["risk_set"].copy()
    events = prepared_range["events"].copy().reset_index(drop=True)
    matches, matching = _match_risk_onsets_to_saccades(
        risk, events, match_tolerance_s=match_tolerance_s,
        min_match_fraction=min_match_fraction,
    )
    matched_risk = risk.loc[matches["risk_index"]].reset_index(drop=True)
    matched_events = events.loc[matches["event_index"]].reset_index(drop=True)
    event_bias = matched_risk[[
        "day_id", "block", "trial", "time_s", "distance_bin",
        "error_stratum", DISTANCE_COLUMN, ERROR_COLUMN,
    ]].copy()
    event_bias["start_time_s"] = matched_events["start_time_s"].to_numpy(float)
    event_bias["end_time_s"] = matched_events["end_time_s"].to_numpy(float)
    event_bias["risk_index"] = matches["risk_index"].to_numpy(int)
    event_bias["event_index"] = matches["event_index"].to_numpy(int)
    event_bias["transition_type"] = matched_events["transition_type"].to_numpy()
    event_bias["observed_reward_axis_bias_deg"] = _reward_axis_bias(matched_events)
    endpoint = matched_events[["dx", "dy"]].to_numpy(float)
    tracked = matched_events[["tracked_dx", "tracked_dy"]].to_numpy(float)
    event_bias["postsaccadic_tracking_error_deg"] = np.linalg.norm(
        endpoint - tracked, axis=1
    )
    if "targetVisibility" in matched_events:
        event_bias["target_visibility"] = matched_events[
            "targetVisibility"
        ].to_numpy(float)
    event_bias["onset_time_difference_s"] = matches[
        "onset_time_difference_s"
    ].to_numpy(float)
    event_bias = event_bias.loc[
        np.isfinite(event_bias["observed_reward_axis_bias_deg"])
    ].copy()

    bias_cells = (
        event_bias.groupby(
            ["day_id", "distance_bin", "error_stratum"], observed=True
        )
        .agg(
            n_bias_events=("observed_reward_axis_bias_deg", "size"),
            bias_sum_deg=("observed_reward_axis_bias_deg", "sum"),
            mean_bias_per_saccade_deg=("observed_reward_axis_bias_deg", "mean"),
        )
        .reset_index()
    )
    cells = timing_result["cells_by_day"].merge(
        bias_cells, on=["day_id", "distance_bin", "error_stratum"], how="left"
    )
    cells["n_bias_events"] = cells["n_bias_events"].fillna(0).astype(int)
    cells["bias_sum_deg"] = cells["bias_sum_deg"].fillna(0.0)
    cells["bias_rate_deg_s"] = cells["bias_sum_deg"] / cells["exposure_s"]
    minimum_exposure = timing_result["config"]["min_cell_exposure_s"]
    cells["eligible_bias_per_saccade"] = (
        cells["n_bias_events"] >= int(min_bias_events_per_cell)
    )
    cells["eligible_bias_rate"] = cells["exposure_s"] >= minimum_exposure

    minimum_strata = timing_result["config"]["min_error_strata_fraction"]
    bias_per_saccade_days = _standardize_day_distance_metric(
        cells, value_column="mean_bias_per_saccade_deg",
        eligible_column="eligible_bias_per_saccade",
        error_weights=timing_result["error_weights"],
        min_error_strata_fraction=minimum_strata,
    )
    bias_rate_days = _standardize_day_distance_metric(
        cells, value_column="bias_rate_deg_s",
        eligible_column="eligible_bias_rate",
        error_weights=timing_result["error_weights"],
        min_error_strata_fraction=minimum_strata,
    )

    config = timing_result["config"]
    n_bootstrap = config["n_bootstrap"] if n_bootstrap is None else int(n_bootstrap)
    confidence = config["confidence"] if confidence is None else float(confidence)
    random_state = config["random_state"] if random_state is None else int(random_state)
    summary_options = dict(
        n_bootstrap=n_bootstrap, confidence=confidence,
        min_day_fraction=config["min_day_fraction"],
        distance_lookup=timing_result["distance_lookup"],
    )
    bias_per_saccade_summary = _metric_bootstrap_summary(
        bias_per_saccade_days,
        value_column="mean_bias_per_saccade_deg",
        mean_column="mean_bias_per_saccade_deg",
        random_state=random_state + 10, **summary_options,
    )
    bias_rate_summary = _metric_bootstrap_summary(
        bias_rate_days, value_column="bias_rate_deg_s",
        mean_column="mean_bias_rate_deg_s",
        random_state=random_state + 11, **summary_options,
    )

    selection_rows = []
    for day_id, group in cells.groupby("day_id", sort=False):
        selected = group.loc[
            group["eligible_bias_per_saccade"]
            & group["eligible_bias_rate"]
            & np.isfinite(group["mean_bias_per_saccade_deg"])
        ].copy()
        if selected.empty:
            continue
        exposure_weight = selected["exposure_s"].to_numpy(float, copy=True)
        exposure_weight /= exposure_weight.sum()
        rate = selected["n_bias_events"].to_numpy(float) / selected[
            "exposure_s"
        ].to_numpy(float)
        mean_bias = selected["mean_bias_per_saccade_deg"].to_numpy(float)
        denominator = np.sum(exposure_weight * rate)
        actual = (
            np.sum(exposure_weight * rate * mean_bias) / denominator
            if denominator > 0 else np.nan
        )
        selected["cell_exposure_weight"] = exposure_weight
        selected["cell_rate"] = rate
        error_rate = selected.groupby("error_stratum", observed=True).apply(
            lambda current: np.average(
                current["cell_rate"], weights=current["cell_exposure_weight"]
            ),
            include_groups=False,
        )
        no_distance_rate = selected["error_stratum"].map(error_rate).to_numpy(float)
        no_distance_denominator = np.sum(exposure_weight * no_distance_rate)
        no_distance_timing = (
            np.sum(exposure_weight * no_distance_rate * mean_bias)
            / no_distance_denominator
            if no_distance_denominator > 0 else np.nan
        )
        constant_timing = float(np.sum(exposure_weight * mean_bias))
        selection_rows.append({
            "day_id": day_id,
            "actual_event_weighted_bias_deg": float(actual),
            "no_distance_timing_bias_deg": float(no_distance_timing),
            "distance_timing_difference_deg": float(
                actual - no_distance_timing
            ),
            "constant_timing_bias_deg": constant_timing,
            "timing_selection_difference_deg": float(actual - constant_timing),
            "n_cells": int(len(selected)),
        })
    selection_by_day = pd.DataFrame(selection_rows)
    selection_summary = _bootstrap_scalar_metrics(
        selection_by_day,
        metrics=(
            "actual_event_weighted_bias_deg", "no_distance_timing_bias_deg",
            "distance_timing_difference_deg", "constant_timing_bias_deg",
            "timing_selection_difference_deg",
        ),
        n_bootstrap=n_bootstrap, confidence=confidence,
        random_state=random_state + 12,
    )

    return {
        "schema": "timing-aware-reward-bias-v1",
        "event_bias": event_bias, "cells_by_day": cells,
        "bias_per_saccade_days": bias_per_saccade_days,
        "bias_rate_days": bias_rate_days,
        "bias_per_saccade_summary": bias_per_saccade_summary,
        "bias_rate_summary": bias_rate_summary,
        "selection_by_day": selection_by_day,
        "selection_summary": selection_summary,
        "matching": matching,
        "timing_result": timing_result,
        "config": {
            "min_bias_events_per_cell": int(min_bias_events_per_cell),
            "match_tolerance_s": float(match_tolerance_s),
            "min_match_fraction": float(min_match_fraction),
            "n_bootstrap": int(n_bootstrap), "confidence": float(confidence),
            "random_state": int(random_state),
        },
    }


def _plot_metric_days(
    axis, day_table, summary, *, value_column, mean_column, color,
    ylabel, show_days=True,
):
    lookup = summary.set_index("distance_bin")["distance_deg"]
    if show_days:
        for _, group in day_table.groupby("day_id", sort=False):
            axis.plot(
                group["distance_bin"].map(lookup), group[value_column],
                color="0.72", lw=0.8, alpha=0.45,
            )
    selected = summary.loc[np.isfinite(summary[mean_column])].sort_values(
        "distance_deg"
    )
    axis.fill_between(
        selected["distance_deg"], selected["ci_lower"], selected["ci_upper"],
        color=color, alpha=0.20, linewidth=0,
    )
    axis.plot(
        selected["distance_deg"], selected[mean_column], "o-",
        color=color, lw=2.1, ms=4.5,
    )
    axis.axhline(0, color="0.25", lw=0.9, ls="--")
    axis.set(
        xlabel="Tracked target ↔ reward distance (deg)", ylabel=ylabel,
    )
    axis.spines[["top", "right"]].set_visible(False)


def plot_timing_aware_reward_bias(result, *, show_days=True):
    """Plot frequency, reward-axis bias per saccade, and bias per second."""
    import matplotlib.pyplot as plt

    timing = result["timing_result"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    _plot_rate_curve(
        axes[0], timing["adjusted_summary"], timing["adjusted_day_rates"],
        color="#7E2F8E", label="Error-standardized", show_days=show_days,
    )
    axes[0].set_title("Saccade frequency")
    _plot_metric_days(
        axes[1], result["bias_per_saccade_days"],
        result["bias_per_saccade_summary"],
        value_column="mean_bias_per_saccade_deg",
        mean_column="mean_bias_per_saccade_deg", color="#D55E00",
        ylabel="Reward-axis bias (deg/saccade)", show_days=show_days,
    )
    axes[1].set_title("Directional bias per saccade")
    _plot_metric_days(
        axes[2], result["bias_rate_days"], result["bias_rate_summary"],
        value_column="bias_rate_deg_s", mean_column="mean_bias_rate_deg_s",
        color="#00A651", ylabel="Reward-axis bias rate (deg/s)",
        show_days=show_days,
    )
    axes[2].set_title("Accumulated directional bias")
    return figure, axes


def plot_timing_selection_counterfactual(result):
    """Plot observed bias, constant-timing counterfactual, and difference."""
    import matplotlib.pyplot as plt

    labels = {
        "actual_event_weighted_bias_deg": "Observed timing",
        "no_distance_timing_bias_deg": "No distance-dependent timing",
        "distance_timing_difference_deg": "Distance-timing difference",
    }
    colors = ("#0072B2", "#999999", "#CC79A7")
    table = result["selection_summary"].set_index("metric").loc[list(labels)]
    values = table["mean"].to_numpy(float)
    errors = np.vstack([
        values - table["ci_lower"].to_numpy(float),
        table["ci_upper"].to_numpy(float) - values,
    ])
    figure, axis = plt.subplots(figsize=(6.6, 4.5), constrained_layout=True)
    axis.bar(range(len(values)), values, color=colors, alpha=0.88)
    axis.errorbar(
        range(len(values)), values, yerr=errors, fmt="none",
        ecolor="black", capsize=4, lw=1.2,
    )
    axis.axhline(0, color="black", lw=0.9)
    axis.set_xticks(range(len(values)), list(labels.values()), rotation=15)
    axis.set_ylabel("Reward-axis bias (deg/saccade)")
    axis.set_title("Contribution of event timing to observed bias")
    axis.spines[["top", "right"]].set_visible(False)
    return figure, axis


def _kaplan_meier_curve(duration, event, horizon=None):
    duration = np.asarray(duration, float)
    event = np.asarray(event, int)
    finite = np.isfinite(duration) & (duration > 0) & np.isin(event, (0, 1))
    duration, event = duration[finite], event[finite]
    if not len(duration):
        return pd.DataFrame(columns=["time_s", "survival"])
    stop = float(np.max(duration) if horizon is None else horizon)
    times = np.sort(np.unique(duration[(event == 1) & (duration <= stop)]))
    rows = [{"time_s": 0.0, "survival": 1.0}]
    survival = 1.0
    for time in times:
        at_risk = int(np.sum(duration >= time))
        failures = int(np.sum((duration == time) & (event == 1)))
        if at_risk:
            survival *= 1.0 - failures / at_risk
        rows.append({"time_s": float(time), "survival": float(survival)})
    if rows[-1]["time_s"] < stop:
        rows.append({"time_s": stop, "survival": float(survival)})
    return pd.DataFrame(rows)


def _restricted_mean_survival_time(duration, event, horizon):
    curve = _kaplan_meier_curve(duration, event, horizon=horizon)
    if curve.empty:
        return np.nan
    time = curve["time_s"].to_numpy(float)
    survival = curve["survival"].to_numpy(float)
    return float(np.sum(np.diff(time) * survival[:-1]))


def _post_saccade_episode_table(
    timing_bias_result, *, transition_types=("maintain",),
    max_post_saccade_gap_s=0.15,
):
    timing = timing_bias_result["timing_result"]
    risk = timing["risk_set"].copy()
    risk["risk_index"] = risk.index.to_numpy(int)
    risk["grid_stop_time_s"] = risk["time_s"] + risk["exposure_s"]
    risk["event_risk_index"] = risk["risk_index"].where(risk["event"].eq(1))
    episodes = (
        risk.groupby("episode_id", observed=True)
        .agg(
            day_id=("day_id", "first"), block=("block", "first"),
            trial=("trial", "first"), episode_start_time_s=("time_s", "min"),
            grid_stop_time_s=("grid_stop_time_s", "max"),
            risk_exposure_s=("exposure_s", "sum"),
            next_saccade_event=("event", "max"),
            next_event_risk_index=("event_risk_index", "max"),
            n_risk_rows=("event", "size"),
        )
        .reset_index()
    )
    event_bias = timing_bias_result["event_bias"].copy()
    required_event_columns = {
        "risk_index", "start_time_s", "end_time_s", ERROR_COLUMN,
        "postsaccadic_tracking_error_deg", "observed_reward_axis_bias_deg",
    }
    missing_event_columns = sorted(
        required_event_columns.difference(event_bias.columns)
    )
    if missing_event_columns:
        raise ValueError(
            "timing_bias_result predates the post-saccade dwell analysis. "
            "After reloading sacc_timing, rerun only the cell that creates "
            "timing_bias_results, then rerun this cell. Missing event fields: "
            + ", ".join(missing_event_columns)
        )
    next_start = event_bias.set_index("risk_index")["start_time_s"]
    episodes["next_saccade_start_time_s"] = episodes[
        "next_event_risk_index"
    ].map(next_start)
    episodes["episode_stop_time_s"] = np.where(
        episodes["next_saccade_event"].eq(1),
        episodes["next_saccade_start_time_s"],
        episodes["grid_stop_time_s"],
    )
    episodes = episodes.loc[
        episodes["next_saccade_event"].eq(0)
        | np.isfinite(episodes["next_saccade_start_time_s"])
    ].copy()

    allowed = {str(value) for value in transition_types}
    prior = event_bias.loc[event_bias["transition_type"].isin(allowed)].copy()
    episode_groups = {
        key if isinstance(key, tuple) else (key,): group.sort_values(
            "episode_start_time_s"
        )
        for key, group in episodes.groupby(
            ["day_id", "block", "trial"], sort=False
        )
    }
    rows = []
    for key, group in prior.groupby(["day_id", "block", "trial"], sort=False):
        key = key if isinstance(key, tuple) else (key,)
        available = episode_groups.get(key)
        if available is None or available.empty:
            continue
        available = available.copy()
        used = np.zeros(len(available), bool)
        starts = available["episode_start_time_s"].to_numpy(float)
        for previous in group.sort_values("end_time_s").itertuples():
            gap = starts - float(previous.end_time_s)
            eligible = (
                (~used) & (gap >= -1e-6)
                & (gap <= float(max_post_saccade_gap_s))
            )
            if not np.any(eligible):
                continue
            choices = np.flatnonzero(eligible)
            selected_index = choices[np.argmin(gap[choices])]
            used[selected_index] = True
            episode = available.iloc[selected_index]
            stop = float(episode["episode_stop_time_s"])
            duration = stop - float(previous.end_time_s)
            if not np.isfinite(duration) or duration <= 0:
                continue
            output_row = {
                "day_id": previous.day_id, "block": int(previous.block),
                "trial": int(previous.trial), "episode_id": episode["episode_id"],
                "prior_transition_type": previous.transition_type,
                "prior_reward_axis_bias_deg": float(
                    previous.observed_reward_axis_bias_deg
                ),
                "presaccadic_tracking_error_deg": float(
                    getattr(previous, ERROR_COLUMN)
                ),
                "postsaccadic_tracking_error_deg": float(
                    previous.postsaccadic_tracking_error_deg
                ),
                "target_reward_distance_deg": float(
                    getattr(previous, DISTANCE_COLUMN)
                ),
                "post_saccade_gap_s": float(gap[selected_index]),
                "duration_to_next_saccade_or_censor_s": duration,
                "next_saccade_event": int(episode["next_saccade_event"]),
                "risk_exposure_s": float(episode["risk_exposure_s"]),
                "n_risk_rows": int(episode["n_risk_rows"]),
            }
            if hasattr(previous, "target_visibility"):
                output_row["target_visibility"] = float(
                    previous.target_visibility
                )
            rows.append(output_row)
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError(
            "No requested saccades could be linked to an immediate post-saccade "
            "tracking interval"
        )
    return result


def summarize_post_saccade_dwell(
    timing_bias_result, *, transition_types=("maintain",), n_bias_bins=5,
    n_error_strata=5, error_adjustment="presaccadic",
    restricted_mean_horizon_s=1.0,
    min_episodes_per_cell=10, min_cell_exposure_s=1.0,
    min_error_strata_fraction=0.80, min_day_fraction=0.60,
    max_post_saccade_gap_s=0.15, n_bootstrap=2000,
    confidence=0.95, random_state=2026,
):
    """Relate reward-axis bias to the immediately following saccade time."""
    episodes = _post_saccade_episode_table(
        timing_bias_result, transition_types=transition_types,
        max_post_saccade_gap_s=max_post_saccade_gap_s,
    )
    horizon = float(restricted_mean_horizon_s)
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("restricted_mean_horizon_s must be positive")
    error_adjustment = str(error_adjustment).strip().lower()
    error_columns = {
        "presaccadic": "presaccadic_tracking_error_deg",
        "postsaccadic": "postsaccadic_tracking_error_deg",
    }
    if error_adjustment not in error_columns:
        raise ValueError(
            "error_adjustment must be 'presaccadic' or 'postsaccadic'"
        )
    error_column = error_columns[error_adjustment]
    bias_edges = _quantile_edges(
        episodes["prior_reward_axis_bias_deg"], np.ones(len(episodes)),
        n_bias_bins, "prior reward-axis bias",
    )
    error_edges = _quantile_edges(
        episodes[error_column], np.ones(len(episodes)),
        n_error_strata, f"{error_adjustment} tracking error",
    )
    episodes["bias_bin"] = pd.cut(
        episodes["prior_reward_axis_bias_deg"], bias_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    episodes["error_stratum"] = pd.cut(
        episodes[error_column], error_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    bias_lookup = (
        episodes.groupby("bias_bin", observed=True)
        .agg(
            bias_deg=("prior_reward_axis_bias_deg", "mean"),
            bias_low_deg=("prior_reward_axis_bias_deg", "min"),
            bias_high_deg=("prior_reward_axis_bias_deg", "max"),
        )
        .reset_index()
    )
    error_counts = episodes.groupby("error_stratum", observed=True).size()
    error_weights = (error_counts / error_counts.sum()).rename(
        "standardization_weight"
    ).reset_index()

    cell_rows = []
    for (day_id, bias_bin, error_stratum), group in episodes.groupby(
        ["day_id", "bias_bin", "error_stratum"], observed=True
    ):
        cell_rows.append({
            "day_id": day_id, "bias_bin": int(bias_bin),
            "error_stratum": int(error_stratum),
            "n_episodes": int(len(group)),
            "next_saccades": int(group["next_saccade_event"].sum()),
            "risk_exposure_s": float(group["risk_exposure_s"].sum()),
            "next_saccade_rate_per_s": float(
                group["next_saccade_event"].sum()
                / group["risk_exposure_s"].sum()
            ),
            "restricted_mean_dwell_s": _restricted_mean_survival_time(
                group["duration_to_next_saccade_or_censor_s"],
                group["next_saccade_event"], horizon,
            ),
            "maximum_followup_s": float(
                group["duration_to_next_saccade_or_censor_s"].max()
            ),
        })
    cells = pd.DataFrame(cell_rows)
    cells["eligible_rate"] = (
        (cells["n_episodes"] >= int(min_episodes_per_cell))
        & (cells["risk_exposure_s"] >= float(min_cell_exposure_s))
    )
    cells["eligible_rmst"] = (
        (cells["n_episodes"] >= int(min_episodes_per_cell))
        & (cells["maximum_followup_s"] >= horizon)
    )
    rate_days = _standardize_day_distance_metric(
        cells, value_column="next_saccade_rate_per_s",
        eligible_column="eligible_rate", error_weights=error_weights,
        min_error_strata_fraction=min_error_strata_fraction,
        bin_column="bias_bin",
    )
    rmst_days = _standardize_day_distance_metric(
        cells, value_column="restricted_mean_dwell_s",
        eligible_column="eligible_rmst", error_weights=error_weights,
        min_error_strata_fraction=min_error_strata_fraction,
        bin_column="bias_bin",
    )

    def summarize(days, value_column, mean_column, seed):
        temporary = days.rename(columns={value_column: "rate_per_s"})
        result = _bootstrap_day_summary(
            temporary, group_columns=["bias_bin"], value_column="rate_per_s",
            n_bootstrap=n_bootstrap, confidence=confidence,
            random_state=seed, min_day_fraction=min_day_fraction,
        ).rename(columns={"mean_rate_per_s": mean_column})
        return result.merge(bias_lookup, on="bias_bin", how="left")

    rate_summary = summarize(
        rate_days, "next_saccade_rate_per_s", "mean_next_saccade_rate_per_s",
        int(random_state),
    )
    rmst_summary = summarize(
        rmst_days, "restricted_mean_dwell_s", "mean_restricted_dwell_s",
        int(random_state) + 1,
    )
    survival_curves = []
    for bias_bin, group in episodes.groupby("bias_bin", observed=True):
        curve = _kaplan_meier_curve(
            group["duration_to_next_saccade_or_censor_s"],
            group["next_saccade_event"], horizon=horizon,
        )
        curve["bias_bin"] = int(bias_bin)
        survival_curves.append(curve)
    return {
        "schema": "post-saccade-dwell-v1", "episodes": episodes,
        "cells_by_day": cells, "rate_days": rate_days,
        "rmst_days": rmst_days, "rate_summary": rate_summary,
        "rmst_summary": rmst_summary,
        "survival_curves": pd.concat(survival_curves, ignore_index=True),
        "bias_lookup": bias_lookup, "bias_edges": bias_edges,
        "error_edges": error_edges, "error_weights": error_weights,
        "config": {
            "transition_types": tuple(transition_types),
            "error_adjustment": error_adjustment,
            "error_column": error_column,
            "n_bias_bins": int(len(bias_edges) - 1),
            "n_error_strata": int(len(error_edges) - 1),
            "restricted_mean_horizon_s": horizon,
            "min_episodes_per_cell": int(min_episodes_per_cell),
            "min_cell_exposure_s": float(min_cell_exposure_s),
            "min_error_strata_fraction": float(min_error_strata_fraction),
            "min_day_fraction": float(min_day_fraction),
            "max_post_saccade_gap_s": float(max_post_saccade_gap_s),
            "n_bootstrap": int(n_bootstrap), "confidence": float(confidence),
            "random_state": int(random_state),
        },
    }


def plot_post_saccade_dwell(result, *, show_days=True):
    """Plot raw survival and error-standardized subsequent timing."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    adjustment_label = result["config"]["error_adjustment"].capitalize()
    curves = result["survival_curves"]
    lookup = result["bias_lookup"].set_index("bias_bin")["bias_deg"]
    bins = sorted(curves["bias_bin"].unique())
    colors = plt.cm.coolwarm(np.linspace(0.08, 0.92, len(bins)))
    for bias_bin, color in zip(bins, colors):
        group = curves.loc[curves["bias_bin"].eq(bias_bin)]
        axes[0].step(
            group["time_s"], group["survival"], where="post", color=color,
            lw=2, label=f"{lookup.loc[bias_bin]:.2f}°",
        )
    axes[0].set(
        xlabel="Time after preceding saccade (s)",
        ylabel="P(no subsequent saccade)", title="Observed dwell survival",
        xlim=(0, result["config"]["restricted_mean_horizon_s"]), ylim=(0, 1),
    )
    axes[0].legend(frameon=False, title="Prior bias bin mean")
    axes[0].spines[["top", "right"]].set_visible(False)

    def plot_adjusted(axis, day_table, summary, value_column, mean_column,
                      color, ylabel, title):
        bias_map = summary.set_index("bias_bin")["bias_deg"]
        if show_days:
            for _, group in day_table.groupby("day_id", sort=False):
                axis.plot(
                    group["bias_bin"].map(bias_map), group[value_column],
                    color="0.72", lw=0.8, alpha=0.45,
                )
        selected = summary.loc[np.isfinite(summary[mean_column])].sort_values(
            "bias_deg"
        )
        axis.fill_between(
            selected["bias_deg"], selected["ci_lower"], selected["ci_upper"],
            color=color, alpha=0.20, linewidth=0,
        )
        axis.plot(
            selected["bias_deg"], selected[mean_column], "o-",
            color=color, lw=2.1, ms=4.5,
        )
        axis.axvline(0, color="0.25", lw=0.9, ls="--")
        axis.set(
            xlabel="Preceding reward-axis bias (deg)", ylabel=ylabel,
            title=title,
        )
        axis.spines[["top", "right"]].set_visible(False)

    plot_adjusted(
        axes[1], result["rate_days"], result["rate_summary"],
        "next_saccade_rate_per_s", "mean_next_saccade_rate_per_s",
        "#7E2F8E", "Subsequent saccade rate (s$^{-1}$)",
        f"{adjustment_label}-error standardized rate",
    )
    plot_adjusted(
        axes[2], result["rmst_days"], result["rmst_summary"],
        "restricted_mean_dwell_s", "mean_restricted_dwell_s", "#00A651",
        "Restricted mean dwell time (s)",
        f"{adjustment_label}-error standardized dwell through "
        f"{result['config']['restricted_mean_horizon_s']:g} s",
    )
    return figure, axes


def summarize_post_saccade_dwell_by_reward_distance(
    post_saccade_dwell_result, *, n_distance_bins=5,
    distance_bin_edges=None, n_error_strata=5,
    error_adjustment="presaccadic", restricted_mean_horizon_s=None,
    min_episodes_per_cell=10, min_cell_exposure_s=1.0,
    min_error_strata_fraction=0.80, min_day_fraction=0.60,
    n_bootstrap=2000, confidence=0.95, random_state=2026,
):
    """Summarize subsequent timing by preceding target-reward distance."""
    if post_saccade_dwell_result.get("schema") != "post-saccade-dwell-v1":
        raise ValueError("Expected a post-saccade dwell result")
    episodes = post_saccade_dwell_result["episodes"].copy()
    required = {
        "day_id", "target_reward_distance_deg",
        "presaccadic_tracking_error_deg", "postsaccadic_tracking_error_deg",
        "duration_to_next_saccade_or_censor_s", "next_saccade_event",
        "risk_exposure_s",
    }
    missing = sorted(required.difference(episodes.columns))
    if missing:
        raise ValueError("Dwell episodes are missing columns: " + ", ".join(missing))
    error_adjustment = str(error_adjustment).strip().lower()
    error_columns = {
        "presaccadic": "presaccadic_tracking_error_deg",
        "postsaccadic": "postsaccadic_tracking_error_deg",
    }
    if error_adjustment not in error_columns:
        raise ValueError(
            "error_adjustment must be 'presaccadic' or 'postsaccadic'"
        )
    error_column = error_columns[error_adjustment]
    if restricted_mean_horizon_s is None:
        restricted_mean_horizon_s = post_saccade_dwell_result[
            "config"
        ]["restricted_mean_horizon_s"]
    horizon = float(restricted_mean_horizon_s)
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("restricted_mean_horizon_s must be positive")

    finite = np.isfinite(episodes[[
        "target_reward_distance_deg", error_column,
        "duration_to_next_saccade_or_censor_s", "risk_exposure_s",
    ]]).all(axis=1)
    episodes = episodes.loc[
        finite & episodes["duration_to_next_saccade_or_censor_s"].gt(0)
    ].copy()
    if episodes.empty:
        raise ValueError("No finite positive-duration dwell episodes are available")
    if distance_bin_edges is None:
        distance_edges = _quantile_edges(
            episodes["target_reward_distance_deg"], np.ones(len(episodes)),
            n_distance_bins, "target-reward distance",
        )
        distance_binning = "quantile"
    else:
        distance_edges = np.asarray(distance_bin_edges, float)
        if (
            distance_edges.ndim != 1 or len(distance_edges) < 3
            or np.any(np.isnan(distance_edges))
            or np.any(np.diff(distance_edges) <= 0)
        ):
            raise ValueError(
                "distance_bin_edges must be a strictly increasing sequence "
                "of at least three boundaries"
            )
        observed_min = float(episodes["target_reward_distance_deg"].min())
        observed_max = float(episodes["target_reward_distance_deg"].max())
        if distance_edges[0] > observed_min or distance_edges[-1] <= observed_max:
            raise ValueError(
                "distance_bin_edges must cover the observed distance range "
                f"[{observed_min:.3g}, {observed_max:.3g}] deg; use -np.inf "
                "and np.inf as outer boundaries if desired"
            )
        distance_binning = "manual"
    error_edges = _quantile_edges(
        episodes[error_column], np.ones(len(episodes)),
        n_error_strata, f"{error_adjustment} tracking error",
    )
    episodes["distance_bin"] = pd.cut(
        episodes["target_reward_distance_deg"], distance_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    episodes["error_stratum"] = pd.cut(
        episodes[error_column], error_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    distance_lookup = (
        episodes.groupby("distance_bin", observed=True)
        .agg(
            distance_deg=("target_reward_distance_deg", "mean"),
            distance_low_deg=("target_reward_distance_deg", "min"),
            distance_high_deg=("target_reward_distance_deg", "max"),
            n_episodes=("target_reward_distance_deg", "size"),
            available_days=("day_id", "nunique"),
        )
        .reset_index()
    )
    error_counts = episodes.groupby("error_stratum", observed=True).size()
    error_weights = (error_counts / error_counts.sum()).rename(
        "standardization_weight"
    ).reset_index()

    cell_rows = []
    for (day_id, distance_bin, error_stratum), group in episodes.groupby(
        ["day_id", "distance_bin", "error_stratum"], observed=True
    ):
        exposure = float(group["risk_exposure_s"].sum())
        cell_rows.append({
            "day_id": day_id, "distance_bin": int(distance_bin),
            "error_stratum": int(error_stratum),
            "n_episodes": int(len(group)),
            "next_saccades": int(group["next_saccade_event"].sum()),
            "risk_exposure_s": exposure,
            "next_saccade_rate_per_s": float(
                group["next_saccade_event"].sum() / exposure
            ) if exposure > 0 else np.nan,
            "restricted_mean_dwell_s": _restricted_mean_survival_time(
                group["duration_to_next_saccade_or_censor_s"],
                group["next_saccade_event"], horizon,
            ),
            "maximum_followup_s": float(
                group["duration_to_next_saccade_or_censor_s"].max()
            ),
        })
    cells = pd.DataFrame(cell_rows)
    cells["eligible_rate"] = (
        (cells["n_episodes"] >= int(min_episodes_per_cell))
        & (cells["risk_exposure_s"] >= float(min_cell_exposure_s))
    )
    cells["eligible_rmst"] = (
        (cells["n_episodes"] >= int(min_episodes_per_cell))
        & (cells["maximum_followup_s"] >= horizon)
    )
    rate_days = _standardize_day_distance_metric(
        cells, value_column="next_saccade_rate_per_s",
        eligible_column="eligible_rate", error_weights=error_weights,
        min_error_strata_fraction=min_error_strata_fraction,
        bin_column="distance_bin",
    )
    rmst_days = _standardize_day_distance_metric(
        cells, value_column="restricted_mean_dwell_s",
        eligible_column="eligible_rmst", error_weights=error_weights,
        min_error_strata_fraction=min_error_strata_fraction,
        bin_column="distance_bin",
    )

    def summarize(days, value_column, mean_column, seed):
        temporary = days.rename(columns={value_column: "rate_per_s"})
        output = _bootstrap_day_summary(
            temporary, group_columns=["distance_bin"],
            value_column="rate_per_s", n_bootstrap=n_bootstrap,
            confidence=confidence, random_state=seed,
            min_day_fraction=min_day_fraction,
        ).rename(columns={"mean_rate_per_s": mean_column})
        return output.merge(distance_lookup, on="distance_bin", how="left")

    rate_summary = summarize(
        rate_days, "next_saccade_rate_per_s",
        "mean_next_saccade_rate_per_s", int(random_state),
    )
    rmst_summary = summarize(
        rmst_days, "restricted_mean_dwell_s",
        "mean_restricted_dwell_s", int(random_state) + 1,
    )
    survival_curves = []
    for distance_bin, group in episodes.groupby("distance_bin", observed=True):
        curve = _kaplan_meier_curve(
            group["duration_to_next_saccade_or_censor_s"],
            group["next_saccade_event"], horizon=horizon,
        )
        curve["distance_bin"] = int(distance_bin)
        survival_curves.append(curve)
    return {
        "schema": "post-saccade-dwell-by-reward-distance-v1",
        "episodes": episodes, "cells_by_day": cells,
        "rate_days": rate_days, "rmst_days": rmst_days,
        "rate_summary": rate_summary, "rmst_summary": rmst_summary,
        "survival_curves": pd.concat(survival_curves, ignore_index=True),
        "distance_lookup": distance_lookup, "distance_edges": distance_edges,
        "error_edges": error_edges, "error_weights": error_weights,
        "config": {
            "error_adjustment": error_adjustment,
            "error_column": error_column,
            "n_distance_bins": int(len(distance_edges) - 1),
            "distance_binning": distance_binning,
            "distance_bin_edges": tuple(distance_edges),
            "n_error_strata": int(len(error_edges) - 1),
            "restricted_mean_horizon_s": horizon,
            "min_episodes_per_cell": int(min_episodes_per_cell),
            "min_cell_exposure_s": float(min_cell_exposure_s),
            "min_error_strata_fraction": float(min_error_strata_fraction),
            "min_day_fraction": float(min_day_fraction),
            "n_bootstrap": int(n_bootstrap), "confidence": float(confidence),
            "random_state": int(random_state),
        },
    }


def plot_post_saccade_dwell_by_reward_distance(result, *, show_days=True):
    """Plot subsequent timing against preceding target-reward distance."""
    import matplotlib.pyplot as plt

    if result.get("schema") != "post-saccade-dwell-by-reward-distance-v1":
        raise ValueError("Expected a post-saccade dwell-by-distance result")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    adjustment_label = result["config"]["error_adjustment"].capitalize()
    curves = result["survival_curves"]
    lookup = result["distance_lookup"].set_index("distance_bin")["distance_deg"]
    bins = sorted(curves["distance_bin"].unique())
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(bins)))
    for distance_bin, color in zip(bins, colors):
        group = curves.loc[curves["distance_bin"].eq(distance_bin)]
        axes[0].step(
            group["time_s"], group["survival"], where="post", color=color,
            lw=2, label=f"{lookup.loc[distance_bin]:.2f}°",
        )
    axes[0].set(
        xlabel="Time after preceding saccade (s)",
        ylabel="P(no subsequent saccade)",
        title="Observed dwell survival",
        xlim=(0, result["config"]["restricted_mean_horizon_s"]), ylim=(0, 1),
    )
    axes[0].legend(frameon=False, title="Target–reward distance")

    def plot_adjusted(axis, day_table, summary, value_column, mean_column,
                      color, ylabel, title):
        distance_map = summary.set_index("distance_bin")["distance_deg"]
        if show_days:
            for _, group in day_table.groupby("day_id", sort=False):
                axis.plot(
                    group["distance_bin"].map(distance_map),
                    group[value_column], color="0.72", lw=0.8, alpha=0.45,
                )
        selected = summary.loc[np.isfinite(summary[mean_column])].sort_values(
            "distance_deg"
        )
        axis.fill_between(
            selected["distance_deg"], selected["ci_lower"],
            selected["ci_upper"], color=color, alpha=0.20, linewidth=0,
        )
        axis.plot(
            selected["distance_deg"], selected[mean_column], "o-",
            color=color, lw=2.1, ms=4.5,
        )
        axis.set(
            xlabel="Tracked target–reward distance (deg)", ylabel=ylabel,
            title=title,
        )

    plot_adjusted(
        axes[1], result["rate_days"], result["rate_summary"],
        "next_saccade_rate_per_s", "mean_next_saccade_rate_per_s",
        "#7E2F8E", "Subsequent saccade rate (s$^{-1}$)",
        f"{adjustment_label}-error standardized rate",
    )
    plot_adjusted(
        axes[2], result["rmst_days"], result["rmst_summary"],
        "restricted_mean_dwell_s", "mean_restricted_dwell_s", "#00A651",
        "Restricted mean dwell time (s)",
        f"{adjustment_label}-error standardized dwell through "
        f"{result['config']['restricted_mean_horizon_s']:g} s",
    )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    return figure, axes


def summarize_dwell_weighted_reward_bias(
    post_saccade_dwell_result, *, n_distance_strata=5, n_error_strata=5,
    control_for_error=True, control_for_coherence=False,
    shuffle_grouping="day_block", maximum_dwell_s=None,
    n_bootstrap=2000, confidence=0.95, random_state=2026,
):
    """Decompose endpoint-held reward bias into spatial and timing terms.

    The observed estimand is ``sum(bias * dwell) / sum(dwell)``.  Its
    counterfactual is the exact expectation over all permutations of dwell
    durations within configurable grouping, reward-distance, tracking-error,
    and/or coherence strata. Thus the counterfactual keeps the marginal
    endpoint and dwell distributions but removes their within-stratum pairing.
    """
    if post_saccade_dwell_result.get("schema") != "post-saccade-dwell-v1":
        raise ValueError("Expected a post-saccade dwell result")
    episodes = post_saccade_dwell_result["episodes"].copy()
    required = {
        "day_id", "block", "prior_reward_axis_bias_deg",
        "target_reward_distance_deg",
        "duration_to_next_saccade_or_censor_s",
    }
    if control_for_error:
        required.add("presaccadic_tracking_error_deg")
    if control_for_coherence:
        required.add("target_visibility")
    missing = sorted(required.difference(episodes.columns))
    if missing:
        raise ValueError("Dwell episodes are missing columns: " + ", ".join(missing))

    columns = [
        "prior_reward_axis_bias_deg", "target_reward_distance_deg",
        "duration_to_next_saccade_or_censor_s",
    ]
    if control_for_error:
        columns.append("presaccadic_tracking_error_deg")
    if control_for_coherence:
        columns.append("target_visibility")
    finite = np.isfinite(episodes[columns]).all(axis=1)
    episodes = episodes.loc[
        finite & episodes["duration_to_next_saccade_or_censor_s"].gt(0)
    ].copy()
    if episodes.empty:
        raise ValueError("No finite positive-duration dwell episodes are available")
    episodes["dwell_weight_s"] = episodes[
        "duration_to_next_saccade_or_censor_s"
    ].astype(float)
    if maximum_dwell_s is not None:
        maximum_dwell_s = float(maximum_dwell_s)
        if not np.isfinite(maximum_dwell_s) or maximum_dwell_s <= 0:
            raise ValueError("maximum_dwell_s must be positive or None")
        episodes["dwell_weight_s"] = episodes["dwell_weight_s"].clip(
            upper=maximum_dwell_s
        )

    distance_edges = _quantile_edges(
        episodes["target_reward_distance_deg"], np.ones(len(episodes)),
        n_distance_strata, "target-reward distance",
    )
    episodes["distance_stratum"] = pd.cut(
        episodes["target_reward_distance_deg"], distance_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    error_edges = None
    if control_for_error:
        error_edges = _quantile_edges(
            episodes["presaccadic_tracking_error_deg"],
            np.ones(len(episodes)), n_error_strata,
            "presaccadic tracking error",
        )
        episodes["error_stratum"] = pd.cut(
            episodes["presaccadic_tracking_error_deg"], error_edges,
            labels=False, include_lowest=True,
        ).astype(int)

    shuffle_grouping = str(shuffle_grouping).strip().lower().replace("-", "_")
    grouping_columns = {
        "pooled": [], "day": ["day_id"],
        "day_block": ["day_id", "block"],
    }
    if shuffle_grouping not in grouping_columns:
        raise ValueError(
            "shuffle_grouping must be 'pooled', 'day', or 'day_block'"
        )
    shuffle_columns = [*grouping_columns[shuffle_grouping], "distance_stratum"]
    if control_for_error:
        shuffle_columns.append("error_stratum")
    if control_for_coherence:
        # Coherence has a small set of task-defined levels, retained exactly.
        shuffle_columns.append("target_visibility")
    group_size = episodes.groupby(
        shuffle_columns, observed=True
    )["dwell_weight_s"].transform("size")
    group_mean_dwell = episodes.groupby(
        shuffle_columns, observed=True
    )["dwell_weight_s"].transform("mean")
    episodes["shuffle_group_size"] = group_size.astype(int)
    episodes["counterfactual_dwell_weight_s"] = group_mean_dwell

    rows = []
    for day_id, day in episodes.groupby("day_id", sort=False):
        bias = day["prior_reward_axis_bias_deg"].to_numpy(float)
        dwell = day["dwell_weight_s"].to_numpy(float)
        counterfactual_dwell = day[
            "counterfactual_dwell_weight_s"
        ].to_numpy(float)
        denominator = float(dwell.sum())
        observed = float(np.dot(bias, dwell) / denominator)
        counterfactual_denominator = float(counterfactual_dwell.sum())
        spatial_only = float(
            np.dot(bias, counterfactual_dwell) / counterfactual_denominator
        )
        rows.append({
            "day_id": day_id,
            "observed_time_weighted_bias_deg": observed,
            "spatial_only_bias_deg": spatial_only,
            "timing_contribution_deg": observed - spatial_only,
            "unweighted_endpoint_bias_deg": float(np.mean(bias)),
            "n_episodes": int(len(day)),
            "eligible_dwell_s": denominator,
            "shuffle_eligible_fraction": float(
                np.average(day["shuffle_group_size"].gt(1), weights=dwell)
            ),
        })
    day_estimates = pd.DataFrame(rows)
    metrics = [
        "observed_time_weighted_bias_deg", "spatial_only_bias_deg",
        "timing_contribution_deg", "unweighted_endpoint_bias_deg",
    ]
    summary = _bootstrap_scalar_metrics(
        day_estimates, metrics=metrics, n_bootstrap=n_bootstrap,
        confidence=confidence, random_state=random_state,
    )
    return {
        "schema": "dwell-weighted-reward-bias-v1",
        "episodes": episodes,
        "day_estimates": day_estimates,
        "summary": summary,
        "config": {
            "n_distance_strata": int(len(distance_edges) - 1),
            "n_error_strata": (
                int(len(error_edges) - 1) if error_edges is not None else None
            ),
            "control_for_error": bool(control_for_error),
            "control_for_coherence": bool(control_for_coherence),
            "coherence_levels": (
                tuple(sorted(pd.unique(episodes["target_visibility"])))
                if control_for_coherence else None
            ),
            "shuffle_grouping": shuffle_grouping,
            "maximum_dwell_s": maximum_dwell_s,
            "n_bootstrap": int(n_bootstrap),
            "confidence": float(confidence),
            "random_state": int(random_state),
        },
    }


def plot_dwell_weighted_reward_bias(result, *, show_days=True):
    """Plot observed, spatial-only, and dwell-timing reward-axis bias."""
    import matplotlib.pyplot as plt

    if result.get("schema") != "dwell-weighted-reward-bias-v1":
        raise ValueError("Expected a dwell-weighted reward-bias result")
    days = result["day_estimates"]
    summary = result["summary"].set_index("metric")
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), constrained_layout=True)

    comparison_metrics = [
        "observed_time_weighted_bias_deg", "spatial_only_bias_deg",
    ]
    x = np.arange(2)
    if show_days:
        for row in days.itertuples():
            axes[0].plot(
                x,
                [row.observed_time_weighted_bias_deg, row.spatial_only_bias_deg],
                color="0.75", lw=0.8, alpha=0.55, zorder=1,
            )
            axes[0].scatter(
                x,
                [row.observed_time_weighted_bias_deg, row.spatial_only_bias_deg],
                color="0.68", s=13, alpha=0.55, zorder=2,
            )
    means = np.asarray([summary.loc[name, "mean"] for name in comparison_metrics])
    lower = np.asarray([summary.loc[name, "ci_lower"] for name in comparison_metrics])
    upper = np.asarray([summary.loc[name, "ci_upper"] for name in comparison_metrics])
    axes[0].errorbar(
        x, means, yerr=np.vstack([means - lower, upper - means]), fmt="o",
        color="#0072B2", ecolor="#0072B2", ms=7, lw=2, capsize=4, zorder=3,
    )
    axes[0].axhline(0, color="0.25", lw=0.9, ls="--")
    axes[0].set(
        xticks=x, xticklabels=["Observed dwell-weighted", "Spatial-only\ncounterfactual"],
        ylabel="Time-weighted reward-axis gaze bias (deg)",
        title="Bias occupying tracking time",
    )

    timing_name = "timing_contribution_deg"
    timing = summary.loc[timing_name]
    if show_days:
        jitter = np.linspace(-0.055, 0.055, max(len(days), 1))
        axes[1].scatter(
            jitter[:len(days)], days[timing_name], color="0.68", s=18,
            alpha=0.65, zorder=1,
        )
    axes[1].errorbar(
        [0], [timing["mean"]],
        yerr=[[timing["mean"] - timing["ci_lower"]],
              [timing["ci_upper"] - timing["mean"]]],
        fmt="o", color="#D55E00", ecolor="#D55E00", ms=7, lw=2,
        capsize=4, zorder=2,
    )
    axes[1].axhline(0, color="0.25", lw=0.9, ls="--")
    axes[1].set(
        xlim=(-0.35, 0.35), xticks=[0], xticklabels=["Observed − spatial-only"],
        ylabel="Timing contribution (deg)",
        title="Extra bias from endpoint–dwell coupling",
    )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    return figure, axes


def plot_dwell_weighted_bias_adjustments(results, *, show_days=True):
    """Compare spatial-only and timing estimates across control sets."""
    import matplotlib.pyplot as plt

    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a non-empty mapping")
    labels = list(results)
    for result in results.values():
        if result.get("schema") != "dwell-weighted-reward-bias-v1":
            raise ValueError("Every value must be a dwell-weighted bias result")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    x = np.arange(len(labels), dtype=float)
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(labels)))

    observed_values = []
    for result in results.values():
        summary = result["summary"].set_index("metric")
        observed_values.append(summary.loc["observed_time_weighted_bias_deg"])
    observed_mean = float(np.mean([row["mean"] for row in observed_values]))
    axes[0].axhline(
        observed_mean, color="0.2", lw=1.2, ls="--",
        label="Observed dwell-weighted bias",
    )

    for index, (label, result), color in zip(x, results.items(), colors):
        days = result["day_estimates"]
        summary = result["summary"].set_index("metric")
        for axis, metric in zip(
            axes, ["spatial_only_bias_deg", "timing_contribution_deg"]
        ):
            row = summary.loc[metric]
            if show_days:
                jitter = np.linspace(-0.07, 0.07, max(len(days), 1))
                axis.scatter(
                    index + jitter[:len(days)], days[metric], color="0.72",
                    s=14, alpha=0.55, zorder=1,
                )
            axis.errorbar(
                [index], [row["mean"]],
                yerr=[[row["mean"] - row["ci_lower"]],
                      [row["ci_upper"] - row["mean"]]],
                fmt="o", color=color, ecolor=color, ms=7, lw=2,
                capsize=4, zorder=2,
            )
    axes[0].axhline(0, color="0.35", lw=0.8, ls=":")
    axes[1].axhline(0, color="0.25", lw=0.9, ls="--")
    axes[0].set(
        xticks=x, xticklabels=labels,
        ylabel="Spatial-only reward-axis bias (deg)",
        title="Counterfactual bias",
    )
    axes[1].set(
        xticks=x, xticklabels=labels,
        ylabel="Observed − spatial-only bias (deg)",
        title="Timing contribution",
    )
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    return figure, axes


def summarize_dwell_weighted_bias_by_modifier(
    post_saccade_dwell_result, *, modifier="coherence",
    n_error_bins=5, n_distance_strata=5, shuffle_grouping="pooled",
    maximum_dwell_s=None, n_bootstrap=2000, confidence=0.95,
    random_state=2026, min_day_fraction=0.60,
):
    """Estimate dwell-weighted bias across coherence or error levels.

    Coherence curves condition the duration counterfactual on presaccadic-error
    strata. Error curves condition it on exact coherence levels. Both also
    condition on target-to-reward-distance strata.
    """
    if post_saccade_dwell_result.get("schema") != "post-saccade-dwell-v1":
        raise ValueError("Expected a post-saccade dwell result")
    modifier = str(modifier).strip().lower()
    if modifier not in {"coherence", "error"}:
        raise ValueError("modifier must be 'coherence' or 'error'")
    episodes = post_saccade_dwell_result["episodes"].copy()
    required = {
        "day_id", "block", "prior_reward_axis_bias_deg",
        "presaccadic_tracking_error_deg", "target_reward_distance_deg",
        "target_visibility", "duration_to_next_saccade_or_censor_s",
    }
    missing = sorted(required.difference(episodes.columns))
    if missing:
        raise ValueError(
            "Dwell episodes are missing columns: " + ", ".join(missing)
            + ". Reload sacc_timing and rerun timing_bias_results and "
              "post_saccade_dwell_results."
        )
    numeric = [
        "prior_reward_axis_bias_deg", "presaccadic_tracking_error_deg",
        "target_reward_distance_deg", "target_visibility",
        "duration_to_next_saccade_or_censor_s",
    ]
    episodes = episodes.loc[
        np.isfinite(episodes[numeric]).all(axis=1)
        & episodes["duration_to_next_saccade_or_censor_s"].gt(0)
    ].copy()
    if episodes.empty:
        raise ValueError("No finite positive-duration episodes are available")
    episodes["dwell_weight_s"] = episodes[
        "duration_to_next_saccade_or_censor_s"
    ].astype(float)
    if maximum_dwell_s is not None:
        maximum_dwell_s = float(maximum_dwell_s)
        if not np.isfinite(maximum_dwell_s) or maximum_dwell_s <= 0:
            raise ValueError("maximum_dwell_s must be positive or None")
        episodes["dwell_weight_s"] = episodes["dwell_weight_s"].clip(
            upper=maximum_dwell_s
        )

    distance_edges = _quantile_edges(
        episodes["target_reward_distance_deg"], np.ones(len(episodes)),
        n_distance_strata, "target-reward distance",
    )
    error_edges = _quantile_edges(
        episodes["presaccadic_tracking_error_deg"], np.ones(len(episodes)),
        n_error_bins, "presaccadic tracking error",
    )
    episodes["distance_stratum"] = pd.cut(
        episodes["target_reward_distance_deg"], distance_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    episodes["error_bin"] = pd.cut(
        episodes["presaccadic_tracking_error_deg"], error_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    if modifier == "coherence":
        coherence_values = sorted(pd.unique(episodes["target_visibility"]))
        coherence_lookup = {value: index for index, value in enumerate(coherence_values)}
        episodes["modifier_bin"] = episodes["target_visibility"].map(
            coherence_lookup
        ).astype(int)
        modifier_lookup = pd.DataFrame({
            "modifier_bin": np.arange(len(coherence_values), dtype=int),
            "modifier_value": np.asarray(coherence_values, float),
        })
        control_columns = ["error_bin"]
        modifier_label = "Coherence"
    else:
        episodes["modifier_bin"] = episodes["error_bin"]
        modifier_lookup = (
            episodes.groupby("modifier_bin", observed=True)
            ["presaccadic_tracking_error_deg"].mean()
            .rename("modifier_value").reset_index()
        )
        control_columns = ["target_visibility"]
        modifier_label = "Presaccadic tracking error (deg)"

    shuffle_grouping = str(shuffle_grouping).strip().lower().replace("-", "_")
    grouping_columns = {
        "pooled": [], "day": ["day_id"],
        "day_block": ["day_id", "block"],
    }
    if shuffle_grouping not in grouping_columns:
        raise ValueError(
            "shuffle_grouping must be 'pooled', 'day', or 'day_block'"
        )
    shuffle_columns = [
        *grouping_columns[shuffle_grouping], "modifier_bin",
        "distance_stratum", *control_columns,
    ]
    grouped = episodes.groupby(shuffle_columns, observed=True)["dwell_weight_s"]
    episodes["shuffle_group_size"] = grouped.transform("size").astype(int)
    episodes["counterfactual_dwell_weight_s"] = grouped.transform("mean")

    rows = []
    for (day_id, modifier_bin), group in episodes.groupby(
        ["day_id", "modifier_bin"], observed=True, sort=False
    ):
        bias = group["prior_reward_axis_bias_deg"].to_numpy(float)
        dwell = group["dwell_weight_s"].to_numpy(float)
        counterfactual = group[
            "counterfactual_dwell_weight_s"
        ].to_numpy(float)
        observed = float(np.dot(bias, dwell) / dwell.sum())
        spatial_only = float(
            np.dot(bias, counterfactual) / counterfactual.sum()
        )
        rows.append({
            "day_id": day_id, "modifier_bin": int(modifier_bin),
            "observed_time_weighted_bias_deg": observed,
            "spatial_only_bias_deg": spatial_only,
            "timing_contribution_deg": observed - spatial_only,
            "n_episodes": int(len(group)),
            "eligible_dwell_s": float(dwell.sum()),
            "shuffle_eligible_fraction": float(np.average(
                group["shuffle_group_size"].gt(1), weights=dwell
            )),
        })
    day_estimates = pd.DataFrame(rows).merge(
        modifier_lookup, on="modifier_bin", how="left"
    )
    metrics = [
        "observed_time_weighted_bias_deg", "spatial_only_bias_deg",
        "timing_contribution_deg",
    ]
    summaries = []
    for offset, metric in enumerate(metrics):
        temporary = day_estimates[
            ["day_id", "modifier_bin", metric]
        ].rename(columns={metric: "rate_per_s"})
        summary = _bootstrap_day_summary(
            temporary, group_columns=["modifier_bin"],
            value_column="rate_per_s", n_bootstrap=n_bootstrap,
            confidence=confidence, random_state=int(random_state) + offset,
            min_day_fraction=min_day_fraction,
        ).rename(columns={"mean_rate_per_s": "mean"})
        summary["metric"] = metric
        summaries.append(summary)
    summary = pd.concat(summaries, ignore_index=True).merge(
        modifier_lookup, on="modifier_bin", how="left"
    )
    return {
        "schema": "dwell-weighted-bias-by-modifier-v1",
        "modifier": modifier, "modifier_label": modifier_label,
        "episodes": episodes, "day_estimates": day_estimates,
        "summary": summary, "modifier_lookup": modifier_lookup,
        "config": {
            "n_error_bins": int(len(error_edges) - 1),
            "n_distance_strata": int(len(distance_edges) - 1),
            "shuffle_grouping": shuffle_grouping,
            "maximum_dwell_s": maximum_dwell_s,
            "n_bootstrap": int(n_bootstrap), "confidence": float(confidence),
            "random_state": int(random_state),
            "min_day_fraction": float(min_day_fraction),
            "controlled_for": (
                "presaccadic tracking error" if modifier == "coherence"
                else "exact coherence"
            ),
        },
    }


def plot_dwell_weighted_bias_by_modifier(result, *, show_days=True):
    """Plot observed, spatial-only, and timing bias across a modifier."""
    import matplotlib.pyplot as plt

    if result.get("schema") != "dwell-weighted-bias-by-modifier-v1":
        raise ValueError("Expected a dwell-weighted bias-by-modifier result")
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    summary = result["summary"]
    days = result["day_estimates"]
    styles = {
        "observed_time_weighted_bias_deg": ("Observed dwell-weighted", "#0072B2"),
        "spatial_only_bias_deg": ("Spatial-only counterfactual", "#D55E00"),
    }
    for metric, (label, color) in styles.items():
        selected = summary.loc[summary["metric"].eq(metric)].sort_values(
            "modifier_value"
        )
        axes[0].fill_between(
            selected["modifier_value"], selected["ci_lower"],
            selected["ci_upper"], color=color, alpha=0.17, linewidth=0,
        )
        axes[0].plot(
            selected["modifier_value"], selected["mean"], "o-",
            color=color, lw=2, ms=5, label=label,
        )
    timing = summary.loc[
        summary["metric"].eq("timing_contribution_deg")
    ].sort_values("modifier_value")
    if show_days:
        for _, group in days.groupby("day_id", sort=False):
            group = group.sort_values("modifier_value")
            axes[1].plot(
                group["modifier_value"], group["timing_contribution_deg"],
                color="0.75", lw=0.8, alpha=0.5,
            )
    axes[1].fill_between(
        timing["modifier_value"], timing["ci_lower"], timing["ci_upper"],
        color="#009E73", alpha=0.18, linewidth=0,
    )
    axes[1].plot(
        timing["modifier_value"], timing["mean"], "o-",
        color="#009E73", lw=2, ms=5,
    )
    for axis in axes:
        axis.axhline(0, color="0.25", lw=0.9, ls="--")
        axis.set_xlabel(result["modifier_label"])
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set(
        ylabel="Time-weighted reward-axis gaze bias (deg)",
        title=f"Bias by {result['modifier']}",
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        ylabel="Observed − spatial-only bias (deg)",
        title=f"Timing contribution by {result['modifier']}",
    )
    return figure, axes


def summarize_symmetric_spatial_timing_decomposition(
    post_saccade_dwell_result, *, n_abs_bias_bins=4,
    n_distance_strata=3, n_error_strata=3,
    abs_bias_bin_edges=None, distance_bin_edges=None, error_bin_edges=None,
    control_for_error=True, control_for_coherence=True,
    min_episodes_per_sign_cell=3, maximum_dwell_s=None,
    n_bootstrap=2000, confidence=0.95, random_state=2026,
):
    """Factor endpoint geometry and dwell asymmetry on symmetric support.

    Within absolute-bias and control cells, the symmetric spatial reference
    assigns equal mass to positive and negative endpoint biases. The timing
    main effect retains the observed sign-specific mean dwell durations on
    that symmetric reference. A binned factorial decomposition then separates
    spatial, timing, and spatial-by-timing terms.
    """
    if post_saccade_dwell_result.get("schema") != "post-saccade-dwell-v1":
        raise ValueError("Expected a post-saccade dwell result")
    episodes = post_saccade_dwell_result["episodes"].copy()
    required = {
        "day_id", "prior_reward_axis_bias_deg",
        "target_reward_distance_deg",
        "duration_to_next_saccade_or_censor_s",
    }
    if control_for_error:
        required.add("presaccadic_tracking_error_deg")
    if control_for_coherence:
        required.add("target_visibility")
    missing = sorted(required.difference(episodes.columns))
    if missing:
        raise ValueError(
            "Dwell episodes are missing columns: " + ", ".join(missing)
            + ". Reload sacc_timing and rerun timing_bias_results and "
              "post_saccade_dwell_results."
        )
    numeric = [
        "prior_reward_axis_bias_deg", "target_reward_distance_deg",
        "duration_to_next_saccade_or_censor_s",
    ]
    if control_for_error:
        numeric.append("presaccadic_tracking_error_deg")
    if control_for_coherence:
        numeric.append("target_visibility")
    episodes = episodes.loc[
        np.isfinite(episodes[numeric]).all(axis=1)
        & episodes["duration_to_next_saccade_or_censor_s"].gt(0)
        & episodes["prior_reward_axis_bias_deg"].ne(0)
    ].copy()
    if episodes.empty:
        raise ValueError("No finite nonzero-bias dwell episodes are available")
    episodes["dwell_weight_s"] = episodes[
        "duration_to_next_saccade_or_censor_s"
    ].astype(float)
    if maximum_dwell_s is not None:
        maximum_dwell_s = float(maximum_dwell_s)
        if not np.isfinite(maximum_dwell_s) or maximum_dwell_s <= 0:
            raise ValueError("maximum_dwell_s must be positive or None")
        episodes["dwell_weight_s"] = episodes["dwell_weight_s"].clip(
            upper=maximum_dwell_s
        )
    episodes["abs_bias_deg"] = episodes[
        "prior_reward_axis_bias_deg"
    ].abs()
    episodes["bias_sign"] = np.where(
        episodes["prior_reward_axis_bias_deg"].gt(0), 1, -1
    ).astype(int)

    def validate_edges(edges, values, label):
        edges = np.asarray(edges, float)
        if (
            edges.ndim != 1 or len(edges) < 2
            or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)
        ):
            raise ValueError(f"{label} bin edges must be finite and increasing")
        values = np.asarray(values, float)
        if edges[0] > np.min(values) or edges[-1] < np.max(values):
            raise ValueError(f"{label} bin edges do not cover the data")
        return edges

    abs_bias_edges = (
        _quantile_edges(
            episodes["abs_bias_deg"], np.ones(len(episodes)),
            n_abs_bias_bins, "absolute reward-axis bias",
        )
        if abs_bias_bin_edges is None
        else validate_edges(
            abs_bias_bin_edges, episodes["abs_bias_deg"],
            "absolute reward-axis bias",
        )
    )
    distance_edges = (
        _quantile_edges(
            episodes["target_reward_distance_deg"], np.ones(len(episodes)),
            n_distance_strata, "target-reward distance",
        )
        if distance_bin_edges is None
        else validate_edges(
            distance_bin_edges, episodes["target_reward_distance_deg"],
            "target-reward distance",
        )
    )
    episodes["abs_bias_bin"] = pd.cut(
        episodes["abs_bias_deg"], abs_bias_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    episodes["distance_stratum"] = pd.cut(
        episodes["target_reward_distance_deg"], distance_edges,
        labels=False, include_lowest=True,
    ).astype(int)
    control_columns = ["distance_stratum"]
    error_edges = None
    if control_for_error:
        error_edges = (
            _quantile_edges(
                episodes["presaccadic_tracking_error_deg"],
                np.ones(len(episodes)), n_error_strata,
                "presaccadic tracking error",
            )
            if error_bin_edges is None
            else validate_edges(
                error_bin_edges,
                episodes["presaccadic_tracking_error_deg"],
                "presaccadic tracking error",
            )
        )
        episodes["error_stratum"] = pd.cut(
            episodes["presaccadic_tracking_error_deg"], error_edges,
            labels=False, include_lowest=True,
        ).astype(int)
        control_columns.append("error_stratum")
    if control_for_coherence:
        control_columns.append("target_visibility")
    cell_columns = [*control_columns, "abs_bias_bin"]

    episodes["bias_times_dwell"] = (
        episodes["prior_reward_axis_bias_deg"]
        * episodes["dwell_weight_s"]
    )
    day_stats = (
        episodes.groupby(
            ["day_id", *cell_columns, "bias_sign"], observed=True
        )
        .agg(
            n=("prior_reward_axis_bias_deg", "size"),
            sum_bias=("prior_reward_axis_bias_deg", "sum"),
            sum_abs_bias=("abs_bias_deg", "sum"),
            sum_dwell=("dwell_weight_s", "sum"),
            sum_bias_dwell=("bias_times_dwell", "sum"),
        )
        .reset_index()
    )
    days = pd.Index(pd.unique(episodes["day_id"]))
    minimum = int(min_episodes_per_sign_cell)
    if minimum < 1:
        raise ValueError("min_episodes_per_sign_cell must be at least 1")

    def evaluate(day_multiplicity):
        selected = day_stats.copy()
        selected["day_weight"] = selected["day_id"].map(
            day_multiplicity
        ).fillna(0).astype(float)
        selected = selected.loc[selected["day_weight"].gt(0)].copy()
        for column in (
            "n", "sum_bias", "sum_abs_bias", "sum_dwell",
            "sum_bias_dwell",
        ):
            selected[column] = selected[column] * selected["day_weight"]
        aggregated = (
            selected.groupby([*cell_columns, "bias_sign"], observed=True)
            [["n", "sum_bias", "sum_abs_bias", "sum_dwell",
              "sum_bias_dwell"]]
            .sum().reset_index()
        )
        positive = aggregated.loc[aggregated["bias_sign"].eq(1)].drop(
            columns="bias_sign"
        ).rename(columns={
            name: f"{name}_positive" for name in (
                "n", "sum_bias", "sum_abs_bias", "sum_dwell",
                "sum_bias_dwell",
            )
        })
        negative = aggregated.loc[aggregated["bias_sign"].eq(-1)].drop(
            columns="bias_sign"
        ).rename(columns={
            name: f"{name}_negative" for name in (
                "n", "sum_bias", "sum_abs_bias", "sum_dwell",
                "sum_bias_dwell",
            )
        })
        pairs = positive.merge(negative, on=cell_columns, how="inner")
        pairs = pairs.loc[
            pairs["n_positive"].ge(minimum)
            & pairs["n_negative"].ge(minimum)
        ].copy()
        total_n = float(aggregated["n"].sum())
        if pairs.empty or total_n <= 0:
            return {name: np.nan for name in (
                "spatial_main_effect_deg", "timing_main_effect_deg",
                "spatial_timing_interaction_deg",
                "reconstructed_full_bias_deg", "exact_matched_full_bias_deg",
                "reconstruction_error_deg", "matched_episode_fraction",
            )}
        pairs["n_total"] = pairs["n_positive"] + pairs["n_negative"]
        pairs["sum_dwell_total"] = (
            pairs["sum_dwell_positive"] + pairs["sum_dwell_negative"]
        )
        pairs["sum_bias_total"] = (
            pairs["sum_bias_positive"] + pairs["sum_bias_negative"]
        )
        pairs["mean_abs_bias"] = (
            pairs["sum_abs_bias_positive"]
            + pairs["sum_abs_bias_negative"]
        ) / pairs["n_total"]
        pairs["mean_dwell_positive"] = (
            pairs["sum_dwell_positive"] / pairs["n_positive"]
        )
        pairs["mean_dwell_negative"] = (
            pairs["sum_dwell_negative"] / pairs["n_negative"]
        )
        control_totals = (
            pairs.groupby(control_columns, observed=True)
            .agg(
                control_n=("n_total", "sum"),
                control_dwell=("sum_dwell_total", "sum"),
            )
            .reset_index()
        )
        control_totals["flat_dwell"] = (
            control_totals["control_dwell"] / control_totals["control_n"]
        )
        pairs = pairs.merge(
            control_totals[[*control_columns, "flat_dwell"]],
            on=control_columns, how="left",
        )

        # Actual spatial distribution with bias-independent dwell.
        spatial_numerator = float(np.sum(
            pairs["sum_bias_total"] * pairs["flat_dwell"]
        ))
        spatial_denominator = float(np.sum(
            pairs["n_total"] * pairs["flat_dwell"]
        ))
        spatial = spatial_numerator / spatial_denominator

        # Symmetric endpoint distribution with observed sign-specific dwell.
        symmetric_mass = 0.5 * pairs["n_total"]
        timing_numerator = float(np.sum(
            symmetric_mass * pairs["mean_abs_bias"]
            * (pairs["mean_dwell_positive"]
               - pairs["mean_dwell_negative"])
        ))
        timing_denominator = float(np.sum(
            symmetric_mass * (
                pairs["mean_dwell_positive"]
                + pairs["mean_dwell_negative"]
            )
        ))
        timing = timing_numerator / timing_denominator

        # Actual distribution and observed cell-mean dwell relationship.
        reconstructed_numerator = float(np.sum(
            pairs["sum_bias_positive"] * pairs["mean_dwell_positive"]
            + pairs["sum_bias_negative"] * pairs["mean_dwell_negative"]
        ))
        reconstructed_denominator = float(pairs["sum_dwell_total"].sum())
        reconstructed = reconstructed_numerator / reconstructed_denominator
        interaction = reconstructed - spatial - timing
        exact = float(
            (pairs["sum_bias_dwell_positive"].sum()
             + pairs["sum_bias_dwell_negative"].sum())
            / reconstructed_denominator
        )
        return {
            "spatial_main_effect_deg": spatial,
            "timing_main_effect_deg": timing,
            "spatial_timing_interaction_deg": interaction,
            "reconstructed_full_bias_deg": reconstructed,
            "exact_matched_full_bias_deg": exact,
            "reconstruction_error_deg": reconstructed - exact,
            "matched_episode_fraction": float(
                pairs["n_total"].sum() / total_n
            ),
        }

    point = evaluate(pd.Series(1.0, index=days))
    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(int(n_bootstrap)):
        sampled = days[rng.integers(0, len(days), len(days))]
        multiplicity = pd.Series(sampled).value_counts()
        draws.append(evaluate(multiplicity))
    draws = pd.DataFrame(draws)
    alpha = (1.0 - float(confidence)) / 2.0
    summary_rows = []
    for metric, value in point.items():
        finite = draws[metric].to_numpy(float)
        finite = finite[np.isfinite(finite)]
        lower, upper = (
            np.quantile(finite, [alpha, 1 - alpha])
            if len(finite) else (np.nan, np.nan)
        )
        summary_rows.append({
            "metric": metric, "estimate": float(value),
            "ci_lower": float(lower), "ci_upper": float(upper),
            "valid_bootstraps": int(len(finite)),
        })
    return {
        "schema": "symmetric-spatial-timing-decomposition-v1",
        "episodes": episodes, "day_stats": day_stats,
        "point_estimates": point, "bootstrap_draws": draws,
        "summary": pd.DataFrame(summary_rows),
        "config": {
            "n_abs_bias_bins": int(len(abs_bias_edges) - 1),
            "n_distance_strata": int(len(distance_edges) - 1),
            "n_error_strata": (
                int(len(error_edges) - 1) if error_edges is not None else None
            ),
            "control_for_error": bool(control_for_error),
            "control_for_coherence": bool(control_for_coherence),
            "min_episodes_per_sign_cell": minimum,
            "maximum_dwell_s": maximum_dwell_s,
            "n_bootstrap": int(n_bootstrap), "confidence": float(confidence),
            "random_state": int(random_state),
            "abs_bias_bin_edges": abs_bias_edges.copy(),
            "distance_bin_edges": distance_edges.copy(),
            "error_bin_edges": (
                error_edges.copy() if error_edges is not None else None
            ),
        },
    }


def plot_symmetric_spatial_timing_decomposition(result):
    """Plot zero-referenced spatial, timing, interaction, and full terms."""
    import matplotlib.pyplot as plt

    if result.get("schema") != "symmetric-spatial-timing-decomposition-v1":
        raise ValueError("Expected a symmetric spatial-timing decomposition")
    summary = result["summary"].set_index("metric")
    metrics = [
        "spatial_main_effect_deg", "timing_main_effect_deg",
        "spatial_timing_interaction_deg", "reconstructed_full_bias_deg",
    ]
    labels = ["Spatial", "Timing\n(symmetric)", "Spatial × timing", "Full"]
    colors = ["#0072B2", "#009E73", "#D55E00", "#7E2F8E"]
    values = np.asarray([summary.loc[name, "estimate"] for name in metrics])
    lower = np.asarray([summary.loc[name, "ci_lower"] for name in metrics])
    upper = np.asarray([summary.loc[name, "ci_upper"] for name in metrics])
    x = np.arange(len(metrics))
    figure, axis = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    axis.bar(x, values, color=colors, alpha=0.82, width=0.68)
    axis.errorbar(
        x, values, yerr=np.vstack([values - lower, upper - values]),
        fmt="none", ecolor="0.15", elinewidth=1.5, capsize=4,
    )
    exact = summary.loc["exact_matched_full_bias_deg"]
    axis.errorbar(
        [x[-1]], [exact["estimate"]],
        yerr=[[exact["estimate"] - exact["ci_lower"]],
              [exact["ci_upper"] - exact["estimate"]]],
        fmt="D", ms=6.5, markerfacecolor="white", markeredgecolor="black",
        color="black", elinewidth=1.1, capsize=3,
        label="Exact full bias on matched support", zorder=4,
    )
    axis.axhline(0, color="0.2", lw=0.9, ls="--")
    axis.set(
        xticks=x, xticklabels=labels,
        ylabel="Reward-axis gaze bias (deg)",
        title="Zero-referenced spatial–timing decomposition",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    return figure, axis


def summarize_symmetric_spatial_timing_by_coherence(
    post_saccade_dwell_result, *, n_abs_bias_bins=4,
    n_distance_strata=3, n_error_strata=3,
    min_episodes_per_sign_cell=3, maximum_dwell_s=None,
    n_bootstrap=500, confidence=0.95, random_state=2026,
):
    """Repeat the symmetric spatial-timing decomposition by coherence.

    Common absolute-bias, distance, and error boundaries are computed from
    all episodes before splitting by the exact task coherence levels. Thus,
    differences across coherence cannot arise from changing bin definitions.
    Within each coherence level the matching still controls for presaccadic
    tracking error and tracked-target-to-reward distance.
    """
    if post_saccade_dwell_result.get("schema") != "post-saccade-dwell-v1":
        raise ValueError("Expected a post-saccade dwell result")
    episodes = post_saccade_dwell_result["episodes"].copy()
    required = {
        "target_visibility", "prior_reward_axis_bias_deg",
        "target_reward_distance_deg", "presaccadic_tracking_error_deg",
        "duration_to_next_saccade_or_censor_s",
    }
    missing = sorted(required.difference(episodes.columns))
    if missing:
        raise ValueError(
            "Dwell episodes are missing columns: " + ", ".join(missing)
            + ". Reload sacc_timing and rerun timing_bias_results and "
              "post_saccade_dwell_results."
        )
    numeric = list(required)
    episodes = episodes.loc[
        np.isfinite(episodes[numeric]).all(axis=1)
        & episodes["duration_to_next_saccade_or_censor_s"].gt(0)
        & episodes["prior_reward_axis_bias_deg"].ne(0)
    ].copy()
    if episodes.empty:
        raise ValueError("No finite nonzero-bias dwell episodes are available")

    unit_weights = np.ones(len(episodes))
    abs_bias_edges = _quantile_edges(
        episodes["prior_reward_axis_bias_deg"].abs(), unit_weights,
        n_abs_bias_bins, "absolute reward-axis bias",
    )
    distance_edges = _quantile_edges(
        episodes["target_reward_distance_deg"], unit_weights,
        n_distance_strata, "target-reward distance",
    )
    error_edges = _quantile_edges(
        episodes["presaccadic_tracking_error_deg"], unit_weights,
        n_error_strata, "presaccadic tracking error",
    )
    coherence_values = np.sort(
        episodes["target_visibility"].astype(float).unique()
    )
    by_coherence = {}
    summaries = []
    for index, coherence in enumerate(coherence_values):
        selected = episodes.loc[
            episodes["target_visibility"].eq(coherence)
        ].copy()
        selected_result = {
            "schema": "post-saccade-dwell-v1",
            "episodes": selected,
            "config": post_saccade_dwell_result.get("config", {}).copy(),
        }
        decomposition = summarize_symmetric_spatial_timing_decomposition(
            selected_result,
            n_abs_bias_bins=n_abs_bias_bins,
            n_distance_strata=n_distance_strata,
            n_error_strata=n_error_strata,
            abs_bias_bin_edges=abs_bias_edges,
            distance_bin_edges=distance_edges,
            error_bin_edges=error_edges,
            control_for_error=True,
            control_for_coherence=False,
            min_episodes_per_sign_cell=min_episodes_per_sign_cell,
            maximum_dwell_s=maximum_dwell_s,
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            random_state=int(random_state) + index,
        )
        by_coherence[float(coherence)] = decomposition
        summary = decomposition["summary"].copy()
        summary.insert(0, "coherence", float(coherence))
        summaries.append(summary)
    return {
        "schema": "symmetric-spatial-timing-by-coherence-v1",
        "results_by_coherence": by_coherence,
        "summary": pd.concat(summaries, ignore_index=True),
        "coherence_values": coherence_values,
        "config": {
            "n_abs_bias_bins": int(len(abs_bias_edges) - 1),
            "n_distance_strata": int(len(distance_edges) - 1),
            "n_error_strata": int(len(error_edges) - 1),
            "min_episodes_per_sign_cell": int(
                min_episodes_per_sign_cell
            ),
            "maximum_dwell_s": maximum_dwell_s,
            "n_bootstrap": int(n_bootstrap),
            "confidence": float(confidence),
            "random_state": int(random_state),
            "abs_bias_bin_edges": abs_bias_edges.copy(),
            "distance_bin_edges": distance_edges.copy(),
            "error_bin_edges": error_edges.copy(),
            "controlled_for": (
                "presaccadic tracking error and "
                "tracked-target-to-reward distance"
            ),
        },
    }


def plot_symmetric_spatial_timing_by_coherence(result):
    """Plot decomposition components at each exact coherence level."""
    import matplotlib.pyplot as plt

    if result.get("schema") != "symmetric-spatial-timing-by-coherence-v1":
        raise ValueError(
            "Expected a symmetric spatial-timing-by-coherence result"
        )
    metrics = [
        "spatial_main_effect_deg", "timing_main_effect_deg",
        "spatial_timing_interaction_deg", "reconstructed_full_bias_deg",
    ]
    titles = ["Spatial", "Timing (symmetric)", "Spatial × timing", "Full"]
    colors = ["#0072B2", "#009E73", "#D55E00", "#7E2F8E"]
    summary = result["summary"]
    figure, axes = plt.subplots(
        1, 4, figsize=(14, 3.8), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for axis, metric, title, color in zip(axes, metrics, titles, colors):
        selected = summary.loc[summary["metric"].eq(metric)].sort_values(
            "coherence"
        )
        axis.fill_between(
            selected["coherence"], selected["ci_lower"],
            selected["ci_upper"], color=color, alpha=0.18, linewidth=0,
        )
        axis.plot(
            selected["coherence"], selected["estimate"], "o-",
            color=color, lw=2, ms=5,
        )
        if metric == "reconstructed_full_bias_deg":
            exact = summary.loc[
                summary["metric"].eq("exact_matched_full_bias_deg")
            ].sort_values("coherence")
            axis.plot(
                exact["coherence"], exact["estimate"], "D--",
                color="0.15", markerfacecolor="white", ms=4.5, lw=1,
                label="Exact matched full",
            )
            axis.legend(frameon=False, fontsize="small")
        axis.axhline(0, color="0.25", lw=0.9, ls="--")
        axis.set(title=title, xlabel="Coherence")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Reward-axis gaze bias (deg)")
    return figure, axes
