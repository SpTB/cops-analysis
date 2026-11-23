"""Plots for the fixed-alpha PH informative-encounter audit.

These are mechanistic replays on common histories, not composite-likelihood
fits. Repeated visits are pooled within independent random streams before
mean and SEM are calculated. Reward rates always use total exposure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_PHASES = ("before", "early", "stable")
_PHASE_LABELS = ("Before jump", "Early after jump", "Late / stable")
_SITES = ("old", "new")
_SITE_COLORS = {"old": "#bc640c", "new": "#287e93"}
_UPDATES = {"legacy": "Legacy", "rate_local": "Local error",
            "rate_shared": "Shared error"}


def _select(result, key, update, source_alpha_equivalent, radius_deg,
            *, eta=None, allow_empty=False):
    if update not in _UPDATES:
        raise ValueError(f"update must be one of {tuple(_UPDATES)}")
    if not np.isfinite(source_alpha_equivalent) or source_alpha_equivalent < 0:
        raise ValueError("source_alpha_equivalent must be finite and nonnegative")
    if not np.isfinite(radius_deg) or radius_deg <= 0:
        raise ValueError("radius_deg must be finite and positive")
    table = pd.DataFrame(result.get(key, ())).copy()
    if table.empty:
        if allow_empty:
            return table
        raise ValueError(f"No {key} rows are available")
    required = {"update", "source_alpha_equivalent", "replicate"}
    if not required.issubset(table):
        raise ValueError(f"{key} is missing {sorted(required - set(table))}")
    use = ((table["update"] == update)
           & np.isclose(table["source_alpha_equivalent"], source_alpha_equivalent))
    if "radius_deg" in table:
        radius_match = np.isclose(table["radius_deg"], radius_deg)
        if key == "contrasts":
            # A whole-history comparator has no encounter radius. Retain it
            # alongside the requested finite-radius encounter contrasts.
            radius_match |= table["radius_deg"].isna().to_numpy()
        use &= radius_match
    if eta is not None:
        if "eta" not in table:
            raise ValueError(f"{key} has no eta column")
        if not np.isfinite(eta) or eta < 0 or eta > 1:
            raise ValueError("eta must be finite and in [0, 1]")
        use &= np.isclose(table["eta"], eta)
    selected = table.loc[use].copy()
    if selected.empty and not allow_empty:
        raise ValueError(f"No {key} rows match update, gain, radius, or eta")
    return selected


def _summary(within, keys, metrics):
    if within.empty:
        return pd.DataFrame()
    if within.duplicated(keys + ["replicate"]).any():
        raise ValueError("Collapse repeated observations within replicate first")
    summary = within.groupby(keys, dropna=False)[metrics].agg(
        ["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary]
    summary = summary.reset_index()
    for metric in metrics:
        summary[f"{metric}_sem"] = (
            summary[f"{metric}_std"] / np.sqrt(summary[f"{metric}_count"]))
    return summary


def _weighted_mean(part, column, weight="eligible_sec"):
    values = part[column].to_numpy(float)
    weights = part[weight].to_numpy(float)
    use = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return float(np.average(values[use], weights=weights[use])) if use.any() else np.nan


def _finite_mean(values):
    values = np.asarray(values, dtype=float)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan


def aggregate_encounters(result, *, update="rate_shared",
                         source_alpha_equivalent=.5, radius_deg=2., eta=.5,
                         probe_edge="start"):
    """Pool visit totals within stream, then summarize independent streams."""
    table = _select(result, "visits", update, source_alpha_equivalent, radius_deg,
                    eta=eta)
    required = {"phase", "site", "eligible_sec", "n_rewards", "expected_count"}
    if not required.issubset(table):
        raise ValueError(f"visits is missing {sorted(required - set(table))}")
    rows = []
    keys = ["phase", "site"]
    mean_metrics = [c for c in ("omission_surprise", "associability",
                               "reward_surprise", "a_change") if c in table]
    integral_metrics = [c for c in ("positive_update_integral",
                                    "negative_update_integral") if c in table]
    for values, part in table.groupby(keys + ["replicate"], dropna=False):
        use = np.isfinite(part.eligible_sec) & (part.eligible_sec > 0)
        part = part.loc[use]
        if part.empty:
            continue
        exposure = float(part.eligible_sec.sum())
        row = dict(zip(keys + ["replicate"], values))
        row.update(eligible_sec=exposure, n_rewards=float(part.n_rewards.sum()),
                   expected_count=float(part.expected_count.sum()),
                   n_visits=len(part))
        row["observed_rate"] = row["n_rewards"] / exposure
        row["expected_rate"] = row["expected_count"] / exposure
        for metric in mean_metrics:
            row[metric] = _weighted_mean(part, metric)
        for metric in integral_metrics:
            row[f"{metric}_per_sec"] = float(part[metric].sum()) / exposure
        rows.append(row)
    within = pd.DataFrame(rows)
    if within.empty:
        raise ValueError("No encounters have positive eligible exposure")
    metrics = ["observed_rate", "expected_rate", "eligible_sec", "n_rewards",
               *mean_metrics, *(f"{c}_per_sec" for c in integral_metrics)]
    probes = _select(result, "probes", update, source_alpha_equivalent,
                     radius_deg, eta=eta, allow_empty=True)
    if probe_edge not in ("start", "end"):
        raise ValueError("probe_edge must be 'start' or 'end'")
    if "edge" in probes:
        probes = probes.loc[probes.edge == probe_edge]
    probe_within, probe_summary = pd.DataFrame(), pd.DataFrame()
    if not probes.empty:
        probe_keys = ["phase", "probe"]
        probe_within = probes.groupby(probe_keys + ["replicate"], dropna=False)[
            ["probe_rate"]].mean().reset_index()
        probe_summary = _summary(probe_within, probe_keys, ["probe_rate"])
    return {"within": within, "summary": _summary(within, keys, metrics),
            "probe_within": probe_within, "probe_summary": probe_summary}


def _line(ax, table, metric, *, label, color, linestyle="-", scale=1.):
    indexed = table.set_index("phase").reindex(_PHASES)
    if f"{metric}_mean" not in indexed:
        return
    y = indexed[f"{metric}_mean"].to_numpy(float) * scale
    error = indexed[f"{metric}_sem"].fillna(0).to_numpy(float) * scale
    ax.errorbar(np.arange(3), y, yerr=error, color=color, linestyle=linestyle,
                marker="o", capsize=3, label=label)


def _decorate_phase_axes(axes):
    for ax in np.ravel(axes):
        ax.set_xticks(np.arange(3), _PHASE_LABELS, rotation=15)
        ax.grid(axis="y", alpha=.2)


def plot_encounters(result, *, update="rate_shared",
                    source_alpha_equivalent=.5, radius_deg=2., eta=.5,
                    probe_edge="start"):
    """Encounter-conditioned rates, surprise and field updates; stream SEM."""
    import matplotlib.pyplot as plt
    tables = aggregate_encounters(
        result, update=update, source_alpha_equivalent=source_alpha_equivalent,
        radius_deg=radius_deg, eta=eta, probe_edge=probe_edge)
    summary = tables["summary"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    titles = ("Reward rate on eligible exposure", "Omission surprise",
              "Associability", "Positive field update / eligible s",
              "Negative-update magnitude / eligible s",
              f"Center rate at window {probe_edge}")
    metrics = (None, "omission_surprise", "associability",
               "positive_update_integral_per_sec",
               "negative_update_integral_per_sec", None)
    for site in _SITES:
        part = summary.loc[summary.site == site]
        color = _SITE_COLORS[site]
        _line(axes[0, 0], part, "observed_rate", label=f"{site}: observed",
              color=color)
        _line(axes[0, 0], part, "expected_rate", label=f"{site}: expected",
              color=color, linestyle="--")
        for ax, metric in zip(axes.flat, metrics):
            if metric is not None:
                _line(ax, part, metric, label=f"{site} site", color=color)
    probes = tables["probe_summary"]
    if probes.empty:
        axes[1, 2].text(.5, .5, "No center probes saved", ha="center",
                        va="center", transform=axes[1, 2].transAxes)
    else:
        for site in _SITES:
            _line(axes[1, 2], probes.loc[probes.probe == site], "probe_rate",
                  label=f"{site} center", color=_SITE_COLORS[site])
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        if ax.lines:
            ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Rewards / eligible s")
    axes[0, 1].set_ylabel("Surprise (0–1)")
    axes[0, 2].set_ylabel("a (0–1)")
    axes[1, 0].set_ylabel("Integrated field change / eligible s")
    axes[1, 1].set_ylabel("Integrated decrement magnitude / eligible s")
    axes[1, 2].set_ylabel("Rewards / eligible s")
    _decorate_phase_axes(axes)
    fig.suptitle(
        f"Fixed-alpha mechanistic encounter audit · {_UPDATES[update]} · "
        f"equivalent alpha {source_alpha_equivalent:g}, eta {eta:g}, "
        f"radius {radius_deg:g}°\n"
        "Pooled exposure within streams; mean ± SEM across streams. "
        "Not a composite-likelihood fit.", fontsize=11)
    fig.tight_layout()
    return fig


def aggregate_reward_response(result, *, update="rate_shared",
                              source_alpha_equivalent=.5, radius_deg=2.,
                              candidate_etas=(.1, .5, 1.)):
    """Average reward-onset response within stream, then across streams."""
    levels = np.atleast_1d(np.asarray(candidate_etas, dtype=float))
    if (levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all()
            or (levels < 0).any() or (levels > 1).any()
            or len(np.unique(levels)) != len(levels)):
        raise ValueError("candidate_etas must be distinct finite values in [0, 1]")
    table = _select(result, "rewards", update, source_alpha_equivalent,
                    radius_deg, allow_empty=True)
    if table.empty:
        return {"within": table, "summary": pd.DataFrame(), "etas": levels}
    use = np.isclose(table.eta.to_numpy()[:, None], levels).any(axis=1)
    table = table.loc[use]
    if table.empty:
        raise ValueError("No reward rows match candidate_etas")
    keys = ["phase", "site", "eta"]
    metrics = [c for c in ("a_before", "a_after", "next_reward_a",
                           "reward_surprise", "expected_rate", "a_jump",
                           "next_reward_delay_sec", "positive_update_integral",
                           "eligibility_lag_deg") if c in table]
    rows = []
    for values, part in table.groupby(keys + ["replicate"], dropna=False):
        row = dict(zip(keys + ["replicate"], values))
        stages = ("a_before", "a_after", "next_reward_a")
        missing = [column for column in stages if column not in part]
        if missing:
            raise ValueError(f"rewards is missing {missing}")
        complete = np.isfinite(part.loc[:, stages].to_numpy(float)).all(axis=1)
        trajectory = part.loc[complete]
        row.update({metric: _finite_mean(trajectory[metric])
                    for metric in metrics})
        row["n_rewards"] = len(part)
        row["n_rewards_total"] = len(part)
        row["n_rewards_complete"] = len(trajectory)
        rows.append(row)
    within = pd.DataFrame(rows)
    return {"within": within, "summary": _summary(
        within, keys, metrics + ["n_rewards_total", "n_rewards_complete"]),
            "etas": levels}


def plot_reward_response(result, *, update="rate_shared",
                         source_alpha_equivalent=.5, radius_deg=2.,
                         candidate_etas=(.1, .5, 1.)):
    """Complete-case associability trajectories through next same-trial release."""
    import matplotlib.pyplot as plt
    tables = aggregate_reward_response(
        result, update=update, source_alpha_equivalent=source_alpha_equivalent,
        radius_deg=radius_deg, candidate_etas=candidate_etas)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.5), sharex=True, sharey=True)
    colors = plt.get_cmap("plasma")(np.linspace(.08, .85, len(tables["etas"])))
    summary = tables["summary"]
    stages = ("a_before", "a_after", "next_reward_a")
    for row, site in enumerate(_SITES):
        for col, phase in enumerate(_PHASES):
            ax = axes[row, col]
            ax.set_title(f"{_PHASE_LABELS[col]} · {site} site")
            part = (summary.loc[(summary.site == site) & (summary.phase == phase)]
                    if not summary.empty else pd.DataFrame())
            if part.empty:
                ax.text(.5, .5, "No reward releases", ha="center", va="center",
                        transform=ax.transAxes)
            for eta, color in zip(tables["etas"], colors):
                if part.empty:
                    continue
                selected = part.loc[np.isclose(part.eta, eta)]
                if selected.empty:
                    continue
                selected = selected.iloc[0]
                means = [selected.get(f"{s}_mean", np.nan) for s in stages]
                errors = [selected.get(f"{s}_sem", np.nan) for s in stages]
                ax.errorbar(range(3), means, yerr=np.nan_to_num(errors),
                            color=color, marker="o", capsize=3,
                            label=f"eta {eta:g}")
            ax.set_xticks(range(3), ("Before release", "After release", "Next in trial"),
                          rotation=12)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=.2)
            if col == 0:
                ax.set_ylabel("Associability a")
    for ax in axes.flat:
        if ax.lines:
            ax.legend(fontsize=8)
            break
    fig.suptitle(
        f"Fixed-alpha reward response · {_UPDATES[update]} · "
        f"equivalent alpha {source_alpha_equivalent:g}, radius {radius_deg:g}°\n"
        "Complete-case events only; next same-trial release may be in another zone. "
        "Mean ± stream SEM; not composite-likelihood fits.", fontsize=11)
    fig.tight_layout()
    return fig


def aggregate_eta_contrasts(result, *, update="rate_shared",
                            source_alpha_equivalent=.5, radius_deg=2.):
    """Pool squared eta contrasts within stream before taking RMS."""
    table = _select(result, "contrasts", update, source_alpha_equivalent,
                    radius_deg)
    keys = ["phase", "site", "eta_low", "eta_high"]
    metrics = [c for c in ("probability_rms", "associability_rms",
                           "expected_rate_rms") if c in table]
    if not metrics:
        raise ValueError("contrasts has no RMS metrics")
    rows = []
    for values, part in table.groupby(keys + ["replicate"], dropna=False):
        row = dict(zip(keys + ["replicate"], values))
        for metric in metrics:
            numbers = part[metric].to_numpy(float)
            weights = (part.eligible_sec.to_numpy(float) if "eligible_sec" in part
                       else np.ones(len(part)))
            use = np.isfinite(numbers) & np.isfinite(weights) & (weights > 0)
            row[metric] = (float(np.sqrt(np.average(numbers[use] ** 2,
                                                   weights=weights[use])))
                           if use.any() else np.nan)
        rows.append(row)
    within = pd.DataFrame(rows)
    return {"within": within, "summary": _summary(within, keys, metrics)}


def plot_eta_contrasts(result, *, update="rate_shared",
                       source_alpha_equivalent=.5, radius_deg=2.):
    """Eta-dependent separation at old/new encounters and whole history."""
    import matplotlib.pyplot as plt
    tables = aggregate_eta_contrasts(
        result, update=update, source_alpha_equivalent=source_alpha_equivalent,
        radius_deg=radius_deg)
    summary = tables["summary"]
    contexts = [(phase, site) for phase in _PHASES for site in _SITES]
    present = set(zip(summary.phase, summary.site))
    contexts = [context for context in contexts if context in present]
    extras = sorted(present - set(contexts))
    contexts.extend(extras)
    metrics = (("probability_rms", "Transition-P RMS difference", "Percentage points", 100.),
               ("associability_rms", "Associability RMS difference", "a units", 1.),
               ("expected_rate_rms", "Expected-rate RMS difference", "Rewards / eligible s", 1.))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.))
    pairs = summary[["eta_low", "eta_high"]].drop_duplicates().to_numpy(float)
    colors = plt.get_cmap("plasma")(np.linspace(.08, .85, len(pairs)))
    for (low, high), color in zip(pairs, colors):
        part = summary.loc[np.isclose(summary.eta_low, low)
                           & np.isclose(summary.eta_high, high)].set_index(["phase", "site"])
        part = part.reindex(pd.MultiIndex.from_tuples(contexts, names=["phase", "site"]))
        for ax, (metric, title, units, scale) in zip(axes, metrics):
            if f"{metric}_mean" in part:
                y = part[f"{metric}_mean"].to_numpy(float) * scale
                error = part[f"{metric}_sem"].fillna(0).to_numpy(float) * scale
                ax.errorbar(range(len(contexts)), y, yerr=error, color=color,
                            marker="o", capsize=3, label=f"eta {low:g} vs {high:g}")
    for ax, (metric, title, units, scale) in zip(axes, metrics):
        ax.set_title(title)
        ax.set_ylabel(units)
        ax.set_xticks(range(len(contexts)),
                      [f"{phase}\n{site}" for phase, site in contexts], rotation=25)
        ax.grid(axis="y", alpha=.2)
        if f"{metric}_mean" not in summary:
            ax.text(.5, .5, "Not saved", transform=ax.transAxes, ha="center")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"Fixed-alpha eta contrasts · {_UPDATES[update]} · "
        f"equivalent alpha {source_alpha_equivalent:g}, radius {radius_deg:g}°\n"
        "Encounter-conditioned RMS; mean ± stream SEM. "
        "Transition likelihood only, not composite.", fontsize=11)
    fig.tight_layout()
    return fig


def _weighted_quantile(values, weights, quantiles):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    use = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not use.any():
        return np.full(len(quantiles), np.nan)
    values, weights = values[use], weights[use]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    positions = (np.cumsum(weights) - .5 * weights) / weights.sum()
    return np.interp(quantiles, positions, values)


def aggregate_surprise_mapping(result, *, update="rate_shared",
                               source_alpha_equivalent=.5, radius_deg=2.,
                               eta=.5, outcome_interval_sec=None, n_bins=20):
    """Descriptive rate/surprise reference and reward-free visit counts.

    The rate band is the mean of stream-specific exposure-weighted 5th/95th
    percentiles of visit-average expected rates. Histogram densities are
    normalized separately within stream, not pooled across all visits.
    """
    table = _select(result, "visits", update, source_alpha_equivalent,
                    radius_deg, eta=eta)
    if outcome_interval_sec is None:
        source = result.get("settings", {}).get("source_settings", {})
        replay = source.get("design", {}).get("replay_kwargs", {})
        outcome_interval_sec = replay.get("ph_outcome_interval_sec")
    if (outcome_interval_sec is None or not np.isfinite(outcome_interval_sec)
            or outcome_interval_sec <= 0):
        raise ValueError("A positive outcome_interval_sec is required in source settings or explicitly")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("n_bins must be an integer >= 2")
    table = table.loc[np.isfinite(table.eligible_sec) & (table.eligible_sec > 0)]
    rows = []
    for replicate, part in table.groupby("replicate"):
        # Using summed count/exposure also keeps this robust to a saved
        # expected_rate column being rounded for display.
        rate = part.expected_count.to_numpy(float) / part.eligible_sec.to_numpy(float)
        if (np.isfinite(rate) & (rate < 0)).any():
            raise ValueError("Expected reward rates must be nonnegative")
        low, high = _weighted_quantile(rate, part.eligible_sec, (.05, .95))
        rows.append(dict(replicate=replicate, rate_low=low, rate_high=high,
                         associability=_weighted_mean(part, "associability")))
    within = pd.DataFrame(rows)
    if within.empty or not np.isfinite(within.associability).any():
        raise ValueError("No positive eligible exposure with finite associability")
    a_mean = float(within.associability.mean())
    if not 0 <= a_mean <= 1:
        raise ValueError("Mean associability must be in [0, 1]")
    no_reward = table.loc[(table.site == "old") & table.phase.isin(("early", "stable"))
                          & (table.n_rewards == 0)
                          & np.isfinite(table.expected_count)
                          & (table.expected_count >= 0)]
    upper = max(1.1, float(no_reward.expected_count.max()) * 1.02
                if not no_reward.empty else 1.1)
    edges = np.linspace(0., upper, n_bins + 1)
    histogram_rows = []
    for (phase, replicate), part in no_reward.groupby(["phase", "replicate"]):
        counts, _ = np.histogram(part.expected_count, bins=edges)
        density = counts / counts.sum() / np.diff(edges)
        for index, value in enumerate(density):
            histogram_rows.append(dict(phase=phase, replicate=replicate,
                                       bin_index=index, density=float(value),
                                       n_visits=len(part)))
    hist_within = pd.DataFrame(histogram_rows)
    hist_summary = (_summary(hist_within, ["phase", "bin_index"], ["density"])
                    if not hist_within.empty else pd.DataFrame())
    return dict(within=within, rate_low=float(within.rate_low.mean()),
                rate_high=float(within.rate_high.mean()), associability=a_mean,
                omission_crossing_rate=(-np.log1p(-a_mean) / outcome_interval_sec
                                        if a_mean < 1 else np.inf),
                outcome_interval_sec=float(outcome_interval_sec),
                histogram_within=hist_within, histogram_summary=hist_summary,
                histogram_edges=edges)


def plot_surprise_mapping(result, *, update="rate_shared",
                          source_alpha_equivalent=.5, radius_deg=2., eta=.5,
                          outcome_interval_sec=None, n_bins=20):
    """Analytic one-window targets versus actual reward-free encounter counts."""
    import matplotlib.pyplot as plt
    data = aggregate_surprise_mapping(
        result, update=update, source_alpha_equivalent=source_alpha_equivalent,
        radius_deg=radius_deg, eta=eta, outcome_interval_sec=outcome_interval_sec,
        n_bins=n_bins)
    fig, axes = plt.subplots(1, 2, figsize=(14., 5.7))
    crossing = data["omission_crossing_rate"]
    upper = max(1.2, data["rate_high"] * 1.5,
                crossing * 1.3 if np.isfinite(crossing) else 0.)
    rates = np.linspace(0., upper, 300)
    reward_target = np.exp(-rates * data["outcome_interval_sec"])
    axes[0].plot(rates, reward_target, color="#287e93", label="Release target: exp(−λT)")
    axes[0].plot(rates, 1. - reward_target, color="#bc640c",
                 label="Omission target: 1 − exp(−λT)")
    axes[0].axvspan(data["rate_low"], data["rate_high"], color=".5", alpha=.17,
                    label="Visit-rate 5–95% band (descriptive)")
    axes[0].axhline(data["associability"], color=".2", linestyle="--",
                    label=f"Measured mean a = {data['associability']:.3f}")
    if np.isfinite(crossing):
        axes[0].axvline(crossing, color="#6b8c23", linestyle=":",
                        label=f"S_om = a at λ = {crossing:.3f}/s")
    axes[0].set(xlabel="Expected reward rate λ (rewards / eligible s)",
                ylabel="Associability target / a (0–1)", ylim=(0, 1),
                xlim=(0, upper),
                title=f"Model targets for fixed T = {data['outcome_interval_sec']:g} s")
    axes[0].legend(fontsize=8)
    hist = data["histogram_summary"]
    edges = data["histogram_edges"]
    for phase, color, label in (("early", "#bc640c", "Early after jump: old site"),
                                 ("stable", "#287e93", "Late / stable: old site")):
        part = (hist.loc[hist.phase == phase].set_index("bin_index").reindex(range(n_bins))
                if not hist.empty else pd.DataFrame())
        if part.empty:
            continue
        means = part.density_mean.to_numpy(float)
        sem = part.density_sem.fillna(0).to_numpy(float)
        axes[1].stairs(means, edges, color=color, label=label)
        centers = (edges[:-1] + edges[1:]) / 2.
        axes[1].fill_between(centers, np.maximum(0, means - sem), means + sem,
                             color=color, alpha=.15, step="mid")
    if hist.empty:
        axes[1].text(.5, .5, "No reward-free old-site visits", ha="center",
                      transform=axes[1].transAxes)
    axes[1].axvline(1., color=".2", linestyle=":", label="One expected reward")
    axes[1].set(xlabel="Integrated expected reward count during a reward-free visit",
                ylabel="Density (normalized within each stream)", xlim=(edges[0], edges[-1]),
                title="Actual accumulated expectation during no-release encounters")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(
        f"Fixed-alpha surprise mapping · {_UPDATES[update]} · "
        f"equivalent alpha {source_alpha_equivalent:g}, eta {eta:g}, radius {radius_deg:g}°\n"
        "Left: model fixed-window targets, not omission probability for a whole visit. "
        "Right: actual visit counts; no composite-likelihood fit.", fontsize=11)
    fig.tight_layout()
    return fig
