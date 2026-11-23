"""Matched-history displays of evidence-aligned PH learning dynamics.

This module only plots saved diagnostics. Reversals are averaged within a
history before uncertainty is calculated across the independent paired random
streams. Candidate comparisons are descriptive replays, not held-out fits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_UPDATES = ("legacy", "rate_local", "rate_shared")
_LABELS = {"legacy": "Legacy", "rate_local": "Physical-rate local error",
           "rate_shared": "Physical-rate shared error"}
_HISTORY = ["update", "source_alpha_equivalent", "replicate"]


def _table(result, key):
    table = pd.DataFrame(result[key]).copy()
    if table.empty:
        raise ValueError(f"The diagnostic has no {key!r} rows")
    return table


def _summary(table, keys, metrics):
    """Equal history weight; repeated reversals have already been collapsed."""
    if table.duplicated(keys + ["replicate"]).any():
        raise ValueError("Collapse repeated observations within history first")
    grouped = table.groupby(keys, dropna=False)[metrics].agg(["mean", "std", "count"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()
    for metric in metrics:
        grouped[f"{metric}_sem"] = (grouped[f"{metric}_std"] /
                                     np.sqrt(grouped[f"{metric}_count"]))
    return grouped


def _filter_chain(table, mode, source_alpha_equivalent, reference_type, anchor,
                  anchor_kind, candidate_etas):
    use = ((table["mode"] == mode) &
           np.isclose(table.source_alpha_equivalent, source_alpha_equivalent) &
           (table.reference_type == reference_type) & (table.anchor == anchor))
    if anchor_kind is not None:
        kinds = [anchor_kind] if isinstance(anchor_kind, str) else list(anchor_kind)
        use &= table.anchor_kind.isin(kinds)
    table = table.loc[use].copy()
    if table.empty:
        raise ValueError("No traces match the requested gain, mode, or evidence anchor")
    levels = np.asarray(candidate_etas, dtype=float)
    if (levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all()
            or (levels < 0).any() or (levels > 1).any()
            or len(np.unique(levels)) != len(levels)):
        raise ValueError("candidate_etas must be distinct finite values in [0, 1]")
    use = np.isclose(table.eta.to_numpy()[:, None], levels[None, :]).any(axis=1)
    table = table.loc[use].copy()
    for update in _UPDATES:
        available = table.loc[table["update"] == update, "eta"].unique()
        missing = [float(v) for v in levels if not np.isclose(available, v).any()]
        if missing:
            raise ValueError(f"{update} has no candidate eta values {missing}")
    return table, levels


def aggregate_chain(result, *, mode="fixed_alpha", source_alpha_equivalent=.5,
                    reference_type="jump", anchor="strong_evidence",
                    anchor_kind=None, candidate_etas=(0., .1, .5, 1.)):
    """Return replicate-aware causal traces and map divergence.

    The runner stores map times on an explicit common snapshot grid. Repeated
    reversals are averaged at that grid before uncertainty is calculated.
    """
    table, levels = _filter_chain(
        _table(result, "aligned"), mode, source_alpha_equivalent,
        reference_type, anchor, anchor_kind, candidate_etas)
    metrics = [c for c in ("reward_surprise", "omission_surprise", "associability",
               "effective_rate", "value_abs_error", "probability_abs_error",
               "transition_kl", "positive_update_integral", "negative_update_integral")
               if c in table]
    keys = ["update", "eta", "time_sec"]
    within = table.groupby(keys + ["replicate"], dropna=False)[metrics].mean().reset_index()
    summary = _summary(within, keys, metrics)

    maps, _ = _filter_chain(
        _table(result, "map_alignment"), mode, source_alpha_equivalent,
        reference_type, anchor, anchor_kind, levels)
    map_within = maps.groupby(keys + ["replicate"], dropna=False)[["map_js"]].mean().reset_index()
    map_summary = _summary(map_within, keys, ["map_js"])
    return {"within": within, "summary": summary,
            "map_within": map_within, "map_summary": map_summary}


def plot_chain(result, *, mode="fixed_alpha", source_alpha_equivalent=.5,
               reference_type="jump", anchor="strong_evidence", anchor_kind=None,
               candidate_etas=(0., .1, .5, 1.)):
    """Six causal stages across legacy/local/shared, on the same histories."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    tables = aggregate_chain(
        result, mode=mode, source_alpha_equivalent=source_alpha_equivalent,
        reference_type=reference_type, anchor=anchor, anchor_kind=anchor_kind,
        candidate_etas=candidate_etas)
    summary, maps = tables["summary"], tables["map_summary"]
    reference_eta = float(_table(result, "aligned").reference_eta.iloc[0])
    etas = np.asarray(candidate_etas, float)
    colors = plt.get_cmap("plasma")(np.linspace(.08, .85, len(etas)))
    row_metrics = [("associability", "Associability a"),
                   ("effective_rate", "Physical gain × a"),
                   ("map_js", "Map JS from reference"),
                   ("value_abs_error", "Absolute value-contrast\ndifference"),
                   ("probability_abs_error", "Mean absolute\ntransition-P difference")]
    fig, axes = plt.subplots(6, 3, figsize=(15., 17.), sharex=True, sharey="row")
    for col, update in enumerate(_UPDATES):
        axes[0, col].set_title(_LABELS[update], fontsize=11)
        for eta, color in zip(etas, colors):
            ref = np.isclose(eta, reference_eta)
            color = ".12" if ref else color
            part = summary.loc[(summary["update"] == update) & np.isclose(summary.eta, eta)].sort_values("time_sec")
            t = part.time_sec.to_numpy(float)
            for metric, style, marker in (("reward_surprise", "-", "."),
                                           ("omission_surprise", ":", None)):
                if f"{metric}_mean" not in part:
                    continue
                mean = part[f"{metric}_mean"].to_numpy(float)
                sem = part[f"{metric}_sem"].fillna(0).to_numpy(float)
                axes[0, col].plot(t, mean, color=color, ls=style, marker=marker,
                                  ms=3, lw=1.7 if ref else 1.25)
                axes[0, col].fill_between(t, mean-sem, mean+sem, color=color, alpha=.07, lw=0)
            for row, (metric, _) in enumerate(row_metrics, 1):
                selected = (maps if metric == "map_js" else summary)
                selected = selected.loc[(selected["update"] == update) & np.isclose(selected.eta, eta)].sort_values("time_sec")
                mean = selected[f"{metric}_mean"].to_numpy(float)
                sem = selected[f"{metric}_sem"].fillna(0).to_numpy(float)
                time = selected.time_sec.to_numpy(float)
                axes[row, col].plot(time, mean, color=color, ls="--" if ref else "-", lw=1.8 if ref else 1.25)
                axes[row, col].fill_between(time, mean-sem, mean+sem, color=color, alpha=.09, lw=0)
        for row, ax in enumerate(axes[:, col]):
            ax.axvline(0, color=".55", ls=":", lw=.9)
            ax.grid(alpha=.17)
            if row == 5:
                ax.set_xlabel("Active seconds from evidence anchor")
    axes[0, 0].set_ylabel("Surprise\n(reward / omission)")
    axes[0, 0].set_ylim(-.025, 1.025)
    axes[1, 0].set_ylim(-.025, 1.025)
    for row, (_, label) in enumerate(row_metrics, 1):
        axes[row, 0].set_ylabel(label)
        if row >= 2:
            axes[row, 0].set_ylim(bottom=0.)
    handles = [Line2D([0], [0], color=".12" if np.isclose(e, reference_eta) else c,
                      ls="--" if np.isclose(e, reference_eta) else "-",
                      label=f"eta={e:g}" + (" (reference eta)" if np.isclose(e, reference_eta) else ""))
               for e, c in zip(etas, colors)]
    handles += [Line2D([0], [0], color=".4", marker=".", label="Reward surprise (actual releases)"),
                Line2D([0], [0], color=".4", ls=":", label="Omission surprise (eligible exposure)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .97),
               ncol=3, fontsize=9, frameon=False)
    gain_label = "gain fixed and physically matched" if mode == "fixed_alpha" else "gain profiled on the entire history"
    fig.suptitle(f"PH evidence-aligned chain: {gain_label}; source alpha={source_alpha_equivalent:g}", y=.995, fontsize=12)
    kind_label = "all reached evidence kinds" if anchor_kind is None else str(anchor_kind)
    fig.text(.5, .018,
             f"Anchor: {anchor}; reference: {reference_type}; {kind_label}. Same observations and anchors across columns.\n"
             f"Errors are relative to fixed physical gain and eta={reference_eta:g} within each formulation, not generating truth for new formulations.\n"
             "Reversals averaged within history, then mean ± SEM across streams. Reward surprise is conditional on releases; gaps are not zero surprise.\n"
             "Profiles are descriptive, not held-out fits. The reference-eta candidate can change gain when profiling; it need not have zero error.",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(.015, .09, .995, .925), h_pad=1.1, w_pad=1.2)
    return fig


def summary_tables(result, *, eta_low=0., eta_high=1., source_alpha_equivalent=None):
    """Cross-mode contrasts, retaining source gains and independent histories."""
    extremes = _table(result, "eta_extremes")
    extremes = extremes.loc[np.isclose(extremes.eta_low, eta_low) &
                            np.isclose(extremes.eta_high, eta_high)].copy()
    if source_alpha_equivalent is not None:
        extremes = extremes.loc[np.isclose(extremes.source_alpha_equivalent,
                                            source_alpha_equivalent)].copy()
    if extremes.empty:
        raise ValueError("The requested eta endpoint contrast is not available")
    metrics = [c for c in ("associability_rms", "effective_rate_rms",
               "value_difference_rms", "probability_rms", "transition_kl_total", "map_js") if c in extremes]
    source_keys = ["update", "source_alpha_equivalent", "mode"]
    by_source = _summary(extremes[source_keys + ["replicate"] + metrics], source_keys, metrics)
    within = extremes.groupby(["update", "mode", "replicate"], dropna=False)[metrics].mean().reset_index()
    pooled = _summary(within, ["update", "mode"], metrics)
    profiles = _table(result, "profiles")
    if source_alpha_equivalent is not None:
        profiles = profiles.loc[np.isclose(profiles.source_alpha_equivalent,
                                           source_alpha_equivalent)].copy()
    equivalent = "selected_alpha_equivalent"
    if equivalent not in profiles:
        raise ValueError("profiles must record selected_alpha_equivalent")
    keys = ["update", "source_alpha_equivalent", "mode", "eta"]
    profile = _summary(profiles[keys + ["replicate", equivalent]], keys, [equivalent])
    return {"per_history": extremes, "by_source": by_source,
            "within_replicate": within, "pooled": pooled, "profiles": profile}


def plot_updates(result, *, mode="fixed_alpha", source_alpha_equivalent=.5,
                 reference_type="jump", anchor="strong_evidence", anchor_kind=None,
                 candidate_etas=(0., .1, .5, 1.)):
    """Physical positive/negative update magnitudes; not belief-map divergence."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    summary = aggregate_chain(
        result, mode=mode, source_alpha_equivalent=source_alpha_equivalent,
        reference_type=reference_type, anchor=anchor, anchor_kind=anchor_kind,
        candidate_etas=candidate_etas)["summary"]
    metrics = (("positive_update_integral", "Positive field update\n(spatial integral)"),
               ("negative_update_integral", "Negative field update\n(spatial integral)"))
    if any(f"{metric}_mean" not in summary for metric, _ in metrics):
        raise ValueError("Aligned positive/negative physical update integrals are required")
    reference_eta = float(_table(result, "aligned").reference_eta.iloc[0])
    etas = np.asarray(candidate_etas, float)
    colors = plt.get_cmap("plasma")(np.linspace(.08, .85, len(etas)))
    fig, axes = plt.subplots(2, 3, figsize=(15., 6.8), sharex=True, sharey="row")
    for col, update in enumerate(_UPDATES):
        axes[0, col].set_title(_LABELS[update], fontsize=11)
        for eta, color in zip(etas, colors):
            reference = np.isclose(eta, reference_eta)
            color = ".12" if reference else color
            part = summary.loc[(summary["update"] == update) & np.isclose(summary.eta, eta)].sort_values("time_sec")
            for row, (metric, _) in enumerate(metrics):
                time = part.time_sec.to_numpy(float)
                mean = part[f"{metric}_mean"].to_numpy(float)
                sem = part[f"{metric}_sem"].fillna(0).to_numpy(float)
                axes[row, col].plot(time, mean, color=color, ls="--" if reference else "-", lw=1.5)
                axes[row, col].fill_between(time, mean-sem, mean+sem, color=color, alpha=.09, lw=0)
        for row, ax in enumerate(axes[:, col]):
            ax.axvline(0, color=".55", ls=":", lw=.9)
            ax.grid(alpha=.17)
            if row == 1:
                ax.set_xlabel("Active seconds from evidence anchor")
    for row, (_, label) in enumerate(metrics):
        axes[row, 0].set_ylabel(label + "\n(deg² / s per step)")
        # Shared axes must autoscale after every formulation has been drawn.
        axes[row, 0].set_ylim(bottom=0.)
    handles = [Line2D([0], [0], color=".12" if np.isclose(e, reference_eta) else c,
                      ls="--" if np.isclose(e, reference_eta) else "-", label=f"eta={e:g}")
               for e, c in zip(etas, colors)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95), ncol=len(etas), frameon=False)
    mode_label = "fixed physical gain" if mode == "fixed_alpha" else "gain profiled on the entire history"
    fig.suptitle(f"Evidence-aligned field updates: {mode_label}; source alpha={source_alpha_equivalent:g}", y=.995, fontsize=12)
    fig.text(.5, .02,
             "Spatial integral of the actual post-bound positive/negative field-change magnitude, averaged per native time step in each alignment bin.\n"
             "This includes eligibility and prediction error, unlike nominal gain × associability. It is not normalized belief-map change or reward calibration.\n"
             "Reversals averaged within history, then mean ± SEM across streams; discarded update mass at field bounds is reported separately.",
             ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout(rect=(.015, .14, .995, .87), h_pad=1.1, w_pad=1.2)
    return fig


def plot_summary(result, *, eta_low=0., eta_high=1., source_alpha_equivalent=None):
    """Endpoint separation and how gain profiling compensates eta changes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    tables = summary_tables(result, eta_low=eta_low, eta_high=eta_high,
                            source_alpha_equivalent=source_alpha_equivalent)
    pooled, profiles = tables["pooled"], tables["profiles"]
    fig, axes = plt.subplots(1, 3, figsize=(15., 4.8))
    update_colors = dict(zip(_UPDATES, (".35", "#007A78", "#AC4387")))
    for col, (metric, title) in enumerate((("transition_kl_total", "Conditional transition KL (nats/history)"),
                                          ("map_js", "Mean spatial-map JS divergence"))):
        for i, update in enumerate(_UPDATES):
            for mode, shift, marker in (("fixed_alpha", -.12, "o"), ("profiled_alpha", .12, "s")):
                row = pooled.loc[(pooled["update"] == update) & (pooled["mode"] == mode)]
                if row.empty:
                    continue
                axes[col].errorbar(i+shift, row[f"{metric}_mean"],
                                   yerr=row[f"{metric}_sem"].fillna(0), color=update_colors[update],
                                   marker=marker, ms=7, ls="none", capsize=3)
            points = pooled.loc[pooled["update"] == update].set_index("mode")
            if {"fixed_alpha", "profiled_alpha"}.issubset(points.index):
                axes[col].plot([i-.12, i+.12],
                               [points.loc["fixed_alpha", f"{metric}_mean"],
                                points.loc["profiled_alpha", f"{metric}_mean"]],
                               color=update_colors[update], alpha=.65, lw=1)
        axes[col].set_xticks(range(3), ["Legacy", "Rate local", "Rate shared"])
        axes[col].set_ylabel(title)
        axes[col].set_ylim(bottom=0.)
        axes[col].grid(axis="y", alpha=.18)
    gains = np.sort(profiles.source_alpha_equivalent.unique())
    linestyles = ("-", "--", ":", "-.")
    for update in _UPDATES:
        for gain, linestyle in zip(gains, (linestyles[i % len(linestyles)] for i in range(len(gains)))):
            part = profiles.loc[(profiles["update"] == update) &
                (profiles["mode"] == "profiled_alpha") &
                np.isclose(profiles.source_alpha_equivalent, gain)].sort_values("eta")
            mean = part.selected_alpha_equivalent_mean.to_numpy(float)
            sem = part.selected_alpha_equivalent_sem.fillna(0).to_numpy(float)
            x = part.eta.to_numpy(float)
            axes[2].plot(x, mean, color=update_colors[update], ls=linestyle, marker=".", lw=1.5)
            axes[2].fill_between(x, mean-sem, mean+sem, color=update_colors[update], alpha=.07, lw=0)
    axes[2].set(xlabel="Candidate eta", ylabel="Selected legacy-equivalent gain")
    axes[2].set_ylim(bottom=0.)
    axes[2].grid(alpha=.18)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([0], [0], color=".3", marker="o", ls="none", label="Gain fixed"),
               Line2D([0], [0], color=".3", marker="s", ls="none", label="Gain profiled")]
    handles += [Line2D([0], [0], color=update_colors[u], label=_LABELS[u]) for u in _UPDATES]
    handles += [Line2D([0], [0], color=".3", ls=linestyles[i % len(linestyles)],
                       label=f"Source alpha={g:g}") for i, g in enumerate(gains)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"Eta {eta_low:g} versus {eta_high:g}: separation and gain compensation", y=.995, fontsize=12)
    fig.text(.5, .018,
             "Equal source-gain weighting within each random stream; mean ± SEM across streams. Source gains are conditions, not extra independent replicates.\n"
             "Expected KL measures prediction separation, not observed fit improvement. All-history gain profiling is descriptive, not CV or parameter recovery.",
             ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout(rect=(.015, .13, .995, .80), w_pad=1.8)
    return fig
