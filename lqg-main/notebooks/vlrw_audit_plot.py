"""Saved-result figures for the controlled, associability-fixed RW audit.

No simulator or learner is called here. Count calibration is pooled within
each independent random stream before calculating mean and SEM across streams.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_LABELS = {
    "single_low": "Stationary low rate",
    "single_high": "Stationary high rate",
    "reversal_sharp": "Sensory SD 0.1 deg; 12-s visits",
    "reversal_typical": "Sensory SD 0.7 deg; 12-s visits",
    "reversal_broad": "Sensory SD 1.5 deg; 12-s visits",
    "reversal_short_visits": "Sensory SD 0.7 deg; 1-s visits",
    "reversal_trial_resets": "1-s visits; 18-s trial resets",
    "reversal_moving_fixed_sd": "Moving SM3 means; fixed SD 0.7 deg",
    "reversal_moving_sm3": "Moving targets; SM3 sensory uncertainty",
}
_REVERSALS = tuple(name for name in _LABELS if name.startswith("reversal_"))
_UPDATE_LABELS = {
    "rate_shared": "Shared prediction error",
    "rate_local": "Local prediction error",
}
_SITE_COLORS = {"left": "#E67E22", "right": "#2477B4"}


def _table(result, key, update):
    table = pd.DataFrame(result[key]).copy()
    if update not in _UPDATE_LABELS:
        raise ValueError("update must be 'rate_shared' or 'rate_local'")
    if table.empty or "update" not in table:
        raise ValueError(f"No {key!r} rows are available")
    table = table.loc[table["update"] == update].copy()
    if table.empty:
        raise ValueError(f"No {key!r} rows match update={update!r}")
    return table


def _gain_mask(values, gain):
    """Do not silently combine neighboring gains or zero with a small gain."""
    gain = float(gain)
    if not np.isfinite(gain):
        raise ValueError("gain must be finite")
    return np.isclose(np.asarray(values, float), gain, rtol=1e-9, atol=1e-12)


def _mean_sem(within, keys, metrics):
    if within.duplicated(keys + ["replicate"]).any():
        raise ValueError("Repeated observations must be collapsed within stream")
    grouped = within.groupby(keys, dropna=False)[metrics].agg(
        ["mean", "std", "count"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()
    for metric in metrics:
        grouped[f"{metric}_sem"] = (grouped[f"{metric}_std"] /
                                      np.sqrt(grouped[f"{metric}_count"]))
    return grouped


def _rate(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, float), np.asarray(denominator, float))
    return np.divide(numerator, denominator,
                     out=np.full(numerator.shape, np.nan), where=denominator > 0)


def aggregate_curves(result, *, update="rate_shared"):
    """Pool expected/observed counts by exposure, then equal-weight streams.

    Every site remains separate, including a saved 'all' scope. The 'all' rows
    must not be added to the rows they already summarize.
    """
    table = _table(result, "curves", update)
    keys = ["case", "update", "gain", "time_sec", "phase", "site"]
    required = keys + ["replicate", "eligible_sec", "n_rewards",
                       "true_expected_count", "predicted_count"]
    missing = sorted(set(required).difference(table.columns))
    if missing:
        raise ValueError(f"curves are missing columns: {missing}")
    within = table.groupby(keys + ["replicate"], dropna=False)[
        ["eligible_sec", "n_rewards", "true_expected_count", "predicted_count"]
    ].sum(min_count=1).reset_index()
    for metric, count in (("true_rate", "true_expected_count"),
                          ("predicted_rate", "predicted_count"),
                          ("observed_rate", "n_rewards")):
        within[metric] = _rate(within[count], within.eligible_sec)
    metrics = ["true_rate", "predicted_rate", "observed_rate"]
    return {"within": within, "summary": _mean_sem(within, keys, metrics)}


def aggregate_probes(result, *, update="rate_shared", gain=None):
    """Average repeated snapshots within stream, never treating them as seeds."""
    table = _table(result, "probes", update)
    if gain is not None:
        table = table.loc[_gain_mask(table.gain, gain)].copy()
        if table.empty:
            raise ValueError(f"No probes match gain={float(gain):g}")
    keys = ["case", "update", "gain", "time_sec", "phase", "site"]
    metrics = ["true_rate", "predicted_rate"]
    within = table.groupby(keys + ["replicate"], dropna=False)[metrics].mean().reset_index()
    return {"within": within, "summary": _mean_sem(within, keys, metrics)}


def aggregate_summary(result, *, update="rate_shared"):
    table = _table(result, "summary", update)
    keys = ["case", "update", "gain", "phase", "site"]
    metrics = [name for name in (
        "true_rate", "predicted_rate", "observed_rate", "rmse",
        "tail_true_rate", "tail_predicted_rate", "mean_overlap", "local_gain",
        "local_tau_proxy_sec", "clipped_update_l1") if name in table]
    if not metrics:
        raise ValueError("summary has no supported diagnostic metrics")
    within = table.groupby(keys + ["replicate"], dropna=False)[metrics].mean().reset_index()
    return {"within": within, "summary": _mean_sem(within, keys, metrics)}


def _scope_all(table, keys):
    """Select saved all-scope rows, or retain non-overlapping site rows."""
    groups = table.groupby(keys, dropna=False, sort=False)
    parts = []
    for _, group in groups:
        combined = group.loc[group.site == "all"]
        parts.append(combined if len(combined) else group)
    return pd.concat(parts, ignore_index=True) if parts else table.iloc[:0].copy()


def _reversal_time(result):
    options = result.get("options", result.get("settings", {}))
    options = options.get("options", options)
    for key in ("reversal_time_sec", "reversal_sec"):
        if key in options:
            return float(options[key])
    if "duration_sec" in options:
        return float(options["duration_sec"]) / 2.
    raise ValueError("options must record reversal_time_sec, reversal_sec, or duration_sec")


def _format_axes(ax, xlabel, ylabel=None):
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(bottom=0.)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)


def _footer(fig, extra=""):
    fig.text(.5, .018,
             "Associability fixed at a=1: no PH modulation and no parameter fitting. "
             "Mean ± SEM across independent reward streams.\n" + extra,
             ha="center", va="bottom", fontsize=8.5)


def plot_stationary(result, *, update="rate_shared"):
    """Known versus learned stationary rates at each tested physical gain."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    raw = _table(result, "curves", update)
    selected = raw.loc[raw["case"].isin(("single_low", "single_high"))].copy()
    if selected.empty:
        raise ValueError("No stationary low/high audit cases are available")
    selected = _scope_all(selected, ["case", "gain", "replicate", "time_sec", "phase"])
    # Site rows are disjoint if an all-scope row is not provided.
    selected["site"] = "all"
    summary = aggregate_curves({"curves": selected}, update=update)["summary"]
    gains = np.sort(summary.gain.unique())
    colors = plt.get_cmap("Purples")(np.linspace(.45, .9, len(gains)))
    fig, axes = plt.subplots(1, 2, figsize=(12., 4.5), sharey=True)
    for ax, case in zip(axes, ("single_low", "single_high")):
        available = summary.loc[summary["case"] == case]
        ax.set_title(_LABELS[case])
        if available.empty:
            ax.text(.5, .5, "Case unavailable", ha="center", transform=ax.transAxes)
        for gain, color in zip(gains, colors):
            part = available.loc[_gain_mask(available.gain, gain)].sort_values("time_sec")
            if part.empty:
                continue
            x = part.time_sec.to_numpy(float)
            y = part.predicted_rate_mean.to_numpy(float)
            sem = part.predicted_rate_sem.fillna(0).to_numpy(float)
            ax.plot(x, y, color=color, lw=1.7)
            ax.fill_between(x, y-sem, y+sem, color=color, alpha=.12, lw=0)
        truth = available.groupby("time_sec", as_index=False).true_rate_mean.mean()
        ax.plot(truth.time_sec, truth.true_rate_mean, color=".15", ls="--", lw=1.5)
        _format_axes(ax, "Active time (s)")
    axes[0].set_ylabel("Expected reward rate (rewards/s)")
    handles = [Line2D([0], [0], color=color, label=f"Physical gain {gain:.3g}")
               for gain, color in zip(gains, colors)]
    handles += [Line2D([0], [0], color=".15", ls="--", label="Known generating rate")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91),
               ncol=min(len(handles), 4), frameon=False, fontsize=8.5)
    fig.suptitle(f"Underlying RW calibration: {_UPDATE_LABELS[update]}", y=.99)
    _footer(fig, "Rates are expected counts / eligible exposure within each stream; sampling noise is not a change in the true rate.")
    fig.tight_layout(rect=(.01, .12, .995, .82), w_pad=1.5)
    return fig


def plot_reversals(result, *, update="rate_shared", gain=.12943203646762825):
    """Point-probe predictions at the old/new locations around a reversal."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = aggregate_probes(result, update=update, gain=gain)["summary"]
    names = set(summary["case"])
    available = [case for case in _REVERSALS if case in names]
    available += sorted(case for case in names.difference(_REVERSALS)
                        if case.startswith("reversal_"))
    if not available:
        raise ValueError("No reversal audit cases match the requested update/gain")
    columns = 2
    rows = int(np.ceil(len(available) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13., 3.05*rows+1.),
                             squeeze=False, sharex=True, sharey=True)
    reversal = _reversal_time(result)
    for ax, case in zip(axes.flat, available):
        for site in ("left", "right"):
            part = summary.loc[(summary["case"] == case) &
                               (summary.site == site)].sort_values("time_sec")
            if part.empty:
                continue
            x = part.time_sec.to_numpy(float)-reversal
            y = part.predicted_rate_mean.to_numpy(float)
            sem = part.predicted_rate_sem.fillna(0).to_numpy(float)
            ax.plot(x, y, color=_SITE_COLORS[site], lw=1.5)
            ax.fill_between(x, y-sem, y+sem, color=_SITE_COLORS[site], alpha=.12, lw=0)
            ax.plot(x, part.true_rate_mean, color=_SITE_COLORS[site], ls="--", lw=1.1)
        ax.axvline(0, color=".4", ls=":", lw=1.)
        ax.set_title(_LABELS.get(case, case.replace("_", " ")), fontsize=10)
        _format_axes(ax, "Active seconds from reward-rate reversal", "Probe rate (rewards/s)")
        # The unused bottom-right panel must not hide every right-column tick label.
        ax.tick_params(axis="x", labelbottom=True)
    for ax in list(axes.flat)[len(available):]:
        ax.set_visible(False)
    handles = [Line2D([0], [0], color=color, label=f"{site.title()} location")
               for site, color in _SITE_COLORS.items()]
    handles += [Line2D([0], [0], color=".25", label="Learned expectation"),
                Line2D([0], [0], color=".25", ls="--", label="Known probe rate")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955),
               ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"RW reversal adaptation: {_UPDATE_LABELS[update]}; physical gain={float(gain):.4g}", y=.992)
    _footer(fig, "Probe estimates measure the same fixed locations throughout; they are not the rate of the currently visited target.")
    fig.tight_layout(rect=(.01, .08, .995, .91), h_pad=1.1, w_pad=1.5)
    return fig


def _gain_diagnostics(result, update):
    table = _table(result, "summary", update)
    table = table.loc[table.phase == "after"].copy()
    if table.empty:
        raise ValueError("Post-reversal ('after') summary rows are required")
    needed = {"mean_overlap", "local_gain", "local_tau_proxy_sec",
              "tail_true_rate", "tail_predicted_rate"}
    missing = sorted(needed.difference(table.columns))
    if missing:
        raise ValueError(f"summary is missing gain diagnostics: {missing}")
    # Errors at distinct sites should be squared before sites are averaged.
    table["tail_squared_error"] = (
        table.tail_predicted_rate-table.tail_true_rate)**2
    keys = ["case", "update", "gain", "replicate"]
    pooled = _scope_all(table, keys)
    within = pooled.groupby(keys, as_index=False)[[
        "mean_overlap", "local_gain", "local_tau_proxy_sec"]].mean()
    # Use separate visited-target slices for accuracy: averaging signed errors
    # across left/right before squaring could conceal a missed rate contrast.
    errors = []
    for _, group in table.groupby(keys, dropna=False, sort=False):
        sites = group.loc[group.site.isin(("left", "right"))]
        errors.append(sites if len(sites) else group.loc[group.site == "all"])
    errors = pd.concat(errors, ignore_index=True)
    errors = errors.groupby(keys + ["site"], as_index=False).tail_squared_error.mean()
    errors = errors.groupby(keys, as_index=False).tail_squared_error.mean()
    errors["tail_rmse"] = np.sqrt(errors.pop("tail_squared_error"))
    within = within.merge(errors, on=keys, validate="one_to_one")
    metrics = ["mean_overlap", "local_gain", "local_tau_proxy_sec", "tail_rmse"]
    return {"within": within,
            "summary": _mean_sem(within, keys[:-1], metrics)}


def plot_gain_summary(result, *, update="rate_shared"):
    """Separate spatial overlap, gain ceiling, time proxy, and final accuracy."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = _gain_diagnostics(result, update)["summary"]
    cases = [case for case in _LABELS if case in set(summary["case"])]
    gains = np.sort(summary.gain.unique())
    colors = plt.get_cmap("Purples")(np.linspace(.45, .9, len(gains)))
    metrics = (
        ("mean_overlap", "Spatial overlap q · E"),
        ("local_gain", "Local gain: alpha × q · E (1/s)"),
        ("local_tau_proxy_sec", "Local time-constant proxy (s)"),
        ("tail_rmse", "Tail site-mean rate RMSE (rewards/s)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14., 9.))
    offsets = np.linspace(-.23, .23, len(gains)) if len(gains) > 1 else [0.]
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        for gain, color, offset in zip(gains, colors, offsets):
            part = summary.loc[_gain_mask(summary.gain, gain)].set_index("case").reindex(cases)
            y = part[f"{metric}_mean"].to_numpy(float)
            sem = part[f"{metric}_sem"].fillna(0).to_numpy(float)
            ax.errorbar(np.arange(len(cases))+offset, y, yerr=sem, color=color,
                        marker="o", ls="none", ms=5, capsize=2.5)
        ax.set_xticks(np.arange(len(cases)), [_LABELS[c].replace("; ", "\n")
                                             for c in cases], rotation=27, ha="right", fontsize=8)
        _format_axes(ax, "", ylabel)
        if metric == "local_tau_proxy_sec":
            # Avoid treating the linear stationary-cue proxy as a measured fit.
            ax.set_title("Proxy, not a fitted empirical time constant", fontsize=9)
    handles = [Line2D([0], [0], color=color, marker="o", ls="none",
                      label=f"Physical gain {gain:.3g}") for gain, color in zip(gains, colors)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96),
               ncol=len(handles), frameon=False)
    fig.suptitle(f"What limits underlying RW learning? {_UPDATE_LABELS[update]}", y=.995)
    _footer(fig, "Each point summarizes the second phase. Tail error uses separate visited-site mean rates, then averages within stream before streams.\n"
                  "The local proxy does not include visit frequency, moving-target history, or cross-location interference.")
    fig.tight_layout(rect=(.015, .105, .995, .92), h_pad=1.6, w_pad=1.8)
    return fig
