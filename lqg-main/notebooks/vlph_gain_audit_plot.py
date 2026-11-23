"""Independent-stream displays for the PH spatial-gain mechanism audit.

This module consumes saved scalar tables only. No learner is run and no
behavioral readout is fitted. Expected conditional KL measures prediction
separation, not realized fit improvement or parameter recovery.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_CASE_LABELS = {
    "reversal_typical": "Typical SD; 12-s visits",
    "reversal_broad": "Broad SD; 12-s visits",
    "reversal_short_visits": "Typical SD; 1-s visits",
    "reversal_moving_sm3": "Moving targets; SM3 uncertainty",
}
_CASE_COLORS = ("#007F85", "#A94391", "#CF7224", "#3559A4", "#648D36")
_MODES = ("fixed_alpha", "profiled_alpha")
_MODE_LABELS = {"fixed_alpha": "Alpha held fixed", "profiled_alpha": "Alpha profiled"}
_MODE_COLORS = {"fixed_alpha": "#533582", "profiled_alpha": "#008D8A"}
_PROFILE_METRICS = (
    "selected_alpha", "reference_kl_total", "probability_rms", "associability_rms",
    "effective_gain_rms", "reward_increment_rms", "raw_map_rms", "map_js", "rate_rms",
    "delta_rms", "selected_alpha_at_boundary",
)


def _table(result, key):
    table = pd.DataFrame(result[key]).copy()
    if table.empty:
        raise ValueError(f"No {key!r} rows are available")
    return table


def _close(values, value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Selected numeric values must be finite")
    return np.isclose(np.asarray(values, float), value, rtol=1e-9, atol=1e-12)


def _summary(within, keys, metrics):
    if within.duplicated(keys + ["replicate"]).any():
        raise ValueError("Repeated observations must be collapsed within stream")
    grouped = within.groupby(keys, dropna=False)[metrics].agg(["mean", "std", "count"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()
    for metric in metrics:
        grouped[f"{metric}_sem"] = (grouped[f"{metric}_std"] /
                                      np.sqrt(grouped[f"{metric}_count"]))
    return grouped


def _select(table, *, reference_alpha=None, readout="recorded_clip", eta=None):
    use = table.readout == readout
    if reference_alpha is not None:
        use &= _close(table.reference_alpha, reference_alpha)
    if eta is not None:
        use &= _close(table.eta, eta)
    selected = table.loc[use].copy()
    if selected.empty:
        raise ValueError("No rows match the requested reference alpha, eta, or readout")
    return selected


def aggregate_profiles(result, *, reference_alpha=None, readout="recorded_clip", eta=None):
    """Per-case conditional contrasts; equal weight across independent streams."""
    table = _select(_table(result, "profiles"), reference_alpha=reference_alpha,
                    readout=readout, eta=eta)
    keys = ["case", "reference_alpha", "eta", "mode", "readout"]
    metrics = [metric for metric in _PROFILE_METRICS if metric in table]
    if not metrics:
        raise ValueError("profiles has no supported diagnostic metrics")
    within = table.groupby(keys + ["replicate"], dropna=False)[metrics].mean().reset_index()
    return {"within": within, "summary": _summary(within, keys, metrics)}


def aggregate_pairs(result, *, eta_low=.1, eta_high=1., readout="recorded_clip"):
    table = _table(result, "pairs")
    use = (_close(table.eta_low, eta_low) & _close(table.eta_high, eta_high)
           & (table.readout == readout))
    table = table.loc[use].copy()
    if table.empty:
        raise ValueError("No pair rows match the requested eta endpoints or readout")
    keys = ["case", "reference_alpha", "eta_low", "eta_high", "mode", "readout"]
    within = table.groupby(keys + ["replicate"], dropna=False)[["probability_rms"]].mean().reset_index()
    return {"within": within, "summary": _summary(within, keys, ["probability_rms"])}


def aggregate_credit(result):
    table = _table(result, "credit")
    metrics = ["mean_reward_overlap", "other_origin_fraction"]
    missing = sorted(set(["case", "replicate"] + metrics).difference(table.columns))
    if missing:
        raise ValueError(f"credit is missing columns: {missing}")
    within = table.groupby(["case", "replicate"], dropna=False)[metrics].mean().reset_index()
    return {"within": within, "summary": _summary(within, ["case"], metrics)}


def _cases(table):
    available = set(table["case"])
    return [name for name in _CASE_LABELS if name in available] + sorted(
        available.difference(_CASE_LABELS))


def _label(case):
    return _CASE_LABELS.get(case, case.replace("_", " "))


def _case_colors(cases):
    return {case: _CASE_COLORS[i % len(_CASE_COLORS)] for i, case in enumerate(cases)}


def _axes(ax, *, xlabel=None, ylabel=None):
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if ax.get_yscale() == "linear":
        ax.set_ylim(bottom=0.)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)


def _footer(fig, extra=""):
    fig.text(.5, .015,
             "Known behavioral readout; prescribed exposure and reward histories. "
             "Mean ± SEM across independent random streams.\n" + extra,
             ha="center", va="bottom", fontsize=8.2)


def _curve(ax, part, metric, *, color, marker="o", label=None):
    x = part.eta.to_numpy(float)
    y = part[f"{metric}_mean"].to_numpy(float)
    sem = part[f"{metric}_sem"].fillna(0).to_numpy(float)
    ax.plot(x, y, color=color, lw=1.4, marker=marker, ms=4, label=label)
    ax.fill_between(x, y-sem, y+sem, color=color, alpha=.1, lw=0)


def plot_eta_profiles(result, *, reference_alpha=.12943203646762824,
                      readout="recorded_clip", etas=None):
    """Expected separation from eta=.5 and all-history gain compensation."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = aggregate_profiles(result, reference_alpha=reference_alpha,
                                  readout=readout)["summary"]
    if etas is not None:
        values = np.atleast_1d(np.asarray(etas, float))
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("etas must contain finite values")
        use = np.zeros(len(summary), bool)
        for eta in values:
            if not _close(summary.eta, eta).any():
                raise ValueError(f"No profile eta={float(eta):g}")
            use |= _close(summary.eta, eta)
        summary = summary.loc[use].copy()
    cases = _cases(summary)
    colors = _case_colors(cases)
    metrics = (("reference_kl_total", "Expected transition KL\n(nats/history)"),
               ("probability_rms", "Transition-P RMS difference\n(raw probability)"),
               ("selected_alpha", "Selected physical alpha"))
    required = [metric for metric, _ in metrics if f"{metric}_mean" not in summary]
    if required:
        raise ValueError(f"profiles are missing required metrics: {required}")
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.), sharex=True, sharey="row")
    for column, mode in enumerate(_MODES):
        axes[0, column].set_title(_MODE_LABELS[mode])
        for case in cases:
            part = summary.loc[(summary["case"] == case) &
                               (summary["mode"] == mode)].sort_values("eta")
            if part.empty:
                continue
            for row, (metric, _) in enumerate(metrics):
                _curve(axes[row, column], part, metric, color=colors[case])
        for row, (_, ylabel) in enumerate(metrics):
            ax = axes[row, column]
            ax.axvline(.5, color=".55", ls=":", lw=.8)
            _axes(ax, xlabel="Candidate eta" if row == 2 else None,
                  ylabel=ylabel if column == 0 else None)
            ax.set_xlim(-.025, 1.025)
        axes[2, column].axhline(reference_alpha, color=".35", ls="--", lw=.9)
    handles = [Line2D([0], [0], color=colors[case], marker="o", label=_label(case))
               for case in cases]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96),
               ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle(f"PH eta sensitivity; reference alpha={float(reference_alpha):.4g}; {readout}", y=.993)
    _footer(fig, "Reference is eta=0.5 with the indicated fixed alpha. Profiles optimize alpha on the same entire history, not held-out recovery.\n"
                  "KL is expected conditional prediction separation, not observed fit improvement; the bottom dashed line is the reference alpha.")
    fig.tight_layout(rect=(.015, .09, .995, .91), h_pad=1.15, w_pad=1.1)
    return fig


def plot_gain_comparison(result, *, eta_low=.1, eta_high=1., readout="recorded_clip"):
    """Pairwise eta separation across fixed reference gains, by exposure case."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = aggregate_pairs(result, eta_low=eta_low, eta_high=eta_high,
                               readout=readout)["summary"]
    cases = _cases(summary)
    rows = int(np.ceil(len(cases)/2))
    fig, axes = plt.subplots(rows, 2, figsize=(12.5, 3.2*rows+1.1), squeeze=False,
                             sharex=True, sharey=True)
    for ax, case in zip(axes.flat, cases):
        for mode, marker in zip(_MODES, ("o", "s")):
            part = summary.loc[(summary["case"] == case) &
                               (summary["mode"] == mode)].sort_values("reference_alpha")
            x = part.reference_alpha.to_numpy(float)
            y = part.probability_rms_mean.to_numpy(float)
            sem = part.probability_rms_sem.fillna(0).to_numpy(float)
            ax.errorbar(x, y, yerr=sem, color=_MODE_COLORS[mode], marker=marker,
                        lw=1.4, capsize=3, ms=5)
        ax.set_title(_label(case), fontsize=10)
        _axes(ax, xlabel="Reference physical alpha",
              ylabel="Pairwise transition-P RMS\n(raw probability)")
        gains = np.sort(summary.reference_alpha.unique())
        ax.set_xticks(gains, [f"{g:.3g}" for g in gains])
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    handles = [Line2D([0], [0], color=_MODE_COLORS[mode], marker=marker,
                      label=_MODE_LABELS[mode]) for mode, marker in zip(_MODES, ("o", "s"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955),
               ncol=2, frameon=False)
    fig.suptitle(f"Eta {eta_low:g} versus {eta_high:g}: does gain affect separation? {readout}", y=.993)
    _footer(fig, "Profiled curves compare each eta's independently selected alpha; this is prediction separation, not a recovery success rate.")
    fig.tight_layout(rect=(.015, .10, .995, .90), h_pad=1.2, w_pad=1.4)
    return fig


def plot_readout_comparison(result, *, mode="fixed_alpha", eta_low=.1, eta_high=1.):
    """Paired readouts of identical learned fields, not a learning/fit comparison."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if mode not in _MODES:
        raise ValueError("mode must be 'fixed_alpha' or 'profiled_alpha'")
    readouts = ("recorded_clip", "unclipped")
    summaries = []
    for readout in readouts:
        table = aggregate_pairs(result, eta_low=eta_low, eta_high=eta_high,
                                 readout=readout)["summary"]
        table = table.loc[table["mode"] == mode].copy()
        if table.empty:
            raise ValueError(f"No pair rows match mode={mode!r}, readout={readout!r}")
        summaries.append(table)
    summary = pd.concat(summaries, ignore_index=True)
    centers = summary.probability_rms_mean.to_numpy(float)
    finite = np.isfinite(centers)
    logarithmic = finite.all() and (centers > 0).all()
    cases = _cases(summary)
    rows = int(np.ceil(len(cases)/2))
    fig, axes = plt.subplots(rows, 2, figsize=(12.5, 3.3*rows+1.1), squeeze=False,
                             sharex=True, sharey=True)
    colors = {"recorded_clip": "#644091", "unclipped": "#D05A29"}
    names = {"recorded_clip": "Recorded clipping", "unclipped": "Unclipped counterfactual"}
    for ax, case in zip(axes.flat, cases):
        for readout, marker in zip(readouts, ("o", "s")):
            part = summary.loc[(summary["case"] == case) &
                               (summary["readout"] == readout)].sort_values("reference_alpha")
            ax.errorbar(part.reference_alpha.to_numpy(float),
                        part.probability_rms_mean.to_numpy(float),
                        yerr=part.probability_rms_sem.fillna(0).to_numpy(float),
                        color=colors[readout], marker=marker, lw=1.4, capsize=3, ms=5)
        ax.set_title(_label(case), fontsize=10)
        _axes(ax, xlabel="Reference physical alpha",
              ylabel="Pairwise transition-P RMS\n(raw probability" +
                     ("; log scale)" if logarithmic else ")"))
        if logarithmic:
            ax.set_yscale("log")
        gains = np.sort(summary.reference_alpha.unique())
        ax.set_xticks(gains, [f"{gain:.3g}" for gain in gains])
    if logarithmic:
        sems = summary.probability_rms_sem.fillna(0).to_numpy(float)
        # Shared limits retain every positive mean and upper uncertainty bar.
        axes.flat[0].set_ylim(float(centers.min())*.5,
                              float(np.max(centers+sems))*2.)
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    handles = [Line2D([0], [0], color=colors[readout], marker=marker,
                      label=names[readout]) for readout, marker in zip(readouts, ("o", "s"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955),
               ncol=2, frameon=False)
    fig.suptitle(f"Does readout clipping hide eta {eta_low:g} versus {eta_high:g}? {_MODE_LABELS[mode]}", y=.993)
    _footer(fig, "Paired readouts use the same learned fields. Removing clipping is not a learner change, improved fit, or recovery result.\n"
                  + ("Shared logarithmic y axis; values remain raw probability differences, not percentages."
                     if logarithmic else "Linear scale retained because at least one saved mean is zero or undefined; no values are discarded."))
    fig.tight_layout(rect=(.015, .105, .995, .90), h_pad=1.2, w_pad=1.4)
    return fig


def plot_credit(result):
    """Credit strength and cross-origin contribution, without alpha/eta scaling."""
    import matplotlib.pyplot as plt

    summary = aggregate_credit(result)["summary"]
    cases = _cases(summary)
    colors = _case_colors(cases)
    ordered = summary.set_index("case").reindex(cases)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    for ax, metric, ylabel in (
        (axes[0], "mean_reward_overlap", "Mean reward-time spatial overlap\n(q · E)"),
        (axes[1], "other_origin_fraction", "Eligibility fraction from\nother target origin"),
    ):
        for i, case in enumerate(cases):
            row = ordered.loc[case]
            sem = row[f"{metric}_sem"]
            ax.errorbar(i, row[f"{metric}_mean"], yerr=0. if pd.isna(sem) else sem,
                        color=colors[case], marker="o", ms=7, ls="none", capsize=3)
        ax.set_xticks(range(len(cases)), [_label(case) for case in cases],
                      rotation=23, ha="right", fontsize=8.5)
        _axes(ax, ylabel=ylabel)
    axes[1].set_ylim(0., 1.)
    fig.suptitle("Spatial credit audit: overlap and eligibility origin", y=.985)
    _footer(fig, "Credit statistics are properties of the common exposure/reward history, not extra alpha/eta replicates.")
    fig.tight_layout(rect=(.015, .12, .995, .92), w_pad=2.)
    return fig


def plot_chain(result, *, reference_alpha=.12943203646762824, eta=.1,
               readout="recorded_clip"):
    """Absolute differences at successive stages; each panel retains its units."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = aggregate_profiles(result, reference_alpha=reference_alpha,
                                  readout=readout, eta=eta)["summary"]
    cases = _cases(summary)
    metrics = (
        ("associability_rms", "Associability RMS difference\n(a units)"),
        ("effective_gain_rms", "Effective-gain RMS difference\n(physical alpha × a)"),
        ("reward_increment_rms", "Reward-increment RMS difference\n(rewards/s)"),
        ("raw_map_rms", "Raw-field RMS difference\n(rewards/s)"),
        ("map_js", "Normalized-map JS divergence\n(nats)"),
        ("probability_rms", "Transition-P RMS difference\n(raw probability)"),
    )
    missing = [metric for metric, _ in metrics if f"{metric}_mean" not in summary]
    if missing:
        raise ValueError(f"profiles are missing chain metrics: {missing}")
    fig, axes = plt.subplots(2, 3, figsize=(15., 9.))
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        for mode, offset, marker in zip(_MODES, (-.11, .11), ("o", "s")):
            part = summary.loc[summary["mode"] == mode].set_index("case").reindex(cases)
            y = part[f"{metric}_mean"].to_numpy(float)
            sem = part[f"{metric}_sem"].fillna(0).to_numpy(float)
            ax.errorbar(np.arange(len(cases))+offset, y, yerr=sem,
                        color=_MODE_COLORS[mode], marker=marker, ms=5,
                        ls="none", capsize=2.5)
        ax.set_xticks(range(len(cases)), [_label(case) for case in cases],
                      rotation=25, ha="right", fontsize=8)
        _axes(ax, ylabel=ylabel)
    handles = [Line2D([0], [0], color=_MODE_COLORS[mode], marker=marker,
                      ls="none", label=_MODE_LABELS[mode])
               for mode, marker in zip(_MODES, ("o", "s"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .965),
               ncol=2, frameon=False)
    fig.suptitle(f"Eta {eta:g} versus reference eta=0.5: mechanism chain; alpha={float(reference_alpha):.4g}; {readout}", y=.995)
    _footer(fig, "These are absolute differences with different units—not dimensionless attenuation ratios or causal contributions.\n"
                  "All-history alpha profiling may compensate changes in associability; no behavioral readout is refitted.")
    fig.tight_layout(rect=(.015, .10, .995, .92), h_pad=1.6, w_pad=1.9)
    return fig
