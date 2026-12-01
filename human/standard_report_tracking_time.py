"""Summarize native tracking choices in elapsed-time bins within GO."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .standard_report_directions import _flag, _geometry
else:
    from standard_report_directions import _flag, _geometry


TRIAL_KEYS = ["trialIndex", "sessionIndex", "originalTrialIndex",
              "background", "visibility", "coherence"]
CONDITIONS = ["background", "visibility", "coherence"]
OUTCOMES = {
    "nearer": ("nTrackingEligible", "nTrackCloser"),
    "left": ("nTrackLeftEligible", "nTrackLeft"),
    "up": ("nTrackUpEligible", "nTrackUp"),
}
BIN_WIDTH_SEC = 2.0
MIN_FINAL_BIN_SEC = 0.5


def _recorded_step_onsets(bundle):
    """Use the original recording index and trial index to bind logged GO times."""
    rows, sources = [], []
    for index, session in enumerate(bundle.get("sessions", []), 1):
        if not session.get("timing_dir"):
            continue
        directory = Path(session["timing_dir"])
        path = directory / "target_first_onsets.csv"
        summary_path = directory / "timing_summary.json"
        if not path.is_file() or not summary_path.is_file():
            continue
        with summary_path.open(encoding="utf-8-sig") as f:
            summary = json.load(f)
        if summary["provenance"]["rawSha256"] != session["raw_sha256"]:
            raise ValueError("Tracking-time timing source differs from the recording")
        table = pd.read_csv(path, usecols=["trialIndex", "step", "firstGoOnsetFromGoSec",
                                           "completedScoredMain"], float_precision="round_trip")
        table = table.loc[_flag(table.completedScoredMain)].drop(columns="completedScoredMain")
        table = table.rename(columns={"trialIndex": "originalTrialIndex"})
        table["sessionIndex"] = index
        rows.append(table)
        sources.extend([str(path), str(summary_path)])
    return (pd.concat(rows, ignore_index=True) if rows else None), sources


def _bin_edges(last_onset):
    full_bins, tail = divmod(float(last_onset), BIN_WIDTH_SEC)
    # Keep a tiny end-of-trial remainder in the preceding bin.
    n_bins = int(full_bins) + (tail >= MIN_FINAL_BIN_SEC or full_bins == 0)
    edges = np.arange(int(n_bins) + 1) * BIN_WIDTH_SEC
    # Round a measured final endpoint up to a tenth, preserving inclusive coverage.
    edges[-1] = max(float(np.ceil(last_onset * 10) / 10), .1)
    return edges


def _binned_trials(steps, geometry, onsets):
    """Keep all requested trials at every bin, including undefined fractions."""
    joined = steps.merge(geometry, on=["trialIndex", "step"], how="left",
                         validate="one_to_one")
    if joined[["Left", "Up"]].isna().any().any():
        raise ValueError("Tracking-time steps do not match frozen target geometry")
    joined = joined.merge(onsets, on=["sessionIndex", "originalTrialIndex", "step"],
                          how="left", validate="one_to_one")
    timed = np.isfinite(joined.firstGoOnsetFromGoSec)
    n_missing = int(joined.loc[~timed, "nNativeSamples"].sum())
    observed = timed & joined.nNativeSamples.gt(0)
    if not observed.any():
        return None, None, n_missing
    rows = joined.loc[observed].copy()
    elapsed = rows.firstGoOnsetFromGoSec.clip(lower=0)
    edges = _bin_edges(elapsed.max())
    rows["bin"] = np.clip(np.searchsorted(edges, elapsed, side="right") - 1, 0, len(edges) - 2)
    with_tracking = _flag(rows.scoreMask) & ~_flag(rows.tiedMAP) & rows.state.isin([1, 2])
    for direction in ("Left", "Up"):
        eligible = with_tracking & rows[direction].ne(0)
        rows[f"nTrack{direction}Eligible"] = rows.nValidNativeSamples.where(eligible, 0)
        rows[f"nTrack{direction}"] = rows.nValidNativeSamples.where(
            eligible & rows.state.eq(rows[direction]), 0)
    count_fields = [field for pair in OUTCOMES.values() for field in pair]
    by_trial = (rows.groupby(["trialIndex", "bin"], sort=False)[count_fields]
                .sum().reset_index())
    requested = steps[TRIAL_KEYS].drop_duplicates()
    if requested.trialIndex.duplicated().any():
        raise ValueError("A tracking-time trial has inconsistent recording or condition labels")
    all_bins = pd.DataFrame({"bin": np.arange(len(edges) - 1),
                             "binStartSec": edges[:-1], "binEndSec": edges[1:]})
    requested = requested.merge(all_bins, how="cross")
    by_trial = requested.merge(by_trial, on=["trialIndex", "bin"], how="left", validate="one_to_one")
    by_trial[count_fields] = by_trial[count_fields].fillna(0).astype(int)
    for name, (denominator, numerator) in OUTCOMES.items():
        by_trial[f"{name}Fraction"] = by_trial[numerator] / by_trial[denominator].where(
            by_trial[denominator].gt(0))
    return by_trial, edges, n_missing


def _condition_bins(by_trial, trial_bootstrap):
    summary = []
    groups = list(by_trial.groupby(CONDITIONS))
    groups.sort(key=lambda x: (x[0][0] == -1, x[0][0], x[0][2], x[0][1]))
    for group_index, (conditions, group) in enumerate(groups):
        for (bin_index, start, end), values in group.groupby(["bin", "binStartSec", "binEndSec"]):
            # Reuse the same ordered trial IDs and seed across bins and metrics.
            values = values.sort_values("trialIndex")
            for metric, (denominator, numerator) in OUTCOMES.items():
                estimate = trial_bootstrap(values[f"{metric}Fraction"], group_index=group_index)
                summary.append(dict(zip(CONDITIONS, conditions), groupIndex=group_index,
                                    bin=bin_index, binStartSec=start, binEndSec=end,
                                    metric=metric, **estimate, denominatorCount=int(values[denominator].sum()),
                                    numeratorCount=int(values[numerator].sum())))
    return pd.DataFrame(summary)


def _plot(summary, edges, path):
    titles = {"nearer": "Track the target nearer reward",
              "left": "Track the currently left target",
              "up": "Track the currently upper target"}
    palette = ["#13717c", "#956019", "#6e4c9b", "#bd4d65", "#43658d", "#477944"]
    common_background = summary[summary.background != -1].background.nunique() <= 1
    common_coherence = summary.coherence.nunique() <= 1
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.7), sharex=True)
    for ax, (metric, title) in zip(axes, titles.items()):
        ax.axhline(.5, color="#8295a0", linewidth=.9, linestyle=":", zorder=0)
        ax.set_title(title, loc="left", fontsize=12, weight="semibold", color="#213d4b")
        ax.set_ylim(-.03, 1.03)
        ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
        ax.grid(axis="x", color="#e8edf0", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        for index, values in summary[summary.metric == metric].groupby("groupIndex", sort=False):
            values = values.sort_values("bin")
            ctl = values.background.iloc[0] == -1
            color = "#687c85" if ctl else palette[index % len(palette)]
            label = "No background" if ctl else f"Visibility {values.visibility.iloc[0]:g}"
            if not ctl and not common_background:
                label += f" · background {values.background.iloc[0]:g}"
            if not common_coherence:
                label += f" · coherence {values.coherence.iloc[0]:g}"
            center = (values.binStartSec.to_numpy() + values.binEndSec.to_numpy()) / 2
            ax.fill_between(center, values.lower95, values.upper95, color=color, alpha=.10, linewidth=0)
            ax.plot(center, values["mean"], color=color, linestyle="--" if ctl else "-",
                    marker="o", linewidth=1.5, markersize=3.6, label=label)
    axes[-1].set_xlabel("Seconds since saved GO", color="#213d4b")
    axes[-1].set_xticks(np.arange(0, edges[-1] + .001, BIN_WIDTH_SEC))
    axes[-1].set_xlim(edges[0], edges[-1])
    fig.supylabel("Equal-trial mean choice fraction", color="#213d4b")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)),
               frameon=False, fontsize=9, columnspacing=1.5)
    fig.tight_layout(rect=(.025, 0, 1, .91), h_pad=.85)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_tracking_time_panel(bundle, steps, output, trial_bootstrap):
    """Build a plot/page plus per-trial and condition counts from frozen exports."""
    onsets, sources = _recorded_step_onsets(bundle)
    input_file = bundle.get("sm3", {}).get("input_file")
    if onsets is None or not input_file:
        return dict(page=None, metrics=dict(available=False), source_files=sources)
    by_trial, edges, missing = _binned_trials(steps, _geometry(input_file), onsets)
    sources.append(str(input_file))
    if by_trial is None:
        return dict(page=None, metrics=dict(available=False, nativeSamplesWithoutOnset=missing),
                    source_files=sources)
    output = Path(output)
    figure = Path("figures") / "behavior_tracking_time.png"
    (output / figure.parent).mkdir(parents=True, exist_ok=True)
    summary = _condition_bins(by_trial, trial_bootstrap)
    by_trial.to_csv(output / "behavior_tracking_time_trials.csv", index=False)
    summary.to_csv(output / "behavior_tracking_time_summary.csv", index=False)
    _plot(summary, edges, output / figure)
    notes = " Each target step contributes all of its sample counts to the bin of its first logged GO display onset."
    if missing:
        notes += f" {missing:,} native samples had no matching logged GO onset and were omitted."
    page = dict(title="Tracking choices over time", figure=figure.as_posix(), figure_height=410,
                caption="Points give equal weight to trials with eligible tracking samples in each bin. "
                        "Shaded intervals show pointwise 95% whole-trial bootstrap intervals. "
                        "The dotted line marks a 0.5 reference.",
                paragraphs=[
                    "Each bin estimates the fraction of native tracking samples spent on the target "
                    "currently nearer reward, farther left, or higher on screen. Target ordering is "
                    "evaluated at the displayed step. Equal positions or distances leave that choice undefined.",
                    "Time zero is the saved GO timestamp. Bins are two seconds wide, with a short final "
                    "remainder joined to the preceding bin." + notes,
                ])
    metrics = dict(available=True, nativeSamplesWithoutOnset=missing, binEdgesSec=edges.tolist(),
                   nTrialBins=len(by_trial),
                   conditionSummary="behavior_tracking_time_summary.csv",
                   trialCounts="behavior_tracking_time_trials.csv")
    return dict(page=page, metrics=metrics, source_files=sources)
