"""Condition-adjusted trends in tracking and saccade selection across trials."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

if __package__:
    from .standard_report_performance import adjusted_trend_line, estimate_trend, load_performance_trials
else:
    from standard_report_performance import adjusted_trend_line, estimate_trend, load_performance_trials


METHODS = ("Tracking", "Saccade choices", "First acquisition")
OUTCOMES = {
    "Nearer to reward": ("trackCloserFraction", "saccadeCloserFraction", "firstAcquiredCloser"),
    "Left": ("trackLeftFraction", "saccadeLeftFraction", "firstLeftFraction"),
    "Upper": ("trackUpFraction", "saccadeUpFraction", "firstUpFraction"),
}
TRIAL_KEYS = ["recordingIndex", "originalTrialIndex", "background", "visibility", "coherence"]


def link_main_trial_numbers(choices, qc):
    """Join selection outcomes to original chronological main-attempt numbers."""
    outcomes = [outcome for fields in OUTCOMES.values() for outcome in fields]
    choice_rows = choices.rename(columns={"sessionIndex": "recordingIndex"})[TRIAL_KEYS + outcomes]
    trial_rows = qc[TRIAL_KEYS + ["mainTrialNumber", "trial10", "jointBlock", "targetNum", "eligible"]]
    data = choice_rows.merge(trial_rows, on=TRIAL_KEYS, how="left", validate="one_to_one")
    if data.mainTrialNumber.isna().any() or not (data.eligible.eq(True) & data.targetNum.eq(2)).all():
        raise ValueError("Selection trial does not match an eligible two-target main attempt in QC")
    return data


def _fit_grid(data):
    return {
        (target, method): estimate_trend(data, outcome, include_no_background=True)
        for target, outcomes in OUTCOMES.items()
        for method, outcome in zip(METHODS, outcomes)
    }


def _plot(fits, path):
    fig, axes = plt.subplots(3, 3, figsize=(10.6, 6.8), sharex=True, sharey=True)
    for row, (target, color) in enumerate(zip(OUTCOMES, ("#0e7278", "#356ba0", "#946227"))):
        for column, method in enumerate(METHODS):
            ax = axes[row, column]
            result, model = fits[target, method]
            ax.axhline(.5, linestyle=":", linewidth=.9, color="#9eb1b8", zorder=0)
            if model is None:
                ax.text(.5, .55, "Insufficient trial support", ha="center", transform=ax.transAxes,
                        fontsize=8, color="#526571")
            else:
                trial, fitted, low, high = adjusted_trend_line(result, model)
                ax.fill_between(trial, low, high, color=color, alpha=.16, linewidth=0)
                ax.plot(trial, fitted, color=color, linewidth=1.8)
            if row == 0:
                ax.set_title(method, color="#17354b", fontsize=12, pad=10)
            if column == 0:
                ax.set_ylabel(target, color="#17354b", fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(labelsize=9)
            ax.grid(axis="y", color="#dce6e9", linewidth=.6, alpha=.6, zorder=0)
    axes[-1, 0].margins(x=0)
    fig.supxlabel("Main-trial number within recording", color="#17354b", fontsize=11, y=.017)
    fig.tight_layout(rect=(.01, .055, 1, 1), pad=.8, h_pad=.9, w_pad=1.1)
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def _table_cell(result):
    if not result["available"]:
        return f"Unavailable (n={result['nTrials']})"
    slope, low, high = (100 * result[key] for key in ("changePer10Trials", "ciLow", "ciHigh"))
    return f"{slope:+.2f} [{low:+.2f}, {high:+.2f}], n={result['nTrials']}"


def build_selection_trial_trends(bundle, choices, output):
    """Return a report page and scalar estimates from already classified trials."""
    qc, sources = load_performance_trials(bundle)
    data = link_main_trial_numbers(choices, qc)
    fits = _fit_grid(data)
    output = Path(output)
    figure = output / "figures" / "behavior_selection_trial_trends.png"
    _plot(fits, figure)
    results = [dict(target=target, method=method, **result) for (target, method), (result, _) in fits.items()]
    pd.DataFrame(results).to_csv(output / "behavior_selection_trial_trends.csv", index=False, float_format="%.17g")
    table = [["Target", *METHODS]]
    for target in OUTCOMES:
        table.append([target, *[_table_cell(fits[target, method][0]) for method in METHODS]])
    page = dict(
        title="Condition-adjusted selection across trials",
        figure=figure.relative_to(output).as_posix(), figure_height=340,
        caption="Lines show fitted selection at a fixed condition mix within each panel. Shading gives pointwise "
                "95% confidence intervals. The dotted horizontal line marks 50%.",
        paragraphs=[
            "Each eligible two-target trial has equal weight. The fit uses a common linear slope with separate "
            "baselines for each recording, reward block and task-condition combination. Conditions include "
            "background, visibility and motion coherence. No-background trials form a separate condition.",
            "Main-trial number keeps the original positions of one-target and other ineligible attempts. "
            "The table gives change in percentage points per 10 main attempts, 95% intervals and eligible trial "
            "counts. Intervals use within-recording HAC errors with up to three adjacent analyzed trials.",
        ],
        table=table, column_widths=[88, 127, 127, 141],
    )
    if all(result["available"] and result["ciLow"] <= 0 <= result["ciHigh"] for result in results):
        page["paragraphs"].append("All nine slope intervals include zero.")
    return dict(page=page, metrics=results, source_files=sources)
