"""Plot verified held-out SM3 state CCGs without opening raw recordings.

Example: python build_human_sm3_plots.py --input CCGDIR --fit FITDIR --output FIGDIR
Bootstrap units are whole original trials within each saved condition. Missing
CCG rows remain all-NaN. Intervals are pointwise and require at least two
original supported trials at that lag; they are not condition-comparison tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


COLORS = {0.6: "#315b9c", 0.7: "#13818a", 0.8: "#559447", 0.85: "#7f63a3", 0.9: "#d39520", 0.95: "#d0743b", 1.0: "#ba4e4b"}
INK, GRAY, GRID = "#19384c", "#61727e", "#dbe3e6"
STATE_COLORS = ("#3678ad", "#c86a46", "#a8b5bd")
VARIANTS = ("sm3_filtered", "sm3_smoothed")
ESTIMATES = dict(zip(VARIANTS, ("filtered", "smoothed")))
BOOT_COLUMNS = ["variant", "groupIndex", "background", "visibility", "lagSec", "mean",
                "lower95", "upper95", "nTrialsRequested", "nTrialsContributing",
                "nTrialsAtLag", "nBootstrapFiniteAtLag", "bootstrapFiniteFraction", "ciAvailable"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelcolor": INK,
    "text.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.titlepad": 10, "legend.frameon": False, "figure.facecolor": "white",
    "savefig.facecolor": "white", "svg.fonttype": "none", "svg.hashsalt": "cops-sm3-20261124",
})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require_columns(frame, names, source):
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")


def finite_mean(values, axis=0):
    values = np.asarray(values, dtype=float)
    count = np.isfinite(values).sum(axis=axis)
    total = np.where(np.isfinite(values), values, 0.0).sum(axis=axis)
    return np.divide(total, count, out=np.full(np.shape(total), np.nan), where=count > 0)


def bootstrap_matrix(values, repetitions=1000, seed=20261124, group_index=0):
    """Resample complete trial rows, retaining their missing-lag pattern."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or repetitions < 2:
        raise ValueError("Expected trial-by-lag values and at least two resamples")
    n_trials, n_lags = values.shape
    support = np.isfinite(values).sum(axis=0)
    mean = finite_mean(values, axis=0)
    lower, upper = np.full(n_lags, np.nan), np.full(n_lags, np.nan)
    finite_draws = np.zeros(n_lags, dtype=int)
    if n_trials and n_lags:
        # The same seed/group and ordered original IDs pair the resamples
        # across filtered and smoothed views without using their values.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(group_index)]))
        draws = rng.integers(n_trials, size=(repetitions, n_trials))
        boot = finite_mean(values[draws], axis=1)
        finite_draws = np.isfinite(boot).sum(axis=0)
        for lag in np.flatnonzero((support >= 2) & (finite_draws >= 2)):
            lower[lag], upper[lag] = np.quantile(boot[np.isfinite(boot[:, lag]), lag], [.025, .975])
    return dict(mean=mean, lower95=lower, upper95=upper, nTrialsAtLag=support,
                nBootstrapFiniteAtLag=finite_draws,
                bootstrapFiniteFraction=finite_draws / repetitions,
                ciAvailable=(support >= 2) & np.isfinite(lower) & np.isfinite(upper))


def condition_trials(occupancy, estimate, group):
    rows = occupancy[(occupancy.estimate == estimate)
                     & np.isclose(occupancy.background, float(group.background))
                     & np.isclose(occupancy.visibility, float(group.visibility))]
    return rows.sort_values("trialIndex")


def build_bootstrap(ccg_trials, curves, groups, occupancy, repetitions, seed):
    require_columns(ccg_trials, ["variant", "groupIndex", "trialIndex", "lagSec", "ccg2D"], "ccg_trials")
    require_columns(curves, ["variant", "groupIndex", "lagSec", "ccg2D", "nTrialsAtLag"], "ccg_curves")
    if ccg_trials.duplicated(["variant", "groupIndex", "trialIndex", "lagSec"]).any():
        raise ValueError("Duplicate per-trial CCG entries")
    if curves.duplicated(["variant", "groupIndex", "lagSec"]).any():
        raise ValueError("Duplicate aggregate CCG entries")
    unexpected = set(ccg_trials.variant.dropna()).difference(VARIANTS)
    if unexpected:
        raise ValueError(f"Unexpected variants: {unexpected}")
    results, checks, matrices = [], [], {}
    for variant in VARIANTS:
        estimate = ESTIMATES[variant]
        for group in groups.itertuples(index=False):
            selected = condition_trials(occupancy, estimate, group)
            ids = selected.trialIndex.to_numpy(int)
            if len(ids) != int(group.nTrialsRequested) or len(set(ids)) != len(ids):
                raise ValueError("Requested trials disagree with the occupancy/condition tables")
            aggregate = curves[(curves.variant == variant)
                               & (curves.groupIndex == group.groupIndex)].sort_values("lagSec")
            lags = aggregate.lagSec.to_numpy(float)
            rows = ccg_trials[(ccg_trials.variant == variant)
                             & (ccg_trials.groupIndex == group.groupIndex)]
            if not set(rows.trialIndex.astype(int)).issubset(set(ids)):
                raise ValueError("CCG trial IDs are outside their saved scientific condition")
            matrix = rows.pivot(index="trialIndex", columns="lagSec", values="ccg2D")
            if len(matrix.columns) and not set(matrix.columns).issubset(set(lags)):
                raise ValueError("Per-trial lag grid differs from aggregate CCG lag grid")
            matrix = matrix.reindex(index=ids, columns=lags)
            values = matrix.to_numpy(float)
            summary = bootstrap_matrix(values, repetitions, seed, int(group.groupIndex))
            np.testing.assert_allclose(summary["mean"], aggregate.ccg2D.to_numpy(float),
                                       rtol=1e-8, atol=1e-10, equal_nan=True)
            np.testing.assert_array_equal(summary["nTrialsAtLag"], aggregate.nTrialsAtLag.to_numpy(int))
            used = int(np.isfinite(values).any(axis=1).sum())
            checks.append(dict(variant=variant, groupIndex=int(group.groupIndex),
                               originalTrialIds=ids.tolist(), nTrialsRequested=len(ids),
                               nTrialsWithFiniteCCG=used, meanMatchesPlotCCG2=True))
            matrices[(variant, int(group.groupIndex))] = matrix
            for index, lag in enumerate(lags):
                record = dict(variant=variant, groupIndex=int(group.groupIndex),
                              background=float(group.background), visibility=float(group.visibility),
                              lagSec=lag, nTrialsRequested=len(ids), nTrialsContributing=used)
                record.update({key: value[index] for key, value in summary.items()})
                results.append(record)
    table = pd.DataFrame(results, columns=BOOT_COLUMNS)
    if not results:
        # Preserve numeric schema even when every inferred state is N and
        # MATLAB has no CCG lag rows at all. Plots then explicitly show no data.
        for column in BOOT_COLUMNS:
            if column != "variant":
                table[column] = pd.Series(dtype=bool if column == "ciAvailable" else float)
    return table, checks, matrices


def validate_occupancy(occupancy, groups, folds):
    names = ["trialIndex", "estimate", "background", "visibility", "fold", "nSteps", "nPredictedSteps",
             "nLeft", "nRight", "nNonTracking", "nMissing", "nRetainedTargetSteps", "nCCGChunks"]
    require_columns(occupancy, names, "state_occupancy")
    if occupancy.duplicated(["trialIndex", "estimate"]).any():
        raise ValueError("Duplicate occupancy trial/estimate rows")
    if set(occupancy.estimate) != {"filtered", "smoothed"}:
        raise ValueError("Both filtered and smoothed trial summaries are required")
    if not np.array_equal(occupancy.nLeft + occupancy.nRight + occupancy.nNonTracking,
                          occupancy.nPredictedSteps):
        raise ValueError("Raw state counts do not sum to scored prediction counts")
    if not np.array_equal(occupancy.nPredictedSteps + occupancy.nMissing, occupancy.nSteps):
        raise ValueError("Scored and missing steps do not sum to original steps")
    if ((occupancy.nRetainedTargetSteps > occupancy.nLeft + occupancy.nRight)
            | (occupancy.nRetainedTargetSteps < 0)).any():
        raise ValueError("Retained CCG steps imply fabricated tracking states")
    require_columns(folds, ["trial_no", "fold", "backgroundNoiseLvl", "targetVisibility"], "folds")
    if folds.trial_no.duplicated().any():
        raise ValueError("Duplicate whole-trial fold assignments")
    lookup = folds.set_index("trial_no")
    for estimate in ("filtered", "smoothed"):
        rows = occupancy[occupancy.estimate == estimate].sort_values("trialIndex")
        if set(rows.trialIndex) != set(folds.trial_no):
            raise ValueError("Occupancy does not preserve every fitted original trial")
        expected = lookup.loc[rows.trialIndex]
        np.testing.assert_array_equal(rows.fold.to_numpy(), expected.fold.to_numpy())
        np.testing.assert_allclose(rows.background, expected.backgroundNoiseLvl)
        np.testing.assert_allclose(rows.visibility, expected.targetVisibility)
    summary = []
    for estimate in ("filtered", "smoothed"):
        for group in groups.itertuples(index=False):
            rows = condition_trials(occupancy, estimate, group)
            denominator = rows.nPredictedSteps.to_numpy(float)
            fractions = np.divide(rows[["nLeft", "nRight", "nNonTracking"]].to_numpy(float),
                                  denominator[:, None], out=np.full((len(rows), 3), np.nan),
                                  where=denominator[:, None] > 0)
            retained = np.divide(rows.nRetainedTargetSteps, denominator,
                                 out=np.full(len(rows), np.nan), where=denominator > 0)
            equal_trial = finite_mean(fractions, axis=0)
            weighted = (rows[["nLeft", "nRight", "nNonTracking"]].sum().to_numpy(float)
                        / denominator.sum() if denominator.sum() else np.full(3, np.nan))
            summary.append(dict(estimate=estimate, groupIndex=int(group.groupIndex),
                                background=float(group.background), visibility=float(group.visibility),
                                nTrialsRequested=len(rows), nTrialsWithCCG=int((rows.nCCGChunks > 0).sum()),
                                nScoredSteps=int(denominator.sum()), nMissingSteps=int(rows.nMissing.sum()),
                                meanFractionLeft=equal_trial[0], meanFractionRight=equal_trial[1],
                                meanFractionNonTracking=equal_trial[2], weightedFractionLeft=weighted[0],
                                weightedFractionRight=weighted[1], weightedFractionNonTracking=weighted[2],
                                meanRetainedFraction=float(finite_mean(retained)),
                                medianRetainedFraction=float(np.nanmedian(retained)) if np.isfinite(retained).any() else np.nan))
    return pd.DataFrame(summary)


def group_style(group):
    clear = np.isclose(float(group.background), -1)
    color = "#263c49" if clear else COLORS.get(round(float(group.visibility), 6), GRAY)
    label = f"No background, {group.visibility:g}" if clear else f"{group.visibility:g}"
    return color, "--" if clear else "-", label


def style(axis, xlabel=None, ylabel=None):
    axis.grid(True, alpha=.45, color=GRID, linewidth=.65)
    axis.set_axisbelow(True)
    if xlabel:
        axis.set_xlabel(xlabel)
    if ylabel:
        axis.set_ylabel(ylabel)


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.16)
    fig.savefig(output / f"{name}.svg", bbox_inches="tight", pad_inches=.16, metadata={"Date": None})
    plt.close(fig)


def ccg_limits(bootstrap):
    values = bootstrap[["mean", "lower95", "upper95"]].to_numpy(float).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        return (-.1, .1)
    lo, hi = min(0.0, values.min()), max(0.0, values.max())
    padding = max(.015, .08 * (hi - lo))
    return max(-1.02, lo-padding), min(1.02, hi+padding)


def figure_title(title, session_label=""):
    return f"{session_label}\n{title}" if session_label else title


def plot_ccg(bootstrap, groups, checks, output, session_label=""):
    limits = ccg_limits(bootstrap)
    for variant in VARIANTS:
        fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3.2, 1]}, layout="constrained")
        any_data = False
        for group in groups.itertuples(index=False):
            data = bootstrap[(bootstrap.variant == variant) & (bootstrap.groupIndex == group.groupIndex)]
            check = next(row for row in checks if row["variant"] == variant
                         and row["groupIndex"] == group.groupIndex)
            color, line, label = group_style(group)
            label += f" ({check['nTrialsWithFiniteCCG']}/{int(group.nTrialsRequested)} trials)"
            if data.empty:
                axes[0].plot([], [], color=color, linestyle=line, label=label)
                continue
            lag, mean = data.lagSec.to_numpy(), data["mean"].to_numpy()
            axes[0].fill_between(lag, data.lower95.to_numpy(), data.upper95.to_numpy(),
                                 color=color, alpha=.10, linewidth=0)
            axes[0].plot(lag, mean, color=color, linestyle=line, label=label, linewidth=1.7)
            axes[1].step(lag, data.nTrialsAtLag, where="mid", color=color, linestyle=line, linewidth=1.2)
            any_data |= np.isfinite(mean).any()
        for axis in axes:
            axis.axvline(0, color=GRAY, linewidth=.8, linestyle=":")
            axis.set_xlim(-.5, 1.5)
        axes[0].axhline(0, color=GRAY, linewidth=.6, alpha=.65)
        axes[0].set_ylim(*limits)
        axes[0].legend(ncol=3, fontsize=8.2, title="Target visibility | finite CCG trials / requested",
                       title_fontsize=8.5, loc="upper right")
        axes[0].set_title("A   Equal-trial state-conditioned vector CCG", loc="left")
        axes[1].set_title("B   Original trials contributing at each lag", loc="left", fontsize=10)
        axes[1].set_ylim(bottom=0)
        style(axes[0], ylabel="2D vector correlation")
        style(axes[1], "Lag (s); positive = gaze follows target", "Supported trials")
        if not any_data:
            axes[0].text(.5, .5, "No finite state-conditioned CCG values", ha="center",
                         transform=axes[0].transAxes, color=GRAY)
        name = "sm3_ccg_filtered" if variant == "sm3_filtered" else "sm3_ccg_smoothed_sensitivity"
        title = "Held-out filtered SM3 states | primary" if variant == "sm3_filtered" else "Held-out smoothed SM3 states | sensitivity"
        fig.suptitle(figure_title(title, session_label), fontsize=14, fontweight="semibold")
        fig.supxlabel("Pointwise 95% whole-trial bootstrap intervals; no band with fewer than two supported trials.\n"
                      "Non-tracking/ties excluded; minimum target run 0.1 s; no bridging. Peaks are descriptive, not physiological latencies.", fontsize=8)
        save(fig, output, name)


def plot_occupancy(summary, occupancy, groups, output, session_label=""):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), layout="constrained")
    x = np.arange(len(groups))
    labels = ["Clear" if np.isclose(row.background, -1) else f"{row.visibility:g}"
              for row in groups.itertuples(index=False)]
    for column, estimate in enumerate(("filtered", "smoothed")):
        rows = summary[summary.estimate == estimate].set_index("groupIndex").loc[groups.groupIndex]
        bottom = np.zeros(len(rows))
        for field, label, color in zip(("meanFractionLeft", "meanFractionRight", "meanFractionNonTracking"),
                                       ("Initial left", "Initial right", "Non-tracking / tie"), STATE_COLORS):
            height = rows[field].to_numpy(float)
            axes[0, column].bar(x, height, bottom=bottom, width=.68, color=color, label=label)
            bottom += np.where(np.isfinite(height), height, 0)
        axes[0, column].set_ylim(0, 1.16)
        axes[0, column].set_yticks(np.linspace(0, 1, 6))
        axes[0, column].set_xticks(x, labels)
        axes[0, column].yaxis.set_major_formatter(PercentFormatter(1))
        style(axes[0, column], "Target visibility; Clear = no background", "Scored MAP steps (equal trial means)")
        axes[0, column].set_title(f"{'A' if column == 0 else 'B'}   {estimate.capitalize()} raw-state occupancy", loc="left")
    axes[0, 0].legend(ncol=3, fontsize=7.4, loc="upper center", bbox_to_anchor=(.5, 1.0))
    filtered = summary[summary.estimate == "filtered"].set_index("groupIndex").loc[groups.groupIndex]
    smoothed = summary[summary.estimate == "smoothed"].set_index("groupIndex").loc[groups.groupIndex]
    axes[1, 0].bar(x, groups.nTrialsRequested, width=.82, color="none", edgecolor=GRAY, label="Requested")
    axes[1, 0].bar(x-.16, filtered.nTrialsWithCCG, width=.3, color="#13818a", label="Filtered")
    axes[1, 0].bar(x+.16, smoothed.nTrialsWithCCG, width=.3, color="#d39520", label="Smoothed")
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_ylim(0, max(1, float(groups.nTrialsRequested.max()))*1.18)
    axes[1, 0].legend(ncol=3, fontsize=7.5)
    style(axes[1, 0], "Target visibility; Clear = no background", "Trials with retained CCG chunks")
    axes[1, 0].set_title("C   Trial support after run selection", loc="left")
    for index, group in enumerate(groups.itertuples(index=False)):
        rows = condition_trials(occupancy, "filtered", group)
        fraction = np.divide(rows.nRetainedTargetSteps.to_numpy(float), rows.nPredictedSteps.to_numpy(float),
                             out=np.full(len(rows), np.nan), where=rows.nPredictedSteps.to_numpy() > 0)
        axes[1, 1].scatter(index+np.linspace(-.10, .10, len(rows)), fraction, s=15,
                           color=group_style(group)[0], alpha=.7)
    present = ~np.isclose(groups.background.to_numpy(float), -1)
    for values, marker, line, color, label in ((filtered.meanRetainedFraction.to_numpy(), "o", "-", "#13818a", "Filtered mean"),
                                               (smoothed.meanRetainedFraction.to_numpy(), "s", "--", "#d39520", "Smoothed mean")):
        axes[1, 1].plot(x[present], values[present], marker=marker, linestyle=line,
                       color=color, markersize=4, label=label)
        axes[1, 1].plot(x[~present], values[~present], marker=marker, linestyle="none", color=color, markersize=5)
    axes[1, 1].set_xticks(x, labels)
    axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].legend(fontsize=7.5)
    style(axes[1, 1], "Target visibility; Clear = no background", "Retained CCG steps / scored steps")
    axes[1, 1].set_title("D   Remaining support for CCG", loc="left")
    fig.suptitle(figure_title("SM3 state occupancy and retained tracking support", session_label), fontsize=14, fontweight="semibold")
    fig.supxlabel("Occupancy precedes minimum-run selection. Dots are filtered-trial fractions; missing prediction steps are excluded from occupancy denominators.", fontsize=8)
    save(fig, output, "sm3_state_occupancy")


def plot_representatives(representative, output, session_label=""):
    require_columns(representative, ["trialIndex", "estimate", "visibility", "timeFromGoSec", "step",
                                     "modelGazeXpx", "modelGazeYpx", "targetLeftXpx", "targetLeftYpx",
                                     "targetRightXpx", "targetRightYpx", "pTLeft", "pTRight", "pNonTracking"],
                    "representative_states")
    data = representative[representative.estimate == "filtered"].copy()
    ids = sorted(data.trialIndex.unique())
    if not ids:
        return False
    fig, axes = plt.subplots(3, len(ids), figsize=(11.2, 7.4), squeeze=False,
                             sharex=True, layout="constrained")
    for column, trial in enumerate(ids):
        rows = data[(data.trialIndex == trial) & data.timeFromGoSec.between(0, 6)].sort_values("step")
        for axis_index, component in enumerate(("X", "Y")):
            axis = axes[axis_index, column]
            axis.plot(rows.timeFromGoSec, rows[f"targetLeft{component}px"], color=STATE_COLORS[0], linewidth=1, label="Initial left target")
            axis.plot(rows.timeFromGoSec, rows[f"targetRight{component}px"], color=STATE_COLORS[1], linewidth=1, label="Initial right target")
            axis.plot(rows.timeFromGoSec, rows[f"modelGaze{component}px"], color="#273b42", linewidth=.9, label="Prepared gaze")
            style(axis, ylabel=f"{component} position (display px)")
        posterior = axes[2, column]
        for field, label, color in zip(("pTLeft", "pTRight", "pNonTracking"),
                                        ("P(initial left)", "P(initial right)", "P(non-tracking)"), STATE_COLORS):
            posterior.plot(rows.timeFromGoSec, rows[field], color=color, linewidth=1.15, label=label)
        posterior.set_ylim(-.02, 1.02)
        style(posterior, "Time from GO (s)", "Held-out filtered probability")
        posterior.set_xlim(0, 6)
        vis = float(data[data.trialIndex == trial].visibility.iloc[0])
        axes[0, column].set_title(f"Trial {int(trial)} | visibility {vis:g}", loc="left")
    axes[0, 0].legend(ncol=3, fontsize=7.1, loc="upper left")
    axes[2, 0].legend(ncol=3, fontsize=7.1, loc="upper left")
    fig.suptitle(figure_title("Representative held-out SM3 probabilities and prepared gaze", session_label), fontsize=14, fontweight="semibold")
    fig.supxlabel("Deterministic first background-present trial at each endpoint visibility; first 6 seconds.\n"
                  "Gaze is the model input: 5-Hz zero-phase filtering, short-blink interpolation and median step aggregation; it is not raw gaze.", fontsize=8)
    save(fig, output, "sm3_representative_states")
    return True


def plot_runs(runs, occupancy, groups, output, session_label=""):
    if runs.empty:
        return pd.DataFrame()
    require_columns(runs, ["trialIndex", "estimate", "state", "durationSec"], "state_runs")
    lookup = occupancy[["trialIndex", "estimate", "background", "visibility"]]
    runs = runs.merge(lookup, on=["trialIndex", "estimate"], how="left", validate="many_to_one")
    selected = runs[runs.state.isin([1, 2]) & np.isfinite(runs.durationSec) & (runs.durationSec > 0)]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True, layout="constrained")
    records = []
    for axis, estimate in zip(axes, ("filtered", "smoothed")):
        has_values = False
        for group in groups.itertuples(index=False):
            rows = selected[(selected.estimate == estimate) & np.isclose(selected.background, group.background)
                            & np.isclose(selected.visibility, group.visibility)]
            values = np.sort(rows.durationSec.to_numpy(float))
            color, line, label = group_style(group)
            if len(values):
                axis.step(values, np.arange(1, len(values)+1)/len(values), where="post", color=color,
                          linestyle=line, linewidth=1.4, label=label)
                has_values = True
            records.append(dict(estimate=estimate, groupIndex=int(group.groupIndex), nTargetRuns=len(values),
                                medianRawTargetRunSec=float(np.median(values)) if len(values) else np.nan,
                                fractionBelowPointOneSec=float(np.mean(values < .1)) if len(values) else np.nan))
        axis.set_xscale("log")
        axis.axvline(.1, color=GRAY, linestyle=":", linewidth=1)
        axis.set_ylim(0, 1.02)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(f"{estimate.capitalize()} MAP target runs", loc="left")
        style(axis, "Raw target-state run duration (s; log scale)", "Fraction of target runs")
        if not has_values:
            axis.text(.5, .5, "No target-MAP runs", ha="center", transform=axis.transAxes)
    axes[0].legend(ncol=2, fontsize=7.5, title="Target visibility")
    fig.suptitle(figure_title("Target-state dwell before CCG minimum-run selection", session_label), fontsize=14, fontweight="semibold")
    fig.supxlabel("Descriptive run-weighted distributions, not independent observations. Dotted line: 0.1-s CCG minimum.\n"
                  "Durations use original step-center times plus the median step interval; neither gaps nor non-tracking runs are bridged.", fontsize=8)
    save(fig, output, "sm3_target_run_durations")
    return pd.DataFrame(records)


def descriptive_peaks(bootstrap, groups):
    records = []
    for variant in VARIANTS:
        for group in groups.itertuples(index=False):
            data = bootstrap[(bootstrap.variant == variant) & (bootstrap.groupIndex == group.groupIndex)]
            planned = data[data.lagSec.between(0, 1.5)]
            supported = planned[np.isfinite(planned["mean"])]
            robust = supported[supported.nTrialsAtLag >= 2]
            peak = supported.loc[supported["mean"].idxmax()] if len(supported) else None
            robust_peak = robust.loc[robust["mean"].idxmax()] if len(robust) else None
            upper = float(planned.lagSec.max()) if len(planned) else np.nan
            lower = float(planned.lagSec.min()) if len(planned) else np.nan
            at_upper = peak is not None and bool(np.isclose(peak.lagSec, upper, rtol=0, atol=1e-9))
            at_lower = peak is not None and bool(np.isclose(peak.lagSec, lower, rtol=0, atol=1e-9))
            at_support_edge = (peak is not None and bool(np.isclose(
                peak.lagSec, supported.lagSec.max(), rtol=0, atol=1e-9)))
            records.append(dict(variant=variant, groupIndex=int(group.groupIndex), background=float(group.background),
                                visibility=float(group.visibility),
                                searchedPositiveLagLowerSec=0.0, searchedPositiveLagUpperSec=1.5,
                                lastPlannedPositiveLagGridSec=upper,
                                descriptiveMaxMean0to1p5Sec=None if peak is None else float(peak["mean"]),
                                lagAtDescriptiveMaxSec=None if peak is None else float(peak.lagSec),
                                nTrialsAtDescriptiveMax=0 if peak is None else int(peak.nTrialsAtLag),
                                peakAtUpperPlannedLagBoundary=at_upper, peakAtLowerPlannedLagBoundary=at_lower,
                                peakAtUpperSupportedLagBoundary=at_support_edge,
                                peakHasAtLeastTwoTrialSupport=False if peak is None else bool(peak.nTrialsAtLag >= 2),
                                peakTimingUnresolved=at_upper or at_lower or at_support_edge,
                                maxMeanWithTwoTrialSupport=None if robust_peak is None else float(robust_peak["mean"]),
                                lagAtMaxWithTwoTrialSupportSec=None if robust_peak is None else float(robust_peak.lagSec)))
    return pd.DataFrame(records)


def run(input_dir, fit_dir, output, repetitions=1000, seed=20261124, session_label=""):
    input_dir, fit_dir, output = Path(input_dir).resolve(), Path(fit_dir).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_files = [input_dir / name for name in ("ccg_curves.csv", "ccg_trials.csv", "condition_groups.csv",
                    "state_occupancy.csv", "state_runs.csv", "representative_states.csv", "sm3_ccg_summary.json")]
    source_files += [fit_dir / name for name in ("fit_config.json", "fit_diagnostics.json", "folds.csv")]
    missing = [str(path) for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Complete SM3 state/fit outputs are required: " + ", ".join(missing))
    curves, trials, groups, occupancy, runs, representative = [pd.read_csv(path, float_precision="round_trip")
                                                              for path in source_files[:6]]
    ccg_meta = read_json(input_dir / "sm3_ccg_summary.json")
    fit_config, diagnostics = read_json(fit_dir / "fit_config.json"), read_json(fit_dir / "fit_diagnostics.json")
    model_meta = ccg_meta.get("modelMeta", {})
    for sidecar_key, config_key in (("rawSourceSha256", "raw_source_sha256"),
                                    ("inputExportSha256", "input_export_sha256")):
        if sidecar_key in model_meta and config_key in fit_config:
            if str(model_meta[sidecar_key]).lower() != str(fit_config[config_key]).lower():
                raise ValueError("CCG predictions and requested fit directory have different input hashes")
    if "fitConfigSha256" in model_meta:
        if str(model_meta["fitConfigSha256"]).lower() != sha256(fit_dir / "fit_config.json"):
            raise ValueError("CCG posterior came from a different frozen fit configuration")
    grid_audit = ccg_meta.get("sidecarValidation", {})
    for estimate, rows in occupancy.groupby("estimate"):
        if "nModelRows" in grid_audit and int(rows.nSteps.sum()) != int(grid_audit["nModelRows"]):
            raise ValueError(f"{estimate} occupancy includes steps outside the frozen model grid")
        if "nPredictedRows" in grid_audit and int(rows.nPredictedSteps.sum()) != int(grid_audit["nPredictedRows"]):
            raise ValueError(f"{estimate} occupancy differs from the validated CV observation mask")
    folds = pd.read_csv(fit_dir / "folds.csv", float_precision="round_trip")
    require_columns(groups, ["groupIndex", "background", "visibility", "nTrialsRequested"], "condition_groups")
    if groups.groupIndex.duplicated().any() or groups.duplicated(["background", "visibility"]).any():
        raise ValueError("Ambiguous scientific condition metadata")
    groups = groups.sort_values(["background", "visibility"], ascending=[False, True]).reset_index(drop=True)
    state_summary = validate_occupancy(occupancy, groups, folds)
    bootstrap, checks, _ = build_bootstrap(trials, curves, groups, occupancy, repetitions, seed)
    bootstrap.to_csv(output / "sm3_ccg_bootstrap.csv", index=False)
    state_summary.to_csv(output / "sm3_state_condition_summary.csv", index=False)
    peaks = descriptive_peaks(bootstrap, groups)
    peaks.to_csv(output / "sm3_ccg_descriptive_peaks.csv", index=False)
    plot_ccg(bootstrap, groups, checks, output, session_label)
    plot_occupancy(state_summary, occupancy, groups, output, session_label)
    representative_plotted = plot_representatives(representative, output, session_label)
    dwell = plot_runs(runs, occupancy, groups, output, session_label)
    if not dwell.empty:
        dwell.to_csv(output / "sm3_target_run_summary.csv", index=False)
    images = sorted(path.name for path in output.glob("sm3_*.png"))
    summary = dict(schema="cops-human-sm3-plots-v1", sessionLabel=session_label, nOriginalTrials=int(len(folds)), nConditions=int(len(groups)),
                   bootstrap=dict(repetitions=int(repetitions), seed=int(seed), unit="whole original trial within condition",
                                  includesTrialsWithoutCCG=True, pointwisePercentiles=[2.5, 97.5],
                                  minimumOriginalTrialSupportForInterval=2,
                                  missingBootstrapReplicates="Omitted per lag; finite replicate counts retained in CSV.",
                                  pairedAcrossPosteriorViews=True),
                   curveChecks=checks, stateConditions=state_summary.to_dict("records"),
                   descriptivePeaks=peaks.to_dict("records"), targetRunSummaries=dwell.to_dict("records"),
                   fit=dict(cvMetrics=diagnostics.get("cv_metrics"),
                            allInnerOptimizersSuccessful=diagnostics.get("all_inner_optimizers_successful"),
                            optimizerStartSelection=diagnostics.get("optimizer_start_selection"),
                            nFolds=fit_config.get("n_folds"), maxIterations=fit_config.get("maxiter"),
                            nOptimizerStarts=len(fit_config.get("starts", [])),
                            blockCycles=fit_config.get("block_cycles"), scientificNote=fit_config.get("scientific_note"),
                            pilotIdentifiabilityNote=diagnostics.get("pilot_identifiability_note")),
                   representativePlotted=representative_plotted, images=images,
                   interpretation=["Filtered states are primary; smoothed states use future prepared observations and are sensitivity only.",
                                   "Target visibility varies; motion coherence is not used as a condition label.",
                                   "Non-tracking and ties are excluded from CCG; target runs under 0.1 s are removed without bridging.",
                                   "The 5-Hz zero-phase model preparation and 2-Hz CCG filtering preclude physiological latency claims.",
                                   "Descriptive maxima search the entire planned positive-lag window [0,1.5] seconds; boundary maxima have unresolved timing.",
                                   "State inference conditions on the held-out gaze; these CCGs are descriptive, not independent tests of tracking.",
                                   "Trial-bootstrap intervals for one participant and the included recording sessions do not establish population or new-session effects."],
                   ccgMethod=ccg_meta.get("stateRule"), ccgSidecarValidation=ccg_meta.get("sidecarValidation"))
    write_json(output / "sm3_plot_summary.json", summary)
    provenance = dict(schema="cops-human-sm3-plot-provenance-v1", bootstrapSeed=int(seed),
                      rawFilesOpened=False, inputDirectory=input_dir, fitDirectory=fit_dir,
                      sources=[dict(path=str(path), sha256=sha256(path)) for path in source_files + [Path(__file__).resolve()]],
                      outputs=[dict(path=path.name, sha256=sha256(path)) for path in sorted(output.glob("sm3_*"))
                               if path.is_file() and path.name != "sm3_plot_provenance.json"],
                      versions=dict(numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__))
    write_json(output / "sm3_plot_provenance.json", provenance)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="MATLAB state-CCG output directory")
    parser.add_argument("--fit", required=True, type=Path, help="Completed frozen SM3 fit directory")
    parser.add_argument("--output", required=True, type=Path, help="New plot directory; only sm3_* files are written")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--session-label", default="", help="Participant/session identity printed on every figure")
    args = parser.parse_args(argv)
    summary = run(args.input, args.fit, args.output, args.bootstrap, args.seed, args.session_label)
    print(json.dumps(plain({key: summary[key] for key in ("nOriginalTrials", "nConditions", "bootstrap", "images")}), indent=2))


if __name__ == "__main__":
    main()
