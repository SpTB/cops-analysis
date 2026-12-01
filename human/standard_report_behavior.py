"""Describe frozen held-out states and native physical target-entry events.

MATLAB performs native reconstruction/detection using the existing helpers.
This module validates its immutable outputs, then resamples whole trials.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .standard_report_directions import add_directional_choice
    from .standard_report_selection_trends import build_selection_trial_trends
    from .standard_report_tracking_time import build_tracking_time_panel
else:
    from standard_report_directions import add_directional_choice
    from standard_report_selection_trends import build_selection_trial_trends
    from standard_report_tracking_time import build_tracking_time_panel

SEED = 20261124
REPETITIONS = 1000
OUTCOMES = {
    "tracking_choice": ("trackCloserFraction", "nTrackingEligible", "nTrackCloser"),
    "saccade_choice": ("saccadeCloserFraction", "nTargetEntryEvents", "nSaccadeCloser"),
    "reward_bias": ("meanRewardBiasDeg", "nRewardBias", None),
    "screen_bias": ("meanScreenBiasDeg", "nScreenBias", None),
    "specific_bias": ("meanSpecificBiasDeg", "nSpecificBias", None),
}
SENSITIVITY_OUTCOME = {
    "saccade_choice_qc": ("saccadeQCCloserFraction", "nTargetEntryQCEvents", "nSaccadeQCCloser"),
}
FIRST_ACQUISITION_OUTCOME = {
    "first_acquisition": ("firstAcquiredCloser", "nFirstAcquisitionsEligible", "nFirstAcquiredCloser"),
}
DIRECTION_OUTCOMES = {
    "tracking_left": ("trackLeftFraction", "nTrackLeftEligible", "nTrackLeft"),
    "saccade_left": ("saccadeLeftFraction", "nSaccadeLeftEligible", "nSaccadeLeft"),
    "first_left": ("firstLeftFraction", "nFirstLeftEligible", "nFirstLeft"),
    "tracking_up": ("trackUpFraction", "nTrackUpEligible", "nTrackUp"),
    "saccade_up": ("saccadeUpFraction", "nSaccadeUpEligible", "nSaccadeUp"),
    "first_up": ("firstUpFraction", "nFirstUpEligible", "nFirstUp"),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def trial_bootstrap(values, repetitions=REPETITIONS, seed=SEED, group_index=0):
    """Resample all requested trials, retaining trials with undefined outcomes.

    Means condition on finite outcomes; CI needs at least two eligible trials.
    Events/samples are never treated as independent bootstrap units.
    """
    values = np.asarray(values, float)
    if values.ndim != 1 or not len(values):
        raise ValueError("Expected a nonempty vector of whole-trial outcomes")
    finite = np.isfinite(values)
    mean = float(np.mean(values[finite])) if finite.any() else np.nan
    result = dict(mean=mean, lower95=np.nan, upper95=np.nan,
                  nTrialsTotal=len(values), nEligibleTrials=int(finite.sum()),
                  nBootstrapFinite=0, ciAvailable=False)
    if finite.sum() < 2:
        return result
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(group_index)]))
    sampled = values[rng.integers(0, len(values), size=(int(repetitions), len(values)))]
    counts = np.isfinite(sampled).sum(axis=1)
    means = np.divide(np.nansum(sampled, axis=1), counts,
                      out=np.full(len(sampled), np.nan), where=counts > 0)
    means = means[np.isfinite(means)]
    result.update(lower95=float(np.percentile(means, 2.5)),
                  upper95=float(np.percentile(means, 97.5)),
                  nBootstrapFinite=len(means), ciAvailable=True)
    return result


def _resolve_behavior_source(record, directory, bundle):
    """Bind relocated artifacts to verified bytes, preserving recorded paths."""
    historical = Path(record['path'])
    root = Path(__file__).resolve().parents[1]
    candidates = [directory / historical.name]
    if bundle:
        sm3 = bundle.get('sm3', {})
        candidates += [Path(sm3[key]) for key in ('source_file','input_file') if sm3.get(key)]
        if sm3.get('fit_dir'):
            candidates += [Path(sm3['fit_dir']) / name for name in ('heldout_predictions.mat','fit_config.json')]
        candidates += [Path(s['raw_file']) for s in bundle.get('recordings', bundle.get('sessions', []))]
        candidates += [root / folder / historical.name for folder in ('human','helpers','')]
    candidates.append(historical)
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file() and sha256(candidate) == record['sha256']:
            return candidate.resolve()
    raise ValueError(f"Behavior provenance hash differs or source is missing: {historical}")


def validate_behavior(directory, bundle=None, *, include_steps=False):
    directory = Path(directory).resolve()
    metadata = json.loads((directory / "behavior_metadata.json").read_text(encoding="utf-8-sig"))
    if metadata.get("schema") != "cops-human-native-behavior-v1" or not metadata.get("heldOut") or metadata.get("estimate") != "filtered":
        raise ValueError("Behavior export must describe held-out filtered SM3 states")
    def records_of(value):
        return [value] if isinstance(value, dict) else list(value)
    records = records_of(metadata["sources"]) + records_of(metadata["code"]) + records_of(metadata["outputs"])
    records += [dict(path=metadata[k], sha256=metadata[h]) for k, h in
                [("predictionFile", "predictionSha256"), ("inputFile", "inputSha256"),
                 ("fitConfigFile", "fitConfigSha256")]]
    metadata['_resolved_provenance'] = [str(_resolve_behavior_source(record, directory, bundle)) for record in records]
    trials = pd.read_csv(directory / "behavior_trial_metrics.csv", float_precision="round_trip")
    events = pd.read_csv(directory / "behavior_saccades.csv", float_precision="round_trip")
    steps = pd.read_csv(directory / "behavior_step_metrics.csv", float_precision="round_trip")
    required = {"trialIndex", "sessionIndex", "originalTrialIndex", "background", "visibility", "coherence",
                "nNativeGoSamples", "nUnmodeledGoSamples", "nModeledSamples", "nInvalidOrOutOfBounds",
                "nModelMissing", "nMAPTiedMax", "nMAPNonTracking", "nRewardTieOrInvalid",
                "nTrackingEligible", "nTrackCloser", "nTrackFarther", "nDetectorEvents",
                "nTargetEntryEvents", "nSaccadeCloser", "nSaccadeFarther"}
    required |= {entry for value in OUTCOMES.values() for entry in value if entry is not None}
    if not required <= set(trials):
        raise ValueError(f"Behavior trial columns missing: {sorted(required-set(trials))}")
    if len(trials) != metadata["nTrials"] or trials.trialIndex.duplicated().any():
        raise ValueError("Behavior trial identity/count differs")
    if trials[["sessionIndex", "originalTrialIndex"]].duplicated().any():
        raise ValueError("A source trial is duplicated")
    if len(steps) != metadata["nSteps"] or steps[["trialIndex", "step"]].duplicated().any():
        raise ValueError("Behavior step keys/count differ")
    if len(events) != metadata["nDetectedSaccades"]:
        raise ValueError("Behavior physical-event count differs")
    components = ["nInvalidOrOutOfBounds", "nModelMissing", "nMAPTiedMax", "nMAPNonTracking",
                  "nRewardTieOrInvalid", "nTrackingEligible"]
    np.testing.assert_array_equal(trials[components].sum(axis=1), trials.nModeledSamples)
    np.testing.assert_array_equal(trials.nTrackCloser+trials.nTrackFarther, trials.nTrackingEligible)
    np.testing.assert_array_equal(trials.nSaccadeCloser+trials.nSaccadeFarther, trials.nTargetEntryEvents)
    for _, trial in trials.iterrows():
        ev = events[events.trialIndex == trial.trialIndex]
        st = steps[steps.trialIndex == trial.trialIndex]
        selected = ev[ev.status == "target_entry"]
        if len(ev) != trial.nDetectorEvents or len(selected) != trial.nTargetEntryEvents:
            raise ValueError("Per-trial event denominators disagree")
        if int((selected.choseCloser == 1).sum()) != trial.nSaccadeCloser:
            raise ValueError("Per-trial target-entry choices disagree")
        if st.nTrackingEligible.sum() != trial.nTrackingEligible or st.nTrackCloser.sum() != trial.nTrackCloser:
            raise ValueError("Step and native-sample choice denominators disagree")
    for name, (column, denominator, numerator) in OUTCOMES.items():
        if numerator:
            expected = np.divide(trials[numerator], trials[denominator],
                                 out=np.full(len(trials), np.nan), where=trials[denominator] > 0)
            np.testing.assert_allclose(trials[column], expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    if include_steps:
        return metadata, trials, events, steps
    return metadata, trials, events


def condition_summary(trials, repetitions=REPETITIONS, seed=SEED):
    keys = [tuple(float(x) for x in key) for key in trials.groupby(["background", "visibility", "coherence"]).groups]
    keys.sort(key=lambda key: (key[0] == -1, key[0], key[2], key[1]))
    outcomes = dict(OUTCOMES)
    if "saccadeQCCloserFraction" in trials:
        outcomes.update(SENSITIVITY_OUTCOME)
    if "firstAcquiredCloser" in trials:
        outcomes.update(FIRST_ACQUISITION_OUTCOME)
    if "trackLeftFraction" in trials:
        outcomes.update(DIRECTION_OUTCOMES)
    rows = []
    for index, (background, visibility, coherence) in enumerate(keys):
        group = trials[(trials.background == background) & (trials.visibility == visibility) & (trials.coherence == coherence)]
        for metric, (column, denominator, numerator) in outcomes.items():
            estimate = trial_bootstrap(group[column], repetitions, seed, index)
            total = int(group[denominator].sum())
            count = int(group[numerator].sum()) if numerator else None
            rows.append(dict(groupIndex=index+1, background=background, visibility=visibility,
                             coherence=coherence, metric=metric, denominatorCount=total,
                             numeratorCount=count, exposureWeightedFraction=count/total if total and count is not None else np.nan,
                             **estimate))
    return pd.DataFrame(rows)


def add_saccade_sensitivity(trials, events, peak_limit=1000.):
    """Keep the legacy primary intact; derive a declared operational QC view."""
    peak_limit = float(peak_limit)
    if not np.isfinite(peak_limit) or peak_limit <= 0:
        raise ValueError("Saccade peak-speed QC sensitivity limit must be positive and finite")
    if "peakSpeedDegPerSec" not in events:
        raise ValueError("Sensitivity requires the saved native detector peak speed")
    result = trials.copy()
    result["nTargetEntryQCEvents"] = 0
    result["nSaccadeQCCloser"] = 0
    result["saccadeQCCloserFraction"] = np.nan
    entries = events[events.status == "target_entry"]
    keep = np.isfinite(entries.peakSpeedDegPerSec) & (entries.peakSpeedDegPerSec <= peak_limit)
    selected = entries[keep]
    for index, trial in result.iterrows():
        values = selected.loc[selected.trialIndex == trial.trialIndex, "choseCloser"]
        result.loc[index, "nTargetEntryQCEvents"] = len(values)
        result.loc[index, "nSaccadeQCCloser"] = int((values == 1).sum())
        if len(values):
            result.loc[index, "saccadeQCCloserFraction"] = float(values.mean())
    diagnostic = dict(peakLimitDegPerSec=peak_limit, thresholdRole="declared operational QC sensitivity; not a validated physiological cutoff",
        appliedToPrimary=False, nPrimaryEntryEvents=len(entries), nSensitivityEntryEvents=len(selected),
        nEntriesAboveLimit=int((entries.peakSpeedDegPerSec > peak_limit).sum()),
        nEntriesMissingPeak=int((~np.isfinite(entries.peakSpeedDegPerSec)).sum()),
        nAllDetectorEventsAboveLimit=int((events.peakSpeedDegPerSec > peak_limit).sum()),
        nPrimaryEligibleTrials=int(trials.saccadeCloserFraction.notna().sum()),
        nSensitivityEligibleTrials=int(result.saccadeQCCloserFraction.notna().sum()))
    return result, diagnostic


def add_first_acquisition(trials, events):
    """Classify the earliest possible target-entry saccade in each trial."""
    columns = ["trialIndex", "eventNo", "stopTimeRelSec", "status", "enteredTarget", "choseCloser"]
    # An ambiguous first landing leaves the trial unresolved, even if there is a clear entry later.
    first = (events.loc[events.status.ne("neither_entered"), columns]
             .sort_values(["trialIndex", "stopTimeRelSec", "eventNo"])
             .drop_duplicates("trialIndex"))
    first = first.rename(columns={
        "eventNo": "firstAcquisitionEventNo",
        "stopTimeRelSec": "firstAcquisitionLandingTimeRelSec",
        "status": "firstAcquisitionStatus",
        "enteredTarget": "firstAcquiredTarget",
        "choseCloser": "firstAcquiredCloser",
    })
    classified = first.firstAcquisitionStatus.eq("target_entry")
    first["firstAcquiredCloser"] = first.firstAcquiredCloser.where(classified)
    result = trials.merge(first, on="trialIndex", how="left", validate="one_to_one", sort=False)
    result["firstAcquisitionStatus"] = result.firstAcquisitionStatus.fillna("no_entry")
    result["nFirstAcquisitionsEligible"] = result.firstAcquiredCloser.notna().astype(int)
    result["nFirstAcquiredCloser"] = result.firstAcquiredCloser.eq(1).astype(int)
    return result


def _labels(summary):
    coherence_varies = summary.coherence.nunique() > 1
    labels = []
    for row in summary.itertuples():
        label = f"{row.visibility:g}"
        if coherence_varies:
            label += f"\nc={row.coherence:g}"
        if row.background == -1:
            label = "No bg\n" + label
        elif summary.background[summary.background != -1].nunique() > 1:
            label = f"bg={row.background:g}\n" + label
        labels.append(label)
    return labels


def _draw(ax, summary, title, ylabel, proportion=False):
    x = np.arange(len(summary))
    labels = _labels(summary)
    for position, row in zip(x, summary.itertuples()):
        color = "#b66a33" if row.background == -1 else "#0e7278"
        if not np.isfinite(row.mean):
            ax.text(position, .5 if proportion else 0, "No eligible\ntrials", ha="center", va="center", fontsize=8, color="#526571")
            continue
        ax.plot(position, row.mean, "o", color=color, markersize=5)
        if row.ciAvailable:
            ax.errorbar(position, row.mean, yerr=[[row.mean-row.lower95], [row.upper95-row.mean]],
                        fmt="none", color=color, capsize=3, linewidth=1.2)
        ax.annotate(f"n={row.nEligibleTrials}", (position, row.mean), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7, color="#526571")
    ax.axhline(.5 if proportion else 0, color="#a6b7bf", linestyle="--", linewidth=.8, zorder=0)
    if proportion:
        ax.set_ylim(-.04, 1.12)
    ax.set_xlim(-.65, len(summary)-.35)
    ax.set_xticks(x, labels)
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("Target visibility", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#e7edef", linewidth=.5)


def _plot(summary, names, titles, filename, proportions=False, nrows=1):
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": "#17354b", "axes.labelcolor": "#17354b"}):
        fig, axes = plt.subplots(nrows, len(names) // nrows, figsize=(10, 3.75 * nrows), squeeze=False)
        for ax, metric, title in zip(axes.flat, names, titles):
            _draw(ax, summary[summary.metric == metric], title,
                  "Mean trial proportion" if proportions else "Mean trial projection (deg)", proportions)
        fig.tight_layout(pad=1.2, w_pad=2)
        fig.savefig(filename, dpi=190, facecolor="white")
        plt.close(fig)


def build_behavior_panels(bundle, output_dir):
    """Return report page dictionaries and machine-readable descriptive results."""
    output = Path(output_dir).resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metadata, trials, events, steps = validate_behavior(bundle["behavior"]["directory"], bundle, include_steps=True)
    peak_limit = float(bundle["behavior"].get("saccade_peak_qc_limit_deg_per_sec", 1000))
    trials, event_qc = add_saccade_sensitivity(trials, events, peak_limit)
    trials = add_first_acquisition(trials, events)
    trial_keys = ["trialIndex", "sessionIndex", "originalTrialIndex", "background", "visibility", "coherence"]
    trials[trial_keys + [
            "nTargetEntryEvents", "saccadeCloserFraction", "nTargetEntryQCEvents", "nSaccadeQCCloser",
            "saccadeQCCloserFraction"]].to_csv(output / "behavior_saccade_sensitivity_trials.csv", index=False)
    trials[trial_keys + [
            "firstAcquisitionStatus", "firstAcquisitionEventNo", "firstAcquisitionLandingTimeRelSec",
            "firstAcquiredTarget", "firstAcquiredCloser"]].to_csv(output / "behavior_first_acquisition_trials.csv", index=False)
    input_file = bundle.get("sm3", {}).get("input_file")
    if input_file:
        trials = add_directional_choice(trials, steps, events, input_file)
        columns = [column for columns in DIRECTION_OUTCOMES.values() for column in columns]
        trials[trial_keys + columns].to_csv(output / "behavior_directional_choice_trials.csv", index=False)
    summary = condition_summary(trials)
    summary.to_csv(output / "behavior_condition_summary.csv", index=False)
    selection_file = figures / "behavior_selection.png"
    bias_file = figures / "behavior_tracking_bias.png"
    _plot(summary, ["tracking_choice", "saccade_choice", "first_acquisition"],
          ["Tracking the nearer target", "chose closer", "acquire first"], selection_file, True)
    _plot(summary, ["reward_bias", "screen_bias", "specific_bias"],
          ["Toward reward", "Toward screen center", "Reward direction orthogonal\nto screen-center direction"], bias_file)
    tracking = summary[summary.metric == "tracking_choice"]
    saccade = summary[summary.metric == "saccade_choice"]
    first = summary[summary.metric == "first_acquisition"]
    rows = [["Visibility", "Tracking nearer / samples", "Chose closer / entries", "First closer / trials", "Trials track / chose / first"]]
    bias_rows = [["Condition", "Reward bias deg [95% CI]", "Trials / native samples"]]
    for tr, sc, acq, label in zip(tracking.itertuples(), saccade.itertuples(), first.itertuples(), _labels(tracking)):
        rows.append([label.replace("\n", " "), f"{tr.numeratorCount:.0f} / {tr.denominatorCount:,}",
                     f"{sc.numeratorCount:.0f} / {sc.denominatorCount:,}",
                     f"{acq.numeratorCount:.0f} / {acq.denominatorCount:,}",
                     f"{tr.nEligibleTrials} / {sc.nEligibleTrials} / {acq.nEligibleTrials}"])
        rb = summary[(summary.groupIndex == tr.groupIndex) & (summary.metric == "reward_bias")].iloc[0]
        text = "No eligible trials" if not np.isfinite(rb["mean"]) else f"{rb['mean']:.3f}" + (f" [{rb.lower95:.3f}, {rb.upper95:.3f}]" if rb.ciAvailable else " [CI unavailable]")
        bias_rows.append([label.replace("\n", " "), text, f"{int(rb.nEligibleTrials)} / {int(rb.denominatorCount):,}"])
    exclusion_names = ["nInvalidOrOutOfBounds", "nModelMissing", "nMAPTiedMax", "nMAPNonTracking", "nRewardTieOrInvalid",
                       "nBothEntered", "nNeitherEntered", "nSaccadeRewardTie", "nInvalidTargetGeometry", "nZeroRewardAxis"]
    exclusions = {name: int(trials[name].sum()) for name in exclusion_names}
    coherence = sorted(float(v) for v in trials.coherence.unique())
    coherence_note = f"Motion coherence is constant at {coherence[0]:g}; these data support no coherence trend." if len(coherence) == 1 else "Each visibility/coherence combination is shown separately; no-background trials remain separate."
    first_closer = int(trials.nFirstAcquiredCloser.sum())
    first_eligible = int(trials.nFirstAcquisitionsEligible.sum())
    first_absent = int(trials.firstAcquisitionStatus.eq("no_entry").sum())
    first_unresolved = len(trials) - first_eligible - first_absent
    selection = dict(title="Choosing the target closer to reward", figure=str(selection_file.relative_to(output)), figure_height=230,
        caption="Dots give equal weight to eligible trials. Bars span the 2.5th to 97.5th percentiles of 1,000 resamples of whole trials within each condition. n counts eligible trials and the dashed 0.5 line provides a visual reference.",
        paragraphs=[
            "Tracking the nearer target uses each trial’s fraction of eligible tracking samples spent on the nearer target. Eligibility requires finite, in-texture native GO gaze, a held-out filtered strict-MAP L/R state, and a unique nearer target at that sample.",
            "Chose closer averages each trial’s fraction of single-target entries toward the nearer target. A saccade starts outside and lands inside the target zone (2.5× saved target radius). The detector uses 30 deg/s, a 1 deg minimum smoothed amplitude, 8 ms–5 s sample support, and five-sample smoothing. Missing gaze, gaps and off-texture segments split detection.",
            f"Acquire first uses the earliest detected target-entering saccade during modeled GO, classified by distance to reward at landing. Trials with no candidate ({first_absent:,}) or an ambiguous first landing ({first_unresolved:,}) are excluded. Gaze already on a target at GO and smooth-pursuit entries fall outside this definition.",
            f"Disjoint sample exclusions (invalid gaze first): invalid/out of bounds {exclusions['nInvalidOrOutOfBounds']:,}; missing model {exclusions['nModelMissing']:,}; N {exclusions['nMAPNonTracking']:,}; MAP ties {exclusions['nMAPTiedMax']:,}; reward ties/invalid {exclusions['nRewardTieOrInvalid']:,}. Event exclusions: neither entry {exclusions['nNeitherEntered']:,}; both {exclusions['nBothEntered']:,}; reward ties {exclusions['nSaccadeRewardTie']:,}; invalid geometry {exclusions['nInvalidTargetGeometry']:,}."],
        table=rows, column_widths=[63,111,104,104,100])
    direction_pages = []
    tracking_time = {}
    selection_trends = {}
    if input_file:
        direction_file = figures / "behavior_directional_choice.png"
        _plot(summary, list(DIRECTION_OUTCOMES),
              ["Track left", "Chose left", "Acquire left first",
               "Track up", "Chose up", "Acquire up first"],
              direction_file, True, nrows=2)
        direction_pages.append(dict(
            title="Choosing left vs right and up vs down",
            figure=str(direction_file.relative_to(output)), figure_height=386,
            caption="Dots give equal weight to eligible trials within each condition. Bars show the 95% interval from 1,000 whole-trial bootstrap draws. n counts eligible trials.",
            paragraphs=[
                "Direction is relative to the two displayed targets. The left target has the smaller screen X coordinate and the upper target the smaller screen Y coordinate. Their ordering can change during a trial.",
                "Tracking uses eligible native samples in a held-out strict-MAP tracking state. Chose uses all qualifying single-target saccade landings. Acquire first uses the earliest detected entry in each trial. Equal target positions along an axis and ambiguous first landings are excluded from that estimate.",
            ],
        ))
        tracking_time = build_tracking_time_panel(bundle, steps, output, trial_bootstrap)
        selection_trends = build_selection_trial_trends(bundle, trials, output)
    bias = dict(title="Tracking-state gaze bias by visibility and coherence", figure=str(bias_file.relative_to(output)), figure_height=230,
        caption="Gaze minus the current displayed inferred target, with no latency correction. Positive projections point toward the named center; they do not establish causal reward attraction. Within-state saccades are included, matching the existing HMM override metric. Controls are geometric projections, not statistical causal adjustments.",
        paragraphs=["The existing bias helper projects unfiltered native gaze error on the same valid tracking-choice sample mask toward reward, toward screen center, and along the reward direction orthogonal to the screen-center direction. Undefined/zero-length axes are excluded separately. Dots average each trial's mean equally; intervals resample whole trials with states fixed.",
                    coherence_note+f" Zero reward-axis samples: {exclusions['nZeroRewardAxis']:,}. This is a same-gaze-conditioned description, not independent tracking validation or population inference."],
        table=bias_rows, column_widths=[100,230,144])
    metrics = plain(dict(schema="cops-human-native-behavior-summary-v1", nTrials=len(trials),
        bootstrap=dict(unit="whole original trial within condition", repetitions=REPETITIONS, seed=SEED,
                       keepUndefinedTrialsInResampling=True, ciMinimumEligibleTrials=2),
        coherenceLevels=coherence, conditionEstimates=summary.to_dict("records"), exclusions=exclusions,
        saccadeSensitivity=event_qc, trackingTime=tracking_time.get("metrics"),
        selectionTrialTrends=selection_trends.get("metrics"),
        firstAcquisition=dict(nEligibleTrials=first_eligible, nCloserFirst=first_closer,
                              nFartherFirst=first_eligible-first_closer, nNoEntryTrials=first_absent,
                              nUnresolvedFirstTrials=first_unresolved),
        counts=dict(nativeGoSamples=int(trials.nNativeGoSamples.sum()), modeledNativeSamples=int(trials.nModeledSamples.sum()),
                    unmodeledNativeSamples=int(trials.nUnmodeledGoSamples.sum()), trackingEligible=int(trials.nTrackingEligible.sum()),
                    detectorEvents=len(events), targetEntryEvents=int(trials.nTargetEntryEvents.sum())),
        sourceMetadata=dict(path=str(Path(bundle["behavior"]["directory"])/"behavior_metadata.json"),
                            sha256=sha256(Path(bundle["behavior"]["directory"])/"behavior_metadata.json"))))
    (output / "behavior_summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    source_files = metadata["_resolved_provenance"] + [str(Path(bundle["behavior"]["directory"]) / "behavior_metadata.json")]
    source_files.extend(tracking_time.get("source_files", []))
    source_files.extend(selection_trends.get("source_files", []))
    return dict(selection_page=selection, direction_pages=direction_pages, tracking_time_page=tracking_time.get("page"),
                selection_trends_page=selection_trends.get("page"), bias_page=bias, metrics=metrics, source_files=source_files,
                methods_notes=["Behavior uses finite native GO gaze and held-out filtered strict-MAP states. Target-entry saccades use the existing native detector, not state switches. Choice fractions condition on explicit eligible samples/events; bias uses current target positions without latency correction. Trial means and whole-trial intervals are descriptive and state-conditioned. Full criteria, exclusions, source hashes and zero-denominator conditions are retained in the behavior artifacts."])
