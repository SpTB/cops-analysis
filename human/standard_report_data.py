"""Prepare portable participant-report data from frozen human analysis outputs.

This module reads frozen QC and SM3 results without changing them. Native gaze
illustrations use the original trial recordings. Calibration panels read
already-computed numeric validation summaries.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

try:
    from .build_human_qc_report import COLORS, GRAY, INK, boolean, style, save
    from .standard_report_gaze_heatmap import build_gaze_heatmap_pages, format_reward_center, relative_from_map_pixels
    from .standard_report_native_gaze import build_native_gaze_pages
except ImportError:
    from build_human_qc_report import COLORS, GRAY, INK, boolean, style, save
    from standard_report_gaze_heatmap import build_gaze_heatmap_pages, format_reward_center, relative_from_map_pixels
    from standard_report_native_gaze import build_native_gaze_pages


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(_plain(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _records(value):
    return value if isinstance(value, list) else ([value] if value else [])


def _recording_date(recording):
    """A session is one participant/day; multiple raw recordings may share it."""
    candidates = [recording.get(name, "") for name in
                  ("recording_date", "session_date", "recorded_start", "recording_start", "session_id")]
    metrics = Path(recording["qc_dir"]) / "report_metrics.json"
    if metrics.is_file():
        candidates.append(_load_json(metrics).get("session_label", ""))
    for candidate in candidates:
        match = re.search(r"(?<!\d)(20\d{2})[-.](\d{2})[-.](\d{2})(?!\d)", str(candidate))
        if match:
            from datetime import date
            return date(*map(int, match.groups())).isoformat()
    raise ValueError("Provide each raw recording's recording_date; do not substitute the analysis date")


def _attach_reward_centers(trials, input_file):
    meta = loadmat(input_file, variable_names=["trialMeta"], simplify_cells=True)["trialMeta"]
    ids = np.atleast_1d(meta["trialIdx"]).astype(int)
    centers = np.asarray(meta["rewardCenterPx"], float).reshape(-1, 2)
    if len(ids) != len(centers) or len(set(ids)) != len(ids) or set(ids) != set(trials.trialIndex):
        raise ValueError("Frozen physical reward centers lack an exact trial mapping")
    if not np.isfinite(centers).all():
        raise ValueError("Missing physical reward center in frozen model input")
    physical = pd.DataFrame(dict(trialIndex=ids, rewardCenterDisplayXpx=centers[:, 0], rewardCenterDisplayYpx=centers[:, 1]))
    return trials.merge(physical, on="trialIndex", validate="one_to_one").sort_values("trialIndex").reset_index(drop=True)


def _reward_peak_ranges(trials, tables, texture_bounds, relative_by_trial):
    """Report the saved reward peak in per-recording main-trial numbering."""
    map_columns = ["rewardCenterXpx", "rewardCenterYpx"]
    display_columns = ["rewardCenterDisplayXpx", "rewardCenterDisplayYpx"]
    ranges = []
    for recording_index, (table, bounds) in enumerate(zip(tables, texture_bounds, strict=True), 1):
        main = table.loc[table.runPhase.eq("main")].sort_values("trialIndex")
        selected = trials.loc[trials.sessionIndex.eq(recording_index)]
        stored = selected[map_columns].to_numpy(float)
        displayed = selected[display_columns].to_numpy(float)
        valid = np.isfinite(stored).all(axis=1)
        offsets = displayed[valid] - stored[valid]
        if len(offsets) and np.allclose(offsets, offsets[0], rtol=0, atol=1e-9):
            # Both tables agree on the recording's reward-map origin. The
            # frozen QC table also carries centers for the control trials.
            coordinates = main[map_columns].to_numpy(float) + offsets[0]
        else:
            # A single map-to-display origin was not established. Retain
            # the directly mapped coordinates from the frozen model input.
            coordinates = selected.set_index("originalTrialIndex")[display_columns].reindex(
                main.trialIndex).to_numpy(float)
        bounds = np.asarray(bounds, float)
        centers = []
        for original, coordinate in zip(main.trialIndex, coordinates, strict=True):
            display = tuple(coordinate) if np.isfinite(coordinate).all() else None
            relative = relative_by_trial.get((recording_index, int(original)))
            if relative is None and display is not None and bounds.shape == (4,):
                relative = relative_from_map_pixels(coordinate - bounds[:2], bounds[2:] - bounds[:2])
            centers.append((display, relative))
        first = 1
        for (display, relative), consecutive in groupby(centers):
            length = sum(1 for _ in consecutive)
            last = first + length - 1
            ranges.append(dict(recordingIndex=recording_index, firstMainTrial=first,
                               lastMainTrial=last, displayPx=display, stimulusRelative=relative))
            first = last + 1
    return ranges


def _reward_peak_sentence(ranges):
    if not ranges:
        return ""
    multiple_recordings = len({row["recordingIndex"] for row in ranges}) > 1
    parts = []
    for row in ranges:
        context = f"R{row['recordingIndex']} " if multiple_recordings else ""
        first, last = row["firstMainTrial"], row["lastMainTrial"]
        trial_range = f"main trial {first}" if first == last else f"main trials {first}-{last}"
        center = row["stimulusRelative"]
        location = format_reward_center(center) if center is not None else "unavailable"
        parts.append(f"{location} on {context}{trial_range}")
    locations = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return (f"The saved reward peak was {locations}. "
            "Coordinates within the stimulus field run from [0, 0] at the upper left to [1, 1] at the lower right.")


def _num(value, digits=2):
    return f"{float(value):.{digits}f}" if value is not None and np.isfinite(float(value)) else "NA"


def _fold_policy_prose(bundle, n_sessions, n_recordings):
    """Describe the frozen policy, never infer recording balance from pooling."""
    settings = bundle.get("scientific_settings", {})
    policy = settings.get("fold_policy", "condition_balanced")
    note = str(settings.get("fold_policy_note", "")).strip()
    if policy == "recording_condition_balanced" and n_sessions == 1 and n_recordings > 1:
        paragraph = "Whole-trial folds are balanced by recording and condition within this one-day session; held-out trials do not test a new recording or day."
        methods = "Whole-trial folds are frozen before fitting. Where multiple recordings are pooled, recording-by-condition counts are balanced within the one-day session; this evaluates held-out trials within included recordings, not a new recording or day."
    elif policy == "recording_condition_balanced" and n_recordings > 1:
        paragraph = "Whole-trial folds are balanced by recording and condition within the included sessions; held-out trials do not test a new recording or day."
        methods = "Whole-trial folds are frozen before fitting and balanced by recording and condition. This evaluates held-out trials within included recordings, not a new recording or day."
    else:
        paragraph = "Whole-trial folds are balanced by condition within the included recording(s); held-out trials do not test a new recording or day."
        methods = "Whole-trial folds are frozen before fitting and balanced by condition. This evaluates held-out trials within included recordings, not a new recording or day."
        if note:
            detail = note.rstrip(".") + "."
            paragraph += " " + detail
            methods += " " + detail
    return paragraph, methods


def _weighted_finite(native):
    counts = np.asarray([r["nEyeSamplesMain"] for r in native], float)
    fractions = np.asarray([r["weightedFiniteFractionMain"] for r in native], float)
    if np.any(counts <= 0) or np.any(~np.isfinite(fractions)) or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError("Invalid native sample denominators/fractions")
    return float(np.sum(counts * fractions) / counts.sum()), int(counts.sum())


def _selection_accounting(bundle, n_model_trials):
    summary = dict(bundle.get("selection_summary", {}))
    defaults = dict(main_attempts=n_model_trials, completed_main_attempts=n_model_trials,
                    sm3_eligible_trials=n_model_trials, one_target_main=0, aborted_or_unscored_main=0,
                    unobserved_two_target_main=0)
    for key, value in defaults.items():
        summary.setdefault(key, value)
        summary[key] = int(summary[key])
    if summary["sm3_eligible_trials"] != n_model_trials or not (
        summary["main_attempts"] >= summary["completed_main_attempts"] >= n_model_trials >= 0):
        raise ValueError("Attempt/completion/eligible model-trial counts disagree")
    return summary


def _recording_inventory_counts(bundle, tables):
    """Keep full recording inventory distinct from files with eligible QC."""
    contributing_phases = pd.concat(tables).runPhase.value_counts().to_dict()
    contributing_saved = sum(len(table) for table in tables)
    records = bundle.get("recordings", [])
    if records and all("n_saved_trials" in row and "phase_counts" in row for row in records):
        phases = {}
        for row in records:
            for phase, count in row["phase_counts"].items():
                phases[phase] = phases.get(phase, 0) + int(count)
        saved = sum(int(row["n_saved_trials"]) for row in records)
        if sum(phases.values()) != saved or saved < contributing_saved:
            raise ValueError("Full recording inventory saved/phase counts disagree")
        scope = "All inventoried recordings, including zero-eligible recordings"
    else:
        saved, phases = contributing_saved, contributing_phases
        scope = "Contributing QC recordings only; full saved-record counts unavailable"
    return dict(nSavedTrials=saved, phaseCounts=phases, scope=scope,
                nContributingSavedTrials=contributing_saved, contributingPhaseCounts=contributing_phases)


def _native_gaze_page(recording, qc, mapping, figure_dir, recording_index=1):
    """Render frozen numeric traces; scientific QC caches never need a PNG."""
    directory = Path(recording["qc_dir"])
    csv_file, png_file = directory / "representative_gaze.csv", directory / "representative_gaze.png"
    target = Path(figure_dir) / "representative_gaze.png"
    if csv_file.is_file():
        gaze = pd.read_csv(csv_file, float_precision="round_trip")
        required = {"trialIndex", "timeFromGoSec", "visibility", "gazeXdeg", "gazeYdeg",
                    "target1Xpx", "target1Ypx", "target2Xpx", "target2Ypx"}
        if not required <= set(gaze):
            raise ValueError("Frozen representative-gaze CSV is missing trace columns")
        gaze = gaze[gaze.timeFromGoSec.ge(0) & np.isfinite(gaze.timeFromGoSec)].copy()
        ids = sorted(gaze.trialIndex.unique())
        if not ids:
            raise ValueError("Frozen representative-gaze CSV has no GO traces")
        saved_scope = "the saved GO trace"
        geometry = qc["geometry"]
        cx, cy = geometry["fixationCenterPx"]
        dpp = np.degrees(np.arctan((geometry["monitorWidthCm"]/2)/geometry["viewingDistanceCm"]))/(geometry["screenRect"][2]/2)
        fig, axes = plt.subplots(2, len(ids), figsize=(11.2, 5.3), sharex=True, squeeze=False, layout="constrained")
        for column, original in enumerate(ids):
            data = gaze[gaze.trialIndex == original].sort_values("timeFromGoSec")
            for row, axis in enumerate(("X", "Y")):
                center = cx if axis == "X" else cy
                ax = axes[row, column]
                ax.plot(data.timeFromGoSec, (data[f"target1{axis}px"]-center)*dpp, color="#3678ad", label="Saved target 1", linewidth=1)
                ax.plot(data.timeFromGoSec, (data[f"target2{axis}px"]-center)*dpp, color="#c86a46", label="Saved target 2", linewidth=1)
                ax.plot(data.timeFromGoSec, data[f"gaze{axis}deg"], color="#273b42", label="Native gaze", linewidth=.75, alpha=.9)
                style(ax, "Time from GO (s)" if row == 1 else None, f"{axis} position (deg)")
                ax.set_xlim(0, gaze.timeFromGoSec.max())
            axes[0, column].set_title(f"Source trial {int(original)} | visibility {data.visibility.iloc[0]:g}", loc="left")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, fontsize=8, loc="upper center",
                   bbox_to_anchor=(.5, 0))
        fig.suptitle("Native gaze and frame-mapped targets | saved GO traces", fontsize=14, fontweight="semibold")
        save(fig, Path(figure_dir), "representative_gaze")
        evidence = dict(role="frozen_native_gaze_csv", path=str(csv_file), sha256=_sha(csv_file))
    elif png_file.is_file():
        shutil.copy2(png_file, target)
        ids = qc.get("illustrativeTrialIndices", [])
        saved_scope = "the displayed part of each saved GO trace"
        evidence = dict(role="frozen_native_gaze_png", path=str(png_file), sha256=_sha(png_file))
    else:
        raise FileNotFoundError("Native illustration requires a frozen representative_gaze.csv or existing PNG")
    examples = []
    for original in ids:
        row = mapping[(mapping.sessionIndex == recording_index) & (mapping.originalTrialIndex == original)]
        if len(row) != 1:
            raise ValueError("Illustrative native-gaze source trial lacks one exact analysis mapping")
        examples.append(f"source trial {int(original)} = analysis trial {int(row.globalTrialIndex.iloc[0])}")
    page = dict(title="Illustrative native gaze", figure="_qc/figures/representative_gaze.png", figure_height=300,
        caption=f"Recording {recording['session_id']}: " + "; ".join(examples) + f". Native unfiltered gaze for {saved_scope}. Targets use saved frame logs.",
        paragraphs=["This archived QC illustration uses the first contributing recording's saved examples. Full trial phases, additional conditions and reward guides require its raw recording."])
    return page, evidence


def _sum_histograms(qcs):
    out = deepcopy(qcs[0]["timingHistograms"])
    for q in qcs[1:]:
        h = q["timingHistograms"]
        for name in ("flipIntervalEdgesMs", "eyeIntervalEdgesMs"):
            if not np.array_equal(out[name], h[name]):
                raise ValueError("Histogram edges differ; never sum incompatible bins")
        for name in ("flipIntervalCounts", "eyeIntervalCounts"):
            out[name] = (np.asarray(out[name]) + np.asarray(h[name])).tolist()
        for name in ("nFlipIntervals", "nEyeIntervals", "flipIntervalsOutsideBins", "eyeIntervalsOutsideBins"):
            out[name] += h[name]
    return out


def _load_mapping(bundle, session_tables):
    path = bundle["sm3"].get("mapping_file")
    if path:
        mapping = pd.read_csv(path, float_precision="round_trip", dtype={"sessionLabel": str})
        required = {"globalTrialIndex", "sessionIndex", "originalTrialIndex"}
        if not required.issubset(mapping):
            raise ValueError("Pooled mapping is missing explicit source keys")
    elif len(session_tables) == 1:
        table = session_tables[0]
        ids = table.loc[boolean(table.selectedForCCG), "trialIndex"].astype(int)
        mapping = pd.DataFrame(dict(globalTrialIndex=ids, sessionIndex=1, originalTrialIndex=ids))
    else:
        raise ValueError("Multiple sessions require an explicit global/source mapping")
    if mapping.globalTrialIndex.duplicated().any() or mapping.duplicated(["sessionIndex", "originalTrialIndex"]).any():
        raise ValueError("Duplicate global/source trial keys")
    return mapping.sort_values("globalTrialIndex").reset_index(drop=True)


def _pool_trials(tables, mapping, session_ids):
    rows = []
    for i, (table, session_id) in enumerate(zip(tables, session_ids), 1):
        chosen = table.loc[boolean(table.selectedForCCG)].copy()
        part = mapping[mapping.sessionIndex == i]
        if set(part.originalTrialIndex) != set(chosen.trialIndex):
            raise ValueError("QC selected trials and pooled mapping disagree")
        chosen = chosen.rename(columns={"trialIndex": "originalTrialIndex"}).merge(
            part[["globalTrialIndex", "originalTrialIndex"]], on="originalTrialIndex", validate="one_to_one")
        chosen["trialIndex"] = chosen.globalTrialIndex.astype(int)
        chosen["sessionIndex"], chosen["sessionId"] = i, session_id
        rows.append(chosen)
    result = pd.concat(rows, ignore_index=True).sort_values("trialIndex")
    if len(result) != len(mapping):
        raise ValueError("Not every mapped main trial survived QC assembly")
    for field, source in (("background", "background"), ("visibility", "visibility")):
        if source in mapping:
            expected = mapping.set_index("globalTrialIndex").loc[result.trialIndex, source].to_numpy()
            if not np.array_equal(result[field], expected):
                raise ValueError("QC conditions disagree with pooled source mapping")
    return result.reset_index(drop=True)


def _session_lines(ax, trials):
    for recording_index, part in trials.groupby("sessionIndex", sort=True):
        first, last = part.trialIndex.min(), part.trialIndex.max()
        if first != trials.trialIndex.min():
            ax.axvline(first - .5, color=GRAY, linestyle="--", linewidth=.85, alpha=.8)
        ax.text((first + last) / 2, .98, f"R{int(recording_index)}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=GRAY)


def _qc_figures(trials, groups, qc, out, identity):
    labels = ["Clear" if r.background == -1 else f"{r.visibility:g}" for r in groups.itertuples()]
    colors = ["#263c49" if r.background == -1 else COLORS.get(round(r.visibility, 6), GRAY) for r in groups.itertuples()]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.7), layout="constrained")
    axes[0, 0].bar(np.arange(len(groups)), groups.nTrialsRequested, color=colors, width=.64)
    axes[0, 0].set_xticks(np.arange(len(groups)), labels)
    style(axes[0, 0], "Target visibility; Clear = no background", "Main trials")
    axes[0, 0].set_title("A   Condition coverage", loc="left")
    axes[0, 1].plot(trials.trialIndex, 100 * trials.goValidFraction, "o-", color="#137b83", markersize=3, linewidth=1)
    axes[0, 1].set_ylim(max(0, 100 * trials.goValidFraction.min() - .25), 100.08)
    style(axes[0, 1], "Analysis trial index", "Valid GO gaze (%)")
    axes[0, 1].set_title("B   Either-eye sample support", loc="left")
    axes[1, 0].plot(trials.trialIndex, trials.pointsEarned, "o-", color="#ad7334", markersize=3, linewidth=1)
    style(axes[1, 0], "Analysis trial index", "Task points earned")
    axes[1, 0].set_title("C   Per-trial reward", loc="left")
    _session_lines(axes[0, 1], trials); _session_lines(axes[1, 0], trials)
    for i, row in enumerate(groups.itertuples()):
        part = trials[(trials.background == row.background) & (trials.visibility == row.visibility)]
        axes[1, 1].scatter(i + np.linspace(-.12, .12, len(part)), part.medianNearestTargetDistanceDeg,
                           s=18, color=colors[i], alpha=.75)
        axes[1, 1].plot([i - .23, i + .23], [part.medianNearestTargetDistanceDeg.median()] * 2,
                        color=colors[i], linewidth=2.2)
    axes[1, 1].set_xticks(np.arange(len(groups)), labels)
    style(axes[1, 1], "Target visibility; Clear = no background", "Nearest-target distance (deg)")
    axes[1, 1].set_title("D   Median per-trial geometric error", loc="left")
    fig.suptitle(identity + " | Coverage and descriptive performance", fontsize=14, fontweight="semibold")
    save(fig, out, "qc_overview")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.7), layout="constrained")
    h = qc["timingHistograms"]
    edges = np.asarray(h["flipIntervalEdgesMs"]); counts = np.asarray(h["flipIntervalCounts"])
    axes[0, 0].bar((edges[:-1] + edges[1:]) / 2, counts, width=np.diff(edges) * .95, color="#187f87")
    axes[0, 0].set_yscale("log"); axes[0, 0].set_xlim(0, min(60, edges[-1]))
    axes[0, 0].axvline(1000 / qc["savedRefreshRateHz"], color="#bd6d3c", linestyle="--", label="Saved refresh estimate")
    axes[0, 0].axvline(1000 * trials.recordedRefreshIntervalSec.median(), color=INK, linestyle=":", label="Recorded sync interval")
    axes[0, 0].legend(fontsize=7.5)
    axes[0, 0].text(.98, .64, "View: 0-60 ms; longer intervals\nremain visible in panel B", transform=axes[0, 0].transAxes, ha="right", fontsize=7.5, color=GRAY)
    style(axes[0, 0], "Recorded interval between flips (ms)", "Intervals (log scale)")
    axes[0, 0].set_title("A   Realized display cadence", loc="left")
    axes[0, 1].plot(trials.trialIndex, 1000 * trials.maxFlipIntervalSec, "o-", markersize=3, color="#bb633b")
    style(axes[0, 1], "Analysis trial index", "Longest recorded flip interval (ms)")
    axes[0, 1].set_title("B   Long display intervals", loc="left")
    axes[1, 0].bar(trials.trialIndex, trials.missedRefreshes, color="#b6793c", width=.8)
    style(axes[1, 0], "Analysis trial index", "Missed refresh slots (saved diagnostic)")
    axes[1, 0].set_title("C   Cadence flags by trial", loc="left")
    _session_lines(axes[0, 1], trials); _session_lines(axes[1, 0], trials)
    edges = np.asarray(h["eyeIntervalEdgesMs"]); counts = np.asarray(h["eyeIntervalCounts"])
    axes[1, 1].bar((edges[:-1] + edges[1:]) / 2, counts, width=np.diff(edges) * .95, color="#5269a0")
    axes[1, 1].set_yscale("log"); axes[1, 1].set_xlim(0, 6)
    style(axes[1, 1], "Native tracker sample interval (ms)", "Intervals (log scale)")
    axes[1, 1].set_title("D   Native EyeLink timing", loc="left")
    fig.suptitle("Timing quality | keep observed clocks separate from metadata", fontsize=14, fontweight="semibold")
    save(fig, out, "timing_quality")


def _timing_data(sessions, qcs, trials):
    intervals, onset, drift, sources = [], [], [], []
    for i, (s, qc) in enumerate(zip(sessions, qcs), 1):
        directory = s.get("timing_dir")
        if not directory or not (Path(directory) / "timing_summary.json").is_file():
            continue
        directory = Path(directory); summary = _load_json(directory / "timing_summary.json")
        if summary["provenance"]["rawSha256"] != qc["rawSourceSha256"]:
            raise ValueError("Timing/QC source hashes differ")
        ids = trials.loc[trials.sessionIndex == i, "originalTrialIndex"]
        frame = pd.read_csv(directory / "flip_intervals.csv", usecols=["trialIndex", "syncActive", "intervalSec", "lateRelativeToSavedSync", "missedRefreshSlots"])
        frame = frame[frame.trialIndex.isin(ids) & boolean(frame.syncActive)]
        intervals.extend(frame.intervalSec.to_numpy())
        source = dict(sessionId=s["session_id"], nActiveIntervals=len(frame), nLateIntervals=int(boolean(frame.lateRelativeToSavedSync).sum()),
                      missedRefreshSlots=int(frame.missedRefreshSlots.sum()), summaryPath=str(directory / "timing_summary.json"))
        target = pd.read_csv(directory / "target_first_onsets.csv", usecols=["trialIndex", "interiorInterval", "nextOnsetIntervalMs"])
        target = target[target.trialIndex.isin(ids) & boolean(target.interiorInterval)]
        onset.extend(target.nextOnsetIntervalMs[np.isfinite(target.nextOnsetIntervalMs)].to_numpy())
        t = pd.read_csv(directory / "timing_by_trial.csv")
        t = t[t.trialIndex.isin(ids)]
        drift.extend(t.finalScheduleDriftMs.to_numpy())
        source["maximumPositiveScheduleDriftMs"] = float(t.maxPositiveScheduleDriftMs.max())
        source["maximumFinalScheduleDriftMs"] = float(t.finalScheduleDriftMs.max())
        sources.append(source)
    return dict(sources=sources, nSourcesSupplied=len(sources), nSourcesExpected=len(sessions),
                allSourcesSupplied=len(sources) == len(sessions), nActiveIntervals=len(intervals),
                nLateIntervals=sum(s["nLateIntervals"] for s in sources),
                medianActiveIntervalMs=float(1000 * np.median(intervals)) if intervals else None,
                nInteriorTargetIntervals=len(onset), medianInteriorTargetIntervalMs=float(np.median(onset)) if onset else None,
                medianFinalScheduleDriftMs=float(np.median(drift)) if drift else None,
                maximumPositiveScheduleDriftMs=max((s["maximumPositiveScheduleDriftMs"] for s in sources), default=None))


def _epoch_data(sessions, qcs, mapping):
    epochs, validations = [], []
    for session_index, (session, qc) in enumerate(zip(sessions, qcs), 1):
        path = Path(session["qc_dir"]) / "calibration_validation.csv"
        source_validation = pd.read_csv(path, float_precision="round_trip")
        for original in _records(qc.get("calibrationEpochs")):
            epoch = deepcopy(original); epoch["sourceEpochId"] = original["epochId"]
            epoch["epochId"] = len(epochs) + 1; epoch["sessionIndex"] = session_index
            epoch["sessionId"] = session["session_id"]
            ids = mapping[(mapping.sessionIndex == session_index) & mapping.originalTrialIndex.isin(original["originalTrialIndices"])].globalTrialIndex.astype(int).tolist()
            if len(ids) != original["nMainTrials"]:
                raise ValueError("Calibration coverage does not match pooled source mapping")
            epoch["globalTrialIndices"] = ids
            table = source_validation[source_validation.epochId == original["epochId"]].copy()
            if len(table) != original["validationPresentations"]:
                raise ValueError("Calibration presentation count differs from QC metadata")
            table["epochId"] = epoch["epochId"]; table["sessionId"] = session["session_id"]
            epochs.append(epoch); validations.append(table)
    return epochs, pd.concat(validations, ignore_index=True) if validations else pd.DataFrame()


def _calibration_vectors(epoch, validation):
    """Read only compact numeric validation summaries, not calibration eye data."""
    path = Path(epoch["calibrationFile"])
    if not path.is_file():
        return pd.DataFrame()
    if _sha(path) != epoch["sourceSha256"]:
        raise ValueError("Calibration source hash differs from frozen QC evidence")
    ex = loadmat(path, variable_names=["ex"], simplify_cells=True)["ex"]
    summaries = np.atleast_1d(ex["eyeCal"]["validation"]["summary"])
    if len(summaries) != len(validation):
        raise ValueError("Calibration source/derived validation counts differ")
    rows = []
    for index, summary in enumerate(summaries, 1):
        target = np.asarray(summary["targetDeg"], float).reshape(2)
        error = np.asarray(summary["errorDeg"], float).reshape(2, 2)
        gaze = np.asarray(summary["gazeDeg"], float).reshape(2, 2)
        radial = np.asarray(summary["radialErrorDeg"], float).reshape(2)
        if not np.allclose(gaze - target, error, equal_nan=True, atol=1e-10):
            raise ValueError("Signed validation error is inconsistent with saved target/gaze means")
        if not np.allclose(np.linalg.norm(error, axis=1), radial, equal_nan=True, atol=1e-10):
            raise ValueError("Signed/radial validation errors disagree")
        reference = validation.loc[validation.presentationIndex == index]
        if len(reference) != 1:
            raise ValueError("Missing/duplicate calibration presentation")
        reference = reference.iloc[0]
        if not np.allclose([reference.targetXdeg, reference.targetYdeg], target, atol=1e-9):
            raise ValueError("Calibration validation target differs from frozen CSV")
        if not np.allclose([reference.rightRadialErrorDeg, reference.leftRadialErrorDeg], radial, equal_nan=True, atol=1e-9):
            raise ValueError("Calibration errors differ from frozen CSV")
        for eye, name in enumerate(("right", "left")):
            rows.append(dict(epochId=epoch["epochId"], sessionId=epoch["sessionId"], presentationIndex=index,
                eye=name, targetXdeg=target[0], targetYdeg=target[1], gazeXdeg=gaze[eye, 0], gazeYdeg=gaze[eye, 1],
                errorXdeg=error[eye, 0], errorYdeg=error[eye, 1], radialErrorDeg=radial[eye],
                nSamples=int(np.asarray(summary["nSamples"]).reshape(2)[eye])))
    return pd.DataFrame(rows)


def _calibration_figure(epoch, validation, vectors, out, name):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), layout="constrained")
    targets = validation[["targetXdeg", "targetYdeg"]].drop_duplicates().sort_values(["targetYdeg", "targetXdeg"])
    point_ids = {tuple(row): i + 1 for i, row in enumerate(targets.to_numpy())}
    for j, (eye, color) in enumerate((("right", "#315b9c"), ("left", "#c86a46"))):
        ax = axes[0, j]
        if len(vectors):
            v = vectors[vectors.eye == eye]
            ax.scatter(v.targetXdeg, v.targetYdeg, marker="+", color=INK, s=36, label="Validation target")
            ax.quiver(v.targetXdeg, v.targetYdeg, v.errorXdeg, v.errorYdeg, color=color,
                      angles="xy", scale_units="xy", scale=1, width=.0035, alpha=.75)
            ax.scatter(v.gazeXdeg, v.gazeYdeg, s=9, color=color, alpha=.7, label="Saved mean gaze")
            for point, location in point_ids.items():
                ax.annotate(str(location), point, xytext=(4, -5), textcoords="offset points", fontsize=5.5, color=INK)
            ax.legend(fontsize=7.3, loc="upper right")
        else:
            ax.scatter(validation.targetXdeg, validation.targetYdeg, c=validation[eye + "RadialErrorDeg"], cmap="viridis", s=30)
            ax.text(.02, .02, "Signed summary unavailable; colors show radial error", transform=ax.transAxes, fontsize=7)
        ax.set_aspect("equal", adjustable="datalim"); ax.invert_yaxis()
        style(ax, "Display X (deg)", "Display Y (deg; down positive)")
        ax.set_title(f"{'A' if j == 0 else 'B'}   {eye.capitalize()} eye: measured target-to-gaze offsets", loc="left")
    for eye, color, offset in (("right", "#315b9c", -.13), ("left", "#c86a46", .13)):
        x = np.asarray([point_ids[(r.targetXdeg, r.targetYdeg)] for r in validation.itertuples()])
        axes[1, 0].scatter(x + offset, validation[eye + "RadialErrorDeg"], s=13, color=color, alpha=.6, label=eye.capitalize())
        axes[1, 1].plot(validation.presentationIndex, validation[eye + "RadialErrorDeg"], "o-", markersize=2.5, linewidth=.8, color=color, label=eye.capitalize())
    axes[1, 0].set_xticks(range(1, len(targets) + 1)); axes[1, 0].tick_params(axis="x", labelsize=6.5)
    style(axes[1, 0], "Validation location (Y, then X order; all repeated presentations)", "Radial error (deg)")
    axes[1, 0].set_title("C   Per-location error distributions", loc="left"); axes[1, 0].legend(fontsize=8)
    style(axes[1, 1], "Presentation order", "Radial error (deg)")
    axes[1, 1].set_title("D   Every validation presentation", loc="left"); axes[1, 1].legend(fontsize=8)
    fig.suptitle(f"Calibration epoch {epoch['epochId']} | {Path(epoch['calibrationFile']).name}", fontsize=14, fontweight="semibold")
    fig.supxlabel("Arrows show saved mean-gaze errors at their actual size; these are calibration validation results, not task-tracking precision.", fontsize=8.2)
    save(fig, out, name)


def _calibration_pages(epochs, validation, output, relative):
    pages, vectors_all, missing = [], [], []
    for epoch in epochs:
        table = validation[validation.epochId == epoch["epochId"]].copy()
        if table.empty:
            missing.append([epoch["epochId"], epoch["sessionId"], len(epoch["globalTrialIndices"]),
                f"{epoch['firstOriginalTrialIndex']}-{epoch['lastOriginalTrialIndex']}"])
            continue
        vectors = _calibration_vectors(epoch, table)
        if len(vectors):
            vectors_all.append(vectors)
        name = f"calibration_epoch_{epoch['epochId']}"
        _calibration_figure(epoch, table, vectors, output, name)
        stats = []
        for eye in ("right", "left"):
            errors = table[eye + "RadialErrorDeg"].dropna()
            stats.append([eye.capitalize(), len(errors), _num(errors.median()), _num(errors.quantile(.95)), _num(errors.max()),
                          _num(table[eye + "SpreadXpx"].median()), _num(table[eye + "SpreadYpx"].median())])
        ids = epoch["globalTrialIndices"]
        pages.append(dict(title=f"Calibration epoch {epoch['epochId']}: {Path(epoch['calibrationFile']).name}",
            figure=f"{relative}/{name}.png", figure_height=340,
            caption=f"Recording {epoch['sessionId']}; {len(table)} presentations. Applied to {len(ids)} main trials (analysis indices {min(ids)}-{max(ids)}); original source indices {epoch['firstOriginalTrialIndex']}-{epoch['lastOriginalTrialIndex']}.",
            paragraphs=["Each eye retains its own measured offset and radial error. Repeated location measurements remain separate. Later calibrations are not retroactively applied to earlier trials."],
            table=[["Eye", "Valid n", "Median error (deg)", "95th pct (deg)", "Max (deg)", "Median SD X (px)", "Median SD Y (px)"]] + stats,
            column_widths=[44, 42, 83, 72, 60, 98, 100]))
    if missing:
        pages.append(dict(title="Calibration coverage without validation measurements",
            paragraphs=["Trials retain their original calibration. The epochs below have no saved validation measurements available for plotting or error summaries."],
            table=[["Epoch", "Recording", "Model trials", "Original trial range"]] + missing,
            column_widths=[58, 145, 104, 192]))
    return pages, pd.concat(vectors_all, ignore_index=True) if vectors_all else pd.DataFrame()


def _map_state(probability):
    a, b, c = np.moveaxis(np.asarray(probability), -1, 0)
    state = np.zeros(a.shape, dtype=int)
    state[(a > b) & (a > c)] = 1; state[(b > a) & (b > c)] = 2
    return state


def _training_objective(model, result):
    data = model["sensory_model"]["_data"]
    weights = [int(data["mask"][fit["train_rows"]].sum()) for fit in result["condition_fits"]]
    return _weighted_nll([fit["train_nll_per_obs"] for fit in result["condition_fits"]], weights)


def _weighted_nll(values, weights):
    """A zero-observation condition has no NLL contribution, including NaN."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if values.shape != weights.shape or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Invalid NLL observation weights")
    keep = weights > 0
    if np.any(~np.isfinite(values[keep])):
        raise ValueError("A positive-observation condition has a nonfinite NLL")
    return float(np.average(values[keep], weights=weights[keep])) if keep.any() else np.nan


def _fit_data(sm3):
    import joblib
    root = Path(sm3["fit_dir"]); model = joblib.load(root / "sm3_model.joblib")
    config = _load_json(root / "fit_config.json"); diagnostic = _load_json(root / "fit_diagnostics.json")
    if config["input_export_sha256"] != _sha(sm3["input_file"]) or config["raw_source_sha256"] != _sha(sm3["source_file"]):
        raise ValueError("Frozen fit/input/source provenance mismatch")
    parameters = pd.read_csv(root / "parameters_by_fold_condition.csv", float_precision="round_trip")
    folds = pd.read_csv(root / "folds.csv", float_precision="round_trip")
    history, starts_audit = [], []
    score = np.asarray(model["cv_observation_mask"], bool)
    for index, path in enumerate(sorted(root.glob("start_[0-9][0-9].joblib")), 1):
        start = joblib.load(path)
        if not np.array_equal(start["fold_for_row"], model["fold_for_row"]) or not np.array_equal(start["cv_observation_mask"], score):
            raise ValueError("Optimizer starts use different folds or observation support")
        cells = []
        for result in start["fold_results"]:
            for entry in result["block_history"]:
                history.append(dict(start=index, fold=result["fold"], **entry))
            values = np.asarray([entry["nll_per_obs"] for entry in result["block_history"]])
            improvement = float(values[-2] - values[-1]) if len(values) > 1 else None
            threshold = config["block_tol"] * max(1, abs(values[-2])) if len(values) > 1 else None
            cells.append(dict(fold=result["fold"], cycles=len(values), trainObjective=_training_objective(start, result),
                lastImprovement=improvement, stoppingThreshold=threshold, reachedCycleBudget=len(values) >= config["block_cycles"],
                optimizerSuccess=all(fit["optimizer_success"] for fit in result["condition_fits"])))
        starts_audit.append(dict(start=index, sha256=_sha(path), folds=cells,
            heldOutNll=start["cv_metrics"]["nll_per_observation"],
            filteredMapAgreementWithSelected=float(np.mean(_map_state(start["cv_filtered"])[score] == _map_state(model["cv_filtered"])[score]))))
    if len(starts_audit) != len(config["starts"]):
        raise ValueError("Not every configured optimizer start is available")
    for i, selected in enumerate(diagnostic["optimizer_start_selection"]):
        objectives = [s["folds"][i]["trainObjective"] for s in starts_audit]
        if selected["selected_start"] != int(np.argmin(objectives)) + 1:
            raise ValueError("Selected optimizer start is not the training-objective minimum")
    conditions = []
    for (bg, vis), rows in parameters.groupby(["backgroundNoiseLvl", "targetVisibility"]):
        n = rows.test_n_obs.sum()
        conditions.append(dict(background=float(bg), visibility=float(vis), nObservations=int(n),
            heldOutNll=_weighted_nll(rows.test_nll_per_obs, rows.test_n_obs)))
    selected_folds = []
    for result in model["fold_results"]:
        rows = parameters[parameters.fold == result["fold"]]
        observed = rows.test_n_obs.sum(); fit = result["condition_fits"][0]
        held = folds[folds.fold == result["fold"]]
        selected_folds.append(dict(fold=result["fold"], nTrainTrials=len(folds) - len(held), nTestTrials=len(held),
            nTestObservations=int(observed), heldOutNll=_weighted_nll(rows.test_nll_per_obs, rows.test_n_obs),
            selectedStart=diagnostic["optimizer_start_selection"][result["fold"] - 1]["selected_start"],
            cycles=len(result["block_history"]), latencyMs=fit["sensorimotor_latency_ms"],
            betaVelocity=fit["beta_velocity"], sigmaMotorDeg=fit["sigma_motor"], theta=np.asarray(result["theta"]).tolist()))
    bounds = []
    for row in parameters.itertuples():
        for parameter, bounds_key in (("sensory_sd_zero_speed", "sensory_sd_bounds"), ("p_switch", "p_switch_bounds"),
            ("sigma_motor", "sigma_bounds"), ("beta_velocity", "beta_velocity_bounds"), ("sensorimotor_latency_ms", "sensorimotor_latency_bounds_ms")):
            lo, hi = model["config"][bounds_key]; value = getattr(row, parameter)
            for side, edge in (("lower", lo), ("upper", hi)):
                if np.isclose(value, edge, rtol=1e-5, atol=1e-7):
                    bounds.append(dict(fold=int(row.fold), condition=int(row.condition_index), parameter=parameter, bound=side, value=value))
    steps = np.asarray(model["sensory_model"]["_data"]["step"])
    key_mask = np.isfinite(steps) & (steps >= 1) & (steps == np.floor(steps))
    if np.any(score & ~key_mask):
        raise ValueError("Scored model observation lacks an original step key")
    theta_hits = []
    slope_lo, slope_hi = model["config"]["difficulty_slope_bounds"]
    low = np.asarray([np.log(model["config"]["hazard_rate_bounds"][0]), slope_lo, slope_lo,
                      np.log(model["config"]["hazard_rate_bounds"][0]), slope_lo, slope_lo])
    high = np.asarray([np.log(model["config"]["hazard_rate_bounds"][1]), slope_hi, slope_hi,
                       np.log(model["config"]["hazard_rate_bounds"][1]), slope_hi, slope_hi])
    theta_names = ["log acquisition baseline", "acquisition background slope", "acquisition visibility slope",
                   "log loss baseline", "loss background slope", "loss visibility slope"]
    for result in model["fold_results"]:
        for index, value in enumerate(result["theta"]):
            for side, bound in (("lower", low[index]), ("upper", high[index])):
                if np.isclose(value, bound, rtol=1e-5, atol=1e-7):
                    theta_hits.append(dict(fold=result["fold"], parameter=theta_names[index], bound=side, value=float(value)))
    occupancy = []
    for estimate in ("filtered", "smoothed"):
        states = _map_state(model["cv_" + estimate])[score]
        occupancy.append(dict(estimate=estimate, nLeft=int(np.sum(states == 1)), nRight=int(np.sum(states == 2)),
                              nNonTracking=int(np.sum(states == 0)), nScored=int(score.sum()),
                              nMissing=int((key_mask & ~score).sum())))
    audit = dict(schema="human-standard-fit-audit-v1", config=config, cvMetrics=model["cv_metrics"],
        nTrials=len(folds), trialIds=np.asarray(model["trial_idx"]).astype(int).tolist(),
        nSteps=int(key_mask.sum()), nScoredSteps=int(score.sum()), nMaskedSteps=int((key_mask & ~score).sum()),
        selectedFolds=selected_folds, allStarts=starts_audit, conditionPerformance=conditions, parameterBoundHits=bounds,
        hazardThetaBoundHits=theta_hits,
        occupancy=occupancy,
        fitConfigSha256=_sha(root / "fit_config.json"), inputSha256=config["input_export_sha256"], sourceSha256=config["raw_source_sha256"],
        inferenceCaveat="Held-out parameters exclude the whole trial. States still use that trial's gaze; zero-phase preprocessing uses future samples. This is not independent gaze validation.")
    return audit, parameters, pd.DataFrame(history)


def _all_trial_fit_data(sm3):
    """Final parameter estimates must come from the separate all-trial fit."""
    import joblib
    root = Path(sm3["all_trial_fit_dir"])
    config = _load_json(root / "fit_config.json")
    diagnostic = _load_json(root / "fit_diagnostics.json")
    if config.get("fit_role") != "all_trials" or config.get("held_out") is not False or diagnostic.get("heldOut") is not False:
        raise ValueError("Final parameters require an explicitly in-sample all-trials fit")
    if config["input_export_sha256"] != _sha(sm3["input_file"]) or config["raw_source_sha256"] != _sha(sm3["source_file"]):
        raise ValueError("All-trials fit/input/source provenance mismatch")
    if config["parent_cv_fit_config_sha256"] != _sha(Path(sm3["fit_dir"]) / "fit_config.json"):
        raise ValueError("Final all-trials fit does not belong to the frozen CV analysis")
    parameters = pd.read_csv(root / "parameters_by_condition.csv", float_precision="round_trip")
    required = {"condition_index", "backgroundNoiseLvl", "targetVisibility", "sensory_sd_zero_speed", "p_switch",
                "acquisition_rate_per_s", "loss_rate_per_s", "beta_velocity", "sigma_motor", "sensorimotor_latency_ms",
                "in_sample_nll_per_obs", "in_sample_n_obs"}
    if not required <= set(parameters) or "fold" in parameters or "test_nll_per_obs" in parameters:
        raise ValueError("Final parameter table must contain one all-trial estimate per condition")
    if parameters[["backgroundNoiseLvl", "targetVisibility"]].duplicated().any():
        raise ValueError("Duplicate final all-trial condition")
    model=joblib.load(root / "sm3_model.joblib")
    if model.get("fit_design",{}).get("fit_role")!="all_trials" or "fit_result" not in model or any(str(k).startswith("cv_") for k in model):
        raise ValueError("Final parameter artifact is not a separate all-trial model")
    trial_ids=np.asarray(model["trial_idx"],int)
    if len(trial_ids)!=config["n_trials"] or len(np.unique(trial_ids))!=len(trial_ids):
        raise ValueError("Final all-trial model has duplicate/missing trial identifiers")
    fitted={int(row["condition_index"]):row for row in model["fit_result"]["condition_fits"]}
    if set(fitted)!=set(parameters.condition_index):
        raise ValueError("Final model and parameter CSV condition sets differ")
    for row in parameters.itertuples():
        for field in ("sensory_sd_zero_speed","p_switch","acquisition_rate_per_s","loss_rate_per_s","beta_velocity","sigma_motor","sensorimotor_latency_ms"):
            if not np.isclose(getattr(row,field),fitted[int(row.condition_index)][field],rtol=1e-12,atol=1e-12):
                raise ValueError("Final parameter CSV differs from the fitted all-trial model")
    reference_step_sec = float(model["config"]["median_dt"])
    if not np.isfinite(reference_step_sec) or reference_step_sec <= 0:
        raise ValueError("Fitted switch rate requires a positive reference step duration")
    # p_switch is the expected number of target switches in one reference
    # step conditional on staying in tracking. Report that count per second.
    parameters["expected_target_switches_per_s"] = parameters.p_switch / reference_step_sec
    objectives = np.asarray(diagnostic["training_objectives"], float)
    selected = int(diagnostic["selected_start"])
    if not np.isfinite(objectives).all() or selected != int(np.argmin(objectives)) + 1:
        raise ValueError("All-trials optimizer start was not selected by training NLL")
    shared = {}
    for field in ("beta_velocity", "sigma_motor", "sensorimotor_latency_ms"):
        values = parameters[field].to_numpy(float)
        if not np.isfinite(values).all() or not np.allclose(values, values[0], rtol=0, atol=1e-12):
            raise ValueError("All-trials shared parameters differ between conditions")
        shared[field] = float(values[0])
    bounds = []
    for row in parameters.itertuples():
        for field, key in (("sensory_sd_zero_speed", "sensory_sd_bounds"), ("p_switch", "p_switch_bounds"),
                           ("sigma_motor", "sigma_bounds"), ("beta_velocity", "beta_velocity_bounds"),
                           ("sensorimotor_latency_ms", "sensorimotor_latency_bounds_ms")):
            for side, edge in zip(("lower", "upper"), config["base_defaults"][key]):
                if np.isclose(getattr(row, field), edge, rtol=1e-5, atol=1e-7):
                    bounds.append(dict(condition=int(row.condition_index), parameter=field, bound=side, value=float(edge)))
    theta_bounds=[];theta=np.asarray(model["fit_result"]["theta"],float);model_config=model["config"]
    lo,hi=model_config["difficulty_slope_bounds"];hazard_lo,hazard_hi=model_config["hazard_rate_bounds"]
    lows=[np.log(hazard_lo),lo,lo,np.log(hazard_lo),lo,lo];highs=[np.log(hazard_hi),hi,hi,np.log(hazard_hi),hi,hi]
    theta_names=["log acquisition baseline","acquisition background slope","acquisition visibility slope","log loss baseline","loss background slope","loss visibility slope"]
    for name,value,low,high in zip(theta_names,theta,lows,highs):
        for side,edge in (("lower",low),("upper",high)):
            if np.isclose(value,edge,rtol=1e-5,atol=1e-7):theta_bounds.append(dict(parameter=name,bound=side,value=float(value)))
    audit = dict(schema="human-final-all-trials-parameter-audit-v1", nTrials=int(config["n_trials"]),trialIds=trial_ids.tolist(),
        selectedStart=selected, trainingNll=float(diagnostic["training_objective"]),
        inSampleNll=_weighted_nll(parameters.in_sample_nll_per_obs, parameters.in_sample_n_obs),
        convergence=diagnostic["convergence"], allStartsConverged=bool(diagnostic["all_starts_converged"]),
        allInnerOptimizersSuccessful=bool(diagnostic["all_inner_optimizers_successful"]),
        sharedParameters=shared, scalarParameterBoundHits=bounds,hazardTheta=theta.tolist(),hazardThetaBoundHits=theta_bounds,
        switchReferenceStepSec=reference_step_sec,
        provenance=[dict(path=str(root / name), sha256=_sha(root / name)) for name in
                    ("sm3_model.joblib", "parameters_by_condition.csv", "fit_config.json", "fit_diagnostics.json", "optimization_history.json")])
    return audit, parameters


def _fit_pages(sm3, output, relative):
    audit, parameters, history = _fit_data(sm3)
    final_audit, final_parameters = _all_trial_fit_data(sm3)
    if final_audit["nTrials"] != audit["nTrials"] or set(final_audit["trialIds"])!=set(audit["trialIds"]):
        raise ValueError("Final and CV fits do not include the same eligible trials")
    audit["finalAllTrials"] = final_audit
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")
    colors = plt.get_cmap("tab10")
    for (start, fold), rows in history.groupby(["start", "fold"]):
        axes[0].plot(rows.cycle, rows.nll_per_obs, color=colors((int(fold) - 1) % 10),
                     linestyle=("-", "--", ":")[(int(start) - 1) % 3], linewidth=1.1,
                     label=f"Fold {fold}, start {start}")
    style(axes[0], "Block cycle", "Training NLL / observation")
    axes[0].set_title("A   Every optimizer start and training fold", loc="left")
    axes[0].legend(ncol=2, fontsize=6.5)
    keys = sorted(set(zip(parameters.backgroundNoiseLvl, parameters.targetVisibility)), key=lambda z: (z[0] == -1, z[0], z[1]))
    values = np.asarray([[parameters[(parameters.fold == fold) & (parameters.backgroundNoiseLvl == bg) & (parameters.targetVisibility == vis)].test_nll_per_obs.iloc[0]
                          for fold in sorted(parameters.fold.unique())] for bg, vis in keys])
    im = axes[1].imshow(values, aspect="auto", cmap="viridis")
    axes[1].set_yticks(range(len(keys)), ["Clear" if bg == -1 else f"Visibility {vis:g}" for bg, vis in keys])
    axes[1].set_xticks(range(values.shape[1]), [str(v) for v in sorted(parameters.fold.unique())]); axes[1].set_xlabel("Held-out fold")
    for y, x in np.ndindex(values.shape):
            color = GRAY if not np.isfinite(values[y, x]) else (INK if im.norm(values[y, x]) > .65 else "white")
            axes[1].text(x, y, f"{values[y, x]:.2f}" if np.isfinite(values[y, x]) else "NA\n(no test obs)", ha="center", va="center", color=color, fontsize=8)
    axes[1].set_title("B   Held-out NLL by condition", loc="left"); fig.colorbar(im, ax=axes[1], label="NLL / observation")
    save(fig, output, "sm3_fit_convergence")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.0), layout="constrained")
    labels = ["Clear" if bg == -1 else f"{vis:g}" for bg, vis in keys]
    ordered = [final_parameters[(final_parameters.backgroundNoiseLvl == bg) & (final_parameters.targetVisibility == vis)].iloc[0] for bg, vis in keys]
    for ax, field, title, ylabel in zip(axes.flat,
        ["sensory_sd_zero_speed", "expected_target_switches_per_s", "acquisition_rate_per_s", "loss_rate_per_s"],
        ["A   Sensory SD", "B   Fitted target switches", "C   Tracking acquisition (N to T)", "D   Tracking loss (T to N)"],
        ["Zero-speed sensory SD (deg)", "Expected switches / tracking second", "Acquisition rate (1/s)", "Loss rate (1/s)"]):
        ax.plot(range(len(keys)), [row[field] for row in ordered], "o-", markersize=4, color="#137b83")
        ax.set_xticks(range(len(keys)), labels); ax.set_yscale("log"); style(ax, "Target visibility; Clear = no background", ylabel); ax.set_title(title, loc="left")
    fig.suptitle("Final SM3 parameters | one separate fit to all eligible trials", fontsize=14, fontweight="semibold")
    save(fig, output, "sm3_fit_parameters")
    rows = [[str(r["fold"]), r["nTrainTrials"], r["nTestTrials"], r["nTestObservations"], _num(r["heldOutNll"], 4), r["selectedStart"], r["cycles"]] for r in audit["selectedFolds"]]
    minimum_agreement = min(s["filteredMapAgreementWithSelected"] for s in audit["allStarts"])
    unfinished = sum(f["reachedCycleBudget"] for s in audit["allStarts"] for f in s["folds"])
    failed = sum(not f["optimizerSuccess"] for s in audit["allStarts"] for f in s["folds"])
    filtered = audit["occupancy"][0]
    page1 = dict(title="SM3 fit: data, cross-validation and convergence", figure=f"{relative}/sm3_fit_convergence.png", figure_height=225,
        caption="All training histories and selected-model held-out scores. Starts are selected per fold using training NLL only. NA cells contain no held-out observations; observation-weighted NLL aggregates exclude those cells rather than assigning zero NLL.",
        paragraphs=[f"The existing distance-gated three-state model was jointly fit to {audit['nTrials']} whole trials, with {audit['config']['n_folds']} frozen folds and {len(audit['allStarts'])} starts. {audit['nScoredSteps']:,} of {audit['nSteps']:,} exported steps were scored; {audit['nMaskedSteps']:,} remain missing. Included recordings share scientific parameters; every trial restarts its state sequence.",
            f"Filtered MAP labels {filtered['nNonTracking']:,} scored steps as non-tracking and {filtered['nLeft'] + filtered['nRight']:,} as a target. Held-out NLL: {_num(audit['cvMetrics']['nll_per_observation'], 4)} per observation. {unfinished} start/fold fits reached the cycle budget; {failed} report an inner-optimizer failure. Minimum filtered-MAP start agreement: {100 * minimum_agreement:.3f}%. These checks assess numerical stability, not model identification or state accuracy."],
        table=[["Fold", "Train trials", "Test trials", "Scored steps", "Test NLL", "Start", "Cycles"]] + rows,
        column_widths=[36, 62, 60, 94, 87, 66, 94])
    final = final_audit["sharedParameters"]
    shared = [[f"All {final_audit['nTrials']} trials", _num(final["sigma_motor"], 3), _num(final["beta_velocity"], 3), _num(final["sensorimotor_latency_ms"], 2)]]
    bound_names = sorted(set(b["parameter"] for b in final_audit["scalarParameterBoundHits"]+final_audit["hazardThetaBoundHits"]))
    convergence = final_audit["convergence"]
    page2 = dict(title="SM3 final all-trial parameters and interpretation", figure=f"{relative}/sm3_fit_parameters.png", figure_height=280,
        caption=f"Parameters come from a separate fit to all eligible trials. Expected switches per tracking second equal the fitted step probability divided by the reference step duration ({1000 * final_audit['switchReferenceStepSec']:.2f} ms). This rate applies to steps that stay in tracking. The held-out switching page summarizes observed-step transitions separately.",
        table=[["Fit", "Motor SD (deg)", "Velocity scaling beta", "Fitted latency (ms)"]] + shared,
        column_widths=[50, 120, 150, 179],
        paragraphs=[f"All-trial training NLL: {_num(final_audit['trainingNll'],4)} per observation; selected start {final_audit['selectedStart']} using training NLL only. Selected optimization converged: {convergence['converged']}; all starts converged: {final_audit['allStartsConverged']}; all inner optimizers successful: {final_audit['allInnerOptimizersSuccessful']}. These are in-sample fit diagnostics, not held-out performance.",
            "Parameters at configured bounds: " + (", ".join(bound_names) if bound_names else "none") + ". A boundary value is constrained by the fit and is not a measured physiological latency.",
            "This all-two-target analysis jointly estimates sensory, motor and latency terms without a one-target calibration. Model gaze uses 5-Hz zero-phase filtering, short-blink interpolation and median step aggregation. Final all-trial estimates do not replace held-out states in CCG or behavior summaries."])
    _json(output / "final_all_trial_fit_audit.json", final_audit)
    final_parameters.to_csv(output / "parameters_by_condition_all_trials.csv", index=False, float_format="%.17g")
    return [page1, page2], audit, parameters, history


def prepare_standard_report_data(bundle: dict, output_dir: Path) -> dict:
    """Prepare QC, fit and calibration page specs; all figure paths are relative."""
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    data_dir = output / "_qc" / "data"; figure_dir = output / "_qc" / "figures"
    fit_dir = output / "_fit"; calibration_dir = output / "_calibration"
    for directory in (data_dir, figure_dir, fit_dir, calibration_dir):
        directory.mkdir(parents=True, exist_ok=True)
    sessions = bundle["sessions"]
    if not sessions:
        raise ValueError("At least one explicit recording session is required")
    recording_dates = [_recording_date(recording) for recording in sessions]
    session_dates = sorted(set(recording_dates)); n_sessions = len(session_dates)
    recording_labels = []
    for index, (recording, day) in enumerate(zip(sessions, recording_dates), 1):
        match = re.search(r"(?:^|_)(\d{2})(\d{2})$", str(recording["session_id"]))
        time_label = f"{match[1]}:{match[2]}" if match else str(recording.get("recording_time", recording["session_id"]))
        recording_labels.append(f"R{index} = " + (day + " " if n_sessions > 1 else "") + time_label)
    recording_caption = "Plot labels identify contributing recordings: " + "; ".join(recording_labels) + "."
    qcs, tables = [], []
    sources = []
    sources.append(dict(role="report_preparation_code", path=str(Path(__file__).resolve()), sha256=_sha(__file__)))
    for session in sessions:
        directory = Path(session["qc_dir"]); qc = _load_json(directory / "session_qc.json")
        if qc["rawSourceSha256"] != session["raw_sha256"]:
            raise ValueError("Bundle/QC raw hashes differ")
        qcs.append(qc); tables.append(pd.read_csv(directory / "trials.csv", float_precision="round_trip"))
        for name in ("session_qc.json", "trials.csv", "calibration_validation.csv"):
            path = directory / name; sources.append(dict(role="frozen_qc", path=str(path), sha256=_sha(path)))
    mapping = _load_mapping(bundle, tables)
    trials = _pool_trials(tables, mapping, [s["session_id"] for s in sessions])
    selection = _selection_accounting(bundle, len(trials))
    n_recordings = int(bundle.get("n_recordings", len(bundle.get("recordings", sessions))))
    if n_recordings < len(sessions):
        raise ValueError("Contributing QC recordings exceed recording inventory")
    trials = _attach_reward_centers(trials, bundle["sm3"]["input_file"])
    trials["recordingDate"] = [recording_dates[int(i) - 1] for i in trials.sessionIndex]
    if any(q["geometry"] != qcs[0]["geometry"] for q in qcs[1:]):
        raise ValueError("Report display/degree geometry differs across sessions")
    groups = trials.groupby(["background", "visibility"]).size().rename("nTrialsRequested").reset_index()
    groups["referenceOrder"] = groups.background == -1
    groups = groups.sort_values(["referenceOrder", "background", "visibility"]).drop(columns="referenceOrder").reset_index(drop=True)
    groups["groupIndex"] = np.arange(1, len(groups) + 1)
    finite_fraction, n_samples = _weighted_finite([q["native"] for q in qcs])
    inventory_counts = _recording_inventory_counts(bundle, tables)
    qc = deepcopy(qcs[0]); qc["nSavedTrials"] = inventory_counts["nSavedTrials"]; qc["nCompletedMainTrials"] = len(trials)
    qc["nContributingSavedTrials"] = inventory_counts["nContributingSavedTrials"]
    qc["savedTrialScope"] = inventory_counts["scope"]
    qc["native"] = dict(nEyeSamplesMain=n_samples, weightedFiniteFractionMain=finite_fraction)
    qc["timingHistograms"] = _sum_histograms(qcs)
    epochs, validation = _epoch_data(sessions, qcs, mapping)
    timing = _timing_data(sessions, qcs, trials)
    phases = inventory_counts["phaseCounts"]
    blocks = trials.groupby(["sessionIndex", "jointBlock"]).ngroups
    stored_centers = trials[["rewardCenterXpx", "rewardCenterYpx"]].drop_duplicates()
    centers = trials[["rewardCenterDisplayXpx", "rewardCenterDisplayYpx"]].drop_duplicates()
    recording_word = "recording" if n_recordings == 1 else "recordings"
    day_word = "session" if n_sessions == 1 else "sessions"
    identity = f"{bundle['participant']} | {day_word} " + ", ".join(session_dates) + f" | {n_recordings} {recording_word}"
    _qc_figures(trials, groups, qc, figure_dir, identity)
    trials.to_csv(data_dir / "main_trials.csv", index=False, float_format="%.17g")
    mapping.to_csv(data_dir / "trial_mapping.csv", index=False, float_format="%.17g")
    groups.to_csv(data_dir / "condition_groups.csv", index=False, float_format="%.17g")
    validation.to_csv(data_dir / "calibration_validation.csv", index=False, float_format="%.17g")
    native_pages, native_evidence = build_native_gaze_pages(sessions, qcs, tables, mapping, figure_dir)
    if not native_pages:
        fallback_page, fallback_evidence = _native_gaze_page(sessions[0], qcs[0], mapping, figure_dir)
        native_pages, native_evidence = [fallback_page], [fallback_evidence]
    sources.extend(native_evidence)
    gaze_heatmap_pages, heatmap_evidence, heatmap_metrics, relative_by_trial = build_gaze_heatmap_pages(
        sessions, tables, figure_dir)
    sources.extend(heatmap_evidence)
    texture_bounds = [qc["geometry"].get("textureBoundsPx", []) for qc in qcs]
    reward_peak_ranges = _reward_peak_ranges(trials, tables, texture_bounds, relative_by_trial)
    cal_pages, vectors = _calibration_pages(epochs, validation, calibration_dir, "_calibration")
    vectors.to_csv(calibration_dir / "validation_vectors.csv", index=False, float_format="%.17g")
    fit_pages, fit_audit, parameters, history = _fit_pages(bundle["sm3"], fit_dir, "_fit")
    fold_paragraph, fold_methods = _fold_policy_prose(bundle, n_sessions, len(sessions))
    fit_pages[0]["paragraphs"].append(fold_paragraph)
    fit_pages[0]["paragraphs"].append(
        f"Eligibility: {selection['main_attempts']} main attempts, {selection['completed_main_attempts']} completed main trials, "
        f"and {selection['sm3_eligible_trials']} completed/scored two-target model trials. "
        f"Excluded from SM3: {selection['one_target_main']} single-target main trials and "
        f"{selection['aborted_or_unscored_main']} aborted/unscored main attempts and "
        f"{selection['unobserved_two_target_main']} completed two-target trials without a recorded native gaze stream. "
        f"{len(sessions)} of {n_recordings} recordings contribute eligible trials.")
    if fit_audit["nTrials"] != len(trials) or set(fit_audit["trialIds"]) != set(trials.trialIndex):
        raise ValueError("QC and frozen fitted-trial identifiers differ")
    fold_source = pd.read_csv(Path(bundle["sm3"]["fit_dir"]) / "folds.csv", float_precision="round_trip")
    fold_source = fold_source.merge(trials[["trialIndex", "sessionId", "background", "visibility"]],
        left_on="trial_no", right_on="trialIndex", validate="one_to_one")
    if not np.array_equal(fold_source.backgroundNoiseLvl, fold_source.background) or not np.array_equal(fold_source.targetVisibility, fold_source.visibility):
        raise ValueError("Frozen fit fold conditions disagree with QC/source mapping")
    fit_audit["foldSessionCounts"] = fold_source.groupby(["fold", "sessionId"]).size().rename("heldOutTrials").reset_index().to_dict("records")
    fold_source.to_csv(fit_dir / "fold_source_mapping.csv", index=False, float_format="%.17g")
    parameters.to_csv(fit_dir / "parameters_by_fold_condition.csv", index=False, float_format="%.17g")
    _json(fit_dir / "optimization_history.json", history.to_dict("records"))
    _json(fit_dir / "fit_audit.json", fit_audit)
    observed = 1000 / timing["medianActiveIntervalMs"] if timing["medianActiveIntervalMs"] else float(1 / trials.medianFlipIntervalSec.median())
    failed = boolean(trials.frameTimingPassed)
    paragraph = [f"<b>Clock estimates.</b> Saved refresh metadata: {_num(qc['savedRefreshRateHz'])} Hz; median recorded flip cadence: {_num(observed)} Hz. Native tracker cadence: {_num(trials.samplingHz.median(), 0)} Hz. Saved refresh estimates, target updates and native gaze clocks remain separate.",
        f"<b>Cadence diagnostic.</b> {int((~failed).sum())} of {len(trials)} selected-trial flags fail; median saved missed-refresh-slot count is {_num(trials.missedRefreshes.median(), 0)}. These are not lost target-step or photodiode bit-error counts. Nominal target updates: {_num(qc['targetStepHz'])} Hz.",
        f"<b>Independent verification.</b> Native finite-sample support is {100 * finite_fraction:.2f}% of {n_samples:,} recorded main-trial eye samples. The native clock has {int(trials.gapCount.sum())} recorded gap flags and {int(trials.nonpositiveTimestampIntervals.sum())} nonpositive intervals. ADC channel range is {_num(trials.analogMin.min())} to {_num(trials.analogMax.max())} V; software timestamps alone do not establish physical display onset."]
    if timing["allSourcesSupplied"]:
        paragraph.append(f"<b>Matched detailed audit.</b> Sync-active adjacent flips: {timing['nLateIntervals']:,} late of {timing['nActiveIntervals']:,} ({100 * timing['nLateIntervals'] / timing['nActiveIntervals']:.2f}%). Median interior target-onset interval: {_num(timing['medianInteriorTargetIntervalMs'])} ms; median final schedule drift: {_num(timing['medianFinalScheduleDriftMs'])} ms; maximum positive drift: {_num(timing['maximumPositiveScheduleDriftMs'])} ms. These pooled medians use individual intervals/trials, not averages of recording medians.")
    methods_notes = ["One participant; a session is one recording day and may contain multiple raw recordings. Recordings are pooled as independent trial sequences, with original per-trial clocks, calibration, targets and source mapping retained. Equal-trial summaries weight trials rather than recordings equally.",
        fold_methods,
        "Strict held-out three-state MAP defines tracking; non-tracking/ties/missing steps are excluded from CCG runs. Minimum retained target-run duration is 0.1 s, with no bridging. CCG separately uses 2-Hz gaze filtering, no blink interpolation, actual frame-step target mapping, step aggregation and equal-trial means.",
        "Pointwise whole-trial CCG bootstrap intervals condition on the fitted models and inferred states; they exclude refitting and between-participant uncertainty. Gaze-derived state selection is not independent behavioral validation; CCG peaks and fitted latency terms are not physiological latency measurements.",
        "Calibration arrows use saved numeric target/gaze means and signed errors from the matching companion MAT validation summary. Calibration validation accuracy and within-fixation spread are distinct from task-tracking precision. No raw gaze stream or participant free text is copied into report data."]
    methods = [["Item", "Choice"], ["Input", f"{n_sessions} {day_word}, {n_recordings} {recording_word} ({len(sessions)} contributing), {len(trials)} completed/scored two-target model trials; explicit source/analysis trial mapping."],
        ["Geometry", f"{qc['geometry']['screenRect'][2]} x {qc['geometry']['screenRect'][3]} pixels; {qc['geometry']['monitorWidthCm']:.2f} cm monitor; {qc['geometry']['viewingDistanceCm']:.2f} cm viewing distance."],
        ["Native gaze", "Already calibrated pixels; original tracker/PTB anchors; mean available eyes; original per-trial calibration."],
        ["SM3", "Existing distance-gated three-state model; joint sensory/motor/latency pilot fit; fixed initial-left/right identities; whole-trial CV."],
        ["State-conditioned CCG", "Strict MAP L/R runs; N/ties/missing excluded; no bridging; 0.1-s minimum; 2-Hz gaze; step timebase; equal-trial aggregate."],
        ["Uncertainty", "1,000 whole-trial resamples within condition; seed 20261124; pointwise bands; fitted states/models held fixed."],
        ["Calibration", f"{len(epochs)} saved epochs, {sum(e['validationPresentations'] > 0 for e in epochs)} with recorded validation measurements. Trial coverage is tracked by epoch."],
        ["Limits", "Within-participant, same-gaze-conditioned descriptions; no physiological latency, population or causal reward-effect claims."]]
    scope = "This session comprises" if n_sessions == 1 else f"These {n_sessions} sessions comprise"
    base = dict(title=f"{bundle['participant']} | " + ("Session quality report" if n_sessions == 1 else "Participant quality report"), subtitle=identity + " | " + bundle.get("analysis_date", ""), footer=identity + " | Standard human analysis",
        metrics=[dict(value=len(trials), label="SM3-eligible two-target trials"), dict(value=f"{100 * finite_fraction:.2f}%", label="finite eligible-trial gaze samples"),
            dict(value=f"{trials.samplingHz.median():.0f} Hz", label="native tracker cadence"), dict(value=f"{observed:.1f} Hz", label="typical recorded flip cadence"),
            dict(value=len(epochs), label="saved calibration epochs"), dict(value=blocks, label="recording-specific reward blocks")],
        overview=[scope + f" {n_recordings} {recording_word}: {selection['main_attempts']} main attempts, {selection['completed_main_attempts']} completed main trials and {len(trials)} eligible two-target trials. "
                  f"SM3 excludes {selection['one_target_main']} single-target, {selection['aborted_or_unscored_main']} aborted/unscored and {selection['unobserved_two_target_main']} completed two-target attempts with no native gaze stream. {len(sessions)} recordings contribute model trials; zero-eligible recordings remain in the inventory. "
                  f"The full inventory contains {qc['nSavedTrials']} saved trial records (" + "; ".join(f"{n} {phase}" for phase,n in phases.items()) + f"); detailed QC covers {inventory_counts['nContributingSavedTrials']} saved records in the contributing files. "
                  + _reward_peak_sentence(reward_peak_ranges),
            "Saved target visibility: " + ", ".join(f"{x:g}" for x in sorted(trials.visibility.unique())) + ". Saved motion coherence: " + ", ".join(f"{x:g}" for x in sorted(trials.coherence.unique())) + ". No-background trials remain a separate reference.",
            f"The selected trials cover {blocks} recording-specific reward blocks and {len(centers)} distinct display reward centers. Recording boundaries are marked when multiple recordings are pooled. Original trial indices are preserved in the mapping; analysis indices are unique across recordings."],
        overview_figure="_qc/figures/qc_overview.png", overview_caption="Counts and performance describe this participant. Calibration, timing and inferred-state analyses retain their own denominators. " + recording_caption,
        pages=[dict(title="Clocks and recording quality", figure="_qc/figures/timing_quality.png", figure_height=305,
                    caption="Completed/scored main trials; observed flips, native gaze clocks and saved estimates remain distinct. " + recording_caption, paragraphs=paragraph),
               dict(title="Methods and reproducibility", table=methods, column_widths=[102, 397], paragraphs=methods_notes)])
    metrics = dict(participant=bundle["participant"], nSessions=n_sessions, nRecordings=n_recordings, nContributingRecordings=len(sessions), selectionSummary=selection, sessionDates=session_dates,
        recordingDates=recording_dates, nSavedTrials=qc["nSavedTrials"], nSavedTrialsScope=inventory_counts["scope"], phaseCounts=phases,
        nContributingSavedTrials=inventory_counts["nContributingSavedTrials"], contributingPhaseCounts=inventory_counts["contributingPhaseCounts"],
        foldPolicy=bundle.get("scientific_settings", {}).get("fold_policy", "condition_balanced"),
        foldPolicyNote=bundle.get("scientific_settings", {}).get("fold_policy_note", ""),
        nMainTrials=len(trials), nNativeMainSamples=n_samples, weightedFiniteNativeFraction=finite_fraction,
        conditionCounts=groups.to_dict("records"), nRecordingSpecificRewardBlocks=blocks, rewardCentersPx=centers.to_dict("records"),
        rewardPeakByMainTrial=reward_peak_ranges,
        storedQcRewardCentersPx=stored_centers.to_dict("records"), rewardCenterSource="Frozen model input trialMeta.rewardCenterPx from getGaussianCenterPx; absolute display pixels.",
        calibrationEpochs=epochs, timing=timing, fit=fit_audit, gazeHeatmap=heatmap_metrics)
    _json(data_dir / "pooled_qc.json", dict(qc=qc, metrics=metrics))
    _json(output / "standard_report_data_metrics.json", metrics)
    for epoch in epochs:
        if epoch["validationPresentations"] and Path(epoch["calibrationFile"]).is_file():
            sources.append(dict(role="numeric_calibration_validation_summary", path=epoch["calibrationFile"], sha256=epoch["sourceSha256"]))
    for directory, names in ((Path(bundle["sm3"]["fit_dir"]), ["fit_config.json", "sm3_model.joblib", "folds.csv"]),
                              (Path(bundle["sm3"]["all_trial_fit_dir"]), ["fit_config.json", "sm3_model.joblib", "parameters_by_condition.csv", "fit_diagnostics.json", "optimization_history.json"]),
                              (Path(bundle["sm3"]["ccg_dir"]), ["sm3_ccg_summary.json"])):
        for name in names:
            path = directory / name
            if path.is_file():
                sources.append(dict(role="frozen_sm3", path=str(path), sha256=_sha(path)))
    artifacts = {str(path.relative_to(output)).replace("\\", "/"): str(path.relative_to(output)).replace("\\", "/")
                 for directory in (output / "_qc", fit_dir, calibration_dir) for path in directory.rglob("*") if path.is_file()}
    try:
        from .standard_report_states import build_state_panels
    except ImportError:
        from standard_report_states import build_state_panels
    state_result = build_state_panels(bundle, output / "_states")
    metrics["states"] = state_result["metrics"]
    artifacts.update({str(path.relative_to(output)).replace("\\", "/"):str(path.relative_to(output)).replace("\\", "/")
                      for path in (output / "_states").rglob("*") if path.is_file()})
    sources.extend(dict(role="heldout_state_statistics", **record) for record in state_result["metrics"]["provenance"])
    _json(output / "standard_report_data_metrics.json", metrics)
    result = dict(base_content=base, fit_pages=fit_pages, state_pages=state_result["state_pages"], calibration_pages=cal_pages,
        native_page=native_pages[0], native_pages=native_pages, gaze_heatmap_pages=gaze_heatmap_pages,
        methods_notes=methods_notes, metrics=metrics, artifacts=artifacts, source_files=sources)
    _json(output / "standard_report_data.json", result)
    return _plain(result)
