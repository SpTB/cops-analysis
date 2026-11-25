"""Export and plot recorded display/target timing without changing raw data.

Reads an ex.Trials MAT recording. Consecutive flip intervals, GO frame-step
transitions and first GO occurrence of each target step are exported separately.
No photodiode timing is inferred from these software timestamps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy.io import loadmat


INK = "#17394b"
TEAL = "#087e88"
ORANGE = "#c57232"
GRAY = "#72828c"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scalar(record, field, default=np.nan):
    try:
        value = np.asarray(record.get(field, default)).reshape(-1)
        return float(value[0]) if len(value) else float(default)
    except (TypeError, ValueError):
        return float(default)


def vector(record, field, n, default=np.nan):
    out = np.full(n, default, dtype=float)
    if field in record:
        values = np.asarray(record[field], dtype=float).reshape(-1)
        out[:min(n, len(values))] = values[:n]
    return out


def quantiles(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    qs = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    names = ["min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"]
    return dict(n=len(values), **dict(zip(names, np.quantile(values, qs).tolist()))) if len(values) else {"n": 0}


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_file", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--expect-main-active", type=int)
    parser.add_argument("--expect-main-late", type=int)
    parser.add_argument("--expect-main-missed-slots", type=int)
    args = parser.parse_args()
    source, root = args.raw_file.resolve(), args.output_dir.resolve()
    if root == source.parent or source.parent in root.parents:
        raise ValueError("Write derived timing outputs outside the raw-data directory")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "timing_summary.json").exists():
        raise ValueError("Preserve completed outputs; choose a new directory")
    before = source.stat()
    raw_hash = sha256(source)
    ex = loadmat(source, variable_names=["ex"], simplify_cells=True)["ex"]
    trials = list(np.atleast_1d(ex["Trials"]))
    frame_rows, transition_rows, onset_rows, trial_rows = [], [], [], []
    default_go = scalar(ex.get("states", {}), "GO")
    timing = ex.get("exp", {}).get("CoPs", {}).get("timing", {})
    saved_hz = scalar(timing, "waitHz")
    saved_refresh = scalar(ex.get("setup", {}), "refreshRate")

    for trial_id, trial in enumerate(trials, 1):
        phase_name = str(trial.get("runPhase", "unknown"))
        is_main = (phase_name == "main" and bool(trial.get("trialCompleted", False))
                   and bool(trial.get("trialScored", False)))
        flip_info = np.asarray(trial.get("flip_info", []), dtype=float)
        if flip_info.ndim != 2 or not len(flip_info):
            continue
        times = flip_info[:, 0]
        n = len(times)
        steps = vector(trial, "frameStep", n)
        states = vector(trial, "frameState", n)
        phases = vector(trial, "frameSyncPhase", n, 0)
        go_code = scalar(trial.get("frameStateLookup", {}), "GO", default_go)
        go = states == go_code
        ifi = scalar(trial.get("sync", {}), "refreshIntervalSec")
        if not np.isfinite(ifi) or ifi <= 0:
            raise ValueError(f"Trial {trial_id} lacks a valid saved sync interval")
        go_time = scalar(trial.get("times", {}), "stimOn")
        trial_start = scalar(trial, "TrialStart")
        wait = scalar(trial, "waitSecs")
        nominal_hz = 1 / wait if np.isfinite(wait) and wait > 0 else saved_hz
        if not np.isfinite(nominal_hz) or nominal_hz <= 0:
            raise ValueError(f"Trial {trial_id} lacks a nominal target-step frequency")
        nominal_dt = 1 / nominal_hz
        finite_pair = np.isfinite(times[:-1]) & np.isfinite(times[1:])
        pair_ids = np.flatnonzero(finite_pair)
        dt = np.diff(times)[pair_ids]
        active = (phases[pair_ids] > 0) & (phases[pair_ids + 1] > 0)
        go_pair = go[pair_ids] & go[pair_ids + 1]
        multiple = np.floor(dt / ifi + .5).astype(int)
        missed = np.maximum(0, multiple - 1)
        frames = pd.DataFrame(dict(
            trialIndex=trial_id, runPhase=phase_name, completedScoredMain=is_main,
            startFrame=pair_ids + 1, endFrame=pair_ids + 2,
            startTimeSec=times[pair_ids], endTimeSec=times[pair_ids + 1],
            startTimeFromTrialSec=times[pair_ids] - trial_start,
            startTimeFromGoSec=times[pair_ids] - go_time,
            intervalSec=dt, intervalMs=1000 * dt,
            savedSyncIntervalSec=ifi, refreshSlotMultiple=multiple,
            missedRefreshSlots=missed, lateRelativeToSavedSync=dt > 1.5 * ifi,
            positiveInterval=dt > 0, syncActive=active, goOnly=go_pair,
            stateBefore=states[pair_ids], stateAfter=states[pair_ids + 1],
            stepBefore=steps[pair_ids], stepAfter=steps[pair_ids + 1],
            syncPhaseBefore=phases[pair_ids], syncPhaseAfter=phases[pair_ids + 1],
        ))
        # These exports contain timing/indices only; no eye samples or text.
        frame_rows.append(frames)
        valid_go = (np.isfinite(times) & np.isfinite(steps) & go
                    & (steps >= 1) & (steps == np.floor(steps)))
        go_indices = np.flatnonzero(valid_go)
        go_steps = steps[go_indices].astype(int)
        changes = np.diff(go_steps)
        trans_dt = np.diff(times[go_indices])
        if len(changes):
            transition_rows.append(pd.DataFrame(dict(
                trialIndex=trial_id, completedScoredMain=is_main,
                startFrame=go_indices[:-1] + 1, endFrame=go_indices[1:] + 1,
                startTimeFromGoSec=times[go_indices[:-1]] - go_time,
                endTimeFromGoSec=times[go_indices[1:]] - go_time,
                stepBefore=go_steps[:-1], stepAfter=go_steps[1:],
                stepIncrement=changes, intervalMs=1000 * trans_dt,
                isRepeatedHold=changes == 0, skippedStepJump=changes > 1,
                nonmonotonicStep=changes < 0,
            )))
        if not len(go_steps):
            continue
        _, first_indices = np.unique(go_steps, return_index=True)
        first_indices = np.sort(first_indices)
        indices = go_indices[first_indices]
        unique_steps = go_steps[first_indices]
        onset = times[indices]
        before_go_same = np.any(np.isfinite(times) & ~go & (times < onset[0])
                                & (steps == unique_steps[0]))
        after_initial = unique_steps > unique_steps[0]
        anchor_index = int(np.flatnonzero(after_initial)[0]) if np.any(after_initial) else 0
        anchor_time, anchor_step = onset[anchor_index], unique_steps[anchor_index]
        drift = onset - anchor_time - (unique_steps - anchor_step) * nominal_dt
        first_any = np.asarray([np.min(times[np.isfinite(times) & (steps == step)])
                                for step in unique_steps])
        event = pd.DataFrame(dict(
            trialIndex=trial_id, completedScoredMain=is_main, step=unique_steps,
            firstGoFrame=indices + 1, firstGoOnsetSec=onset,
            firstGoOnsetFromGoSec=onset - go_time,
            firstLoggedAnyPhaseOnsetSec=first_any,
            firstLoggedAnyPhaseFromGoSec=first_any - go_time,
            initialStepAlreadyLoggedBeforeGo=before_go_same,
            nominalTargetHz=nominal_hz, savedSyncIntervalSec=ifi,
            scheduleAnchorStep=anchor_step,
            nominalElapsedFromAnchorSec=(unique_steps - anchor_step) * nominal_dt,
            onsetElapsedFromAnchorSec=onset - anchor_time,
            scheduleDriftMs=1000 * drift,
        ))
        event["nextStep"] = np.r_[unique_steps[1:], np.nan]
        event["nextStepIncrement"] = np.r_[np.diff(unique_steps), np.nan]
        event["nextOnsetIntervalMs"] = np.r_[1000 * np.diff(onset), np.nan]
        event["nextIntervalRefreshSlots"] = np.r_[np.floor(np.diff(onset) / ifi + .5), np.nan]
        event["interiorInterval"] = (event.step >= anchor_step) & event.nextStep.notna()
        onset_rows.append(event)
        interior = event[event.step >= anchor_step]
        elapsed = float(interior.firstGoOnsetSec.iloc[-1] - interior.firstGoOnsetSec.iloc[0])
        rate = ((interior.step.iloc[-1] - interior.step.iloc[0]) / elapsed
                if elapsed > 0 else np.nan)
        active_frames = frames[frames.syncActive]
        trial_rows.append(dict(
            trialIndex=trial_id, runPhase=phase_name, completedScoredMain=is_main,
            nominalTargetHz=nominal_hz, savedRefreshRateHz=saved_refresh,
            savedSyncIntervalSec=ifi, savedSyncEstimateHz=1 / ifi,
            nActiveFlipIntervals=len(active_frames),
            nLateActiveFlipIntervals=int(active_frames.lateRelativeToSavedSync.sum()),
            nMissedActiveRefreshSlots=int(active_frames.missedRefreshSlots.sum()),
            nNonpositiveActiveIntervals=int((~active_frames.positiveInterval).sum()),
            medianActiveFlipIntervalMs=active_frames.intervalMs.median(),
            maxActiveFlipIntervalMs=active_frames.intervalMs.max(),
            nGoFrames=len(go_indices), nUniqueGoSteps=len(unique_steps),
            firstGoStep=int(unique_steps[0]), lastGoStep=int(unique_steps[-1]),
            nRepeatedGoStepHolds=int(np.sum(changes == 0)),
            nSkippedStepJumps=int(np.sum(changes > 1)),
            nNonmonotonicSteps=int(np.sum(changes < 0)),
            initialStepAlreadyLoggedBeforeGo=bool(before_go_same),
            scheduleAnchorStep=int(anchor_step),
            interiorOnsetSpanSec=elapsed, interiorEffectiveTargetHz=rate,
            finalScheduleDriftMs=float(interior.scheduleDriftMs.iloc[-1]),
            maxPositiveScheduleDriftMs=float(interior.scheduleDriftMs.max()),
            minScheduleDriftMs=float(interior.scheduleDriftMs.min()),
            maxAbsScheduleDriftMs=float(interior.scheduleDriftMs.abs().max()),
            medianTargetOnsetIntervalMs=float(interior.nextOnsetIntervalMs.median()),
            maxTargetOnsetIntervalMs=float(interior.nextOnsetIntervalMs.max()),
            goToTrialEndSec=scalar(trial, "TrialEnd") - go_time,
        ))

    frames = pd.concat(frame_rows, ignore_index=True)
    transitions = pd.concat(transition_rows, ignore_index=True)
    onsets = pd.concat(onset_rows, ignore_index=True)
    per_trial = pd.DataFrame(trial_rows)
    main = per_trial[per_trial.completedScoredMain].copy()
    active = frames[frames.completedScoredMain & frames.syncActive].copy()
    target = onsets[onsets.completedScoredMain & onsets.interiorInterval].copy()
    if not len(main) or not len(active) or not len(target):
        raise ValueError("No completed main timing intervals remain")
    expected = dict(nActiveFlipIntervals=args.expect_main_active,
                    nLateActiveFlipIntervals=args.expect_main_late,
                    nMissedActiveRefreshSlots=args.expect_main_missed_slots)
    for name, value in expected.items():
        if value is not None and int(main[name].sum()) != value:
            raise ValueError(f"Reference count mismatch for {name}: {main[name].sum()} != {value}")

    def flip_summary(selected):
        n = len(selected)
        return dict(intervals=n, lateIntervals=int(selected.lateRelativeToSavedSync.sum()),
                    lateIntervalPercent=100 * selected.lateRelativeToSavedSync.mean(),
                    missedRefreshSlots=int(selected.missedRefreshSlots.sum()),
                    expectedRefreshSlots=int(selected.refreshSlotMultiple.sum()),
                    nonpositiveIntervals=int((~selected.positiveInterval).sum()),
                    intervalMsQuantiles=quantiles(selected.intervalMs),
                    lateOnlyIntervalMsQuantiles=quantiles(selected.loc[selected.lateRelativeToSavedSync, "intervalMs"]))

    scopes = {
        "allSavedSyncActive": frames.syncActive,
        "completedMainSyncActive": frames.completedScoredMain & frames.syncActive,
        "completedMainGoOnly": frames.completedScoredMain & frames.goOnly,
        "completedMainGoAndSyncActive": frames.completedScoredMain & frames.goOnly & frames.syncActive,
    }
    scope_summary = {name: flip_summary(frames[mask]) for name, mask in scopes.items()}
    slot_counts = (active.groupby("refreshSlotMultiple").size().rename("count").reset_index())
    slot_counts["percentOfMainActiveIntervals"] = 100 * slot_counts["count"] / len(active)
    n_late = int(active.lateRelativeToSavedSync.sum())
    late_counts = active[active.lateRelativeToSavedSync].groupby("refreshSlotMultiple").size()
    slot_counts["lateCount"] = slot_counts.refreshSlotMultiple.map(late_counts).fillna(0).astype(int)
    slot_counts["percentOfLateIntervals"] = 100 * slot_counts.lateCount / max(1, n_late)
    target_counts = target.groupby("nextIntervalRefreshSlots").size().rename("count").reset_index()
    target_counts["percentOfInteriorTargetIntervals"] = 100 * target_counts["count"] / len(target)
    files = {"flip_intervals.csv": frames, "go_step_transitions.csv": transitions,
             "target_first_onsets.csv": onsets, "timing_by_trial.csv": per_trial,
             "active_flip_refresh_multiples.csv": slot_counts,
             "target_interval_refresh_multiples.csv": target_counts}
    for name, table in files.items():
        table.to_csv(root / name, index=False, float_format="%.17g")
    summary = dict(
        schema="cops-human-recorded-timing-v1", nSavedTrials=len(trials),
        nCompletedMainTrials=len(main), scopes=scope_summary,
        mainTargetTiming=dict(
            nInteriorOnsetIntervals=len(target),
            nominalTargetHz=sorted(main.nominalTargetHz.unique().tolist()),
            uniqueGoSteps=sorted(main.nUniqueGoSteps.unique().tolist()),
            skippedStepJumps=int(main.nSkippedStepJumps.sum()),
            nonmonotonicSteps=int(main.nNonmonotonicSteps.sum()),
            intervalMsQuantiles=quantiles(target.nextOnsetIntervalMs),
            interiorEffectiveTargetHzQuantiles=quantiles(main.interiorEffectiveTargetHz),
            finalScheduleDriftMsQuantiles=quantiles(main.finalScheduleDriftMs),
            maximumPositiveScheduleDriftMs=float(main.maxPositiveScheduleDriftMs.max()),
            nShorterThanNominalHalfRefresh=int((target.nextOnsetIntervalMs / 1000 <
                1 / target.nominalTargetHz - .5 * target.savedSyncIntervalSec).sum()),
            nLongerThanNominalHalfRefresh=int((target.nextOnsetIntervalMs / 1000 >
                1 / target.nominalTargetHz + .5 * target.savedSyncIntervalSec).sum()),
        ),
        definitions=dict(
            syncActive="Both endpoints have frameSyncPhase>0; all adjacent finite flip timestamps; matches saved cadence diagnostic.",
            goOnly="Both adjacent frameState codes equal the trial's saved GO code; distinct from sync-active scope.",
            late="Flip interval>1.5*that trial's saved sync.refreshIntervalSec.",
            missedRefreshSlots="sum(max(0,round(interval/IFI)-1)); software cadence diagnostic, not lost target-step count.",
            targetOnset="First GO frame logging each distinct saved target step; firstLoggedAnyPhase is also retained.",
            interiorTargetIntervals="Intervals beginning at the first newly advanced GO target (step2 here); excludes the initial carried-over step1 boundary interval.",
            effectiveTargetHz="(lastStep-anchorStep)/(lastFirstOnset-anchorFirstOnset); an average across interior updates, not uniformity.",
            scheduleDrift="Observed onset elapsed minus (step-anchorStep)/nominalHz, anchored to first newly advanced GO step.",
            repeatedHolds="Unchanged frameStep on consecutive GO frames is normal while one target step spans several display refreshes.",
            physicalTiming="PTB/VBL timestamps only; a flat photodiode recording cannot independently validate physical onset.",
        ),
        provenance=dict(rawPath=str(source), rawSha256=raw_hash, rawBytes=before.st_size,
                        codePath=str(Path(__file__).resolve()), codeSha256=sha256(__file__),
                        versions=dict(numpy=np.__version__, pandas=pd.__version__),
                        sourcePolicy="Read-only original; timing/indices only exported; no eye samples, feedback or free text copied."),
    )
    quantile_rows = []
    for scope, value in scope_summary.items():
        for metric in ("intervalMsQuantiles", "lateOnlyIntervalMsQuantiles"):
            q = value[metric]
            for name, number in q.items():
                if name != "n":
                    quantile_rows.append(dict(scope=scope, metric=metric, quantile=name,
                                              value=number, unit="ms", n=q["n"]))
    for metric, unit in (("intervalMsQuantiles", "ms"), ("interiorEffectiveTargetHzQuantiles", "Hz"),
                         ("finalScheduleDriftMsQuantiles", "ms")):
        q = summary["mainTargetTiming"][metric]
        for name, number in q.items():
            if name != "n":
                quantile_rows.append(dict(scope="completedMainInteriorTargets", metric=metric,
                                          quantile=name, value=number, unit=unit, n=q["n"]))
    pd.DataFrame(quantile_rows).to_csv(root / "timing_quantiles.csv", index=False, float_format="%.17g")
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or sha256(source) != raw_hash:
        raise RuntimeError("Raw source changed during timing analysis")
    make_plots(root, active, target, onsets, main, slot_counts, target_counts)
    (root / "timing_summary.json").write_text(json.dumps(clean_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(clean_json(dict(output=str(root), mainFlipTiming=scope_summary["completedMainSyncActive"],
                                   mainTargetTiming=summary["mainTargetTiming"])), indent=2))


def make_plots(root, active, target, onsets, main, slot_counts, target_counts):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "text.color": INK})
    ifi_ms = 1000 * active.savedSyncIntervalSec.median()
    nominal_ms = 1000 / main.nominalTargetHz.median()
    def style(ax, xlabel, ylabel):
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    def save(fig, name):
        fig.savefig(root / (name + ".png"), dpi=190, bbox_inches="tight")
        fig.savefig(root / (name + ".svg"), bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8), layout="constrained")
    x = slot_counts.refreshSlotMultiple.to_numpy(int)
    axes[0, 0].bar(x, slot_counts["count"], color=[TEAL if v == 1 else ORANGE for v in x])
    axes[0, 0].set_yscale("log"); axes[0, 0].set_xticks(x)
    axes[0, 0].set_title(f"A  Active display intervals (n={len(active):,})", loc="left")
    style(axes[0, 0], f"Nearest refresh-slot multiple (one slot ≈ {ifi_ms:.3f} ms)", "Intervals (log scale)")
    n_late = int(active.lateRelativeToSavedSync.sum())
    axes[0, 0].text(.98, .96, f"Late: {n_late:,} / {len(active):,} = {100*n_late/len(active):.2f}%\n"
                   "CSV gives % of all intervals and % of late intervals", transform=axes[0, 0].transAxes,
                   ha="right", va="top", fontsize=8.1,
                   bbox=dict(facecolor="white", alpha=.9, edgecolor="none", pad=3))
    x = target_counts.nextIntervalRefreshSlots.to_numpy(int)
    axes[0, 1].bar(x, target_counts["count"], color=[TEAL if v == round(nominal_ms / ifi_ms) else ORANGE for v in x])
    axes[0, 1].set_yscale("log"); axes[0, 1].set_xticks(x)
    axes[0, 1].set_title(f"B  Interior target-onset intervals (n={len(target):,})", loc="left")
    style(axes[0, 1], "Nearest refresh-slot multiple between new target steps", "Intervals (log scale)")
    values = np.sort(target.nextOnsetIntervalMs.to_numpy())
    axes[1, 0].plot(values, np.arange(1, len(values) + 1) / len(values), color=TEAL, linewidth=1.7)
    axes[1, 0].axvline(nominal_ms, color=ORANGE, linestyle="--", label=f"Nominal {nominal_ms:.2f} ms")
    axes[1, 0].legend(); axes[1, 0].set_ylim(0, 1.01)
    axes[1, 0].set_title("C  Full target-interval distribution, including longest gap", loc="left")
    style(axes[1, 0], "Target-onset interval (ms)", "Cumulative fraction")
    axes[1, 1].plot(main.trialIndex, main.interiorEffectiveTargetHz, "o-", color=TEAL, markersize=4, linewidth=1)
    axes[1, 1].axhline(main.nominalTargetHz.median(), color=ORANGE, linestyle="--", label="Nominal target-step rate")
    axes[1, 1].legend(); axes[1, 1].set_title("D  Average update rate does not measure interval uniformity", loc="left")
    style(axes[1, 1], "Original saved trial", "Interior target-step rate (Hz)")
    fig.suptitle(f"Recorded timing | {1000/ifi_ms:.1f}-Hz display slots and {1000/nominal_ms:.0f}-Hz target updates are distinct", fontsize=14, fontweight="semibold")
    fig.supxlabel("Completed/scored main trials. Software/VBL timestamps; no photodiode verification. Initial carried-over target step excluded from interior intervals.", fontsize=8.4)
    save(fig, "timing_distributions")

    fig, axes = plt.subplots(3, 1, figsize=(11.4, 9.5), layout="constrained")
    late = active[active.lateRelativeToSavedSync]
    if len(late):
        dots = axes[0].scatter(late.startTimeFromGoSec, late.trialIndex, c=late.intervalMs,
                               s=7, cmap="magma_r", norm=LogNorm(vmin=max(ifi_ms * 1.5, 1), vmax=late.intervalMs.max()), alpha=.7)
        fig.colorbar(dots, ax=axes[0], label="Flip interval (ms)", pad=.01)
    axes[0].set_title(f"A  Late active flip intervals: where the {len(late):,} events occurred", loc="left")
    style(axes[0], "Time from saved GO event (s)", "Original saved trial")
    long = target[target.nextOnsetIntervalMs / 1000 > 1 / target.nominalTargetHz + .5 * target.savedSyncIntervalSec]
    if len(long):
        dots = axes[1].scatter(long.firstGoOnsetFromGoSec, long.trialIndex, c=long.nextOnsetIntervalMs,
                               s=9, cmap="magma_r", norm=LogNorm(vmin=nominal_ms, vmax=target.nextOnsetIntervalMs.max()), alpha=.75)
        fig.colorbar(dots, ax=axes[1], label="Target-onset interval (ms)", pad=.01)
    axes[1].set_title("B  Longer-than-nominal target intervals, localized separately", loc="left")
    style(axes[1], "Start of target hold, time from saved GO (s)", "Original saved trial")
    worst = int(main.loc[main.maxAbsScheduleDriftMs.idxmax(), "trialIndex"])
    for trial, values in onsets[onsets.completedScoredMain].groupby("trialIndex"):
        values = values[values.step >= values.scheduleAnchorStep]
        axes[2].plot(values.nominalElapsedFromAnchorSec, values.scheduleDriftMs,
                     color=ORANGE if trial == worst else GRAY, alpha=.95 if trial == worst else .24,
                     linewidth=1.7 if trial == worst else .65,
                     label=f"Largest excursion: trial {worst}" if trial == worst else None)
    axes[2].axhline(0, color=INK, linewidth=.65)
    axes[2].legend(); axes[2].set_title("C  Schedule deviation can grow and then recover within a trial", loc="left")
    style(axes[2], "Nominal elapsed time from first newly advanced GO target (s)", "Onset schedule drift (ms)")
    fig.suptitle("Late intervals and target scheduling | retained steps do not imply uniform timing", fontsize=14, fontweight="semibold")
    fig.supxlabel("Positive drift = target onset later than a 30-Hz schedule anchored to step 2. Returning toward zero indicates schedule recovery; it does not erase earlier timing jitter.", fontsize=8.4)
    save(fig, "timing_localization")


if __name__ == "__main__":
    main()
