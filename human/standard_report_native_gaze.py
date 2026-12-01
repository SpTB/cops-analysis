"""Illustrate native EyeLink gaze and saved reward across each task condition."""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

if __package__:
    from .build_human_qc_report import boolean, save, style
    from .report_pipeline import _load_ex, _records
else:
    from build_human_qc_report import boolean, save, style
    from report_pipeline import _load_ex, _records


GAZE_COLOR = "#273b42"
TARGET_COLORS = ("#3678ad", "#c86a46")
REWARD_COLOR = "#26834d"
THRESHOLD_COLOR = "#818b8f"
CONDITION_COLUMNS = ["background", "visibility", "coherence", "targetNum"]


def _absolute_crossings(trial, start, end):
    values = np.asarray(trial.get("times", {}).get("reward", []), float).reshape(-1)
    return np.sort(values[np.isfinite(values) & (values >= start) & (values <= end)])


def _reward_trace(trial, start, go, end, crossings):
    """Use scoring update times and observed resets to reconstruct pending evidence."""
    threshold = float(trial.get("rewardThreshold", trial.get("reward_threshold", np.nan)))
    times = np.asarray(trial.get("rewardUpdateTimesSec", []), float).reshape(-1)
    if not np.isfinite(threshold) or threshold <= 0 or len(times) < 2:
        return None
    weighted = "weightedRewardEvidence" in trial
    scalar_key = "weightedRewardEvidence" if weighted else "scaledReward"
    vector_key = scalar_key + "PerTarget"
    per_target = np.asarray(trial.get(vector_key, []), float)
    if per_target.size:
        if per_target.shape != (len(times), int(trial["target_num"])):
            return None
        increments = per_target
    else:
        increments = np.asarray(trial.get(scalar_key, []), float).reshape(-1, 1)
    if (len(increments) != len(times) or not np.isfinite(increments).all()
            or (increments < 0).any() or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any() or times[0] < go - start - 1e-5
            or times[-1] > end - start + 1e-5):
        return None

    # A saved pulse is accepted in the same scoring iteration and is logged
    # immediately after that update. Match by the original software clock.
    crossing_rel = crossings - start
    prior = np.searchsorted(times, crossing_rel + 1e-6, side="right") - 1
    if (prior < 0).any() or len(np.unique(prior)) != len(prior):
        return None
    by_step = dict(zip(prior.tolist(), crossing_rel.tolist()))
    pending = np.zeros(increments.shape[1])
    plotted_times, plotted_evidence = [go - start], [pending.copy()]
    for step, (time, increment) in enumerate(zip(times, increments)):
        pending += increment
        plotted_times.append(time)
        plotted_evidence.append(pending.copy())
        if step in by_step:
            trigger = pending > threshold
            if not trigger.any():
                return None
            crossing = max(time, by_step[step])
            plotted_times.extend((crossing, crossing))
            plotted_evidence.append(pending.copy())
            pending[trigger] = 0
            plotted_evidence.append(pending.copy())
    plotted_times.append(end - start)
    plotted_evidence.append(pending)
    return np.asarray(plotted_times) - (go - start), np.asarray(plotted_evidence), threshold


def _eye_trace(ex, trial, start, end):
    """Reproduce the native EyeLink mean and PTB anchor used by reconstructEyePx."""
    eye = trial.get("Eye", {})
    if not isinstance(eye, dict) or eye.get("source") != "eyelink":
        return None
    n = int(eye.get("n", 0))
    raw = np.asarray(eye.get("v", []), float)
    tracker = np.asarray(eye.get("t", []), float).reshape(-1)
    if n < 2 or raw.ndim != 2 or raw.shape[0] != 6 or min(raw.shape[1], len(tracker)) < n:
        return None
    values = raw[[0, 1, 3, 4], :n].copy().reshape(2, 2, n)
    calibration = trial.get("eyeCal")
    if not isinstance(calibration, dict) or not calibration:
        calibration = ex.get("eyeCal", {})
    correction = calibration.get("correction", {}) if isinstance(calibration, dict) else {}
    if correction.get("enabled", False):
        offset = np.asarray(correction["offsetPx"], float).reshape(2, 2, 1)
        gain = np.asarray(correction["gain"], float).reshape(2, 2, 1)
        center = np.asarray(correction["centerPx"], float).reshape(1, 2, 1)
        values = (values - offset) * gain + center
    present = np.isfinite(values)
    count = present.sum(axis=0)
    mean = np.divide(np.where(present, values, 0).sum(axis=0), count,
                     out=np.full((2, n), np.nan), where=count > 0).T
    times = float(eye["ptbStart"]) + tracker[:n] - float(eye["trackerStart"])
    within = np.isfinite(times) & (times >= start) & (times <= end)
    times, mean = times[within], mean[within]
    if len(times) < 2 or (np.diff(times) <= 0).any() or not np.isfinite(mean).any():
        return None
    dt = np.diff(times)
    gaps = np.flatnonzero(dt > 1.5 * np.median(dt)) + 1
    times = np.insert(times, gaps, times[gaps])
    mean = np.insert(mean, gaps, np.nan, axis=0)
    return times, mean


def _target_trace(trial, start, end):
    """Show target paths only during frames with a valid displayed step."""
    flips = np.asarray(trial.get("flip_info", []), float)
    step = np.asarray(trial.get("frameStep", []), float).reshape(-1)
    positions = _records(trial.get("targetPositions", []))
    if flips.ndim != 2 or len(flips) != len(step) or not positions:
        return None
    by_step = np.full((len(positions), int(trial["target_num"]), 2), np.nan)
    for index, position in enumerate(positions):
        for target in range(by_step.shape[1]):
            xy = np.asarray(position.get(f"targ{target + 1}", {}).get("pos_abs", []), float).reshape(-1)
            if len(xy) >= 2:
                by_step[index, target] = xy[:2]
    times = flips[:, 0]
    valid_time = np.isfinite(times) & (times >= start) & (times <= end)
    times, step = times[valid_time], step[valid_time]
    if not len(times) or (np.diff(times) < 0).any():
        return None
    available = np.isfinite(step) & (step >= 1) & (step <= len(positions)) & (step == np.floor(step))
    values = np.full((len(times), by_step.shape[1], 2), np.nan)
    values[available] = by_step[step[available].astype(int) - 1]
    if not np.isfinite(values).any():
        return None
    # The saved final blanking flip bounds the last visible target when present.
    blank = float(trial.get("syncOffTime", end))
    last = min(blank, end) if np.isfinite(blank) and blank >= times[-1] else end
    return np.r_[times, last], np.concatenate((values, values[-1:]))


def _example(ex, trial, original, recording, geometry, condition, analysis_index):
    times = trial.get("times", {})
    if not isinstance(times, dict):
        return None
    start = float(trial.get("TrialStart", np.nan))
    end = float(trial.get("TrialEnd", np.nan))
    go = float(times.get("stimOn", np.nan))
    if not np.isfinite([start, go, end]).all() or not start <= go < end:
        return None
    gaze = _eye_trace(ex, trial, start, end)
    targets = _target_trace(trial, start, end)
    if gaze is None or targets is None:
        return None
    center = np.asarray(geometry["fixationCenterPx"], float)
    screen = np.asarray(geometry["screenRect"], float)
    dpp = np.degrees(np.arctan(geometry["monitorWidthCm"] / 2 / geometry["viewingDistanceCm"])) / (screen[2] / 2)
    saved_peak = np.asarray(trial.get("gaussRewardCenterPx", []), float).reshape(-1)
    graph = ex["exp"]["CoPs"]["graph"]
    texture_height = float(np.asarray(graph["texture_dims"]).reshape(-1)[0]) * float(graph["size_mult"])
    # The task rounds the height to the square reward-matrix dimension.
    peak = None
    if len(saved_peak) == 2 and np.isfinite(saved_peak).all():
        peak = (saved_peak + (screen[2:] - np.floor(texture_height + .5)) / 2 - center) * dpp
    crossings = _absolute_crossings(trial, start, end)
    return dict(
        recording=recording, original=original, analysis_index=analysis_index, condition=condition,
        window=(start - go, end - go), gaze=(gaze[0] - go, (gaze[1] - center) * dpp),
        targets=(targets[0] - go, (targets[1] - center) * dpp),
        peak=peak, crossing_times=crossings - go, reward_trace=_reward_trace(trial, start, go, end, crossings),
    )


def _condition_label(condition):
    bg, visibility, coherence, target_num = condition
    background = "No background" if bg == -1 else f"Background {bg:g}"
    targets = "target" if target_num == 1 else "targets"
    return f"{background} | {int(target_num)} {targets} | visibility {visibility:g} | coh. {coherence:g}"


def _figure(examples, output, name):
    fig, axes = plt.subplots(
        3, len(examples), figsize=(11.2, 7.3), squeeze=False, sharex="col", layout="constrained"
    )
    has_threshold = has_crossings = has_peak = has_second_target = False
    for col, item in enumerate(examples):
        gaze_t, gaze = item["gaze"]
        target_t, targets = item["targets"]
        for dim in (0, 1):
            ax = axes[dim, col]
            for target_index in range(targets.shape[1]):
                ax.step(target_t, targets[:, target_index, dim], where="post",
                        color=TARGET_COLORS[target_index], linewidth=.9)
            has_second_target |= targets.shape[1] == 2
            ax.plot(gaze_t, gaze[:, dim], color=GAZE_COLOR, linewidth=.62, alpha=.85)
            if item["peak"] is not None and np.isfinite(item["peak"][dim]):
                ax.axhline(item["peak"][dim], color=REWARD_COLOR, linestyle="--", linewidth=1.0, zorder=0)
                has_peak = True
            style(ax, None, f"{'XY'[dim]} position (deg)")
        axes[0, col].set_title(_condition_label(item["condition"]), fontsize=10, loc="left")
        ax = axes[2, col]
        for crossing in item["crossing_times"]:
            ax.axvline(crossing, color=THRESHOLD_COLOR, linewidth=.65, alpha=.5, linestyle=":", zorder=0)
        has_crossings |= bool(len(item["crossing_times"]))
        if item["reward_trace"] is None:
            ax.text(.5, .52, "No time-aligned evidence trace", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color=THRESHOLD_COLOR)
            ax.set_yticks([])
        else:
            time, evidence, threshold = item["reward_trace"]
            for target_index in range(evidence.shape[1]):
                color = GAZE_COLOR if evidence.shape[1] == 1 else TARGET_COLORS[target_index]
                ax.step(time, evidence[:, target_index], where="post", color=color, lw=.95)
            ax.axhline(threshold, color=THRESHOLD_COLOR, linewidth=.9, linestyle=":", zorder=1)
            ax.set_ylim(bottom=0)
            has_threshold = True
        style(ax, "Time from GO (s)", "Reward evidence" if item["reward_trace"] is not None else "Reward timing")
        ax.set_xlim(*item["window"])
        for row in range(3):
            axes[row, col].axvline(0, color="#c6d1d3", linewidth=.65, zorder=0)
    legend = [Line2D([], [], color=GAZE_COLOR, label="Native gaze"),
              Line2D([], [], color=TARGET_COLORS[0], label="Saved target 1")]
    if has_second_target:
        legend.append(Line2D([], [], color=TARGET_COLORS[1], label="Saved target 2"))
    if has_peak:
        legend.append(Line2D([], [], color=REWARD_COLOR, linestyle="--", label="Reward peak"))
    if has_threshold:
        legend.append(Line2D([], [], color=THRESHOLD_COLOR, linestyle=":", label="Reward threshold"))
    if has_crossings:
        legend.append(Line2D([], [], color=THRESHOLD_COLOR, alpha=.5, linestyle=":", label="Accepted crossing (vertical)"))
    fig.legend(handles=legend, ncols=min(3, len(legend)), fontsize=8, loc="outside lower center")
    save(fig, Path(output), name)


def build_native_gaze_pages(sessions, qcs, tables, mapping, output):
    """Select the first usable full trial for each completed/scored QC condition."""
    candidates = []
    for rec, table in enumerate(tables):
        valid = (table.runPhase == "main") & boolean(table.completed) & boolean(table.scored)
        for row in table.loc[valid].sort_values("trialIndex").itertuples():
            condition = tuple(float(getattr(row, column)) for column in CONDITION_COLUMNS)
            if np.isfinite(condition).all() and condition[-1] in (1, 2):
                candidates.append((rec, int(row.trialIndex), condition))
    requested = {condition for _, _, condition in candidates}
    selected, evidence = {}, []
    mapping_ids = {(int(row.sessionIndex) - 1, int(row.originalTrialIndex)): int(row.globalTrialIndex)
                   for row in mapping.itertuples()}
    for rec, session in enumerate(sessions):
        needed = [(trial, condition) for index, trial, condition in candidates
                  if index == rec and condition not in selected]
        if not needed or not session.get("raw_file"):
            continue
        path = Path(session["raw_file"])
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != session["raw_sha256"]:
            raise ValueError("Native-gaze recording hash differs from the report bundle")
        ex = _load_ex(path)
        trials = _records(ex["Trials"])
        used = False
        for original, condition in needed:
            if condition in selected:
                continue
            trace = _example(ex, trials[original - 1], original, session["session_id"],
                             qcs[rec]["geometry"], condition, mapping_ids.get((rec, original)))
            if trace is not None:
                selected[condition] = trace
                used = True
        if used:
            evidence.append(dict(role="native_gaze_example_recording", path=str(path), sha256=digest))
    if not selected:
        return [], []
    order = sorted(selected, key=lambda key: (key[0] == -1, key[0], key[3], key[1], key[2]))
    pages = []
    for start in range(0, len(order), 2):
        group = [selected[condition] for condition in order[start:start + 2]]
        name = f"representative_gaze_{1 + start // 2}"
        _figure(group, output, name)
        identities = []
        for item in group:
            identity = f"Recording {item['recording']}, source trial {item['original']}"
            if item["analysis_index"] is not None:
                identity += f" = analysis trial {item['analysis_index']}"
            identities.append(identity)
        coverage = ""
        if len(selected) != len(requested):
            coverage = f" Full native traces are available for {len(selected)} of {len(requested)} conditions."
        pages.append(dict(
            title="Illustrative native gaze" if start == 0 else "Illustrative native gaze (continued)",
            figure=f"_qc/figures/{name}.png", figure_height=430,
            caption=". ".join(identities) + ". Full saved trial duration. The pale vertical line at zero marks GO." + coverage,
            paragraphs=[
                "Examples use the first usable completed and scored main trial per condition. Native samples are unfiltered, "
                "and missing samples and clock gaps break the gaze lines. Targets follow the saved display flips.",
                "The dashed green lines mark the reward peak projected onto each gaze axis. In the reward panel, "
                "the dotted horizontal line is the saved threshold. Vertical marks show accepted crossings. "
                "Evidence resets use the saved scoring times; some recordings retain crossings without a time-aligned evidence trace.",
            ],
        ))
    return pages, evidence
