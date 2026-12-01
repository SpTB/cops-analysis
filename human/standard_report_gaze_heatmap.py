"""Fixation-centered gaze/target densities using the gazeHeat.m defaults."""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from scipy.ndimage import convolve1d

if __package__:
    from .build_human_qc_report import boolean, save
    from .report_pipeline import _load_ex, _records
    from .standard_report_native_gaze import _eye_trace
else:
    from build_human_qc_report import boolean, save
    from report_pipeline import _load_ex, _records
    from standard_report_native_gaze import _eye_trace


BIN_SIZE_DEG = .25
SMOOTH_SIGMA_DEG = .5
PSEUDOCOUNT = 1e-6
COLOR_PERCENTILE = 99
MIN_CENTER_TRIALS = 30


def _texture_geometry(ex):
    setup = ex["setup"]
    rect = np.asarray(setup["screenRect"], float).reshape(4)
    center = np.asarray(ex.get("fix", {}).get("PCtr", []), float).reshape(-1)
    if len(center) < 2 or not np.isfinite(center[:2]).all():
        center = (rect[:2] + rect[2:]) / 2
    graph = ex["exp"]["CoPs"]["graph"]
    dim = float(np.asarray(graph["texture_dims"]).reshape(-1)[0]) * float(graph["size_mult"])
    offset = (rect[2:] - dim) / 2
    bounds = np.r_[offset, offset + dim]
    dpp = np.degrees(np.arctan(float(setup["monitorWidth"]) / 2 / float(setup["viewingDistance"]))) / (rect[2] / 2)
    return bounds, center[:2], dpp


def _to_plot_degrees(xy, center, dpp):
    return (xy - center) * np.array([dpp, -dpp])


def _edges(start, stop):
    inside = start + BIN_SIZE_DEG * np.arange(int(np.floor((stop - start) / BIN_SIZE_DEG)) + 1)
    if inside[-1] < stop:
        inside = np.r_[inside, stop]
    return inside


def _target_at_sample_times(trial, absolute, start):
    """Replicate the saved-frame branch of MATLAB computeStepIndices."""
    flips = np.asarray(trial.get("flip_info", []), float)
    steps = np.asarray(trial.get("frameStep", []), float).ravel()
    positions = _records(trial.get("targetPositions", []))
    if flips.ndim != 2 or len(flips) != len(steps) or not positions:
        return None
    times = flips[:, 0] - start
    valid = np.isfinite(times) & np.isfinite(steps) & (steps >= 1)
    if not valid.any():
        return None
    times, steps = times[valid], steps[valid]
    order = np.argsort(times, kind="stable")
    times, steps = times[order], steps[order]
    last = np.r_[np.diff(times) > 0, True]
    times, steps = times[last], steps[last]
    nsteps = float(trial.get("nsteps", np.nan))
    nsteps = min(int(nsteps), len(positions)) if np.isfinite(nsteps) and nsteps >= 1 else len(positions)
    steps = np.floor(steps + .5).astype(int).clip(1, nsteps)
    intervals = np.searchsorted(times, absolute - start + 1e-9, side="right") - 1
    step = np.ones(len(absolute), int)
    step[intervals >= 0] = steps[intervals[intervals >= 0]]
    xy = np.full((nsteps, 2, 2), np.nan)
    for j, record in enumerate(positions[:nsteps]):
        for target in (0, 1):
            value = np.asarray(record.get(f"targ{target+1}", {}).get("pos_abs", []), float).ravel()
            if len(value) >= 2:
                xy[j, target] = value[:2]
    return xy[step - 1]


def _trial_samples(ex, trial, geometry):
    bounds, center, dpp = geometry
    start, end = float(trial["TrialStart"]), float(trial["TrialEnd"])
    go = float(trial["times"]["stimOn"])
    eye = _eye_trace(ex, trial, start, end)
    if eye is None or not start <= go < end:
        return None
    absolute, gaze = eye
    keep = (
        (absolute >= go) & np.isfinite(gaze).all(axis=1)
        & np.all(gaze >= bounds[:2], axis=1) & np.all(gaze <= bounds[2:], axis=1)
    )
    absolute, gaze = absolute[keep], gaze[keep]
    if not len(gaze):
        return None
    screen = np.asarray(ex["setup"]["screenRect"], float).reshape(4)
    gaze_on_screen = np.all(gaze >= screen[:2], axis=1) & np.all(gaze <= screen[2:], axis=1)
    targets = _target_at_sample_times(trial, absolute[gaze_on_screen], start)
    if targets is None:
        return None
    paired = np.all((targets >= bounds[:2]) & (targets <= bounds[2:]), axis=(1, 2))
    if not paired.any():
        return None
    return (_to_plot_degrees(gaze[gaze_on_screen][paired], center, dpp),
            _to_plot_degrees(targets[paired].reshape(-1, 2), center, dpp))


def _smooth_pdf(counts):
    sigma_bins = SMOOTH_SIGMA_DEG / BIN_SIZE_DEG
    radius = max(1, int(np.ceil(3 * sigma_bins)))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(offsets ** 2) / (2 * sigma_bins ** 2))
    kernel /= kernel.sum()
    smooth = convolve1d(counts, kernel, axis=1, mode="constant", cval=0.)
    smooth = convolve1d(smooth, kernel, axis=0, mode="constant", cval=0.)
    return smooth / max(smooth.sum() * BIN_SIZE_DEG ** 2, np.finfo(float).eps)


def _density_fields(gaze_counts, target_counts):
    gaze = _smooth_pdf(gaze_counts)
    target = _smooth_pdf(target_counts)
    return gaze, target, np.log2((gaze + PSEUDOCOUNT) / (target + PSEUDOCOUNT))


def relative_from_map_pixels(local, extent):
    """Invert the task's 1-based mapping for recordings that saved only pixels."""
    local = np.asarray(local, float)
    extent = np.asarray(extent, float)
    if not (np.isfinite(local).all() and np.isfinite(extent).all()
            and np.all(extent > 1) and np.all((local >= 1) & (local <= extent))):
        return None
    return tuple((local - 1) / (extent - 1))


def format_reward_center(coordinates):
    return f"[{coordinates[0]:.4g}, {coordinates[1]:.4g}]"


def _reward_location(trial, geometry):
    bounds, center, dpp = geometry
    extent = bounds[2:] - bounds[:2]
    norm = np.asarray(trial.get("gaussRewardCenterNorm", []), float).reshape(-1)
    if len(norm) == 2 and np.isfinite(norm).all():
        norm = norm.clip(0, 1)
        local = (np.floor(norm * (extent - 1) + .5) + 1).clip(1, extent)
    else:
        local = np.asarray(trial.get("gaussRewardCenterPx", []), float).reshape(-1)
        norm = relative_from_map_pixels(local, extent) if len(local) == 2 else None
        if norm is None:
            return None
    peak = _to_plot_degrees(local + bounds[:2], center, dpp)
    sigma_px = float(trial.get("gaussSigmaPx", np.nan))
    sigma_deg = sigma_px * dpp if np.isfinite(sigma_px) and sigma_px > 0 else float(trial.get("gaussSigmaDeg", np.nan))
    return tuple(local), tuple(norm), (*peak, sigma_deg if np.isfinite(sigma_deg) and sigma_deg > 0 else None)


def _checked_raw(session):
    if not session.get("raw_file"):
        return None, None
    path = Path(session["raw_file"])
    if not path.is_file():
        return None, None
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != session["raw_sha256"]:
        raise ValueError("Gaze-heatmap raw recording hash differs from the report bundle")
    return _load_ex(path), dict(role="gaze_heatmap_recording", path=str(path), sha256=digest)


def compute_gaze_heatmaps(sessions, tables):
    """Accumulate matched gaze/target counts separately for each rendered center."""
    geometry = None
    groups, relative_by_trial = {}, {}
    sources, trial_counts = [], []
    unknown_centers = 0
    for recording_index, (session, table) in enumerate(zip(sessions, tables, strict=True), 1):
        main = table.loc[table.runPhase.eq("main")].sort_values("trialIndex")
        if main.empty:
            continue
        if main.trialIndex.duplicated().any():
            raise ValueError("Duplicate source trial in gaze heatmap")
        eligible = boolean(main.completed) & boolean(main.scored) & main.targetNum.eq(2)
        ids = set(main.loc[eligible, "trialIndex"].astype(int))
        ex, source = _checked_raw(session)
        metadata = dict(recording=session["session_id"], nCandidateTrials=len(ids),
                        nContributingTrials=0, nGazeSamples=0, nTargetSamples=0)
        trial_counts.append(metadata)
        if ex is None:
            unknown_centers += len(ids)
            continue
        current = _texture_geometry(ex)
        if geometry is None:
            geometry = current
            bounds, center, dpp = geometry
            low = _to_plot_degrees(bounds[:2], center, dpp)
            high = _to_plot_degrees(bounds[2:], center, dpp)
            xedges, yedges = _edges(low[0], high[0]), _edges(high[1], low[1])
            shape = len(xedges) - 1, len(yedges) - 1
        elif any(not np.allclose(a, b, rtol=0, atol=1e-9) for a, b in zip(current, geometry)):
            raise ValueError("Gaze heatmap requires the same fixation-centered display geometry across recordings")
        raw = _records(ex["Trials"])
        found_center = False
        for index in main.trialIndex.astype(int):
            trial = raw[index - 1]
            location = _reward_location(trial, current)
            if location is None:
                unknown_centers += int(index in ids)
                continue
            local, relative, peak = location
            relative_by_trial[recording_index, index] = relative
            found_center = True
            if index not in ids:
                continue
            if int(trial["target_num"]) != 2:
                raise ValueError("Gaze-heatmap source target count differs from frozen QC")
            if local not in groups:
                groups[local] = dict(relativeCenter=relative, mapPixels=local, nCandidateTrials=0,
                                     nContributingTrials=0, gazeCounts=np.zeros(shape),
                                     targetCounts=np.zeros(shape), peaks=set())
            group = groups[local]
            group["nCandidateTrials"] += 1
            samples = _trial_samples(ex, trial, current)
            if samples is None:
                continue
            gaze, target = samples
            gaze_hist = np.histogram2d(gaze[:, 0], gaze[:, 1], bins=(xedges, yedges))[0]
            target_hist = np.histogram2d(target[:, 0], target[:, 1], bins=(xedges, yedges))[0]
            if not gaze_hist.any() or not target_hist.any():
                continue
            group["gazeCounts"] += gaze_hist
            group["targetCounts"] += target_hist
            group["nContributingTrials"] += 1
            group["peaks"].add(peak)
            metadata["nContributingTrials"] += 1
            metadata["nGazeSamples"] += len(gaze)
            metadata["nTargetSamples"] += len(target)
        if found_center:
            sources.append(source)
    heatmaps, center_counts = [], []
    for group in groups.values():
        covered = group["nContributingTrials"]
        gaze_hist = group["gazeCounts"]
        target_hist = group["targetCounts"]
        center = dict(
            relativeCenter=group["relativeCenter"], mapPixels=group["mapPixels"],
            nCandidateTrials=group["nCandidateTrials"], nContributingTrials=covered,
            nGazeSamplesInBins=int(gaze_hist.sum()), nTargetSamplesInBins=int(target_hist.sum()),
            included=covered >= MIN_CENTER_TRIALS,
        )
        center_counts.append(center)
        if center["included"]:
            gaze_pdf, target_pdf, ratio = _density_fields(gaze_hist, target_hist)
            heatmaps.append(dict(
                xedges=xedges, yedges=yedges, gazeCounts=gaze_hist, targetCounts=target_hist,
                gazeDensity=gaze_pdf, targetDensity=target_pdf, logRatio=ratio, center=center,
                rewardPeaks=sorted(group["peaks"], key=lambda peak: (peak[0], peak[1], peak[2] or 0)),
            ))
    metrics = dict(
        nCandidateTrials=sum(row["nCandidateTrials"] for row in trial_counts),
        nContributingTrials=sum(row["nContributingTrials"] for row in trial_counts),
        nGazeSamples=sum(row["nGazeSamples"] for row in trial_counts),
        nTargetSamples=sum(row["nTargetSamples"] for row in trial_counts),
        binSizeDeg=BIN_SIZE_DEG, smoothSigmaDeg=SMOOTH_SIGMA_DEG, densityPseudocount=PSEUDOCOUNT,
        options="gazeHeat: paired valid native GO samples in texture, both targets, log2 PDF ratio",
        recordings=trial_counts, minCenterTrials=MIN_CENTER_TRIALS, nHeatmaps=len(heatmaps),
        nCandidateTrialsWithoutCenter=unknown_centers, rewardCenters=center_counts,
        nGazeSamplesInBins=sum(center["nGazeSamplesInBins"] for center in center_counts),
        nTargetSamplesInBins=sum(center["nTargetSamplesInBins"] for center in center_counts),
    )
    return heatmaps, sources, metrics, relative_by_trial


def _render(fields, output, name, ratio_limit, density_max):
    fig = plt.figure(figsize=(10, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(2.05, 1))
    ratio_ax = fig.add_subplot(grid[:, 0])
    gaze_ax = fig.add_subplot(grid[0, 1])
    target_ax = fig.add_subplot(grid[1, 1], sharex=gaze_ax, sharey=gaze_ax)
    xedges, yedges = fields["xedges"], fields["yedges"]
    ratio = fields["logRatio"]
    cmap = LinearSegmentedColormap.from_list(
        "gazeHeat_balance", [(0.08, .19, .55), (.26, .57, .78), (.96, .96, .96), (.88, .42, .31), (.55, .08, .11)]
    )
    ratio_mesh = ratio_ax.pcolormesh(xedges, yedges, ratio.T, cmap=cmap,
                                   vmin=-ratio_limit, vmax=ratio_limit, shading="flat")
    for axis, key in ((gaze_ax, "gazeDensity"), (target_ax, "targetDensity")):
        density_mesh = axis.pcolormesh(xedges, yedges, fields[key].T, cmap="magma", vmin=0, vmax=density_max, shading="flat")
    fig.colorbar(ratio_mesh, ax=ratio_ax, label="log₂(gaze / target density)", shrink=.8, pad=.03)
    fig.colorbar(density_mesh, ax=[gaze_ax, target_ax], label="Density (deg⁻²)", shrink=.85, pad=.03)
    for x, y, sigma in fields["rewardPeaks"]:
        if sigma is not None:
            ratio_ax.add_patch(Circle((x, y), sigma, fill=False, edgecolor="#253b36",
                                      linestyle=":", linewidth=1.05, zorder=3))
        ratio_ax.plot(x, y, "+", color="white", markersize=10, markeredgewidth=2.8, zorder=4)
        ratio_ax.plot(x, y, "+", color="#253b36", markersize=8, markeredgewidth=1.5, zorder=5)
    if fields["rewardPeaks"]:
        handles = [Line2D([], [], color="#253b36", marker="+", linestyle="none", label="Reward peak")]
        if any(peak[2] is not None for peak in fields["rewardPeaks"]):
            handles.append(Line2D([], [], color="#253b36", linestyle=":", label="Reward 1 SD"))
        ratio_ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=True,
                        facecolor="white", framealpha=.94)
    ratio_ax.set_title("Gaze relative to target occupancy", loc="left", fontweight="bold")
    gaze_ax.set_title("Gaze density", loc="left", fontsize=10)
    target_ax.set_title("Target density", loc="left", fontsize=10)
    ratio_ax.set_ylabel("Y from fixation (deg, up positive)")
    for axis in (ratio_ax, gaze_ax, target_ax):
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(labelsize=8.5)
    ratio_ax.set_xlabel("X from fixation (deg)")
    target_ax.set_xlabel("X from fixation (deg)", fontsize=9)
    gaze_ax.tick_params(labelbottom=False)
    save(fig, Path(output), name)


def build_gaze_heatmap_pages(sessions, tables, figure_dir):
    """Return one report page per qualifying center and the original trial coordinates."""
    heatmaps, sources, metrics, relative_by_trial = compute_gaze_heatmaps(sessions, tables)
    if not heatmaps:
        return [], sources, metrics, relative_by_trial
    ratio_limit = max(float(np.percentile(np.abs(fields["logRatio"]), COLOR_PERCENTILE, method="hazen"))
                      for fields in heatmaps)
    ratio_limit = max(ratio_limit, 1e-6)
    density_max = max(max(fields["gazeDensity"].max(), fields["targetDensity"].max()) for fields in heatmaps)
    scale_note = ("All centers use the same color scales." if len(heatmaps) > 1
                  else "The two density panels use the same scale.")
    pages = []
    for index, fields in enumerate(heatmaps, 1):
        center = fields["center"]
        location = format_reward_center(center["relativeCenter"])
        covered = center["nContributingTrials"]
        candidates = center["nCandidateTrials"]
        name = "gaze_target_occupancy" if len(heatmaps) == 1 else f"gaze_target_occupancy_{index}"
        _render(fields, figure_dir, name, ratio_limit, density_max)
        pages.append(dict(
            title=f"Gaze occupancy at reward center {location}",
            figure=f"_qc/figures/{name}.png", figure_height=365,
            caption=(f"{covered} of {candidates} completed and scored two-target main trials at this center contributed "
                     f"{center['nGazeSamplesInBins']:,} valid gaze and {center['nTargetSamplesInBins']:,} paired target samples."),
            paragraphs=[
                f"Each heatmap uses one reward center with at least {MIN_CENTER_TRIALS} contributing trials. "
                "Locations are normalized to the stimulus field, with [0, 0] at the upper left.",
                "Following MATLAB gazeHeat, both target positions are sampled at valid gaze times during GO. "
                "The densities use 0.25° bins and 0.5° Gaussian smoothing. The ratio adds 1e-6 to each density before taking log2.",
                "Warm colors mark where gaze density exceeds target density. Cool colors show the reverse. " + scale_note,
            ],
        ))
    return pages, sources, metrics, relative_by_trial
