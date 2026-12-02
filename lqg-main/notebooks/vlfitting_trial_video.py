"""Export the loaded VL2 session's target, gaze and reward timing as MP4."""

from html import escape
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import rc_context
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator


_FPS = 30
_PAPER, _INK, _MUTED = "#F5F6F8", "#162436", "#48586B"
_GRID, _BORDER = "#E2E7EE", "#C8D2DF"
_REWARD, _CENTER = "#A63774", "#67738A"
_SERIES = (("t_left", "Target left", "#BC7200"), ("t_right", "Target right", "#006DA9"),
           ("gaze", "Gaze", "#008463"))


class _Trajectory:
    def __init__(self, axis, label, color, time, points, *, gaze=False):
        keep = np.isfinite(time)
        order = np.flatnonzero(keep)[np.argsort(time[keep], kind="stable")]
        self.time, self.points = time[order], points[order]
        self.valid = np.isfinite(self.points).all(axis=1)
        adjacent = self.valid[:-1] & self.valid[1:]
        self.segments = np.stack([self.points[:-1], self.points[1:]], axis=1)[adjacent]
        self.ends = self.time[1:][adjacent]
        self.color = to_rgba(color)
        self.trace = LineCollection([], linewidths=2.05 if gaze else 2.5,
                                    capstyle="round", zorder=3 if gaze else 2)
        axis.add_collection(self.trace)
        self.marker, = axis.plot([], [], marker="o", linestyle="none", color=color,
                                 markeredgecolor="white", markeredgewidth=1.55,
                                 markersize=8.5 if gaze else 10.5,
                                 zorder=6 if gaze else 5)
        self.legend = Line2D([], [], color=color, marker="o", markersize=6.5,
                             markeredgecolor="white", linewidth=2.5, label=label)

    def update(self, time):
        index = np.searchsorted(self.time, time, side="right") - 1
        available = index >= 0 and self.valid[index]
        if available:
            x, y = self.points[index]
            self.marker.set_data([x], [y])
        else:
            self.marker.set_data([], [])
        end = np.searchsorted(self.ends, time, side="right")
        self.trace.set_segments(self.segments[:end])
        colors = np.tile(self.color, (end, 1))
        colors[:, 3] = .085 + .85 * np.clip(1 - (time - self.ends[:end]) / 1.35, 0, 1)
        self.trace.set_colors(colors)
        return available


def _spatial_limits(series, center, sigma):
    points = np.concatenate([trace.points[trace.valid] for trace in series])
    if not len(points):
        raise ValueError("No finite target or gaze positions are available for this trial")
    if sigma is not None:
        points = np.vstack([points, center - sigma, center + sigma])
    low, high = points.min(axis=0), points.max(axis=0)
    width, height = np.maximum(1.09 * (high - low), 50)
    height = max(height, width / 1.08)
    mid_x, mid_y = (low + high) / 2
    half_width = .54 * height
    return (mid_x - half_width, mid_x + half_width), (mid_y + height / 2, mid_y - height / 2)


def _segment_ticks(times, low, high):
    return [[(time, low), (time, high)] for time in times]


def _trial_animation(session, trial):
    steps = session["steps"].loc[lambda table: table["trial"].eq(trial)]
    metadata = session["trials"].loc[lambda table: table["trial"].eq(trial)]
    if steps.empty or len(metadata) != 1:
        raise ValueError(f"Trial {trial} has no complete trajectory and timing record")
    record = metadata.iloc[0]
    duration = float(record["trial_duration_sec"])
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError(f"Trial {trial} has no positive recorded duration")
    target_time = steps["step_onset_trial_sec"].to_numpy(float)
    finite_time = target_time[np.isfinite(target_time)]
    if not finite_time.size:
        raise ValueError(f"Trial {trial} has no timed target steps")
    first_step = float(finite_time.min())
    stim_on = record.get("stim_on_trial_sec", first_step)
    if not np.isfinite(stim_on):
        stim_on = first_step
    events = session["events"]
    rewards = (events.loc[events["trial"].eq(trial), "reward_time_trial_sec"].to_numpy(float)
               if not events.empty else np.empty(0))
    rewards = np.sort(rewards[(rewards >= 0) & (rewards <= duration)])

    figure = Figure(figsize=(11.20, 10.80), dpi=100, facecolor=_PAPER)
    FigureCanvasAgg(figure)
    figure.text(.10, .947, f"Trial {trial}", fontsize=31, fontweight="bold",
                color=_INK, va="center")
    figure.text(.10, .904, str(session["session_id"]), fontsize=13, color=_MUTED, va="center")
    clock = figure.text(.90, .945, "", family="DejaVu Sans Mono", fontsize=17,
                        color=_INK, ha="right", va="center")
    figure.text(.90, .906, "REAL-TIME PLAYBACK", fontsize=8.5, fontweight="bold",
                color=_MUTED, ha="right", va="center")

    spatial = figure.add_axes([.10, .255, .80, .578], facecolor="white")
    spatial.set(xlabel="Horizontal position (px)", ylabel="Vertical position (px, down positive)")
    spatial.set_aspect("equal", adjustable="box")
    spatial.xaxis.labelpad, spatial.yaxis.labelpad = 9, 10
    spatial.xaxis.set_major_locator(MaxNLocator(nbins=6))
    spatial.yaxis.set_major_locator(MaxNLocator(nbins=6))
    spatial.tick_params(labelsize=10, length=0, pad=7)
    spatial.grid(color=_GRID, linewidth=.7)
    spatial.set_axisbelow(True)

    trajectories = []
    for prefix, label, color in _SERIES:
        points = steps[[f"{prefix}_x_px", f"{prefix}_y_px"]].to_numpy(dtype=float, copy=True)
        is_gaze = prefix == "gaze"
        time = target_time
        if is_gaze:
            if "gaze_valid" in steps:
                points[~steps["gaze_valid"].fillna(False).to_numpy(bool)] = np.nan
            if "gaze_t_rel_sec" in steps:
                gaze_time = steps["gaze_t_rel_sec"].to_numpy(float)
                time = np.where(np.isfinite(gaze_time), gaze_time, target_time)
        trajectories.append(_Trajectory(spatial, label, color, time, points, gaze=is_gaze))
    left, right, gaze = trajectories

    center = np.asarray([record.get("reward_center_x_px", np.nan),
                         record.get("reward_center_y_px", np.nan)], dtype=float)
    sigma = float(record.get("reward_sigma_px", np.nan))
    sigma = sigma if np.isfinite(center).all() and np.isfinite(sigma) and sigma > 0 else None
    center_marks = []
    legend = [trace.legend for trace in trajectories]
    if sigma is not None:
        ring = Circle(center, sigma, linestyle=(0, (3, 3)), linewidth=1.15,
                      edgecolor=_CENTER, facecolor="none", alpha=.72, zorder=1)
        spatial.add_patch(ring)
        cross, = spatial.plot(*center, linestyle="none", marker="+", markersize=10,
                              markeredgewidth=1.25, color=_CENTER, alpha=.78, zorder=1)
        center_marks.extend([ring, cross])
        legend.append(Line2D([], [], color=_CENTER, marker="+", markersize=7,
                             linestyle=(0, (3, 3)), label="Reward center (1 SD)"))
    xlim, ylim = _spatial_limits(trajectories, center, sigma)
    spatial.set(xlim=xlim, ylim=ylim)
    figure.legend(handles=legend, loc="center left", bbox_to_anchor=(.09, .858),
                  ncol=len(legend), frameon=False, columnspacing=1.7,
                  handletextpad=.52, fontsize=11, labelcolor=_INK)
    gaze_status = figure.text(.90, .858, "", ha="right", va="center", fontsize=9.5, color=_MUTED)
    waiting = spatial.text(.5, .51, "Before target onset", transform=spatial.transAxes,
                           ha="center", va="center", fontsize=15, color=_MUTED,
                           bbox={"facecolor": "white", "edgecolor": _GRID,
                                 "boxstyle": "round,pad=.55"}, zorder=9)

    figure.text(.10, .169, "Reward releases", fontsize=15, fontweight="bold", color=_INK, va="center")
    counter = figure.text(.90, .169, "", fontsize=11, fontweight="bold",
                          color=_REWARD, va="center", ha="right")
    timeline = figure.add_axes([.10, .090, .80, .059], facecolor="white")
    timeline.set(xlim=(0, duration), ylim=(0, 1), yticks=[], xlabel="Time from trial onset (s)")
    timeline.xaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]))
    timeline.tick_params(axis="x", labelsize=10, length=0, pad=7)
    timeline.xaxis.labelpad = 7
    timeline.spines[["left", "right", "top"]].set_visible(False)
    timeline.axvspan(0, np.clip(stim_on, 0, duration), color="#EBEFF4", zorder=0)
    timeline.hlines(.25, 0, duration, color=_GRID, linewidth=2, zorder=1)
    progress, = timeline.plot([], [], color=_INK, alpha=.25, linewidth=2, zorder=1.5)
    timeline.vlines(rewards, .25, .76, colors="#E6C7D8", linewidth=2.1, zorder=2)
    releases = timeline.vlines([], .25, .76, colors=_REWARD, linewidth=2.4, zorder=3)
    pulse = timeline.vlines([], .20, .81, colors=_REWARD, linewidth=4.6, zorder=4)
    playhead, = timeline.plot([], [], color=_INK, linewidth=1.3, zorder=5)
    pointer, = timeline.plot([], [], marker="v", color=_INK, markersize=5,
                             linestyle="none", zorder=5, clip_on=False)

    def update(time):
        clock.set_text(f"{time:05.2f} / {duration:.2f} s")
        before_targets = time < first_step
        waiting.set_visible(before_targets)
        for artist in center_marks:
            artist.set_visible(not before_targets)
        left.update(time)
        right.update(time)
        has_gaze = gaze.update(time)
        gaze_status.set_text("Gaze unavailable" if not before_targets and not has_gaze else "")
        released = rewards[:np.searchsorted(rewards, time, side="right")]
        recent = released[released > time - .20]
        counter.set_text(f"{len(released)} / {len(rewards)} released")
        releases.set_segments(_segment_ticks(released, .25, .76))
        pulse.set_segments(_segment_ticks(recent, .20, .81))
        progress.set_data([0, time], [.25, .25])
        playhead.set_data([time, time], [.11, .90])
        pointer.set_data([time], [.94])

    return figure, update, duration


def export_trial_mp4(session, trial, output):
    """Write one full physical trial at 30 fps using the loaded session."""
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("The output filename must end in .mp4")
    if output.exists():
        raise FileExistsError(f"A file already exists at {output}")
    use_ffmpeg = FFMpegWriter.isAvailable()
    if not use_ffmpeg and sys.platform != "win32":
        raise RuntimeError("MP4 export requires FFmpeg on PATH")
    output.parent.mkdir(parents=True, exist_ok=True)

    style = {"font.family": "DejaVu Sans", "axes.edgecolor": _BORDER,
             "axes.labelcolor": _MUTED, "xtick.color": _MUTED, "ytick.color": _MUTED}
    with rc_context(style), TemporaryDirectory(prefix=".trial-video-", dir=output.parent) as folder:
        staged = Path(folder) / "trial.mp4"
        figure, update, duration = _trial_animation(session, trial)
        times = np.arange(max(2, int(np.ceil(_FPS * duration)))) / _FPS
        times[-1] = duration
        try:
            if use_ffmpeg:
                writer = FFMpegWriter(fps=_FPS, codec="h264", bitrate=5000,
                                      extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
                with writer.saving(figure, str(staged), dpi=100):
                    for time in times:
                        update(time)
                        writer.grab_frame()
            else:
                from PIL import Image
                from vlfitting_windows_mp4 import write_mp4

                def frames():
                    for time in times:
                        update(time)
                        figure.canvas.draw()
                        yield Image.fromarray(np.asarray(figure.canvas.buffer_rgba()))

                write_mp4(staged, figure.canvas.get_width_height(), frames(), _FPS)
        finally:
            figure.clear()
        with output.open("xb"):
            pass
        try:
            staged.replace(output)
        except OSError:
            output.unlink()
            raise
    return output


def make_trial_video_exporter(session, *, default_trial=None):
    """Display a trial picker and export button for one loaded physical session."""
    from vallearn_interactive import _IntegerNavigator, _widget_dependencies

    widgets, display = _widget_dependencies()
    navigator = _IntegerNavigator(widgets, "Trial", session["steps"]["trial"].dropna().unique())
    navigator.set_values(navigator.values, preferred=default_trial)
    navigator.control.observe(lambda _: navigator.sync_buttons(), names="value")
    folder = widgets.Text(
        value=str(Path(__file__).resolve().parent / "trial-videos"),
        description="Folder:", layout=widgets.Layout(width="min(800px, 100%)"),
    )
    button = widgets.Button(description="Export MP4", icon="download")
    status = widgets.HTML()
    session_id = str(session["session_id"])
    safe_session_id = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)

    def export(_):
        trial = navigator.value
        if trial not in navigator.values:
            status.value = f"Trial {trial} is unavailable in this session."
            return
        if not folder.value.strip():
            status.value = "Enter an output folder."
            return
        stem = f"{safe_session_id}_trial-{trial:02d}_target-gaze-rewards"
        destination = Path(folder.value.strip()).expanduser()
        path = destination / f"{stem}.mp4"
        copy = 2
        while path.exists():
            path = destination / f"{stem}_{copy}.mp4"
            copy += 1
        button.disabled = True
        status.value = f"Rendering trial {trial}…"
        try:
            exported = export_trial_mp4(session, trial, path)
        except Exception as exc:
            status.value = f"Export failed: {escape(str(exc))}"
        else:
            status.value = f"Saved <code>{escape(str(exported))}</code>"
        finally:
            button.disabled = False

    button.on_click(export)
    controls = widgets.VBox([widgets.Label(f"Video export · {session_id}"),
                             widgets.HBox([navigator.box, button]), folder, status])
    display(controls)
    return controls
