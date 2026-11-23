"""Lightweight spatial playback of saved SM/SM3 trial observations.

Playback updates a small SVG, not a Matplotlib figure or a model fit. Saved
model-step positions are held until the next observation: no gaze interpolation
or new state inference. Coordinates retain their original screen-y-down frame.
"""
from __future__ import annotations

import numpy as np
import ipywidgets as widgets


SPEEDS = (.25, .5, 1., 2., 4., 8.)


def _block_models(artifact):
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm")
    fitted = artifact["independent" if model == "sm3" else "two_stage"]
    blocks = {int(item["block"]): item["model"] for item in fitted["block_results"]}
    if not blocks:
        raise ValueError("The saved artifact contains no fitted trials to replay")
    return blocks


def _model_data(model):
    return model["sensory_model"]["_data"] if "sensory_model" in model else model["_data"]


def _plot_bounds(data):
    bounds = np.asarray(data.get("screen_bounds", []), dtype=float).reshape(-1)
    if (len(bounds) == 4 and np.isfinite(bounds).all()
            and np.all(bounds[2:] > bounds[:2])):
        return bounds.copy(), False
    # One fallback for the whole block, not frame/trial-wise autoscaling.
    pieces = [np.asarray(data[key], float).reshape(-1, 2) for key in ("x1", "x2", "gaze")]
    if data.get("reward_center") is not None:
        pieces.append(np.asarray(data["reward_center"], float).reshape(-1, 2))
    points = np.concatenate(pieces)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError("No screen bounds or finite positions are available")
    low, high = points.min(axis=0), points.max(axis=0)
    padding = np.maximum((high-low)*.08, 1.)
    return np.r_[low-padding, high+padding], True


def _trial_payload(model, trial_no, fps):
    data = _model_data(model)
    numbers = np.asarray(model.get("trial_idx", data.get("trial_idx")), int)
    rows = np.flatnonzero(numbers == int(trial_no))
    if len(rows) != 1:
        raise ValueError(f"Trial {trial_no} is not uniquely available in this block")
    row = int(rows[0])
    left, right, gaze = [np.array(data[key][row], dtype=float, copy=True)
                         for key in ("x1", "x2", "gaze")]
    if left.shape != right.shape or left.shape != gaze.shape or left.ndim != 2 or left.shape[1] != 2:
        raise ValueError("Saved replay positions must have matching (time,2) shapes")
    target_numbers = data.get("target_num")
    target_num = (int(np.asarray(target_numbers)[row]) if target_numbers is not None
                  and np.isfinite(np.asarray(target_numbers)[row])
                  else 2)
    if target_num == 1:
        if not np.isfinite(left).any() and np.isfinite(right).any():
            left = right.copy()
        right[:] = np.nan
    available = data.get("gaze_available", data.get("mask"))
    gaze_valid = np.isfinite(gaze).all(axis=1)
    if available is not None:
        gaze_valid &= np.asarray(available[row], bool)
    gaze[~gaze_valid] = np.nan
    observed = np.isfinite(left).all(axis=1) | np.isfinite(right).all(axis=1) | gaze_valid
    indices = np.flatnonzero(observed)
    # Keep internal missing periods but never extrapolate the padded tail.
    if len(indices):
        stop = int(indices[-1])+1
    else:
        clock = data.get("t_rel")
        finite_time = np.array([], int) if clock is None else np.flatnonzero(np.isfinite(clock[row]))
        stop = int(finite_time[-1])+1 if len(finite_time) else 1
        if not len(left):
            left = right = gaze = np.full((1, 2), np.nan)
    left, right, gaze = left[:stop], right[:stop], gaze[:stop]
    dt = float(model.get("config", {}).get("median_dt", 1./30.))
    if not np.isfinite(dt) or dt <= 0:
        dt = 1./30.
    raw_time = data.get("t_rel")
    time = np.arange(stop, dtype=float)*dt
    if raw_time is not None:
        recorded = np.asarray(raw_time[row][:stop], dtype=float)
        time[:] = np.nan
        time[:len(recorded)] = recorded
    steps = data.get("step")
    if steps is None:
        steps = np.arange(stop)
    else:
        recorded_steps = np.asarray(steps[row][:stop], float)
        steps = np.full(stop, np.nan)
        steps[:len(recorded_steps)] = recorded_steps
    repaired = raw_time is None
    if not np.isfinite(time[0]):
        time[0], repaired = 0., True
    for index in range(1, stop):
        if np.isfinite(time[index]) and time[index] > time[index-1]:
            continue
        step_delta = steps[index]-steps[index-1]
        if not np.isfinite(step_delta) or step_delta <= 0:
            step_delta = 1.
        time[index] = time[index-1]+dt*step_delta
        repaired = True
    centers = data.get("reward_center")
    center = None
    if centers is not None:
        candidate = np.asarray(centers[row], float)
        if candidate.shape == (2,) and np.isfinite(candidate).all():
            center = candidate.copy()
    bounds, inferred = _plot_bounds(data)
    duration = float(time[-1]-time[0])
    return dict(time=time, x1=left, x2=right, gaze=gaze,
        reward_center=center, bounds=bounds, bounds_inferred=inferred,
        tick_max=int(np.ceil(duration*fps)), duration=duration, start_time=float(time[0]),
        trial_no=int(trial_no), target_num=target_num, has_positions=bool(len(indices)),
        position_unit=str(model.get("position_unit", data.get("position_unit", "deg"))),
        background=float(data.get("background", np.full(len(numbers), np.nan))[row]),
        visibility=float(data.get("visibility", np.full(len(numbers), np.nan))[row]),
        clock_repaired=repaired, max_hold_sec=max(3*dt, .075))


def _frame_state(payload, tick, fps, reward_times=None):
    elapsed = min(max(float(tick)/fps, 0.), payload["duration"])
    time = payload["start_time"]+elapsed
    index = int(np.clip(np.searchsorted(payload["time"], time+1e-10, side="right")-1,
                        0, len(payload["time"])-1))

    def finite_position(key):
        point = payload[key][index]
        stale = time-payload["time"][index] > payload.get("max_hold_sec", np.inf)
        return point if not stale and np.isfinite(point).all() else None

    count, flash = None, False
    if reward_times is not None:
        times = np.asarray(reward_times, float)
        count = int(np.searchsorted(times, time+1e-10, side="right"))
        flash = count > 0 and 0. <= time-times[count-1] <= .2+1e-10
    return dict(source_index=index, time_sec=time, left=finite_position("x1"),
        right=finite_position("x2"), gaze=finite_position("gaze"),
        reward_center=payload["reward_center"], reward_count=count, reward_flash=flash,
        background=payload.get("background", np.nan), visibility=payload.get("visibility", np.nan),
        target_num=payload.get("target_num", 2))


def _render_frame_svg(frame, bounds, width=760):
    xmin, ymin, xmax, ymax = map(float, bounds)
    dx, dy = xmax-xmin, ymax-ymin
    radius = min(dx, dy)*.014
    stroke = radius*.25
    background = frame.get("background", np.nan)
    background_color = "#f0f0f0" if np.isfinite(background) and background >= 0 else "white"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Trial replay" '
             f'viewBox="{xmin:g} {ymin:g} {dx:g} {dy:g}" width="{width}" '
             f'height="{int(round(width*dy/dx))}" style="max-width:100%;height:auto;'
             f'background:{background_color};border:1px solid #ddd;overflow:hidden">',
             f'<rect id="replay-background" x="{xmin:g}" y="{ymin:g}" width="{dx:g}" '
             f'height="{dy:g}" fill="{background_color}"/>']
    for key, identifier, color in (("left", "target-left", "#ff7f0e"),
                                    ("right", "target-right", "#1f77b4")):
        point = frame.get(key)
        if point is not None:
            parts.append(f'<circle id="{identifier}" cx="{point[0]:.8g}" cy="{point[1]:.8g}" '
                         f'r="{radius:g}" fill="{color}"/>')
    point = frame.get("reward_center")
    if point is not None:
        x, y = point
        arm = radius*1.25
        parts.append(f'<path id="reward-peak" d="M {x-arm:.8g},{y:.8g} H {x+arm:.8g} '
                     f'M {x:.8g},{y-arm:.8g} V {y+arm:.8g}" stroke="#009E73" '
                     f'stroke-width="{stroke*1.7:g}" fill="none"/>')
    point = frame.get("gaze")
    if point is not None:
        size = radius*1.4
        parts.append(f'<rect id="gaze" x="{point[0]-size/2:.8g}" y="{point[1]-size/2:.8g}" '
                     f'width="{size:g}" height="{size:g}" fill="black"/>')
    if frame.get("reward_flash", False):
        parts.append('<g id="reward-release">')
        if point is not None:
            parts.append(f'<circle cx="{point[0]:.8g}" cy="{point[1]:.8g}" r="{radius*2.6:g}" '
                         f'fill="none" stroke="#E69F00" stroke-width="{stroke*1.7:g}"/>')
        parts.append(f'<text x="{xmin+radius:g}" y="{ymin+radius*2:g}" '
                     f'font-family="sans-serif" font-size="{radius*1.8:g}" '
                     'font-weight="bold" fill="#9c6500">REWARD</text></g>')
    parts.append('</svg>')
    return ''.join(parts)


class SMTrialReplay(widgets.VBox):
    """Standard ipywidgets controls with no custom JavaScript dependency."""

    def __init__(self, artifact, *, block=None, trial_no=None, fps=30, speed=1.,
                 repeat=False, width=760, reward_events=None, reward_cache_root=None,
                 include_all_trials=True):
        if not np.isfinite(fps) or int(fps) != fps or not 1 <= fps <= 60:
            raise ValueError("fps must be an integer between 1 and 60")
        if float(speed) not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        if not 200 <= int(width) <= 1600:
            raise ValueError("width must be between 200 and 1600 pixels")
        self.fps, self.width = int(fps), int(width)
        reward_artifact = artifact
        if include_all_trials:
            from sm_replay_data import load_replay_blocks
            self._models, reward_artifact, self.replay_audit = load_replay_blocks(artifact)
        else:
            self._models = _block_models(artifact)
            self.replay_audit = dict(source="main fitted subset only")
        blocks = sorted(self._models)
        block = blocks[0] if block is None else int(block)
        if block not in self._models:
            raise ValueError(f"Block {block} is unavailable")
        self._busy, self._last_count = True, None
        self.reward_audit = dict(source="explicit reward_events")
        if reward_events is None:
            from sm_replay_rewards import load_replay_rewards
            reward_events, self.reward_audit = load_replay_rewards(reward_artifact, reward_cache_root=reward_cache_root)
        self._rewards = {}
        for key, values in reward_events.items():
            times = np.asarray(values, float).reshape(-1)
            if not np.isfinite(times).all() or np.any(times < 0):
                raise ValueError("Reward releases require finite, nonnegative trial-relative times")
            self._rewards[key] = np.sort(times.copy())
        self.frame_svg = widgets.HTML()
        self.status = widgets.HTML()
        self.condition_label = widgets.HTML(layout=widgets.Layout(margin="0 0 2px 0"))
        trial_count = sum(len(model["trial_idx"]) for model in self._models.values())
        complete = self.replay_audit.get("complete_session_replay", False)
        if include_all_trials and complete:
            coverage_text = f"All recorded trials: {trial_count} (from existing session exports)."
        elif include_all_trials:
            coverage_text = (f"Available trials: {trial_count}. Full-session export coverage is incomplete; "
                             "saved fitting observations are used where possible. See TRIAL_REPLAY.replay_audit.")
        else:
            coverage_text = f"Main fitting subset only: {trial_count} trials."
        self.coverage_label = widgets.HTML(f"<small>{coverage_text}</small>")
        self.controls = dict(
            block=widgets.Dropdown(options=[(f"Block {b}", b) for b in blocks], value=block,
                                   description="Block:", layout=widgets.Layout(width="175px")),
            trial=widgets.Dropdown(description="Trial:", layout=widgets.Layout(width="365px")),
            play=widgets.Play(value=0, min=0, max=1, interval=33, step=1,
                              repeat=bool(repeat), show_repeat=False,
                              description="Play/pause", tooltip="Play or pause the trial"),
            frame=widgets.IntSlider(value=0, min=0, max=1, step=1, description="Time:",
                                    readout=False, continuous_update=True,
                                    layout=widgets.Layout(width="570px")),
            slower=widgets.Button(description="Slower", icon="backward", layout=widgets.Layout(width="100px")),
            faster=widgets.Button(description="Faster", icon="forward", layout=widgets.Layout(width="100px")),
            speed=widgets.Dropdown(options=[(f"{s:g}×", s) for s in SPEEDS], value=float(speed),
                                   description="Speed:", layout=widgets.Layout(width="140px")),
            restart=widgets.Button(description="Replay", icon="refresh", layout=widgets.Layout(width="100px")),
            repeat=widgets.Checkbox(value=bool(repeat), description="Loop", indent=False,
                                    layout=widgets.Layout(width="85px")))
        c = self.controls
        legend = widgets.HTML('<span style="color:#ff7f0e">●</span> TLeft &nbsp; '
            '<span style="color:#1f77b4">●</span> TRight &nbsp; '
            '<span style="color:black">■</span> Gaze &nbsp; '
            '<span style="color:#009E73;font-weight:bold">＋</span> Reward peak &nbsp; '
            '<span style="color:#9c6500">◯</span> Reward release')
        note = widgets.HTML('<small>Cached session-step replay (not native eye video); missing gaze is hidden. '
            'Speed is nominal and may be slower if the notebook is busy.</small>')
        super().__init__([
            self.coverage_label,
            widgets.HBox([c["block"], c["trial"]]),
            widgets.HBox([c["play"], c["restart"], c["slower"], c["speed"], c["faster"], c["repeat"]]),
            c["frame"], self.status, legend, self.condition_label, self.frame_svg, note])
        self._link = widgets.link((c["play"], "value"), (c["frame"], "value"))
        c["block"].observe(self._on_block, names="value")
        c["trial"].observe(self._on_trial, names="value")
        c["frame"].observe(self._draw, names="value")
        c["speed"].observe(self._on_speed, names="value")
        c["repeat"].observe(lambda change: setattr(c["play"], "repeat", change["new"]), names="value")
        c["slower"].on_click(lambda button: self._change_speed(-1))
        c["faster"].on_click(lambda button: self._change_speed(1))
        c["restart"].on_click(self._restart)
        self._set_trial_options(trial_no)
        self._busy = False
        self._load_trial()
        self._on_speed()

    def _set_trial_options(self, selected=None):
        data = _model_data(self._models[self.controls["block"].value])
        model = self._models[self.controls["block"].value]
        numbers = np.asarray(model.get("trial_idx", data.get("trial_idx")), int)
        options = [(f"Trial {number}: bg={data['background'][row]:g}, vis={data['visibility'][row]:g}", int(number))
                   for row, number in enumerate(numbers)]
        if not len(options):
            raise ValueError("Selected block contains no replayable trials")
        if selected is not None and int(selected) not in numbers:
            raise ValueError(f"Trial {selected} is unavailable in this block")
        self.controls["trial"].options = options
        self.controls["trial"].value = options[0][1] if selected is None else int(selected)

    def _load_trial(self):
        self._busy = True
        c = self.controls
        c["play"].playing = False
        self.current = _trial_payload(self._models[c["block"].value], c["trial"].value, self.fps)
        visibility, background = self.current["visibility"], self.current["background"]
        visibility_text = f"{visibility:g}" if np.isfinite(visibility) else "unavailable"
        background_text = ("unavailable" if not np.isfinite(background) else
                           ("control — no background" if background < 0 else "dynamic — light gray"))
        self.condition_label.value = (f'<div style="text-align:left"><b>Visibility:</b> {visibility_text} '
            f'&nbsp; <b>Background:</b> {background_text} '
            f'&nbsp; <b>Targets:</b> {self.current["target_num"]}</div>')
        self.current["reward_times"] = self._rewards.get((c["block"].value, c["trial"].value))
        releases = self.current["reward_times"]
        if releases is not None and len(releases):
            # A release after the final stored model-step sample must still
            # appear. Stale positions are hidden rather than extrapolated.
            self.current["duration"] = max(self.current["duration"], float(releases[-1])-self.current["start_time"])
            self.current["tick_max"] = int(np.ceil(self.current["duration"]*self.fps))
        self._last_count = None
        # Reset before reducing maxima; linked values stay inside both ranges.
        c["play"].value = c["frame"].value = 0
        c["play"].max = c["frame"].max = self.current["tick_max"]
        c["play"].disabled = c["frame"].disabled = self.current["tick_max"] == 0
        self._busy = False
        self._draw()

    def _on_block(self, change):
        if self._busy:
            return
        self._busy = True
        self.controls["play"].playing = False
        self._set_trial_options()
        self._busy = False
        self._load_trial()

    def _on_trial(self, change):
        if not self._busy:
            self._load_trial()

    def _draw(self, change=None):
        if self._busy:
            return
        c = self.controls
        frame = _frame_state(self.current, c["frame"].value, self.fps, self.current["reward_times"])
        count = frame["reward_count"]
        if count is not None and self._last_count is not None and count > self._last_count:
            # Fast playback can skip over a release's .2-second display window.
            frame["reward_flash"] = True
        self._last_count = count
        total = None if self.current["reward_times"] is None else len(self.current["reward_times"])
        rewards = "unavailable (no cached release timestamps)" if count is None else f"{count} / {total}"
        gaze = " &nbsp; <em>Gaze unavailable</em>" if frame["gaze"] is None else ""
        bounds = " &nbsp; <em>Bounds inferred from saved data</em>" if self.current["bounds_inferred"] else ""
        peak = " &nbsp; <em>Reward peak unavailable</em>" if self.current["reward_center"] is None else ""
        missing = " &nbsp; <em>No saved positions in this trial</em>" if not self.current["has_positions"] else ""
        self.status.value = (f'<b>Time:</b> {frame["time_sec"]:.2f} s from trial start '
            f'&nbsp; <b>Sample:</b> {frame["source_index"]+1}/{len(self.current["time"])} '
            f'&nbsp; <b>Releases:</b> {rewards}{gaze}{bounds}{peak}{missing}')
        self.frame_svg.value = _render_frame_svg(frame, self.current["bounds"], self.width)
        if c["frame"].value >= c["frame"].max and not c["repeat"].value:
            c["play"].playing = False

    def _on_speed(self, change=None):
        speed = self.controls["speed"].value
        self.controls["play"].step = max(1, int(speed))
        self.controls["play"].interval = max(1, int(round(1000./self.fps/min(speed, 1.))))
        self.controls["slower"].disabled = speed == SPEEDS[0]
        self.controls["faster"].disabled = speed == SPEEDS[-1]

    def _change_speed(self, direction):
        index = SPEEDS.index(self.controls["speed"].value)
        self.controls["speed"].value = SPEEDS[int(np.clip(index+direction, 0, len(SPEEDS)-1))]

    def _restart(self, button=None):
        self.controls["play"].playing = False
        self.controls["frame"].value = 0
        self._last_count = None
        self._draw()
        self.controls["play"].playing = self.current["tick_max"] > 0

    def close(self):
        if hasattr(self, "controls"):
            self.controls["play"].playing = False
        if getattr(self, "_link", None) is not None:
            self._link.unlink()
            self._link = None
        super().close()


def build_sm_trial_replay(artifact, **kwargs):
    """Build a saved-trial replay; no fitting or raw-data exports are run."""
    return SMTrialReplay(artifact, **kwargs)
