"""Shared CoPs eye timing, calibration, validity, and saccade detection.

This module is the Python counterpart of the timing/calibration conventions used
by the MATLAB eye-processing code.  Notebook modules should call these helpers
instead of implementing their own detector on the 30-Hz modeling grid.
"""

from __future__ import annotations

import numpy as np


def as_trials(value):
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return list(value.reshape(-1))
    return [value]


def pixels_per_degree(ex):
    setup = ex["setup"]
    rect = np.asarray(setup["screenRect"], float).reshape(-1)
    width_px = rect[2] - rect[0]
    width_deg = np.degrees(2 * np.arctan2(
        float(setup["monitorWidth"]) / 2,
        float(setup["viewingDistance"]),
    ))
    return float(width_px / width_deg)


def calibrated_gaze_px(ex, trial, n=None):
    """Reconstruct binocular gaze in screen pixels from raw Eye.v channels."""
    values = np.asarray(trial["Eye"]["v"], float)
    if n is None:
        n = int(trial["Eye"].get("n", values.shape[1]))
    n = min(int(n), values.shape[1])
    values = values[:, :n].copy()
    cal = ex["eyeCal"]
    center = np.asarray(ex["fix"]["PCtr"], float).reshape(-1)
    sign = float(ex.get("setup", {}).get("horEyeSign", 1.0))
    delta = cal.get("Delta", {})

    def offset(name):
        value = delta.get(name, 0.0) if isinstance(delta, dict) else 0.0
        return float(np.asarray(value).reshape(-1)[0]) if np.size(value) else 0.0

    xr = (sign * values[0] - float(cal["RX0"]) - offset("RX0")) * float(cal["RXGain"]) + center[0]
    yr = (values[1] - float(cal["RY0"]) - offset("RY0")) * float(cal["RYGain"]) + center[1]
    if values.shape[0] >= 6 and np.size(cal.get("LXPos", [])):
        xl = (sign * values[3] - float(cal["LX0"]) - offset("LX0")) * float(cal["LXGain"]) + center[0]
        yl = (values[4] - float(cal["LY0"]) - offset("LY0")) * float(cal["LYGain"]) + center[1]
        with np.errstate(invalid="ignore"):
            x = np.nanmean(np.vstack([xr, xl]), axis=0)
            y = np.nanmean(np.vstack([yr, yl]), axis=0)
    else:
        x, y = xr, yr
    return x, y


def aligned_eye_time(ex, trial, n=None):
    """Return native eye timestamps aligned to trial time using photodiode ADC 6."""
    values = np.asarray(trial["Eye"]["v"], float)
    if n is None:
        n = int(trial["Eye"].get("n", values.shape[1]))
    n = min(int(n), values.shape[1])
    eye_t = np.asarray(trial["Eye"].get("t", []), float).reshape(-1)
    if len(eye_t) < n or np.sum(np.isfinite(eye_t[:n])) <= 1:
        return np.arange(n, dtype=float) / 500.0
    time = eye_t[:n].copy()
    end_dp_value = trial.get("TrialEndDatapixx", np.nan)
    end_dp = float(np.asarray(end_dp_value).reshape(-1)[0]) if np.size(end_dp_value) else np.nan
    duration = float(trial.get("TrialEnd", np.nan)) - float(trial.get("TrialStart", np.nan))
    legacy = time - end_dp + duration if np.isfinite(end_dp) and np.isfinite(duration) else time - time[np.flatnonzero(np.isfinite(time))[0]]

    channels = np.asarray(trial.get(
        "adcChannels", ex.get("setup", {}).get("adc", {}).get("Channels", [])
    )).reshape(-1)
    channel_rows = np.flatnonzero(channels == 6)
    stim_matlab = float(trial.get("times", {}).get("stimOn", np.nan)) - float(trial.get("TrialStart", np.nan))
    stim_rel = stim_matlab
    pulse = np.asarray(trial.get("frameSyncPulse", [])).reshape(-1)
    flip = np.asarray(trial.get("flip_info", []), float)
    if len(pulse) and flip.ndim == 2:
        hits = np.flatnonzero(pulse.astype(bool))
        if len(hits):
            stim_rel = float(flip[hits[0], 0]) - float(trial["TrialStart"])
    if len(channel_rows) and channel_rows[0] < values.shape[0]:
        signal = values[channel_rows[0], :n]
        edges = np.flatnonzero(np.diff((signal >= 0.3).astype(int)) == 1) + 1
        edges = edges[np.isfinite(time[edges])]
        plausible = edges[np.abs(legacy[edges] - stim_rel) <= 0.5]
        if len(plausible):
            reference = stim_matlab if np.isfinite(stim_matlab) else stim_rel
            edge = plausible[np.argmin(np.abs(legacy[plausible] - reference))]
            return time - time[edge] + stim_rel
    time = legacy
    bad = ~np.isfinite(time)
    if np.any(bad):
        finite = np.flatnonzero(~bad)
        dt = np.nanmedian(np.diff(time[finite])) if len(finite) > 1 else 1 / 500
        time[bad] = np.arange(n)[bad] * dt + time[finite[0]]
    return time


def screen_mask(ex, x_px, y_px, padding_px=0.0):
    rect = np.asarray(ex["setup"]["screenRect"], float).reshape(-1)
    padding = float(padding_px)
    return (
        np.isfinite(x_px) & np.isfinite(y_px)
        & (x_px >= rect[0] + padding) & (x_px <= rect[2] - padding)
        & (y_px >= rect[1] + padding) & (y_px <= rect[3] - padding)
    )


def _detect_saccades_legacy(time, x, y, *, position_scale=1.0,
                    speed_threshold=30.0, min_amplitude=1.0,
                    min_duration=0.008, max_duration=5.0,
                    smooth_samples=5, valid=None):
    """Detect CoPs saccades and return native sample indices and diagnostics.

    ``position_scale`` converts x/y units to the units used by the amplitude and
    speed thresholds (use pixels-per-degree for pixel input, 1 for degree input).
    """
    time = np.asarray(time, float).reshape(-1)
    x = np.asarray(x, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    n = min(len(time), len(x), len(y))
    time, x, y = time[:n], x[:n], y[:n]
    if n < 2:
        return _empty_detection(n)
    dt = np.nanmedian(np.diff(time))
    if not np.isfinite(dt) or dt <= 0:
        return _empty_detection(n)

    def moving_mean(value):
        good = np.isfinite(value)
        kernel = np.ones(max(1, int(smooth_samples)))
        numerator = np.convolve(np.where(good, value, 0), kernel, "same")
        denominator = np.convolve(good.astype(float), kernel, "same")
        return np.divide(numerator, denominator, out=np.full(n, np.nan), where=denominator > 0)

    xs, ys = moving_mean(x), moving_mean(y)
    speed = np.r_[0.0, np.hypot(np.diff(xs), np.diff(ys)) / dt / float(position_scale)]
    usable = np.isfinite(speed) & np.isfinite(xs) & np.isfinite(ys)
    if valid is not None:
        usable &= np.asarray(valid, bool)[:n]
    active = usable & (speed >= float(speed_threshold))
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    stops = np.flatnonzero(active & ~np.r_[active[1:], False])
    min_samples = max(1, round(float(min_duration) / dt))
    max_samples = max(min_samples, round(float(max_duration) / dt))
    kept_start, kept_stop, amplitude = [], [], []
    for start, stop in zip(starts, stops):
        length = stop - start + 1
        amp = np.hypot(xs[stop] - xs[start], ys[stop] - ys[start]) / float(position_scale)
        if min_samples <= length <= max_samples and np.isfinite(amp) and amp >= float(min_amplitude):
            kept_start.append(start); kept_stop.append(stop); amplitude.append(amp)
    starts = np.asarray(kept_start, int)
    stops = np.asarray(kept_stop, int)
    return {
        "start_indices": starts,
        "stop_indices": stops,
        "onset_times": time[starts],
        "offset_times": time[stops],
        "amplitudes": np.asarray(amplitude, float),
        "speed": speed,
        "smoothed_x": xs,
        "smoothed_y": ys,
        "sample_interval": float(dt),
    }


def _detector_name(detector):
    from cops_saccades import canonical_detector
    return canonical_detector(detector)


def saccade_detector_config(detector="remodnav", *, remodnav_settings=None,
                            legacy_settings=None):
    """Return the shared JSON-safe configuration used in result/cache keys."""
    from cops_saccades import detector_config
    return detector_config(_detector_name(detector),
                           remodnav_settings=remodnav_settings,
                           legacy_settings=legacy_settings)


def saccade_detector_signature(detector="remodnav", *, remodnav_settings=None,
                               legacy_settings=None):
    """Fingerprint resolved detector, package version and adapter policies."""
    from cops_saccades import detector_signature
    return detector_signature(_detector_name(detector),
                              remodnav_settings=remodnav_settings,
                              legacy_settings=legacy_settings)


def detect_saccades(time, x, y, *, position_scale=1.0,
                    speed_threshold=30.0, min_amplitude=1.0,
                    min_duration=0.008, max_duration=5.0,
                    smooth_samples=5, valid=None, detector="remodnav",
                    remodnav_settings=None, legacy_settings=None):
    """Detect native-rate events with the shared REMoDNaV default.

    ``position_scale`` divides input coordinates into degrees (pixels/degree
    for pixel input, 1 for degree input). REMoDNaV's filtered trace is returned
    in original input units for diagnostics; event endpoints remain native.
    Speed/amplitude/duration/smooth_samples arguments belong ONLY to the
    optional ``detector='legacy'`` backend, not extra REMoDNaV cutoffs.

    Compatibility: ``start_indices`` denotes the first velocity interval's
    endpoint, so existing consumers using ``pre = first - 1`` retain the actual
    onset coordinate. ``onset_indices`` explicitly contains actual onsets.
    ``stop_indices`` is the final included native sample. ``onset_times`` is
    always the actual REMoDNaV onset, not time[start_indices].
    """
    name = _detector_name(detector)
    resolved_legacy = dict(speed_threshold=speed_threshold,
        min_amplitude=min_amplitude, min_duration=min_duration,
        max_duration=max_duration, smooth_samples=smooth_samples)
    legacy_settings = dict(legacy_settings or {})
    unsupported = set(legacy_settings).difference(resolved_legacy)
    if unsupported:
        raise ValueError("Unsupported cops_eye legacy settings: " + ", ".join(sorted(unsupported)))
    resolved_legacy.update(legacy_settings)
    config = saccade_detector_config(name, remodnav_settings=remodnav_settings,
                                     legacy_settings=resolved_legacy)
    signature = saccade_detector_signature(name,
        remodnav_settings=remodnav_settings, legacy_settings=resolved_legacy)
    if name == "legacy":
        result = _detect_saccades_legacy(time, x, y,
            position_scale=position_scale, valid=valid, **resolved_legacy)
    else:
        from cops_saccades import detect_remodnav
        time = np.asarray(time, float).reshape(-1)
        x, y = np.asarray(x, float).reshape(-1), np.asarray(y, float).reshape(-1)
        if len(time) != len(x) or len(time) != len(y):
            raise ValueError("Native time/x/y lengths must agree")
        scale = float(position_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("position_scale must be finite and positive")
        raw = detect_remodnav(time, np.column_stack([x,y])/scale,
                              valid=valid, settings=remodnav_settings)
        events = raw["events"]
        onset = events.onset_index.to_numpy(int)
        end = events.end_index.to_numpy(int)
        processed = np.asarray(raw["processed_gaze"], float)*scale
        result = dict(start_indices=onset+1, stop_indices=end,
            onset_indices=onset, onset_times=events.onset.to_numpy(float),
            offset_times=events.end.to_numpy(float),
            amplitudes=events.amplitude.to_numpy(float),
            speed=raw["speed"], smoothed_x=processed[:,0],
            smoothed_y=processed[:,1], sample_interval=raw["sample_interval"],
            valid_mask=raw["valid_mask"], event_table=events,
            index_policy="start_indices=actual_onset+1; stop_indices=last included native sample; use onset_indices for actual onsets")
    result.update(detector=name, detector_config=config,
                  detector_signature=signature)
    return result


def _empty_detection(n):
    return {
        "start_indices": np.empty(0, int), "stop_indices": np.empty(0, int),
        "onset_times": np.empty(0), "offset_times": np.empty(0),
        "amplitudes": np.empty(0), "speed": np.full(n, np.nan),
        "smoothed_x": np.full(n, np.nan), "smoothed_y": np.full(n, np.nan),
        "sample_interval": np.nan,
    }


def native_trial_eye(ex, trial, *, screen_only=True):
    """Convenience bundle used by analyses that need native eye sampling."""
    values = np.asarray(trial["Eye"]["v"], float)
    n = min(int(trial["Eye"].get("n", values.shape[1])), values.shape[1])
    x, y = calibrated_gaze_px(ex, trial, n)
    time = aligned_eye_time(ex, trial, n)
    valid = np.isfinite(time) & np.isfinite(x) & np.isfinite(y)
    if screen_only:
        valid &= screen_mask(ex, x, y)
    return {"time": time, "x_px": x, "y_px": y, "valid": valid,
            "pixels_per_degree": pixels_per_degree(ex)}
