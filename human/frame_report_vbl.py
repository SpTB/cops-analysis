"""Count missed display refresh opportunities from saved VBL timestamps."""

import math

import numpy as np
import pandas as pd


GROUP_KEYS = ["recording", "session"]
TRIAL_KEYS = [*GROUP_KEYS, "trialIndex"]
TRIAL_COLUMNS = [
    *TRIAL_KEYS, "vblStatus", "scope", "gridReference",
    "firstGoPtbSec", "lastGoPtbSec", "gridPeriodSec", "savedGridPeriodSec",
    "nRegularIntervals", "nOnGridIntervals", "nElapsedSlots", "nOffGridIntervals",
    "nLateIntervals", "nMissedSlots", "nSkippedTargetSteps",
]
EVENT_COLUMNS = [
    *TRIAL_KEYS, "precedingFrameIndex", "followingFrameIndex", "precedingVblSec",
    "followingVblSec", "firstExtraPtbSec", "lastExtraPtbSec", "startFromGoSec",
    "intervalMs", "estimatedMissedSlots", "precedingTargetStep", "followingTargetStep",
    "ptbMissedSec",
]
SUMMARY_COLUMNS = [
    *GROUP_KEYS, "nTrials", "nUsableTrials", "nUnavailableTrials", "nTrialsAffected",
    "nOnGridIntervals", "nElapsedSlots", "nOffGridIntervals", "nLateIntervals",
    "nMissedSlots", "nSkippedTargetSteps", "nTrialsWithTargetSteps",
    "longestGapMs", "missedSlotFraction", "gridPeriodSec",
]
GRID_TOLERANCE = .2


def _scalar(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _field(mapping, key, fallback=None):
    return mapping.get(key, fallback) if isinstance(mapping, dict) else fallback


def _positive(value):
    return np.isfinite(value) and value > 0


def _numeric_array(value):
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return np.empty(0)


def _trial_eligibility(trial):
    if trial.get("runPhase") is None:
        return "Main trial metadata unavailable"
    if trial["runPhase"] != "main":
        return None
    completed = _scalar(trial.get("trialCompleted"))
    scored = _scalar(trial.get("trialScored"))
    if not np.isfinite([completed, scored]).all():
        return "Trial completion or scoring metadata unavailable"
    return "Eligible" if completed and scored else None


def scored_main_trials(ex):
    """Return completed and scored main trials with their original one-based indices."""
    return [
        (index, trial) for index, trial in enumerate(np.atleast_1d(ex.get("Trials", [])), 1)
        if isinstance(trial, dict) and _trial_eligibility(trial) == "Eligible"
    ]


def _active_vbl(trial, go_code):
    flips = _numeric_array(trial.get("flip_info"))
    if flips.ndim != 2 or not flips.shape[1] or len(flips) < 2:
        return None, None, "", "VBL timestamps unavailable or invalid"
    phase = _numeric_array(trial.get("frameSyncPhase")).ravel()
    state = _numeric_array(trial.get("frameState")).ravel()
    has_state = len(state) == len(flips) and np.isfinite(go_code) and np.isfinite(state).any()
    has_phase = len(phase) == len(flips) and np.any(phase > 0)
    if has_state:
        active = state == go_code
        if has_phase:
            active &= phase > 0
        scope = "Active GO" if has_phase else "Logged GO"
    elif has_phase:
        active = phase > 0
        scope = "Active sync phase"
    else:
        return None, None, "", "GO phase metadata unavailable"
    active &= np.isfinite(flips[:, 0])
    if not (active[1:] & active[:-1]).any():
        return None, None, scope, "Fewer than two consecutive GO flip timestamps"
    return flips, active, scope, "Ready"


def _grid_period(saved_period, parsed_trials):
    ordinary_intervals = []
    for flips, active, _, status in parsed_trials.values():
        if status != "Ready":
            continue
        intervals = np.diff(flips[:, 0])
        active_pair = active[1:] & active[:-1]
        near_expected = np.abs(intervals - saved_period) <= GRID_TOLERANCE * saved_period
        ordinary_intervals.append(intervals[active_pair & near_expected])
    if ordinary_intervals:
        ordinary = np.concatenate(ordinary_intervals)
        if len(ordinary):
            return float(np.median(ordinary))
    return math.nan


def extract_vbl(recording, ex, *, session=None):
    """Return trial and event tables for one recording's completed scored main trials.

    For each recording, the display period is the median active flip interval
    near the saved refresh interval. Older files may supply setup.refreshRate
    in place of the saved interval, or logged GO without binary sync phases.
    Data without a reliable active window or cadence receive a trial status
    explaining why counts are unavailable. No diode trace or paired clock
    reference enters this analysis.
    """
    if session is None:
        session = recording
    trials = []
    for index, trial in enumerate(np.atleast_1d(ex.get("Trials", [])), 1):
        if not isinstance(trial, dict):
            continue
        eligibility = _trial_eligibility(trial)
        if eligibility is not None:
            trials.append((index, trial, eligibility))

    go_code = _scalar(_field(ex.get("states"), "GO"))
    saved_periods = [
        _scalar(_field(trial.get("sync"), "refreshIntervalSec"))
        for _, trial, eligibility in trials if eligibility == "Eligible"
    ]
    saved_periods = [period for period in saved_periods if _positive(period)]
    if saved_periods:
        saved = float(np.median(saved_periods))
        grid_reference = "Saved sync interval"
    else:
        rate = _scalar(_field(ex.get("setup"), "refreshRate"))
        saved = 1 / rate if _positive(rate) else math.nan
        grid_reference = "Saved setup refresh rate" if _positive(rate) else "Unavailable"

    parsed = {
        index: _active_vbl(trial, go_code)
        for index, trial, eligibility in trials if eligibility == "Eligible"
    }
    period = _grid_period(saved, parsed) if _positive(saved) else math.nan

    trial_rows, events = [], []
    for index, trial, eligibility in trials:
        key = dict(recording=recording, session=session, trialIndex=index)
        row = dict(key, gridPeriodSec=period, savedGridPeriodSec=saved, gridReference=grid_reference)
        trial_rows.append(row)
        if eligibility != "Eligible":
            row["vblStatus"] = eligibility
            continue
        flips, active, scope, status = parsed[index]
        row["scope"] = scope
        if status != "Ready":
            row["vblStatus"] = status
            continue
        times = flips[active, 0]
        row.update(firstGoPtbSec=times[0], lastGoPtbSec=times[-1])
        if not _positive(period):
            row["vblStatus"] = (
                "No regular refresh cluster near the saved interval" if _positive(saved)
                else "Refresh reference unavailable"
            )
            continue

        intervals = np.diff(flips[:, 0])
        adjacent = active[:-1] & active[1:]
        cycles = intervals / period
        nearest = np.rint(np.where(adjacent, cycles, 0))
        on_grid = adjacent & (nearest >= 1) & (np.abs(cycles - nearest) <= GRID_TOLERANCE)
        late = np.flatnonzero(on_grid & (nearest > 1))
        n_intervals = int(on_grid.sum())
        n_off_grid = int((adjacent & ~on_grid).sum())
        if n_intervals == 0:
            row.update(vblStatus="No on-grid GO intervals", nOffGridIntervals=n_off_grid)
            continue

        steps = _numeric_array(trial.get("frameStep")).ravel()
        if len(steps) != len(flips):
            steps = np.full(len(flips), np.nan)
        step_increments = np.diff(steps)[adjacent]
        available_steps = step_increments[np.isfinite(step_increments)]
        skipped = int(np.maximum(0, available_steps - 1).sum()) if len(available_steps) else math.nan
        row.update({
            "vblStatus": "OK", "nRegularIntervals": n_intervals, "nOnGridIntervals": n_intervals,
            "nElapsedSlots": int(nearest[on_grid].sum()), "nOffGridIntervals": n_off_grid,
            "nLateIntervals": len(late), "nMissedSlots": int((nearest[late] - 1).sum()),
            "nSkippedTargetSteps": skipped,
        })
        for left in late:
            right = left + 1
            preceding, following = flips[left, 0], flips[right, 0]
            extra = int(nearest[left] - 1)
            events.append(dict(
                key, precedingFrameIndex=int(left + 1), followingFrameIndex=int(right + 1),
                precedingVblSec=preceding, followingVblSec=following,
                firstExtraPtbSec=preceding + period, lastExtraPtbSec=preceding + extra * period,
                startFromGoSec=preceding - times[0], intervalMs=1000 * intervals[left],
                estimatedMissedSlots=extra, precedingTargetStep=steps[left],
                followingTargetStep=steps[right],
                ptbMissedSec=flips[right, 3] if flips.shape[1] > 3 else math.nan,
            ))
    return pd.DataFrame(trial_rows, columns=TRIAL_COLUMNS), pd.DataFrame(events, columns=EVENT_COLUMNS)


def summarize_vbl_trials(vbl_trials, vbl_events):
    """Summarize the measured period, available trials, and missed slots per session."""
    longest_gap = (
        vbl_events.groupby(GROUP_KEYS, sort=False)["intervalMs"].max().to_dict()
    )
    rows = []
    for (recording, session), trials in vbl_trials.groupby(GROUP_KEYS, sort=False):
        usable = trials.loc[trials.vblStatus.eq("OK")]
        target_skips = usable.nSkippedTargetSteps.dropna()
        slots = int(usable.nElapsedSlots.sum())
        missed = int(usable.nMissedSlots.sum())
        n_events = int(usable.nLateIntervals.sum())
        rows.append(dict(
            recording=recording, session=session, nTrials=len(trials), nUsableTrials=len(usable),
            nUnavailableTrials=len(trials) - len(usable),
            nTrialsAffected=int(usable.nMissedSlots.gt(0).sum()),
            nOnGridIntervals=int(usable.nOnGridIntervals.sum()), nElapsedSlots=slots,
            nOffGridIntervals=int(trials.nOffGridIntervals.sum()), nLateIntervals=n_events,
            nMissedSlots=missed, nTrialsWithTargetSteps=len(target_skips),
            nSkippedTargetSteps=int(target_skips.sum()) if len(target_skips) else math.nan,
            longestGapMs=longest_gap.get((recording, session), math.nan),
            missedSlotFraction=missed / slots if slots else math.nan,
            gridPeriodSec=float(usable.gridPeriodSec.median()) if len(usable) else math.nan,
        ))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
