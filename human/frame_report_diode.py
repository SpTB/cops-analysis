"""Recover extended sync-code holds from native ADC voltage and the planned code."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numba import njit
from scipy.optimize import minimize_scalar


def recover_grid(time, voltage, nominal_rate):
    """Fit the optical pulse carrier and put one analysis window around each pulse."""
    # A narrow search around the configured mode prevents picking an alias.
    def energy(rate):
        return -abs(np.sum(voltage * np.exp(2j * np.pi * rate * time)))**2

    frequencies = np.arange(nominal_rate - .15, nominal_rate + .151, .01)
    best = frequencies[np.argmin([energy(f) for f in frequencies])]
    rate = minimize_scalar(energy, bounds=(best - .01, best + .01), method="bounded",
                           options={"xatol": 1e-7}).x
    # The initial dark lead-in has the same pulse phase as the payload, and
    # estimating phase there prevents the sequence contents shifting the grid.
    baseline = time < .8
    dark_phase = np.angle(np.sum(voltage[baseline] * np.exp(2j * np.pi * rate * time[baseline]))) / (2*np.pi)
    origin = (dark_phase - .64) % 1
    bin_position = time * rate - origin + 1
    slot = np.floor(bin_position).astype(int)
    phase = bin_position % 1
    grid = (np.arange(slot[-1] + 1) - 1 + origin) / rate
    return rate, slot, phase, grid


def calibrate(slot, phase, grid, voltage, preamble, gap, tail_zeros):
    """Find a candidate GO marker and learn black/white waveforms on the ADC grid."""
    n_slots = len(grid)
    samples = np.bincount(slot, minlength=n_slots)
    # Positive peaks localize the white marker coarsely. The pulse shape will
    # then resolve the white transitions to the independent refresh grid.
    peaks = np.bincount(slot, weights=(voltage > .68), minlength=n_slots)
    total = np.r_[0, np.cumsum(peaks)]
    # Reserve space for the longest possible candidate and its following
    # black comparison window before scoring starts.
    candidates = np.arange(30, min(n_slots - max(2 * preamble + gap, preamble + tail_zeros + 15), 450))
    if not candidates.size:
        return None
    scores = ((total[candidates+preamble] - total[candidates])
              - .8*(total[candidates+preamble+gap] - total[candidates+preamble])
              - .8*(total[candidates] - total[candidates-gap]))
    center = candidates[np.argmax(scores)]
    if scores.max() < 3:
        return None

    # Estimate pulse shapes from optically identified marker and dark lead-in.
    nbins = 25
    phase_bin = np.floor(phase * nbins).astype(int)
    cost = np.zeros((n_slots, 2))
    waveforms = np.zeros((2, nbins))
    dark = (grid[slot] > .05) & (slot < center - 12)
    margin = min(3, max(1, (preamble - 2) // 3))
    white = (slot >= center + margin) & (slot < center + preamble - margin)
    for bit, training in enumerate((dark, white)):
        # The sample phases recur at approximately 25 distinct positions.
        # Interpolation across any unvisited positions lets other cycles enter.
        medians = np.full(nbins, np.nan)
        for k in range(nbins):
            group = voltage[training & (phase_bin == k)]
            if len(group):
                medians[k] = np.median(group)
        measured = np.isfinite(medians)
        if measured.sum() < .65 * nbins:
            return None
        known = np.flatnonzero(measured)
        medians[~measured] = np.interp(np.flatnonzero(~measured), known, medians[measured], period=nbins)
        waveforms[bit] = medians
        loss = np.abs(voltage - medians[phase_bin])
        cost[:, bit] = np.bincount(slot, weights=loss, minlength=n_slots) / np.maximum(samples, 1)
    # Pre-/post-marker contrast chooses the first white slot, not the first
    # large sample. Accommodate a few held refreshes during the preamble.
    matches = []
    for start in range(center - 7, center + 8):
        for length in range(preamble, preamble + 9):
            score = (cost[start-9:start, 0].sum() + cost[start:start+length, 1].sum()
                     + cost[start+length:start+length+tail_zeros, 0].sum())
            score -= cost[start-9:start+length+tail_zeros].min(1).sum()
            matches.append((score + .012 * (length - preamble), start, length))
    _, marker, length = min(matches)
    confident_black = (cost[marker-9:marker].argmin(1) == 0).mean()
    confident_white = (cost[marker:marker+length].argmin(1) == 1).mean()
    if confident_black < .8 or confident_white < .8:
        return None
    return marker, length, cost, waveforms


@njit
def _align(cost, code, band=55, hold_penalty=.055, skip_penalty=.10):
    """Banded Viterbi path. Transitions consume one, zero, or extra expected bits."""
    n = len(cost)
    width = 2 * band + 1
    pred = np.full((n, width), -1, np.int8)
    prev = np.full(width, np.inf)
    prev[band] = cost[0, code[0]]
    for i in range(1, n):
        cur = np.full(width, np.inf)
        for k in range(width):
            j = i + k - band
            if j < 0 or j >= len(code):
                continue
            best = prev[k]
            step = 1
            if k+1 < width and prev[k+1] + hold_penalty < best:
                best = prev[k+1] + hold_penalty
                step = 0
            for skip in range(1, 7):
                if k >= skip and prev[k-skip] + skip * skip_penalty < best:
                    best = prev[k-skip] + skip * skip_penalty
                    step = 1 + skip
            cur[k] = best + cost[i, code[j]]
            pred[i, k] = step
        prev = cur
    k = np.argmin(prev)
    codes = np.zeros(n, np.int64)
    for i in range(n - 1, -1, -1):
        codes[i] = i + k - band
        k += 1 - pred[i, k]
    return codes


def _native_channel(analog, channel_ids, expected_channel):
    channels = np.atleast_1d(channel_ids).ravel()
    found = np.flatnonzero(channels == expected_channel)
    if len(found) != 1:
        raise ValueError("Photodiode ADC channel missing or duplicated")
    count = int(analog["n"])
    if count <= 0:
        raise ValueError("No samples in the photodiode trace")
    adc_time = np.asarray(analog["t"], dtype=float).ravel()[:count]
    voltage = np.asarray(analog["v"], dtype=float)
    if voltage.ndim == 2 and voltage.shape[0] == len(channels):
        voltage = voltage[found[0]]
    elif voltage.ndim != 1 or len(channels) != 1:
        raise ValueError("ADC voltage dimensions do not match the saved channels")
    voltage = voltage[:count]
    if len(adc_time) != count or len(voltage) != count:
        raise ValueError("ADC trace shorter than its recorded sample count")
    return adc_time, voltage


def _binary_protocol(sync):
    if not isinstance(sync, Mapping) or sync.get("mode") != "binary":
        raise ValueError("No saved binary photodiode protocol")
    if sync.get("framesPerBit") != 1:
        raise ValueError("The decoder requires one patch bit per refresh")
    try:
        rate_hint = float(sync["bitRateHz"])
        preamble = int(sync["preambleFrames"])
        gap = int(sync["gapFrames"])
        channel = int(sync["physicalChannel"])
        code = np.asarray(sync["sequence"], dtype=float).ravel()
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Incomplete saved binary photodiode protocol") from exc
    if not np.isfinite(rate_hint) or not 30 <= rate_hint <= 200 or preamble < 5 or gap < 1 or channel < 0:
        raise ValueError("Unsupported binary photodiode rate or marker settings")
    if len(code) < 50 or not np.isin(code, [0, 1]).all() or code.min() == code.max():
        raise ValueError("No usable saved binary photodiode sequence")
    return rate_hint, preamble, gap, channel, code.astype(np.int8)


def _refine_costs(volts, phase, slot, start, fit, n_slots, training_slots=None):
    """Fit stable pulse shapes using the optical alignment as provisional labels."""
    bins = 100
    phase_bin = np.floor(phase * bins).astype(int)
    inside = (slot >= start) & (slot < start + len(fit))
    index = np.clip(slot - start, 0, len(fit) - 1)
    if training_slots is not None:
        inside &= training_slots[index]
    bit_at_sample = fit[index]
    sample_count = np.maximum(1, np.bincount(slot, minlength=n_slots))
    templates = np.zeros((2, bins))
    costs = np.zeros((n_slots, 2))
    for bit in (0, 1):
        training = inside & (bit_at_sample == bit)
        for k in range(bins):
            group = volts[training & (phase_bin == k)]
            templates[bit, k] = np.median(group) if len(group) >= 3 else np.nan
        good = np.flatnonzero(np.isfinite(templates[bit]))
        if not len(good):
            return None
        templates[bit] = np.interp(np.arange(bins), good, templates[bit, good], period=bins)
        costs[:, bit] = np.bincount(
            slot, weights=np.abs(volts - templates[bit, phase_bin]), minlength=n_slots
        ) / sample_count
    return costs, templates


def decode_trial(analog, channels, sync, subject, trial_index):
    """Return optical metrics, inferred holds, and a plot-ready native trace.

    A caller can discard the demo after selecting an example. The event
    window gives the earliest and latest plausible first extra slot, and the
    raw run endpoint is exclusive. Missing traces have no demo or events.
    """
    trial = dict(recording=subject, trialIndex=trial_index, reliable=False, reason="")
    try:
        rate_hint, preamble, gap, channel, code = _binary_protocol(sync)
    except ValueError as exc:
        trial["reason"] = str(exc)
        return trial, [], None
    if not isinstance(analog, Mapping) or not all(key in analog for key in ("n", "t", "v")):
        trial["reason"] = "No saved photodiode ADC trace"
        return trial, [], None
    try:
        adc_time, volts = _native_channel(analog, channels, channel)
    except (TypeError, ValueError, OverflowError) as exc:
        trial["reason"] = f"Invalid photodiode ADC trace: {exc}"
        return trial, [], None
    if len(adc_time) != len(volts) or len(adc_time) < 500 or not np.isfinite(volts).all() or not np.isfinite(adc_time).all():
        trial["reason"] = "Incomplete ADC trace"
        return trial, [], None
    dt = np.diff(adc_time)
    sample_period = np.median(dt)
    if not .0017 <= sample_period <= .0023 or np.max(np.abs(dt - sample_period)) > .25 * sample_period:
        trial["reason"] = "ADC sample gap or unexpected sampling rate"
        return trial, [], None
    trial["sampleHz"] = 1 / sample_period
    time = adc_time - adc_time[0]
    # The task asks for nominal 120 Hz, but trial metadata estimates can be
    # slightly biased. The ADC determines the realized optical frequency.
    nominal = round(rate_hint / 5) * 5
    rate, slot, phase, relative_grid = recover_grid(time, volts, nominal)
    trial["refreshHz"] = rate
    trial["gridPeriodSec"] = 1 / rate
    grid = relative_grid + adc_time[0]
    leading_zeros = np.flatnonzero(code)[0]
    tail_zeros = gap + min(12, leading_zeros)
    result = calibrate(slot, phase, relative_grid, volts, preamble, gap, tail_zeros)
    if result is None:
        trial["reason"] = "No reliable optical GO marker"
        return trial, [], None
    marker, marker_length, costs, templates = result
    trial["opticalGoAdcSec"] = grid[marker]
    trial["markerFrameCount"] = marker_length
    # Keep leading payload zeros and the black gap together so any surplus
    # black slots near the marker remain localized as a run.
    code_with_gap = np.r_[np.zeros(gap, np.int8), code]
    start = marker + marker_length
    # The last confidently white sample marks the optical activation tail.
    # The terminal white run may have been truncated, so it is right censored.
    white = np.unique(slot[(volts > .68) & (slot > start + 30)])
    if len(white) < 300 or white[-1] > len(grid) - 5:
        trial["reason"] = "Optical payload or black terminal tail not observed"
        return trial, [], None
    end = white[-1] + 1
    c = costs[start:end]
    if len(c) > len(code_with_gap) + 55:
        trial["reason"] = "ADC payload extends beyond the saved code"
        return trial, [], None
    path = _align(c, code_with_gap)
    fit = code_with_gap[path]
    for _ in range(2):
        refined = _refine_costs(volts, phase, slot, start, fit, len(grid))
        if refined is None:
            trial["reason"] = "Insufficient samples for both optical pulse shapes"
            return trial, [], None
        costs, templates = refined
        c = costs[start:end]
        path = _align(c, code_with_gap)
        fit = code_with_gap[path]
    observed = c.argmin(1)
    confident = np.abs(c[:, 1] - c[:, 0]) > .020
    confident_fraction = confident.mean()
    code_agreement = np.mean((fit == observed)[confident]) if confident.any() else np.nan
    skip_count = np.maximum(0, np.diff(path) - 1).sum()
    trial.update(codeAgreement=code_agreement, nExpectedCodeSkips=skip_count,
                 confidentSlotFraction=confident_fraction)
    if confident_fraction < .72 or code_agreement < .98 or skip_count > 25:
        trial["reason"] = "ADC pulse and known code do not align reliably"
        return trial, [], None
    run_starts = np.r_[0, np.flatnonzero(np.diff(fit)) + 1, len(fit)]
    last = start + run_starts[-2]
    trial.update(coverageStartAdcSec=grid[start], coverageEndAdcSec=grid[last],
                 reliable=True, reason="OK")

    records = []
    for first, stop in zip(run_starts[:-2], run_starts[1:-1]):
        value = int(fit[first])
        indices = path[first:stop]
        increments = np.diff(indices)
        extra = int((increments == 0).sum())
        if not extra or np.any(increments > 1) or np.any(confident[first:stop] & (observed[first:stop] != value)):
            continue
        # Repeats inside a run of identical bits have no detectable edge.
        # First possible extra follows the first bit, last possible first extra
        # leaves enough room for the other excess refreshes.
        lo, hi = start + first + 1, start + stop - extra
        records.append(dict(recording=subject, trialIndex=trial_index,
                            firstExtraAdcSec=grid[lo], lastExtraAdcSec=grid[hi],
                            estimatedMissedSlots=extra,
                            opticalRunStartAdcSec=grid[start+first], opticalRunEndAdcSec=grid[start+stop],
                            bit=value, expectedRunSlots=stop-first-extra, observedRunSlots=stop-first))
    if marker_length > preamble:
        extra = marker_length - preamble
        records.insert(0, dict(recording=subject, trialIndex=trial_index,
                               firstExtraAdcSec=grid[marker+1], lastExtraAdcSec=grid[start-extra],
                               estimatedMissedSlots=extra,
                               opticalRunStartAdcSec=grid[marker], opticalRunEndAdcSec=grid[start],
                               bit=1, expectedRunSlots=preamble, observedRunSlots=marker_length))
    trial["coverageStartAdcSec"] = grid[marker]
    trial.update(nHolds=len(records), nExtraSlots=sum(row["estimatedMissedSlots"] for row in records))
    demo = dict(recording=subject, trialIndex=trial_index, adcTimeSec=adc_time, voltage=volts,
                gridAdcSec=grid, costs=costs, markerIndex=marker, markerLength=marker_length,
                pathStartIndex=start, expectedCode=code_with_gap, fittedCodeIndex=path,
                fit=fit, observed=observed, template=templates)
    return trial, records, demo


def decode_trial_record(record, subject, trial_index):
    """Accept a loaded trial mapping and read only native ADC and code fields."""
    return decode_trial(record.get("Analog"), record.get("adcChannels"),
                        record.get("sync"), subject, trial_index)
