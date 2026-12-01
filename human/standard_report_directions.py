"""Describe which moving target was currently left or up at each choice."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.io import loadmat


def _geometry(input_file):
    """Read immutable canonical target pairs in display pixels."""
    data = loadmat(input_file, variable_names=["trialMeta", "step", "x1", "x2"],
                   simplify_cells=True)
    ids = np.atleast_1d(data["trialMeta"]["trialIdx"])
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Directional choice requires unique frozen trial IDs")
    raw_steps = np.asarray(data["step"])
    n_trials = len(ids)
    if not raw_steps.size or raw_steps.size % n_trials:
        raise ValueError("Directional choice requires a rectangular frozen step grid")
    shape = (n_trials, raw_steps.size // n_trials)

    def restore(values, dimensions):
        values = np.asarray(values)
        squeezed_shape = tuple(size for size in dimensions if size != 1)
        if values.shape not in (dimensions, squeezed_shape):
            raise ValueError("Directional choice target positions do not match the frozen grid")
        return values.reshape(dimensions)

    step = restore(raw_steps, shape)
    x1 = restore(data["x1"], (*shape, 2))
    x2 = restore(data["x2"], (*shape, 2))
    valid = np.isfinite(x1).all(axis=2) & np.isfinite(x2).all(axis=2)
    keys = dict(trialIndex=np.repeat(ids, shape[1]), step=step.ravel())
    for dimension, label in enumerate(("Left", "Up")):
        winner = np.zeros(shape, dtype=np.int8)
        winner[valid & (x1[..., dimension] < x2[..., dimension])] = 1
        winner[valid & (x2[..., dimension] < x1[..., dimension])] = 2
        keys[label] = winner.ravel()
    geometry = pd.DataFrame(keys).dropna(subset=["step"])
    if geometry.duplicated(["trialIndex", "step"]).any():
        raise ValueError("Duplicate frozen target geometry step keys")
    return geometry


def _flag(values):
    return values.astype(str).str.lower().isin(["true", "1", "1.0"])


def _add_counts(trials, rows, family, direction, chosen, weights):
    """Map weighted counts to the original trial order and keep undefined fractions."""
    ordered_target = rows[direction]
    eligible = ordered_target.ne(0) & chosen.isin([1, 2])
    direction_weight = np.where(eligible & chosen.eq(ordered_target), weights, 0)
    counts = (pd.DataFrame(dict(trialIndex=rows.trialIndex,
                                eligible=np.where(eligible, weights, 0),
                                chosen=direction_weight))
              .groupby("trialIndex", sort=False)[["eligible", "chosen"]].sum())
    total = trials.trialIndex.map(counts.eligible).fillna(0).astype(int)
    count = trials.trialIndex.map(counts.chosen).fillna(0).astype(int)
    key = f"n{family.capitalize()}{direction}"
    trials[f"{key}Eligible"] = total
    trials[key] = count
    trials[f"{family}{direction}Fraction"] = count / total.where(total.ne(0))


def add_directional_choice(trials, steps, events, input_file):
    """Return trial counts and fractions for tracking, entries, and first entries.

    All three outcomes use current positions. Canonical target identity is
    fixed across crossings. Tied axes leave only that direction undefined.
    """
    geometry = _geometry(input_file)
    classified_steps = steps.merge(geometry, on=["trialIndex", "step"], how="left",
                                   validate="one_to_one")
    classified_events = events.merge(geometry.rename(columns={"step": "stopStep"}),
                                     on=["trialIndex", "stopStep"], how="left",
                                     validate="many_to_one")
    if (classified_steps[["Left", "Up"]].isna().any().any()
            or classified_events[["Left", "Up"]].isna().any().any()):
        raise ValueError("Behavior step or landing does not match frozen target geometry")

    tracking = classified_steps.loc[
        _flag(classified_steps.scoreMask) & ~_flag(classified_steps.tiedMAP)
        & classified_steps.state.isin([1, 2])
    ]
    entered_1 = _flag(classified_events.enteredLeft)
    entered_2 = _flag(classified_events.enteredRight)
    single = (entered_1 ^ entered_2) & classified_events.status.isin(
        ["target_entry", "reward_tie_or_invalid"])
    classified_events["directionalTarget"] = np.where(single, np.where(entered_1, 1, 2), 0)

    # Keep an ambiguous candidate as the first event. A later clear entry
    # cannot establish which target was acquired first.
    first = (classified_events.loc[classified_events.status.ne("neither_entered")]
             .sort_values(["trialIndex", "stopTimeRelSec", "eventNo"])
             .drop_duplicates("trialIndex"))
    result = trials.copy()
    for direction in ("Left", "Up"):
        _add_counts(result, tracking, "track", direction, tracking.state,
                    tracking.nValidNativeSamples)
        _add_counts(result, classified_events, "saccade", direction,
                    classified_events.directionalTarget, 1)
        _add_counts(result, first, "first", direction, first.directionalTarget, 1)
    return result
