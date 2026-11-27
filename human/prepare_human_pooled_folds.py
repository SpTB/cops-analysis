"""Freeze whole-trial folds balanced by condition and recording session.

This prepares an explicit --folds CSV for fit_human_sm3.py; it never fits a
model or inspects gaze, masks, posteriors, objectives, or recording quality.
The resulting CV measures held-out trials within the included sessions, not
generalization to a new session.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def immutable(path, content):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to replace different frozen folds: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)


def _balanced_counts(n, k):
    base, remainder = divmod(int(n), k)
    for extra in combinations(range(k), remainder):
        counts = np.full(k, base, dtype=int)
        counts[list(extra)] += 1
        yield counts


def balanced_folds(mapping, n_folds=3, seed=20261124):
    """Allocate only from IDs, session labels and scientific conditions.

    Enumerate the small set of balanced allocations in each session/cell.
    Dynamic programming chooses a globally balanced combination without
    privileging a fold for every cell remainder. Seeded permutations resolve
    equivalent choices, then shuffle whole trials within each session/cell.
    """
    if isinstance(n_folds, bool) or int(n_folds) != n_folds or n_folds < 2:
        raise ValueError("n_folds must be an integer of at least two")
    n_folds = int(n_folds)
    required = ["globalTrialIndex", "sessionLabel", "originalTrialIndex", "background", "visibility"]
    if any(name not in mapping for name in required):
        raise ValueError(f"Mapping requires columns {required}")
    table = mapping[required].copy().sort_values("globalTrialIndex").reset_index(drop=True)
    for name in ("globalTrialIndex", "originalTrialIndex"):
        values = table[name].to_numpy(float)
        if np.any(~np.isfinite(values)) or np.any(values < 1) or np.any(values != np.floor(values)):
            raise ValueError(f"{name} must contain positive integer identifiers")
        table[name] = values.astype(int)
    if table.globalTrialIndex.duplicated().any() or table.duplicated(["sessionLabel", "originalTrialIndex"]).any():
        raise ValueError("Global and source session/trial keys must each be unique")
    if table.sessionLabel.isna().any() or not np.all(np.isfinite(table[["background", "visibility"]].to_numpy(float))):
        raise ValueError("Session and condition identifiers must be present")
    table["sessionLabel"] = table.sessionLabel.astype(str)
    sessions = sorted(table.sessionLabel.unique())
    conditions = sorted(set(zip(table.background, table.visibility)), key=lambda c: (c[0], -c[1]))
    rng = np.random.default_rng(seed)
    allocations = []
    for bg, vis in conditions:
        rows = (table.background == bg) & (table.visibility == vis)
        sizes = [int(np.count_nonzero(rows & (table.sessionLabel == session))) for session in sessions]
        if any(n < 2 for n in sizes):
            raise ValueError("Every session/condition needs at least two trials to retain it in every training fold")
        choices = []
        for counts in product(*[list(_balanced_counts(n, n_folds)) for n in sizes]):
            pooled = np.sum(counts, axis=0)
            if np.min(pooled) > 0 and np.ptp(pooled) <= 1:
                choices.append((np.stack(counts), pooled))
        if not choices:
            raise ValueError(f"No session-and-condition balanced allocation for {(bg, vis)}")
        allocations.append([choices[i] for i in rng.permutation(len(choices))])
    paths = {(0,) * n_folds: []}
    for choices in allocations:
        next_paths = {}
        for totals, path in paths.items():
            for index, (_, counts) in enumerate(choices):
                key = tuple(np.asarray(totals) + counts)
                next_paths.setdefault(key, path + [index])
        paths = next_paths
    best_score = min((max(key) - min(key), sum(x*x for x in key)) for key in paths)
    best = [key for key in paths if (max(key) - min(key), sum(x*x for x in key)) == best_score]
    totals = best[int(rng.integers(len(best)))]
    selected = paths[totals]
    assigned = np.zeros(len(table), dtype=int)
    cells, pooled_cells = [], []
    for (bg, vis), choices, index in zip(conditions, allocations, selected):
        session_counts, pooled = choices[index]
        for session, counts in zip(sessions, session_counts):
            rows = np.flatnonzero((table.background == bg) & (table.visibility == vis) & (table.sessionLabel == session))
            shuffled = rng.permutation(rows)
            for fold, held_out in enumerate(np.split(shuffled, np.cumsum(counts)[:-1]), 1):
                assigned[held_out] = fold
            if counts.max() - counts.min() > 1 or np.any(len(rows) - counts < 1):
                raise AssertionError("Session-condition balance or training support failed")
            cells.append(dict(sessionLabel=session, background=float(bg), visibility=float(vis), nTrials=len(rows),
                heldOutCounts=counts.tolist(), trainingCounts=(len(rows)-counts).tolist()))
        if np.ptp(pooled) > 1 or np.min(pooled) < 1:
            raise AssertionError("Pooled condition balance failed")
        pooled_cells.append(dict(background=float(bg), visibility=float(vis), nTrials=int(pooled.sum()),
            heldOutCounts=pooled.tolist(), trainingCounts=(pooled.sum()-pooled).tolist()))
    if np.any(assigned < 1) or np.any(assigned > n_folds):
        raise AssertionError("Every whole trial must be held out exactly once")
    result = pd.DataFrame(dict(trial_no=table.globalTrialIndex, backgroundNoiseLvl=table.background,
        targetVisibility=table.visibility, fold=assigned, sessionLabel=table.sessionLabel,
        originalTrialIndex=table.originalTrialIndex))
    audit = dict(schema="human-pooled-session-condition-folds-v1", seed=int(seed), nFolds=n_folds,
        nTrials=len(table), heldOutCounts=np.bincount(assigned, minlength=n_folds+1)[1:].tolist(),
        sessionConditionCells=cells, pooledConditionCells=pooled_cells,
        allocationRule="Seeded whole-trial permutation within session x (background, visibility); balanced cell counts; balanced pooled condition counts; minimize global fold count imbalance before fitting.",
        estimand="Held-out trials within included recording sessions; not held-out-session generalization.",
        noOutcomeSelection=True)
    return result, audit


def run(args):
    model = loadmat(args.input, simplify_cells=True)
    mapping = pd.read_csv(args.mapping, float_precision="round_trip", dtype={"sessionLabel": str})
    table, audit = balanced_folds(mapping, args.n_folds, args.seed)
    meta = model["trialMeta"]
    source_ids = np.atleast_1d(meta["trialIdx"]).astype(float)
    if (np.any(~np.isfinite(source_ids)) or np.any(source_ids < 1)
            or np.any(source_ids != np.floor(source_ids)) or len(np.unique(source_ids)) != len(source_ids)):
        raise ValueError("Input trial identifiers must be unique positive integers")
    ids = source_ids.astype(int)
    if set(ids) != set(table.trial_no) or len(ids) != len(table):
        raise ValueError("Mapping and input export must have identical unique trial IDs")
    lookup = table.set_index("trial_no").loc[ids]
    for field, column in (("backgroundNoiseLvl", "backgroundNoiseLvl"), ("targetVisibility", "targetVisibility")):
        if not np.array_equal(np.atleast_1d(meta[field]), lookup[column].to_numpy()):
            raise ValueError(f"Mapping condition differs from input {field}")
    table = lookup.reset_index()
    table["source_row"] = np.arange(len(ids))
    csv = table.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    audit.update(inputPath=str(args.input.resolve()), inputSha256=sha256(args.input),
        mappingPath=str(args.mapping.resolve()), mappingSha256=sha256(args.mapping),
        scriptSha256=sha256(__file__), foldsSha256=hashlib.sha256(csv).hexdigest(),
        versions=dict(numpy=np.__version__, pandas=pd.__version__))
    immutable(args.output, csv)
    immutable(args.output.with_suffix(".json"), (json.dumps(audit, indent=2, sort_keys=True)+"\n").encode())
    print(json.dumps(dict(output=str(args.output), nTrials=len(table), heldOutCounts=audit["heldOutCounts"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-folds", default=3, type=int)
    parser.add_argument("--seed", default=20261124, type=int)
    run(parser.parse_args())
