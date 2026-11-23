"""Read actual release times from existing compact caches for SM trial replay.

Only local, explicitly named derived caches are opened. Raw source paths are
metadata used for matching filenames: they are never opened or stat-ed. No
MATLAB/export/refit fallback is allowed. An absent mapping is UNKNOWN history;
an explicitly empty array means a validated trial with zero reward releases.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path, PureWindowsPath

import numpy as np


def _field(container, name, default=None):
    return container.get(name, default) if isinstance(container, dict) else getattr(container, name, default)


def _scalar(value):
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
        return float(array[0]) if array.size == 1 else np.nan
    except (TypeError, ValueError):
        return np.nan


def _source_key(value):
    return str(value).replace("\\", "/")


def _raw_source_map(day_data):
    """Original analysis-block ID -> unambiguous physical source metadata."""
    sources = {}

    def add(block, path):
        value = _scalar(block)
        if np.isfinite(value) and value == int(value) and path is not None:
            text = _source_key(path)
            if text and text.lower() != "nan":
                sources.setdefault(int(value), set()).add(text)

    table = day_data.get("physical_block_table")
    if hasattr(table, "to_dict"):
        for row in table.to_dict("records"):
            add(row.get("block"), row.get("raw_path"))
    for block in day_data.get("blocks", ()):
        ids = block.get("source_blocks", (block.get("block"),))
        paths = block.get("raw_paths", (block.get("raw_path"),))
        if len(ids) == len(paths):
            for source, path in zip(ids, paths):
                add(source, path)
        elif len(paths) == 1:
            for source in ids:
                add(source, paths[0])
    return {block: next(iter(paths)) for block, paths in sources.items() if len(paths) == 1}


@lru_cache(maxsize=8)
def _read_cache(path_text, cache_size, cache_mtime_ns):
    """Read once per immutable compact-cache identity; retain only tiny records."""
    from scipy.io import loadmat
    import rewlearn

    # Do not use rewlearn.load_ex: its v7.3 branch can launch MATLAB.
    saved = loadmat(path_text, variable_names=["ex"], squeeze_me=True,
                    struct_as_record=False)
    ex = saved.get("ex")
    raw_trials = _field(ex, "Trials")
    if raw_trials is None:
        raise ValueError("Compact cache has no ex.Trials")
    output = {}
    for number, trial in enumerate(np.atleast_1d(raw_trials), start=1):
        record = dict(events=None, reason="", clock="unknown")
        times = _field(trial, "times")
        raw = _field(times, "reward")
        start, stop = _scalar(_field(trial, "TrialStart")), _scalar(_field(trial, "TrialEnd"))
        record.update(background=_scalar(_field(trial, "background_noise_lvl")),
                      visibility=_scalar(_field(trial, "target_visibility")),
                      joint_block=_scalar(_field(trial, "jointBlockIdx")))
        try:
            record["center_px"] = np.asarray(rewlearn._trial_reward_center(ex, trial), dtype=float)
        except (TypeError, ValueError, AttributeError, IndexError):
            record["center_px"] = np.full(2, np.nan)
        if raw is None:
            record["reason"] = "reward timestamp field missing (not known zero)"
        elif not np.isfinite(start) or not np.isfinite(stop) or stop < start:
            record["reason"] = "missing/invalid trial clock"
        else:
            try:
                raw = np.asarray(raw, dtype=float).reshape(-1)
                if not np.isfinite(raw).all():
                    raise ValueError("nonfinite reward timestamps")
                _, relative, clock = rewlearn._absolute_or_relative(raw, start, stop)
                in_trial = (relative >= -1e-6) & (relative <= stop-start+1e-6)
                record.update(events=np.sort(relative[in_trial]).copy(), clock=clock,
                              excluded_outside_trial=int(np.count_nonzero(~in_trial)))
            except (TypeError, ValueError) as exc:
                record["reason"] = str(exc)
        output[number] = record
    return output


def _trial_identity_error(data, row, record):
    """Reject a cache/source-trial mismatch when comparable metadata exist."""
    for model_key, cache_key in (("background", "background"),
                                  ("visibility", "visibility"),
                                  ("joint_block", "joint_block")):
        values = data.get(model_key)
        if values is None:
            continue
        model = _scalar(np.asarray(values)[row])
        cached = record.get(cache_key, np.nan)
        if np.isfinite(model) and np.isfinite(cached) and not np.isclose(model, cached, rtol=0, atol=1e-6):
            return f"source-trial {model_key} metadata disagree"
    centers = data.get("reward_center")
    if centers is not None:
        model = np.asarray(centers, dtype=float)[row]
        cached = record.get("center_px", np.full(2, np.nan)).copy()
        conversion = data.get("conversion", {})
        if conversion.get("converted", False):
            center = np.asarray(conversion.get("center_px", [np.nan, np.nan]), dtype=float)
            cached = (cached-center)*float(conversion.get("deg_per_px", np.nan))
        if np.isfinite(model).all() and np.isfinite(cached).all() and not np.allclose(model, cached, rtol=0, atol=1e-5):
            return "source-trial reward-center metadata disagree"
    return ""


def load_replay_rewards(artifact, *, reward_cache_root=None):
    """Return ``({(viewer_block, trial_no): trial_relative_seconds}, audit)``.

    Uses only already-existing ``{animal}_{date}_{raw_stem}_reward_ex.mat``
    caches. Cache freshness against the network raw source is not checked.
    Missing/ambiguous cases remain absent and are listed in the audit rather
    than interpreted as zero rewards. No raw files or MATLAB are accessed.
    """
    model = artifact.get("_explore_model") or (
        "sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm")
    independent = artifact["independent" if model == "sm3" else "two_stage"]
    day = independent.get("day_data", {})
    animal = str(artifact.get("animal", day.get("animal", ""))).lower()
    date = str(artifact.get("date", day.get("date", "")))
    root = Path(reward_cache_root) if reward_cache_root is not None else Path(__file__).resolve().parent / "exports/rewlearn"
    source_map = _raw_source_map(day)
    day_blocks = {int(item["block"]): item for item in day.get("blocks", ())}
    output, issues, cache_audit, requests = {}, [], {}, {}
    for result in independent.get("block_results", ()):
        block, fitted = int(result["block"]), result["model"]
        data = fitted["sensory_model"]["_data"] if model == "sm3" else fitted["_data"]
        numbers = np.asarray(fitted.get("trial_idx", data["trial_idx"]), dtype=int)
        original = data.get("source_block")
        meta = day_blocks.get(block, {})
        paths = meta.get("raw_paths", ())
        if not paths and meta.get("raw_path") is not None:
            paths = (meta["raw_path"],)
        if not paths and result.get("raw_path") is not None:
            paths = (result["raw_path"],)
        unique = {_source_key(path) for path in paths if path is not None}
        fallback = next(iter(unique)) if len(unique) == 1 else None
        for row, number in enumerate(numbers):
            key = (block, int(number))
            source = fallback
            if original is not None and np.asarray(original).shape == numbers.shape:
                source_id = _scalar(np.asarray(original)[row])
                source = source_map.get(int(source_id)) if np.isfinite(source_id) else None
                # A single metadata source remains unambiguous even when old
                # artifacts did not retain the physical-block audit table.
                if source is None:
                    source = fallback
            if key in requests:
                requests[key] = None
                continue
            requests[key] = (source, data, row)
    for key, request in requests.items():
        reason = ""
        if request is None:
            reason = "duplicate trial identifier within viewer block"
        else:
            source, data, row = request
            if source is None:
                reason = "physical source is missing or ambiguous"
            else:
                stem = PureWindowsPath(source).stem
                path = root / f"{animal}_{date}_{stem}_reward_ex.mat"
                cache_key = str(path)
                if cache_key not in cache_audit:
                    try:
                        stat = path.stat()
                        table = _read_cache(cache_key, stat.st_size, stat.st_mtime_ns)
                        cache_audit[cache_key] = dict(status="loaded", source_metadata=source,
                            bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, records=table)
                    except (OSError, ValueError, TypeError, NotImplementedError) as exc:
                        cache_audit[cache_key] = dict(status="unavailable", source_metadata=source,
                            reason=f"{type(exc).__name__}: {exc}")
                audit = cache_audit[cache_key]
                if audit["status"] != "loaded":
                    reason = audit["reason"]
                else:
                    record = audit["records"].get(key[1])
                    if record is None:
                        reason = "trial identifier outside compact cache"
                    elif record["events"] is None:
                        reason = record["reason"]
                    else:
                        reason = _trial_identity_error(data, row, record)
                        if not reason:
                            output[key] = record["events"].copy()
        if reason:
            issues.append(dict(block=key[0], trial=key[1], reason=reason))
    audit = dict(schema="sm-replay-actual-reward-cache-v1", clock="trial-relative seconds",
        requested_trials=len(requests), available_trials=len(output), missing_trials=len(issues),
        release_count=sum(len(events) for events in output.values()), issues=issues,
        no_raw_or_network_source_access=True, no_matlab_or_refitting=True,
        source_freshness="Existing derived caches only; not checked against raw/network files",
        caches=[dict(path=path, **{key: value for key, value in item.items() if key != "records"})
                for path, item in cache_audit.items()])
    return output, audit
