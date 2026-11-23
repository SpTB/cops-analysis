"""All-trial observation data for replay, without changing fitted SM/SM3 data.

Only existing modeling exports named in the saved artifact are read. Raw source
paths are identity metadata, never opened/stat-ed; no exporter or fitter runs.
Returned models are explicitly data-only containers, not new fitted models.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import re

import numpy as np


def _key(value):
    text = str(value).replace("\\", "/").rstrip("/")
    return text.casefold() if re.match(r"^[A-Za-z]:/|^//", text) else text


def _local_path(value):
    text = str(value).replace("\\", "/")
    if os.name != "nt" and re.match(r"^[A-Za-z]:/", text):
        text = "/mnt/" + text[0].lower() + text[2:]
    return Path(text).expanduser()


def _sequence(value):
    if value is None:
        return ()
    return (value,) if isinstance(value, (str, os.PathLike)) else tuple(value)


def _integer(value):
    try:
        value = float(value)
        return int(value) if np.isfinite(value) and value == int(value) else None
    except (TypeError, ValueError):
        return None


def _export_sources(day):
    sources = {}

    def add(export, raw=None, block=None, internal=None, order=None):
        if export is None or str(export).lower() in ("", "nan", "none"):
            return
        path = _local_path(export)
        source = sources.setdefault(_key(path), dict(path=path, raw_paths=set(),
            partitions={}, original_ids=set(), order=len(sources)+1))
        if raw is not None and str(raw).lower() not in ("", "nan", "none"):
            source["raw_paths"].add(str(raw).replace("\\", "/"))
        block, internal, order = _integer(block), _integer(internal), _integer(order)
        if block is not None:
            source["partitions"].setdefault(internal, set()).add(block)
            source["original_ids"].add(block)
        if order is not None:
            source["order"] = order

    table = day.get("physical_block_table")
    records = table.to_dict("records") if hasattr(table, "to_dict") else table if isinstance(table, list) else ()
    for row in records:
        add(row.get("export_path"), row.get("raw_path"), row.get("block"),
            row.get("internal_block"), row.get("source_file_block"))
    for block in day.get("blocks", ()):
        exports = _sequence(block.get("export_paths", block.get("export_path")))
        raws = _sequence(block.get("raw_paths", block.get("raw_path")))
        ids = _sequence(block.get("source_blocks", (block.get("block"),)))
        internal = _sequence(block.get("internal_blocks"))
        orders = _sequence(block.get("source_file_blocks"))
        for index, export in enumerate(exports):
            at = lambda values: values[index] if len(values) == len(exports) else values[0] if len(values) == 1 else None
            add(export, at(raws), at(ids), at(internal), at(orders))
    for export in day.get("calibration_export_paths", ()):
        add(export)
    return list(sources.values())


def _vector(meta, name, n, default=np.nan):
    value = np.asarray(meta.get(name, np.full(n, default)), float).reshape(-1)
    if len(value) != n:
        raise ValueError(f"trialMeta.{name} has {len(value)} rather than {n} rows")
    return value.copy()


def _positions(value, n):
    value = np.asarray(value, float)
    if value.ndim == 1 and value.size == 2 and n == 1:
        value = value.reshape(1, 1, 2)
    elif value.ndim == 2 and value.shape[-1] == 2:
        value = value[None] if n == 1 else value[:, None]
    if value.ndim != 3 or value.shape[0] != n or value.shape[-1] != 2:
        raise ValueError("Modeling positions must have shape (trial,time,2)")
    return value.copy()


@lru_cache(maxsize=4)
def _read_export(path_text, size, mtime_ns):
    from scipy.io import loadmat
    raw = loadmat(path_text, simplify_cells=True, variable_names=[
        "x1", "x2", "gaze", "mask", "targetPresent", "tRelSec", "step",
        "trialMeta", "geometry", "formatVersion"])
    meta = raw.get("trialMeta", {})
    if not isinstance(meta, dict) or "trialIdx" not in meta:
        raise ValueError("All-trial replay requires original trialMeta.trialIdx")
    numbers = np.asarray(meta["trialIdx"], float).reshape(-1)
    n = len(numbers)
    if not n or not np.isfinite(numbers).all() or not np.all(numbers == numbers.astype(int)) or len(set(numbers)) != n:
        raise ValueError("Original trial identifiers are missing or duplicated within a physical source")
    left, right, gaze = [_positions(raw[key], n) for key in ("x1", "x2", "gaze")]
    if left.shape != right.shape or left.shape != gaze.shape:
        raise ValueError("Target and gaze arrays have different shapes")
    shape = left.shape[:2]

    def matrix(name, default=None, dtype=float):
        value = raw.get(name, default)
        if value is None or np.asarray(value).size != np.prod(shape):
            raise ValueError(f"Missing/invalid original {name} matrix")
        return np.asarray(value, dtype=dtype).reshape(shape).copy()

    time = matrix("tRelSec")
    step = matrix("step", np.tile(np.arange(1, shape[1]+1), (n, 1)))
    mask = matrix("mask", np.ones(shape, bool), bool)
    target_num = _vector(meta, "targetNum", n)
    present = raw.get("targetPresent")
    if present is not None and np.asarray(present).size == n*shape[1]*2:
        present = np.asarray(present, bool).reshape(n, shape[1], 2)
        left[~present[:, :, 0]], right[~present[:, :, 1]] = np.nan, np.nan
    else:
        right[target_num < 2] = np.nan
    nsteps = _vector(meta, "nsteps", n, shape[1])
    for row, count in enumerate(nsteps):
        if np.isfinite(count) and count >= 0:
            count = min(int(count), shape[1])
            left[row, count:], right[row, count:], gaze[row, count:] = np.nan, np.nan, np.nan
            mask[row, count:], time[row, count:], step[row, count:] = False, np.nan, np.nan
    swapped = np.zeros(n, bool)
    for row in range(n):
        both = np.flatnonzero(np.isfinite(left[row]).all(axis=1) & np.isfinite(right[row]).all(axis=1))
        if len(both):
            first = both[0]
            a, b = left[row, first], right[row, first]
            if b[0] < a[0] or (b[0] == a[0] and b[1] < a[1]):
                left[row], right[row] = right[row].copy(), left[row].copy()
                swapped[row] = True
    geometry = raw.get("geometry", {})
    factor = np.asarray(geometry.get("degPerPx", np.nan), float).reshape(-1)
    center = np.asarray(geometry.get("centerPx", []), float).reshape(-1)
    convert = factor.size == 1 and np.isfinite(factor[0]) and factor[0] > 0 and center.size >= 2 and np.isfinite(center[:2]).all()
    centers = meta.get("rewardCenterPx")
    centers = None if centers is None or np.asarray(centers).size != n*2 else np.asarray(centers, float).reshape(n, 2).copy()
    bounds = np.asarray(geometry.get("screenRect", []), float).reshape(-1)
    if bounds.size != 4 or not np.isfinite(bounds).all():
        bounds = np.r_[0., 0., 2*center[:2]] if center.size >= 2 and np.isfinite(center[:2]).all() else np.full(4, np.nan)
    if convert:
        left, right, gaze = [(values-center[:2])*factor[0] for values in (left, right, gaze)]
        if centers is not None:
            centers = (centers-center[:2])*factor[0]
        bounds = (bounds-np.tile(center[:2], 2))*factor[0]
    return dict(x1=left, x2=right, gaze=gaze, mask=mask,
        gaze_available=mask & np.isfinite(gaze).all(axis=2),
        target_available=np.isfinite(left).all(axis=2) | np.isfinite(right).all(axis=2),
        target_num=target_num, nsteps=nsteps, trial_idx=numbers.astype(int), t_rel=time, step=step,
        background=_vector(meta, "backgroundNoiseLvl", n), visibility=_vector(meta, "targetVisibility", n),
        joint_block=_vector(meta, "jointBlockIdx", n), joint_block_trial=_vector(meta, "jointBlockTrialIdx", n),
        reward_center=centers, canonical_order_swapped=swapped, screen_bounds=bounds,
        position_unit="deg" if convert else "px", source_path=path_text,
        conversion=dict(converted=bool(convert), deg_per_px=float(factor[0]) if convert else None,
                        center_px=center[:2].tolist() if convert else None),
        replay_origin="cached_all_trials")


def _subset(data, rows):
    n = len(data["trial_idx"])
    return {key: value[rows].copy() if isinstance(value, np.ndarray) and value.ndim and len(value) == n
            and key not in ("screen_bounds",) else value for key, value in data.items()}


def _append_trials(first, second):
    """Combine unique rows from aliases of one physical source/internal block."""
    n1, n2 = len(first["trial_idx"]), len(second["trial_idx"])
    combined = dict(first)
    for key, left in first.items():
        right = second.get(key)
        if (key == "screen_bounds" or not isinstance(left, np.ndarray) or not left.ndim
                or len(left) != n1 or not isinstance(right, np.ndarray) or not right.ndim or len(right) != n2):
            continue
        if left.shape[1:] == right.shape[1:]:
            combined[key] = np.concatenate([left, right])
        elif left.ndim >= 2 and left.ndim == right.ndim and left.shape[2:] == right.shape[2:]:
            width = max(left.shape[1], right.shape[1])
            boolean = left.dtype == bool and right.dtype == bool
            values = np.full((n1+n2, width, *left.shape[2:]), False if boolean else np.nan,
                             dtype=bool if boolean else float)
            values[:n1, :left.shape[1]], values[n1:, :right.shape[1]] = left, right
            combined[key] = values
        else:
            raise ValueError("Incompatible observation dimensions across cache aliases")
    return _subset(combined, np.argsort(combined["trial_idx"], kind="stable"))


def load_replay_blocks(artifact):
    """Return ``(observation_blocks, reward_proxy, coverage_audit)``.

    Cache failures fall back explicitly to saved fitted observations where
    possible. Data-only containers never replace/alter the fitted artifact.
    """
    kind = artifact.get("_explore_model") or ("sm3" if "targetidsens3" in str(artifact.get("schema", "")) else "sm")
    branch = "independent" if kind == "sm3" else "two_stage"
    fitted = artifact[branch]
    day = fitted.get("day_data", {})
    sources = _export_sources(day)
    reserved = {int(item["block"]) for item in fitted.get("block_results", ())}
    reserved.update(block for source in sources for block in source["original_ids"])
    blocks, metadata, errors, loaded, seen = {}, [], [], [], set()
    duplicate_rows, group_blocks = [], {}
    source_by_original = {}
    source_by_export = {}

    def allocate(candidates=()):
        candidates = set(candidates)
        if len(candidates) == 1 and next(iter(candidates)) not in blocks:
            return next(iter(candidates))
        return max(reserved | set(blocks) | {0})+1

    def add(block, data, raw_path, export_path, internal, origin):
        numbers = np.asarray(data["trial_idx"], int)
        data = dict(data, source_block=np.full(len(numbers), block, int), replay_origin=origin)
        diffs = np.diff(np.asarray(data["t_rel"], float), axis=1)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        model = dict(schema="sm-replay-observations-only-v1", trial_idx=numbers,
            position_unit=data.get("position_unit", "deg"), config=dict(median_dt=float(np.median(diffs)) if len(diffs) else 1./30.))
        model["sensory_model"] = {"_data": data} if kind == "sm3" else None
        if kind != "sm3":
            model.pop("sensory_model")
            model["_data"] = data
        blocks[block] = model
        metadata.append(dict(block=block, source_blocks=(block,), raw_paths=(raw_path,) if raw_path else (),
            export_paths=(export_path,) if export_path else (), internal_blocks=(internal,),
            replay_origin=origin, n_trials=len(numbers)))

    for source in sorted(sources, key=lambda item: item["order"]):
        path = source["path"]
        raw_path = next(iter(source["raw_paths"])) if len(source["raw_paths"]) == 1 else None
        identity = _key(raw_path) if raw_path else "cache:"+_key(path)
        source_by_export[_key(path)] = identity
        for original in source["original_ids"]:
            source_by_original.setdefault(original, set()).add((identity, raw_path))
        try:
            stat = path.stat()  # Derived export only, never the raw path.
            data = _read_export(str(path), stat.st_size, stat.st_mtime_ns)
            original_count = len(data["trial_idx"])
            unique = np.array([(identity, int(number)) not in seen for number in data["trial_idx"]])
            # Only known identical physical-source identities are deduplicated;
            # unknown/raw-ambiguous exports retain separate cache identities.
            if not unique.all():
                duplicate_rows.append(dict(path=str(path), raw_source_metadata=raw_path,
                    omitted_trials=np.asarray(data["trial_idx"])[~unique].tolist(),
                    policy="First referenced saved cache is preferred; duplicate observations are not revalidated"))
                data = _subset(data, unique)
            groups = list(dict.fromkeys(_integer(value) for value in data["joint_block"]))
            for internal in groups:
                rows = np.array([_integer(value) == internal for value in data["joint_block"]])
                local = _subset(data, rows)
                candidates = source["partitions"].get(internal, ())
                if internal is None and not candidates:
                    candidates = source["original_ids"]
                group = (identity, internal)
                if group in group_blocks:
                    block = group_blocks[group]
                    old_model = blocks[block]
                    old_data = old_model["sensory_model"]["_data"] if kind == "sm3" else old_model["_data"]
                    local = _append_trials(old_data, local)
                    old_meta = next(item for item in metadata if item["block"] == block)
                    previous_exports = old_meta["export_paths"]
                    metadata.remove(old_meta)
                    add(block, local, raw_path, str(path), internal, "cached_all_trials")
                    metadata[-1]["export_paths"] = tuple(dict.fromkeys([*previous_exports, str(path)]))
                else:
                    block = allocate(candidates)
                    add(block, local, raw_path, str(path), internal, "cached_all_trials")
                    group_blocks[group] = block
                seen.update((identity, int(number)) for number in local["trial_idx"])
            loaded.append(dict(path=str(path), raw_source_metadata=raw_path, n_trials=len(data["trial_idx"]),
                               original_cache_trials=original_count,
                               bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
        except (OSError, ValueError, TypeError, KeyError, NotImplementedError) as exc:
            errors.append(dict(path=str(path), error=f"{type(exc).__name__}: {exc}"))
    fallback_count = 0
    for result in fitted.get("block_results", ()):
        model = result["model"]
        data = model["sensory_model"]["_data"] if kind == "sm3" else model["_data"]
        numbers = np.asarray(model["trial_idx"], int)
        source_ids = np.asarray(data.get("source_block", np.full(len(numbers), result["block"])))
        rows, raw_sources = [], set()
        for row, number in enumerate(numbers):
            choices = source_by_original.get(_integer(source_ids[row]), set())
            if len(choices) == 1:
                identity, raw_path = next(iter(choices))
            else:
                identity = source_by_export.get(_key(data.get("source_path", "")), "unknown:"+str(result["block"]))
                raw_path = None
            if (identity, int(number)) not in seen:
                rows.append(row)
                if raw_path:
                    raw_sources.add(raw_path)
                seen.add((identity, int(number)))
        if rows:
            block = allocate((int(result["block"]),))
            local = _subset(data, np.asarray(rows, int))
            add(block, local, next(iter(raw_sources)) if len(raw_sources) == 1 else None,
                None, None, "fitted_observations_fallback")
            fallback_count += len(rows)
    proxy = dict(schema="sm-replay-observations-only-v1", _explore_model=kind,
        animal=artifact.get("animal", day.get("animal")), date=artifact.get("date", day.get("date")),
        **{branch: dict(block_results=[dict(block=block, model=model) for block, model in sorted(blocks.items())],
                       day_data=dict(animal=day.get("animal"), date=day.get("date"), blocks=metadata))})
    audit = dict(schema="sm-replay-all-trials-v1", n_blocks=len(blocks),
        n_trials=sum(len(model["trial_idx"]) for model in blocks.values()),
        cached_trials=sum(item["n_trials"] for item in loaded), fitted_fallback_trials=fallback_count,
        requested_cache_files=len(sources), loaded_cache_files=len(loaded), caches=loaded, errors=errors,
        mode="mixed_cached_and_fitted_fallback" if fallback_count and loaded else "fitted_only_fallback" if fallback_count else "all_cached_observations",
        no_raw_or_network_source_access=True, no_matlab_or_refitting=True,
        source_freshness="Existing derived exports only; not checked against raw/network files",
        groups=metadata)
    audit["duplicate_cache_rows_omitted"] = sum(len(item["omitted_trials"]) for item in duplicate_rows)
    audit["duplicate_cache_aliases"] = duplicate_rows
    audit["complete_session_replay"] = bool(sources) and len(loaded) == len(sources) and fallback_count == 0
    audit["completeness_scope"] = "All trials in the saved artifact's referenced modeling exports; no search for newer raw sessions"
    audit["issues"] = list(errors)
    if not sources:
        audit["issues"].append(dict(error="No modeling-export paths retained; saved fitted observations only"))
    return blocks, proxy, audit
