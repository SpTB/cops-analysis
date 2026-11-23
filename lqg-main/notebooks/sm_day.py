"""Day-level two-target targetIDsens fits with block random effects."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit, logit

import sessionio
import sm
import tid
from cops_animals import single_animal


DEFAULT_TIDSM_ROOT = Path(
    r"C:\Users\zajkowskiwk\OneDrive - National Institutes of Health"
    r"\cops_project\output\exp1\hmm\tidSM"
)

SENSORY_REFERENCE_SPEED_NORMALIZED = 1.0


def _typical_sensory_sd(zero_speed_sd, beta_velocity):
    return float(zero_speed_sd) * np.exp(
        .5 * float(beta_velocity) * SENSORY_REFERENCE_SPEED_NORMALIZED
    )


def _zero_speed_sensory_sd(typical_speed_sd, beta_velocity):
    return float(typical_speed_sd) * np.exp(
        -.5 * float(beta_velocity) * SENSORY_REFERENCE_SPEED_NORMALIZED
    )


def _evaluate_targetidsens_typical(
    data, sensory_sd_typical_speed, beta_velocity, sigma_motor, p_switch,
    process_q, median_dt, initial_sensory_sd, latency_seconds,
    return_posterior=False,
):
    return tid._evaluate_targetidsens(
        data, _zero_speed_sensory_sd(
            sensory_sd_typical_speed, beta_velocity
        ), beta_velocity, sigma_motor, p_switch, process_q, median_dt,
        initial_sensory_sd, latency_seconds,
        return_posterior=return_posterior,
    )


def _pair(condition):
    return (float(condition["backgroundNoiseLvl"]),
            float(condition["targetVisibility"]))


def _pair_key(pair):
    return (float(pair[0]), -float(pair[1]))


def _label(pair):
    return f"bg={pair[0]:g}, vis={pair[1]:g}"


def _nominal_trial_mask(meta, background_noise_gt, background_values=None,
                        internal_block=None):
    """Task selection only: never condition this denominator on valid gaze."""
    target_num = np.asarray(tid._field(meta, "targetNum"), dtype=float).reshape(-1)
    background = np.asarray(
        tid._field(meta, "backgroundNoiseLvl"), dtype=float
    ).reshape(-1)
    keep = (target_num >= 2) & np.isfinite(background)
    if background_noise_gt is not None:
        keep &= background > float(background_noise_gt)
    if background_values is not None:
        keep &= np.isin(
            background, np.asarray(background_values, dtype=float).reshape(-1)
        )
    if internal_block is not None:
        block = np.asarray(tid._field(meta, "jointBlockIdx"), dtype=float).reshape(-1)
        keep &= block == int(internal_block)
    return keep


def _nominal_condition_counts(
    export_path, background_noise_gt, background_values=None, internal_block=None,
):
    raw = loadmat(export_path, simplify_cells=True, variable_names=["trialMeta"])
    meta = raw["trialMeta"]
    background = np.asarray(tid._field(meta, "backgroundNoiseLvl"), dtype=float).reshape(-1)
    visibility = np.asarray(tid._field(meta, "targetVisibility"), dtype=float).reshape(-1)
    keep = _nominal_trial_mask(meta, background_noise_gt, background_values,
                               internal_block) & np.isfinite(visibility)
    pairs = sorted(set(zip(background[keep], visibility[keep])), key=_pair_key)
    return {
        (float(bg), float(vis)): int(np.sum(
            keep & (background == bg) & (visibility == vis)
        ))
        for bg, vis in pairs
    }


def _nominal_two_target_trial_count(
    export_path, background_noise_gt, background_values=None, internal_block=None,
):
    raw = loadmat(export_path, simplify_cells=True, variable_names=["trialMeta"])
    return int(np.sum(_nominal_trial_mask(
        raw["trialMeta"], background_noise_gt, background_values, internal_block,
    )))


def _export_trial_count(export_path):
    raw = loadmat(export_path, simplify_cells=True, variable_names=["trialMeta"])
    meta = raw["trialMeta"]
    return int(np.asarray(tid._field(meta, "targetNum")).reshape(-1).size)


def _internal_block_trial_totals(export_path):
    """Return observed trial span for every exported joint reward block."""
    raw = loadmat(export_path, simplify_cells=True, variable_names=["trialMeta"])
    meta = raw["trialMeta"]
    block = np.asarray(tid._field(meta, "jointBlockIdx"), dtype=float).reshape(-1)
    within = np.asarray(
        tid._field(meta, "jointBlockTrialIdx"), dtype=float
    ).reshape(-1)
    if block.shape != within.shape:
        return {}
    return {
        int(value): int(np.nanmax(within[block == value]))
        for value in np.unique(block[np.isfinite(block)])
        if np.any(np.isfinite(within[block == value]))
    }


_TRIAL_DATA_KEYS = (
    "x1", "x2", "gaze", "mask", "target_available", "gaze_available",
    "trial_idx", "t_rel", "step", "background", "visibility",
    "reward_center", "source_rows", "canonical_order_swapped", "source_block",
    "joint_block", "joint_block_trial",
)


def _subset_tid_trials(data, rows):
    """Subset all trial-indexed arrays while retaining geometry metadata."""
    rows = np.asarray(rows, dtype=int)
    output = dict(data)
    n_trials = len(np.asarray(data["trial_idx"]))
    for key in _TRIAL_DATA_KEYS:
        value = data.get(key)
        if value is None:
            continue
        array = np.asarray(value)
        if array.ndim >= 1 and array.shape[0] == n_trials:
            output[key] = array[rows]
    return output


def _concatenate_tid_blocks(records):
    """Combine fitting-ready blocks without joining their HMM sequences."""
    if len(records) == 1:
        return dict(records[0]["data"])
    datasets = [record["data"] for record in records]
    output = dict(datasets[0])
    for key in _TRIAL_DATA_KEYS:
        values = [data.get(key) for data in datasets]
        if key == "reward_center" and any(value is None for value in values):
            output[key] = None
        elif all(value is not None for value in values):
            output[key] = np.concatenate(
                [np.asarray(value) for value in values], axis=0
            )
    output["source_path"] = "; ".join(
        str(record["export_path"]) for record in records
    )
    return output


def _merge_short_block_groups(records, minimum_length):
    """Merge short adjacent physical blocks with the shorter neighbor."""
    groups = [[record] for record in records]
    minimum_length = int(minimum_length)
    if minimum_length <= 0:
        return groups

    def length(group):
        return sum(int(record["total_trials"]) for record in group)

    while len(groups) > 1:
        short = next(
            (index for index, group in enumerate(groups)
             if length(group) < minimum_length),
            None,
        )
        if short is None:
            break
        neighbors = [index for index in (short - 1, short + 1)
                     if 0 <= index < len(groups)]
        neighbor = min(neighbors, key=lambda index: (length(groups[index]), index))
        first, second = sorted((short, neighbor))
        groups[first] = groups[first] + groups[second]
        del groups[second]
    return groups


def prepare_sm_day(
    base_path,
    animal,
    date,
    *,
    min_per_condition_trials=10,
    include_one_target_trials=False,
    include_pre_trials=True,
    n_folds=5,
    modeling_output_root=None,
    save_exports=True,
    force_export=False,
    background_noise_gt=0.0,
    background_values=None,
    min_block_trials=80,
    min_usable_block_fraction=0.0,
    pooled_condition_support=False,
    source_folder="experimental",
    split_internal_blocks=False,
    merge_short_blocks=True,
    convert_to_degrees=True,
    matlab_executable=None,
):
    """Load eligible two-target blocks for one day.

    Short physical blocks may be combined with an adjacent block.  When
    ``split_internal_blocks`` is true, ``jointBlockIdx`` is instead treated as
    a hard boundary (for reward-location jump experiments) and merging must be
    disabled.
    The condition minimum is then applied separately: an underpowered
    condition is removed without rejecting the rest of its block.  Every
    retained condition must also retain at least ``n_folds`` usable trials.
    With pooled_condition_support=True, retain every usable condition in a
    quality-passing block; its parameters are estimated by the day hierarchy,
    not by an independently fitted block/condition model.
    For internal reward blocks, the usable fraction divides by all two-target
    trials passing the background filter in that same block, before gaze or
    condition filtering. Set min_block_trials=0 to use fractional inclusion
    without a hard usable-trial floor. Physical-file exp1 rules are unchanged.

    One-target trials are excluded by default. They cannot simply be added to
    a two-state target-ID HMM because the second state is absent; enabling them
    will require a separate known-state calibration likelihood.
    """
    # Calibration and block numbering belong to one animal. Multi-animal
    # execution is provided by batch_sm, which calls this once per animal-day.
    animal = single_animal(animal)
    if include_one_target_trials:
        raise NotImplementedError(
            "include_one_target_trials=True requires a known-state one-target "
            "likelihood, which is not part of targetIDsens yet. Use False."
        )
    minimum = int(min_per_condition_trials)
    n_folds = int(n_folds)
    if split_internal_blocks and merge_short_blocks:
        raise ValueError(
            "Internal reward-location blocks cannot be merged; set "
            "merge_short_blocks=False"
        )
    physical_rows, physical = [], []
    analysis_block = 0
    for file_block, raw_path in enumerate(
        sessionio.list_session_files(
            base_path, animal, date, source_folder=source_folder
        ), start=1
    ):
        export_path = sessionio.ensure_modeling_export(
            raw_path, output_root=modeling_output_root, block_num=file_block,
            include_pre_trials=include_pre_trials,
            save=save_exports, force=force_export,
            minimum_format_version=5 if split_internal_blocks else None,
            matlab_executable=matlab_executable,
        )
        try:
            data = tid.load_tid_data(
                export_path,
                background_noise_gt=background_noise_gt,
                convert_to_degrees=convert_to_degrees,
                background_values=background_values,
            )
            if split_internal_blocks:
                internal_totals = _internal_block_trial_totals(export_path)
                internal = np.asarray(data.get("joint_block"), dtype=float)
                if internal.shape != (len(data["trial_idx"]),) or not np.any(
                    np.isfinite(internal)
                ):
                    raise ValueError(
                        "The export has no jointBlockIdx metadata. Re-export "
                        "with exportCoPsTwoTargetLqg formatVersion >= 5."
                    )
                # Keep zero-usable blocks visible in the eligibility audit.
                internal_ids = sorted(set(internal_totals) | set(
                    np.unique(internal[np.isfinite(internal)]).astype(int)))
                partitions = [
                    (int(internal_id), np.flatnonzero(internal == internal_id))
                    for internal_id in internal_ids
                ]
            else:
                partitions = [(None, np.arange(len(data["trial_idx"]), dtype=int))]

            for internal_block, rows in partitions:
                analysis_block += 1
                subset = _subset_tid_trials(data, rows)
                subset["source_block"] = np.full(
                    len(subset["trial_idx"]), analysis_block, dtype=int
                )
                conditions, _ = tid._make_conditions(subset)
                usable = {_pair(condition): len(condition["rows"])
                          for condition in conditions}
                nominal = dict(usable)
                if split_internal_blocks:
                    nominal = _nominal_condition_counts(
                        export_path, background_noise_gt, background_values,
                        internal_block=internal_block,
                    )
                    nominal_trial_count = _nominal_two_target_trial_count(
                        export_path, background_noise_gt, background_values,
                        internal_block=internal_block,
                    )
                    block_trial = np.asarray(
                        subset.get("joint_block_trial"), dtype=float
                    )
                    finite_trial = block_trial[np.isfinite(block_trial)]
                    total_trials = internal_totals.get(
                        int(internal_block),
                        int(np.max(finite_trial)) if finite_trial.size else len(rows),
                    )
                else:
                    total_trials = _export_trial_count(export_path)
                    nominal = _nominal_condition_counts(
                        export_path, background_noise_gt, background_values
                    )
                    nominal_trial_count = int(sum(nominal.values()))
                usable_trials = int(len(subset["trial_idx"]))
                fraction_denominator = nominal_trial_count if split_internal_blocks else total_trials
                usable_fraction = (
                    usable_trials / fraction_denominator if fraction_denominator > 0 else 0.0
                )
                centers = subset.get("reward_center")
                center = np.full(2, np.nan)
                if centers is not None:
                    centers = np.asarray(centers, dtype=float)
                    finite_centers = centers[np.all(np.isfinite(centers), axis=1)]
                    if finite_centers.size:
                        rounded = np.unique(np.round(finite_centers, 6), axis=0)
                        if split_internal_blocks and len(rounded) != 1:
                            raise ValueError(
                                f"jointBlockIdx={internal_block} contains "
                                f"{len(rounded)} reward centers"
                            )
                        center = np.median(finite_centers, axis=0)
                record = {
                    "block": analysis_block,
                    "file_block": file_block,
                    "internal_block": internal_block,
                    "raw_path": Path(raw_path), "export_path": Path(export_path),
                    "total_trials": total_trials,
                    "usable_trials": usable_trials,
                    "usable_fraction": usable_fraction,
                    "nominal_trial_count": nominal_trial_count,
                    "usable_fraction_denominator": int(fraction_denominator),
                    "reward_center": center,
                    "nominal": nominal, "usable": usable, "data": subset,
                }
                physical.append(record)
                physical_rows.append({
                    "block": analysis_block,
                    "source_file_block": file_block,
                    "internal_block": internal_block,
                    "file": raw_path.name,
                    "total_trials": int(total_trials),
                    "nominal_two_target_trials": nominal_trial_count,
                    "usable_two_target_trials": int(sum(usable.values())),
                    "usable_fraction": usable_fraction,
                    "usable_fraction_denominator": int(fraction_denominator),
                    "reward_center_x": center[0], "reward_center_y": center[1],
                    "nominal_condition_counts": "; ".join(
                        f"{_label(key)}: {value}" for key, value in nominal.items()
                    ),
                    "usable_condition_counts": "; ".join(
                        f"{_label(key)}: {value}" for key, value in usable.items()
                    ),
                    "included": True, "reason": "",
                    "raw_path": str(raw_path), "export_path": str(export_path),
                })
        except ValueError as exc:
            physical_rows.append({
                "block": np.nan, "source_file_block": file_block,
                "internal_block": np.nan, "file": raw_path.name,
                "total_trials": 0, "nominal_two_target_trials": 0,
                "usable_two_target_trials": 0, "usable_fraction": 0.0,
                "reward_center_x": np.nan, "reward_center_y": np.nan,
                "nominal_condition_counts": "", "usable_condition_counts": "",
                "included": False, "reason": str(exc),
                "raw_path": str(raw_path), "export_path": str(export_path),
            })

    blocks, logical_rows = [], []
    groups = (
        _merge_short_block_groups(physical, min_block_trials)
        if merge_short_blocks else [[record] for record in physical]
    )
    for group in groups:
        source_blocks = tuple(record["block"] for record in group)
        total_trials = sum(record["total_trials"] for record in group)
        data = _concatenate_tid_blocks(group)
        nominal = {}
        for record in group:
            for pair, count in record["nominal"].items():
                nominal[pair] = nominal.get(pair, 0) + int(count)
        conditions, _ = tid._make_conditions(data)
        usable = {_pair(condition): len(condition["rows"])
                  for condition in conditions}
        retained_pairs = (set(usable) if pooled_condition_support else {
            pair for pair, count in nominal.items()
            if count >= minimum and usable.get(pair, 0) >= n_folds
        })
        dropped_pairs = sorted(set(nominal) - retained_pairs, key=_pair_key)
        keep = np.asarray([
            (float(bg), float(vis)) in retained_pairs
            for bg, vis in zip(data["background"], data["visibility"])
        ], dtype=bool)
        usable_trials = int(len(data["trial_idx"]))
        usable_fraction = min(record["usable_fraction"] for record in group)
        length_for_threshold = usable_trials if split_internal_blocks else total_trials
        reason = ""
        included = (
            bool(retained_pairs)
            and length_for_threshold >= int(min_block_trials)
            and usable_fraction >= float(min_usable_block_fraction)
        )
        if not retained_pairs:
            reason = "no condition passed the nominal/usable trial thresholds"
        elif length_for_threshold < int(min_block_trials):
            reason = (
                f"block has {length_for_threshold} "
                f"{'usable ' if split_internal_blocks else ''}trials; "
                f"minimum is {int(min_block_trials)}"
            )
        elif usable_fraction < float(min_usable_block_fraction):
            reason = (
                f"usable fraction is {usable_fraction:.1%}; minimum is "
                f"{float(min_usable_block_fraction):.1%}"
            )
        if included:
            data = _subset_tid_trials(data, np.flatnonzero(keep))
            conditions, condition_for_row = tid._make_conditions(data)
            blocks.append({
                "block": int(source_blocks[0]),
                "source_blocks": source_blocks,
                "source_file_blocks": tuple(record["file_block"] for record in group),
                "internal_blocks": tuple(record["internal_block"] for record in group),
                "raw_path": group[0]["raw_path"],
                "raw_paths": tuple(record["raw_path"] for record in group),
                "export_path": group[0]["export_path"],
                "export_paths": tuple(record["export_path"] for record in group),
                "data": data, "conditions": conditions,
                "condition_for_row": condition_for_row,
                "nominal_condition_counts": {
                    pair: nominal[pair] for pair in retained_pairs
                },
                "usable_condition_counts": {
                    pair: usable[pair] for pair in retained_pairs
                },
                "dropped_conditions": dropped_pairs,
            })
        logical_rows.append({
            "block": int(source_blocks[0]),
            "source_blocks": "+".join(map(str, source_blocks)),
            "total_trials": int(total_trials),
            "nominal_two_target_trials": int(sum(record["nominal_trial_count"] for record in group)),
            "usable_two_target_trials": int(sum(usable.values())),
            "retained_two_target_trials": int(np.sum(keep)),
            "usable_fraction": usable_fraction,
            "usable_fraction_denominator": int(sum(record["usable_fraction_denominator"] for record in group)),
            "source_file_blocks": "+".join(map(str, (
                record["file_block"] for record in group
            ))),
            "internal_blocks": "+".join(
                "" if record["internal_block"] is None else str(record["internal_block"])
                for record in group
            ),
            "retained_condition_counts": "; ".join(
                f"{_label(pair)}: {usable[pair]}"
                for pair in sorted(retained_pairs, key=_pair_key)
            ),
            "dropped_conditions": "; ".join(
                f"{_label(pair)} (nominal={nominal[pair]}, "
                f"usable={usable.get(pair, 0)})" for pair in dropped_pairs
            ),
            "included": included, "reason": reason,
        })
    table = pd.DataFrame(logical_rows)
    if not blocks:
        # A source can fail before any logical block exists (for example an
        # old export without jointBlockIdx). Do not hide that error behind an
        # empty logical-block table or misdescribe it as a quality threshold.
        sections = []
        if table.empty:
            headline = "No blocks could be prepared from the source files."
        else:
            headline = "No blocks passed the thresholds."
            sections.append("Block eligibility audit:\n" + table.to_string(index=False))
        physical_table = pd.DataFrame(physical_rows)
        if not physical_table.empty:
            columns = [name for name in (
                "source_file_block", "internal_block", "file", "included", "reason",
            ) if name in physical_table]
            sections.append("Source-file preprocessing audit:\n" +
                            physical_table.loc[:, columns].to_string(index=False))
        raise ValueError(headline + "\n\n" + "\n\n".join(sections))
    calibration_paths = []
    for block in blocks:
        for path in block["export_paths"]:
            if path not in calibration_paths:
                calibration_paths.append(path)
    return {
        "schema": "targetidsens-day-data-v1",
        "animal": str(animal).lower(),
        "date": sessionio.normalize_date(date),
        "blocks": blocks,
        "block_table": table,
        "physical_block_table": pd.DataFrame(physical_rows),
        "calibration_export_paths": tuple(calibration_paths),
        "config": {
            "base_path": str(base_path),
            "modeling_output_root": (
                None if modeling_output_root is None else str(modeling_output_root)
            ),
            "min_per_condition_trials": minimum,
            "include_one_target_trials": False,
            "include_pre_trials": bool(include_pre_trials),
            "n_folds": n_folds,
            "save_exports": bool(save_exports),
            "background_noise_gt": background_noise_gt,
            "background_values": (
                None if background_values is None
                else tuple(map(float, background_values))
            ),
            "min_block_trials": int(min_block_trials),
            "min_usable_block_fraction": float(min_usable_block_fraction),
            "pooled_condition_support": bool(pooled_condition_support),
            "usable_fraction_basis": (
                "all_two_target_background_trials_before_gaze_filtering"
                if split_internal_blocks else "all_exported_trials"
            ),
            "source_folder": str(source_folder),
            "split_internal_blocks": bool(split_internal_blocks),
            "merge_short_blocks": bool(merge_short_blocks),
            "convert_to_degrees": bool(convert_to_degrees),
        },
    }


def fit_sm_day_one_target_calibration(
    day_data, *, maxiter=120, sensory_sd_bounds=(1e-3, 30.0),
    beta_velocity_bounds=(0.0, 3.0), sigma_bounds=(1e-3, 15.0),
    sensorimotor_latency_bounds_ms=(60.0, 200.0),
    initial_sensory_sd=1e-3,
):
    """Pool known-target trials to calibrate beta, sigma, and latency."""
    datasets = []
    export_paths = day_data.get("calibration_export_paths")
    if export_paths is None:
        export_paths = [block["export_path"] for block in day_data["blocks"]]
    for export_path in export_paths:
        datasets.append(sm.load_sm_data(
            export_path,
            background_values=None,
            convert_to_degrees=day_data["config"]["convert_to_degrees"],
        ))
    array_keys = (
        "target", "gaze", "mask", "target_available", "trial_idx", "t_rel",
        "step", "background", "visibility", "source_rows",
    )
    pooled = {key: np.concatenate([data[key] for data in datasets], axis=0)
              for key in array_keys}
    pooled["source_path"] = "pooled one-target day calibration"
    pooled["position_unit"] = datasets[0]["position_unit"]
    pooled["conversion"] = datasets[0]["conversion"]
    conditions, _ = sm._make_conditions(pooled)
    speed, speed_normalized, speed_scale, median_dt, process_q = (
        sm._target_motion_features(pooled)
    )
    fits, beta, sigma, latency_seconds, optimizer = sm._fit_sensory_rows(
        pooled, conditions, [condition["rows"] for condition in conditions],
        process_q, speed_normalized, median_dt, initial_sensory_sd,
        sensory_sd_bounds, beta_velocity_bounds, sigma_bounds, maxiter,
        True, tuple(np.asarray(sensorimotor_latency_bounds_ms) / 1000.0),
        np.mean(sensorimotor_latency_bounds_ms) / 1000.0,
    )
    return {
        "schema": "one-target-day-sensory-motor-calibration-v1",
        "beta_velocity": float(beta),
        "sigma_motor": float(sigma),
        "sensorimotor_latency_ms": 1000.0 * float(latency_seconds),
        "speed_scale": float(speed_scale),
        "process_q": float(process_q),
        "median_dt": float(median_dt),
        "n_trials": len(pooled["trial_idx"]),
        "condition_fits": fits,
        "optimizer": {
            "success": bool(optimizer.success),
            "message": str(optimizer.message),
            "nfev": int(optimizer.nfev),
            "elapsed_seconds": float(optimizer.elapsed_seconds),
        },
    }


def _fit_block(block, kwargs):
    started = perf_counter()
    kwargs = dict(kwargs)
    pooled_folds = kwargs.pop("pooled_folds", None)
    if pooled_folds is not None:
        kwargs["allow_sparse_conditions"] = True
        kwargs["fold_for_row"] = pooled_folds[int(block["block"])]
    calibration = kwargs.pop("calibration", None)
    if calibration is not None:
        motion_data = dict(block["data"])
        motion = tid._prepare_targetidsens_data(motion_data)
        beta = (
            calibration["beta_velocity"] * motion["speed_scale"]
            / calibration["speed_scale"]
        )
        kwargs.update({
            "start_beta_velocity": beta,
            "sigma_bounds": (
                calibration["sigma_motor"], calibration["sigma_motor"]
            ),
            "start_sigma": calibration["sigma_motor"],
            "fit_sensorimotor_latency": False,
            "initial_sensorimotor_latency_ms": calibration[
                "sensorimotor_latency_ms"
            ],
        })
    optimize_independent = bool(kwargs.pop("optimize_independent", True))
    model = tid.fit_targetidsens(
        block["data"], optimize=optimize_independent, **kwargs
    )
    data = model["_data"]
    conditions, _ = tid._make_conditions(data)
    datasets = [tid._targetidsens_subset(data, condition["rows"])
                for condition in conditions]
    if optimize_independent:
        full_fits, history = tid._fit_targetidsens_joint(
            datasets, model["config"]
        )
    else:
        first = sorted(
            model["fold_results"][0]["condition_fits"],
            key=lambda value: value["condition_index"],
        )
        full_fits = [{
            key: value for key, value in fit.items()
            if key not in {"train_rows", "test_rows"}
        } for fit in first]
        history = []
    for condition, fit, dataset in zip(conditions, full_fits, datasets):
        fit.update({
            "condition_index": condition["index"],
            "backgroundNoiseLvl": condition["backgroundNoiseLvl"],
            "targetVisibility": condition["targetVisibility"],
            "train_n_obs": tid._evaluate_targetidsens(
                dataset, fit["sensory_sd_zero_speed"], fit["beta_velocity"],
                fit["sigma_motor"], fit["p_switch"], model["config"]["process_q"],
                model["config"]["median_dt"], model["config"]["initial_sensory_sd"],
                fit["sensorimotor_latency_ms"] / 1000.0,
            )["n_obs"],
        })
    model["full_fits"] = full_fits
    model["full_history"] = history
    return {
        "block": block["block"], "raw_path": str(block["raw_path"]),
        "export_path": str(block["export_path"]), "model": model,
        "source_blocks": tuple(block.get("source_blocks", (block["block"],))),
        "raw_paths": tuple(map(str, block.get("raw_paths", (block["raw_path"],)))),
        "export_paths": tuple(map(
            str, block.get("export_paths", (block["export_path"],))
        )),
        "elapsed_seconds": perf_counter() - started,
    }


def _two_stage_table(result):
    rows = []
    for block_result in result["block_results"]:
        model = block_result["model"]
        test_nll_sum = sum(
            fit["test_nll_per_obs"] * fit["test_n_obs"]
            for fold in model["fold_results"] for fit in fold["condition_fits"]
        )
        test_n = sum(
            fit["test_n_obs"]
            for fold in model["fold_results"] for fit in fold["condition_fits"]
        )
        for fit in model["full_fits"]:
            rows.append({
                "block": block_result["block"],
                "file": Path(block_result["raw_path"]).name,
                "backgroundNoiseLvl": fit["backgroundNoiseLvl"],
                "targetVisibility": fit["targetVisibility"],
                "sensory_sd_typical_speed": _typical_sensory_sd(
                    fit["sensory_sd_zero_speed"], fit["beta_velocity"],
                ),
                "p_switch": fit["p_switch"],
                "switch_rate_per_s": float(
                    -np.log1p(-fit["p_switch"]) / model["config"]["median_dt"]
                ),
                "beta_velocity": fit["beta_velocity"],
                "sigma_motor": fit["sigma_motor"],
                "sensorimotor_latency_ms": fit["sensorimotor_latency_ms"],
                "train_nll_per_obs": fit["train_nll_per_obs"],
                "train_n_obs": fit["train_n_obs"],
                "cv_nll_per_obs": test_nll_sum / test_n,
                "speed_scale": model["config"]["speed_scale"],
            })
    return pd.DataFrame(rows)


def _pooled_day_folds(day_data, n_folds, seed):
    """Assign each trial once using condition strata pooled across blocks.

    No gaze values, rewards, or fitted parameters enter the assignment. This
    allows one-trial block/condition cells while retaining same-condition
    training data in the other reward blocks.
    """
    if int(n_folds) < 2:
        raise ValueError("Pooled day CV requires at least two folds")
    cohorts, assignment = {}, {}
    for block in day_data["blocks"]:
        key = int(block["block"])
        data = block["data"]
        assignment[key] = np.zeros(len(data["trial_idx"]), dtype=int)
        for row, pair in enumerate(zip(data["background"], data["visibility"])):
            cohorts.setdefault(tuple(map(float, pair)), []).append((key, row))
    rng = np.random.default_rng(int(seed))
    support = []
    for offset, pair in enumerate(sorted(cohorts, key=_pair_key)):
        members = cohorts[pair]
        if len(members) < 2:
            raise ValueError(
                f"Cannot estimate held-out parameters for bg={pair[0]:g}, "
                f"vis={pair[1]:g}: only one usable trial across the entire day. "
                "No block was silently removed; same-condition CV training support is absent."
            )
        for index, rows in enumerate(np.array_split(rng.permutation(len(members)), int(n_folds))):
            fold = (index + offset) % int(n_folds) + 1
            for position in rows:
                block, row = members[int(position)]
                assignment[block][row] = fold
        for fold in range(1, int(n_folds) + 1):
            n_test = sum(assignment[block][row] == fold for block, row in members)
            support.append(dict(fold=fold, backgroundNoiseLvl=pair[0],
                                targetVisibility=pair[1], n_train=len(members)-n_test,
                                n_test=n_test))
    if any(np.any(value < 1) for value in assignment.values()):
        raise RuntimeError("Some pooled-support trials have no held-out fold")
    return assignment, pd.DataFrame(support)


def fit_sm_day_two_stage(
    day_data, *, n_folds=None, seed=13, n_jobs=1, maxiter=80,
    block_cycles=4, block_tol=1e-6, fit_p_switch=True,
    fit_sensorimotor_latency=True,
    sensorimotor_latency_bounds_ms=(60.0, 200.0), calibration=None,
    sensory_sd_bounds=(1e-3, 30.0), beta_velocity_bounds=(0.0, 3.0),
    sigma_bounds=(1e-3, 15.0), p_switch_bounds=(1e-4, 0.5),
    fit_independent=True,
):
    """Fit block models, or create training-safe pooled-hierarchy seeds.

    Pooled support retains sparse cells, assigns folds across the day within
    condition, and does not run unsupported independent cell optimizations.
    """
    n_folds = int(n_folds or day_data["config"]["n_folds"])
    pooled_support = bool(day_data["config"].get("pooled_condition_support", False))
    pooled_folds, support = (_pooled_day_folds(day_data, n_folds, seed)
                            if pooled_support else (None, None))
    if pooled_support:
        # Independent cell fits are not identifiable for sparse cells. These
        # objects only initialize the pooled hierarchy; no independent-model
        # likelihood/comparison is claimed for them.
        fit_independent = False
    kwargs = {
        "n_folds": n_folds, "seed": int(seed),
        "background_noise_gt": day_data["config"]["background_noise_gt"],
        "fit_p_switch": bool(fit_p_switch),
        "sensory_sd_bounds": sensory_sd_bounds,
        "beta_velocity_bounds": beta_velocity_bounds,
        "sigma_bounds": sigma_bounds, "p_switch_bounds": p_switch_bounds,
        "fit_sensorimotor_latency": bool(fit_sensorimotor_latency),
        "sensorimotor_latency_bounds_ms": sensorimotor_latency_bounds_ms,
        "maxiter": int(maxiter), "block_cycles": int(block_cycles),
        "block_tol": float(block_tol), "n_jobs": 1,
        "calibration": calibration,
        "optimize_independent": bool(fit_independent),
    }
    if pooled_folds is not None:
        kwargs["pooled_folds"] = pooled_folds
    blocks = day_data["blocks"]
    action = ("Independent targetIDsens block fits" if fit_independent
              else "TargetIDsens random-only block initialization")
    print(f"{action}: 0/{len(blocks)} finished")
    if int(n_jobs) == 1:
        results = []
        for index, block in enumerate(blocks, start=1):
            results.append(_fit_block(block, kwargs))
            print(f"{action}: {index}/{len(blocks)} finished")
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel block fitting requires joblib") from exc
        results = Parallel(n_jobs=int(n_jobs), verbose=10)(
            delayed(_fit_block)(block, kwargs) for block in blocks
        )
    output = {
        "schema": (
            "targetidsens-day-two-stage-v1" if fit_independent
            else "targetidsens-day-random-only-initialization-v1"
        ), "day_data": day_data,
        "block_results": sorted(results, key=lambda value: value["block"]),
        "config": dict(kwargs, n_jobs=int(n_jobs)),
        "calibration": calibration,
        "pooled_condition_support": pooled_support,
        "pooled_cv_support": support,
    }
    if fit_independent:
        output["parameter_table"] = _two_stage_table(output)
    else:
        rows = []
        for result in output["block_results"]:
            model = result["model"]
            for fit in model["full_fits"]:
                rows.append({
                    "block": result["block"],
                    "file": Path(result["raw_path"]).name,
                    "backgroundNoiseLvl": fit["backgroundNoiseLvl"],
                    "targetVisibility": fit["targetVisibility"],
                    "sensory_sd_typical_speed": _typical_sensory_sd(
                        fit["sensory_sd_zero_speed"], fit["beta_velocity"]
                    ),
                    "p_switch": fit["p_switch"],
                    "switch_rate_per_s": float(
                        -np.log1p(-fit["p_switch"])
                        / model["config"]["median_dt"]
                    ),
                    "beta_velocity": fit["beta_velocity"],
                    "sigma_motor": fit["sigma_motor"],
                    "sensorimotor_latency_ms": fit["sensorimotor_latency_ms"],
                    "train_nll_per_obs": np.nan,
                    "train_n_obs": fit["train_n_obs"],
                    "cv_nll_per_obs": np.nan,
                    "speed_scale": model["config"]["speed_scale"],
                })
        output["parameter_table"] = pd.DataFrame(rows)
    positive_speeds = []
    for result in output["block_results"]:
        scale = result["model"]["config"]["speed_scale"]
        data = result["model"]["_data"]
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            values = np.asarray(data[name]) * scale
            positive_speeds.append(values[np.isfinite(values) & (values > 0)])
    pooled = float(np.median(np.concatenate(positive_speeds)))
    output["pooled_speed_scale"] = pooled
    table = output["parameter_table"]
    table["beta_velocity_day_scale"] = (
        table["beta_velocity"] * pooled / table["speed_scale"]
    )
    table["sensory_sd_typical_speed"] *= np.exp(
        .5 * (
            table["beta_velocity_day_scale"] - table["beta_velocity"]
        ) * SENSORY_REFERENCE_SPEED_NORMALIZED
    )
    return output


def _joint_context(two_stage):
    pairs = sorted({_pair(fit) for result in two_stage["block_results"]
                    for fit in result["model"]["full_fits"]}, key=_pair_key)
    index_for = {pair: index for index, pair in enumerate(pairs)}
    pooled = two_stage["pooled_speed_scale"]
    blocks = []
    for result in two_stage["block_results"]:
        model = result["model"]
        data = dict(model["_data"])
        ratio = model["config"]["speed_scale"] / pooled
        data["sensory_speed_normalized_1"] = (
            np.asarray(data["sensory_speed_normalized_1"]) * ratio
        )
        data["sensory_speed_normalized_2"] = (
            np.asarray(data["sensory_speed_normalized_2"]) * ratio
        )
        conditions, _ = tid._make_conditions(data)
        datasets = {}
        for condition in conditions:
            index = index_for[_pair(condition)]
            datasets[index] = tid._targetidsens_subset(data, condition["rows"])
        blocks.append({
            "block": result["block"], "file": Path(result["raw_path"]).name,
            "datasets": datasets, "config": model["config"],
            "condition_indices": tuple(index_for[_pair(fit)] for fit in model["full_fits"]),
        })
    return pairs, blocks


def _numeric_hessian(function, x, relative_step=2e-3):
    x = np.asarray(x, dtype=float)
    n = len(x)
    h = np.maximum(relative_step, np.abs(x) * relative_step)
    center = float(function(x))
    result = np.zeros((n, n))
    for i in range(n):
        plus, minus = x.copy(), x.copy()
        plus[i] += h[i]; minus[i] -= h[i]
        result[i, i] = (function(plus) - 2 * center + function(minus)) / h[i]**2
        for j in range(i):
            pp, pm, mp, mm = x.copy(), x.copy(), x.copy(), x.copy()
            pp[i] += h[i]; pp[j] += h[j]
            pm[i] += h[i]; pm[j] -= h[j]
            mp[i] -= h[i]; mp[j] += h[j]
            mm[i] -= h[i]; mm[j] -= h[j]
            value = (function(pp) - function(pm) - function(mp) + function(mm)) / (
                4 * h[i] * h[j]
            )
            result[i, j] = result[j, i] = value
    return result


def _to_bounded_latent(value, bounds):
    lower, upper = map(float, bounds)
    fraction = (np.asarray(value, dtype=float) - lower) / (upper - lower)
    return logit(np.clip(fraction, 1e-6, 1.0 - 1e-6))


def _from_bounded_latent(value, bounds):
    lower, upper = map(float, bounds)
    return lower + (upper - lower) * expit(value)


def fit_sm_day_joint(
    two_stage, *, block_cycles=6, block_tol=1e-3, maxiter=80,
    sensory_sd_bounds=(1e-3, 30.0), beta_velocity_bounds=(0.0, 3.0),
    sigma_bounds=(1e-3, 15.0), p_switch_bounds=(1e-4, 0.5),
    sensorimotor_latency_bounds_ms=(60.0, 200.0),
    random_sd_bounds=(0.02, 2.0), initial_sensory_sd=1e-3,
):
    """Joint Laplace-EM fit with block random effects.

    Block random effects shift log sensory SD, logit switch probability,
    bounded velocity sensitivity, log motor sigma, and bounded latency.
    Therefore every parameter family fitted independently in the two-stage
    model also varies by block in the joint model. Sensory SD and switching
    retain condition-specific day means.
    """
    if len(two_stage["block_results"]) < 2:
        raise ValueError("At least two retained blocks are needed")
    pairs, blocks = _joint_context(two_stage)
    table = two_stage["parameter_table"]
    c_count, b_count = len(pairs), len(blocks)
    log_sd, switch_logit = np.empty(c_count), np.empty(c_count)
    for c, pair in enumerate(pairs):
        subset = table[
            np.isclose(table.backgroundNoiseLvl, pair[0])
            & np.isclose(table.targetVisibility, pair[1])
        ]
        log_sd[c] = np.mean(np.log(subset.sensory_sd_zero_speed))
        switch_logit[c] = np.mean(logit(np.clip(
            subset.p_switch, *p_switch_bounds
        )))
    by_block = table.groupby("block").first()
    beta_bounds = tuple(map(float, beta_velocity_bounds))
    latency_bounds = tuple(np.asarray(sensorimotor_latency_bounds_ms) / 1000.0)
    beta_latent_values = _to_bounded_latent(
        by_block.beta_velocity_day_scale.to_numpy(), beta_bounds
    )
    beta_latent = float(np.mean(beta_latent_values))
    log_sigma = float(np.mean(np.log(by_block.sigma_motor)))
    latency_latent_values = _to_bounded_latent(
        by_block.sensorimotor_latency_ms.to_numpy() / 1000.0,
        latency_bounds,
    )
    latency_latent = float(np.mean(latency_latent_values))
    theta = np.r_[log_sd, switch_logit, beta_latent, log_sigma, latency_latent]
    # log sensory, logit switch, bounded-beta latent, log sigma,
    # bounded-latency latent
    effects = np.zeros((b_count, 5))
    for b, block in enumerate(blocks):
        subset = table[table.block == block["block"]]
        sd_shift, p_shift = [], []
        for _, row in subset.iterrows():
            c = pairs.index((float(row.backgroundNoiseLvl),
                             float(row.targetVisibility)))
            sd_shift.append(np.log(row.sensory_sd_zero_speed) - log_sd[c])
            p_shift.append(logit(np.clip(row.p_switch, *p_switch_bounds))
                           - switch_logit[c])
        block_summary = subset.iloc[0]
        effects[b] = [
            np.mean(sd_shift),
            np.mean(p_shift),
            float(_to_bounded_latent(
                block_summary.beta_velocity_day_scale, beta_bounds
            ) - beta_latent),
            np.log(block_summary.sigma_motor) - log_sigma,
            float(_to_bounded_latent(
                block_summary.sensorimotor_latency_ms / 1000.0,
                latency_bounds,
            ) - latency_latent),
        ]
    tau = np.clip(np.std(effects, axis=0, ddof=1), *random_sd_bounds)
    fixed_bounds = (
        [tuple(np.log(sensory_sd_bounds))] * c_count
        + [tuple(logit(np.asarray(p_switch_bounds)))] * c_count
        + [(-8.0, 8.0), tuple(np.log(sigma_bounds)), (-8.0, 8.0)]
    )

    def unpack(candidate, effect):
        sd = np.exp(candidate[:c_count] + effect[0])
        p = expit(candidate[c_count:2*c_count] + effect[1])
        beta_value = float(_from_bounded_latent(
            candidate[2*c_count] + effect[2], beta_bounds
        ))
        sigma = float(np.exp(candidate[2*c_count + 1] + effect[3]))
        latency_value = float(_from_bounded_latent(
            candidate[2*c_count + 2] + effect[4], latency_bounds
        ))
        return sd, p, beta_value, sigma, latency_value

    def block_nll(block, candidate, effect):
        sd, p, beta_value, sigma, latency_value = unpack(candidate, effect)
        total, count = 0.0, 0
        config = block["config"]
        for c, dataset in block["datasets"].items():
            evaluated = tid._evaluate_targetidsens(
                dataset, sd[c], beta_value, sigma, p[c], config["process_q"],
                config["median_dt"], initial_sensory_sd, latency_value,
            )
            total += evaluated["nll_per_obs"] * evaluated["n_obs"]
            count += evaluated["n_obs"]
        return total, count

    history, started = [], perf_counter()
    for cycle in range(int(block_cycles)):
        previous = np.r_[theta, effects.ravel(), tau]
        for b, block in enumerate(blocks):
            def random_objective(value):
                nll, _ = block_nll(block, theta, value)
                return nll + 0.5 * np.sum((np.asarray(value) / tau) ** 2)
            result = minimize(
                random_objective, effects[b], method="L-BFGS-B",
                bounds=[(-3, 3)] * 5,
                options={"maxiter": int(maxiter), "ftol": 1e-8},
            )
            effects[b] = result.x
        total_obs = sum(block_nll(block, theta, effects[b])[1]
                        for b, block in enumerate(blocks))
        def fixed_objective(value):
            return sum(block_nll(block, value, effects[b])[0]
                       for b, block in enumerate(blocks)) / total_obs
        result = minimize(
            fixed_objective, theta, method="L-BFGS-B", bounds=fixed_bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-8},
        )
        theta = result.x
        posterior_variance = np.zeros_like(effects)
        for b, block in enumerate(blocks):
            def posterior(value):
                nll, _ = block_nll(block, theta, value)
                return nll + 0.5 * np.sum((np.asarray(value) / tau) ** 2)
            hessian = _numeric_hessian(posterior, effects[b])
            covariance = np.linalg.pinv(
                0.5 * (hessian + hessian.T)
                + np.eye(effects.shape[1]) * 1e-6
            )
            posterior_variance[b] = np.maximum(np.diag(covariance), 0)
        tau = np.clip(np.sqrt(np.mean(
            effects**2 + posterior_variance, axis=0
        )), *random_sd_bounds)
        change = float(np.max(np.abs(np.r_[theta, effects.ravel(), tau] - previous)))
        history.append({
            "cycle": cycle + 1, "nll_per_obs": fixed_objective(theta),
            "max_parameter_change": change,
            "tau_log_sensory": tau[0], "tau_logit_switch": tau[1],
            "tau_beta_latent": tau[2], "tau_log_sigma": tau[3],
            "tau_latency_latent": tau[4],
        })
        print(f"Joint cycle {cycle+1}/{block_cycles}: NLL/obs="
              f"{history[-1]['nll_per_obs']:.4f}, max change={change:.4g}")
        if change < block_tol:
            break

    rows, total, count = [], 0.0, 0
    for b, block in enumerate(blocks):
        sd, p, beta_value, sigma, latency_value = unpack(theta, effects[b])
        value, n_obs = block_nll(block, theta, effects[b])
        total += value; count += n_obs
        for c in block["datasets"]:
            rows.append({
                "block": block["block"], "file": block["file"],
                "backgroundNoiseLvl": pairs[c][0],
                "targetVisibility": pairs[c][1],
                "sensory_sd_zero_speed": sd[c], "p_switch": p[c],
                "beta_velocity": beta_value, "sigma_motor": sigma,
                "sensorimotor_latency_ms": 1000 * latency_value,
                "train_nll_per_obs": value / n_obs,
                "random_log_sensory": effects[b, 0],
                "random_logit_switch": effects[b, 1],
                "random_beta_latent": effects[b, 2],
                "random_log_sigma": effects[b, 3],
                "random_latency_latent": effects[b, 4],
            })
    model = {
        "schema": "targetidsens-day-block-re-laplace-em-v1",
        "two_stage": two_stage, "condition_pairs": pairs,
        "block_parameter_table": pd.DataFrame(rows),
        "fixed_sensory_sd_zero_speed": np.exp(theta[:c_count]),
        "fixed_p_switch": expit(theta[c_count:2*c_count]),
        "fixed_beta_velocity": float(_from_bounded_latent(
            theta[2*c_count], beta_bounds
        )),
        "fixed_sigma_motor": np.exp(theta[2*c_count+1]),
        "fixed_sensorimotor_latency_ms": 1000 * float(_from_bounded_latent(
            theta[2*c_count+2], latency_bounds
        )),
        "block_random_effects": effects,
        "random_effect_sd": {
            "log_sensory": tau[0], "logit_p_switch": tau[1],
            "beta_bounded_latent": tau[2], "log_sigma_motor": tau[3],
            "latency_bounded_latent": tau[4],
        },
        "history": pd.DataFrame(history),
        "train_metrics": {"n_obs": count, "nll_per_obs": total/count},
        "config": {
            "block_cycles": int(block_cycles),
            "block_tol": float(block_tol),
            "maxiter": int(maxiter),
            "random_sd_bounds": tuple(map(float, random_sd_bounds)),
            "beta_velocity_bounds": beta_bounds,
            "sensorimotor_latency_bounds_ms": tuple(map(
                float, sensorimotor_latency_bounds_ms
            )),
        },
        "elapsed_seconds": perf_counter() - started,
    }
    model["comparison_table"] = compare_sm_day_parameters(two_stage, model)
    model["shrinkage_effect_table"] = shrinkage_effect_table(two_stage, model)
    model["shrinkage_table"] = sm_day_shrinkage_table(two_stage, model)
    model["condition_shrinkage_table"] = condition_shrinkage_table(
        two_stage, model
    )
    return model


def fit_sm_day_fixed_effect(
    two_stage, *, maxiter=160, sensory_sd_bounds=(1e-3, 30.0),
    beta_velocity_bounds=(0.0, 3.0), sigma_bounds=(1e-3, 15.0),
    p_switch_bounds=(1e-4, 0.5),
    sensorimotor_latency_bounds_ms=(60.0, 200.0),
    initial_sensory_sd=1e-3, block_effect_bound=5.0,
):
    """Fit block as an unpenalized, sum-to-zero fixed effect."""
    pairs, blocks = _joint_context(two_stage)
    if len(blocks) < 2:
        raise ValueError("At least two blocks are needed for block fixed effects")
    table = two_stage["parameter_table"]
    c_count, b_count = len(pairs), len(blocks)
    beta_bounds = tuple(map(float, beta_velocity_bounds))
    latency_bounds = tuple(np.asarray(sensorimotor_latency_bounds_ms) / 1000.0)
    log_sd, switch_logit = np.empty(c_count), np.empty(c_count)
    for c, pair in enumerate(pairs):
        subset = table[
            np.isclose(table.backgroundNoiseLvl, pair[0])
            & np.isclose(table.targetVisibility, pair[1])
        ]
        log_sd[c] = np.mean(np.log(subset.sensory_sd_zero_speed))
        switch_logit[c] = np.mean(logit(np.clip(
            subset.p_switch, *p_switch_bounds
        )))
    by_block = table.groupby("block").first()
    beta_latent_values = _to_bounded_latent(
        by_block.beta_velocity_day_scale.to_numpy(), beta_bounds
    )
    latency_latent_values = _to_bounded_latent(
        by_block.sensorimotor_latency_ms.to_numpy() / 1000.0,
        latency_bounds,
    )
    beta_latent = float(np.mean(beta_latent_values))
    log_sigma = float(np.mean(np.log(by_block.sigma_motor)))
    latency_latent = float(np.mean(latency_latent_values))
    theta = np.r_[log_sd, switch_logit, beta_latent, log_sigma, latency_latent]

    initial_effects = np.zeros((b_count, 5))
    for b, block in enumerate(blocks):
        subset = table[table.block == block["block"]]
        sd_shift, p_shift = [], []
        for _, row in subset.iterrows():
            c = pairs.index((float(row.backgroundNoiseLvl),
                             float(row.targetVisibility)))
            sd_shift.append(np.log(row.sensory_sd_zero_speed) - log_sd[c])
            p_shift.append(logit(np.clip(row.p_switch, *p_switch_bounds))
                           - switch_logit[c])
        first = subset.iloc[0]
        initial_effects[b] = [
            np.mean(sd_shift), np.mean(p_shift),
            float(_to_bounded_latent(
                first.beta_velocity_day_scale, beta_bounds
            ) - beta_latent),
            np.log(first.sigma_motor) - log_sigma,
            float(_to_bounded_latent(
                first.sensorimotor_latency_ms / 1000.0, latency_bounds
            ) - latency_latent),
        ]
    initial_effects -= initial_effects.mean(axis=0, keepdims=True)
    centered_identity = np.eye(b_count) - np.ones((b_count, b_count)) / b_count
    basis, _, _ = np.linalg.svd(centered_identity)
    basis = basis[:, :b_count - 1]
    coefficients = basis.T @ initial_effects

    fixed_bounds = (
        [tuple(np.log(sensory_sd_bounds))] * c_count
        + [tuple(logit(np.asarray(p_switch_bounds)))] * c_count
        + [(-8.0, 8.0), tuple(np.log(sigma_bounds)), (-8.0, 8.0)]
    )
    coefficient_bounds = [
        (-float(block_effect_bound), float(block_effect_bound))
    ] * coefficients.size
    x0 = np.r_[theta, coefficients.ravel()]
    bounds = fixed_bounds + coefficient_bounds

    def unpack_fixed(candidate):
        fixed = candidate[:2*c_count + 3]
        contrast = candidate[2*c_count + 3:].reshape(b_count - 1, 5)
        return fixed, basis @ contrast

    def block_parameters(fixed, effect):
        sd = np.exp(fixed[:c_count] + effect[0])
        p = expit(fixed[c_count:2*c_count] + effect[1])
        beta = float(_from_bounded_latent(
            fixed[2*c_count] + effect[2], beta_bounds
        ))
        sigma = float(np.exp(fixed[2*c_count + 1] + effect[3]))
        latency = float(_from_bounded_latent(
            fixed[2*c_count + 2] + effect[4], latency_bounds
        ))
        return sd, p, beta, sigma, latency

    def block_nll(block, fixed, effect):
        sd, p, beta, sigma, latency = block_parameters(fixed, effect)
        total, count = 0.0, 0
        config = block["config"]
        for c, dataset in block["datasets"].items():
            evaluated = tid._evaluate_targetidsens(
                dataset, sd[c], beta, sigma, p[c], config["process_q"],
                config["median_dt"], initial_sensory_sd, latency,
            )
            total += evaluated["nll_per_obs"] * evaluated["n_obs"]
            count += evaluated["n_obs"]
        return total, count

    total_obs = sum(
        sum(np.sum(dataset["mask"]) for dataset in block["datasets"].values())
        for block in blocks
    )

    def objective(candidate):
        fixed, effects = unpack_fixed(candidate)
        return sum(
            block_nll(block, fixed, effects[b])[0]
            for b, block in enumerate(blocks)
        ) / max(total_obs, 1)

    started = perf_counter()
    result = minimize(
        objective, x0, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-9},
    )
    fixed, effects = unpack_fixed(result.x)
    rows, total_nll, total_n = [], 0.0, 0
    for b, block in enumerate(blocks):
        sd, p, beta, sigma, latency = block_parameters(fixed, effects[b])
        value, count = block_nll(block, fixed, effects[b])
        total_nll += value
        total_n += count
        for c in block["datasets"]:
            rows.append({
                "block": block["block"], "file": block["file"],
                "backgroundNoiseLvl": pairs[c][0],
                "targetVisibility": pairs[c][1],
                "sensory_sd_zero_speed": sd[c], "p_switch": p[c],
                "beta_velocity": beta, "sigma_motor": sigma,
                "sensorimotor_latency_ms": 1000 * latency,
                "train_nll_per_obs": value / count, "train_n_obs": count,
                "fixed_log_sensory_effect": effects[b, 0],
                "fixed_logit_switch_effect": effects[b, 1],
                "fixed_beta_latent_effect": effects[b, 2],
                "fixed_log_sigma_effect": effects[b, 3],
                "fixed_latency_latent_effect": effects[b, 4],
            })
    model = {
        "schema": "targetidsens-day-block-fixed-effect-v1",
        "two_stage": two_stage, "condition_pairs": pairs,
        "block_parameter_table": pd.DataFrame(rows),
        "day_sensory_sd_zero_speed": np.exp(fixed[:c_count]),
        "day_p_switch": expit(fixed[c_count:2*c_count]),
        "day_beta_velocity": float(_from_bounded_latent(
            fixed[2*c_count], beta_bounds
        )),
        "day_sigma_motor": float(np.exp(fixed[2*c_count+1])),
        "day_sensorimotor_latency_ms": 1000 * float(_from_bounded_latent(
            fixed[2*c_count+2], latency_bounds
        )),
        "block_fixed_effects": effects,
        "train_metrics": {"n_obs": total_n, "nll_per_obs": total_nll/total_n},
        "optimizer": {
            "success": bool(result.success), "message": str(result.message),
            "nfev": int(result.nfev), "nit": int(result.nit),
            "final_objective": float(result.fun),
        },
        "config": {
            "maxiter": int(maxiter), "block_effect_bound": block_effect_bound,
            "beta_velocity_bounds": beta_bounds,
            "sensorimotor_latency_bounds_ms": tuple(map(
                float, sensorimotor_latency_bounds_ms
            )),
        },
        "elapsed_seconds": perf_counter() - started,
    }
    model["comparison_table"] = compare_sm_day_parameters(two_stage, model)
    return model


def plot_sm_day_model_parameters(model, *, title=None):
    """Plot parameters from an independent, fixed-, or random-effect fit."""
    schema = str(model.get("schema", ""))
    if "two-stage" in schema:
        table = model["parameter_table"].copy()
        if "beta_velocity_day_scale" in table:
            table["beta_velocity"] = table["beta_velocity_day_scale"]
        default_title = "Independent block fits"
    else:
        table = model["block_parameter_table"].copy()
        default_title = (
            "Block fixed-effect fit" if "fixed" in schema or "-fe-" in schema
            else "Block random-effect fit"
        )
    conditions = sorted(
        set(zip(table.backgroundNoiseLvl, table.targetVisibility)), key=_pair_key
    )
    condition_index = {condition: index for index, condition in enumerate(conditions)}
    blocks = sorted(table.block.unique())
    colors = dict(zip(
        blocks, plt.cm.viridis(np.linspace(.15, .85, len(blocks)))
    ))
    figure, axes = plt.subplots(1, 5, figsize=(19, 4.2))
    for axis, parameter, label in (
        (axes[0], "sensory_sd_typical_speed", "sensory SD at typical speed"),
        (axes[1], "p_switch", "switch probability / step"),
    ):
        for block, group in table.groupby("block"):
            group = group.copy()
            group["condition_position"] = [
                condition_index[(float(bg), float(vis))]
                for bg, vis in zip(group.backgroundNoiseLvl, group.targetVisibility)
            ]
            group = group.sort_values("condition_position")
            axis.plot(
                group.condition_position, group[parameter], "o-",
                color=colors[block], label=f"block {int(block)}",
            )
        axis.set_xticks(
            np.arange(len(conditions)),
            [f"bg={bg:g}\nvis={vis:g}" for bg, vis in conditions],
        )
        axis.set_ylabel(label)
        axis.set_xlabel("difficulty condition")
        axis.grid(alpha=.2)
    for axis, parameter, label in (
        (axes[2], "beta_velocity", "velocity sensitivity"),
        (axes[3], "sigma_motor", "motor sigma"),
        (axes[4], "sensorimotor_latency_ms", "latency (ms)"),
    ):
        if parameter == "beta_velocity" and "shared-beta" in schema:
            value = float(table[parameter].mean())
            axis.scatter(0, value, s=60, color="#4c78a8")
            axis.set(
                xticks=[0], xticklabels=["shared"], xlim=(-.5, .5),
                ylabel=label,
            )
            axis.grid(axis="y", alpha=.2)
            continue
        summary = table.groupby("block", as_index=False)[parameter].first()
        for _, row in summary.iterrows():
            block = int(row.block)
            axis.scatter(block, row[parameter], s=60, color=colors[block])
        axis.plot(summary.block, summary[parameter], color="0.65", lw=1, zorder=0)
        axis.set_xticks(blocks)
        axis.set_xlabel("block")
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    figure.suptitle(title or default_title)
    figure.tight_layout()
    return figure, axes


def _subset_tid_trial_data(data, rows):
    """Subset every trial-aligned field while preserving scalar metadata."""
    rows = np.asarray(rows, dtype=int)
    n_trials = len(data["trial_idx"])
    output = {}
    for key, value in data.items():
        if (key != "screen_bounds" and isinstance(value, np.ndarray)
                and value.ndim and value.shape[0] == n_trials):
            output[key] = value[rows]
        else:
            output[key] = value
    return output


def _training_two_stage_for_fold(two_stage, fold):
    """Training-only view and initialization for one matched outer fold."""
    fold = int(fold)
    training = dict(two_stage)
    training_results, parameter_rows = [], []
    pooled_scale = two_stage["pooled_speed_scale"]
    for result in two_stage["block_results"]:
        model = result["model"]
        train_rows = np.flatnonzero(np.asarray(model["fold_for_row"]) != fold)
        model_train = dict(model)
        model_train["_data"] = _subset_tid_trial_data(model["_data"], train_rows)
        fold_result = model["fold_results"][fold - 1]
        model_train["full_fits"] = fold_result["condition_fits"]
        result_train = dict(result)
        result_train["model"] = model_train
        training_results.append(result_train)
        local_scale = float(model["config"]["speed_scale"])
        for fit in fold_result["condition_fits"]:
            parameter_rows.append({
                "block": result["block"],
                "file": Path(result["raw_path"]).name,
                "backgroundNoiseLvl": fit["backgroundNoiseLvl"],
                "targetVisibility": fit["targetVisibility"],
                "sensory_sd_typical_speed": _typical_sensory_sd(
                    fit["sensory_sd_zero_speed"],
                    fit["beta_velocity"] * pooled_scale / local_scale,
                ),
                "p_switch": fit["p_switch"],
                "beta_velocity": fit["beta_velocity"],
                "beta_velocity_day_scale": (
                    fit["beta_velocity"] * pooled_scale / local_scale
                ),
                "sigma_motor": fit["sigma_motor"],
                "sensorimotor_latency_ms": fit["sensorimotor_latency_ms"],
                "speed_scale": local_scale,
            })
    training["block_results"] = training_results
    training["parameter_table"] = pd.DataFrame(parameter_rows)
    return training


def _score_random_cv_fold(two_stage, fitted, fold, compare_independent=True):
    """Score one fitted hierarchy and independent fits on identical tests."""
    rows = []
    pooled_scale = two_stage["pooled_speed_scale"]
    for result in two_stage["block_results"]:
        block = result["block"]
        model = result["model"]
        data = dict(model["_data"])
        ratio = float(model["config"]["speed_scale"]) / pooled_scale
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            data[name] = np.asarray(data[name]) * ratio
        fold_result = model["fold_results"][fold - 1]
        random_block = fitted["block_parameter_table"]
        random_block = random_block[random_block.block == block]
        for independent_fit in fold_result["condition_fits"]:
            bg = float(independent_fit["backgroundNoiseLvl"])
            visibility = float(independent_fit["targetVisibility"])
            selected = random_block[
                np.isclose(random_block.backgroundNoiseLvl, bg)
                & np.isclose(random_block.targetVisibility, visibility)
            ]
            if len(selected) != 1:
                raise RuntimeError(
                    f"Could not resolve random-effect parameters for block {block}, "
                    f"bg={bg:g}, vis={visibility:g}"
                )
            random_fit = selected.iloc[0]
            test_rows = np.asarray(independent_fit["test_rows"], dtype=int)
            if not len(test_rows):
                continue
            evaluated = _evaluate_targetidsens_typical(
                tid._targetidsens_subset(data, test_rows),
                random_fit.sensory_sd_typical_speed,
                random_fit.beta_velocity,
                random_fit.sigma_motor,
                random_fit.p_switch,
                model["config"]["process_q"],
                model["config"]["median_dt"],
                model["config"]["initial_sensory_sd"],
                random_fit.sensorimotor_latency_ms / 1000.0,
            )
            random_n = int(evaluated["n_obs"])
            independent_nll_sum = np.nan
            if compare_independent:
                independent_n = int(independent_fit["test_n_obs"])
                if independent_n != random_n:
                    raise RuntimeError(
                        "Matched CV methods scored different observation counts"
                    )
                independent_nll_sum = (
                    independent_fit["test_nll_per_obs"] * independent_n
                )
            rows.append({
                "fold": fold, "block": block,
                "backgroundNoiseLvl": bg,
                "targetVisibility": visibility,
                "n_obs": random_n,
                "independent_nll_sum": independent_nll_sum,
                "random_effect_nll_sum": evaluated["nll_per_obs"] * random_n,
            })
    return pd.DataFrame(rows)


def _fit_sm_day_random_cv_fold(
    two_stage, fold, block_cycles, block_tol, maxiter, compare_independent,
):
    training = _training_two_stage_for_fold(two_stage, fold)
    fitted = fit_sm_day_joint(
        training, block_cycles=block_cycles, block_tol=block_tol,
        maxiter=maxiter,
    )
    scores = _score_random_cv_fold(
        two_stage, fitted, fold, compare_independent=compare_independent
    )
    return {
        "fold": int(fold),
        "scores": scores,
        "block_parameter_table": fitted["block_parameter_table"].copy(),
        "history": fitted["history"].copy(),
        "random_effect_sd": dict(fitted["random_effect_sd"]),
        "converged": bool(
            fitted["history"].iloc[-1].max_parameter_change <= block_tol
        ),
    }


def fit_sm_day_random_effect_cv(
    two_stage, *, block_cycles=15, block_tol=1e-3, maxiter=80, n_jobs=1,
    compare_independent=True,
):
    """Matched trial CV for independent versus block-random-effect models."""
    if two_stage.get("pooled_condition_support", False):
        compare_independent = False
    n_folds = int(two_stage["config"]["n_folds"])
    folds = list(range(1, n_folds + 1))
    print(f"Random-effect CV folds: 0/{n_folds} finished")
    if int(n_jobs) == 1:
        results = []
        for fold in folds:
            results.append(_fit_sm_day_random_cv_fold(
                two_stage, fold, block_cycles, block_tol, maxiter,
                bool(compare_independent),
            ))
            print(f"Random-effect CV folds: {fold}/{n_folds} finished")
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel CV requires joblib") from exc
        results = Parallel(n_jobs=int(n_jobs), verbose=10)(
            delayed(_fit_sm_day_random_cv_fold)(
                two_stage, fold, block_cycles, block_tol, maxiter,
                bool(compare_independent),
            )
            for fold in folds
        )
        results.sort(key=lambda value: value["fold"])
    scores = pd.concat([result["scores"] for result in results], ignore_index=True)

    def summarize(group):
        n_obs = int(group.n_obs.sum())
        independent = (
            float(group.independent_nll_sum.sum() / n_obs)
            if bool(compare_independent) else np.nan
        )
        random = float(group.random_effect_nll_sum.sum() / n_obs)
        return pd.Series({
            "n_obs": n_obs,
            "independent_cv_nll_per_obs": independent,
            "random_effect_cv_nll_per_obs": random,
            "random_effect_nll_advantage": independent - random,
        })

    by_block = scores.groupby("block").apply(
        summarize, include_groups=False
    ).reset_index()
    aggregate = summarize(scores).to_frame().T
    aggregate.insert(0, "block", "all")
    convergence = pd.DataFrame([
        {
            "fold": result["fold"], "converged": result["converged"],
            "cycles": len(result["history"]),
            "final_max_parameter_change": float(
                result["history"].iloc[-1].max_parameter_change
            ),
        }
        for result in results
    ])
    return {
        "schema": "targetidsens-day-random-effect-matched-cv-shared-beta-v2",
        "fold_results": results,
        "scores": scores,
        "comparison_by_block": by_block,
        "comparison_aggregate": aggregate,
        "convergence": convergence,
        "includes_independent_comparison": bool(compare_independent),
        "config": {
            "n_folds": n_folds, "block_cycles": int(block_cycles),
            "block_tol": float(block_tol), "maxiter": int(maxiter),
            "n_jobs": int(n_jobs),
            "shared_beta_velocity": True,
        },
    }


def plot_sm_day_random_effect_cv(cv_result):
    """Plot paired held-out NLL and random-effect advantage by block."""
    table = cv_result["comparison_by_block"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(table))
    width = .36
    axes[0].bar(
        x-width/2, table.independent_cv_nll_per_obs, width,
        label="independent",
    )
    axes[0].bar(
        x+width/2, table.random_effect_cv_nll_per_obs, width,
        label="random effects",
    )
    axes[0].set_xticks(x, [f"block {int(value)}" for value in table.block])
    axes[0].set_ylabel("held-out NLL / observation")
    axes[0].legend(frameon=False)
    colors = ["#4c78a8" if value >= 0 else "#e45756"
              for value in table.random_effect_nll_advantage]
    axes[1].bar(x, table.random_effect_nll_advantage, color=colors)
    axes[1].axhline(0, color="0.3", lw=1)
    axes[1].set_xticks(x, [f"block {int(value)}" for value in table.block])
    axes[1].set_ylabel("independent NLL − random-effect NLL")
    axes[1].set_title("positive = random effects predict better")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    figure.suptitle("Matched held-out trial comparison")
    figure.tight_layout()
    return figure, axes


def _monotonic_plot_time(time, step=None, fallback_dt=None):
    """Repair legacy padded-step timestamps for plotting only."""
    time = np.asarray(time, dtype=float).copy()
    if time.ndim != 1:
        raise ValueError("time must be one-dimensional")
    if not len(time):
        return time
    if step is None:
        step = np.arange(len(time), dtype=float)
    else:
        step = np.asarray(step, dtype=float)
        if step.shape != time.shape:
            step = np.arange(len(time), dtype=float)
    positive_differences = np.diff(time)
    positive_differences = positive_differences[
        np.isfinite(positive_differences) & (positive_differences > 0)
    ]
    dt = float(fallback_dt) if fallback_dt is not None else np.nan
    if not np.isfinite(dt) or dt <= 0:
        dt = (
            float(np.median(positive_differences))
            if len(positive_differences) else 1.0
        )
    if not np.isfinite(time[0]):
        time[0] = 0.0
    for index in range(1, len(time)):
        if np.isfinite(time[index]) and time[index] > time[index - 1]:
            continue
        step_delta = step[index] - step[index - 1]
        if not np.isfinite(step_delta) or step_delta <= 0:
            step_delta = 1.0
        time[index] = time[index - 1] + dt * step_delta
    return time


def _plot_trial_reward_peak(axes, data, row, *, show=True):
    """Mark a trial's known reward coordinates in the existing plot units.

    Missing metadata never implies a centre at zero. The reward centre is
    converted with targets/gaze when data are loaded, not again here.
    """
    centers = data.get("reward_center")
    if not show or centers is None:
        return []
    centers = np.asarray(centers, dtype=float)
    if (centers.ndim != 2 or centers.shape[1] != 2
            or row < 0 or row >= len(centers)
            or not np.all(np.isfinite(centers[row]))):
        return []
    return [
        axis.axhline(coordinate, color="#009E73", ls="--", lw=1.3,
                     alpha=.9, label="Reward peak", zorder=1)
        for axis, coordinate in zip(axes, centers[row])
    ]


def explore_sm_day_random_effect_cv_trial(
    two_stage, random_cv, *, block=None, trial_no=None, show_reward_peak=False,
):
    """Interactively compare matched held-out independent and RE predictions."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise RuntimeError(
            "The interactive explorer requires ipywidgets."
        ) from exc
    if not str(random_cv.get("schema", "")).startswith(
        "targetidsens-day-random-effect-matched-cv-"
    ):
        raise TypeError("random_cv must come from fit_sm_day_random_effect_cv")
    show_independent = bool(random_cv.get(
        "includes_independent_comparison", True
    ))

    block_results = {
        int(result["block"]): result for result in two_stage["block_results"]
    }
    blocks = sorted(block_results)
    if not blocks:
        raise ValueError("No fitted blocks are available")
    block = blocks[0] if block is None else int(block)
    if block not in block_results:
        raise ValueError(f"Block {block} is not available")

    def trial_options(selected_block):
        model = block_results[int(selected_block)]["model"]
        data = model["_data"]
        options = []
        for row, number in enumerate(np.asarray(model["trial_idx"], dtype=int)):
            options.append((
                f"Trial {number}: bg={float(data['background'][row]):g}, "
                f"vis={float(data['visibility'][row]):g}",
                int(number),
            ))
        return options

    initial_options = trial_options(block)
    available = [value for _, value in initial_options]
    if trial_no is None or int(trial_no) not in available:
        trial_no = available[0]
    block_widget = widgets.Dropdown(
        options=[(f"Block {value}", value) for value in blocks],
        value=block, description="Block:",
        layout=widgets.Layout(width="190px"),
    )
    trial_widget = widgets.Dropdown(
        options=initial_options, value=int(trial_no), description="Trial:",
        layout=widgets.Layout(width="460px"),
    )
    state_widget = widgets.Dropdown(
        options=[
            ("Smoothed", "smoothed"),
            ("Filtered", "filtered"),
            ("Predictive", "predictive"),
        ],
        value="smoothed", description="States:",
        layout=widgets.Layout(width="240px"),
    )
    show_random_prediction_widget = widgets.Checkbox(
        value=True, description="Show random-effects gaze prediction",
        indent=False, layout=widgets.Layout(width="290px"),
    )
    show_independent_prediction_widget = widgets.Checkbox(
        value=True, description="Show independent gaze prediction",
        indent=False, layout=widgets.Layout(width="270px"),
    )
    show_reward_peak_widget = widgets.Checkbox(
        value=bool(show_reward_peak), description="Show reward peak",
        indent=False, layout=widgets.Layout(width="180px"),
    )
    output = widgets.Output()

    def resolve(selected_block, selected_trial):
        result = block_results[int(selected_block)]
        model = result["model"]
        data = model["_data"]
        matches = np.flatnonzero(
            np.asarray(model["trial_idx"], dtype=int) == int(selected_trial)
        )
        if len(matches) != 1:
            raise RuntimeError("Selected trial could not be resolved uniquely")
        row = int(matches[0])
        fold = int(model["fold_for_row"][row])
        bg = float(data["background"][row])
        visibility = float(data["visibility"][row])
        fold_result = next(
            value for value in model["fold_results"]
            if int(value["fold"]) == fold
        )
        independent = next(
            fit for fit in fold_result["condition_fits"]
            if np.isclose(float(fit["backgroundNoiseLvl"]), bg)
            and np.isclose(float(fit["targetVisibility"]), visibility)
        )
        random_fold = next(
            value for value in random_cv["fold_results"]
            if int(value["fold"]) == fold
        )
        table = random_fold["block_parameter_table"]
        selected = table[
            (table.block.astype(int) == int(selected_block))
            & np.isclose(table.backgroundNoiseLvl, bg)
            & np.isclose(table.targetVisibility, visibility)
        ]
        if len(selected) != 1:
            raise RuntimeError("Random-effect trial parameters are ambiguous")
        return model, data, row, fold, bg, visibility, independent, selected.iloc[0]

    def evaluate(data, row, fit, config, *, random_effect=False):
        evaluation_data = dict(data)
        if random_effect:
            ratio = float(config["speed_scale"]) / float(
                two_stage["pooled_speed_scale"]
            )
            for name in (
                "sensory_speed_normalized_1", "sensory_speed_normalized_2",
            ):
                evaluation_data[name] = np.asarray(data[name]) * ratio
        subset = tid._targetidsens_subset(evaluation_data, [row])
        arguments = (
            subset, float(fit["beta_velocity"]), float(fit["sigma_motor"]),
            float(fit["p_switch"]), config["process_q"],
            config["median_dt"], config["initial_sensory_sd"],
            float(fit["sensorimotor_latency_ms"]) / 1000.0,
        )
        if random_effect:
            return _evaluate_targetidsens_typical(
                arguments[0], float(fit["sensory_sd_typical_speed"]),
                *arguments[1:], return_posterior=True,
            )
        return tid._evaluate_targetidsens(
            arguments[0], float(fit["sensory_sd_zero_speed"]),
            *arguments[1:], return_posterior=True,
        )

    def prediction(evaluated, state):
        key = {"smoothed": "gamma", "filtered": "filtered",
               "predictive": "predictive"}[state]
        p_left = np.asarray(evaluated[key][0, :, 0], dtype=float).copy()
        means = np.asarray(evaluated["mu"][0], dtype=float)
        predicted = (
            p_left[:, None] * means[:, 0, :]
            + (1.0 - p_left[:, None]) * means[:, 1, :]
        )
        return p_left, predicted

    def draw(
        selected_block, selected_trial, state,
        show_random_prediction, show_independent_prediction,
    ):
        (model, data, row, fold, bg, visibility,
         independent_fit, random_fit) = resolve(selected_block, selected_trial)
        random_eval = evaluate(
            data, row, random_fit, model["config"], random_effect=True
        )
        independent_p = independent_prediction = None
        if show_independent:
            independent_eval = evaluate(
                data, row, independent_fit, model["config"]
            )
            independent_p, independent_prediction = prediction(
                independent_eval, state
            )
        random_p, random_prediction = prediction(random_eval, state)
        valid = np.asarray(
            data.get("gaze_available", data["mask"])[row], dtype=bool
        )
        if show_independent:
            independent_p[~valid] = np.nan
            independent_prediction[~valid] = np.nan
        random_p[~valid] = np.nan
        random_prediction[~valid] = np.nan
        step_data = data.get("step")
        step = None if step_data is None else np.asarray(step_data[row])
        t = _monotonic_plot_time(
            data["t_rel"][row], step, model["config"]["median_dt"]
        )
        left = np.asarray(data["x1"][row])
        right = np.asarray(data["x2"][row])
        gaze = np.asarray(data["gaze"][row])
        figure, axes = plt.subplots(
            3, 1, figsize=(12, 8), sharex=True, constrained_layout=True,
            gridspec_kw={"height_ratios": (1, 1, .65)},
        )
        for axis, component, label in zip(axes[:2], (0, 1), ("x", "y")):
            axis.plot(t, left[:, component], color="tab:orange", label="TLeft")
            axis.plot(t, right[:, component], color="tab:blue", label="TRight")
            axis.plot(t, gaze[:, component], color="black",
                      label="Gaze")
            if show_independent and show_independent_prediction:
                axis.plot(t, independent_prediction[:, component], "--",
                          color="#7b3294", lw=2, label="Independent CV")
            if show_random_prediction:
                axis.plot(t, random_prediction[:, component], ":",
                          color="#d01c8b", lw=2.4,
                          label="Random-effects CV")
            axis.set_ylabel(f"{label} ({model['position_unit']})")
            axis.grid(alpha=.2)
        _plot_trial_reward_peak(
            axes[:2], data, row, show=show_reward_peak_widget.value
        )
        axes[0].legend(ncol=5, frameon=False, fontsize=8,
                       loc="upper center")
        if show_independent:
            axes[2].plot(t, independent_p, "--", color="#7b3294", lw=2,
                         label="Independent CV")
        axes[2].plot(t, random_p, ":", color="#d01c8b", lw=2.4,
                     label="Random-effects CV")
        axes[2].axhline(.5, color=".5", ls="--", lw=1)
        axes[2].set(xlabel="Time from trial start (s)", ylabel="P(TLeft)",
                    ylim=(-.02, 1.02))
        axes[2].grid(alpha=.2)
        independent_text = ""
        if show_independent:
            independent_text = (
                "independent: typical-speed sensory SD="
                f"{_typical_sensory_sd(independent_fit['sensory_sd_zero_speed'], independent_fit['beta_velocity'] * float(model['config']['speed_scale']) / float(two_stage['pooled_speed_scale'])):.3f}, "
                f"beta={float(independent_fit['beta_velocity']):.3f}, "
                f"p_switch={float(independent_fit['p_switch']):.4f}; "
            )
        figure.suptitle(
            f"Held-out trial {selected_trial}, block {selected_block}, fold {fold}; "
            f"bg={bg:g}, vis={visibility:g}; {state} states\n"
            f"{independent_text}"
            f"random effects: typical-speed sensory SD="
            f"{float(random_fit.sensory_sd_typical_speed):.3f}, "
            f"beta={float(random_fit.beta_velocity):.3f}, "
            f"p_switch={float(random_fit.p_switch):.4f}"
        )
        plt.show()
        plt.close(figure)

    def render(change=None):
        with output:
            clear_output(wait=True)
            draw(
                block_widget.value, trial_widget.value, state_widget.value,
                show_random_prediction_widget.value,
                show_independent_prediction_widget.value,
            )

    def change_block(change):
        if change["name"] != "value":
            return
        options = trial_options(change["new"])
        trial_widget.options = options
        trial_widget.value = options[0][1]
        render()

    block_widget.observe(change_block, names="value")
    trial_widget.observe(render, names="value")
    state_widget.observe(render, names="value")
    show_random_prediction_widget.observe(render, names="value")
    show_independent_prediction_widget.observe(render, names="value")
    show_reward_peak_widget.observe(render, names="value")
    prediction_controls = [show_random_prediction_widget]
    if show_independent:
        prediction_controls.append(show_independent_prediction_widget)
    interface = widgets.VBox([
        widgets.HBox([block_widget, trial_widget, state_widget]),
        widgets.HBox([*prediction_controls, show_reward_peak_widget]), output,
    ])
    display(interface)
    render()
    return interface


def _sm_day_random_cv_prediction_rows(two_stage, random_cv, hard_threshold):
    """Create time-point rows from matched held-out random-effect fits."""
    day_data = two_stage["day_data"]
    animal = str(day_data["animal"])
    date = str(day_data["date"])
    output = []
    for result in two_stage["block_results"]:
        block = int(result["block"])
        model = result["model"]
        data = model["_data"]
        evaluation_data = dict(data)
        ratio = float(model["config"]["speed_scale"]) / float(
            two_stage["pooled_speed_scale"]
        )
        for name in (
            "sensory_speed_normalized_1", "sensory_speed_normalized_2",
        ):
            evaluation_data[name] = np.asarray(data[name]) * ratio
        reward_center = data.get("reward_center")
        for independent_fold in model["fold_results"]:
            fold = int(independent_fold["fold"])
            random_fold = next(
                value for value in random_cv["fold_results"]
                if int(value["fold"]) == fold
            )
            random_table = random_fold["block_parameter_table"]
            for independent_fit in independent_fold["condition_fits"]:
                bg = float(independent_fit["backgroundNoiseLvl"])
                visibility = float(independent_fit["targetVisibility"])
                selected = random_table[
                    (random_table.block.astype(int) == block)
                    & np.isclose(random_table.backgroundNoiseLvl, bg)
                    & np.isclose(random_table.targetVisibility, visibility)
                ]
                if len(selected) != 1:
                    raise RuntimeError(
                        "Could not resolve one random-effect parameter row for "
                        f"block {block}, fold {fold}, bg={bg:g}, vis={visibility:g}"
                    )
                fit = selected.iloc[0]
                rows = np.asarray(independent_fit["test_rows"], dtype=int)
                if not len(rows):
                    continue
                evaluated = _evaluate_targetidsens_typical(
                    tid._targetidsens_subset(evaluation_data, rows),
                    float(fit.sensory_sd_typical_speed),
                    float(fit.beta_velocity),
                    float(fit.sigma_motor),
                    float(fit.p_switch),
                    model["config"]["process_q"],
                    model["config"]["median_dt"],
                    model["config"]["initial_sensory_sd"],
                    float(fit.sensorimotor_latency_ms) / 1000.0,
                    return_posterior=True,
                )
                predictive = evaluated["predictive"][:, :, 0]
                filtered = evaluated["filtered"][:, :, 0]
                smoothed = evaluated["gamma"][:, :, 0]
                effective_gain = evaluated["effective_gain"]
                valid = evaluated["score_mask"] & np.isfinite(smoothed)
                if reward_center is None:
                    p_closer = np.full(smoothed.shape, np.nan)
                else:
                    centers = np.asarray(reward_center)[rows]
                    distance_left = np.linalg.norm(
                        np.asarray(data["x1"])[rows] - centers[:, None, :], axis=2
                    )
                    distance_right = np.linalg.norm(
                        np.asarray(data["x2"])[rows] - centers[:, None, :], axis=2
                    )
                    p_closer = np.where(
                        distance_left <= distance_right,
                        smoothed, 1.0 - smoothed,
                    )
                    p_closer[
                        ~np.isfinite(distance_left) | ~np.isfinite(distance_right)
                    ] = np.nan
                hard_left = tid._hard_state(smoothed, hard_threshold)
                hard_closer = tid._hard_state(p_closer, hard_threshold)
                for local_row, time_index in zip(*np.where(valid)):
                    original_row = int(rows[local_row])
                    source_blocks = data.get("source_block")
                    output_block = (
                        block if source_blocks is None
                        else int(np.asarray(source_blocks)[original_row])
                    )
                    output.append({
                        "animal": animal,
                        "date": date,
                        "block": output_block,
                        "trial_no": int(data["trial_idx"][original_row]),
                        "step": data["step"][original_row, time_index],
                        "time_sec": data["t_rel"][original_row, time_index],
                        "fold": fold,
                        "condition": int(independent_fit["condition_index"]),
                        "backgroundNoiseLvl": bg,
                        "targetVisibility": visibility,
                        "predictive_pTLeft": predictive[local_row, time_index],
                        "filtered_pTLeft": filtered[local_row, time_index],
                        "smoothed_pTLeft": smoothed[local_row, time_index],
                        "pTLeft": smoothed[local_row, time_index],
                        "pCloser": p_closer[local_row, time_index],
                        "p_reward_nearest": p_closer[local_row, time_index],
                        "effective_K": effective_gain[local_row, time_index],
                        "hardTLeft": hard_left[local_row, time_index],
                        "hardCloser": hard_closer[local_row, time_index],
                    })
    return pd.DataFrame(output)


def _available_sm_day_paths(fit_dir, prediction_dir, stem, overwrite):
    suffix = ""
    version = 1
    while True:
        fit_path = fit_dir / f"{stem}{suffix}.joblib"
        prediction_path = prediction_dir / f"{stem}{suffix}_predictions.csv"
        if overwrite or (not fit_path.exists() and not prediction_path.exists()):
            return fit_path, prediction_path
        version += 1
        suffix = f"_v{version:02d}"


def prediction_coverage_audit(day_data, predictions):
    """Count usable input trials represented in an exported prediction table."""
    expected = set()
    for block in day_data["blocks"]:
        data = block["data"]
        trial_ids = data["trial_idx"]
        source = data.get("source_block")
        source_ids = np.full(len(trial_ids), int(block["block"])) if source is None else np.asarray(source)
        expected.update((int(source_id), int(trial)) for source_id, trial in zip(source_ids, trial_ids))
    observed = (set(zip(predictions.block.astype(int), predictions.trial_no.astype(int)))
                if not predictions.empty else set())
    missing = sorted(expected - observed)
    return dict(expected_usable_trials=len(expected), covered_usable_trials=len(expected & observed),
                missing_usable_trials=len(missing),
                missing_trial_keys=[dict(block=block, trial_no=trial) for block, trial in missing])


def save_sm_day_random_effect_cv(
    two_stage, random_cv, save_path=None, *, compress=3,
    hard_threshold=0.9, overwrite=False, no_background_result=None,
):
    """Save the matched day fit and its held-out random-effect predictions."""
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Saving the day fit requires joblib") from exc
    if not str(random_cv.get("schema", "")).startswith(
        "targetidsens-day-random-effect-matched-cv-"
    ):
        raise TypeError("random_cv must come from fit_sm_day_random_effect_cv")
    root = DEFAULT_TIDSM_ROOT if save_path is None else Path(save_path)
    root = root.expanduser().resolve()
    fit_dir, prediction_dir = root / "fits", root / "preds"
    fit_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    day_data = two_stage["day_data"]
    animal = str(day_data["animal"]).lower()
    date = str(day_data["date"])
    stem = f"{animal}_{date}_targetidsens_random_effect_cv"
    fit_path, prediction_path = _available_sm_day_paths(
        fit_dir, prediction_dir, stem, bool(overwrite)
    )
    artifact = {
        "schema": "targetidsens-day-random-effect-cv-export-v1",
        "animal": animal,
        "date": date,
        "two_stage": two_stage,
        "random_cv": random_cv,
        "hard_threshold": float(hard_threshold),
        "includes_independent_comparison": bool(random_cv.get(
            "includes_independent_comparison", True
        )),
        "no_background": no_background_result,
    }
    predictions = _sm_day_random_cv_prediction_rows(
        two_stage, random_cv, float(hard_threshold)
    )
    artifact["prediction_coverage"] = prediction_coverage_audit(day_data, predictions)
    joblib.dump(artifact, fit_path, compress=int(compress))
    predictions["fit_scope"] = "background"
    if no_background_result is not None and no_background_result.get(
        "condition_results"
    ):
        import no_background
        predictions = pd.concat([
            predictions,
            no_background.sm_prediction_rows(
                no_background_result, float(hard_threshold)
            ),
        ], ignore_index=True, sort=False)
    predictions.to_csv(prediction_path, index=False)
    print(f"Saved day targetIDsens CV fit: {fit_path}")
    print(f"Saved held-out random-effect predictions: {prediction_path}")
    return {"fit": fit_path, "predictions": prediction_path}


def load_sm_day_fit(path):
    """Load an artifact written by save_sm_day_random_effect_cv."""
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Loading the day fit requires joblib") from exc
    artifact = joblib.load(Path(path).expanduser().resolve())
    if artifact.get("schema") != "targetidsens-day-random-effect-cv-export-v1":
        raise TypeError("This is not a saved day targetIDsens CV artifact")
    return artifact


def compare_sm_day_fit_methods(two_stage, *, fixed_effect=None, random_effect=None):
    """Compare same-data training fit; only independent CV is available yet."""
    base = two_stage["parameter_table"]
    rows = []
    for block, group in base.groupby("block"):
        rows.append({
            "block": int(block),
            "independent_train_nll_per_obs": float(np.average(
                group.train_nll_per_obs, weights=group.train_n_obs
            )),
            "independent_cv_nll_per_obs": float(group.cv_nll_per_obs.iloc[0]),
        })
    output = pd.DataFrame(rows)
    for name, model in (("fixed_effect", fixed_effect),
                        ("random_effect", random_effect)):
        if model is None:
            continue
        values = model["block_parameter_table"].groupby("block")[
            "train_nll_per_obs"
        ].first().rename(f"{name}_train_nll_per_obs")
        output = output.merge(values, on="block", how="left")
    return output


def fixed_effect_block_parameter_table(fixed_effect):
    """One row per block with actual parameters and interpretable offsets."""
    table = fixed_effect["block_parameter_table"]
    rows = []
    for block, group in table.groupby("block", sort=True):
        first = group.iloc[0]
        switch_offset = first.get(
            "fixed_log_switch_rate_effect",
            first.get("fixed_logit_switch_effect", np.nan),
        )
        rows.append({
            "block": int(block),
            "file": first["file"],
            "sensory_log_offset": first["fixed_log_sensory_effect"],
            "sensory_multiplier": np.exp(first["fixed_log_sensory_effect"]),
            "switch_log_rate_offset": switch_offset,
            "switch_rate_multiplier": np.exp(switch_offset),
            "beta_velocity": first["beta_velocity"],
            "beta_latent_offset": first["fixed_beta_latent_effect"],
            "sigma_motor": first["sigma_motor"],
            "sigma_log_offset": first["fixed_log_sigma_effect"],
            "sigma_multiplier": np.exp(first["fixed_log_sigma_effect"]),
            "sensorimotor_latency_ms": first["sensorimotor_latency_ms"],
            "latency_latent_offset": first["fixed_latency_latent_effect"],
            "train_nll_per_obs": first["train_nll_per_obs"],
        })
    return pd.DataFrame(rows)


def fixed_effect_condition_parameter_table(fixed_effect):
    """Block-by-condition sensory and switching estimates."""
    columns = [
        "block", "backgroundNoiseLvl", "targetVisibility",
        "sensory_sd_typical_speed", "p_switch",
    ]
    return fixed_effect["block_parameter_table"][columns].sort_values(
        ["block", "backgroundNoiseLvl", "targetVisibility"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def plot_sm_day_fixed_effect_comparison(two_stage, fixed_effect):
    """Plot independent versus additive block-fixed-effect estimates."""
    table = fixed_effect.get("comparison_table")
    if table is None:
        table = compare_sm_day_parameters(two_stage, fixed_effect)
    specs = [
        ("sensory_sd_typical_speed", "typical-speed sensory SD", True),
        ("p_switch", "switch probability", True),
        ("beta_velocity", "velocity sensitivity", False),
        ("sigma_motor", "motor sigma", False),
        ("sensorimotor_latency_ms", "latency (ms)", False),
    ]
    blocks = sorted(table["block"].unique())
    colors = dict(zip(
        blocks, plt.cm.viridis(np.linspace(.15, .85, len(blocks)))
    ))
    conditions = sorted(
        set(zip(table.backgroundNoiseLvl, table.targetVisibility)),
        key=_pair_key,
    )
    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    marker_for = {
        condition: markers[index % len(markers)]
        for index, condition in enumerate(conditions)
    }
    figure, axes = plt.subplots(1, len(specs), figsize=(19, 4.2))
    for axis, (parameter, title, condition_specific) in zip(axes, specs):
        local = table if condition_specific else table.drop_duplicates("block")
        x = local[f"two_stage_{parameter}"].to_numpy(dtype=float)
        y = local[f"joint_{parameter}"].to_numpy(dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        lower = float(np.min(np.r_[x[finite], y[finite]]))
        upper = float(np.max(np.r_[x[finite], y[finite]]))
        padding = max((upper - lower) * .08, max(abs(lower), abs(upper), 1) * .01)
        axis.plot(
            [lower-padding, upper+padding], [lower-padding, upper+padding],
            color="0.45", ls="--", lw=1, zorder=0,
        )
        for _, row in local.iterrows():
            condition = (
                float(row.backgroundNoiseLvl), float(row.targetVisibility)
            )
            axis.scatter(
                row[f"two_stage_{parameter}"], row[f"joint_{parameter}"],
                color=colors[int(row.block)],
                marker=marker_for[condition] if condition_specific else "o",
                s=52, edgecolor="white", linewidth=.5,
            )
        axis.set_xlim(lower-padding, upper+padding)
        axis.set_ylim(lower-padding, upper+padding)
        axis.set_title(title)
        axis.set_xlabel("independent block fit")
        axis.set_ylabel("fixed-effect fit")
        axis.grid(alpha=.2)
    block_handles = [
        plt.Line2D([], [], marker="o", ls="", color=colors[block],
                   label=f"block {block}")
        for block in blocks
    ]
    condition_handles = [
        plt.Line2D([], [], marker=marker_for[condition], ls="", color="0.3",
                   label=_label(condition))
        for condition in conditions
    ]
    axes[-1].legend(
        handles=block_handles + condition_handles,
        frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left",
        fontsize=8,
    )
    figure.suptitle(
        "Independent estimates versus additive block fixed effects\n"
        "identity line = unchanged estimate"
    )
    figure.tight_layout()
    return figure, axes


# ---------------------------------------------------------------------------
# Calibrated day models
# These definitions intentionally supersede the earlier exploratory versions:
# Motor sigma and latency are fixed from pooled one-target trials. The
# velocity slope is shared across blocks; block heterogeneity enters through
# typical-speed sensory uncertainty and switching.


def _calibrated_day_setup(two_stage, sensory_sd_bounds, p_switch_bounds):
    calibration = two_stage.get("calibration")
    if calibration is None:
        raise ValueError(
            "Fit and pass one_target_calibration to fit_sm_day_two_stage first"
        )
    pairs, blocks = _joint_context(two_stage)
    table = two_stage["parameter_table"]
    c_count = len(pairs)
    dt_by_block = {
        int(block["block"]): float(block["config"]["median_dt"])
        for block in blocks
    }
    reference_dt = float(np.median(list(dt_by_block.values())))
    log_sd, switch_log_rate = np.empty(c_count), np.empty(c_count)
    for c, pair in enumerate(pairs):
        subset = table[
            np.isclose(table.backgroundNoiseLvl, pair[0])
            & np.isclose(table.targetVisibility, pair[1])
        ]
        log_sd[c] = np.mean(np.log(np.clip(
            subset.sensory_sd_typical_speed, *sensory_sd_bounds
        )))
        switch_log_rate[c] = np.mean([
            float(tid._switch_probability_to_log_rate(
                np.clip(row.p_switch, *p_switch_bounds),
                dt_by_block[int(row.block)],
            ))
            for _, row in subset.iterrows()
        ])
    block_beta = (
        table.groupby("block").first()["beta_velocity_day_scale"]
        .reindex([block["block"] for block in blocks])
        .to_numpy(dtype=float)
    )
    constants = {
        "sigma_motor": float(calibration["sigma_motor"]),
        "sensorimotor_latency_seconds": (
            float(calibration["sensorimotor_latency_ms"]) / 1000.0
        ),
        "switch_reference_dt": reference_dt,
    }
    return (
        pairs, blocks, table, np.r_[log_sd, switch_log_rate, block_beta], constants
    )


def _calibrated_block_nll(
    block, log_sd, switch_log_rate, effect, beta_velocity, constants,
    initial_sensory_sd
):
    sd = np.exp(log_sd + effect[0])
    total, count = 0.0, 0
    config = block["config"]
    switch_rate = np.exp(switch_log_rate + effect[1])
    p = tid._switch_log_rate_to_probability(
        switch_log_rate + effect[1], config["median_dt"]
    )
    for c, dataset in block["datasets"].items():
        evaluated = _evaluate_targetidsens_typical(
            dataset, sd[c], beta_velocity,
            constants["sigma_motor"], p[c], config["process_q"],
            config["median_dt"], initial_sensory_sd,
            constants["sensorimotor_latency_seconds"],
        )
        total += evaluated["nll_per_obs"] * evaluated["n_obs"]
        count += evaluated["n_obs"]
    return total, count, sd, p, switch_rate


def fit_sm_day_joint(
    two_stage, *, block_cycles=8, block_tol=1e-3, maxiter=80,
    sensory_sd_bounds=(1e-3, 30.0), p_switch_bounds=(1e-4, 0.5),
    beta_velocity_bounds=(0.0, 3.0),
    random_sd_bounds=(0.02, 2.0), initial_sensory_sd=1e-3, **_ignored,
):
    """Random log-sensory/log-switch-rate effects and one shared velocity slope."""
    pairs, blocks, table, theta, constants = _calibrated_day_setup(
        two_stage, sensory_sd_bounds, p_switch_bounds
    )
    c_count, b_count = len(pairs), len(blocks)
    if b_count < 2:
        raise ValueError("At least two blocks are needed")
    beta_bounds = tuple(map(float, beta_velocity_bounds))
    beta_latents = _to_bounded_latent(theta[2*c_count:], beta_bounds)
    beta_latent = float(np.mean(beta_latents))
    theta = np.r_[theta[:2*c_count], beta_latent]
    effects = np.zeros((b_count, 2))
    for b, block in enumerate(blocks):
        subset = table[table.block == block["block"]]
        sd_shift, p_shift = [], []
        for _, row in subset.iterrows():
            c = pairs.index((float(row.backgroundNoiseLvl),
                             float(row.targetVisibility)))
            sd_shift.append(np.log(row.sensory_sd_typical_speed) - theta[c])
            p_shift.append(float(tid._switch_probability_to_log_rate(
                np.clip(row.p_switch, *p_switch_bounds),
                block["config"]["median_dt"],
            )) - theta[c_count+c])
        effects[b] = [np.mean(sd_shift), np.mean(p_shift)]
    tau = np.clip(np.std(effects, axis=0, ddof=1), *random_sd_bounds)
    fixed_bounds = (
        [tuple(np.log(sensory_sd_bounds))] * c_count
        + [tuple(tid._switch_probability_to_log_rate(
            np.asarray(p_switch_bounds), constants["switch_reference_dt"]
        ))] * c_count
        + [(-8.0, 8.0)]
    )

    def beta_for(candidate):
        return float(_from_bounded_latent(
            candidate[2*c_count], beta_bounds
        ))
    history, started = [], perf_counter()
    total_obs = sum(
        _calibrated_block_nll(
            block, theta[:c_count], theta[c_count:2*c_count], effects[b],
            beta_for(theta), constants,
            initial_sensory_sd,
        )[1]
        for b, block in enumerate(blocks)
    )
    for cycle in range(int(block_cycles)):
        previous = np.r_[theta, effects.ravel(), tau]
        for b, block in enumerate(blocks):
            def random_objective(value):
                nll = _calibrated_block_nll(
                    block, theta[:c_count], theta[c_count:2*c_count], value,
                    beta_for(theta), constants,
                    initial_sensory_sd,
                )[0]
                return nll + .5 * np.sum((np.asarray(value) / tau) ** 2)
            result = minimize(
                random_objective, effects[b], method="L-BFGS-B",
                bounds=[(-3, 3)] * 2,
                options={"maxiter": int(maxiter), "ftol": 1e-9},
            )
            effects[b] = result.x
        def fixed_objective(value):
            return sum(
                _calibrated_block_nll(
                    block, value[:c_count], value[c_count:2*c_count],
                    effects[b], beta_for(value), constants,
                    initial_sensory_sd,
                )[0]
                for b, block in enumerate(blocks)
            ) / total_obs
        result = minimize(
            fixed_objective, theta, method="L-BFGS-B", bounds=fixed_bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-9},
        )
        theta = result.x
        posterior_variance = np.zeros_like(effects)
        for b, block in enumerate(blocks):
            def posterior(value):
                nll = _calibrated_block_nll(
                    block, theta[:c_count], theta[c_count:2*c_count], value,
                    beta_for(theta), constants,
                    initial_sensory_sd,
                )[0]
                return nll + .5 * np.sum((np.asarray(value) / tau) ** 2)
            hessian = _numeric_hessian(posterior, effects[b])
            covariance = np.linalg.pinv(
                .5 * (hessian + hessian.T) + np.eye(2) * 1e-6
            )
            posterior_variance[b] = np.maximum(np.diag(covariance), 0)
        tau = np.clip(np.sqrt(np.mean(
            effects**2 + posterior_variance, axis=0
        )), *random_sd_bounds)
        change = float(np.max(np.abs(
            np.r_[theta, effects.ravel(), tau] - previous
        )))
        history.append({
            "cycle": cycle+1, "nll_per_obs": fixed_objective(theta),
            "max_parameter_change": change,
            "tau_log_sensory": tau[0], "tau_log_switch_rate": tau[1],
        })
        print(f"Joint cycle {cycle+1}/{block_cycles}: NLL/obs="
              f"{history[-1]['nll_per_obs']:.4f}, max change={change:.4g}")
        if change < block_tol:
            break
    rows, total, count = [], 0.0, 0
    for b, block in enumerate(blocks):
        value, n_obs, sd, p, switch_rate = _calibrated_block_nll(
            block, theta[:c_count], theta[c_count:2*c_count], effects[b],
            beta_for(theta), constants,
            initial_sensory_sd,
        )
        total += value; count += n_obs
        for c in block.get("condition_indices", block["datasets"]):
            rows.append({
                "block": block["block"], "file": block["file"],
                "backgroundNoiseLvl": pairs[c][0],
                "targetVisibility": pairs[c][1],
                "sensory_sd_typical_speed": sd[c], "p_switch": p[c],
                "switch_rate_per_s": switch_rate[c],
                "beta_velocity": beta_for(theta),
                "sigma_motor": constants["sigma_motor"],
                "sensorimotor_latency_ms": 1000 * constants[
                    "sensorimotor_latency_seconds"
                ],
                "train_nll_per_obs": value/n_obs if n_obs else np.nan, "train_n_obs": n_obs,
                "random_log_sensory": effects[b, 0],
                "random_log_switch_rate": effects[b, 1],
            })
    model = {
        "schema": "targetidsens-day-calibrated-block-re-shared-beta-v3",
        "two_stage": two_stage, "calibration": two_stage["calibration"],
        "condition_pairs": pairs, "block_parameter_table": pd.DataFrame(rows),
        "fixed_sensory_sd_typical_speed": np.exp(theta[:c_count]),
        "fixed_switch_rate_per_s": np.exp(theta[c_count:2*c_count]),
        "fixed_p_switch": tid._switch_log_rate_to_probability(
            theta[c_count:2*c_count], constants["switch_reference_dt"]
        ),
        "fixed_beta_velocity": float(_from_bounded_latent(
            theta[2*c_count], beta_bounds
        )),
        "block_beta_velocity": np.asarray([
            beta_for(theta) for b in range(b_count)
        ]),
        "fixed_sigma_motor": constants["sigma_motor"],
        "fixed_sensorimotor_latency_ms": 1000 * constants[
            "sensorimotor_latency_seconds"
        ],
        "block_random_effects": effects,
        "random_effect_sd": {
            "log_sensory": tau[0], "log_switch_rate": tau[1],
        },
        "history": pd.DataFrame(history),
        "train_metrics": {"n_obs": count, "nll_per_obs": total/count},
        "config": {
            "block_cycles": int(block_cycles), "block_tol": float(block_tol),
            "maxiter": int(maxiter),
            "random_sd_bounds": tuple(map(float, random_sd_bounds)),
            "calibrated_parameters_fixed": [
                "sigma_motor", "sensorimotor_latency"
            ],
            "block_random_effects": [
                "sensory_sd_typical_speed", "switch_rate_per_s"
            ],
            "shared_parameters": ["beta_velocity"],
            "switch_parameterization": "log_rate_per_s",
            "switch_reference_dt": constants["switch_reference_dt"],
            "sensory_reference_speed_normalized": (
                SENSORY_REFERENCE_SPEED_NORMALIZED
            ),
        },
        "elapsed_seconds": perf_counter() - started,
    }
    if two_stage.get("pooled_condition_support", False):
        # Calibration/default seeds are not independent fitted estimates.
        for key in ("comparison_table", "shrinkage_effect_table", "shrinkage_table", "condition_shrinkage_table"):
            model[key] = pd.DataFrame()
    else:
        model["comparison_table"] = compare_sm_day_parameters(two_stage, model)
        model["shrinkage_effect_table"] = shrinkage_effect_table(two_stage, model)
        model["shrinkage_table"] = sm_day_shrinkage_table(two_stage, model)
        model["condition_shrinkage_table"] = condition_shrinkage_table(two_stage, model)
    return model


def fit_sm_day_fixed_effect(
    two_stage, *, maxiter=160, sensory_sd_bounds=(1e-3, 30.0),
    p_switch_bounds=(1e-4, 0.5), initial_sensory_sd=1e-3,
    beta_velocity_bounds=(0.0, 3.0), block_effect_bound=5.0, **_ignored,
):
    """Fixed sensory/switch effects, block beta, and fixed sigma/latency."""
    pairs, blocks, table, theta, constants = _calibrated_day_setup(
        two_stage, sensory_sd_bounds, p_switch_bounds
    )
    c_count, b_count = len(pairs), len(blocks)
    initial_effects = np.zeros((b_count, 2))
    for b, block in enumerate(blocks):
        subset = table[table.block == block["block"]]
        sd_shift, p_shift = [], []
        for _, row in subset.iterrows():
            c = pairs.index((float(row.backgroundNoiseLvl),
                             float(row.targetVisibility)))
            sd_shift.append(np.log(row.sensory_sd_typical_speed) - theta[c])
            p_shift.append(float(tid._switch_probability_to_log_rate(
                np.clip(row.p_switch, *p_switch_bounds),
                block["config"]["median_dt"],
            )) - theta[c_count+c])
        initial_effects[b] = [np.mean(sd_shift), np.mean(p_shift)]
    initial_effects -= initial_effects.mean(axis=0, keepdims=True)
    centered = np.eye(b_count) - np.ones((b_count, b_count))/b_count
    basis, _, _ = np.linalg.svd(centered)
    basis = basis[:, :b_count-1]
    coefficients = basis.T @ initial_effects
    fixed_bounds = (
        [tuple(np.log(sensory_sd_bounds))] * c_count
        + [tuple(tid._switch_probability_to_log_rate(
            np.asarray(p_switch_bounds), constants["switch_reference_dt"]
        ))] * c_count
        + [tuple(beta_velocity_bounds)] * b_count
    )
    x0 = np.r_[theta, coefficients.ravel()]
    bounds = fixed_bounds + [(-block_effect_bound, block_effect_bound)] * coefficients.size

    def unpack(value):
        fixed = value[:2*c_count+b_count]
        contrast = value[2*c_count+b_count:].reshape(b_count-1, 2)
        return fixed, basis @ contrast

    total_obs = sum(
        _calibrated_block_nll(
            block, theta[:c_count], theta[c_count:2*c_count],
            initial_effects[b], theta[2*c_count+b], constants,
            initial_sensory_sd,
        )[1]
        for b, block in enumerate(blocks)
    )
    def objective(value):
        fixed, effects = unpack(value)
        return sum(
            _calibrated_block_nll(
                block, fixed[:c_count], fixed[c_count:2*c_count], effects[b],
                fixed[2*c_count+b], constants, initial_sensory_sd,
            )[0]
            for b, block in enumerate(blocks)
        ) / total_obs
    started = perf_counter()
    result = minimize(
        objective, x0, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-9},
    )
    fixed, effects = unpack(result.x)
    beta_latent = _to_bounded_latent(
        fixed[2*c_count:2*c_count+b_count], (0.0, 3.0)
    )
    beta_latent -= np.mean(beta_latent)
    rows, total, count = [], 0.0, 0
    for b, block in enumerate(blocks):
        value, n_obs, sd, p, switch_rate = _calibrated_block_nll(
            block, fixed[:c_count], fixed[c_count:2*c_count], effects[b],
            fixed[2*c_count+b], constants, initial_sensory_sd,
        )
        total += value; count += n_obs
        for c in block["datasets"]:
            rows.append({
                "block": block["block"], "file": block["file"],
                "backgroundNoiseLvl": pairs[c][0],
                "targetVisibility": pairs[c][1],
                "sensory_sd_typical_speed": sd[c], "p_switch": p[c],
                "switch_rate_per_s": switch_rate[c],
                "beta_velocity": fixed[2*c_count+b],
                "sigma_motor": constants["sigma_motor"],
                "sensorimotor_latency_ms": 1000*constants[
                    "sensorimotor_latency_seconds"
                ],
                "train_nll_per_obs": value/n_obs, "train_n_obs": n_obs,
                "fixed_log_sensory_effect": effects[b, 0],
                "fixed_log_switch_rate_effect": effects[b, 1],
                "fixed_beta_latent_effect": float(beta_latent[b]),
                "fixed_log_sigma_effect": 0.0,
                "fixed_latency_latent_effect": 0.0,
            })
    model = {
        "schema": "targetidsens-day-calibrated-block-fe-v2",
        "two_stage": two_stage, "calibration": two_stage["calibration"],
        "condition_pairs": pairs, "block_parameter_table": pd.DataFrame(rows),
        "day_sensory_sd_typical_speed": np.exp(fixed[:c_count]),
        "day_switch_rate_per_s": np.exp(fixed[c_count:2*c_count]),
        "day_p_switch": tid._switch_log_rate_to_probability(
            fixed[c_count:2*c_count], constants["switch_reference_dt"]
        ),
        "day_beta_velocity": float(np.mean(fixed[2*c_count:])),
        "block_beta_velocity": np.asarray(fixed[2*c_count:]),
        "day_sigma_motor": constants["sigma_motor"],
        "day_sensorimotor_latency_ms": 1000*constants[
            "sensorimotor_latency_seconds"
        ],
        "block_fixed_effects": effects,
        "switch_parameterization": "log_rate_per_s",
        "train_metrics": {"n_obs": count, "nll_per_obs": total/count},
        "optimizer": {
            "success": bool(result.success), "message": str(result.message),
            "nfev": int(result.nfev), "nit": int(result.nit),
            "final_objective": float(result.fun),
        },
        "config": {
            "maxiter": int(maxiter),
            "calibrated_parameters_fixed": [
                "sigma_motor", "sensorimotor_latency"
            ],
            "block_specific_unpenalized": ["beta_velocity"],
            "sensory_reference_speed_normalized": (
                SENSORY_REFERENCE_SPEED_NORMALIZED
            ),
        },
        "elapsed_seconds": perf_counter()-started,
    }
    model["comparison_table"] = compare_sm_day_parameters(two_stage, model)
    return model


def compare_sm_day_parameters(two_stage, joint):
    independent = two_stage["parameter_table"].copy()
    independent["beta_velocity"] = independent["beta_velocity_day_scale"]
    keys = ["block", "backgroundNoiseLvl", "targetVisibility"]
    parameters = ["sensory_sd_typical_speed", "p_switch", "beta_velocity",
                  "sigma_motor", "sensorimotor_latency_ms"]
    independent = independent[keys + parameters].rename(
        columns={key: f"two_stage_{key}" for key in parameters}
    )
    pooled = joint["block_parameter_table"][keys + parameters].rename(
        columns={key: f"joint_{key}" for key in parameters}
    )
    return independent.merge(pooled, on=keys)


def model_comparison_summary(two_stage, joint):
    independent = two_stage["parameter_table"]
    rows = []
    for block, group in independent.groupby("block"):
        train = np.average(group.train_nll_per_obs, weights=group.train_n_obs)
        rows.append({
            "block": block, "two_stage_train_nll_per_obs": train,
            "two_stage_cv_nll_per_obs": group.cv_nll_per_obs.iloc[0],
        })
    joint_train = joint["block_parameter_table"].groupby("block")[
        "train_nll_per_obs"
    ].first().rename("joint_train_nll_per_obs")
    return pd.DataFrame(rows).merge(joint_train, on="block")


def check_sm_day_joint_convergence(joint, *, tol=None, requested_cycles=None):
    """Summarize and plot convergence without refitting the joint model."""
    history = pd.DataFrame(joint.get("history", [])).copy()
    if history.empty:
        raise ValueError("The joint model has no optimization history")
    config = joint.get("config", {})
    tol = float(config.get("block_tol", 1e-3) if tol is None else tol)
    requested_cycles = int(
        config.get("block_cycles", len(history))
        if requested_cycles is None else requested_cycles
    )
    final_change = float(history["max_parameter_change"].iloc[-1])
    objective_change = history["nll_per_obs"].diff()
    n_increases = int(np.sum(objective_change.dropna() > 1e-8))
    converged = bool(np.isfinite(final_change) and final_change <= tol)
    exhausted = bool(len(history) >= requested_cycles and not converged)
    tau_columns = [column for column in history if column.startswith("tau_")]
    lower, upper = config.get("random_sd_bounds", (np.nan, np.nan))
    at_upper = []
    at_lower = []
    if np.isfinite(upper):
        at_upper = [
            column for column in tau_columns
            if history[column].iloc[-1] >= upper * (1.0 - 1e-3)
        ]
    if np.isfinite(lower):
        at_lower = [
            column for column in tau_columns
            if history[column].iloc[-1] <= lower * (1.0 + 1e-3)
        ]
    status = "converged" if converged else (
        "cycle limit reached" if exhausted else "not converged"
    )
    summary = pd.DataFrame([{
        "status": status,
        "cycles_completed": len(history),
        "cycles_requested": requested_cycles,
        "final_max_parameter_change": final_change,
        "required_tolerance": tol,
        "final_nll_per_obs": float(history["nll_per_obs"].iloc[-1]),
        "n_training_nll_increases": n_increases,
        "random_sd_at_lower_bound": ", ".join(at_lower),
        "random_sd_at_upper_bound": ", ".join(at_upper),
    }])
    tau_summary = pd.DataFrame([
        {
            "random_effect": column.removeprefix("tau_"),
            "initial_sd": float(history[column].iloc[0]),
            "final_sd": float(history[column].iloc[-1]),
            "change": float(history[column].iloc[-1] - history[column].iloc[0]),
            "at_lower_bound": column in at_lower,
            "at_upper_bound": column in at_upper,
        }
        for column in tau_columns
    ])
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(history["cycle"], history["nll_per_obs"], "o-")
    axes[0].set_title("Training-data fit")
    axes[0].set_ylabel("NLL / observation")
    axes[1].semilogy(
        history["cycle"], history["max_parameter_change"], "o-"
    )
    axes[1].axhline(tol, color="#e45756", ls="--", label=f"tol={tol:g}")
    axes[1].set_title("Parameter convergence")
    axes[1].set_ylabel("maximum change")
    axes[1].legend(frameon=False)
    for column in tau_columns:
        axes[2].plot(
            history["cycle"], history[column], "o-",
            label=column.removeprefix("tau_"),
        )
    axes[2].set_title("Random-effect SDs")
    axes[2].set_ylabel("latent-scale SD")
    axes[2].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1),
                   loc="upper left")
    for axis in axes:
        axis.set_xlabel("block cycle")
        axis.grid(alpha=.2)
    figure.tight_layout()
    if converged:
        message = f"Converged: final change {final_change:.3g} <= {tol:.3g}."
    else:
        message = f"NOT converged: final change {final_change:.3g} > {tol:.3g}."
        if exhausted:
            message += " The block-cycle limit was reached."
    if n_increases:
        message += f" Training NLL increased on {n_increases} cycle(s)."
    if at_upper:
        message += " Random-effect SD at upper bound: " + ", ".join(at_upper)
    if at_lower:
        message += " Random-effect SD at lower bound: " + ", ".join(at_lower)
    return {
        "converged": converged,
        "message": message,
        "summary": summary,
        "tau_summary": tau_summary,
        "history": history,
        "figure": figure,
        "axes": axes,
    }


def _transformed_comparison(two_stage, joint):
    table = joint["comparison_table"].copy()
    tiny = 1e-10
    definitions = {
        "sensory_sd_typical_speed": {
            "label": "sensory uncertainty", "scale": "log",
            "condition_specific": True, "transform": np.log,
        },
        "p_switch": {
            "label": "switch rate", "scale": "log rate",
            "condition_specific": True,
            "transform": lambda value: np.log(
                -np.log1p(-np.clip(value, tiny, 1-tiny))
            ),
        },
        "beta_velocity": {
            "label": "velocity sensitivity", "scale": "linear",
            "condition_specific": False, "transform": lambda value: value,
        },
        "sigma_motor": {
            "label": "motor sigma", "scale": "log",
            "condition_specific": False, "transform": np.log,
        },
        "sensorimotor_latency_ms": {
            "label": "sensorimotor latency", "scale": "ms",
            "condition_specific": False, "transform": lambda value: value,
        },
    }
    return table, definitions


def shrinkage_effect_table(two_stage, joint):
    """Condition-centered block effects used in the shrinkage plot."""
    table, definitions = _transformed_comparison(two_stage, joint)
    condition_keys = ["backgroundNoiseLvl", "targetVisibility"]
    rows = []
    for parameter, definition in definitions.items():
        values = {}
        for model in ("two_stage", "joint"):
            column = f"{model}_{parameter}"
            local = table[["block", *condition_keys, column]].copy()
            local["value"] = definition["transform"](
                local[column].to_numpy(dtype=float)
            )
            if definition["condition_specific"]:
                # Remove the condition mean first, then average residuals within
                # block. This isolates the block main effect from difficulty.
                local["centered"] = local["value"] - local.groupby(
                    condition_keys
                )["value"].transform("mean")
                effects = local.groupby("block")["centered"].mean()
            else:
                effects = local.groupby("block")["value"].first()
                effects = effects - effects.mean()
            values[model] = effects
        for block in sorted(set(values["two_stage"].index) & set(values["joint"].index)):
            rows.append({
                "parameter": parameter,
                "parameter_label": definition["label"],
                "scale": definition["scale"],
                "block": int(block),
                "two_stage_block_effect": float(values["two_stage"].loc[block]),
                "joint_block_effect": float(values["joint"].loc[block]),
            })
    return pd.DataFrame(rows)


def sm_day_shrinkage_table(two_stage, joint):
    """Between-block SD reduction after removing condition means."""
    effects = shrinkage_effect_table(two_stage, joint)
    rows = []
    for (parameter, label, scale), group in effects.groupby(
        ["parameter", "parameter_label", "scale"], sort=False
    ):
        independent_sd = float(np.std(
            group["two_stage_block_effect"], ddof=1
        ))
        joint_sd = float(np.std(group["joint_block_effect"], ddof=1))
        ratio = joint_sd / independent_sd if independent_sd > 1e-12 else np.nan
        rows.append({
            "parameter": parameter,
            "parameter_label": label,
            "scale": scale,
            "n_blocks": len(group),
            "two_stage_between_block_sd": independent_sd,
            "joint_between_block_sd": joint_sd,
            "joint_over_two_stage": ratio,
            "shrinkage_percent": 100.0 * (1.0 - ratio) if np.isfinite(ratio) else np.nan,
        })
    return pd.DataFrame(rows)


def condition_shrinkage_table(two_stage, joint):
    """Within-condition block spread for sensory SD and switching."""
    table, definitions = _transformed_comparison(two_stage, joint)
    rows = []
    for parameter in ("sensory_sd_typical_speed", "p_switch"):
        definition = definitions[parameter]
        for (bg, visibility), group in table.groupby(
            ["backgroundNoiseLvl", "targetVisibility"], sort=False
        ):
            transformed = {}
            for model in ("two_stage", "joint"):
                transformed[model] = definition["transform"](
                    group[f"{model}_{parameter}"].to_numpy(dtype=float)
                )
            independent_sd = float(np.std(transformed["two_stage"], ddof=1))
            joint_sd = float(np.std(transformed["joint"], ddof=1))
            ratio = joint_sd / independent_sd if independent_sd > 1e-12 else np.nan
            rows.append({
                "parameter": parameter,
                "scale": definition["scale"],
                "backgroundNoiseLvl": float(bg),
                "targetVisibility": float(visibility),
                "two_stage_between_block_sd": independent_sd,
                "joint_between_block_sd": joint_sd,
                "joint_over_two_stage": ratio,
                "shrinkage_percent": (
                    100.0 * (1.0 - ratio) if np.isfinite(ratio) else np.nan
                ),
            })
    return pd.DataFrame(rows)


def plot_sm_day_parameter_comparison(two_stage, joint):
    """Plot block deviations after removing difficulty-condition means."""
    effects = shrinkage_effect_table(two_stage, joint)
    shrinkage = sm_day_shrinkage_table(two_stage, joint).set_index("parameter")
    parameters = effects["parameter"].drop_duplicates().tolist()
    figure, axes = plt.subplots(1, len(parameters), figsize=(19, 4.2))
    colors = dict(zip(sorted(effects.block.unique()),
                      plt.cm.viridis(np.linspace(.15, .85, effects.block.nunique()))))
    for axis, parameter in zip(axes, parameters):
        group = effects[effects.parameter == parameter]
        for _, row in group.iterrows():
            block = int(row.block)
            axis.plot(
                [0, 1],
                [row.two_stage_block_effect, row.joint_block_effect],
                "o-", color=colors[block], alpha=.85, label=f"block {block}",
            )
        axis.axhline(0, color="0.25", lw=1, ls="--")
        axis.set_xticks([0, 1], ["two-stage", "joint"])
        label = group.parameter_label.iloc[0]
        scale = group.scale.iloc[0]
        percent = shrinkage.loc[parameter, "shrinkage_percent"]
        title = f"{label}\n"
        title += (
            f"shrinkage = {percent:.1f}%"
            if np.isfinite(percent) else "shrinkage undefined"
        )
        axis.set_title(title)
        axis.set_ylabel(f"centered block effect ({scale})")
        axis.grid(axis="y", alpha=.25)
    axes[-1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.suptitle(
        "Block-effect shrinkage (difficulty-condition means removed)"
    )
    figure.tight_layout()
    return figure, axes


def plot_sm_day_condition_shrinkage(two_stage, joint):
    """Show shrinkage separately within each difficulty condition."""
    table = condition_shrinkage_table(two_stage, joint)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axis, parameter, title in zip(
        axes,
        ("sensory_sd_typical_speed", "p_switch"),
        ("sensory uncertainty", "switch probability"),
    ):
        local = table[table.parameter == parameter].copy()
        labels = [
            f"bg={row.backgroundNoiseLvl:g}\nvis={row.targetVisibility:g}"
            for row in local.itertuples()
        ]
        colors = ["#4c78a8" if value >= 0 else "#e45756"
                  for value in local.shrinkage_percent]
        axis.bar(np.arange(len(local)), local.shrinkage_percent, color=colors)
        axis.axhline(0, color="0.25", lw=1)
        axis.set_xticks(np.arange(len(local)), labels)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("within-condition shrinkage (%)")
    figure.suptitle("Positive = less between-block spread after pooling")
    figure.tight_layout()
    return figure, axes

