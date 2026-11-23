"""Inference-only SM3 evidence for usable trials in rejected fitting blocks.

The saved day hierarchy is never refitted here. Unknown-block random effects
are zero, and each rejected trial uses one reproducibly selected saved CV
population parameter set. These are NOT held-out transition outcomes: only
causal filtered/predictive state probabilities and undelayed sensory estimates
are exported, and every row is explicitly ineligible for the VL likelihood.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


SCHEMA = "sm3-rejected-block-learning-history-v1"
KEYS = ["block", "trial_no", "step"]
POPULATION_COLUMNS = ["backgroundNoiseLvl", "targetVisibility", "sensory_sd_typical_speed",
    "switch_rate_per_s", "acquisition_rate_per_s", "loss_rate_per_s",
    "beta_velocity", "sigma_motor", "sensorimotor_latency_ms"]
OUTPUT_COLUMNS = ["animal", "date", *KEYS, "time_sec", "fold", "condition",
    "backgroundNoiseLvl", "targetVisibility", "sensorimotor_latency_ms",
    "predictive_pTLeft", "predictive_pTRight", "predictive_pNonTracking",
    "filtered_pTLeft", "filtered_pTRight", "filtered_pNonTracking",
    "sensory_sd_TLeft_deg", "sensory_sd_TRight_deg", "sm3_history_only",
    "vl_score_mask", "prediction_role", "fit_scope", "sm3_history_observed",
    "sm3_history_mean_left_x_deg", "sm3_history_mean_left_y_deg",
    "sm3_history_mean_right_x_deg", "sm3_history_mean_right_y_deg",
    "sm3_history_sd_left_deg", "sm3_history_sd_right_deg",
    "sm3_history_target_left_x_deg", "sm3_history_target_left_y_deg",
    "sm3_history_target_right_x_deg", "sm3_history_target_right_y_deg"]


def _host_path(value):
    from cops_paths import host_path
    return host_path(value).expanduser().resolve()


def rejected_blocks(artifact):
    """Return physical rows absent from the actual retained fitting blocks."""
    day = artifact.get("independent", {}).get("day_data", {})
    physical = day.get("physical_block_table")
    if physical is None:
        if day.get("config", {}).get("split_internal_blocks", False):
            raise ValueError("Rejected-block learning history requires saved physical_block_table provenance")
        return pd.DataFrame(columns=["block", "export_path", "internal_block"])
    table = pd.DataFrame(physical).copy()
    if not {"block", "export_path"} <= set(table):
        raise ValueError("SM3 physical block provenance lacks block/export_path")
    if "blocks" not in day:
        raise ValueError("SM3 day provenance lacks actual retained fitting blocks")
    retained = {int(value) for block in day["blocks"]
                for value in block.get("source_blocks", (block["block"],))}
    numeric = pd.to_numeric(table.block, errors="coerce")
    good = np.isfinite(numeric) & (numeric >= 1) & (numeric == np.floor(numeric))
    table = table.loc[good & ~numeric.isin(retained)].copy()
    table["block"] = pd.to_numeric(table.block, errors="raise").astype(int)
    if table.block.duplicated().any():
        raise ValueError("Ambiguous rejected physical block identities")
    return table.sort_values("block", kind="stable").reset_index(drop=True)


def native_export_dependencies(artifact):
    """Cheap native identities for sidecar invalidation, without loading arrays."""
    rows = []
    for row in rejected_blocks(artifact).itertuples(index=False):
        path = _host_path(row.export_path)
        entry = dict(block=int(row.block), path=str(path), exists=path.is_file())
        if entry["exists"]:
            stat = path.stat()
            entry.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        rows.append(entry)
    return rows


def population_parameter_table(fold):
    """Recover fixed condition parameters exactly, not by averaging block fits.

    Legacy saved CV folds retained their block estimates and their random log
    offsets, so fixed values are recovered by subtracting those offsets in log
    space. Every block for the same condition must give the SAME fixed values.
    New folds may carry the resulting explicit population table directly.
    """
    explicit = fold.get("population_parameter_table")
    if explicit is not None:
        table = pd.DataFrame(explicit).copy()
        method = "saved_population_parameter_table"
    else:
        table = pd.DataFrame(fold.get("block_parameter_table", [])).copy()
        shifts = {"sensory_sd_typical_speed":"random_log_sensory",
            "switch_rate_per_s":"random_log_switch_rate",
            "acquisition_rate_per_s":"random_log_acquisition",
            "loss_rate_per_s":"random_log_loss"}
        if not set(POPULATION_COLUMNS + list(shifts.values())) <= set(table):
            raise ValueError("Saved SM3 fold lacks recoverable fixed/population condition parameters")
        for value, shift in shifts.items():
            raw = pd.to_numeric(table[value], errors="coerce").to_numpy(float)
            offset = pd.to_numeric(table[shift], errors="coerce").to_numpy(float)
            if np.any(~np.isfinite(raw) | (raw <= 0) | ~np.isfinite(offset)):
                raise ValueError("Invalid saved SM3 condition value/random-effect offset: "+value)
            table[value] = np.exp(np.log(raw)-offset)
        method = "exact_saved_random_effect_removal"
    if not set(POPULATION_COLUMNS) <= set(table) or table.empty:
        raise ValueError("Saved SM3 population parameter table is empty/incomplete")
    output = []
    for (background, visibility), group in table.groupby(
            ["backgroundNoiseLvl", "targetVisibility"], sort=True, dropna=False):
        matrix = group[POPULATION_COLUMNS].to_numpy(float)
        if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix[0], rtol=1e-8, atol=1e-10):
            raise ValueError(f"Saved block estimates do not identify one common SM3 population condition: {background}, {visibility}")
        # Select the common value after the consistency assertion. Never take
        # a mean of block parameters or average across CV parameter settings.
        values = dict(zip(POPULATION_COLUMNS, map(float, matrix[0])))
        if min(values[k] for k in ("sensory_sd_typical_speed", "switch_rate_per_s",
                "acquisition_rate_per_s", "loss_rate_per_s", "sigma_motor")) <= 0:
            raise ValueError("SM3 population rates/noise must be positive")
        if values["beta_velocity"] < 0 or values["sensorimotor_latency_ms"] < 0:
            raise ValueError("Invalid SM3 population beta/latency")
        output.append(values)
    result = pd.DataFrame(output, columns=POPULATION_COLUMNS)
    result.attrs["parameter_source"] = method
    return result


def _reference(independent):
    """Only shared fixed inference geometry/initialization is borrowed."""
    from joblib import hash as joblib_hash
    results = independent.get("block_results", [])
    if not results:
        raise ValueError("SM3 history inference requires at least one fitted reference block")
    first = results[0]["model"]
    config = dict(first["config"])
    gate = first.get("nontracking_emission_model")
    for item in results:
        current = item["model"]
        if joblib_hash(current.get("nontracking_emission_model")) != joblib_hash(gate):
            raise ValueError("SM3 reference blocks have inconsistent nontracking-emission geometry")
        for name in ("initial_sensory_sd", "initial_tracking_probability", "screen_area"):
            if name not in config or not np.isfinite(float(config[name])):
                raise ValueError("Saved SM3 reference config is incomplete: "+name)
            if not np.isclose(float(current["config"].get(name, np.nan)), float(config[name]),
                              rtol=1e-9, atol=1e-10):
                raise ValueError("SM3 reference blocks disagree on shared inference config: "+name)
    return config, gate


def _assign_folds(rows, trial_ids, fold_ids, identity):
    """Balanced deterministic assignment; rejected trials trained NO CV fold."""
    order = sorted(map(int, rows), key=lambda i: hashlib.sha256(
        f"{identity}|{int(trial_ids[i])}".encode()).digest())
    return {row:fold_ids[index % len(fold_ids)] for index,row in enumerate(order)}


def _undelayed_sensory(tid, data, fit, config):
    zero = float(fit.sensory_sd_typical_speed)*np.exp(-.5*float(fit.beta_velocity))
    outputs = [tid._sm._sensory_filter(data[target], data["target_available"],
        data["t_rel"], data[speed], zero, float(fit.beta_velocity),
        float(config["process_q"]), float(config["median_dt"]), float(config["initial_sensory_sd"]))
        for target,speed in (("x1","sensory_speed_normalized_1"),("x2","sensory_speed_normalized_2"))]
    return np.stack([out[0] for out in outputs], axis=2), np.sqrt(np.maximum(
        np.stack([out[1] for out in outputs], axis=2), 0.))


def history_prediction_rows(artifact, *, progress=None, loader=None, evaluator=None):
    """Infer usable rejected-block history using saved zero-RE populations.

    No optimizer, raw MATLAB loader, fitted-block mutation or reward-center
    information is used. loader/evaluator injection supports tiny CPU tests.
    Unknown conditions or missing source provenance fail rather than silently
    guessing tracking states. Genuine invalid samples are not exported.
    """
    rejected = rejected_blocks(artifact)
    audit = dict(schema=SCHEMA, parameter_policy="saved_cv_population_zero_random_effects",
        fold_assignment="balanced_sha256_trial_order_round_robin_saved_cv_folds",
        state_estimates=["predictive", "filtered"], likelihood_eligible=False,
        undelayed_sensory=True, blocks=[], n_rows=0, n_trials=0)
    if rejected.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS), audit
    import sm3_day
    import tid
    independent = artifact["independent"]
    day = independent["day_data"]
    settings = day.get("config", {})
    reference, gate = _reference(independent)
    pooled = float(independent["two_stage"]["pooled_speed_scale"])
    if not np.isfinite(pooled) or pooled <= 0:
        raise ValueError("Saved SM3 pooled motion speed scale is invalid")
    folds = artifact.get("random_cv", {}).get("fold_results", [])
    if not folds or len({int(f["fold"]) for f in folds}) != len(folds):
        raise ValueError("SM3 history inference needs unique saved CV folds")
    populations = {int(f["fold"]):population_parameter_table(f) for f in folds}
    fold_ids = sorted(populations)
    audit["population_sources"] = {str(k):v.attrs["parameter_source"] for k,v in populations.items()}
    loader = loader or tid.load_tid_data
    evaluator = evaluator or sm3_day._evaluate_typical_sm3
    loaded, frames = {}, []
    for physical in rejected.itertuples(index=False):
        first_frame = len(frames)
        block = int(physical.block)
        path = _host_path(physical.export_path)
        if not path.is_file():
            raise FileNotFoundError("Existing native SM3 export required for history-only inference: "+str(path))
        if progress is not None:
            progress(f"SM3 history-only inference: block {block}; {path.name}")
        if str(path) not in loaded:
            try:
                loaded[str(path)] = loader(path,
                    background_noise_gt=settings.get("background_noise_gt", 0.),
                    background_values=settings.get("background_values"),
                    convert_to_degrees=settings.get("convert_to_degrees", True))
            except ValueError as error:
                if "No usable two-target trials remain" not in str(error):
                    raise
                loaded[str(path)] = None
        data = loaded[str(path)]
        record = dict(block=block, native_export=str(path), n_trials=0, n_rows=0)
        if data is None:
            record["reason"] = "no_usable_two_target_trials_in_native_export"
            audit["blocks"].append(record)
            continue
        if data.get("position_unit") != "deg":
            raise ValueError("History-only SM3 target coordinates must be in degrees")
        if not np.isclose(float(data.get("screen_area", np.nan)), float(reference["screen_area"]),
                          rtol=1e-8, atol=1e-8):
            raise ValueError("Rejected-block native export has different/missing fitted screen geometry")
        internal = getattr(physical, "internal_block", None)
        rows = np.arange(len(data["trial_idx"]), dtype=int)
        if internal is not None and pd.notna(internal):
            if "joint_block" not in data:
                raise ValueError("Rejected internal block lacks native jointBlockIdx provenance")
            rows = rows[np.asarray(data["joint_block"])[rows] == int(internal)]
        if not len(rows):
            record["reason"] = "no_usable_two_target_trials_in_rejected_block"
            audit["blocks"].append(record)
            continue
        # The SAME target-motion preprocessing as a normally fitted block,
        # then expressed in the already-fitted common day speed units.
        trial_arrays = {"x1", "x2", "gaze", "mask", "target_available", "gaze_available",
            "trial_idx", "t_rel", "step", "background", "visibility", "joint_block",
            "joint_block_trial", "reward_center", "source_rows", "canonical_order_swapped"}
        local = {key:(np.asarray(value)[rows].copy() if key in trial_arrays
                       and isinstance(value, np.ndarray) else value)
                 for key,value in data.items()}
        motion = tid._prepare_targetidsens_data(local)
        ratio = float(motion["speed_scale"])/pooled
        for name in ("sensory_speed_normalized_1", "sensory_speed_normalized_2"):
            local[name] *= ratio
        config = {**reference, "process_q":float(motion["process_q"]),
                  "median_dt":float(motion["median_dt"])}
        conditions, _ = tid._make_conditions(local)
        for condition in conditions:
            bg, vis = float(condition["backgroundNoiseLvl"]), float(condition["targetVisibility"])
            selected = np.asarray(condition["rows"], int)
            assignments = _assign_folds(selected, local["trial_idx"], fold_ids,
                f"{day.get('animal')}|{day.get('date')}|{block}|{bg}|{vis}")
            for fold in fold_ids:
                group = np.asarray([row for row in selected if assignments[int(row)] == fold], int)
                if not len(group):
                    continue
                matching = populations[fold].loc[np.isclose(populations[fold].backgroundNoiseLvl,bg)
                    & np.isclose(populations[fold].targetVisibility,vis)]
                if len(matching) != 1:
                    raise ValueError(f"No unique saved population condition for rejected block {block}, bg={bg}, vis={vis}, fold={fold}")
                fit = matching.iloc[0]
                subset = tid._targetidsens_subset(local, group)
                config["current_latency_seconds"] = float(fit.sensorimotor_latency_ms)/1000.
                p_switch = float(tid._switch_log_rate_to_probability(
                    np.log(float(fit.switch_rate_per_s)), config["median_dt"]))
                evaluated = evaluator(subset, fit.sensory_sd_typical_speed,
                    fit.beta_velocity, fit.sigma_motor, p_switch,
                    fit.acquisition_rate_per_s, fit.loss_rate_per_s, config, gate,
                    return_posterior=True)
                means, sds = _undelayed_sensory(tid, subset, fit, config)
                observed = (np.asarray(subset["mask"], bool)
                    & np.all(np.isfinite(subset["gaze"]), axis=2)
                    & np.asarray(subset["target_available"], bool)
                    & np.asarray(evaluated["score_mask"], bool)
                    & np.all(np.isfinite(means), axis=(2,3))
                    & np.all(np.isfinite(sds) & (sds > 0), axis=2))
                for estimate in ("predictive", "filtered"):
                    probability = np.asarray(evaluated[estimate])
                    observed &= np.all(np.isfinite(probability), axis=2)
                    if np.any(probability[observed] < 0) or not np.allclose(
                            probability[observed].sum(axis=1), 1., rtol=1e-8, atol=1e-10):
                        raise ValueError("Invalid causal SM3 history probabilities")
                row, time = np.where(observed)
                original = group[row]
                step = np.asarray(local["step"])[original,time]
                valid_step = np.isfinite(step) & (step >= 1) & (step == np.floor(step))
                row,time,original,step = row[valid_step],time[valid_step],original[valid_step],step[valid_step]
                variance = evaluated.get("sensory_variance")
                if variance is None:
                    variance = np.asarray(evaluated["total_variance"])-float(fit.sigma_motor)**2
                sensory_sd = np.sqrt(np.maximum(np.asarray(variance),0.))
                result = dict(animal=day["animal"], date=day["date"], block=block,
                    trial_no=np.asarray(local["trial_idx"])[original].astype(int),step=step.astype(int),
                    time_sec=np.asarray(local["t_rel"])[original,time], fold=fold,
                    condition=int(condition["index"]), backgroundNoiseLvl=bg,targetVisibility=vis,
                    sensorimotor_latency_ms=float(fit.sensorimotor_latency_ms),
                    sensory_sd_TLeft_deg=sensory_sd[row,time,0],sensory_sd_TRight_deg=sensory_sd[row,time,1],
                    sm3_history_only=True,vl_score_mask=False,prediction_role="history_only",
                    fit_scope="background_history_only",sm3_history_observed=True)
                for estimate in ("predictive", "filtered"):
                    for state,label in enumerate(("TLeft","TRight","NonTracking")):
                        result[f"{estimate}_p{label}"] = np.asarray(evaluated[estimate])[row,time,state]
                for state,side,target in ((0,"left","x1"),(1,"right","x2")):
                    for coordinate,label in enumerate(("x","y")):
                        result[f"sm3_history_mean_{side}_{label}_deg"] = means[row,time,state,coordinate]
                        result[f"sm3_history_target_{side}_{label}_deg"] = np.asarray(subset[target])[row,time,coordinate]
                    result[f"sm3_history_sd_{side}_deg"] = sds[row,time,state]
                frames.append(pd.DataFrame(result))
        current = pd.concat(frames[first_frame:], ignore_index=True) if len(frames)>first_frame else pd.DataFrame(columns=OUTPUT_COLUMNS)
        record.update(n_trials=int(current.trial_no.nunique()),n_rows=len(current),
            sensory_process_q=config["process_q"],sensory_median_dt=config["median_dt"],
            source_fold_policy=audit["fold_assignment"])
        audit["blocks"].append(record)
    result = pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=OUTPUT_COLUMNS)
    if result.duplicated(KEYS).any():
        raise ValueError("History-only SM3 inference produced duplicate physical keys")
    result = result.reindex(columns=OUTPUT_COLUMNS).sort_values(KEYS,kind="stable").reset_index(drop=True)
    audit.update(n_rows=len(result),n_trials=len(result[["block","trial_no"]].drop_duplicates()))
    return result, audit
