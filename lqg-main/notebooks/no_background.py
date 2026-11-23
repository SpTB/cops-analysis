"""Isolated two-target no-background fits with one-target sensory parameters.

The functions in this module deliberately keep ``background == -1`` trials out
of the ordinary background-condition fits.  Only state-transition parameters
are estimated here; all sensory and motor parameters are fixed to the pooled
one-target calibration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import sm_day
import tid


NO_BACKGROUND = -1.0


def _pair(value):
    return (
        float(value["backgroundNoiseLvl"]),
        float(value["targetVisibility"]),
    )


def _calibration_fit(calibration, pair):
    matches = [
        fit for fit in calibration["condition_fits"]
        if np.isclose(float(fit["backgroundNoiseLvl"]), pair[0])
        and np.isclose(float(fit["targetVisibility"]), pair[1])
    ]
    if len(matches) != 1:
        available = sorted({_pair(fit) for fit in calibration["condition_fits"]})
        raise ValueError(
            "The no-background two-target condition has no unique matched "
            f"one-target sensory calibration: requested={pair}, available={available}"
        )
    return matches[0]


def _condition_data(day_data, pair):
    records = []
    for block in day_data["blocks"]:
        data = block["data"]
        keep = np.isclose(data["background"], pair[0]) & np.isclose(
            data["visibility"], pair[1]
        )
        if np.any(keep):
            record = dict(block)
            record["data"] = sm_day._subset_tid_trials(data, np.flatnonzero(keep))
            records.append(record)
    if not records:
        raise ValueError(f"No usable no-background trials for condition {pair}")
    return sm_day._concatenate_tid_blocks(records)


def fit_sm(
    day_data, calibration, *, n_folds=5, seed=13, maxiter=80,
    block_cycles=4, n_jobs=1, p_switch_bounds=(1e-4, 0.5),
):
    """Fit only switch rates to no-background trials using fixed sensory terms."""
    pairs = sorted({
        (float(bg), float(vis))
        for block in day_data["blocks"]
        for bg, vis in zip(block["data"]["background"], block["data"]["visibility"])
    })
    if not pairs or any(not np.isclose(pair[0], NO_BACKGROUND) for pair in pairs):
        raise ValueError("fit_sm requires data restricted to background == -1")
    results = []
    for pair in pairs:
        data = _condition_data(day_data, pair)
        matched = _calibration_fit(calibration, pair)
        motion = tid._prepare_targetidsens_data(dict(data))
        beta = (
            float(calibration["beta_velocity"])
            * float(motion["speed_scale"])
            / float(calibration["speed_scale"])
        )
        sensory_sd = float(matched["sensory_sd_zero_speed"])
        sigma = float(calibration["sigma_motor"])
        latency = float(calibration["sensorimotor_latency_ms"])
        model = tid.fit_targetidsens(
            data, n_folds=n_folds, seed=seed, background_noise_gt=None,
            fit_p_switch=True, p_switch_bounds=p_switch_bounds,
            sensory_sd_bounds=(sensory_sd, sensory_sd),
            beta_velocity_bounds=(beta, beta), sigma_bounds=(sigma, sigma),
            start_sensory_sd=sensory_sd, start_beta_velocity=beta,
            start_sigma=sigma, fit_sensorimotor_latency=False,
            initial_sensorimotor_latency_ms=latency,
            maxiter=maxiter, block_cycles=block_cycles, n_jobs=n_jobs,
        )
        # targetIDsens3 reads these bounds from its SM initialization and
        # otherwise re-optimizes latency unconditionally.  Collapse the bounds
        # here so the three-state extension keeps the one-target value fixed.
        model["config"]["sensorimotor_latency_bounds_ms"] = (latency, latency)
        results.append({
            "condition_pair": pair,
            "one_target_sensory_fit": dict(matched),
            "model": model,
        })
    return {
        "schema": "isolated-no-background-targetidsens-cv-v1",
        "animal": day_data["animal"], "date": day_data["date"],
        "background_value": NO_BACKGROUND,
        "fixed_parameter_source": "one-target calibration",
        "estimated_parameters": ["switch_rate_per_s"],
        "condition_results": results,
        "day_data": day_data,
    }


def fit_sm3(
    sm_result, *, exclusion_radius=4.0, transition_width=0.5,
    near_target_floor=0.01, integration_step=0.2,
    initial_tracking_probability=0.99, hazard_rate_bounds=(1e-3, 20.0),
    maxiter=80, block_cycles=4, n_jobs=1,
):
    """Fit only no-background SM3 transition dynamics on the SM CV folds."""
    results = []
    for result in sm_result["condition_results"]:
        model = tid.fit_targetidsens3_distance_gated(
            result["model"], exclusion_radius=exclusion_radius,
            transition_width=transition_width,
            near_target_floor=near_target_floor,
            integration_step=integration_step,
            initial_tracking_probability=initial_tracking_probability,
            hazard_rate_bounds=hazard_rate_bounds,
            # There is only one condition in each isolated model, so these
            # slopes are fixed at zero and cannot encode a background trend.
            difficulty_slope_bounds=(0.0, 0.0),
            maxiter=maxiter, block_cycles=block_cycles, n_jobs=n_jobs,
        )
        results.append({
            "condition_pair": result["condition_pair"],
            "one_target_sensory_fit": result["one_target_sensory_fit"],
            "model": model,
        })
    return {
        "schema": "isolated-no-background-targetidsens3-cv-v1",
        "animal": sm_result["animal"], "date": sm_result["date"],
        "background_value": NO_BACKGROUND,
        "fixed_parameter_source": "one-target calibration",
        "estimated_parameters": [
            "switch_rate_per_s", "acquisition_rate_per_s", "loss_rate_per_s"
        ],
        "condition_results": results,
        "sm_result": sm_result,
    }


def _base_rows(model, probabilities, animal, date, hard_threshold, sm3=False):
    data = model["sensory_model"]["_data"] if sm3 else model["_data"]
    valid = probabilities["score_mask"]
    smoothed = probabilities["smoothed"]
    centers = data.get("reward_center")
    if centers is None:
        p_closer = np.full(valid.shape, np.nan)
    else:
        left = np.linalg.norm(data["x1"] - centers[:, None, :], axis=2)
        right = np.linalg.norm(data["x2"] - centers[:, None, :], axis=2)
        if sm3:
            p_closer = np.where(left <= right, smoothed[:, :, 0], smoothed[:, :, 1])
        else:
            p_closer = np.where(left <= right, smoothed, 1.0 - smoothed)
        p_closer[~np.isfinite(left) | ~np.isfinite(right)] = np.nan
    hard_closer = tid._hard_state(p_closer, hard_threshold)
    if sm3:
        hard_target = np.zeros(valid.shape)
        hard_target[smoothed[:, :, 0] > hard_threshold] = 1
        hard_target[smoothed[:, :, 1] > hard_threshold] = 2
        hard_target[~np.isfinite(smoothed[:, :, 0])] = np.nan
    else:
        hard_target = tid._hard_state(smoothed, hard_threshold)
    output = []
    for row, time_index in zip(*np.where(valid)):
        source = data.get("source_block")
        block = np.nan if source is None else int(np.asarray(source)[row])
        record = {
            "animal": animal, "date": date, "block": block,
            "trial_no": int(data["trial_idx"][row]),
            "step": data["step"][row, time_index],
            "time_sec": data["t_rel"][row, time_index],
            "fold": int(model["fold_for_row"][row]),
            "condition": int(model["condition_for_row"][row]) + 1,
            "backgroundNoiseLvl": float(data["background"][row]),
            "targetVisibility": float(data["visibility"][row]),
            "pCloser": p_closer[row, time_index],
            "p_reward_nearest": p_closer[row, time_index],
            "hardTLeft": hard_target[row, time_index],
            "hardCloser": hard_closer[row, time_index],
            "fit_scope": "no_background_isolated",
        }
        if sm3:
            record.update({
                "predictive_pTLeft": probabilities["predictive"][row, time_index, 0],
                "predictive_pTRight": probabilities["predictive"][row, time_index, 1],
                "predictive_pNonTracking": probabilities["predictive"][row, time_index, 2],
                "filtered_pTLeft": probabilities["filtered"][row, time_index, 0],
                "filtered_pTRight": probabilities["filtered"][row, time_index, 1],
                "filtered_pNonTracking": probabilities["filtered"][row, time_index, 2],
                "smoothed_pTLeft": smoothed[row, time_index, 0],
                "smoothed_pTRight": smoothed[row, time_index, 1],
                "smoothed_pNonTracking": smoothed[row, time_index, 2],
                "pTLeft": smoothed[row, time_index, 0],
                "effective_K": probabilities["effective_K"][row, time_index],
            })
        else:
            record.update({
                "predictive_pTLeft": probabilities["predictive"][row, time_index],
                "filtered_pTLeft": probabilities["filtered"][row, time_index],
                "smoothed_pTLeft": smoothed[row, time_index],
                "pTLeft": smoothed[row, time_index],
                "effective_K": probabilities["effective_K"][row, time_index],
            })
        output.append(record)
    return output


def sm_prediction_rows(result, hard_threshold=0.9):
    rows = []
    for condition in result["condition_results"]:
        model = condition["model"]
        predicted = tid.predict_targetidsens(model)
        rows.extend(_base_rows(model, {
            "predictive": predicted["predictive_pTLeft"],
            "filtered": predicted["filtered_pTLeft"],
            "smoothed": predicted["smoothed_pTLeft"],
            "effective_K": predicted["effective_K"],
            "score_mask": predicted["score_mask"],
        }, result["animal"], result["date"], hard_threshold))
    return pd.DataFrame(rows)


def sm3_prediction_rows(result, hard_threshold=0.9):
    """Complete held-out control predictions, including sensory SD and xi.

    Re-evaluate saved fold parameters only; no parameters are fitted here.
    Keep the isolated no-background scope and original physical block/trial
    identities. Derived columns match the ordinary SM3 export so consumers
    never need to rebuild controls as if they were background-condition fits.
    """
    rows = []
    for condition in result["condition_results"]:
        model = condition["model"]
        base = model["sensory_model"]
        data = base["_data"]
        shape = np.asarray(data["mask"]).shape
        probabilities = {estimate: np.full((*shape, 3), np.nan)
                         for estimate in ("predictive", "filtered", "smoothed")}
        probabilities["effective_K"] = np.full(shape, np.nan)
        probabilities["score_mask"] = np.zeros(shape, dtype=bool)
        sensory_sd = np.full((*shape, 2), np.nan)
        latency_ms = np.full(shape, np.nan)
        pairwise = {estimate: np.full((*shape, 3, 3), np.nan)
                    for estimate in ("predictive", "filtered", "smoothed")}
        assigned = np.zeros(shape[0], dtype=bool)
        for fold in model["fold_results"]:
            for fit in fold["condition_fits"]:
                selected = np.asarray(fit["test_rows"], dtype=int)
                if np.any(assigned[selected]) or len(np.unique(selected)) != len(selected):
                    raise ValueError("No-background SM3 held-out rows are duplicated")
                assigned[selected] = True
                config = dict(model["config"])
                config["current_latency_seconds"] = fit["sensorimotor_latency_ms"] / 1000.0
                evaluated = tid._evaluate_targetidsens3(
                    tid._targetidsens_subset(data, selected),
                    fit["sensory_sd_zero_speed"], fit["beta_velocity"],
                    fit["sigma_motor"], fit["p_switch"],
                    fit["acquisition_rate_per_s"], fit["loss_rate_per_s"],
                    config, model["nontracking_emission_model"],
                    return_posterior=True,
                )
                for estimate in pairwise:
                    probabilities[estimate][selected] = evaluated[estimate]
                    pairwise[estimate][selected] = evaluated[f"{estimate}_pairwise"]
                probabilities["score_mask"][selected] = evaluated["score_mask"]
                probabilities["effective_K"][selected] = np.sum(
                    evaluated["smoothed"][:, :, :2] * evaluated["gain"], axis=2
                )
                variance = evaluated.get("sensory_variance")
                if variance is None:
                    variance = np.asarray(evaluated["total_variance"], float)-float(fit["sigma_motor"])**2
                sensory_sd[selected] = np.sqrt(np.maximum(variance, 0.))
                latency_ms[selected] = float(fit["sensorimotor_latency_ms"])
        if np.any(np.asarray(model["cv_observation_mask"], bool) & ~assigned[:, None]):
            raise ValueError("No-background SM3 observation rows lack a held-out fold")
        frame = pd.DataFrame(_base_rows(
            model, probabilities, result["animal"], result["date"],
            hard_threshold, sm3=True,
        ))
        if frame.empty:
            continue
        valid = probabilities["score_mask"]
        frame["sensorimotor_latency_ms"] = latency_ms[valid]
        frame["sensory_sd_TLeft_deg"] = sensory_sd[..., 0][valid]
        frame["sensory_sd_TRight_deg"] = sensory_sd[..., 1][valid]
        names = ("TLeft", "TRight", "NonTracking")
        for estimate, xi in pairwise.items():
            tracking_mass = np.sum(xi[..., :2, :2], axis=(-2, -1))
            switches = xi[..., 0, 1]+xi[..., 1, 0]
            ratio = np.divide(switches, tracking_mass,
                out=np.full(shape, np.nan), where=tracking_mass > 0)
            frame[f"{estimate}_pSwitchGivenTracking"] = ratio[valid]
            for origin, origin_name in enumerate(names):
                for destination, destination_name in enumerate(names):
                    frame[f"{estimate}_xi{origin_name}{destination_name}"] = xi[..., origin, destination][valid]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def augment_saved_artifact(
    fit_path, prediction_path, result, *, model, hard_threshold=0.9,
    provenance=None,
):
    """Add isolated controls to the selected saved pair, not just canonical files."""
    import joblib
    from cops_artifacts import load_joblib_portable

    fit_path = Path(fit_path).expanduser().resolve()
    prediction_path = Path(prediction_path).expanduser().resolve()
    artifact = load_joblib_portable(fit_path)
    artifact["no_background"] = result
    if provenance is not None:
        artifact["no_background_provenance"] = dict(provenance)

    existing = pd.read_csv(prediction_path)
    existing = existing.loc[
        ~np.isclose(existing["backgroundNoiseLvl"].astype(float), NO_BACKGROUND)
    ].copy()
    if "fit_scope" not in existing:
        existing["fit_scope"] = "background"
    if str(model).upper() != "SM3" and result.get("condition_results"):
        added = (
            sm_prediction_rows(result, hard_threshold)
            if str(model).upper() == "SM"
            else sm3_prediction_rows(result, hard_threshold)
        )
    else:
        added = pd.DataFrame()
    if str(model).upper() == "SM3":
        from sm3_exports import complete_prediction_rows
        combined = complete_prediction_rows(artifact)
    else:
        combined = pd.concat([existing, added], ignore_index=True, sort=False)
    temporary_fit = fit_path.with_suffix(fit_path.suffix + ".tmp")
    temporary_predictions = prediction_path.with_suffix(
        prediction_path.suffix + ".tmp"
    )
    try:
        joblib.dump(artifact, temporary_fit, compress=3)
        combined.to_csv(temporary_predictions, index=False)
        temporary_fit.replace(fit_path)
        temporary_predictions.replace(prediction_path)
    finally:
        temporary_fit.unlink(missing_ok=True)
        temporary_predictions.unlink(missing_ok=True)
    return {"fit": fit_path, "predictions": prediction_path}
