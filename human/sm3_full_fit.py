"""Explicit all-trial estimation using the unchanged distance-gated SM3 engine.

The stock initialization container supplies geometry, motion scaling and start
values. Its private joint-fitting worker receives every condition's complete
trial set. The returned artifact has no held-out or CV-posterior fields.
"""
from copy import deepcopy
import numpy as np
import pandas as pd


def all_trial_initialization(initialized):
    """Build one all-data training job without changing the CV initialization."""
    base = deepcopy(initialized)
    fits = sorted(base["fold_results"][0]["condition_fits"], key=lambda fit: fit["condition_index"])
    if len(fits) != len(base["conditions"]):
        raise ValueError("Initialization must retain every scientific condition")
    condition = np.asarray(base["condition_for_row"])
    covered = []
    for fit in fits:
        rows = np.flatnonzero(condition == fit["condition_index"] - 1)
        if not len(rows) or not np.asarray(base["_data"]["mask"])[rows].sum():
            raise ValueError("Every all-trial condition requires observations")
        fit["train_rows"] = rows.copy()
        # The stock worker only copies these labels; evaluation below is
        # explicitly in-sample, and the labels are removed before persistence.
        fit["test_rows"] = rows.copy()
        covered.extend(rows.tolist())
    if sorted(covered) != list(range(len(base["trial_idx"]))):
        raise ValueError("All-trial training must cover each original trial once")
    base["fold_results"] = [dict(fold=1, condition_fits=fits, block_history=[], initialization_only=True)]
    base["fold_for_row"] = np.ones(len(base["trial_idx"]), dtype=int)
    base["config"]["n_folds"] = 1
    return base


def convergence_summary(result, config):
    history = result["block_history"]
    success = bool(history) and all(bool(fit["optimizer_success"]) for fit in result["condition_fits"])
    count = len(history); budget = int(config["block_cycles"])
    improvement = threshold = None
    if count >= 2:
        previous, current = (float(entry["nll_per_obs"]) for entry in history[-2:])
        improvement = previous - current
        threshold = float(config["block_tol"]) * max(1.0, abs(previous))
        stopped = 0 <= improvement <= threshold
    else:
        # The engine records only post-cycle values. An early one-cycle stop
        # can only be its documented improvement test; a one-cycle budget
        # alone does not establish convergence.
        stopped = count > 0 and count < budget
    return dict(converged=bool(success and stopped), completed_cycles=count,
        last_cycle_improvement=improvement, stopping_threshold=threshold,
        reached_cycle_budget=count >= budget, optimizer_success=success)


def fit_all_trial_start(tid, initialized, sm3_defaults, *, maxiter, cycles, block_tol=1e-6):
    base = all_trial_initialization(initialized)
    shell = tid.fit_targetidsens3_distance_gated(base, optimize=False, n_jobs=1,
        maxiter=maxiter, block_cycles=cycles, block_tol=block_tol, **sm3_defaults)
    config = dict(shell["config"], optimize_independent=True)
    result = tid._targetidsens3_fold_worker(0, base, shell["difficulty"], config, shell["nontracking_emission_model"])
    data = tid._plot_data(base)
    actual_nll, actual_count = 0.0, 0
    objective_values, objective_weights = [], []
    for fit in result["condition_fits"]:
        rows = np.asarray(fit["train_rows"], dtype=int)
        expected = np.flatnonzero(np.asarray(base["condition_for_row"]) == fit["condition_index"] - 1)
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(fit["test_rows"], expected)
        local = dict(config, current_latency_seconds=fit["sensorimotor_latency_ms"] / 1000)
        evaluated = tid._evaluate_targetidsens3(tid._targetidsens_subset(data, rows),
            fit["sensory_sd_zero_speed"], fit["beta_velocity"], fit["sigma_motor"], fit["p_switch"],
            fit["acquisition_rate_per_s"], fit["loss_rate_per_s"], local,
            shell["nontracking_emission_model"], return_posterior=False)
        if evaluated["n_obs"] <= 0 or not np.isfinite(evaluated["nll_per_obs"]):
            raise ValueError("All-trial evaluation requires finite observed likelihood")
        fit["train_trial_count"] = len(rows)
        fit["train_input_observations"] = int(np.asarray(data["mask"])[rows].sum())
        fit["in_sample_rows"] = fit.pop("test_rows")
        fit["in_sample_nll_per_obs"] = evaluated["nll_per_obs"]
        fit["in_sample_n_obs"] = evaluated["n_obs"]
        actual_nll += evaluated["nll_per_obs"] * evaluated["n_obs"]
        actual_count += evaluated["n_obs"]
        objective_values.append(fit["train_nll_per_obs"])
        objective_weights.append(fit["train_input_observations"])
    result.pop("fold", None)
    result["fit_id"] = "all_trials"
    return dict(schema="targetidsens3-distance-gated-all-trials-v1",
        fit_design=dict(fit_role="all_trials", held_out=False,
            training_scope="Every exported original trial in each scientific condition; one optimized joint parameter vector",
            evaluation_scope="The same trials used for optimization; in-sample only", trial_sequences="Restart independently within every trial"),
        trial_idx=np.asarray(base["trial_idx"]).copy(), source_rows=np.asarray(base["source_rows"]).copy(),
        condition_for_row=np.asarray(base["condition_for_row"]).copy(), conditions=deepcopy(base["conditions"]),
        position_unit=base["position_unit"], config=config, difficulty=deepcopy(shell["difficulty"]),
        nontracking_emission_model=deepcopy(shell["nontracking_emission_model"]), fit_result=result,
        training_objective=float(np.average(objective_values, weights=objective_weights)),
        in_sample_metrics=dict(nll_per_observation=actual_nll / actual_count, n_observations=actual_count))


def select_all_trial_start(models):
    objectives = np.asarray([model["training_objective"] for model in models], float)
    if not len(objectives) or not np.isfinite(objectives).all():
        raise ValueError("All-trial start selection requires finite training likelihoods")
    best = int(np.argmin(objectives))
    selected = deepcopy(models[best])
    selected["optimizer_start_selection"] = dict(selected_start=best + 1, training_objectives=objectives.tolist(), criterion="minimum all-trial training objective; no held-out selection")
    return selected


def parameter_table(model):
    return pd.DataFrame([{key: value for key, value in fit.items() if key not in ("train_rows", "in_sample_rows")}
                         for fit in model["fit_result"]["condition_fits"]])
