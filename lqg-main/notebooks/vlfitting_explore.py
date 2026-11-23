"""Six-family exploratory VL2 fits, using the current empirical fitting core.

The older 0.2.3/0.2.4 notebooks keep their causal task-informed observer, alongside
the five current associative families.  This module owns selection/orchestration
only: all transition equations, likelihoods, gradients and learner optimization
come from :mod:`vlfitting`. Keeping this extension separate leaves an ongoing
2.1 fit and its source-version checkpoint identity unchanged.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd

import vlfitting as core
from cops_artifacts import load_joblib_portable

MODELS = ("no_learning", "ideal_observer", "positive_evidence", "rescorla_wagner",
          "pearce_hall", "dual_timescale")
SCHEMA = core.SCHEMA
EXTENSION_SCHEMA = "current-six-family-exploratory-v1"
READOUT_NAMES = core.READOUT_NAMES
save_fit = core.save_fit
load_fit = core.load_fit
audit_inputs = core.audit_inputs


def normalize_models(models=None):
    if models is None or isinstance(models, str) and models.lower() in {"all", "both"}:
        return MODELS
    requested = (models,) if isinstance(models, str) else tuple(models)
    aliases = {"perfect": "ideal_observer", "perfect_learning": "ideal_observer",
               "perfect_learner": "ideal_observer", "ideal": "ideal_observer",
               "pe": "positive_evidence", "accumulator": "positive_evidence",
               "rw": "rescorla_wagner", "ph": "pearce_hall", "dt": "dual_timescale",
               "double_learning": "dual_timescale", "double_timescale": "dual_timescale",
               "no_learn": "no_learning"}
    selected = tuple(dict.fromkeys(aliases.get(str(name).lower().replace("-", "_"),
        str(name).lower().replace("-", "_")) for name in requested))
    if not selected or set(selected)-set(MODELS):
        raise ValueError(f"models must select from {MODELS}")
    return selected


def _fold_numbers(value):
    if value is None:
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        value = (value,)
    try:
        values = tuple(value)
    except TypeError as error:
        raise ValueError("fold_numbers must contain positive integers") from error
    if not values or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                         or x < 1 for x in values) or len(set(values)) != len(values):
        raise ValueError("fold_numbers must contain unique positive integers")
    return tuple(sorted(int(x) for x in values))


def _set_common_prior(prepared, prior_sd_deg):
    """Use the same requested pre-session spatial prior for every family."""
    from vlfitting_beliefs import initialize_history_prior
    for history in prepared["histories"]:
        initialize_history_prior(history, prior_sd_deg=prior_sd_deg)


def _reference_values(dataset, prepared, *, prior_sd_deg, threshold_sd_points,
                      reward_rate_scale):
    from vlfitting_beliefs import prepare_ideal_reference

    sessions = {str(s["session_id"]): s for s in dataset["sessions"]}
    parts, timings = [], []
    for history, (alignment, rows), (start, stop) in zip(
            prepared["histories"], prepared["operators"], prepared["session_ranges"]):
        sid = str(prepared["frame"].session_id.iloc[start])
        session = dict(sessions[sid])
        session["steps"] = session["steps"].sort_values(
            ["trial", "step_onset_abs", "step"], kind="stable").reset_index(drop=True)
        started = time.perf_counter()
        reference = prepare_ideal_reference(session, history, prior_sd_deg=prior_sd_deg,
            threshold_sd_points=threshold_sd_points, reward_rate_scale=reward_rate_scale,
            store_snapshots=False)
        values = np.asarray(reference["values"], float)
        if values.shape != (len(session["steps"]), 2):
            raise ValueError(f"{sid}: ideal reference did not return original-step Nx2 values")
        parts.append(core._alignment_values(values, alignment, rows))
        timings.append(dict(session_id=sid, seconds=time.perf_counter()-started))
        print(f"Ideal reference ready: {len(parts)}/{len(prepared['histories'])}; {sid}", flush=True)
    values = np.concatenate(parts)
    if not np.isfinite(values).all():
        raise ValueError("Ideal reference has missing values on common scored intervals")
    return values, pd.DataFrame(timings)


def _fingerprint(dataset, config, prepared, reference):
    digest = hashlib.sha256(core._fingerprint(dataset, config, prepared).encode())
    for name in ("vlfitting_explore.py", "vlfitting_beliefs.py", "rewlearn.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    if reference is not None:
        digest.update(np.ascontiguousarray(reference).tobytes())
    return digest.hexdigest()[:20]


def fit_models(dataset, *, models=None, n_folds=5, cv_unit="auto", seed=2026,
               grid_shape=31, engine="auto", sensory_representation="sm3_undelayed",
               jax_precision="mixed", value_scaling="uniform_density",
               prior_sd_deg=12., threshold_sd_points=40., reward_rate_scale=1.,
               initial_rate=.5, eligibility_tau=.9, latency_spread_ms=25.,
               min_bout_age_sec=.10, max_gap_sec=.10, likelihood="event_exposure",
               optimizer="block_coordinate", n_starts=3, block_cycles=4, maxiter=120,
               learner_maxiter=80, gain_bounds=(0., 5.), eta_bounds=(0., 1.),
               slow_bounds=(.2, 4.), fast_min=1.5, min_gap=1., weight_bounds=(.25, .75),
               readout_backend="auto", l2=1e-5, session_weighting="equal",
               checkpoint_dir=None, resume=True, fit_by_animal=True,
               clip_acquisition_loss=True, n_jobs=1, missing_history_policy="error",
               fold_numbers=None):
    """Fit six current families on identical observations, folds and readout.

    ``ideal_observer`` is the causal task-informed observer retained from the
    exploratory notebooks. It infers an unknown center; it is NOT given the
    experiment's true center. It has no optimized learning parameters, but its
    behavioral readout is fitted just like the other families' readouts.
    ``prior_sd_deg=None`` requests a flat prior; the notebook-compatible default
    retains their broad 12-degree Gaussian prior for all families.
    """
    selected_models = normalize_models(models)
    fold_numbers = _fold_numbers(fold_numbers)
    likelihood = core.likelihoods.normalize_likelihood(likelihood)
    optimizer = str(optimizer).replace("-", "_")
    if optimizer not in {"block_coordinate", "joint"}:
        raise ValueError("optimizer must be block_coordinate or joint")
    session_weighting = {"equal_session": "equal"}.get(session_weighting, session_weighting)
    if session_weighting not in {"equal", "intervals"}:
        raise ValueError("session_weighting must be equal or intervals")
    for name, value in (("n_starts", n_starts), ("block_cycles", block_cycles), ("n_jobs", n_jobs)):
        if isinstance(value, (bool, np.bool_)) or int(value) != value or int(value) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite([threshold_sd_points, reward_rate_scale]).all() or min(threshold_sd_points, reward_rate_scale) <= 0:
        raise ValueError("threshold_sd_points and reward_rate_scale must be positive")
    if prior_sd_deg is not None and (not np.isfinite(prior_sd_deg) or prior_sd_deg <= 0):
        raise ValueError("prior_sd_deg must be positive, or None for a flat prior")
    if engine == "auto":
        engine = "jax" if importlib.util.find_spec("jax") else "numpy"
    if engine not in {"jax", "numpy"}:
        raise ValueError("engine must be auto, jax or numpy")
    bounds_config = dict(gain_bounds=gain_bounds, eta_bounds=eta_bounds, slow_bounds=slow_bounds,
                         fast_min=fast_min, min_gap=min_gap, weight_bounds=weight_bounds)
    for model in selected_models:
        if model != "ideal_observer":
            core.learner_coordinates(model, **bounds_config)
    config = dict(models=list(selected_models), n_folds=n_folds, cv_unit=cv_unit, seed=seed,
        grid_shape=grid_shape, engine=engine, sensory_representation=sensory_representation,
        jax_precision=jax_precision, value_scaling=value_scaling, prior_sd_deg=prior_sd_deg,
        threshold_sd_points=threshold_sd_points, reward_rate_scale=reward_rate_scale,
        initial_rate=initial_rate, eligibility_tau=eligibility_tau, latency_spread_ms=latency_spread_ms,
        min_bout_age_sec=min_bout_age_sec, max_gap_sec=max_gap_sec, likelihood=likelihood,
        optimizer=optimizer, n_starts=n_starts, block_cycles=block_cycles, maxiter=maxiter,
        learner_maxiter=learner_maxiter, **bounds_config, readout_backend=readout_backend,
        l2=l2, session_weighting=session_weighting, clip_acquisition_loss=bool(clip_acquisition_loss),
        n_jobs=int(n_jobs), missing_history_policy=missing_history_policy, fit_by_animal=fit_by_animal,
        fold_numbers=list(fold_numbers) if fold_numbers is not None else None,
        evaluation="cross_validated", readout_parameter_names=list(READOUT_NAMES),
        value_scale="physical_density_fixed", ph_variant="reward_triggered_release_timing",
        state_order="LRN", extension_schema=EXTENSION_SCHEMA,
        ideal_observer_kind="causal_task_informed_unknown_center",
        prior_type="uniform" if prior_sd_deg is None else "gaussian")
    started = time.perf_counter()
    animals = sorted(set(str(s.get("animal", dataset.get("animal", "unknown"))) for s in dataset["sessions"]))
    if len(animals) > 1 and fit_by_animal:
        outputs = []
        arguments = {k:v for k,v in config.items() if k in fit_models.__kwdefaults__}
        for animal in animals:
            subset = {**dataset, "animal": animal,
                "sessions": [s for s in dataset["sessions"] if str(s.get("animal")) == animal]}
            print(f"Fitting animal independently: {animal}", flush=True)
            outputs.append(fit_models(subset, **{**arguments, "fit_by_animal": False},
                checkpoint_dir=Path(checkpoint_dir)/animal if checkpoint_dir else None, resume=resume))
        output = {"schema": SCHEMA, "config": config, "animal": "both", "animal_fits": outputs,
            "convergence": [item for result in outputs for item in result["convergence"]],
            "timing": {"total_seconds":time.perf_counter()-started,
                "preprocessing_seconds":sum(r["timing"]["preprocessing_seconds"] for r in outputs),
                "animal_totals_seconds":dict(zip(animals, (r["timing"]["total_seconds"] for r in outputs)))}}
        for key in ("predictions", "fold_parameters", "metrics", "history_coverage"):
            output[key] = pd.concat([result[key] for result in outputs], ignore_index=True)
        return output
    prepared = core.prepare_dataset(dataset, grid_shape=grid_shape, engine=engine,
        sensory_representation=sensory_representation, initial_rate=initial_rate,
        eligibility_tau=eligibility_tau, latency_spread_ms=latency_spread_ms,
        min_bout_age_sec=min_bout_age_sec, max_gap_sec=max_gap_sec,
        jax_precision=jax_precision, value_scaling=value_scaling, missing_history_policy=missing_history_policy)
    _set_common_prior(prepared, prior_sd_deg)
    reference, reference_timing = (None, pd.DataFrame())
    reference_started = time.perf_counter()
    if "ideal_observer" in selected_models:
        reference, reference_timing = _reference_values(dataset, prepared, prior_sd_deg=prior_sd_deg,
            threshold_sd_points=threshold_sd_points, reward_rate_scale=reward_rate_scale)
    reference_seconds = time.perf_counter()-reference_started
    fingerprint = _fingerprint(dataset, config, prepared, reference)
    directory = Path(checkpoint_dir)/fingerprint if checkpoint_dir else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    frame = prepared["frame"]
    folds, actual_unit = core.make_folds(frame, n_folds=n_folds, cv_unit=cv_unit, seed=seed)
    planned_fold_count = len(folds)
    if fold_numbers is not None:
        unavailable = set(fold_numbers)-{job[0] for job in folds}
        if unavailable:
            raise ValueError(f"Requested fold_numbers {sorted(unavailable)} are unavailable")
        folds = [job for job in folds if job[0] in fold_numbers]
    config.update(actual_cv_unit=actual_unit, fitted_fold_numbers=[job[0] for job in folds],
                  partial_cv=len(folds) < planned_fold_count)
    cache, cache_lock = OrderedDict(), threading.RLock()

    def values_for_all(model, parameters, active=None):
        key = (model, tuple(sorted(parameters.items())), tuple(active) if active is not None else None)
        with cache_lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        if model == "ideal_observer":
            value = reference.copy()
            if active is not None:
                for enabled, (start, stop) in zip(active, prepared["session_ranges"]):
                    if not enabled:
                        value[start:stop] = 0.
        else:
            value = core.replay_aligned(prepared, model, parameters, active_sessions=active)
        with cache_lock:
            cache[key] = value
            while len(cache) > 12:
                cache.popitem(last=False)
        return value

    internal_models = [m for m in MODELS if m in selected_models or m == "no_learning"
                       or m == "rescorla_wagner" and "pearce_hall" in selected_models]

    def run_fold(job):
        fold, train, test, heldout = job
        arrays, scaling = core.static_arrays(frame, train)
        arrays["clip_acquisition_loss"] = np.asarray(bool(clip_acquisition_loss))
        weights = np.ones(len(frame))
        if session_weighting == "equal":
            weights = 1/frame.groupby("session_id")["session_id"].transform("size").to_numpy(float)
            weights /= np.mean(weights[train])
        fit_weight = weights*train
        active = tuple(bool(np.any(train[start:stop])) for start, stop in prepared["session_ranges"])
        values_for = lambda model, parameters: values_for_all(model, parameters, active)
        fitted, predictions, parameters, convergence = {}, [], [], []
        for model in internal_models:
            path = directory/f"fold_{fold:02d}_{model}.joblib" if directory else None
            if resume and path and path.is_file():
                saved = load_joblib_portable(path)
                if saved.get("fingerprint") != fingerprint:
                    raise ValueError(f"Checkpoint fingerprint mismatch: {path}")
                current = saved["fit"]
                current["values"] = values_for(model, current["parameters"])
                print(f"VL2 fold {fold}/{planned_fold_count}: {model} resumed", flush=True)
            else:
                print(f"VL2 fold {fold}/{planned_fold_count}: fitting {model}", flush=True)
                nested = fitted.get("rescorla_wagner" if model == "pearce_hall" else "no_learning")
                if model == "ideal_observer":
                    reference_started = time.perf_counter()
                    values = values_for(model, {})
                    current = core.fit_readout(arrays, values, fit_weight,
                        initial=nested["theta"] if nested else None, maxiter=maxiter,
                        readout_backend=readout_backend, likelihood=likelihood, l2=l2)
                    current.update(parameters={}, coordinates=np.empty(0), values=values,
                        start="fixed_reference", starts=[], learner_results=[],
                        seconds=time.perf_counter()-reference_started)
                else:
                    current = core._fit_family(model, arrays, fit_weight, values_for, nested=nested,
                        bounds_config=bounds_config, n_starts=n_starts, block_cycles=block_cycles,
                        maxiter=maxiter, learner_maxiter=learner_maxiter, optimizer=optimizer,
                        readout_backend=readout_backend, likelihood=likelihood, l2=l2, prepared=prepared)
                if path:
                    compact = {key:value for key,value in current.items() if key != "values"}
                    core._atomic_dump({"fingerprint": fingerprint, "fit": compact, "scaling": scaling}, path)
            fitted[model] = current
            if model not in selected_models:
                continue
            values = values_for_all(model, current["parameters"])
            predictions.append(core._prediction_table(frame, arrays, values, current["theta"], test,
                                                       model, fold, weights))
            nll = float(core.likelihoods.transition_nll(core.transition_rates(current["theta"], arrays, values),
                arrays["xi"], arrays["duration"], weight=fit_weight, likelihood=likelihood))
            flags = []
            if not current["success"]:
                flags.append("readout_optimizer")
            if any(not item["success"] for item in current.get("learner_results", [])):
                flags.append("learner_optimizer")
            if model == "pearce_hall" and current["parameters"]["alpha"] < .75:
                flags.append("low_gain_eta_weak_identification")
            for name, value in current["parameters"].items():
                domain = (eta_bounds if name == "eta" else weight_bounds if name == "fast_weight"
                          else slow_bounds if name == "alpha_slow" else gain_bounds)
                if model != "no_learning" and min(abs(value-domain[0]), abs(value-domain[1])) < 1e-4:
                    flags.append(name+"_at_boundary")
            if model == "dual_timescale":
                p = current["parameters"]
                if p["alpha_fast"]-max(fast_min, p["alpha_slow"]+min_gap) < 1e-4:
                    flags.append("fast_gain_at_lower_constraint")
            parameters.append({"animal": ",".join(animals), "model": model, "fold": fold,
                **current["parameters"], **dict(zip(READOUT_NAMES, current["theta"])),
                "training_nll":nll, "penalized_objective":current["objective"],
                "optimizer_success":current["success"], "optimizer_message":current["message"],
                "readout_backend":current["readout_backend"],
                "readout_projected_gradient_max":current.get("readout_projected_gradient_max", np.nan),
                "learner_optimizer_success":all(r["success"] for r in current.get("learner_results", [])),
                "learner_cycles":len(current.get("learner_results", [])),
                "selected_start":current.get("start"), "model_fit_seconds":current["seconds"],
                "heldout_groups":heldout, "review_flags":";".join(flags), "scaling":scaling})
            convergence.append({"animal": ",".join(animals), "model": model, "fold": fold,
                "starts":current.get("starts", []), "learner_results":current.get("learner_results", [])})
        return predictions, parameters, convergence

    if n_jobs == 1:
        completed = []
        for index, job in enumerate(folds, 1):
            completed.append(run_fold(job))
            print(f"VL2 folds finished: {index}/{len(folds)}", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        completed = []
        with ThreadPoolExecutor(max_workers=min(int(n_jobs), len(folds))) as executor:
            futures = [executor.submit(run_fold, job) for job in folds]
            for future in as_completed(futures):
                completed.append(future.result())
                print(f"VL2 folds finished: {len(completed)}/{len(folds)}", flush=True)
    predictions = [item for result in completed for item in result[0]]
    parameters = [item for result in completed for item in result[1]]
    output = {"schema":SCHEMA, "config":config, "animal":",".join(animals), "fingerprint":fingerprint,
        "predictions":pd.concat(predictions, ignore_index=True).sort_values(
            ["fold", "model", "session_id", "trial", "step"], kind="stable").reset_index(drop=True),
        "fold_parameters":pd.DataFrame(parameters).sort_values(["fold", "model"], kind="stable").reset_index(drop=True),
        "convergence":[item for result in completed for item in result[2]],
        "timing":{"total_seconds":time.perf_counter()-started,
                  "preprocessing_seconds":prepared["seconds"]+reference_seconds,
                  "history_preprocessing_seconds":prepared["seconds"],
                  "ideal_reference_seconds":reference_seconds,
                  "ideal_reference_sessions":reference_timing},
        "checkpoint_dir":str(directory) if directory else None,
        "history_coverage":prepared["history_coverage"]}
    import vlfitting_plot
    output["metrics"] = vlfitting_plot.cross_entropy_table(output)
    return output
