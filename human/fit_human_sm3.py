"""Fit the existing distance-gated SM3 to one explicit human MATLAB export.

Whole-trial CV and source hashes are immutable within an output directory.
The two-state container is initialization only; every held-out sidecar comes
from an optimized three-state model that excluded its whole trial from fitting.
Optional all-trial parameter estimation is separate and never replaces CV states.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time

import numpy as np
import pandas as pd


STATE_ORDER = ("TLeft", "TRight", "NonTracking")
SEED = 20261124
BASE_DEFAULTS = dict(
    sensory_sd_bounds=(1e-3, 30.0), beta_velocity_bounds=(0.0, 3.0),
    sigma_bounds=(1e-3, 15.0), p_switch_bounds=(1e-4, .5),
    initial_sensory_sd=1e-3, sensorimotor_latency_bounds_ms=(60.0, 200.0),
)
SM3_DEFAULTS = dict(
    exclusion_radius=4.0, transition_width=.5, near_target_floor=.01,
    integration_step=.2, initial_tracking_probability=.99,
    hazard_rate_bounds=(1e-3, 20.0), difficulty_slope_bounds=(0.0, 3.0),
    initial_acquisition_rate=2.0, initial_loss_rate=.1,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def json_bytes(value):
    return (json.dumps(plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def immutable(path, content):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing immutable file differs: {path}; choose a new output directory")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def atomic_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_bytes(json_bytes(value))
    pending.replace(path)


def dump_model(path, model):
    import joblib
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    joblib.dump(model, pending, compress=3)
    pending.replace(path)


def assign_folds(data, n_folds=5, seed=SEED, existing=None):
    """Assign complete trials within each (background, visibility) cell."""
    if isinstance(n_folds, bool) or int(n_folds) != n_folds or n_folds < 2:
        raise ValueError("n_folds must be an integer of at least two")
    n_folds = int(n_folds)
    ids = np.asarray(data["trial_idx"], dtype=int)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Original trial identifiers must be unique")
    bg, vis = np.asarray(data["background"]), np.asarray(data["visibility"])
    assigned = np.zeros(len(ids), dtype=int)
    if len(ids) < n_folds:
        raise ValueError("At least one held-out trial is required in every requested fold")
    if existing is not None:
        table = pd.read_csv(existing, float_precision="round_trip")
        if table.trial_no.duplicated().any() or set(table.trial_no) != set(ids):
            raise ValueError("Supplied folds must contain every original trial exactly once")
        lookup = table.set_index("trial_no")
        labels = lookup.loc[ids, "fold"].to_numpy(float)
        if np.any(~np.isfinite(labels)) or np.any(labels != np.floor(labels)):
            raise ValueError("Supplied fold identifiers must be finite integers")
        assigned[:] = labels.astype(int)
        for name, expected in (("backgroundNoiseLvl", bg), ("targetVisibility", vis)):
            if not np.array_equal(lookup.loc[ids, name].to_numpy(float), expected):
                raise ValueError("Supplied folds have mismatched scientific conditions")
    else:
        rng = np.random.default_rng(seed)
        totals = np.zeros(n_folds, dtype=int)
        for pair in sorted(set(zip(bg, vis)), key=lambda pair: (pair[0], -pair[1])):
            rows = np.flatnonzero((bg == pair[0]) & (vis == pair[1]))
            counts = np.full(n_folds, len(rows) // n_folds, dtype=int)
            order = np.lexsort((rng.random(n_folds), totals))
            counts[order[:len(rows) % n_folds]] += 1
            for fold, held_out in enumerate(np.split(rng.permutation(rows), np.cumsum(counts)[:-1]), 1):
                assigned[held_out] = fold
            totals += counts
    if np.any(assigned < 1) or np.any(assigned > n_folds):
        raise ValueError("Every trial needs one fold identifier in 1..n_folds")
    for pair in set(zip(bg, vis)):
        rows = (bg == pair[0]) & (vis == pair[1])
        counts = np.bincount(assigned[rows], minlength=n_folds + 1)[1:]
        if counts.max() - counts.min() > 1 or np.any(len(np.flatnonzero(rows)) - counts < 1):
            raise ValueError(f"Folds must be condition-stratified with nonempty training support: {pair}")
    if np.any(np.bincount(assigned, minlength=n_folds + 1)[1:] == 0):
        raise ValueError("Every requested fold must contain held-out trials overall")
    return pd.DataFrame(dict(trial_no=ids, backgroundNoiseLvl=bg,
        targetVisibility=vis, fold=assigned, source_row=data["source_rows"]))


def normalized_posteriors(values, score):
    values = np.asarray(values, dtype=float)
    if values.shape != (*score.shape, 3):
        raise ValueError("Expected trial x step x three-state probabilities")
    supported = values[score]
    if (not np.all(np.isfinite(supported)) or np.any(supported < -1e-10)
            or not np.allclose(supported.sum(axis=1), 1, rtol=1e-7, atol=1e-9)):
        raise ValueError("Invalid probabilities on observed held-out steps")
    result = np.full_like(values, np.nan)
    supported = np.clip(supported, 0, 1)
    result[score] = supported / supported.sum(axis=1, keepdims=True)
    return result


def strict_map(probabilities):
    """0=N or a tied maximum; 1=initial-left; 2=initial-right; NaN=missing."""
    probabilities = np.asarray(probabilities, dtype=float)
    out = np.full(probabilities.shape[:-1], np.nan)
    valid = np.all(np.isfinite(probabilities), axis=-1)
    out[valid] = 0
    left, right, nontracking = np.moveaxis(probabilities, -1, 0)
    out[valid & (left > right) & (left > nontracking)] = 1
    out[valid & (right > left) & (right > nontracking)] = 2
    return out


def prediction_sidecar(model, data, meta):
    if model.get("fit_design", {}).get("held_out") is False:
        raise ValueError("An all-trial fit cannot be exported as held-out predictions")
    score = np.asarray(model["cv_observation_mask"], dtype=bool)
    if score.shape != data["mask"].shape or np.any(score & ~data["mask"]):
        raise ValueError("Model observation support exceeds exported valid gaze support")
    step = np.asarray(data["step"], dtype=float)
    finite_keys = np.isfinite(step) & (step >= 1) & (step == np.floor(step))
    if np.any(score & ~finite_keys):
        raise ValueError("Observed predictions lack original integer step identifiers")
    original = np.broadcast_to(np.asarray(data["trial_idx"])[:, None], step.shape)
    pairs = np.stack((original[finite_keys], step[finite_keys]), axis=1)
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("Duplicate original trial/step identifiers")
    folds = np.asarray(model["fold_for_row"], dtype=int)
    if folds.shape != (len(data["trial_idx"]),) or np.any(folds < 1):
        raise ValueError("Each complete trial requires one held-out fold")
    if not np.array_equal(model["trial_idx"], data["trial_idx"]):
        raise ValueError("Model and export trial order differs")
    centers = np.asarray(data.get("reward_center"), dtype=float)
    if centers.shape != (len(folds), 2):
        raise ValueError("Original physical reward centers are required for pCloser")
    distances_left = np.linalg.norm(data["x1"] - centers[:, None, :], axis=2)
    distances_right = np.linalg.norm(data["x2"] - centers[:, None, :], axis=2)
    closer_left = distances_left < distances_right
    closer_right = distances_right < distances_left
    closer_known = (np.isfinite(distances_left) & np.isfinite(distances_right)
                    & (closer_left | closer_right))
    sidecar = dict(trialIdx=original[finite_keys], step=step[finite_keys],
        tRelSec=np.asarray(data["t_rel"])[finite_keys],
        fold=np.broadcast_to(folds[:, None], step.shape)[finite_keys],
        scoreMask=score[finite_keys],
        condition=np.broadcast_to(np.asarray(model["condition_for_row"])[:, None] + 1, step.shape)[finite_keys],
        backgroundNoiseLvl=np.broadcast_to(data["background"][:, None], step.shape)[finite_keys],
        targetVisibility=np.broadcast_to(data["visibility"][:, None], step.shape)[finite_keys], meta=meta)
    for method in ("predictive", "filtered", "smoothed"):
        probabilities = normalized_posteriors(model["cv_" + method], score)
        hard = strict_map(probabilities)
        p_closer = np.where(closer_left, probabilities[:, :, 0], probabilities[:, :, 1])
        p_closer[~closer_known] = np.nan
        hard_closer = np.full(score.shape, np.nan)
        support = score & closer_known
        hard_closer[support] = 0
        tracked = support & (hard > 0)
        hard_closer[tracked] = np.where(
            (hard[tracked] == 1) == closer_left[tracked], 1, 2)
        sidecar[method] = dict(
            pTLeft=probabilities[:, :, 0][finite_keys],
            pTRight=probabilities[:, :, 1][finite_keys],
            pNonTracking=probabilities[:, :, 2][finite_keys],
            pCloser=p_closer[finite_keys], hardTLeft=hard[finite_keys],
            hardCloser=hard_closer[finite_keys])
    return sidecar


class Resources:
    """Sample the simultaneous resident memory of the whole process tree."""
    def __init__(self, path):
        self.path, self.stop = Path(path), threading.Event()
        self.result = dict(sample_interval_seconds=.1, samples=0,
            process_tree_peak_rss_bytes=0, peak_process_count=0,
            measurement="Sum of simultaneous parent/recursive-child RSS; shared pages can be counted twice; short spikes can be missed.")

    def __enter__(self):
        self.started = time.perf_counter()
        try:
            import psutil
            parent = psutil.Process()
            def sample():
                while not self.stop.is_set():
                    total, count = 0, 0
                    try:
                        processes = [parent] + parent.children(recursive=True)
                    except psutil.Error:
                        processes = [parent]
                    for process in processes:
                        try:
                            total += process.memory_info().rss
                            count += 1
                        except psutil.Error:
                            pass
                    self.result["samples"] += 1
                    self.result["process_tree_peak_rss_bytes"] = max(total, self.result["process_tree_peak_rss_bytes"])
                    self.result["peak_process_count"] = max(count, self.result["peak_process_count"])
                    self.stop.wait(.1)
            self.thread = threading.Thread(target=sample, daemon=True)
            self.thread.start()
        except ImportError:
            self.result["unavailable"] = "psutil unavailable; use an external whole-process-tree monitor"
            self.thread = None
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.result.update(elapsed_seconds=time.perf_counter() - self.started,
            exit_reason="success" if kind is None else str(error))
        atomic_json(self.path, self.result)


def start_parameters(index, seed):
    presets = ((1.0, .15, 2.5, 130.0), (.5, .05, 1.0, 90.0), (2.0, .4, 5.0, 180.0))
    if index < len(presets):
        sd, beta, sigma, latency = presets[index]
    else:
        rng = np.random.default_rng(seed + index)
        sd, beta, sigma, latency = np.exp(rng.uniform(-1, 1)), rng.uniform(0, .5), np.exp(rng.uniform(-.5, 1.5)), rng.uniform(70, 190)
    return dict(start_sensory_sd=sd, start_beta_velocity=beta,
                start_sigma=sigma, initial_sensorimotor_latency_ms=latency)


def training_objective(model, result):
    data = model["sensory_model"]["_data"]
    weights = [int(data["mask"][fit["train_rows"]].sum()) for fit in result["condition_fits"]]
    return float(np.average([fit["train_nll_per_obs"] for fit in result["condition_fits"]], weights=weights))


def refresh_cv_metrics(model):
    """Empty held-out condition cells contribute zero observations, not inf*0."""
    fits = [fit for result in model["fold_results"] for fit in result["condition_fits"]]
    for fit in fits:
        if not fit["test_n_obs"]:
            fit["test_nll_per_obs"] = np.nan
            fit["test_mean_p_nontracking"] = np.nan
    observed = [fit for fit in fits if fit["test_n_obs"] > 0]
    n_obs = sum(fit["test_n_obs"] for fit in observed)
    if not n_obs or any(not np.isfinite(fit["test_nll_per_obs"]) for fit in observed):
        raise ValueError("CV requires finite held-out observed likelihood")
    score = np.asarray(model["cv_observation_mask"], bool)
    if int(score.sum()) != n_obs:
        raise ValueError("CV observation counts differ from the held-out mask")
    model["cv_metrics"] = dict(n_observations=n_obs,
        nll_per_observation=sum(fit["test_nll_per_obs"] * fit["test_n_obs"] for fit in observed) / n_obs,
        mean_p_nontracking=float(np.mean(model["cv_smoothed"][:, :, 2][score])))
    return model


def select_starts(models):
    """Choose optimizer starts separately per fold, using training NLL only."""
    from copy import deepcopy
    selected = deepcopy(models[0])
    selections = []
    for index in range(len(selected["fold_results"])):
        objective = [training_objective(model, model["fold_results"][index]) for model in models]
        if not np.all(np.isfinite(objective)):
            raise ValueError("Nonfinite training objective in optimizer-start comparison")
        best = int(np.argmin(objective))
        selections.append(dict(fold=index + 1, selected_start=best + 1, training_objectives=objective))
        selected["fold_results"][index] = deepcopy(models[best]["fold_results"][index])
        selected["sensory_model"]["fold_results"][index] = deepcopy(models[best]["sensory_model"]["fold_results"][index])
        rows = np.asarray(selected["fold_for_row"]) == index + 1
        for key in ("cv_predictive", "cv_filtered", "cv_smoothed", "cv_prediction", "cv_mu", "cv_observation_mask"):
            selected[key][rows] = models[best][key][rows]
    refresh_cv_metrics(selected)
    selected["optimizer_start_selection"] = selections
    return selected


def fit_diagnostics(model):
    rows, history = [], []
    for result in model["fold_results"]:
        cycles = result["block_history"]
        for entry in cycles:
            history.append(dict(fold=result["fold"], **entry))
        improvement = None if len(cycles) < 2 else cycles[-2]["nll_per_obs"] - cycles[-1]["nll_per_obs"]
        for fit in result["condition_fits"]:
            record = {key: value for key, value in fit.items() if key not in ("train_rows", "test_rows")}
            record.update(fold=result["fold"], train_trial_count=len(fit["train_rows"]),
                test_trial_count=len(fit["test_rows"]), completed_cycles=len(cycles),
                last_cycle_improvement=improvement,
                reached_cycle_budget=len(cycles) >= model["config"]["block_cycles"])
            rows.append(record)
    return pd.DataFrame(rows), history


CV_OUTPUTS = ("sm3_model.joblib", "parameters_by_fold_condition.csv", "optimization_history.json",
              "fit_diagnostics.json", "heldout_predictions.mat", "heldout_predictions.csv")


def cv_complete(output):
    return all((Path(output) / name).is_file() for name in CV_OUTPUTS)


def run_all_trial_fit(tid, initialized, args, cv_config, make_initialization):
    """Append a separate final estimate; never rewrite a completed CV artifact."""
    import joblib
    try:
        from .sm3_full_fit import (fit_all_trial_start, select_all_trial_start,
                                   convergence_summary, parameter_table)
    except ImportError:
        from sm3_full_fit import (fit_all_trial_start, select_all_trial_start,
                                  convergence_summary, parameter_table)
    output = args.output.resolve() / "all_trials"
    output.mkdir(parents=True, exist_ok=True)
    helper = Path(__file__).with_name("sm3_full_fit.py")
    root = Path(__file__).resolve().parents[1]
    sources = dict(cv_config["source_hashes"], **{str(helper.relative_to(root)): sha256(helper)})
    config = dict(cv_config, schema="human-direct-sm3-all-trials-v1", fit_role="all_trials", held_out=False,
        parent_cv_fit_config_sha256=sha256(args.output / "fit_config.json"), source_hashes=sources,
        training_scope="All original exported trials in every condition; one joint parameter estimate",
        evaluation_scope="In-sample training data only; no held-out states exported")
    config.pop("n_folds", None); config.pop("folds_sha256", None)
    config.pop("sparse_heldout_condition_cells", None); config.pop("heldout_cell_policy", None)
    immutable(output / "fit_config.json", json_bytes(config))
    completed = output / "completion_manifest.json"
    if completed.is_file():
        manifest = json.loads(completed.read_text())
        for name, digest in manifest["files"].items():
            if sha256(output / name) != digest:
                raise ValueError("Completed all-trial artifact differs; preserve it and choose a new output directory")
        print("Reusing immutable completed all-trial estimate", flush=True)
        return
    models = []
    for index in range(args.starts):
        path = output / f"start_{index + 1:02d}.joblib"
        if path.is_file():
            model = joblib.load(path)
        else:
            base = initialized if index == 0 else make_initialization(index)
            print(f"Optimizing authentic SM3 all-trial start {index + 1}/{args.starts}", flush=True)
            model = fit_all_trial_start(tid, base, SM3_DEFAULTS, maxiter=args.maxiter,
                cycles=args.cycles, block_tol=1e-6)
            dump_model(path, model)
        if model.get("schema") != "targetidsens3-distance-gated-all-trials-v1" or not np.array_equal(model["trial_idx"], initialized["trial_idx"]):
            raise ValueError("All-trial checkpoint has a different role or original trial set")
        models.append(model)
    selected = select_all_trial_start(models)
    parameters = parameter_table(selected)
    starts = [dict(start=i + 1, training_objective=model["training_objective"],
                   convergence=convergence_summary(model["fit_result"], model["config"]))
              for i, model in enumerate(models)]
    convergence = convergence_summary(selected["fit_result"], selected["config"])
    dump_model(output / "sm3_model.joblib", selected)
    parameters.to_csv(output / "parameters_by_condition.csv", index=False, float_format="%.17g")
    atomic_json(output / "optimization_history.json", selected["fit_result"]["block_history"])
    selection = selected["optimizer_start_selection"]
    atomic_json(output / "fit_diagnostics.json", dict(schema="human-sm3-all-trials-diagnostics-v1", heldOut=False,
        nTrials=len(selected["trial_idx"]), training_objective=selected["training_objective"],
        in_sample_metrics=selected["in_sample_metrics"], selected_start=selection["selected_start"],
        training_objectives=selection["training_objectives"], optimizer_start_selection=selection,
        convergence=convergence, starts=starts, parameters=parameters.to_dict("records"),
        all_starts_converged=all(row["convergence"]["converged"] for row in starts),
        all_inner_optimizers_successful=all(row["convergence"]["optimizer_success"] for row in starts)))
    names = ["fit_config.json", "sm3_model.joblib", "parameters_by_condition.csv", "optimization_history.json", "fit_diagnostics.json"]
    names += [f"start_{i + 1:02d}.joblib" for i in range(args.starts)]
    atomic_json(completed, dict(schema="human-sm3-all-trials-completion-v1", files={name: sha256(output / name) for name in names}))


def profile_nll(tid, initialized, repeats):
    start = time.perf_counter()
    shell = tid.fit_targetidsens3_distance_gated(initialized, optimize=False, n_jobs=1, **SM3_DEFAULTS)
    data, config = initialized["_data"], shell["config"]
    cases = []
    for fit in shell["fold_results"][0]["condition_fits"]:
        local = dict(config, current_latency_seconds=fit["sensorimotor_latency_ms"] / 1000)
        cases.append((tid._targetidsens_subset(data, fit["train_rows"]), fit, local))
    def evaluate():
        out = []
        for subset, fit, local in cases:
            value = tid._evaluate_targetidsens3(subset, fit["sensory_sd_zero_speed"],
                fit["beta_velocity"], fit["sigma_motor"], fit["p_switch"],
                fit["acquisition_rate_per_s"], fit["loss_rate_per_s"], local,
                shell["nontracking_emission_model"], return_posterior=False)
            if not np.isfinite(value["nll_per_obs"]):
                raise ValueError("Nonfinite representative full NLL")
            out.append(value)
        return out
    evaluated = evaluate()
    warmup = time.perf_counter() - start
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        evaluate()
        timings.append(time.perf_counter() - start)
    return dict(warmup_seconds=warmup, full_training_fold_evaluation_seconds=timings,
        median_warmed_seconds=float(np.median(timings)), condition_evaluations=evaluated,
        note="Evaluates all six training-condition NLLs for one whole-trial fold; no optimizer or model fit ran.")


def run(args):
    import joblib
    from scipy.io import savemat
    from threadpoolctl import threadpool_limits
    root = Path(__file__).resolve().parents[1]
    notebooks = root / "lqg-main/notebooks"
    sys.path.insert(0, str(notebooks))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output / "runtime_cache/numba"))
    import tid
    import sm
    data = tid.load_tid_data(args.input, background_noise_gt=None, convert_to_degrees=True)
    if data["position_unit"] != "deg":
        raise ValueError("Verified display geometry and degree conversion are required")
    if len(data["trial_idx"]) != args.expected_trials or not np.array_equal(data["source_rows"], np.arange(args.expected_trials)):
        raise ValueError("Not every expected exported main trial survived the model loader")
    if len(set(zip(data["background"], data["visibility"]))) != args.expected_conditions:
        raise ValueError("Unexpected number of scientific conditions")
    folds = assign_folds(data, args.n_folds, args.seed, args.folds)
    counts = pd.Series(list(zip(data["background"], data["visibility"]))).value_counts()
    sparse = bool((counts < args.n_folds).any())
    fold_content = folds.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    immutable(output / "folds.csv", fold_content)
    sources = {str(path.relative_to(root)): sha256(path) for path in
        (Path(__file__), notebooks / "tid.py", notebooks / "sm.py", notebooks / "cops_eye.py",
         Path(__file__).with_name("sm3_full_fit.py"))}
    config = dict(schema="human-direct-sm3-cv-v1", input_export_sha256=sha256(args.input),
        raw_source_sha256=sha256(args.raw_source), source_hashes=sources,
        seed=args.seed, n_folds=args.n_folds, folds_sha256=hashlib.sha256(fold_content).hexdigest(),
        n_trials=len(data["trial_idx"]), background_noise_gt=None,
        sparse_heldout_condition_cells=sparse,
        heldout_cell_policy="Zero test trials in a condition/fold are allowed; every training condition and overall test fold remains nonempty",
        base_defaults=BASE_DEFAULTS, sm3_defaults=SM3_DEFAULTS,
        starts=[start_parameters(index, args.seed) for index in range(args.starts)],
        maxiter=args.maxiter, block_cycles=args.cycles, block_tol=1e-6,
        engine="Existing tid.py CPU/Numba + SciPy L-BFGS-B; no JAX/GPU",
        numba_available=sm._NUMBA_AVAILABLE,
        versions={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "numba", "joblib")},
        python=sys.version, platform=platform.platform(),
        scientific_note="All-2T joint sensory/motor/latency pilot fit without one-target calibration. Condition speed/process-Q scaling uses only known target motion across the export.")
    immutable(output / "fit_config.json", json_bytes(config))
    with threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        def make_initialization(index):
            return tid.fit_targetidsens(data, n_folds=args.n_folds, seed=args.seed,
                fold_for_row=folds.fold.to_numpy(), optimize=False, n_jobs=1,
                allow_sparse_conditions=sparse, **BASE_DEFAULTS, **start_parameters(index, args.seed))
        if cv_complete(output) and not args.profile_only:
            model = joblib.load(output / "sm3_model.joblib")
            if not np.array_equal(model["trial_idx"], data["trial_idx"]) or not np.array_equal(model["fold_for_row"], folds.fold):
                raise ValueError("Completed CV model differs from frozen original trial/fold mapping")
            print("Reusing completed CV artifacts without rewriting them", flush=True)
            if args.all_trial_fit:
                initialized = joblib.load(output / "initialized_base.joblib")
                run_all_trial_fit(tid, initialized, args, config, make_initialization)
            return
        initialized = make_initialization(0)
        if not (output / "initialized_base.joblib").is_file():
            dump_model(output / "initialized_base.joblib", initialized)
        if args.profile_only:
            value = profile_nll(tid, initialized, args.profile_repeats)
            atomic_json(output / "nll_profile.json", value)
            print(json.dumps(plain(value), indent=2), flush=True)
            return
        models = []
        for index in range(args.starts):
            checkpoint = output / f"start_{index + 1:02d}.joblib"
            if checkpoint.exists():
                print(f"Reusing trusted completed optimizer start {index + 1}", flush=True)
                models.append(joblib.load(checkpoint))
                continue
            base = initialized if index == 0 else make_initialization(index)
            print(f"Optimizing authentic SM3 start {index + 1}/{args.starts}", flush=True)
            model = tid.fit_targetidsens3_distance_gated(base, optimize=True,
                n_jobs=args.jobs, maxiter=args.maxiter, block_cycles=args.cycles,
                block_tol=1e-6, **SM3_DEFAULTS)
            refresh_cv_metrics(model)
            dump_model(checkpoint, model)
            models.append(model)
        model = select_starts(models)
        dump_model(output / "sm3_model.joblib", model)
        parameters, history = fit_diagnostics(model)
        parameters.to_csv(output / "parameters_by_fold_condition.csv", index=False)
        atomic_json(output / "optimization_history.json", history)
        atomic_json(output / "fit_diagnostics.json", dict(cv_metrics=model["cv_metrics"],
            optimizer_start_selection=model["optimizer_start_selection"],
            parameters=parameters.to_dict("records"),
            all_inner_optimizers_successful=bool(parameters.optimizer_success.all()),
            pilot_identifiability_note=config["scientific_note"]))
        meta = dict(rawSourceSha256=config["raw_source_sha256"],
            rawSourcePath=str(args.raw_source.resolve()), inputExportSha256=config["input_export_sha256"],
            inputExportPath=str(args.input.resolve()), heldOut=True,
            modelSchema=model["schema"], stateOrder=list(STATE_ORDER), foldSeed=args.seed,
            nFolds=args.n_folds, identityRule="initial-left-fixed", hardStateRule="strict-three-state-MAP; tied maxima are N",
            pCloserRule="unconditional probability of the physically reward-nearer target; distance ties are NaN",
            maskRule="All method fields are NaN outside cv_observation_mask; no states invented",
            sourceHashesJson=json.dumps(sources, sort_keys=True),
            fitConfigSha256=sha256(output / "fit_config.json"),
            createdUTC=datetime.now(timezone.utc).isoformat())
        sidecar = prediction_sidecar(model, data, meta)
        pending = output / "heldout_predictions.pending.mat"
        savemat(pending, {"hmm": sidecar}, do_compression=True, long_field_names=True)
        pending.replace(output / "heldout_predictions.mat")
        frame = {key: value for key, value in sidecar.items() if key not in (*("predictive", "filtered", "smoothed"), "meta")}
        for method in ("predictive", "filtered", "smoothed"):
            frame.update({method + "_" + key: value for key, value in sidecar[method].items()})
        pd.DataFrame(frame).to_csv(output / "heldout_predictions.csv", index=False)
        print(json.dumps(plain(dict(output=output, cv_metrics=model["cv_metrics"],
            predicted_steps=int(np.sum(model["cv_observation_mask"])))), indent=2), flush=True)
        if args.all_trial_fit:
            run_all_trial_fit(tid, initialized, args, config, make_initialization)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--raw-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=Path, help="Reuse an exact previous folds.csv for a convergence follow-up")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Whole-trial stratified folds; sparse test-condition cells are allowed, training cells must remain nonempty")
    parser.add_argument("--all-trial-fit", action="store_true", help="Also fit a separate final all-trial parameter estimate; never replaces held-out states")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--expected-trials", type=int, default=52)
    parser.add_argument("--expected-conditions", type=int, default=6)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile-repeats", type=int, default=5)
    args = parser.parse_args(argv)
    if args.n_folds < 2:
        parser.error("--n-folds must be at least two")
    if min(args.cycles, args.maxiter, args.starts, args.jobs, args.profile_repeats) < 1:
        parser.error("Iteration, start, worker and repeat counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    resource_name = "profile_resources.json" if args.profile_only else "fit_resources.json"
    resource_path = args.output / resource_name
    if not args.profile_only and cv_complete(args.output):
        directory = args.output / "all_trials"
        directory.mkdir(parents=True, exist_ok=True)
        resource_path = directory / ("resume_resources_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    with Resources(resource_path):
        run(args)


if __name__ == "__main__":
    main()
