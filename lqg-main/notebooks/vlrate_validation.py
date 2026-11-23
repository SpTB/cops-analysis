"""Staged validation of spatial rate learners and eligibility formulations.

This module does not implement a learner. All recurrences and transition
likelihoods are delegated to ``vlrecover``. Controlled exposure, fixed-history
counterfactuals, and newly generated parameter recovery are reported separately.
The default initial expectation is retained at 0.5 rewards/eligible second.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrecover
import vlrate
import vlsim
import vlph_dynamics as dynamics
import vlph_controlled_audit as controlled


SCHEMA = "spatial-rate-validation-v1"
UPDATE_MODES = ("legacy", "rate_local", "rate_shared")


if vlrecover.jax is not None:
    def _trace_bank(vectors,arrays):
        return vlrecover.jax.vmap(lambda vector:
            vlrecover._associative_internal_trace_impl_jax(vector,arrays,2)[1])(vectors)
    _trace_bank_jit = vlrecover.jax.jit(_trace_bank)


def rate_configuration(base, update, *, grid_size=None, initial_rate=.5,
                       reference_area_deg2=1., maximum_rate_per_s=30.):
    """Copy a design and set identical simulation/replay semantics.

    The physical-density behavioral scale is anchored to the original design's
    legacy cell area once, not independently estimated for each candidate/grid.
    This is unit conversion, not a new readout fit. Alpha is an update gain in
    the new modes; it is not quantitatively interchangeable with legacy alpha.
    """
    if update not in UPDATE_MODES:
        raise ValueError(f"update must be one of {UPDATE_MODES}")
    if not np.isfinite(initial_rate) or initial_rate <= 0:
        raise ValueError("initial_rate must be positive and finite")
    if not np.isfinite(reference_area_deg2) or reference_area_deg2 <= 0:
        raise ValueError("reference_area_deg2 must be positive and finite")
    if maximum_rate_per_s <= initial_rate or not np.isfinite(maximum_rate_per_s):
        raise ValueError("maximum_rate_per_s must exceed initial_rate")
    config = copy.deepcopy(base)
    replay, simulator = config["replay_kwargs"], config["simulator_kwargs"]
    original_n = int(replay["belief_grid_shape"])
    original_half = float(simulator["environment_kwargs"]["geometry"]["normalized_unit_deg"])
    conversion = config.get("rate_validation_density_scale")
    if conversion is None:
        cell_area = (2*original_half/(original_n-1))**2
        conversion = float(replay["rw_value_difference_scale"])/cell_area
    if grid_size is not None:
        if int(grid_size) != grid_size or int(grid_size) < 3:
            raise ValueError("grid_size must be an integer >= 3")
        replay["belief_grid_shape"] = simulator["belief_grid_shape"] = int(grid_size)
    common = dict(associative_update=update,
                  associative_reference_area_deg2=float(reference_area_deg2),
                  associative_max_rate_per_s=float(maximum_rate_per_s),
                  rw_initial_reward_rate_per_s=float(initial_rate))
    replay.update(common)
    simulator.update(common)
    if update != "legacy":
        replay["rw_value_difference_scale"] = float(conversion)
        # simulate_family_sessions supplies value_difference_scale from replay.
        simulator["value_difference_scale"] = float(conversion)
    config["rate_validation_density_scale"] = float(conversion)
    config["rate_validation_schema"] = SCHEMA
    # Validation scores the actual generating FIFO, not the older nominal-lag
    # approximation. Legacy learner recurrence is retained, alignment is explicit.
    config["transition_alignment"] = "simulator"
    config["resume_legacy_checkpoints"] = False
    return config


def controlled_arrays(update="rate_local", *, grid_size=31, duration=180.,
                      initial_rate=.5, sensory_sd=.75):
    """Imposed old-site/reversal/new-site exposure, not a simulated session."""
    arrays = controlled.controlled_prepared(
        grid_size=grid_size, duration=duration,
        initial_expected_rate=initial_rate, sensory_sd=sensory_sd,
    )
    options = vlrate.settings(dict(associative_update=update,
        associative_reference_area_deg2=1., associative_max_rate_per_s=30.))
    axis = vlrate.grid_axis(grid_size, 10.793, update)
    xx, yy = np.meshgrid(axis, axis)
    arrays["grid"] = np.c_[xx.ravel(), yy.ravel()]
    cell_area = float(np.diff(axis)[0]**2)
    field, scale, cap = vlrate.initial_field(
        np.full(grid_size**2, 1./grid_size**2), initial_rate,
        1/30, options,
    )
    arrays.update(initial_shape=field, initial_reward_rate=np.asarray(scale),
        maximum_shape=np.asarray(cap), grid_cell_area=np.asarray(cell_area),
        associative_update_code=np.asarray(options["code"], dtype=np.int32),
        associative_reference_area=np.asarray(options["reference_area_deg2"]))
    # A fixed physical density scale, shared across all grids and modes. Legacy
    # trace target_values must be converted after evaluation for this diagnostic.
    arrays["value_scale"] = np.asarray(1.)
    return arrays


def trace_metrics(trace, prepared):
    """Calibration/learning diagnostics; not an exact reward likelihood."""
    pre = np.asarray(trace["eligible_duration_pre_reward_sec"])
    post = np.asarray(trace["eligible_duration_post_reward_sec"])
    events = np.asarray(trace["has_reward"], bool)
    exposure = float(np.sum(pre+post))
    predicted = float(np.sum(
        pre*np.asarray(trace["expected_rate_pre_segment_per_s"])
        +post*np.asarray(trace["expected_rate_post_segment_per_s"])))
    n_rewards = int(events.sum())
    delta = np.asarray(trace["delta_pre_step"])
    events_surprise = np.asarray(trace["reward_surprise"])[events]
    metric = dict(n_rewards=n_rewards, eligible_sec=exposure,
        observed_rate_per_eligible_sec=n_rewards/max(exposure, 1e-12),
        predicted_count=predicted,
        predicted_count_ratio=predicted/max(n_rewards, 1),
        median_reward_surprise=float(np.median(events_surprise)) if n_rewards else np.nan,
        median_associability=float(np.median(trace["associability_pre_step"])),
        sd_associability=float(np.std(trace["associability_pre_step"])),
        delta_rms=float(np.sqrt(np.mean(delta**2))),
        clipped_value_fraction=float(np.mean(abs(delta) >= 1-1e-12))
            if bool(prepared["clip_value_difference"]) else 0.)
    for key in ("negative_update_l1", "positive_update_l1"):
        if key in trace:
            metric["total_"+key] = float(np.sum(trace[key]))
    for key in ("negative_clip_l1","positive_clip_l1"):
        if key in trace:
            metric["total_"+key] = float(np.sum(trace[key]))
    if "field_min_post_step" in trace:
        metric["fraction_steps_any_field_floor"] = float(np.mean(
            np.asarray(trace["field_min_post_step"]) <= 1.00001e-9))
        metric["minimum_field"] = float(np.min(trace["field_min_post_step"]))
    if "field_max_post_step" in trace:
        metric["fraction_steps_any_field_cap"] = float(np.mean(
            np.asarray(trace["field_max_post_step"]) >= float(prepared["maximum_shape"])*(1-1e-12)))
        metric["maximum_field"] = float(np.max(trace["field_max_post_step"]))
    # Raw sums vary with number of quadrature cells. The physical spatial
    # integrals are comparable across meshes and legacy field representations.
    area = float(prepared.get("grid_cell_area",vlrate.cell_area(prepared["grid"])))
    multiplier = float(prepared["initial_reward_rate"])
    for key in ("negative_update_l1","positive_update_l1","negative_clip_l1","positive_clip_l1"):
        if "total_"+key in metric:
            metric["total_"+key+"_physical_spatial_integral"] = metric["total_"+key]*area*multiplier
    for which in ("minimum","maximum"):
        if which+"_field" in metric:
            metric[which+"_physical_rate_per_s"] = metric[which+"_field"]*multiplier
    return metric


def run_controlled(*, grids=(21,31,61), modes=UPDATE_MODES,
                   alphas=(.1,.5,1.), eta=.5, duration=180.):
    """Grid convergence at fixed physical SD/gain; no behavioral generation."""
    rows, curves = [], []
    for mode in modes:
        for alpha in alphas:
            for grid_size in grids:
                arrays = controlled_arrays(mode, grid_size=grid_size, duration=duration)
                started = time.perf_counter()
                trace = vlrecover.associative_internal_trace(
                    "pearce_hall", dict(alpha=float(alpha), eta=float(eta)), arrays)
                info = dict(update=mode, alpha=float(alpha), eta=float(eta),
                            grid_size=int(grid_size), seconds=time.perf_counter()-started)
                rows.append(dict(**info, **trace_metrics(trace, arrays)))
                n = len(arrays["onset"])
                frame = pd.DataFrame({key:value for key,value in trace.items()
                    if np.shape(value) == (n,)})
                frame["time_sec"] = arrays["onset"]
                for key,value in info.items():
                    frame[key] = value
                # Readout-only conversion makes the legacy diagnostic spatial
                # density comparable, without altering its original learning.
                factor = 1/float(arrays["grid_cell_area"]) if mode == "legacy" else 1.
                frame["value_contrast_density"] = np.diff(
                    trace["target_values_pre_step"], axis=1)[:,0]*(-factor)
                curves.append(frame)
    result = dict(summary=pd.DataFrame(rows), curves=pd.concat(curves, ignore_index=True))
    result["grid_convergence"] = grid_convergence(result)
    return result


def grid_convergence(result):
    """Finite-mesh error relative to the finest tested mesh, not zero-error proof."""
    rows = []
    for (mode,alpha),group in result["curves"].groupby(["update","alpha"]):
        reference_n = int(group.grid_size.max())
        reference = group.loc[group.grid_size==reference_n]
        for size,frame in group.groupby("grid_size"):
            row = dict(update=mode,alpha=float(alpha),grid_size=int(size),reference_grid_size=reference_n)
            for key in ("expected_rate_pre_segment_per_s","value_contrast_density","associability_pre_step"):
                error = frame[key].to_numpy()-reference[key].to_numpy()
                denominator = max(float(np.sqrt(np.mean(reference[key].to_numpy()**2))),1e-15)
                row[key+"_relative_rms_error"] = float(np.sqrt(np.mean(error**2))/denominator)
                row[key+"_max_abs_error"] = float(np.max(abs(error)))
            rows.append(row)
    return pd.DataFrame(rows)


def replay_history(source_directory, *, source_alpha=.5, replicate=0,
                   source_eta=.5, modes=UPDATE_MODES, eta_values=(.1,.5,1.),
                   include_gain_matched=True):
    """Paired counterfactuals on an exact saved baseline history.

    Reward calibration and eta contrasts are descriptive; these data were NOT
    generated by either new formulation, so this function is not recovery.
    """
    directory = vlrecover.resolve_host_path(source_directory)
    settings = json.loads((directory/"settings.json").read_text())
    saved = vlsim.load_joblib_portable(directory/
        f"alpha_{source_alpha:g}_eta_{source_eta:g}_rep_{replicate:02d}.joblib")
    if saved.get("history") is None:
        raise ValueError("Source must retain its exact history")
    rows, sensitivity = [], []
    for mode in modes:
        config = rate_configuration(settings["design"], mode)
        prepared = vlrecover._prepare_associative_jax_session(saved["history"], config)
        gains = [("same_numeric_alpha",float(source_alpha))]
        if mode != "legacy" and include_gain_matched:
            original = settings["design"]
            original_n = int(original["replay_kwargs"]["belief_grid_shape"])
            half = original["simulator_kwargs"]["environment_kwargs"]["geometry"]["normalized_unit_deg"]
            legacy_area = (2*half/(original_n-1))**2
            gains.append(("legacy_rate_gain_matched",float(source_alpha)*.5*legacy_area))
        vectors = [(a,float(e),0.) for _,a in gains for e in eta_values]
        arrays = {key:vlrecover.jnp.asarray(value) for key,value in prepared.items()}
        trace_started = time.perf_counter()
        bank = _trace_bank_jit(vlrecover.jnp.asarray(vectors,dtype=arrays["initial_shape"].dtype),arrays)
        bank = {key:np.asarray(value) for key,value in bank.items()}
        trace_seconds = (time.perf_counter()-trace_started)/len(vectors)
        trace_cursor = 0
        for control,alpha in gains:
            predictions = {}
            for eta in eta_values:
                started = time.perf_counter()
                trace = {key:value[trace_cursor] for key,value in bank.items()}
                trace_cursor += 1
                probabilities, _ = dynamics._probabilities(trace["delta_pre_step"], prepared)
                predictions[float(eta)] = probabilities
                following = np.asarray(prepared["following_state"])
                nll = -np.log(np.maximum(probabilities[np.arange(len(following)),following], 1e-300)).sum()
                rows.append(dict(source_alpha=float(source_alpha), replicate=int(replicate),
                    update=mode, control=control, alpha=alpha, eta=float(eta),
                    transition_nll=float(nll), seconds=time.perf_counter()-started+trace_seconds,
                    **trace_metrics(trace, prepared)))
            low, high = predictions[float(min(eta_values))], predictions[float(max(eta_values))]
            sensitivity.append(dict(source_alpha=float(source_alpha), replicate=int(replicate),
                update=mode,control=control,alpha=alpha,
                eta_low=float(min(eta_values)), eta_high=float(max(eta_values)),
                probability_rms=float(np.sqrt(np.mean((low-high)**2))),
                conditional_kl_total=float(np.maximum(dynamics._kl(low,high),0).sum())))
    return dict(metrics=pd.DataFrame(rows), sensitivity=pd.DataFrame(sensitivity))


def run_replays(source_directory, output_dir, *, source_alphas=(.25,.5,1.),
                replicates=(0,1,2), source_eta=.5, modes=UPDATE_MODES,
                eta_values=(.1,.5,1.), n_jobs=1, resume=True,include_gain_matched=True):
    """Checkpoint each matched-history replay; never touch source artifacts."""
    import joblib
    source_directory = vlrecover.resolve_host_path(source_directory)
    settings = dict(schema=SCHEMA,learner_schema=vlrate.SCHEMA,
        source_settings=json.loads((source_directory/"settings.json").read_text()),
        source_alphas=list(source_alphas),replicates=list(replicates),
        source_eta=float(source_eta),modes=list(modes),eta_values=list(eta_values),
        include_gain_matched=bool(include_gain_matched),
        interpretation="counterfactual replays on legacy-generated histories; not recovery")
    payload = json.dumps(settings,sort_keys=True,default=dynamics._json)
    directory = Path(output_dir)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"settings.json").write_text(payload,encoding="utf-8")
    jobs = [(float(a),int(r)) for a in source_alphas for r in replicates]
    def one(alpha,rep):
        path = directory/f"alpha{alpha:g}_rep{rep:02d}.joblib"
        if resume and path.is_file():
            return vlsim.load_joblib_portable(path),True
        result = replay_history(source_directory,source_alpha=alpha,replicate=rep,
            source_eta=source_eta,modes=modes,eta_values=eta_values,
            include_gain_matched=include_gain_matched)
        joblib.dump(result,path,compress=3)
        return result,False
    if int(n_jobs)>1:
        if any(device.platform != "cpu" for device in vlrecover.jax.devices()):
            raise ValueError("Use n_jobs=1 for a shared GPU")
        from joblib import Parallel,delayed,parallel_config
        with parallel_config(backend="loky",inner_max_num_threads=1):
            outputs = Parallel(n_jobs=int(n_jobs),return_as="generator_unordered")(
                delayed(one)(alpha,rep) for alpha,rep in jobs)
    else:
        outputs = (one(alpha,rep) for alpha,rep in jobs)
    results = []
    print(f"Matched-history validations finished: 0/{len(jobs)}",flush=True)
    for index,(result,reused) in enumerate(outputs,1):
        results.append(result)
        print(f"Matched-history validations finished: {index}/{len(jobs)} "
              f"({'loaded' if reused else 'computed'})",flush=True)
    result = dict(settings=settings,directory=str(directory),
        **{key:pd.concat([r[key] for r in results],ignore_index=True)
           for key in ("metrics","sensitivity")})
    for key in ("metrics","sensitivity"):
        result[key].to_csv(directory/f"{key}.csv",index=False)
    joblib.dump(result,directory/"matched_replays.joblib",compress=3)
    return result


def candidate_table(alphas=(.1,.25,.5,.75,1.), etas=(0.,.1,.25,.5,.75,1.)):
    """Explicit finite alpha/eta bank; truth must be included by the caller."""
    values = [np.atleast_1d(np.asarray(x,float)) for x in (alphas,etas)]
    if any(x.ndim != 1 or not len(x) or not np.all(np.isfinite(x))
           or np.any((x<0)|(x>1)) for x in values):
        raise ValueError("Nonempty finite alpha/eta candidates in [0,1] required")
    return pd.DataFrame([(a,e) for a in values[0] for e in values[1]], columns=["alpha","eta"])


if vlrecover.jax is not None:
    def _candidate_nlls(vectors, arrays):
        return vlrecover.jax.vmap(lambda v:vlrecover._associative_total_objective_jax(
            v, arrays, 2, False))(vectors)
    _candidate_nlls_jit = vlrecover.jax.jit(_candidate_nlls)


def fit_candidate_bank(sessions, config, *, alphas=(.1,.25,.5,.75,1.),
                       etas=(0.,.1,.25,.5,.75,1.), batch_size=30,verbose=False):
    """Known-readout finite-grid fit using the unchanged production likelihood."""
    table = candidate_table(alphas,etas)
    arrays = vlrecover._stack_associative_jax_sessions(sessions,config)
    nll = []
    for offset in range(0,len(table),int(batch_size)):
        vectors = vlrecover.jnp.asarray(table.iloc[offset:offset+int(batch_size)].to_numpy(),
                                       dtype=arrays["initial_shape"].dtype)
        nll.extend(np.asarray(_candidate_nlls_jit(vectors,arrays)).tolist())
        if verbose:
            print(f"Candidate likelihoods finished: {min(offset+int(batch_size),len(table))}/{len(table)}",flush=True)
    table["nll"] = nll
    if not np.isfinite(table.nll).all():
        raise RuntimeError("Nonfinite likelihood in candidate bank")
    return table


def summarize_recovery_bank(bank, true_alpha, true_eta):
    """Profiled and known-alpha recovery, with explicit finite-grid qualification."""
    bank = pd.DataFrame(bank)
    truth = np.isclose(bank.alpha,true_alpha)&np.isclose(bank.eta,true_eta)
    if not truth.any():
        raise ValueError("Generating parameters must be included in the candidate bank")
    best = bank.loc[bank.nll.idxmin()]
    fixed = bank.loc[np.isclose(bank.alpha,true_alpha)]
    fixed_best = fixed.loc[fixed.nll.idxmin()]
    eta_profile = bank.groupby("eta",sort=True).nll.min().sort_values()
    return dict(true_alpha=float(true_alpha),true_eta=float(true_eta),
        recovered_alpha=float(best.alpha),recovered_eta=float(best.eta),
        recovered_eta_known_alpha=float(fixed_best.eta),
        nll_best=float(best.nll),nll_truth=float(bank.loc[truth,"nll"].min()),
        eta_profile_margin=float(eta_profile.iloc[1]-eta_profile.iloc[0]) if len(eta_profile)>1 else np.nan,
        exact_eta_grid_recovery=bool(np.isclose(best.eta,true_eta)),
        exact_eta_grid_recovery_known_alpha=bool(np.isclose(fixed_best.eta,true_eta)))


def run_generative_recovery(base_config, output_dir, *, modes=("rate_local","rate_shared"),
        true_alpha=.5, true_etas=(.1,.5,1.), replicates=(0,1),
        alpha_candidates=(.1,.25,.5,.75,1.), eta_candidates=(0.,.1,.25,.5,.75,1.),
        batch_size=30, resume=True,n_jobs=1):
    """New closed-loop histories from each formulation, fixed known readout.

    Alpha and eta are fitted by a transparent finite bank, not continuously.
    Initial states, environment and random streams are matched across modes;
    behavioral/reward histories can diverge because each learner acts on its
    own learned field. Each session is simulated once for all candidates.
    """
    import joblib
    bank = candidate_table(alpha_candidates,eta_candidates)
    for eta in true_etas:
        summarize_recovery_bank(bank.assign(nll=0.),true_alpha,eta)
    settings = dict(schema=SCHEMA,learner_schema=vlrate.SCHEMA,
        base_config=base_config,modes=list(modes),
        likelihood_alignment="simulator",
        true_alpha=float(true_alpha),true_etas=list(true_etas),replicates=list(replicates),
        alpha_candidates=list(alpha_candidates),eta_candidates=list(eta_candidates),
        estimation="finite candidate bank; fixed known readout; independent generative histories")
    payload = json.dumps(settings,sort_keys=True,default=dynamics._json)
    directory = Path(output_dir)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"settings.json").write_text(payload,encoding="utf-8")
    jobs = [(m,float(e),int(r)) for m in modes for e in true_etas for r in replicates]
    rows, banks = [], []
    print(f"Rate-formulation recoveries finished: 0/{len(jobs)}",flush=True)
    def one(index,job):
        mode,eta,rep = job
        path = directory/f"{mode}_eta{eta:g}_rep{rep:02d}.joblib"
        if resume and path.is_file():
            result = vlsim.load_joblib_portable(path)
            reused = True
        else:
            config = rate_configuration(base_config,mode)
            print(f"Starting formulation recovery {index}/{len(jobs)}: {mode}, "
                  f"eta={eta:g}, repeat={rep+1}",flush=True)
            started = time.perf_counter()
            simulations = vlrecover.simulate_family_sessions("pearce_hall",
                dict(alpha=float(true_alpha),eta=eta),config,replicate=rep)
            simulation_seconds = time.perf_counter()-started
            print(f"  Simulation finished in {simulation_seconds:.1f}s",flush=True)
            fit_started = time.perf_counter()
            fitted = fit_candidate_bank(simulations,config,alphas=alpha_candidates,
                                        etas=eta_candidates,batch_size=batch_size,verbose=True)
            summary = summarize_recovery_bank(fitted,true_alpha,eta)
            for prefix,parameters in (("generating",dict(alpha=float(true_alpha),eta=eta)),
                    ("recovered",dict(alpha=summary["recovered_alpha"],eta=summary["recovered_eta"]))):
                prepared = vlrecover._prepare_associative_jax_session(simulations[0],config)
                trace = vlrecover.associative_internal_trace("pearce_hall",parameters,prepared)
                summary.update({prefix+"_"+key:value for key,value in trace_metrics(trace,prepared).items()})
            result = dict(summary=dict(update=mode,replicate=rep,
                simulation_seconds=simulation_seconds,fit_seconds=time.perf_counter()-fit_started,
                n_trials=int(config["simulator_kwargs"]["n_trials"]),
                n_sessions=int(config["n_sessions"]),**summary),bank=fitted)
            # Small results only; simulation arrays are released before the next job.
            joblib.dump(result,path,compress=3)
            del simulations
            reused = False
        return result,reused
    if int(n_jobs)>1:
        if any(device.platform != "cpu" for device in vlrecover.jax.devices()):
            raise ValueError("Use n_jobs=1 for a shared GPU")
        from joblib import Parallel,delayed,parallel_config
        with parallel_config(backend="loky",inner_max_num_threads=1):
            outputs = Parallel(n_jobs=int(n_jobs),return_as="generator_unordered")(
                delayed(one)(index,job) for index,job in enumerate(jobs,1))
    else:
        outputs = (one(index,job) for index,job in enumerate(jobs,1))
    for index,(result,reused) in enumerate(outputs,1):
        rows.append(result["summary"])
        frame = result["bank"].copy()
        for key in ("update","replicate","true_alpha","true_eta"):
            frame[key] = result["summary"][key]
        banks.append(frame)
        mode,eta = result["summary"]["update"],result["summary"]["true_eta"]
        print(f"Rate-formulation recoveries finished: {index}/{len(jobs)} "
              f"({mode}; eta={eta:g}; {'loaded' if reused else 'computed'})",flush=True)
    result = dict(settings=settings,directory=str(directory),
        recovery=pd.DataFrame(rows),bank=pd.concat(banks,ignore_index=True))
    for key in ("recovery","bank"):
        result[key].to_csv(directory/f"{key}.csv",index=False)
    joblib.dump(result,directory/"generative_recovery.joblib",compress=3)
    return result


def plot_recovery(result):
    """Profile evidence and recovery; not a large-sample performance estimate."""
    import matplotlib.pyplot as plt
    table,bank = result["recovery"],result["bank"]
    modes = tuple(table["update"].unique())
    fig,axes = plt.subplots(2,len(modes),figsize=(6*len(modes),8),squeeze=False,
                          constrained_layout=True)
    for column,mode in enumerate(modes):
        group = table.loc[table["update"]==mode]
        for rep,part in group.groupby("replicate"):
            part = part.sort_values("true_eta")
            line, = axes[0,column].plot(part.true_eta,part.recovered_eta,"o-",label=f"repeat {rep+1}")
            axes[0,column].plot(part.true_eta,part.recovered_eta_known_alpha,"x--",alpha=.6,
                                color=line.get_color())
        axes[0,column].plot([0,1],[0,1],"k:")
        axes[0,column].set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel="Generating eta",
                                 ylabel="Recovered eta (solid: alpha fitted; dashed: known)",title=mode)
        axes[0,column].legend(fontsize=8)
        selected = bank.loc[bank["update"]==mode]
        for (truth,rep),part in selected.groupby(["true_eta","replicate"]):
            profile = part.groupby("eta").nll.min()
            axes[1,column].plot(profile.index,profile-profile.min(),".-",
                label=f"true eta {truth:g}, repeat {rep+1}")
        axes[1,column].set(xlabel="Candidate eta (alpha profiled)",ylabel="Delta total transition NLL")
        axes[1,column].legend(fontsize=7)
        for ax in axes[:,column]:
            ax.grid(alpha=.2)
    fig.suptitle("Newly generated histories: known-readout, finite-grid PH recovery\n"
                 "Small validation experiment, not a definitive identifiability benchmark")
    return fig


def plot_controlled(result, *, alpha=.5):
    """Same continuous exposure at fixed physical sensory uncertainty."""
    import matplotlib.pyplot as plt
    table = result["curves"]
    modes = tuple(table["update"].unique())
    fig,axes = plt.subplots(3,len(modes),figsize=(5*len(modes),10),
        squeeze=False,sharex=True,constrained_layout=True)
    for column,mode in enumerate(modes):
        group = table.loc[(table["update"]==mode)&np.isclose(table.alpha,alpha)]
        for grid,frame in group.groupby("grid_size"):
            label = f"{grid}x{grid}"
            eligible_rate = frame.expected_rate_pre_segment_per_s.where(
                frame.eligible_duration_pre_reward_sec > 0,np.nan)
            axes[0,column].plot(frame.time_sec,eligible_rate,label=label)
            axes[1,column].plot(frame.time_sec,frame.value_contrast_density,label=label)
            axes[2,column].plot(frame.time_sec,frame.associability_pre_step,label=label)
        axes[0,column].set_title(mode)
        axes[0,column].legend(fontsize=8)
        axes[2,column].set_xlabel("Imposed continuous exposure (s)")
        for ax in axes[:,column]:
            ax.axvspan(90,120,color="gray",alpha=.12)
            ax.axvline(120,color="gray",ls=":",lw=.8)
            ax.grid(alpha=.2)
    axes[0,0].set_ylabel("Expected hazard on reward-eligible intervals (/s)")
    axes[1,0].set_ylabel("Spatial density value contrast (old minus new)")
    axes[2,0].set_ylabel("PH associability")
    fig.suptitle(f"Grid convergence; initial rate .5/s, alpha={alpha:g}, eta=.5\n"
        "Same numeric alpha is not the same physical gain in legacy and rate modes")
    return fig


def plot_replays(result):
    """Calibration and eta separation on the same legacy-generated histories."""
    import matplotlib.pyplot as plt
    metrics,sensitivity = result["metrics"],result["sensitivity"]
    if "control" in metrics:
        metrics = metrics.loc[metrics.control=="same_numeric_alpha"]
        sensitivity = sensitivity.loc[sensitivity.control=="same_numeric_alpha"]
    fig,axes = plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    modes = tuple(metrics["update"].unique())
    source_alphas = sorted(metrics.source_alpha.unique())
    for mode in modes:
        central = metrics.loc[(metrics["update"]==mode)&np.isclose(metrics.eta,.5)]
        separation = sensitivity.loc[sensitivity["update"]==mode]
        for ax,table,key in ((axes[0],central,"predicted_count_ratio"),
                              (axes[1],central,"median_reward_surprise"),
                              (axes[2],separation,"conditional_kl_total")):
            summary = table.groupby("source_alpha")[key].agg(["mean","std"]).reindex(source_alphas)
            ax.errorbar(source_alphas,summary["mean"],yerr=summary["std"],marker="o",capsize=3,label=mode)
            ax.set_xlabel("Numeric alpha (units differ)")
            ax.grid(alpha=.2)
    axes[0].axhline(1,color="k",ls=":")
    axes[0].set_ylabel("Predicted / actual release count (working integral)")
    axes[1].set_ylabel("Median reward surprise")
    axes[2].set_ylabel("Eta .1 vs 1 conditional KL (expected nats/history)")
    axes[2].set_yscale("symlog",linthresh=.01)
    axes[0].legend(fontsize=8)
    fig.suptitle("Counterfactual replay of saved legacy-generated histories\n"
        "Means +/- SD across 3 repeats; separation is NOT parameter recovery")
    return fig


def save_controlled(result, output_dir):
    """Persist small numeric summaries and the controlled grid diagnostic."""
    import joblib
    import matplotlib.pyplot as plt
    directory = Path(output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    result = dict(result,schema=SCHEMA,learner_schema=vlrate.SCHEMA)
    joblib.dump(result,directory/"controlled_validation.joblib",compress=3)
    result["summary"].to_csv(directory/"summary.csv",index=False)
    if "grid_convergence" in result:
        result["grid_convergence"].to_csv(directory/"grid_convergence.csv",index=False)
    figure = plot_controlled(result)
    figure.savefig(directory/"controlled_grid_validation.png",dpi=150)
    plt.close(figure)
    return result


def run_actual_grid_check(source_directory,output_dir,*,grids=(21,31,61),
        modes=("rate_local","rate_shared"),source_alpha=.5,source_eta=.5,
        replicate=0,alpha=.5,eta=.5,n_jobs=1,resume=True):
    """Finite-mesh check on one exact SM3-derived saved history.

    Unlike controlled exposure, this includes the actual time-varying narrow
    sensory kernels. Comparisons hold the physical domain, sensory SD, gain,
    initial rate, readout scale and exact observed history fixed. The finest
    mesh is a numerical reference, not known truth or a new recovery test.
    """
    import joblib
    source_directory = vlrecover.resolve_host_path(source_directory)
    base = json.loads((source_directory/"settings.json").read_text())["design"]
    settings = dict(schema=SCHEMA,learner_schema=vlrate.SCHEMA,base_config=base,
        grids=list(grids),modes=list(modes),source_alpha=source_alpha,
        source_eta=source_eta,replicate=replicate,alpha=alpha,eta=eta,
        cue_cache_mb=512.,interpretation="counterfactual finite-grid comparison, not recovery")
    payload = json.dumps(settings,sort_keys=True,default=dynamics._json)
    directory = Path(output_dir)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"settings.json").write_text(payload,encoding="utf-8")
    def one(mode,size):
        path = directory/f"{mode}_grid{int(size)}.joblib"
        if resume and path.is_file():
            return vlsim.load_joblib_portable(path)
        saved = vlsim.load_joblib_portable(source_directory/
            f"alpha_{source_alpha:g}_eta_{source_eta:g}_rep_{replicate:02d}.joblib")
        config = rate_configuration(base,mode,grid_size=int(size))
        config["associative_cue_cache_mb"] = 512.
        prepared = vlrecover._prepare_associative_jax_session(saved["history"],config)
        started = time.perf_counter()
        trace = vlrecover.associative_internal_trace("pearce_hall",dict(alpha=alpha,eta=eta),prepared)
        p,_ = dynamics._probabilities(trace["delta_pre_step"],prepared)
        result = dict(update=mode,grid_size=int(size),seconds=time.perf_counter()-started,
            probabilities=p,delta=np.asarray(trace["delta_pre_step"]),
            metrics=trace_metrics(trace,prepared))
        joblib.dump(result,path,compress=3)
        return result
    jobs = [(mode,int(size)) for mode in modes for size in grids]
    if int(n_jobs)>1:
        if any(device.platform != "cpu" for device in vlrecover.jax.devices()):
            raise ValueError("Use n_jobs=1 for a shared GPU")
        from joblib import Parallel,delayed,parallel_config
        with parallel_config(backend="loky",inner_max_num_threads=1):
            outputs = Parallel(n_jobs=int(n_jobs),return_as="generator_unordered")(
                delayed(one)(mode,size) for mode,size in jobs)
    else:
        outputs = (one(mode,size) for mode,size in jobs)
    cases = []
    print(f"Actual-history grid checks finished: 0/{len(jobs)}",flush=True)
    for index,result in enumerate(outputs,1):
        cases.append(result)
        print(f"Actual-history grid checks finished: {index}/{len(jobs)}",flush=True)
    rows = []
    reference_n = int(max(grids))
    for case in cases:
        reference = next(c for c in cases if c["update"]==case["update"] and c["grid_size"]==reference_n)
        p,refp = case["probabilities"],reference["probabilities"]
        d,refd = case["delta"],reference["delta"]
        rows.append(dict(update=case["update"],grid_size=case["grid_size"],reference_grid_size=reference_n,
            seconds=case["seconds"],probability_rms=float(np.sqrt(np.mean((p-refp)**2))),
            conditional_kl_from_reference=float(np.maximum(dynamics._kl(refp,p),0).sum()),
            value_relative_rms=float(np.sqrt(np.mean((d-refd)**2))
                /max(np.sqrt(np.mean(refd**2)),1e-15)),**case["metrics"]))
    result = dict(settings=settings,directory=str(directory),summary=pd.DataFrame(rows))
    result["summary"].to_csv(directory/"actual_grid_summary.csv",index=False)
    joblib.dump(result,directory/"actual_grid_check.joblib",compress=3)
    return result


def plot_actual_grid_check(result):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for mode,group in result["summary"].groupby("update"):
        frame = group.sort_values("grid_size")
        for ax,key in zip(axes,("value_relative_rms","probability_rms","conditional_kl_from_reference")):
            ax.plot(frame.grid_size,frame[key],"o-",label=mode)
            ax.set_xlabel("Grid points per axis")
            ax.grid(alpha=.2)
    axes[0].set_ylabel("Value-evidence relative RMS error")
    axes[1].set_ylabel("Transition-probability RMS error")
    axes[2].set_ylabel("Conditional KL from finest mesh (total nats)")
    axes[0].legend()
    fig.suptitle("Exact saved SM3 history: physical grid convergence\n"
        "Same gain, sensory uncertainty and readout; 61x61 is a numerical reference, not ground truth")
    return fig


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--phase",choices=("controlled","replays","recovery"),required=True)
    parser.add_argument("--n-jobs",type=int,default=1)
    args = parser.parse_args()
    if args.phase == "controlled":
        result = save_controlled(run_controlled(),Path(args.output_dir)/"controlled")
        print(result["summary"].to_string(index=False))
    elif args.phase == "replays":
        result = run_replays(args.source_dir,Path(args.output_dir)/"replays",n_jobs=args.n_jobs)
        figure = plot_replays(result)
        figure.savefig(Path(result["directory"])/"matched_replays.png",dpi=150)
        print(result["sensitivity"].groupby(["control","update"]).mean(numeric_only=True).to_string())
    else:
        base = json.loads((Path(args.source_dir)/"settings.json").read_text())["design"]
        result = run_generative_recovery(base,Path(args.output_dir)/"recovery",n_jobs=args.n_jobs)
        figure = plot_recovery(result)
        figure.savefig(Path(result["directory"])/"generative_recovery.png",dpi=150)
        print(result["recovery"].to_string(index=False))
