"""Evidence-aligned PH diagnostics on fixed, exactly replayed VL2 histories.

This is a known-readout synthetic identifiability experiment, NOT a new PH rule.
One history is generated per true alpha/eta/replicate. Every candidate then sees
that same state/sensory/reward history. Alpha profiles are finite-grid profiles;
alignment curves use the all-history descriptive profile, while fit scores use
separate whole-trial cross-validation. No saccade likelihood is added here.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import xlogy

import vlrecover
import vlfamily_recovery as family
import vleta_profile
import vlsim


SCHEMA = 'ph-evidence-dynamics-v1'


def reference_design(source_dir, sm3_profile_path, *, coherence=(.8, .9, 1.),
                     association='strong', n_trials=270, block_length=60):
    """Use genuine SM3 rows, including .9 absent from the archived base config."""
    # Build the fixed schedule from the archived reference; explicitly replace
    # its reduced .6/.8/1 profile with the full named SM3 artifact below.
    config = family.source_design(source_dir, coherence=(.8, 1.),
        association=association, n_trials=n_trials, block_length=block_length)
    profile = vlrecover.filter_condition_profile(
        vlsim.load_sm3_condition_profile(vlrecover.resolve_host_path(sm3_profile_path)), coherence)
    config['visibility_levels'] = list(map(float, coherence))
    config['simulator_kwargs'].update(condition_profile=profile,
                                      target_visibility=float(np.mean(coherence)))
    config['simulator_kwargs']['environment_kwargs']['trial_conditions'] = profile.to_dict('records')
    config['diagnostic_profile_source'] = str(sm3_profile_path)
    return config


def _levels(values, name, *, zero=True):
    a = np.atleast_1d(np.asarray(values, float))
    if (a.ndim != 1 or not len(a) or not np.all(np.isfinite(a))
            or np.any(a > 1) or np.any(a < 0) or (not zero and np.any(a == 0))
            or len(np.unique(a)) != len(a)):
        raise ValueError(f'{name} must contain distinct values in {"[0,1]" if zero else "(0,1]"}')
    return a


def _json(value):
    if isinstance(value, pd.DataFrame):
        return value.to_dict('records')
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def make_tasks(alphas=(.25, .5, 1.), etas=(.1, .5, 1.), n_replicates=3):
    alphas = _levels(alphas, 'generating alphas', zero=False)
    etas = _levels(etas, 'generating etas', zero=False)
    if int(n_replicates) != n_replicates or n_replicates < 1:
        raise ValueError('n_replicates must be a positive integer')
    return pd.DataFrame([dict(true_alpha=float(a), true_eta=float(e), replicate=r)
                         for r in range(int(n_replicates)) for a in alphas for e in etas])


def evidence_anchors(history, trace, *, reward_surprise_threshold=.75,
                     omission_expected_count=1., include_stable_controls=True):
    """Prespecified anchors, using only generating-learner evidence after jumps.

    Strong reward: actual release with PH surprise >= threshold. Strong omission:
    integrated expected event count during reward-free eligible exposure >= limit
    (one expected event gives exp(-1) survival under a constant Poisson rate).
    The omission accumulator resets at actual rewards and at each physical jump;
    this accumulator DEFINES A DIAGNOSTIC ANCHOR, not a new learner update.
    These are generating-model threshold anchors, not evidence necessarily
    CAUSED by a jump. An otherwise routine reward-free gap can reach the same
    threshold. Optional matched stable controls start halfway through each
    post-jump block, where the physical center has not changed.
    Omission anchors are recorded at the end of the observed segment, never
    retrospectively at its beginning. Unreached anchors remain censored rows.
    Time is active-trial seconds; ITI is excluded because this simulator does not
    update the learner during ITI. Exact reward times are retained.
    """
    if not 0 <= reward_surprise_threshold <= 1 or omission_expected_count <= 0:
        raise ValueError('Invalid evidence-anchor thresholds')
    state = history['state_simulation']
    n_trials, n_samples = np.shape(state['states'])
    n_steps, dt = n_samples-1, float(state['parameters']['dt'])
    trial_duration = n_steps*dt
    blocks = np.asarray(history['environment']['reward_block_index'], int)
    starts = np.flatnonzero(np.r_[True, np.diff(blocks) != 0])
    rows, references = [], []
    for b, start in enumerate(starts[1:], 1):
        stop = int(starts[b+1]) if b+1 < len(starts) else n_trials
        references.append((b, int(start), stop, 'jump'))
        if include_stable_controls and stop-start >= 2:
            references.append((b, int(start+(stop-start)//2), stop, 'stable_control'))
    for b, start, stop, reference_type in references:
        lower, upper = int(start*n_steps), int(stop*n_steps)
        base = dict(block=int(blocks[start]), jump_trial=int(start+1), reference_type=reference_type,
                    physical_jump_trial=int(starts[b]+1),
                    block_start_index=lower, block_stop_index=upper,
                    jump_active_sec=float(start*trial_duration))
        rows.append(dict(**base, anchor='jump', kind='physical_jump' if reference_type == 'jump' else 'stable_reference',
                         anchor_index=lower, anchor_active_sec=base['jump_active_sec'],
                         delay_active_sec=0., delay_trials=0., observed=True))
        first_reward = next((i for i in range(lower, upper) if trace['has_reward'][i]), None)
        if first_reward is not None:
            t = (first_reward//n_steps)*trial_duration+float(trace['event_time'][first_reward])
            rows.append(dict(**base, anchor='first_reward', kind='actual_reward',
                             anchor_index=first_reward, anchor_active_sec=t,
                             delay_active_sec=t-base['jump_active_sec'],
                             delay_trials=(t-base['jump_active_sec'])/trial_duration, observed=True))
        else:
            rows.append(dict(**base, anchor='first_reward', kind='censored',
                             anchor_index=-1, anchor_active_sec=np.nan,
                             delay_active_sec=np.nan, delay_trials=np.nan, observed=False))
        accumulated, found = 0., None
        for i in range(lower, upper):
            trial_base = (i//n_steps)*trial_duration
            accumulated += float(trace['expected_rate_pre'][i])*float(trace['eligible_duration_pre'][i])
            if accumulated >= omission_expected_count:
                segment_stop = float(trace['event_time'][i] if trace['has_reward'][i] else trace['offset'][i])
                found = (i, trial_base+segment_stop, 'omission_exposure')
                break
            if trace['has_reward'][i]:
                if float(trace['reward_surprise'][i]) >= reward_surprise_threshold:
                    found = (i, trial_base+float(trace['event_time'][i]), 'surprising_reward')
                    break
                accumulated = 0.
            accumulated += float(trace['expected_rate_post'][i])*float(trace['eligible_duration_post'][i])
            if accumulated >= omission_expected_count:
                found = (i, trial_base+float(trace['offset'][i]), 'omission_exposure')
                break
        if found is None:
            rows.append(dict(**base, anchor='strong_evidence', kind='censored',
                             anchor_index=-1, anchor_active_sec=np.nan,
                             delay_active_sec=np.nan, delay_trials=np.nan, observed=False))
        else:
            i, t, kind = found
            rows.append(dict(**base, anchor='strong_evidence', kind=kind, anchor_index=i,
                             anchor_active_sec=t, delay_active_sec=t-base['jump_active_sec'],
                             delay_trials=(t-base['jump_active_sec'])/trial_duration, observed=True))
    return pd.DataFrame(rows)


def _probabilities(delta, prepared):
    """Match the ACTUAL simulator FIFO, nominal latency steps + one interval."""
    n_trials, n_samples = np.shape(prepared['states_2d'])
    n_steps = n_samples-1
    source = np.maximum(np.arange(n_steps)-int(prepared['latency_steps'])-1, 0)
    delayed = np.asarray(delta).reshape(n_trials, n_steps)[:, source].ravel()
    rates = np.column_stack([np.repeat(np.asarray(prepared[k]), n_steps)
                             for k in ('acquisition_rate', 'loss_rate', 'switch_rate')])
    theta = np.array([0., 0., 0., *[float(prepared[k]) for k in
                      ('beta_acquisition', 'beta_loss', 'beta_switch')]])
    p = vleta_profile._probabilities(theta, delayed, np.asarray(prepared['current_state']),
                                     rates, np.full(len(delayed), float(prepared['dt'])))
    return p, delayed


def _kl(p, q):
    return np.sum(xlogy(p, p)-xlogy(p, np.maximum(q, 1e-300)), axis=-1)


def _js(p, q):
    p = p/np.maximum(p.sum(-1, keepdims=True), 1e-300)
    q = q/np.maximum(q.sum(-1, keepdims=True), 1e-300)
    return .5*(_kl(p, .5*(p+q))+_kl(q, .5*(p+q)))


def _trace_aliases(raw):
    """Short local aliases; the exact tracing API retains explicit unit names."""
    trace = {key: np.asarray(value) for key, value in raw.items()}
    aliases = dict(associability_pre='associability_pre_step',
        eligible_duration_pre='eligible_duration_pre_reward_sec',
        eligible_duration_post='eligible_duration_post_reward_sec',
        expected_rate_pre='expected_rate_pre_segment_per_s',
        expected_rate_post='expected_rate_post_segment_per_s',
        event_time='event_time_sec', onset='onset_sec', offset='offset_sec',
        omission_surprise_pre='omission_surprise_pre_segment')
    trace.update({key: trace[value] for key, value in aliases.items()})
    return trace['delta_pre_step'], trace


def _trace(parameters, prepared):
    return _trace_aliases(vlrecover.associative_internal_trace('pearce_hall', parameters, prepared))


if vlrecover.jax is not None:
    def _trace_batch(vectors, arrays):
        # vmap around ONE scan shares alpha-independent sensory kernels and
        # eligibility computations. Never resimulate for candidate parameters.
        return vlrecover.jax.vmap(lambda vector:
            vlrecover._associative_internal_trace_impl_jax(vector, arrays, 2)[1])(vectors)

    _trace_batch_jit = vlrecover.jax.jit(_trace_batch)


def _profile_bank(specs, arrays, snapshot_steps, *, batch_size=8):
    sums, maps = [], []
    for first in range(0, len(specs), int(batch_size)):
        vectors = vlrecover.jnp.asarray([[a, e, 0.] for a, e in specs[first:first+batch_size]],
                                        dtype=arrays['initial_shape'].dtype)
        out = family._shared_bank_jit(vectors, arrays, vlrecover.jnp.asarray(snapshot_steps),
                                      vlrecover.jnp.int32(0), int(arrays['latency_steps']))
        out[0].block_until_ready()
        loss, snapshot, _ = map(np.asarray, out)
        sums.append(loss)
        maps.append(snapshot)
    return np.concatenate(sums), np.concatenate(maps)


def _aligned(anchors, times, metrics, *, window=(-5., 20.), bin_sec=.5):
    rows = []
    for anchor in anchors.loc[anchors.observed].itertuples():
        relative = times-anchor.anchor_active_sec
        mask = (relative >= window[0]) & (relative < window[1])
        mask &= np.arange(len(times)) < anchor.block_stop_index
        if anchor.anchor != 'jump':
            mask &= np.arange(len(times)) >= anchor.block_start_index
        selected = np.flatnonzero(mask)
        bins = np.floor((relative[selected]-window[0])/bin_sec).astype(int)
        for b in np.unique(bins):
            idx = selected[bins == b]
            means = {name: float(np.mean(value[idx][np.isfinite(value[idx])]))
                     if np.isfinite(value[idx]).any() else np.nan
                     for name, value in metrics.items()}
            rows.append(dict(block=anchor.block, reference_type=anchor.reference_type,
                             anchor=anchor.anchor, anchor_kind=anchor.kind,
                             time_sec=window[0]+(b+.5)*bin_sec, n_steps=len(idx),
                             **means))
    return rows


def analyze_one(config, *, true_alpha, true_eta, replicate, eta_levels=(0., .1, .25, .5, .75, 1.),
                alpha_grid=tuple(np.linspace(0, 1, 9)), n_folds=3, seed=81260,
                reward_surprise_threshold=.75, omission_expected_count=1.,
                include_stable_controls=True,
                window=(-5., 20.), bin_sec=.5, snapshot_interval_sec=2.,
                bank_batch_size=8, trace_batch_size=4, store_history=True):
    """Generate once, profile alpha, and trace fixed/profiled eta candidates.

    All-history alpha profiles are descriptive compensation diagnostics, NOT
    held-out results. CV scores independently choose alpha on training trials.
    Repeated jumps are not treated as independent simulation replicates.
    """
    started = time.perf_counter()
    etas = _levels(eta_levels, 'eta_levels')
    alphas = _levels(alpha_grid, 'alpha_grid')
    if (int(bank_batch_size) != bank_batch_size or bank_batch_size < 1
            or int(trace_batch_size) != trace_batch_size or trace_batch_size < 1):
        raise ValueError('Replay batch sizes must be positive integers')
    if (len(window) != 2 or not np.all(np.isfinite(window)) or window[1] <= window[0]
            or not np.isfinite(bin_sec) or bin_sec <= 0
            or not np.isfinite(snapshot_interval_sec) or snapshot_interval_sec <= 0):
        raise ValueError('Choose increasing finite alignment bounds and positive bin/snapshot intervals')
    if true_alpha not in alphas or true_eta not in etas:
        raise ValueError('Include generating alpha and eta in candidate grids')
    if int(config.get('n_sessions', 1)) != 1:
        raise ValueError('This diagnostic currently uses one independent session per replicate')
    sim_config = copy.deepcopy(config)
    sim_config.update(seed=int(seed), environment_seed=int(seed)+1, reward_error_seed=int(seed)+2,
                      compact_recovery_sessions=False)
    simulation_start = time.perf_counter()
    history = vlrecover.simulate_family_sessions('pearce_hall',
        dict(alpha=float(true_alpha), eta=float(true_eta)), sim_config, replicate=int(replicate))[0]
    prepared = vlrecover._prepare_associative_jax_session(history, sim_config)
    arrays = {k: vlrecover.jnp.asarray(v) for k, v in prepared.items()}
    truth_delta, truth = _trace(dict(alpha=true_alpha, eta=true_eta), prepared)
    truth_delta = np.asarray(truth_delta)
    truth = {k: np.asarray(v) for k, v in truth.items()}
    saved_delta = np.asarray(history['state_simulation']['value_difference_evidence_left_minus_right']).ravel()
    discrepancy = float(np.max(np.abs(truth_delta-saved_delta)))
    if discrepancy > 1e-8:
        raise ValueError(f'Generating history/replay mismatch {discrepancy:g}')
    simulation_seconds = time.perf_counter()-simulation_start
    n_trials, n_samples = np.shape(prepared['states_2d'])
    n_steps, dt = n_samples-1, float(prepared['dt'])
    if not 2 <= n_folds <= n_trials:
        raise ValueError('Require 2 <= n_folds <= trial count')
    anchors = evidence_anchors(history, truth, reward_surprise_threshold=reward_surprise_threshold,
                               omission_expected_count=omission_expected_count,
                               include_stable_controls=include_stable_controls)
    if anchors.empty:
        raise ValueError('Need at least one reward-location change for alignment diagnostics')
    times = np.arange(n_trials*n_steps)*dt
    snapshot_list = [0]
    for row in anchors.loc[anchors.observed].itertuples():
        wanted = row.anchor_active_sec+np.arange(max(window[0], 0.), window[1]+1e-9, snapshot_interval_sec)
        ix = np.rint(wanted/dt).astype(int)
        snapshot_list.extend(ix[(ix >= row.block_start_index) & (ix < row.block_stop_index)])
    snapshot_steps = np.unique(snapshot_list).astype(np.int32)
    specs = [(float(a), float(e)) for e in etas for a in alphas]
    truth_index = specs.index((float(true_alpha), float(true_eta)))
    replay_start = time.perf_counter()
    losses, maps = _profile_bank(specs, arrays, snapshot_steps, batch_size=int(bank_batch_size))
    replay_seconds = time.perf_counter()-replay_start
    truth_p, truth_delayed = _probabilities(truth_delta, prepared)
    chosen = truth_p[np.arange(len(truth_p)), np.asarray(prepared['following_state'])]
    exact_trial_loss = -np.log(np.maximum(chosen, 1e-300)).reshape(n_trials, n_steps).sum(1)
    loss_parity = float(np.max(np.abs(exact_trial_loss-losses[truth_index])))
    if loss_parity > 1e-7:
        raise ValueError(f'Trace and bank likelihood mismatch {loss_parity:g}')
    shuffled = np.random.default_rng(seed+int(replicate)).permutation(n_trials)
    fold_tests = np.array_split(shuffled, int(n_folds))
    profile_rows, cv_rows, alignment_rows, contrast_rows, snapshot_rows = [], [], [], [], []
    selected_by_mode = {}
    trace_cache = {(float(true_alpha), float(true_eta)): (truth_delta, truth)}
    # Determine all needed traces once, then replay in shared-kernel batches.
    needed = []
    for eta in etas:
        ix = [i for i, (_, e) in enumerate(specs) if e == eta]
        picks = (specs.index((float(true_alpha), float(eta))),
                 ix[int(np.argmin(losses[ix].sum(1)))])
        for pick in picks:
            if specs[pick] not in trace_cache and specs[pick] not in needed:
                needed.append(specs[pick])
    for start in range(0, len(needed), int(trace_batch_size)):
        keys = needed[start:start+int(trace_batch_size)]
        vectors = vlrecover.jnp.asarray([[a, e, 0.] for a, e in keys], dtype=arrays['initial_shape'].dtype)
        outputs = _trace_batch_jit(vectors, arrays)
        raw = {key: np.asarray(value) for key, value in outputs.items()}
        for local, key in enumerate(keys):
            trace_cache[key] = _trace_aliases({name: value[local] for name, value in raw.items()})
    for eta in etas:
        indices = [i for i, (_, e) in enumerate(specs) if e == eta]
        fixed = specs.index((float(true_alpha), float(eta)))
        profiled = indices[int(np.argmin(losses[indices].sum(1)))]
        for mode, selected in (('fixed_alpha', fixed), ('profiled_alpha', profiled)):
            alpha = specs[selected][0]
            selected_by_mode[mode, float(eta)] = selected
            profile_rows.append(dict(mode=mode, eta=float(eta), selected_alpha=alpha,
                nll=float(losses[selected].sum()/(n_trials*n_steps)),
                nll_minus_truth=float((losses[selected]-losses[truth_index]).sum()/(n_trials*n_steps))))
            for fold, test in enumerate(fold_tests, 1):
                train = np.setdiff1d(np.arange(n_trials), test)
                pick = fixed if mode == 'fixed_alpha' else indices[int(np.argmin(losses[indices][:, train].sum(1)))]
                cv_rows.append(dict(mode=mode, eta=float(eta), fold=fold,
                    selected_alpha=specs[pick][0], n_test_trials=len(test),
                    test_nll=float(losses[pick, test].sum()/(len(test)*n_steps)),
                    test_nll_minus_truth=float((losses[pick, test]-losses[truth_index, test]).sum()/(len(test)*n_steps))))
            key = specs[selected]
            delta, trace = trace_cache[key]
            p, delayed = _probabilities(delta, prepared)
            kl = np.maximum(_kl(truth_p, p), 0.)
            association_difference = trace['associability_pre']-truth['associability_pre']
            gain_difference = alpha*trace['associability_pre']-true_alpha*truth['associability_pre']
            contrast_rows.append(dict(mode=mode, eta=float(eta), selected_alpha=alpha,
                associability_rms=float(np.sqrt(np.mean(association_difference**2))),
                effective_rate_rms=float(np.sqrt(np.mean(gain_difference**2))),
                value_difference_rms=float(np.sqrt(np.mean((delayed-truth_delayed)**2))),
                probability_rms=float(np.sqrt(np.mean((p-truth_p)**2))),
                transition_kl=float(kl.mean()),
                transition_kl_total=float(kl.sum()),
                map_js=float(_js(maps[truth_index], maps[selected]).mean())))
            metrics = dict(associability=trace['associability_pre'],
                effective_rate=alpha*trace['associability_pre'],
                associability_abs_error=np.abs(association_difference),
                effective_rate_abs_error=np.abs(gain_difference),
                value_abs_error=np.abs(delayed-truth_delayed),
                probability_abs_error=np.mean(np.abs(p-truth_p), axis=1), transition_kl=kl,
                reward_indicator=truth['has_reward'].astype(float),
                reward_rate_per_s=truth['has_reward'].astype(float)/dt,
                reward_surprise=truth['reward_surprise'],
                omission_surprise=truth['omission_surprise_pre'],
                positive_update_l1=trace['positive_update_l1'],
                negative_update_l1=trace['negative_update_l1'],
                eligible_fraction=(truth['eligible_duration_pre']+truth['eligible_duration_post'])/dt)
            for row in _aligned(anchors, times, metrics, window=window, bin_sec=bin_sec):
                alignment_rows.append(dict(mode=mode, eta=float(eta), selected_alpha=alpha, **row))
            js = _js(maps[truth_index], maps[selected])
            for anchor in anchors.loc[anchors.observed].itertuples():
                relative = times[snapshot_steps]-anchor.anchor_active_sec
                keep = ((relative >= max(window[0], 0.)) & (relative <= window[1])
                        & (snapshot_steps >= anchor.block_start_index)
                        & (snapshot_steps < anchor.block_stop_index))
                for j in np.flatnonzero(keep):
                    snapshot_rows.append(dict(mode=mode, eta=float(eta), selected_alpha=alpha,
                        anchor=anchor.anchor, reference_type=anchor.reference_type,
                        block=anchor.block, time_sec=float(relative[j]), map_js=float(js[j])))
    extreme_rows = []
    if 0. in etas and 1. in etas:
        for mode in ('fixed_alpha', 'profiled_alpha'):
            i, j = selected_by_mode[mode, 0.], selected_by_mode[mode, 1.]
            d0, t0 = trace_cache[specs[i]]
            d1, t1 = trace_cache[specs[j]]
            p0, delayed0 = _probabilities(d0, prepared)
            p1, delayed1 = _probabilities(d1, prepared)
            extreme_rows.append(dict(mode=mode, alpha_eta0=specs[i][0], alpha_eta1=specs[j][0],
                associability_rms=float(np.sqrt(np.mean((t0['associability_pre']-t1['associability_pre'])**2))),
                effective_rate_rms=float(np.sqrt(np.mean((specs[i][0]*t0['associability_pre']
                                                         -specs[j][0]*t1['associability_pre'])**2))),
                value_difference_rms=float(np.sqrt(np.mean((delayed0-delayed1)**2))),
                probability_rms=float(np.sqrt(np.mean((p0-p1)**2))),
                transition_kl=float(_kl(p0, p1).mean()),
                transition_kl_total=float(_kl(p0, p1).sum()),
                map_js=float(_js(maps[i], maps[j]).mean())))
    # Retain the raw generating trace: later plots can inspect within-step ordering
    # rather than inferring surprise from a post-trial belief or a smoothed state.
    tables = dict(anchors=anchors, profiles=pd.DataFrame(profile_rows), cv=pd.DataFrame(cv_rows),
                  contrasts=pd.DataFrame(contrast_rows), aligned=pd.DataFrame(alignment_rows),
                  map_alignment=pd.DataFrame(snapshot_rows), eta_extremes=pd.DataFrame(extreme_rows))
    for table in tables.values():
        table.insert(0, 'replicate', int(replicate))
        table.insert(0, 'true_eta', float(true_eta))
        table.insert(0, 'true_alpha', float(true_alpha))
    return dict(**tables, trace=truth, truth_delta=truth_delta,
        history=vlrecover._compact_recovery_session(history) if store_history else None,
        replay_parity=discrepancy, likelihood_parity=loss_parity,
        n_trials=n_trials, n_rewards=int(truth['has_reward'].sum()),
        actual_coherence=np.unique(np.asarray(history['environment']['target_visibility'])).tolist(),
        reward_block_lengths=np.asarray(history['environment']['reward_block_lengths']),
        timing=dict(simulation_seconds=simulation_seconds, bank_seconds=replay_seconds,
                    total_seconds=time.perf_counter()-started))


def run_diagnostic(config, *, output_root, generating_alphas=(.25, .5, 1.),
                   generating_etas=(.1, .5, 1.), n_replicates=3, n_jobs=1,
                   resume=True, **options):
    """Content-addressed per-history checkpoints, streamed completion counts."""
    import joblib
    # Explicit notebook defaults must identify the same completed experiment as
    # the original runner, which relied on these two analyze_one defaults.
    options = dict(options)
    if options.get('trace_batch_size') == 4:
        options.pop('trace_batch_size')
    if options.get('include_stable_controls') is True:
        options.pop('include_stable_controls')
    tasks = make_tasks(generating_alphas, generating_etas, n_replicates)
    settings = dict(schema=SCHEMA, design=config, generating_alphas=list(generating_alphas),
                    generating_etas=list(generating_etas), n_replicates=int(n_replicates), options=options,
                    readout='fixed known transition coefficients, exact simulator FIFO',
                    profile='finite alpha grid; descriptive all-history curves; separate trial-CV NLL',
                    alignment='generating PH evidence; never selected separately for each candidate')
    payload = json.dumps(settings, sort_keys=True, default=_json)
    directory = Path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    def job(task):
        path = directory/f"alpha_{task['true_alpha']:g}_eta_{task['true_eta']:g}_rep_{task['replicate']:02d}.joblib"
        if resume and path.is_file():
            return joblib.load(path), True
        result = analyze_one(config, **task, **options)
        temporary = path.with_suffix('.partial')
        joblib.dump(result, temporary, compress=3)
        temporary.replace(path)
        return result, False
    records = tasks.to_dict('records')
    if int(n_jobs) < 1:
        raise ValueError('n_jobs must be positive')
    if int(n_jobs) > 1 and any(d.platform != 'cpu' for d in vlrecover.jax.devices()):
        raise ValueError('Use n_jobs=1 on GPU; candidate replay already uses JAX')
    if int(n_jobs) == 1:
        results = (job(task) for task in records)
    else:
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=int(n_jobs), return_as='generator_unordered')(
                delayed(job)(task) for task in records)
    completed = []
    print(f'PH histories completed: 0/{len(tasks)}', flush=True)
    for index, (result, reused) in enumerate(results, 1):
        completed.append(result)
        print(f'PH histories completed: {index}/{len(tasks)} ({"loaded" if reused else "computed"}; '
              f'{result["timing"]["total_seconds"]:.1f}s)', flush=True)
    tables = {name: pd.concat([r[name] for r in completed], ignore_index=True)
              for name in ('anchors', 'profiles', 'cv', 'contrasts', 'aligned', 'map_alignment', 'eta_extremes')}
    tables['timings'] = pd.DataFrame([dict(true_alpha=float(r['profiles'].true_alpha.iloc[0]),
        true_eta=float(r['profiles'].true_eta.iloc[0]), replicate=int(r['profiles'].replicate.iloc[0]),
        **r['timing'], n_rewards=r['n_rewards'], replay_parity=r['replay_parity'],
        likelihood_parity=r['likelihood_parity']) for r in completed])
    result = dict(directory=str(directory), settings=settings, tasks=tasks, **tables)
    for name, table in tables.items():
        table.to_csv(directory/f'{name}.csv', index=False)
    joblib.dump(result, directory/'ph_dynamics.joblib', compress=3)
    return result


def load_diagnostic(path):
    """Load relocated Windows/WSL outputs without stale checkpoint paths."""
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'ph_dynamics.joblib'
    result = vlsim.load_joblib_portable(path)
    if result.get('settings', {}).get('schema') != SCHEMA:
        raise ValueError('This is not a supported PH evidence-dynamics result')
    result['original_directory'] = result.get('directory')
    result['directory'] = str(path.parent)
    return result
