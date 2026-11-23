"""Step 2: eta sensitivity and credit diagnostics; production PH is unchanged.

Exogenous histories are reconstructed from the completed stage-1 settings.
Conditional predictive KL profiles quantify compensation, NOT recovery or a
likelihood fit to the imposed tracking sequence. No behavioral readout is fit.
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
import vlrate
import vlrate_validation as validation
import vlph_dynamics as dynamics
import vlfamily_recovery as family
import vlrw_audit as base_audit

SCHEMA = 'ph-gain-credit-diagnostic-v1'
CASES = ('reversal_typical', 'reversal_broad', 'reversal_short_visits', 'reversal_moving_sm3')
TABLES = ('profiles', 'pairs', 'credit', 'timeseries', 'candidate_bank', 'timings')
TRACE_KEYS = ('delta_pre_step', 'associability_pre_step', 'associability_pre_reward',
    'associability_post_reward', 'associability_post_step',
    'expected_rate_pre_segment_per_s', 'expected_rate_post_segment_per_s',
    'expected_rate_at_reward_per_s', 'positive_update_l1', 'negative_update_l1',
    'positive_clip_l1', 'negative_clip_l1')


def alpha_candidates(reference_alphas):
    """A disclosed finite profile; it is not continuous parameter optimization."""
    scales = (.5, .75, .9, .95, 1., 1.05, 1.1, 1.25, 1.5, 2.)
    values = [float(a)*s for a in reference_alphas for s in scales if float(a)*s <= 1]
    return np.unique(values)


def attach_known_readout(prepared, design):
    """Use the source-design readout unchanged across candidates and controls.

    A fixed mean of the recorded condition profile's baseline hazards is used
    because the controlled sensory SDs do not define empirical conditions.
    Value coefficients, physical unit conversion and latency are not refit.
    """
    arrays = copy.copy(prepared)
    source = validation.rate_configuration(design, 'rate_shared')
    common = source['simulator_kwargs']
    profile = pd.DataFrame(common['condition_profile'])
    trials = int(arrays['n_trials'])
    for key, column, fallback in (
        ('acquisition_rate', 'acquisition_rate_per_s', 'acquisition_rate_per_s'),
        ('loss_rate', 'loss_rate_per_s', 'loss_rate_per_s'),
        ('switch_rate', 'switch_rate_per_s', 'switch_rate_per_s')):
        value = float(profile[column].mean()) if column in profile else float(common[fallback])
        arrays[key] = np.full(trials, value)
    for key in ('acquisition', 'loss', 'switch'):
        arrays['beta_'+key] = np.asarray(float(common['beta_'+key+'_value']))
    latency = int(round(float(common['sensorimotor_latency_sec'])/float(arrays['dt'])))
    arrays['latency_steps'] = np.asarray(latency, np.int32)
    # Match the simulator FIFO convention, as in the earlier eta audit.
    arrays['readout_delay_steps'] = np.asarray(latency+1, np.int32)
    arrays['value_scale'] = np.asarray(source['replay_kwargs']['rw_value_difference_scale'])
    # Learn once with raw evidence. Clipped/unclipped readouts can then be
    # compared on the SAME fields: value evidence does not feed this replay.
    arrays['clip_value_difference'] = np.asarray(False)
    return arrays


def credit_by_origin(prepared, trace):
    """Exact eligibility mass by target identity; no alternative learning rule.

    Each normalized cue contributes unit mass. Two scalar recurrences therefore
    decompose full-grid eligibility even when the targets move. Mass carried
    from the other identity is descriptive, not automatically misassigned.
    """
    current = np.asarray(prepared['current_state'], int)
    before = np.asarray(trace['eligible_duration_pre_reward_sec'])
    after = np.asarray(trace['eligible_duration_post_reward_sec'])
    reward = np.asarray(trace['has_reward'], bool)
    tau = float(prepared['eligibility_tau'])
    scale = float(prepared['associative_reference_area']/prepared['grid_cell_area'])
    state = np.zeros(2)
    mass, other = np.zeros(len(current)), np.full(len(current), np.nan)
    for i, target in enumerate(current):
        if prepared['trial_start'][i]:
            state[:] = 0
        cue = np.zeros(2)
        if target in (0, 1):
            cue[target] = scale
        decay = np.exp(-before[i]/tau)
        state = decay*state+(1-decay)*cue
        mass[i] = state.sum()
        if mass[i] > 0 and target in (0, 1):
            other[i] = state[1-target]/mass[i]
        if reward[i]:
            state[:] = 0
        decay = np.exp(-after[i]/tau)
        state = decay*state+(1-decay)*cue
    error = float(np.max(abs(mass[reward]-np.asarray(trace['trace_mass_at_reward'])[reward]))) if reward.any() else 0.
    if error > 1e-10:
        raise AssertionError('Eligibility by-origin mass does not match production')
    return other, error


if vlrecover.jax is not None:
    def _trace_bank(vectors, arrays):
        def selected(vector):
            trace = vlrecover._associative_internal_trace_impl_jax(vector, arrays, 2)[1]
            return {key: trace[key] for key in TRACE_KEYS}
        return vlrecover.jax.vmap(selected)(vectors)
    _trace_bank_jit = vlrecover.jax.jit(_trace_bank)


def probability_bank(delta, prepared, *, clipped=True):
    """Original conditional readout, calculated without looking at next states."""
    import vleta_profile
    delta = np.asarray(delta)
    if clipped:
        delta = np.clip(delta, -1., 1.)
    n_trials, n_steps = np.shape(prepared['states_2d'])
    n_steps -= 1
    delay = int(prepared['readout_delay_steps'])
    index = np.maximum(np.arange(n_steps)-delay, 0)
    delayed = delta.reshape(-1, n_trials, n_steps)[:, :, index].reshape(len(delta), -1)
    rates = np.column_stack([np.repeat(prepared[key], n_steps)
        for key in ('acquisition_rate', 'loss_rate', 'switch_rate')])
    theta = np.array([0., 0., 0., *[float(prepared['beta_'+key])
        for key in ('acquisition', 'loss', 'switch')]])
    current = np.asarray(prepared['current_state'])
    probabilities = np.stack([vleta_profile._probabilities(theta, d, current, rates,
        np.full(len(current), float(prepared['dt']))) for d in delayed])
    return probabilities, delayed


def expected_kl(reference, candidate):
    """Conditional categorical KL, summed over the prescribed current states."""
    return np.maximum(np.sum(xlogy(reference, reference)
        -xlogy(reference, np.maximum(candidate, 1e-300)), axis=-1), 0.)


def select_profile(kl, specs, *, eta, reference_index):
    indices = np.flatnonzero(np.array([e == eta for _, e in specs]))
    if not len(indices):
        raise ValueError('Eta is absent from the candidate bank')
    best = np.min(kl[indices])
    ties = indices[np.abs(kl[indices]-best) <= 32*np.finfo(float).eps*max(1., abs(best))]
    selected = int(ties[np.argmin([abs(specs[i][0]-specs[reference_index][0]) for i in ties])])
    # Each fixed alpha appears in its eta's profile, so it cannot get worse.
    fixed_alpha = specs[reference_index][0]
    fixed = specs.index((fixed_alpha, eta))
    if kl[selected] > kl[fixed]+1e-10:
        raise AssertionError('Profiled expected KL exceeded the fixed-alpha value')
    return selected


def _rms(x):
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x*x))) if x.size else np.nan


def analyze_case(case, design, *, replicate=0,
    reference_alphas=(.12943203646762824, .5, 1.), reference_eta=.5,
    eta_levels=(0., .1, .5, 1.), alpha_grid=None, duration_sec=1296.,
    dt=1/30, grid_size=31, seed=94301, snapshot_sec=12., bin_sec=12.):
    """Known-readout conditional sensitivity, no closed-loop recovery or fits."""
    started = time.perf_counter()
    alphas = alpha_candidates(reference_alphas) if alpha_grid is None else np.unique(alpha_grid)
    if (reference_eta not in eta_levels or len(set(eta_levels)) != len(eta_levels)
        or any(e < 0 or e > 1 for e in eta_levels)
        or any(a <= 0 or a > 1 for a in alphas)
        or any(a not in alphas for a in reference_alphas)):
        raise ValueError('Distinct eta in [0,1], alpha in (0,1], with all references in bank required')
    prepared, data = base_audit.prepare_case(case, design, replicate=replicate,
        duration_sec=duration_sec, dt=dt, grid_size=grid_size, seed=seed)
    prepared = attach_known_readout(prepared, design)
    arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
    specs = [(float(a), float(e)) for e in eta_levels for a in alphas]
    vectors = vlrecover.jnp.asarray([[a, e, 0.] for a, e in specs])
    n = len(data['global_time'])
    snapshot_indices = np.unique(np.r_[np.arange(0, n, max(round(snapshot_sec/dt), 1)), n-1]).astype(np.int32)
    # Production trace and independently verified optimized raw-map snapshots.
    bank_started = time.perf_counter()
    raw = {key: np.asarray(value) for key, value in _trace_bank_jit(vectors, arrays).items()}
    _, snapshots, bank_delta = family._shared_bank_jit(vectors, arrays,
        vlrecover.jnp.asarray(snapshot_indices), vlrecover.jnp.int32(0), int(prepared['latency_steps']))
    snapshots, bank_delta = np.asarray(snapshots), np.asarray(bank_delta)
    parity = float(np.max(abs(bank_delta-raw['delta_pre_step'][0])))
    if parity > 1e-10:
        raise AssertionError('Optimized snapshot and production PH readout disagree')
    bank_seconds = time.perf_counter()-bank_started
    reference = vlrecover.associative_internal_trace('pearce_hall',
        dict(alpha=reference_alphas[0], eta=reference_eta), prepared)
    overlap_pre, _, overlap_error = base_audit.eligibility_overlap(prepared, reference)
    other_origin, origin_error = credit_by_origin(prepared, reference)
    event = np.asarray(reference['has_reward'], bool)
    exposure_error = float(np.max(abs(reference['eligible_duration_sec']-data['known_eligible'])))
    if exposure_error > 1e-10:
        raise AssertionError('Reconstructed history differs from known eligible exposure')
    event_indices = np.flatnonzero(event)
    reward_error = 0.
    for index, (alpha, eta) in enumerate(specs):
        change = raw['expected_rate_post_segment_per_s'][index, event]-raw['expected_rate_at_reward_per_s'][index, event]
        predicted = alpha*raw['associability_pre_reward'][index, event]*overlap_pre[event]
        if np.sum(raw['positive_clip_l1'][index]) == 0:
            reward_error = max(reward_error, float(np.max(abs(change-predicted))) if event.any() else 0.)
    if reward_error > 1e-10:
        raise AssertionError('Production reward increments disagree with alpha*a*qE')
    tables = {key: [] for key in TABLES}
    meta = dict(case=case, replicate=int(replicate))
    tables['credit'].append(dict(**meta, n_rewards=int(event.sum()),
        mean_reward_overlap=float(np.mean(overlap_pre[event])),
        other_origin_fraction=float(np.mean(other_origin[event])),
        median_sensory_sd=float(np.median(prepared['sensory_sd'])),
        origin_mass_error=origin_error, overlap_mass_error=overlap_error))
    normalized = snapshots/np.maximum(snapshots.sum(-1, keepdims=True), 1e-300)
    for readout, clipped in (('recorded_clip', True), ('unclipped', False)):
        probabilities, delayed = probability_bank(raw['delta_pre_step'], prepared, clipped=clipped)
        for alpha_ref in reference_alphas:
            ri = specs.index((float(alpha_ref), float(reference_eta)))
            kl = np.array([expected_kl(probabilities[ri], p).sum() for p in probabilities])
            selected = {}
            for eta in eta_levels:
                selected['fixed_alpha', eta] = specs.index((float(alpha_ref), float(eta)))
                selected['profiled_alpha', eta] = select_profile(kl, specs, eta=eta, reference_index=ri)
            for (mode, eta), index in selected.items():
                alpha = specs[index][0]
                key = dict(**meta, reference_alpha=float(alpha_ref), reference_eta=float(reference_eta),
                    eta=float(eta), mode=mode, readout=readout, selected_alpha=alpha)
                a = raw['associability_pre_step'][index]
                ar = raw['associability_pre_step'][ri]
                inc = raw['expected_rate_post_segment_per_s'][index, event]-raw['expected_rate_at_reward_per_s'][index, event]
                incr = raw['expected_rate_post_segment_per_s'][ri, event]-raw['expected_rate_at_reward_per_s'][ri, event]
                row = dict(**key, reference_kl_total=float(kl[index]),
                    probability_rms=_rms(probabilities[index]-probabilities[ri]),
                    associability_rms=_rms(a-ar), effective_gain_rms=_rms(alpha*a-alpha_ref*ar),
                    reward_increment_rms=_rms(inc-incr),
                    raw_map_rms=_rms(snapshots[index]-snapshots[ri]),
                    map_js=float(np.mean(dynamics._js(normalized[ri], normalized[index]))),
                    rate_rms=_rms(raw['expected_rate_pre_segment_per_s'][index]-raw['expected_rate_pre_segment_per_s'][ri]),
                    delta_rms=_rms(delayed[index]-delayed[ri]),
                    selected_alpha_at_boundary=bool(alpha == alphas[0] or alpha == alphas[-1]),
                    positive_clip_l1=float(raw['positive_clip_l1'][index].sum()),
                    negative_clip_l1=float(raw['negative_clip_l1'][index].sum()),
                    clipped_value_fraction=float(np.mean(abs(raw['delta_pre_step'][index]) >= 1)),
                    n_steps=n)
                tables['profiles'].append(row)
                bins = np.floor(data['global_time']/bin_sec).astype(int)
                for b in np.unique(bins):
                    use = bins == b
                    reward_use = event & use
                    tables['timeseries'].append(dict(**key, time_sec=float((b+.5)*bin_sec),
                        associability=float(np.mean(a[use])), effective_gain=float(alpha*np.mean(a[use])),
                        rate_rms=_rms(raw['expected_rate_pre_segment_per_s'][index,use]-raw['expected_rate_pre_segment_per_s'][ri,use]),
                        probability_rms=_rms(probabilities[index,use]-probabilities[ri,use]),
                        n_rewards=int(reward_use.sum())))
            for mode in ('fixed_alpha', 'profiled_alpha'):
                if .1 not in eta_levels or 1. not in eta_levels:
                    continue
                lo, hi = selected[mode, .1], selected[mode, 1.]
                low_a = raw['associability_pre_step'][lo]
                high_a = raw['associability_pre_step'][hi]
                post_difference = abs(raw['associability_post_reward'][hi,event_indices]
                    -raw['associability_post_reward'][lo,event_indices])
                next_difference = abs(raw['associability_pre_reward'][hi,event_indices[1:]]
                    -raw['associability_pre_reward'][lo,event_indices[1:]])
                tables['pairs'].append(dict(**meta, reference_alpha=float(alpha_ref), mode=mode,
                    readout=readout, eta_low=.1, eta_high=1., alpha_low=specs[lo][0], alpha_high=specs[hi][0],
                    probability_rms=_rms(probabilities[hi]-probabilities[lo]),
                    conditional_kl_total=float(expected_kl(probabilities[lo], probabilities[hi]).sum()),
                    associability_rms=_rms(high_a-low_a),
                    reward_post_a_difference=float(np.mean(post_difference)) if len(post_difference) else np.nan,
                    next_reward_pre_a_difference=float(np.mean(next_difference)) if len(next_difference) else np.nan,
                    next_to_post_a_difference_ratio=float(np.sum(next_difference)/np.sum(post_difference[:-1]))
                        if np.sum(post_difference[:-1]) > 0 else np.nan))
            for index, (alpha, eta) in enumerate(specs):
                tables['candidate_bank'].append(dict(**meta, reference_alpha=float(alpha_ref),
                    readout=readout, alpha=alpha, eta=eta, reference_kl_total=float(kl[index])))
    tables['timings'].append(dict(**meta, bank_seconds=bank_seconds,
        seconds=time.perf_counter()-started, n_candidates=len(specs), n_snapshots=len(snapshot_indices),
        n_steps=n, n_rewards=int(event.sum()), bank_parity=parity,
        reward_increment_parity=reward_error, generator_exposure_error=exposure_error,
        origin_mass_error=origin_error, overlap_mass_error=overlap_error))
    return {key: pd.DataFrame(value) for key, value in tables.items()}


def run_audit(stage1_path, output_root, *, cases=CASES, replicates=(0,1,2), resume=True, **options):
    import joblib
    source = base_audit.load_stage1(stage1_path)
    original = source['settings']
    settings = dict(schema=SCHEMA, learner_schema=vlrate.SCHEMA,
        stage1_settings=original, cases=list(cases), replicates=list(replicates), options=options,
        scope='Unchanged PH; conditional predictive separation, not recovery or fit to prescribed states',
        backend=vlrecover.jax.default_backend())
    payload = json.dumps(settings, sort_keys=True, default=dynamics._json)
    directory = vlrecover.resolve_host_path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    prepare_options = {k:v for k,v in original['options'].items()
                       if k in ('duration_sec','dt','grid_size','seed')}
    prepare_options.update(options)
    jobs = [(case, replicate) for case in cases for replicate in replicates]
    results = []
    print(f'Step-2 histories: 0/{len(jobs)}', flush=True)
    for number, (case, replicate) in enumerate(jobs, 1):
        path = directory/f'{case}_rep{replicate:02d}.joblib'
        if resume and path.exists():
            result, reused = base_audit.vlsim.load_joblib_portable(path), True
        else:
            result = analyze_case(case, original['design'], replicate=replicate, **prepare_options)
            old = source['timings']
            counts = old.loc[(old['case'] == case) & (old.replicate == replicate), 'n_rewards'].unique()
            if len(counts) != 1 or result['timings'].n_rewards.iloc[0] != counts[0]:
                raise AssertionError('Reward count does not reproduce the completed stage-1 history')
            partial = path.with_suffix('.partial')
            joblib.dump(result, partial, compress=3)
            partial.replace(path)
            reused = False
        results.append(result)
        print(f'Step-2 histories: {number}/{len(jobs)} ({"loaded" if reused else "computed"}; '
              f'{result["timings"].seconds.sum():.1f}s)', flush=True)
    tables = {key: pd.concat([r[key] for r in results], ignore_index=True) for key in TABLES}
    output = dict(settings=settings, directory=str(directory), **tables)
    for key, table in tables.items():
        table.to_csv(directory/f'{key}.csv', index=False)
    joblib.dump(output, directory/'ph_gain_audit.joblib', compress=3)
    return output


def load_audit(path):
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'ph_gain_audit.joblib'
    result = base_audit.vlsim.load_joblib_portable(path)
    if result['settings']['schema'] != SCHEMA:
        raise ValueError('Unsupported step-2 diagnostic schema')
    result['directory'] = str(path.parent)
    return result
