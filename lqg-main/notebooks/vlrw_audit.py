"""Stage 1: production spatial RW with associability fixed at one.

Known conditional hazards generate exogenous reward histories. This is not a
task-accumulator model, closed-loop behavioral fit, PH variant, or recovery run.
The production recurrence is not changed. All gains see each history once.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrate
import vlrecover
import vlsim
import vlfamily_recovery as family
import vlrate_dynamics as dynamics
import vlph_dynamics as mechanism


SCHEMA = 'rw-base-stage1-v1'
CASES = dict(
    single_low=dict(kind='single', rate=.25, sd=.7, dwell=12.),
    single_high=dict(kind='single', rate=1., sd=.7, dwell=12.),
    reversal_sharp=dict(kind='fixed', sd=.1, dwell=12.),
    reversal_typical=dict(kind='fixed', sd=.7, dwell=12.),
    reversal_broad=dict(kind='fixed', sd=1.5, dwell=12.),
    reversal_short_visits=dict(kind='fixed', sd=.7, dwell=1.),
    reversal_trial_resets=dict(kind='reset', sd=.7, dwell=1.),
    reversal_moving_fixed_sd=dict(kind='moving', sd=.7, dwell=1.),
    reversal_moving_sm3=dict(kind='sm3', sd=None, dwell=1.),
)
TABLES = ('curves', 'probes', 'summary', 'adaptation', 'timings')


def releases_from_hazard(rate, onset, offset, trial_start, *, refractory=.25, seed=0):
    """Exact piecewise-constant hazard integration, with physical dead time.

    An Exp(1) hazard threshold defines the next release. Rate is per eligible
    second, not wall second. Reset trial boundaries explicitly; no omissions or
    artificial rewards are generated at a boundary. At most one release fits
    a state step when dt <= refractory.
    """
    rate, onset, offset = map(lambda x: np.asarray(x, float), (rate, onset, offset))
    starts = np.asarray(trial_start, bool)
    if (rate.shape != onset.shape or rate.shape != offset.shape or rate.shape != starts.shape
            or not len(rate) or np.any(~np.isfinite(rate)) or np.any(rate < 0)
            or np.any(offset <= onset) or refractory <= 0
            or np.max(offset-onset) > refractory+1e-12):
        raise ValueError('Finite nonnegative rates and intervals no longer than dead time required')
    rng = np.random.default_rng(seed)
    count, times = np.zeros(len(rate), np.int32), np.zeros(len(rate))
    eligible = np.zeros(len(rate))
    until, accumulated, threshold = -np.inf, 0., rng.exponential()
    for i, (hazard, first, last, start) in enumerate(zip(rate, onset, offset, starts)):
        if start:
            until, accumulated, threshold = -np.inf, 0., rng.exponential()
        first = max(first, until)
        duration = max(last-first, 0.)
        if hazard > 0 and accumulated+hazard*duration >= threshold:
            event = first+(threshold-accumulated)/hazard
            count[i], times[i] = 1, event
            eligible[i] = event-first
            until, accumulated, threshold = event+refractory, 0., rng.exponential()
        else:
            eligible[i] = duration
            accumulated += hazard*duration
    return count, times, eligible


def _cue_rate(px, py, states, field):
    n_axis = px.shape[-1]
    which = np.minimum(np.asarray(states, int), 1)
    x = px[np.arange(len(states)), which]
    y = py[np.arange(len(states)), which]
    result = np.sum((y@np.asarray(field).reshape(n_axis, n_axis))*x, axis=1)
    return np.where(np.asarray(states) != 2, result, 0.)


def prepare_case(case, base_design, *, replicate=0, duration_sec=1296.,
                 dt=1/30, grid_size=31, seed=94301):
    """Create a well-specified exogenous rate history and production arrays."""
    if case not in CASES:
        raise ValueError(f'Unknown case {case!r}')
    if duration_sec <= 0 or not np.isclose(duration_sec/dt, round(duration_sec/dt)):
        raise ValueError('Duration must be a positive integer number of steps')
    specification = CASES[case]
    n = int(round(duration_sec/dt))
    global_time = np.arange(n)*dt
    phase = global_time >= duration_sec/2
    centres = np.array([[-6., 0.], [6., 0.]])
    axis = vlrate.grid_axis(grid_size, 10.792999250480166, 'rate_shared')
    xx, yy = np.meshgrid(axis, axis)
    grid = np.c_[xx.ravel(), yy.ravel()]
    means = np.broadcast_to(centres, (n, 2, 2)).copy()
    sds = np.full((n, 2), specification['sd'] or .7)
    trial_start = np.arange(n) == 0
    onset = global_time.copy()
    trial_ids = np.zeros(n, int)
    if specification['kind'] in ('reset', 'moving', 'sm3'):
        trial_duration = 18.
        if not np.isclose(duration_sec/trial_duration, round(duration_sec/trial_duration)):
            raise ValueError('Trial cases need a whole number of 18-second trials')
        n_trials = int(round(duration_sec/trial_duration))
        n_steps = int(round(trial_duration/dt))
        trial_ids = np.arange(n)//n_steps
        onset = (np.arange(n) % n_steps)*dt
        trial_start = np.arange(n) % n_steps == 0
        if specification['kind'] in ('moving', 'sm3'):
            common = base_design['simulator_kwargs']
            environment = copy.deepcopy(common['environment_kwargs'])
            environment['reward_block_length_range'] = (max(n_trials//2, 1),)*2
            schedule = vlsim.simulate_task_schedule(n_trials=n_trials,
                trial_duration_sec=trial_duration, dt=dt, seed=seed+1000*replicate,
                environment_kwargs=environment)
            profile = pd.DataFrame(common['condition_profile'])
            selected = profile.iloc[np.asarray(schedule['condition_index'], int)]
            sensory = vlsim._sm3_target_beliefs(schedule['target_position_deg'], dt,
                selected.sensory_sd_typical_speed_deg.to_numpy(float),
                selected.beta_velocity.to_numpy(float),
                float(common['rw_initial_sensory_sd_deg']))
            means = sensory['posterior_mean_deg'][:, :-1].reshape(n, 2, 2)
            if specification['kind'] == 'sm3':
                sds = sensory['posterior_sd_deg'][:, :-1].reshape(n, 2)
    state = (np.floor((global_time+1e-10)/specification['dwell']).astype(int) % 2
             if specification['kind'] != 'single' else np.zeros(n, int))
    px, py = vlrate.gaussian_axis_masses(grid, means, sds)
    if specification['kind'] == 'single':
        before = after = np.full(len(grid), float(specification['rate']))
    else:
        # A smooth field is representable on the learner's physical rate grid.
        # Its sensory-weighted hazard, not its peak height, is calibration truth.
        before = .25+.75*np.exp(-.5*np.sum((grid-centres[0])**2, axis=1)/3.5**2)
        after = .25+.75*np.exp(-.5*np.sum((grid-centres[1])**2, axis=1)/3.5**2)
    true_rate = np.where(phase, _cue_rate(px, py, state, after), _cue_rate(px, py, state, before))
    events, event_times, eligible = releases_from_hazard(true_rate, onset, onset+dt,
        trial_start, refractory=.25, seed=seed+1000*replicate+1)
    # For 1-trial cases this is one continuous exposure; in trial cases the
    # production learner resets eligibility/refractory, but NOT learned values.
    n_trials = int(trial_ids[-1]+1)
    n_steps = n//n_trials
    states_2d = np.empty((n_trials, n_steps+1), int)
    states_2d[:, :-1] = state.reshape(n_trials, n_steps)
    states_2d[:, -1] = states_2d[:, -2]
    arrays = dict(grid=grid, initial_shape=np.full(len(grid), .5), maximum_shape=np.asarray(30.),
        sensory_mean=means, sensory_sd=sds, cue_sd=sds, current_state=state.astype(np.int32),
        following_state=states_2d[:, 1:].ravel().astype(np.int32), states_2d=states_2d,
        trial_start=trial_start, onset=onset, offset=onset+dt,
        event_count=events, event_time=event_times,
        initial_reward_rate=np.asarray(1.), eligibility_tau=np.asarray(.9),
        refractory_period=np.asarray(.25), ph_initial_associability=np.asarray(1.),
        ph_outcome_interval=np.asarray(1.), value_scale=np.asarray(1.),
        clip_value_difference=np.asarray(False), sensory_mass_x=px, sensory_mass_y=py,
        dt=np.asarray(dt), n_intervals=np.asarray(n_steps, np.int32),
        n_trials=np.asarray(n_trials, np.int32), latency_steps=np.asarray(0, np.int32),
        acquisition_rate=np.ones(n_trials), loss_rate=np.ones(n_trials)*.05,
        switch_rate=np.ones(n_trials)*.1, beta_acquisition=np.asarray(0.),
        beta_loss=np.asarray(0.), beta_switch=np.asarray(0.))
    arrays.update(vlrate.prepared_metadata(grid, dict(associative_update='rate_shared')))
    return arrays, dict(global_time=global_time, true_rate=true_rate, known_eligible=eligible,
        before_field=before, after_field=after, phase=phase,
        probe_sd=float(np.median(sds)), centres=centres,
        case=case, replicate=int(replicate), duration_sec=duration_sec)


if vlrecover.jax is not None:
    def _trace_bank(vectors, arrays):
        # Actual RW family, not a reimplemented or special-case PH learner.
        return vlrecover.jax.vmap(lambda vector:
            vlrecover._associative_internal_trace_impl_jax(vector, arrays, 1)[1])(vectors)
    _trace_bank_jit = vlrecover.jax.jit(_trace_bank)

    def _overlap_scan(px, py, pre, post, rewarded, trial_start, tau, credit):
        jax, jnp = vlrecover.jax, vlrecover.jnp
        size = px.shape[-1]**2
        def step(trace, inputs):
            x, y, d1, d2, event, start = inputs
            cue = (y[:, None]*x[None, :]).ravel()
            trace = jnp.where(start, jnp.zeros_like(trace), trace)
            d = jnp.exp(-d1/tau)
            before_reward = d*trace+(1-d)*cue*credit
            first_overlap = jnp.sum(cue*before_reward)
            trace = jnp.where(event, jnp.zeros_like(trace), before_reward)
            d = jnp.exp(-d2/tau)
            trace = d*trace+(1-d)*cue*credit
            return trace, (first_overlap, jnp.sum(cue*trace), jnp.sum(before_reward))
        _, output = jax.lax.scan(step, jnp.zeros(size, dtype=px.dtype),
                                (px, py, pre, post, rewarded, trial_start))
        return output
    _overlap_jit = vlrecover.jax.jit(_overlap_scan)


def eligibility_overlap(arrays, trace):
    state = np.asarray(arrays['current_state'])
    px = np.asarray(arrays['sensory_mass_x'])[np.arange(len(state)), state]
    py = np.asarray(arrays['sensory_mass_y'])[np.arange(len(state)), state]
    jnp = vlrecover.jnp
    first, last, mass = map(np.asarray, _overlap_jit(jnp.asarray(px), jnp.asarray(py),
        jnp.asarray(trace['eligible_duration_pre_reward_sec']),
        jnp.asarray(trace['eligible_duration_post_reward_sec']),
        jnp.asarray(trace['has_reward']), jnp.asarray(arrays['trial_start']),
        jnp.asarray(arrays['eligibility_tau']), vlrecover._associative_credit_scale_jax(arrays)))
    rewards = trace['has_reward']
    error = float(np.max(abs(mass[rewards]-trace['trace_mass_at_reward'][rewards]))) if rewards.any() else 0.
    if error > 1e-9:
        raise AssertionError('Independent eligibility overlap bookkeeping disagrees with production')
    return first, last, error


def _summary(indices, trace, truth, overlap, gain):
    pre = trace['eligible_duration_pre_reward_sec'][indices]
    post = trace['eligible_duration_post_reward_sec'][indices]
    duration = pre+post
    predicted = pre*trace['expected_rate_pre_segment_per_s'][indices]+post*trace['expected_rate_post_segment_per_s'][indices]
    true = truth[indices]*duration
    eligible = float(duration.sum())
    if eligible <= 0:
        return dict(eligible_sec=0., n_rewards=0, true_expected_count=0., predicted_count=0.,
                    true_rate=np.nan, predicted_rate=np.nan, observed_rate=np.nan,
                    rmse=np.nan, mean_overlap=np.nan, local_gain=np.nan, local_tau_proxy_sec=np.nan)
    mean_overlap = float(np.sum(pre*overlap[0][indices]+post*overlap[1][indices])/eligible)
    mse = np.sum(pre*(trace['expected_rate_pre_segment_per_s'][indices]-truth[indices])**2
                 +post*(trace['expected_rate_post_segment_per_s'][indices]-truth[indices])**2)/eligible
    return dict(eligible_sec=eligible, n_rewards=int(trace['has_reward'][indices].sum()),
        true_expected_count=float(true.sum()), predicted_count=float(predicted.sum()),
        true_rate=float(true.sum()/eligible), predicted_rate=float(predicted.sum()/eligible),
        observed_rate=float(trace['has_reward'][indices].sum()/eligible), rmse=float(np.sqrt(mse)),
        mean_overlap=mean_overlap, local_gain=float(gain*mean_overlap),
        local_tau_proxy_sec=float(1/max(gain*mean_overlap, 1e-300)))


def analyze_case(case, base_design, *, replicate=0, gains=(.12943203646762824, .5, 1.),
                 updates=('rate_shared', 'rate_local'), duration_sec=1296., dt=1/30,
                 grid_size=31, seed=94301, bin_sec=12., tail_sec=216.):
    started = time.perf_counter()
    if (not len(gains) or any(not np.isfinite(g) or g <= 0 or g > 1 for g in gains)
            or len(set(gains)) != len(gains) or bin_sec <= 0 or tail_sec <= 0):
        raise ValueError('Distinct gains in (0,1] and positive aggregation windows required')
    if any(u not in ('rate_shared', 'rate_local') for u in updates):
        raise ValueError('Stage 1 explicitly tests physical-rate modes')
    prepared, data = prepare_case(case, base_design, replicate=replicate, duration_sec=duration_sec,
        dt=dt, grid_size=grid_size, seed=seed)
    n = len(data['global_time'])
    # Keep the last PRE-step map explicitly; never call it a post-session map.
    snapshot_indices = np.unique(np.r_[np.arange(0, n, max(int(round(bin_sec/dt)), 1)), n-1]).astype(np.int32)
    phase_start = duration_sec/2
    tables = {key: [] for key in TABLES}
    known_hazard = data['true_rate']
    state = np.asarray(prepared['current_state'])
    current_sds = np.asarray(prepared['cue_sd'])[np.arange(n), state]
    for update in updates:
        mode_started = time.perf_counter()
        prepared['associative_update_code'] = np.asarray(vlrate.UPDATE_CODES[update], np.int32)
        arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
        vectors = vlrecover.jnp.asarray([[g, 0., 0.] for g in gains], dtype=arrays['initial_shape'].dtype)
        raw_trace = _trace_bank_jit(vectors, arrays)
        raw_trace = {key: np.asarray(value) for key, value in raw_trace.items()}
        # Snapshot engine's PH eta=0 must reproduce actual RW a=1 exactly.
        _, maps, bank_evidence = family._shared_bank_jit(vectors, arrays,
            vlrecover.jnp.asarray(snapshot_indices), vlrecover.jnp.int32(0), 0)
        maps, bank_evidence = np.asarray(maps), np.asarray(bank_evidence)
        bank_parity = float(np.max(abs(bank_evidence-raw_trace['delta_pre_step'][0])))
        if bank_parity > 1e-10:
            raise AssertionError('RW trace and eta-zero snapshot engine disagree')
        traces = [{key: value[j] for key, value in raw_trace.items()} for j in range(len(gains))]
        overlap_first, overlap_last, eligibility_error = eligibility_overlap(prepared, traces[0])
        overlap = (overlap_first, overlap_last)
        exposure_error = float(np.max(abs(traces[0]['eligible_duration_sec']-data['known_eligible'])))
        if exposure_error > 1e-10:
            raise AssertionError('Generator and production eligible clocks disagree')
        probe_kernel = np.stack([vlrate.gaussian_mass(prepared['grid'], c, np.asarray(data['probe_sd']))
                                 for c in data['centres']])
        for j, gain in enumerate(gains):
            trace = traces[j]
            if not np.array_equal(trace['associability_pre_step'], np.ones(n)):
                raise AssertionError('Stage 1 requires associability fixed at exactly one')
            meta = dict(case=case, update=update, gain=float(gain), replicate=int(replicate))
            event = trace['has_reward']
            positive_error = float(np.max(abs(
                trace['expected_rate_post_segment_per_s'][event]
                -trace['expected_rate_at_reward_per_s'][event]-gain*overlap_first[event]))) if event.any() else 0.
            if trace['positive_clip_l1'].sum() == 0 and positive_error > 1e-9:
                raise AssertionError('Actual reward-rate increment does not equal alpha times cue/eligibility overlap')
            for phase, use in (('before', ~data['phase']), ('after', data['phase'])):
                for site, mask in (('all', np.ones(n, bool)), ('left', state == 0), ('right', state == 1)):
                    indices = np.flatnonzero(use & mask)
                    if not len(indices):
                        continue
                    selected = _summary(indices, trace, known_hazard, overlap, gain)
                    end = phase_start if phase == 'before' else duration_sec
                    tail = indices[data['global_time'][indices] >= end-tail_sec]
                    tail_values = _summary(tail, trace, known_hazard, overlap, gain)
                    tables['summary'].append(dict(**meta, phase=phase, site=site, **selected,
                        tail_true_rate=tail_values['true_rate'], tail_predicted_rate=tail_values['predicted_rate'],
                        tail_rmse=tail_values['rmse'], tail_eligible_sec=tail_values['eligible_sec'],
                        median_sensory_sd=float(np.median(current_sds[indices])),
                        mean_reward_overlap=float(np.mean(overlap_first[indices][event[indices]])) if event[indices].any() else np.nan,
                        clipped_update_l1=float(trace['positive_clip_l1'][indices].sum()+trace['negative_clip_l1'][indices].sum())))
            bins = np.floor(data['global_time']/bin_sec).astype(int)
            for b in np.unique(bins):
                within = bins == b
                phase = 'after' if (b+.5)*bin_sec >= phase_start else 'before'
                for site, mask in (('all', np.ones(n, bool)), ('left', state == 0), ('right', state == 1)):
                    indices = np.flatnonzero(within & mask)
                    if not len(indices):
                        continue
                    metrics = _summary(indices, trace, known_hazard, overlap, gain)
                    tables['curves'].append(dict(**meta, time_sec=float((b+.5)*bin_sec), phase=phase,
                        site=site, n_steps=len(indices), gain_overlap_mean=metrics['mean_overlap'],
                        local_adaptation_gain=metrics['local_gain'], **metrics))
            probe_curves = maps[j]@probe_kernel.T
            probe_truth = np.stack([data['before_field']@probe_kernel.T,
                                    data['after_field']@probe_kernel.T])
            for k, step in enumerate(snapshot_indices):
                after = bool(data['phase'][step])
                for site_number, site in enumerate(('left', 'right')):
                    tables['probes'].append(dict(**meta, time_sec=float(data['global_time'][step]),
                        phase='after' if after else 'before', site=site,
                        predicted_rate=float(probe_curves[k, site_number]),
                        true_rate=float(probe_truth[int(after), site_number])))
            if CASES[case]['kind'] != 'single':
                contrast = probe_curves[:, 1]-probe_curves[:, 0]
                truth_contrast = probe_truth[:, 1]-probe_truth[:, 0]
                after = data['global_time'][snapshot_indices] >= phase_start
                valid = after & (contrast > 0)
                # Sustained sign at three consecutive snapshots (24-s span at 12-s sampling).
                hits = np.flatnonzero(valid[:-2] & valid[1:-1] & valid[2:])
                reversal_time = float(data['global_time'][snapshot_indices[hits[0]]]-phase_start) if len(hits) else np.nan
                tail_mask = data['global_time'][snapshot_indices] >= duration_sec-tail_sec
                tables['adaptation'].append(dict(**meta, sustained_sign_delay_sec=reversal_time,
                    sign_reversal_observed=bool(len(hits)),
                    final_contrast_fraction=float(np.mean(contrast[tail_mask])/truth_contrast[1]),
                    true_contrast=float(truth_contrast[1]),
                    final_contrast=float(np.mean(contrast[tail_mask])),
                    reversal_sec=phase_start, duration_sec=duration_sec))
            tables['timings'].append(dict(**meta, seconds=time.perf_counter()-mode_started,
                n_steps=n, n_rewards=int(event.sum()), a_min=float(trace['associability_pre_step'].min()),
                a_max=float(trace['associability_pre_step'].max()), eligibility_mass_error=eligibility_error,
                generator_exposure_error=exposure_error, rw_eta_zero_parity=bank_parity,
                reward_increment_parity=positive_error,
                minimum_field=float(trace['field_min_post_step'].min()),
                maximum_field=float(trace['field_max_post_step'].max())))
        print(f'  {case}, stream {replicate}: {update}, {len(gains)} gains ({time.perf_counter()-mode_started:.1f}s)', flush=True)
        del raw_trace, traces, maps, arrays
    output = {key: pd.DataFrame(value) for key, value in tables.items()}
    output['seconds'] = time.perf_counter()-started
    return output


def run_stage1(source_directory, output_root, *, cases=tuple(CASES), replicates=(0, 1, 2),
               gains=(.12943203646762824, .5, 1.), resume=True, **options):
    import joblib
    source = vlrecover.resolve_host_path(source_directory)
    base = json.loads((source/'settings.json').read_text())['design']
    settings = dict(schema=SCHEMA, learner_schema=vlrate.SCHEMA, cases=list(cases),
        case_specifications=CASES, replicates=list(replicates), gains=list(gains), options=options,
        source_directory=str(source), design=base,
        scope='Production RW a=1; known conditional rate; no PH/fits/task-accumulator likelihood',
        backend=vlrecover.jax.default_backend())
    payload = json.dumps(settings, sort_keys=True, default=mechanism._json)
    directory = vlrecover.resolve_host_path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    results = []
    jobs = [(case, r) for case in cases for r in replicates]
    print(f'Stage 1 RW histories: 0/{len(jobs)} ({len(gains)} gains per mode)', flush=True)
    for index, (case, replicate) in enumerate(jobs, 1):
        path = directory/f'{case}_rep{replicate:02d}.joblib'
        if resume and path.exists():
            result, reused = vlsim.load_joblib_portable(path), True
        else:
            result = analyze_case(case, base, replicate=replicate, gains=gains, **options)
            temporary = path.with_suffix('.partial')
            joblib.dump(result, temporary, compress=3)
            temporary.replace(path)
            reused = False
        results.append(result)
        print(f'Stage 1 RW histories: {index}/{len(jobs)} ({"loaded" if reused else "computed"}; {result["seconds"]:.1f}s)', flush=True)
    tables = {key: pd.concat([r[key] for r in results], ignore_index=True) for key in TABLES}
    output = dict(settings=settings, directory=str(directory), **tables)
    for key, table in tables.items():
        table.to_csv(directory/f'{key}.csv', index=False)
    joblib.dump(output, directory/'rw_stage1.joblib', compress=3)
    return output


def load_stage1(path):
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'rw_stage1.joblib'
    result = vlsim.load_joblib_portable(path)
    if result['settings']['schema'] != SCHEMA:
        raise ValueError('Unsupported stage-1 audit schema')
    result['directory'] = str(path.parent)
    return result
