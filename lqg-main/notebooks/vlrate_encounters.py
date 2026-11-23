"""Geometry-defined encounter audit of PH learning on immutable histories.

No behavioral simulation or parameter fit is performed. Exogenous task geometry
is reconstructed and checked against the archived sensory arrays. Candidate eta
never selects encounters. All alpha values and behavioral readouts stay fixed.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import vlrecover
import vlrate
import vlsim
import vlph_dynamics as dynamics
import vlrate_dynamics as aligned
import vlrate_validation as validation


SCHEMA = 'ph-spatial-encounter-audit-v1'
TABLES = ('visits', 'rewards', 'probes', 'contrasts', 'coverage', 'matched', 'timings')


def reconstruct_schedule(history):
    """Reconstruct targets/centers only; never regenerate states or releases."""
    environment, state = history['environment'], history['state_simulation']
    pars = environment['parameters']
    allowed = set(inspect.signature(vlsim.simulate_task_environment).parameters)
    kwargs = {key: value for key, value in pars.items()
              if key in allowed and key not in ('seed', 'state_simulation')}
    kwargs['geometry'] = environment['geometry']
    n_trials, n_samples = np.shape(state['states'])
    dt = float(state['parameters']['dt'])
    schedule = vlsim.simulate_task_schedule(n_trials=n_trials,
        trial_duration_sec=(n_samples-1)*dt, dt=dt, seed=int(pars['seed']),
        environment_kwargs=kwargs)
    sp = state['parameters']
    sensory = vlsim._sm3_target_beliefs(schedule['target_position_deg'], dt,
        sp['trial_sensory_sd_typical_speed_deg'], sp['trial_beta_velocity'],
        sp.get('initial_sensory_sd_deg', .001))
    errors = dict(
        sensory_mean_error=float(np.max(abs(sensory['posterior_mean_deg']
                                           -state['sensory_target_mean_deg']))),
        sensory_sd_error=float(np.max(abs(sensory['posterior_sd_deg']
                                         -state['sensory_target_sd_deg']))),
        threshold_error=float(np.max(abs(schedule['trial_reward_threshold_points']
                                    -environment['trial_reward_threshold_points']))))
    if max(errors.values()) > 1e-8:
        raise ValueError(f'Exogenous schedule does not reproduce archived sensory inputs: {errors}')
    # Rewards in this schedule are intentionally empty. They must NEVER replace
    # the actual archived point-accumulator releases in the supplied history.
    return schedule, errors


def encounter_windows(schedule, n_steps, *, window_trials=10):
    """Same old/new center pair in pre-jump, early post-jump and stable windows."""
    starts = np.asarray(schedule['reward_block_start_trial_zero_based'], int)
    n_trials = len(schedule['reward_block_index'])
    rows = []
    for block, start in enumerate(starts[1:], 1):
        stop = int(starts[block+1]) if block+1 < len(starts) else n_trials
        stable = int(start+(stop-start)//2)
        bounds = [('before', max(int(starts[block-1]), int(start)-window_trials), int(start)),
                  ('early', int(start), min(int(start)+window_trials, stop)),
                  ('stable', stable, min(stable+window_trials, stop))]
        for phase, first, last in bounds:
            rows.append(dict(block=block, phase=phase, first_index=first*n_steps,
                last_index=last*n_steps, jump_index=int(start)*n_steps,
                old_center=np.asarray(schedule['reward_centers_deg'][block-1]),
                new_center=np.asarray(schedule['reward_centers_deg'][block])))
    return rows


def select_visits(prepared, schedule, reference_trace, *, radii=(2., 3.5),
                  window_trials=10, minimum_visit_sec=.1,
                  minimum_eligible_sec=.05, minimum_field_contrast=.25):
    """Use perceived target geometry, not candidate surprise or reward presence.

    A site visit requires distance <= radius and that site's physical Gaussian
    field exceed the other site's by >= minimum_field_contrast. Visits stop at
    target-state changes and trial boundaries. No gaps or other-target epochs
    are bridged. Refractory samples can belong to a visit, but contribute zero
    eligible exposure. Reward-free and rewarded visits are both retained.
    """
    n_steps, dt = int(prepared['n_intervals']), float(prepared['dt'])
    state = np.asarray(prepared['current_state'])
    tracking = state != vlsim.NONTRACKING
    mean = np.asarray(prepared['sensory_mean'])[np.arange(len(state)), np.minimum(state, 1)]
    sd = np.asarray(prepared['cue_sd'])[np.arange(len(state)), np.minimum(state, 1)]
    actual = np.asarray(schedule['target_position_deg'])[:, :n_steps].reshape(-1, 2, 2)
    actual = actual[np.arange(len(state)), np.minimum(state, 1)]
    trial_index = np.arange(len(state))//n_steps
    coherence = np.repeat(np.asarray(schedule['target_visibility']), n_steps)
    exposure = np.asarray(reference_trace['eligible_duration_sec'])
    events = np.asarray(reference_trace['has_reward'], bool)
    sigma = float(schedule['parameters']['reward_sigma_deg'])
    visits, coverage = [], []
    for window in encounter_windows(schedule, n_steps, window_trials=window_trials):
        lower, upper = window['first_index'], window['last_index']
        index = np.arange(lower, upper)
        distances = np.stack([np.linalg.norm(mean[index]-window[key], axis=1)
                              for key in ('old_center', 'new_center')], axis=1)
        field = np.exp(-.5*(distances/sigma)**2)
        actual_distances = np.stack([np.linalg.norm(actual[index]-window[key], axis=1)
                                    for key in ('old_center', 'new_center')], axis=1)
        for radius in radii:
            for site_number, site in enumerate(('old', 'new')):
                use = (tracking[index] & (distances[:, site_number] <= radius)
                       & ((field[:, site_number]-field[:, 1-site_number]) >= minimum_field_contrast))
                breaks = np.r_[True, (np.diff(trial_index[index]) != 0)
                               | (np.diff(state[index]) != 0)]
                first = np.flatnonzero(use & (breaks | ~np.r_[False, use[:-1]]))
                last = np.flatnonzero(use & (np.r_[breaks[1:], True] | ~np.r_[use[1:], False]))+1
                if len(first) != len(last):
                    raise AssertionError('Visit boundaries do not pair')
                kept = []
                for a, b in zip(first, last):
                    selected = index[a:b]
                    eligible = float(exposure[selected].sum())
                    if len(selected)*dt+1e-12 < minimum_visit_sec or eligible < minimum_eligible_sec:
                        continue
                    row = dict(visit_id=len(visits), block=window['block'], phase=window['phase'],
                        site=site, radius_deg=float(radius), start_index=int(selected[0]),
                        stop_index=int(selected[-1]+1), duration_sec=len(selected)*dt,
                        eligible_sec=eligible, n_rewards=int(events[selected].sum()),
                        coherence=float(coherence[selected[0]]), sensory_sd=float(np.mean(sd[selected])),
                        distance_deg=float(np.mean(distances[a:b, site_number])),
                        physical_distance_deg=float(np.mean(actual_distances[a:b, site_number])),
                        physical_field_contrast=float(np.mean(field[a:b, site_number]-field[a:b, 1-site_number])),
                        delay_from_jump_sec=float((selected[0]-window['jump_index'])*dt),
                        trial=int(trial_index[selected[0]]+1))
                    kept.append(row)
                    visits.append(row)
                coverage.append(dict(block=window['block'], phase=window['phase'], site=site,
                    radius_deg=float(radius), n_visits=len(kept), n_rewards=sum(r['n_rewards'] for r in kept),
                    eligible_sec=sum(r['eligible_sec'] for r in kept),
                    geometric_sec=float(use.sum()*dt),
                    geometric_eligible_sec=float(exposure[index[use]].sum())))
    visit_columns = ('visit_id', 'block', 'phase', 'site', 'radius_deg',
        'start_index', 'stop_index', 'duration_sec', 'eligible_sec', 'n_rewards',
        'coherence', 'sensory_sd', 'distance_deg', 'physical_distance_deg',
        'physical_field_contrast', 'delay_from_jump_sec', 'trial')
    return pd.DataFrame(visits, columns=visit_columns), pd.DataFrame(coverage)


def cue_moments(prepared):
    """Exact separable cue centroid on the production quadrature grid."""
    state = np.asarray(prepared['current_state'])
    current = np.minimum(state, 1)
    means = np.asarray(prepared['sensory_mean'])[np.arange(len(state)), current]
    sd = np.asarray(prepared['cue_sd'])[np.arange(len(state)), current]
    grid = np.asarray(prepared['grid'])
    n_axis = int(np.sqrt(len(grid)))
    if int(prepared['associative_update_code']) > 0:
        px, py = vlrate.gaussian_axis_masses(grid, means, sd, float(prepared['grid_cell_area']))
    else:
        pieces = []
        for coordinate, axis in enumerate((grid[:n_axis, 0], grid[::n_axis, 1])):
            logp = -.5*((axis-means[:, coordinate, None])/sd[:, None])**2
            p = np.exp(np.maximum(logp-logp.max(1, keepdims=True), -745.))
            pieces.append(p/p.sum(1, keepdims=True))
        px, py = pieces
    mx, my = px@grid[:n_axis, 0], py@grid[::n_axis, 1]
    values = np.column_stack([np.ones(len(state)), mx, my])
    return np.where((state != vlsim.NONTRACKING)[:, None], values, 0.)


if vlrecover.jax is not None:
    def _moments_scan(moments, pre, post, trial_start, rewarded, tau, credit):
        jax, jnp = vlrecover.jax, vlrecover.jnp
        def step(trace, inputs):
            cue, d1, d2, start, reward = inputs
            trace = jnp.where(start, jnp.zeros_like(trace), trace)
            d = jnp.exp(-d1/tau)
            before_reward = d*trace+(1-d)*cue*credit
            trace = jnp.where(reward, jnp.zeros_like(trace), before_reward)
            d = jnp.exp(-d2/tau)
            trace = d*trace+(1-d)*cue*credit
            return trace, before_reward
        return jax.lax.scan(step, jnp.zeros(3, dtype=moments.dtype),
                            (moments, pre, post, trial_start, rewarded))[1]
    _moments_jit = vlrecover.jax.jit(_moments_scan)


def eligibility_centroids(prepared, trace):
    """Replay only linear eligibility moments, not learning or behavior."""
    jnp = vlrecover.jnp
    result = np.asarray(_moments_jit(jnp.asarray(cue_moments(prepared)),
        jnp.asarray(trace['eligible_duration_pre_reward_sec']),
        jnp.asarray(trace['eligible_duration_post_reward_sec']),
        jnp.asarray(prepared['trial_start']), jnp.asarray(trace['has_reward']),
        jnp.asarray(prepared['eligibility_tau']), vlrecover._associative_credit_scale_jax(prepared)))
    rewards = np.asarray(trace['has_reward'], bool)
    parity = float(np.max(abs(result[rewards, 0]-trace['trace_mass_at_reward'][rewards]))) if rewards.any() else 0.
    if parity > 1e-8:
        raise AssertionError(f'Eligibility-moment replay mismatch: {parity:g}')
    centroid = result[:, 1:]/np.maximum(result[:, :1], 1e-300)
    return centroid, parity


def matched_visits(visits, *, maximum_distance=.75):
    """Descriptive early/stable controls matched without candidate quantities.

    Match within block, site, radius and coherence without replacement, using
    mean distance/radius and log duration. Retain the matching distance so a
    sparse/poorly matched subset is never presented as a definitive causal test.
    """
    rows = []
    for _, group in visits.groupby(['block', 'site', 'radius_deg', 'coherence']):
        early = group.loc[group.phase == 'early']
        stable = group.loc[group.phase == 'stable'].copy()
        for a in early.sort_values('start_index').itertuples():
            if stable.empty:
                break
            distance = np.sqrt(((stable.distance_deg-a.distance_deg)/a.radius_deg)**2
                              +(np.log1p(stable.duration_sec)-np.log1p(a.duration_sec))**2)
            pick = distance.idxmin()
            if float(distance.loc[pick]) <= maximum_distance:
                b = stable.loc[pick]
                rows.append(dict(early_visit_id=a.visit_id, stable_visit_id=int(b.visit_id),
                    match_distance=float(distance.loc[pick]), block=int(a.block), site=a.site,
                    radius_deg=float(a.radius_deg), coherence=float(a.coherence)))
                stable = stable.drop(index=pick)
    return pd.DataFrame(rows)


def _visit_metrics(visit, trace, multiplier):
    i = np.arange(visit.start_index, visit.stop_index)
    pre = np.asarray(trace['eligible_duration_pre_reward_sec'])[i]
    post = np.asarray(trace['eligible_duration_post_reward_sec'])[i]
    exposure = pre+post
    expected = pre*trace['expected_rate_pre_segment_per_s'][i]+post*trace['expected_rate_post_segment_per_s'][i]
    omission = pre*trace['omission_surprise_pre_segment'][i]+post*trace['omission_surprise_post_segment'][i]
    events = np.asarray(trace['has_reward'])[i]
    return dict(expected_count=float(expected.sum()), expected_rate=float(expected.sum()/visit.eligible_sec),
        observed_rate=float(visit.n_rewards/visit.eligible_sec),
        omission_surprise=float(omission.sum()/visit.eligible_sec),
        associability=float(np.sum(trace['associability_pre_step'][i]*exposure)/visit.eligible_sec),
        a_change=float(trace['associability_post_step'][i[-1]]-trace['associability_pre_step'][i[0]]),
        reward_surprise=float(np.mean(trace['reward_surprise'][i[events]])) if events.any() else np.nan,
        positive_update_integral=float(multiplier*trace['positive_update_l1'][i].sum()),
        negative_update_integral=float(multiplier*trace['negative_update_l1'][i].sum()))


def _probe_kernel(prepared, center, sd):
    grid = np.asarray(prepared['grid'])
    if int(prepared['associative_update_code']) > 0:
        return vlrate.gaussian_mass(grid, np.asarray(center), np.asarray(sd),
                                    float(prepared['grid_cell_area']))
    value = np.exp(-.5*np.sum((grid-center)**2, axis=1)/sd**2)
    return value/value.sum()


def analyze_history(source_directory, *, source_alpha_equivalent=.5, source_eta=.5,
                    replicate=0, updates=('legacy', 'rate_local', 'rate_shared'),
                    eta_levels=(.1, .5, 1.), radii=(2., 3.5), window_trials=10,
                    minimum_visit_sec=.1, minimum_eligible_sec=.05,
                    minimum_field_contrast=.25, probe_sd_deg=.75):
    """Audit a known-readout history at fixed physical alpha, with no refitting."""
    started = time.perf_counter()
    source = vlrecover.resolve_host_path(source_directory)
    base = json.loads((source/'settings.json').read_text())['design']
    saved = vlsim.load_joblib_portable(source/
        f'alpha_{source_alpha_equivalent:g}_eta_{source_eta:g}_rep_{replicate:02d}.joblib')
    history = saved['history']
    schedule, geometry_errors = reconstruct_schedule(history)
    etas = dynamics._levels(eta_levels, 'eta_levels')
    if source_eta not in etas:
        raise ValueError('eta_levels must contain source_eta for map reference')
    if (window_trials < 1 or int(window_trials) != window_trials or probe_sd_deg <= 0
            or minimum_visit_sec < 0 or minimum_eligible_sec <= 0
            or not 0 <= minimum_field_contrast <= 1
            or not len(radii) or any(not np.isfinite(r) or r <= 0 for r in radii)):
        raise ValueError('Invalid encounter thresholds')
    legacy_config = validation.rate_configuration(base, 'legacy', initial_rate=.5)
    legacy_prepared = vlrecover._prepare_associative_jax_session(history, legacy_config)
    original_delta, original_trace = dynamics._trace(dict(alpha=source_alpha_equivalent, eta=source_eta), legacy_prepared)
    parity = float(np.max(abs(original_delta-np.asarray(saved['truth_delta']).ravel())))
    if parity > 1e-8:
        raise AssertionError(f'Archived generating delta did not replay: {parity:g}')
    original_jumps = np.asarray(saved['anchors'].query("anchor == 'jump' and reference_type == 'jump'")['jump_trial'], int)-1
    if not np.array_equal(original_jumps, schedule['reward_block_start_trial_zero_based'][1:]):
        raise AssertionError('Reconstructed reward jumps differ from archived anchors')
    visits, coverage = select_visits(legacy_prepared, schedule, original_trace,
        radii=radii, window_trials=window_trials, minimum_visit_sec=minimum_visit_sec,
        minimum_eligible_sec=minimum_eligible_sec, minimum_field_contrast=minimum_field_contrast)
    matches = matched_visits(visits)
    meta = dict(replicate=int(replicate), source_alpha_equivalent=float(source_alpha_equivalent))
    tables = {key: [] for key in TABLES}
    tables['coverage'] = [dict(**meta, **row) for row in coverage.to_dict('records')]
    n_steps, n_total = int(legacy_prepared['n_intervals']), len(original_delta)
    windows = encounter_windows(schedule, n_steps, window_trials=window_trials)
    # Trial-boundary raw maps suffice to test what the learned field expects at
    # old/new sites. A few visit endpoints additionally measure within-visit JS.
    spatial_visits = visits.groupby(['radius_deg', 'block', 'phase', 'site'], sort=False).head(2)
    snapshots = np.unique(np.r_[np.arange(0, n_total, n_steps), n_total-1,
        spatial_visits.start_index.to_numpy(int), spatial_visits.stop_index.to_numpy(int)]).clip(0, n_total-1)
    snapshots = np.unique(snapshots).astype(np.int32)
    lookup = {int(step): i for i, step in enumerate(snapshots)}
    factor = aligned.physical_gain_factor(base)
    for update in updates:
        mode_started = time.perf_counter()
        config = validation.rate_configuration(base, update, initial_rate=.5)
        prepared = vlrecover._prepare_associative_jax_session(history, config)
        actual_alpha = source_alpha_equivalent*(1. if update == 'legacy' else factor)
        specs = [(float(actual_alpha), float(eta)) for eta in etas]
        arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
        losses, raw_maps = dynamics._profile_bank(specs, arrays, snapshots, batch_size=len(specs))
        vectors = vlrecover.jnp.asarray([[a, e, 0.] for a, e in specs], dtype=arrays['initial_shape'].dtype)
        raw = dynamics._trace_batch_jit(vectors, arrays)
        raw = {key: np.asarray(value) for key, value in raw.items()}
        traces = [dynamics._trace_aliases({key: value[j] for key, value in raw.items()})[1]
                  for j in range(len(specs))]
        centroid, eligibility_parity = eligibility_centroids(prepared, traces[0])
        state = np.asarray(prepared['current_state'])
        current_mean = np.asarray(prepared['sensory_mean'])[np.arange(n_total), np.minimum(state, 1)]
        lag = np.linalg.norm(centroid-current_mean, axis=1)
        event_indices = np.flatnonzero(traces[0]['has_reward'])
        event_times = (event_indices//n_steps)*n_steps*float(prepared['dt'])+traces[0]['event_time'][event_indices]
        event_position = np.full(n_total, -1, int)
        event_position[event_indices] = np.arange(len(event_indices))
        multiplier = float(prepared['initial_reward_rate'])*float(prepared['grid_cell_area'])
        reference_maps = raw_maps[list(etas).index(source_eta)]
        mode_meta = dict(**meta, update=update, actual_alpha=float(actual_alpha))
        probabilities = []
        for j, (_, eta) in enumerate(specs):
            trace = traces[j]
            p, delayed = aligned._probabilities(trace['delta_pre_step'], prepared)
            probabilities.append(p)
            chosen = p[np.arange(n_total), np.asarray(prepared['following_state'])]
            bank_parity = float(np.max(abs(-np.log(np.maximum(chosen, 1e-300)).reshape(-1, n_steps).sum(1)-losses[j])))
            if bank_parity > 1e-7:
                raise AssertionError('Candidate bank disagrees with production trace')
            candidate = dict(**mode_meta, eta=float(eta))
            by_id = {}
            for visit in visits.itertuples(index=False):
                metrics = _visit_metrics(visit, trace, multiplier)
                row = dict(**candidate, **visit._asdict(), **metrics)
                if visit.start_index in lookup and visit.stop_index in lookup:
                    a, b = raw_maps[j, lookup[visit.start_index]], raw_maps[j, lookup[visit.stop_index]]
                    row['map_js_within_visit'] = float(dynamics._js(a[None], b[None])[0])
                else:
                    row['map_js_within_visit'] = np.nan
                by_id[visit.visit_id] = row
                tables['visits'].append(row)
                selected_events = event_indices[(event_indices >= visit.start_index) & (event_indices < visit.stop_index)]
                for index in selected_events:
                    pos = event_position[index]
                    following_event = int(event_indices[pos+1]) if pos+1 < len(event_indices) else None
                    same_trial = following_event is not None and following_event//n_steps == index//n_steps
                    tables['rewards'].append(dict(**candidate, visit_id=visit.visit_id,
                        block=visit.block, phase=visit.phase, site=visit.site, radius_deg=visit.radius_deg,
                        index=int(index), expected_rate=float(trace['expected_rate_at_reward_per_s'][index]),
                        reward_surprise=float(trace['reward_surprise'][index]),
                        a_before=float(trace['associability_pre_reward'][index]),
                        a_after=float(trace['associability_post_reward'][index]),
                        a_jump=float(trace['associability_post_reward'][index]-trace['associability_pre_reward'][index]),
                        next_reward_a=float(trace['associability_pre_reward'][following_event]) if same_trial else np.nan,
                        next_reward_delay_sec=float(event_times[pos+1]-event_times[pos]) if same_trial else np.nan,
                        positive_update_integral=float(multiplier*trace['positive_update_l1'][index]),
                        next_positive_update_integral=float(multiplier*trace['positive_update_l1'][following_event]) if same_trial else np.nan,
                        eligibility_lag_deg=float(lag[index]),
                        eligible_trace_mass=float(trace['trace_mass_at_reward'][index]),
                        eligibility_distance_old_deg=float(np.linalg.norm(centroid[index]-schedule['reward_centers_deg'][visit.block-1])),
                        eligibility_distance_new_deg=float(np.linalg.norm(centroid[index]-schedule['reward_centers_deg'][visit.block])),
                        sensory_sd=float(visit.sensory_sd), coherence=float(visit.coherence)))
            for match in matches.to_dict('records'):
                a, b = by_id[match['early_visit_id']], by_id[match['stable_visit_id']]
                rows = dict(**candidate, **match)
                for metric in ('expected_rate', 'omission_surprise', 'associability', 'a_change', 'observed_rate'):
                    rows[metric+'_early'] = a[metric]
                    rows[metric+'_stable'] = b[metric]
                    rows[metric+'_difference'] = a[metric]-b[metric]
                tables['matched'].append(rows)
            for window in windows:
                # Include field at start/end of each observation window. This
                # is a smoothed RATE probe, not a normalized posterior density.
                for edge, index in (('start', window['first_index']), ('end', window['last_index'])):
                    if index == n_total:
                        # The production bank stores PRE-step maps. Do not
                        # silently present the last pre-step map as session end.
                        edge = 'end_last_pre_step'
                    index = min(index, n_total-1)
                    if index not in lookup:
                        continue
                    value = raw_maps[j, lookup[index]]
                    ref = reference_maps[lookup[index]]
                    for site in ('old', 'new'):
                        kernel = _probe_kernel(prepared, window[site+'_center'], probe_sd_deg)
                        tables['probes'].append(dict(**candidate, block=window['block'], phase=window['phase'],
                            edge=edge, index=index, probe=site, probe_sd_deg=float(probe_sd_deg),
                            probe_rate=float(prepared['initial_reward_rate'])*(value@kernel),
                            map_js_reference=float(dynamics._js(ref[None], value[None])[0]),
                            map_mass_physical=float(multiplier*value.sum()),
                            field_min=float(prepared['initial_reward_rate'])*float(value.min()),
                            field_max=float(prepared['initial_reward_rate'])*float(value.max())))
        low, high = float(min(etas)), float(max(etas))
        lo, hi = list(etas).index(low), list(etas).index(high)
        for radius in radii:
            for (phase, site), group in visits.loc[visits.radius_deg == radius].groupby(['phase', 'site']):
                indices = np.concatenate([np.arange(row.start_index, row.stop_index) for row in group.itertuples()])
                tables['contrasts'].append(dict(**mode_meta, eta_low=low, eta_high=high,
                    radius_deg=float(radius), phase=phase, site=site, n_intervals=len(indices),
                    eligible_sec=float(traces[0]['eligible_duration_sec'][indices].sum()),
                    probability_rms=float(np.sqrt(np.mean((probabilities[lo][indices]-probabilities[hi][indices])**2))),
                    associability_rms=float(np.sqrt(np.mean((traces[lo]['associability_pre'][indices]-traces[hi]['associability_pre'][indices])**2))),
                    expected_rate_rms=float(np.sqrt(np.mean((traces[lo]['expected_rate_pre'][indices]-traces[hi]['expected_rate_pre'][indices])**2)))))
        tables['contrasts'].append(dict(**mode_meta, eta_low=low, eta_high=high,
            radius_deg=np.nan, phase='all', site='all', n_intervals=n_total,
            eligible_sec=float(traces[0]['eligible_duration_sec'].sum()),
            probability_rms=float(np.sqrt(np.mean((probabilities[lo]-probabilities[hi])**2))),
            associability_rms=float(np.sqrt(np.mean((traces[lo]['associability_pre']-traces[hi]['associability_pre'])**2))),
            expected_rate_rms=float(np.sqrt(np.mean((traces[lo]['expected_rate_pre']-traces[hi]['expected_rate_pre'])**2)))))
        tables['timings'].append(dict(**mode_meta, seconds=time.perf_counter()-mode_started,
            eligibility_mass_parity=eligibility_parity, generating_delta_parity=parity,
            n_visits=len(visits), n_rewards=len(event_indices), n_snapshots=len(snapshots),
            **geometry_errors))
        print(f'  stream {replicate}: {update} complete ({time.perf_counter()-mode_started:.1f}s)', flush=True)
        del arrays, raw, traces, raw_maps, probabilities
    result = {key: pd.DataFrame(value) for key, value in tables.items()}
    result['seconds'] = time.perf_counter()-started
    return result


def run_audit(source_directory, output_root, *, source_alphas=(.5,), source_eta=.5,
              replicates=(0, 1, 2), resume=True, **options):
    """Checkpoint each history; serialize arrays only through compact tables."""
    import joblib
    source = vlrecover.resolve_host_path(source_directory)
    settings = dict(schema=SCHEMA, learner_schema=vlrate.SCHEMA,
        source_directory=str(source), source_settings=json.loads((source/'settings.json').read_text()),
        source_alphas=list(source_alphas), source_eta=float(source_eta), replicates=list(replicates),
        options=options, likelihood='No fit; fixed-alpha pre-likelihood audit and transition predictions only')
    payload = json.dumps(settings, sort_keys=True, default=dynamics._json)
    directory = vlrecover.resolve_host_path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    tasks = [(a, r) for a in source_alphas for r in replicates]
    results = []
    print(f'Encounter audit histories: 0/{len(tasks)}', flush=True)
    for count, (alpha, replicate) in enumerate(tasks, 1):
        path = directory/f'alpha_{alpha:g}_rep_{replicate:02d}.joblib'
        if resume and path.exists():
            result, reused = vlsim.load_joblib_portable(path), True
        else:
            result = analyze_history(source, source_alpha_equivalent=float(alpha),
                source_eta=source_eta, replicate=int(replicate), **options)
            temporary = path.with_suffix('.partial')
            joblib.dump(result, temporary, compress=3)
            temporary.replace(path)
            reused = False
        results.append(result)
        print(f'Encounter audit histories: {count}/{len(tasks)} ({"loaded" if reused else "computed"}; {result["seconds"]:.1f}s)', flush=True)
    tables = {key: pd.concat([item[key] for item in results], ignore_index=True) for key in TABLES}
    output = dict(directory=str(directory), settings=settings, **tables)
    for key, table in tables.items():
        table.to_csv(directory/f'{key}.csv', index=False)
    joblib.dump(output, directory/'encounter_audit.joblib', compress=3)
    return output


def load_audit(path):
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'encounter_audit.joblib'
    result = vlsim.load_joblib_portable(path)
    if result['settings']['schema'] != SCHEMA:
        raise ValueError('Unsupported encounter audit schema')
    result['directory'] = str(path.parent)
    return result
