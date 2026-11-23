"""Best-case no-learning/RW/fixed-eta PH recovery with known behavioral readout.

Closed-loop states and reward histories are generated independently per seed.
Fits are conditional, full-resolution history replays; alpha is selected on a
declared finite grid in whole-trial CV. No behavioral coefficient is fitted.
Synthetic endpoints are additional, exogenously scheduled observations, not
saccades detected from noisy simulator gaze or SM3 posterior probabilities.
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
import vlsensitivity
import vlendpoint as endpoints
import vlendpoint_replay as replay
import vlendpoint_likelihood as spatial
import vleta_profile


FAMILIES = ('no_learning', 'rescorla_wagner', 'pearce_hall')
OBJECTIVES = ('transitions', 'endpoints', 'composite', 'synthetic_joint')


def source_design(source_dir, *, coherence=(.8, 1.), association='strong',
                  n_trials=270, block_length=60, prior_type='uniform',
                  alternating_block_ranges=None, alternating_start=0):
    """Use archived SM3 condition profiles/scaling, not a selected recovery fit."""
    path = vlrecover.resolve_host_path(source_dir)/'within_family_recovery_config.json'
    settings = json.loads(path.read_text(encoding='utf-8'))
    config = copy.deepcopy(settings['base_recovery_config'])
    profile = vlrecover.filter_condition_profile(config['simulator_kwargs']['condition_profile'], coherence)
    beta = float(np.log(settings['association_rate_ratios'][association]))
    config.update(n_sessions=1, compact_recovery_sessions=False, simulation_backend='jax',
                  jax_precision='float64', visibility_levels=list(coherence),
                  association=dict(level=association, **{f'beta_{name}_value': beta
                      for name in ('acquisition', 'loss', 'switch')}))
    sim = config['simulator_kwargs']
    sim.update(n_trials=int(n_trials), condition_profile=profile,
               target_visibility=float(np.mean(coherence)), prior_type=prior_type,
               **{f'beta_{name}_value': beta for name in ('acquisition', 'loss', 'switch')})
    env = sim['environment_kwargs']
    for key in ('reward_block_length_ranges', 'reward_block_range_probabilities',
                'reward_block_regime_order', 'reward_block_regime_start'):
        env.pop(key, None)
    env.update(trial_conditions=profile.to_dict('records'),
               reward_block_length_range=(int(block_length), int(block_length)))
    if alternating_block_ranges is not None:
        bounds = np.asarray(alternating_block_ranges, float)
        if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
                or not np.all(np.isfinite(bounds)) or np.any(bounds != bounds.astype(int))
                or np.any(bounds[:, 0] <= 0) or np.any(bounds[:, 1] < bounds[:, 0])
                or int(alternating_start) != alternating_start or not 0 <= alternating_start < len(bounds)):
            raise ValueError('Alternating block ranges must be positive integer (min,max) pairs and start must index them')
        env.update(reward_block_length_range=None,
                   reward_block_length_ranges=tuple(tuple(map(int, row)) for row in bounds),
                   reward_block_regime_order='alternating', reward_block_regime_start=int(alternating_start))
    config['replay_kwargs']['prior_type'] = prior_type
    return config


def recovery_tasks(alphas=(.25, .5, 1.), n_replicates=5):
    alphas = np.asarray(alphas, float)
    if (not len(alphas) or len(np.unique(alphas)) != len(alphas)
            or not np.all(np.isfinite(alphas)) or np.any((alphas <= 0)|(alphas > 1))
            or int(n_replicates) != n_replicates or n_replicates < 1):
        raise ValueError('Unique generating alphas in (0,1] and positive integer repetitions required')
    settings = [('no_learning', 0.)]+[(name, float(alpha)) for name in FAMILIES[1:] for alpha in alphas]
    return pd.DataFrame([dict(generating_family=name, generating_alpha=alpha, replicate=replicate)
                         for replicate in range(int(n_replicates)) for name, alpha in settings])


def _opportunities(history, arrays, max_events, event_stride, latency_spread_ms):
    states = history['state_simulation']['states']
    n_trials, n_steps = states.shape[0], states.shape[1]-1
    latency = float(history['state_simulation']['parameters']['sensorimotor_latency_sec'])
    schedule = replay.gaussian_planning_alignment(n_trials, n_steps, float(arrays['dt']), latency,
        max_events=max_events, event_stride=event_stride, latency_spread_ms=latency_spread_ms)
    selected = np.unique(np.concatenate([item[2] for item in schedule])).astype(np.int32)
    means, sds = np.asarray(arrays['sensory_mean']), np.asarray(arrays['sensory_sd'])
    rows = []
    for index, (trial, step, source, weight) in enumerate(schedule):
        row = dict(event_id=index, session_id='simulation', trial=trial,
                   onset_sec=step*float(arrays['dt']), current_state=int(states[trial, step]))
        targets = np.sum(means[source]*weight[:, None, None], axis=0)
        for target, name in enumerate(('left', 'right')):
            for dimension, axis in enumerate(('x', 'y')):
                row[f'target_{name}_{axis}_deg'] = targets[target, dimension]
            row[f'sensory_sd_{name}_deg'] = float(np.sqrt(weight@sds[source, target]**2))
        rows.append(row)
    return pd.DataFrame(rows), selected, [np.searchsorted(selected, item[2]) for item in schedule], [item[3] for item in schedule]


if vlrecover.jax is not None:
    def _replay_known(vector, arrays, selected):
        scalars, maps = vlrecover._associative_evidence_one_session_jax(
            vector, arrays, 2, snapshot_indices=selected)
        evidence, _, mass, _ = scalars
        # The existing closed-loop simulator uses a FIFO of length nominal
        # latency_steps+1. Match that ACTUAL generating readout, not the helper
        # replay's nominal latency, to make this an exact known-readout test.
        n_trials, n_samples = arrays['states_2d'].shape
        n_steps = n_samples-1
        source = vlrecover.jnp.maximum(vlrecover.jnp.arange(n_steps)-arrays['latency_steps']-1, 0)
        delayed = evidence.reshape(n_trials, n_steps)[:, source].ravel()
        rates = vlrecover.jnp.stack([vlrecover.jnp.repeat(arrays[key], n_steps)
                                    for key in ('acquisition_rate', 'loss_rate', 'switch_rate')], axis=1)
        theta = vlrecover.jnp.stack((vector[0]*0, vector[0]*0, vector[0]*0,
            arrays['beta_acquisition'], arrays['beta_loss'], arrays['beta_switch']))
        p = vleta_profile._probabilities(theta, delayed, arrays['current_state'], rates,
            vlrecover.jnp.full_like(delayed, arrays['dt']), vlrecover.jnp)
        chosen = p[vlrecover.jnp.arange(len(p)), arrays['following_state']]
        loss = -vlrecover.jnp.log(vlrecover.jnp.maximum(chosen, 1e-300))
        return loss.reshape(n_trials, n_steps).sum(1), maps*mass[selected, None], evidence

    _replay_known_jit = vlrecover.jax.jit(_replay_known)
    _replay_bank_jit = vlrecover.jax.jit(vlrecover.jax.vmap(_replay_known, in_axes=(0, None, None)))

    def _shared_bank(vectors, arrays, selected, truth_index):
        """Exact RW/PH recurrence: share kernels/trace and scalar snapshot branch.

        Unlike vmap of a full replay, the snapshot predicate is one scalar.
        This avoids converting its conditional into an every-step selection
        of the entire candidate x event x grid buffer on GPU.
        """
        jax, jnp = vlrecover.jax, vlrecover.jnp
        alpha, eta = vectors[:, 0], vectors[:, 1]
        initial = arrays['initial_shape']
        tiny, floor = jnp.finfo(initial.dtype).tiny, 1e-9
        n_trials, n_samples = arrays['states_2d'].shape
        n_steps = n_samples-1
        # Constant-shape buffer of nominal latency+1, exactly as generation.
        delay_length = 1+int(arrays['latency_steps'])
        rate_code = arrays.get('associative_update_code', 0)
        credit_scale = vlrecover._associative_credit_scale_jax(arrays)
        readout_scale = vlrecover._associative_readout_scale_jax(arrays)
        def expected_rate(shape, trace, cue):
            mass = jnp.sum(trace)
            legacy = (shape@trace)*arrays['initial_reward_rate']/jnp.maximum(mass, tiny)
            current = (shape@cue)*arrays['initial_reward_rate']
            return jnp.where(rate_code > 0, current, legacy)
        def segment(shape, trace, associability, refractory, start, stop, cue):
            duration = jnp.maximum(stop-jnp.maximum(start, refractory), 0.)
            decay = jnp.exp(-duration/arrays['eligibility_tau'])
            trace = jnp.where(duration > 0, decay*trace+(1-decay)*cue*credit_scale, trace)
            before = expected_rate(shape, trace, cue)
            predicted = jnp.where(rate_code == 2, before[:, None],
                                  arrays['initial_reward_rate']*shape)*duration
            shape = jnp.clip(shape-alpha[:, None]*associability[:, None]*trace[None, :]*predicted,
                             floor, arrays['maximum_shape'])
            # Legacy used the already-decremented trace-weighted field. New
            # rate modes use current-cue hazard BEFORE the omission update.
            expected = jnp.where(rate_code > 0, before, expected_rate(shape, trace, cue))
            surprise = -jnp.expm1(-jnp.maximum(expected, 0.)*arrays['ph_outcome_interval'])
            adapt = -jnp.expm1(-eta*duration/arrays['ph_outcome_interval'])
            associability = associability+adapt*(surprise-associability)
            return shape, trace, associability
        def step(carry, inputs):
            shape, trace, assoc, refractory, buffer, snapshots, cursor = carry
            (index, sensory_mean, sensory_sd, cue_sd, current, trial_start,
             onset, offset, event_count, event_time, following, acquisition, loss, switching) = inputs[:14]
            trace = jnp.where(trial_start, jnp.zeros_like(trace), trace)
            refractory = jnp.where(trial_start, -jnp.inf, refractory)
            wanted = index == selected[jnp.minimum(cursor, len(selected)-1)]
            snapshots = jax.lax.cond(wanted, lambda x: x.at[:, cursor].set(shape), lambda x: x, snapshots)
            cursor = cursor+wanted.astype(jnp.int32)
            belief = shape/jnp.sum(shape, axis=1, keepdims=True)
            if 'sensory_mass_x' in arrays:
                px, py = inputs[14].T, inputs[15].T
                kernels = (py[:, None, :]*px[None, :, :]).reshape(len(initial), -1)
            else:
                kernels = vlrecover._associative_mass_jax(
                    arrays['grid'], sensory_mean, sensory_sd, arrays)
            values = (belief@kernels)*readout_scale
            evidence = (values[:, 0]-values[:, 1])/arrays['value_scale']
            evidence = jnp.where(arrays['clip_value_difference'], jnp.clip(evidence, -1., 1.), evidence)
            buffer = jnp.where(trial_start, jnp.repeat(evidence[:, None], delay_length, axis=1), buffer)
            delayed = buffer[:, 0]
            buffer = jnp.concatenate((buffer[:, 1:], evidence[:, None]), axis=1)
            advantage = jnp.where(current == 0, -delayed, delayed)
            loss_rate = 2*loss*jax.nn.sigmoid(arrays['beta_loss']*advantage)
            switch_rate = switching*jnp.exp(jnp.clip(arrays['beta_switch']*advantage, -50., 50.))
            tracked_total = loss_rate+switch_rate
            total = jnp.where(current == 2, acquisition, tracked_total)
            acquire_left = jax.nn.sigmoid(arrays['beta_acquisition']*delayed)
            event_rate = jnp.where(current == 2, acquisition*jnp.where(following == 0, acquire_left, 1-acquire_left),
                                   jnp.where(following == 2, loss_rate, switch_rate))
            probability = jnp.where(current == following, jnp.exp(-total*arrays['dt']),
                                    -jnp.expm1(-total*arrays['dt'])*event_rate/jnp.maximum(total, tiny))
            losses = -jnp.log(jnp.maximum(probability, 1e-300))
            center, width = sensory_mean[jnp.clip(current, 0, 1)], cue_sd[jnp.clip(current, 0, 1)]
            if 'sensory_mass_x' in arrays:
                cue = kernels[:, jnp.clip(current, 0, 1)]
            else:
                def integrated_cue(_):
                    return vlrecover._associative_mass_jax(
                        arrays['grid'], center[None, :], jnp.asarray([width]),
                        arrays, stable_legacy=True)[:, 0]
                def sampled_cue(_):
                    # Keep the old unnormalized sampler and its one-and-only
                    # normalization below bitwise, including its width floor.
                    log_cue = -.5*jnp.sum((arrays['grid']-center)**2, axis=1)/jnp.maximum(width*width, 1e-12)
                    return jnp.exp(jnp.clip(log_cue-jnp.max(log_cue), -745., 0.))
                cue = jax.lax.cond(rate_code > 0, integrated_cue, sampled_cue, operand=None)
            cue = jnp.where(current != 2, cue/jnp.maximum(cue.sum(), tiny), jnp.zeros_like(cue))
            rewarded = event_count > 0
            shape, trace, assoc = segment(shape, trace, assoc, refractory, onset,
                                          jnp.where(rewarded, event_time, offset), cue)
            expected = expected_rate(shape, trace, cue)
            reward_surprise = jnp.exp(-jnp.maximum(expected, 0.)*arrays['ph_outcome_interval'])
            shape = jnp.where(rewarded, jnp.clip(shape+alpha[:, None]*assoc[:, None]*trace[None, :],
                                               floor, arrays['maximum_shape']), shape)
            assoc = jnp.where(rewarded, assoc+eta*(reward_surprise-assoc), assoc)
            trace = jnp.where(rewarded, jnp.zeros_like(trace), trace)
            refractory = jnp.where(rewarded, event_time+arrays['refractory_period'], refractory)
            shape, trace, assoc = segment(shape, trace, assoc, refractory,
                                          jnp.where(rewarded, event_time, offset), offset, cue)
            return (shape, trace, assoc, refractory, buffer, snapshots, cursor), (losses, evidence[truth_index])
        carry = (jnp.repeat(initial[None, :], len(vectors), axis=0), jnp.zeros_like(initial),
                 jnp.full((len(vectors),), arrays['ph_initial_associability']), -jnp.inf,
                 jnp.zeros((len(vectors), delay_length), dtype=initial.dtype),
                 jnp.zeros((len(vectors), len(selected), len(initial)), dtype=initial.dtype), jnp.int32(0))
        rates = [jnp.repeat(arrays[key], n_steps) for key in ('acquisition_rate', 'loss_rate', 'switch_rate')]
        inputs = (jnp.arange(len(arrays['current_state'])), arrays['sensory_mean'], arrays['sensory_sd'],
                  arrays['cue_sd'], arrays['current_state'], arrays['trial_start'], arrays['onset'],
                  arrays['offset'], arrays['event_count'], arrays['event_time'], arrays['following_state'], *rates)
        if 'sensory_mass_x' in arrays:
            inputs += (arrays['sensory_mass_x'], arrays['sensory_mass_y'])
        final, (losses, truth_evidence) = jax.lax.scan(step, carry, inputs)
        return losses.reshape(n_trials, n_steps, len(vectors)).sum(1).T, final[-2], truth_evidence

    # latency_steps sets a carry dimension, and therefore must remain static.
    def _bank_with_latency(vectors, arrays, selected, truth_index, latency):
        return _shared_bank(vectors, dict(arrays, latency_steps=latency), selected, truth_index)
    _shared_bank_jit = vlrecover.jax.jit(_bank_with_latency, static_argnums=(4,))


def _vector(alpha, eta, dtype):
    return vlrecover.jnp.asarray([alpha, eta, 0.], dtype=dtype)


def _field_values(raw_maps, rows, weights, grid, events):
    raw = np.stack([weight@raw_maps[index] for index, weight in zip(rows, weights)])
    sd = np.sqrt(.5*(events.sensory_sd_left_deg.to_numpy()**2+events.sensory_sd_right_deg.to_numpy()**2))
    return endpoints.expected_reward_fields(grid, raw, sensory_sd_deg=sd)


def _score(tsum, nsteps, enll, trials, mask, weight):
    nt, ne = int(mask.sum())*nsteps, int(mask[trials].sum())
    if nt == 0 or ne == 0:
        raise ValueError('Each CV split requires transitions and endpoint opportunities')
    transition = float(tsum[mask].sum()/nt)
    endpoint = float(enll[mask[trials]].mean())
    return dict(transitions=transition, endpoints=endpoint,
                composite=transition+weight*endpoint,
                synthetic_joint=transition+ne/nt*endpoint)


def _classify(scores, tolerance=1e-10):
    best = min(scores.values())
    tied = [name for name in FAMILIES if scores[name]-best <= tolerance]
    # alpha=0 is a genuine shared boundary, not successful distinction of
    # three identical models. Prefer the parsimonious null for the forced
    # winner, and ALSO report the full tie set and whether it was unique.
    return tied[0], '|'.join(tied), len(tied) == 1


def score_recovery_bank(bank, *, event_trials, n_trials, n_steps,
                        generating_family, n_folds=3, seed=2026,
                        composite_weight=1.):
    """Shared family-independent selection on whole-trial held-out scores.

    A bank entry supplies family/alpha and per-trial transition loss sums plus
    per-event endpoint losses. This function never generates observations or
    changes their interpretation; callers must declare their generative model.
    All candidates must score exactly the same observed events/history.
    """
    event_trials = np.asarray(event_trials, int)
    if not 2 <= int(n_folds) <= n_trials or not len(event_trials):
        raise ValueError('Need nonempty events and 2 <= folds <= trials')
    if np.any((event_trials < 0) | (event_trials >= n_trials)):
        raise ValueError('Event trials must index the observed trial path')
    for item in bank:
        if (np.shape(item['transition_sum']) != (n_trials,)
                or np.shape(item['endpoint_nll']) != (len(event_trials),)
                or not np.all(np.isfinite(item['transition_sum']))
                or not np.all(np.isfinite(item['endpoint_nll']))):
            raise ValueError('Each candidate needs finite, aligned losses')
    shuffled = np.arange(n_trials)
    np.random.default_rng(seed).shuffle(shuffled)
    selected_rows, score_rows = [], []
    heldout = {objective: {name: [np.zeros(n_trials), np.zeros(len(event_trials))]
                          for name in FAMILIES} for objective in OBJECTIVES}
    for fold, test_trials in enumerate(np.array_split(shuffled, int(n_folds)), 1):
        test = np.isin(np.arange(n_trials), test_trials)
        train_scores = [_score(item['transition_sum'], n_steps, item['endpoint_nll'],
                               event_trials, ~test, composite_weight) for item in bank]
        for objective in OBJECTIVES:
            for name in FAMILIES:
                eligible = [i for i, item in enumerate(bank)
                            if item['family'] in (name, 'no_learning')]
                if name == 'no_learning':
                    eligible = [i for i, item in enumerate(bank) if item['family'] == name]
                index = min(eligible, key=lambda i: train_scores[i][objective])
                item = bank[index]
                target = heldout[objective][name]
                target[0][test] = item['transition_sum'][test]
                target[1][test[event_trials]] = item['endpoint_nll'][test[event_trials]]
                selected_rows.append(dict(fold=fold, objective=objective, candidate_family=name,
                    fitted_alpha=item['alpha'], train_score=train_scores[index][objective],
                    heldout_score=_score(item['transition_sum'], n_steps, item['endpoint_nll'],
                        event_trials, test, composite_weight)[objective]))
    decisions = []
    for objective in OBJECTIVES:
        scores = {}
        for name, (tsum, enll) in heldout[objective].items():
            components = _score(tsum, n_steps, enll, event_trials,
                                np.ones(n_trials, bool), composite_weight)
            scores[name] = components[objective]
            score_rows.append(dict(objective=objective, candidate_family=name, **components))
        winner, tied, unique = _classify(scores)
        wrong = min(value for name, value in scores.items() if name != generating_family)
        decisions.append(dict(objective=objective, winner=winner, tied_families=tied,
            unique_winner=unique, correct=winner == generating_family,
            true_in_tie=generating_family in tied.split('|'),
            nll_margin_best_wrong_minus_true=wrong-scores[generating_family]))
    return dict(decisions=pd.DataFrame(decisions), selections=pd.DataFrame(selected_rows),
                scores=pd.DataFrame(score_rows), heldout_losses=heldout)


def recover_one(config, *, generating_family, generating_alpha, replicate,
                eta=.5, alpha_grid=np.linspace(0, 1, 17), n_folds=3,
                max_events=120, event_stride=12, latency_spread_ms=25.,
                endpoint_rho=2., endpoint_sd_deg=1.5, endpoint_value_scale=1.,
                composite_weight=1., bank_batch_size=8, seed=90210):
    """Generate ONCE, fit alpha only, and compare on held-out whole trials."""
    started = time.perf_counter()
    if generating_family not in FAMILIES or not 0 < eta <= 1:
        raise ValueError('Use no_learning, rescorla_wagner or pearce_hall and positive fixed eta')
    grid = np.asarray(alpha_grid, float)
    if (grid.ndim != 1 or not len(grid) or not np.all(np.isfinite(grid))
            or np.any(np.diff(grid) <= 0) or grid[0] != 0 or grid[-1] != 1):
        raise ValueError('alpha_grid must increase from 0 to 1, including both endpoints')
    if generating_family != 'no_learning' and generating_alpha not in grid:
        raise ValueError('Include generating alphas in the candidate grid to avoid grid misspecification')
    if generating_family == 'no_learning' and generating_alpha != 0:
        raise ValueError('No learning requires alpha=0')
    if endpoint_sd_deg <= 0 or endpoint_rho < 0 or endpoint_value_scale <= 0 or composite_weight < 0:
        raise ValueError('Invalid endpoint noise, pull, or common score scales')
    simulation_config = copy.deepcopy(config)
    # New seeds, independent of the selected earlier poor-recovery example.
    simulation_config.update(seed=seed, environment_seed=seed+1, reward_error_seed=seed+2)
    family = 'pearce_hall' if generating_family == 'pearce_hall' else 'rescorla_wagner'
    parameters = dict(alpha=float(generating_alpha))
    if family == 'pearce_hall':
        parameters['eta'] = eta
    history = vlrecover.simulate_family_sessions(family, parameters, simulation_config, replicate=replicate)[0]
    # Audit actual generated schedules, including the right-censored last block.
    environment = history['environment']
    environment_options = simulation_config['simulator_kwargs']['environment_kwargs']
    if environment_options.get('reward_block_regime_order') == 'alternating':
        bounds = np.asarray(environment_options['reward_block_length_ranges'], int)
        regimes = np.asarray(environment['reward_block_regime_index'], int)
        lengths = np.asarray(environment['reward_block_lengths'], int)
        expected = (np.arange(len(regimes))+int(environment_options.get('reward_block_regime_start', 0))) % len(bounds)
        if (not np.array_equal(regimes, expected) or np.any(lengths <= 0)
                or np.any(lengths > bounds[regimes, 1])
                or np.any(lengths[:-1] < bounds[regimes[:-1], 0])):
            raise ValueError('Generated reward blocks do not match the requested alternating schedule')
    simulation_seconds = time.perf_counter()-started
    prepared = vlrecover._prepare_associative_jax_session(history, simulation_config)
    arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
    events, selected, snapshot_rows, weights = _opportunities(history, arrays, max_events, event_stride, latency_spread_ms)
    dtype = arrays['initial_shape'].dtype
    specs = [('no_learning', 0., 0.)]+[(name, float(alpha), eta if name == 'pearce_hall' else 0.)
                                   for name in FAMILIES[1:] for alpha in grid if alpha > 0]
    truth_index = next(i for i, (name, alpha, _) in enumerate(specs)
                       if name == generating_family and alpha == generating_alpha)
    vectors = vlrecover.jnp.stack([_vector(alpha, e, dtype) for _, alpha, e in specs])
    replay_start = time.perf_counter()
    output = _shared_bank_jit(vectors, arrays, vlrecover.jnp.asarray(selected),
        vlrecover.jnp.int32(truth_index), int(prepared['latency_steps']))
    output[0].block_until_ready()
    trial_losses, snapshots, truth_evidence = map(np.asarray, output)
    truth_maps = snapshots[truth_index]
    saved_evidence = np.asarray(history['state_simulation']['value_difference_evidence_left_minus_right']).ravel()
    discrepancy = float(np.max(np.abs(truth_evidence-saved_evidence)))
    if discrepancy > 1e-8:
        raise ValueError(f'Generating learner and replay differ ({discrepancy:g}); do not score mismatched models')
    grid_deg = np.asarray(arrays['grid'])
    sd = np.sqrt(.5*(events.sensory_sd_left_deg.to_numpy()**2+events.sensory_sd_right_deg.to_numpy()**2))
    raw_truth_fields = np.stack([w@truth_maps[index] for index, w in zip(snapshot_rows, weights)])
    candidate = replay.from_exact_fields(label='truth', parameters=parameters, grid_deg=grid_deg,
        event_fields=raw_truth_fields, events=events, transition_probabilities=np.full((1, 3), 1/3),
        current_state=np.zeros(1, int), following_state=np.zeros(1, int),
        transition_groups=np.array(['unused']), metadata=dict(endpoint_sensory_sd_deg=sd))
    endpoint_seed = int(seed+5_000_000+int(replicate)*100_000)
    events, known = endpoints.make_controlled_endpoint_observations(
        dict(events=events, candidates=[candidate]), rho=endpoint_rho,
        residual_sd_deg=endpoint_sd_deg, value_scale=endpoint_value_scale, seed=endpoint_seed)
    observed = events[['endpoint_x_deg', 'endpoint_y_deg']].to_numpy(float)
    bank = []
    for local, spec in enumerate(specs):
        spatial_grid, fields = _field_values(snapshots[local], snapshot_rows, weights, grid_deg, events)
        logpdf = spatial.endpoint_logpdf(spatial_grid, fields, known['mean'], known['covariance'], observed,
            rho=endpoint_rho, value_scale=endpoint_value_scale)
        bank.append(dict(family=spec[0], alpha=spec[1], eta=spec[2],
                         transition_sum=trial_losses[local], endpoint_nll=-logpdf))
    replay_seconds = time.perf_counter()-replay_start
    n_trials, n_samples = np.asarray(history['state_simulation']['states']).shape
    n_steps = n_samples-1
    event_trials = events.trial.to_numpy(int)
    scored = score_recovery_bank(bank, event_trials=event_trials, n_trials=n_trials,
        n_steps=n_steps, generating_family=generating_family, n_folds=n_folds,
        seed=seed+replicate, composite_weight=composite_weight)
    return dict(**scored, event_trials=event_trials,
                n_steps=n_steps, generating_family=generating_family, generating_alpha=generating_alpha,
                replicate=replicate, max_truth_replay_error=discrepancy,
                fraction_true_evidence_at_clip=float(np.mean(np.abs(truth_evidence) >= 1-1e-10)),
                n_reward_events=int(np.asarray(history['environment']['reward_event_count']).sum()),
                n_trials=n_trials, n_endpoints=len(events),
                reward_block_lengths=np.asarray(environment['reward_block_lengths']),
                reward_block_regime_index=np.asarray(environment['reward_block_regime_index']),
                timing=dict(simulation_seconds=simulation_seconds, replay_seconds=replay_seconds,
                            total_seconds=time.perf_counter()-started))


def run_known_readout_recovery(config, *, output_root, generating_alphas=(.25, .5, 1.),
                               n_replicates=5, resume=True, n_jobs=1, **kwargs):
    """Per-dataset checkpoints; no selected previous good/bad fits enter this run."""
    import joblib
    tasks = recovery_tasks(generating_alphas, n_replicates)
    settings = dict(schema='known-readout-family-recovery-v1', design=config,
                    generating_alphas=list(generating_alphas), n_replicates=n_replicates, options=kwargs,
                    selection='training-only finite-grid alpha selection; grouped-trial heldout scores',
                    known_readout='all transition rates/value coefficients, endpoint baseline/rho/covariance',
                    actual_transition_delay='simulator FIFO nominal steps+1, matched exactly',
                    tie_rule='absolute NLL tolerance 1e-10; prefer no-learning, report full tie set',
                    runtime=dict(jax=vlrecover.jax.__version__, devices=[str(d) for d in vlrecover.jax.devices()]))
    payload = json.dumps(settings, sort_keys=True, default=lambda x: x.to_dict('records') if isinstance(x, pd.DataFrame)
                         else x.tolist() if isinstance(x, np.ndarray) else str(x))
    directory = Path(output_root)/hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    def run_task(task):
        path = directory/f"{task['generating_family']}_alpha_{task['generating_alpha']:g}_rep_{task['replicate']:02d}.joblib"
        if resume and path.exists():
            result = joblib.load(path)
            action = 'loaded'
        else:
            result = recover_one(config, **task, **kwargs)
            joblib.dump(result, path, compress=3)
            action = 'computed'
        return result, action
    records = tasks.to_dict('records')
    if int(n_jobs) == 1:
        def generate():
            for index, task in enumerate(records, 1):
                print(f"Starting family recovery {index}/{len(tasks)}: {task}", flush=True)
                yield run_task(task)
        results = generate()
    else:
        if any(device.platform != 'cpu' for device in vlrecover.jax.devices()):
            raise ValueError('Use n_jobs=1 on GPU to avoid competing device allocations')
        from joblib import Parallel, delayed, parallel_config
        # Independent process workers, each with one BLAS thread; no nested
        # fold/candidate parallelism. Stream completed jobs for progress.
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=int(n_jobs), return_as='generator_unordered')(
                delayed(run_task)(task) for task in records)
    all_results = []
    for index, (result, action) in enumerate(results, 1):
        all_results.append(result)
        print(f"Family recovery finished: {index}/{len(tasks)} ({action}, {result['timing']['total_seconds']:.1f}s)", flush=True)
    tables = {}
    for key in ('decisions', 'selections', 'scores'):
        pieces = []
        for result in all_results:
            frame = result[key].copy()
            for column in ('generating_family', 'generating_alpha', 'replicate', 'max_truth_replay_error',
                           'fraction_true_evidence_at_clip', 'n_reward_events'):
                frame[column] = result[column]
            pieces.append(frame)
        tables[key] = pd.concat(pieces, ignore_index=True)
        tables[key].to_csv(directory/f'{key}.csv', index=False)
    schedule_rows = []
    for result in all_results:
        lengths, regimes = result.get('reward_block_lengths'), result.get('reward_block_regime_index')
        if lengths is not None:
            for block, (length, regime) in enumerate(zip(lengths, regimes)):
                schedule_rows.append(dict(generating_family=result['generating_family'],
                    generating_alpha=result['generating_alpha'], replicate=result['replicate'],
                    block=block, regime=int(regime), length=int(length), final_block=block == len(lengths)-1))
    if schedule_rows:
        tables['block_schedules'] = pd.DataFrame(schedule_rows)
        tables['block_schedules'].to_csv(directory/'block_schedules.csv', index=False)
    summary = tables['decisions'].groupby(['objective', 'generating_family', 'generating_alpha'], as_index=False).agg(
        accuracy=('correct', 'mean'), unique_winner_fraction=('unique_winner', 'mean'),
        true_in_tie_fraction=('true_in_tie', 'mean'),
        median_margin=('nll_margin_best_wrong_minus_true', 'median'), n=('correct', 'size'))
    summary.to_csv(directory/'summary.csv', index=False)
    result = dict(**tables, summary=summary, settings=json.loads(payload), directory=str(directory))
    joblib.dump(result, directory/'family_recovery.joblib', compress=3)
    return result


def plot_family_recovery(result):
    """Confusion matrices plus parameter-specific accuracy and score margins."""
    import matplotlib.pyplot as plt
    decisions = result['decisions']
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout='constrained')
    for axis, objective in zip(axes[0], ('transitions', 'composite', 'synthetic_joint')):
        frame = decisions.loc[decisions.objective.eq(objective)]
        matrix = pd.crosstab(frame.generating_family, frame.winner, normalize='index').reindex(index=FAMILIES, columns=FAMILIES, fill_value=0)
        axis.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
        for i in range(3):
            for j in range(3):
                value = float(matrix.iloc[i, j])
                axis.text(j, i, f'{value:.0%}', ha='center', va='center', color='white' if value > .5 else 'black')
        axis.set(xticks=range(3), yticks=range(3), xticklabels=['No learning', 'RW', 'PH'],
                 yticklabels=['No learning', 'RW', 'PH'], xlabel='Selected family', ylabel='Generating family', title=objective)
    for name, color in zip(FAMILIES, ('grey', 'tab:blue', 'tab:orange')):
        group = result['summary'].query("objective == 'composite' and generating_family == @name")
        axes[1, 0].plot(group.generating_alpha, group.accuracy, '.-', label=name, color=color)
    axes[1, 0].set(xlabel='Generating alpha', ylabel='Recovery fraction', ylim=(-.03, 1.03), title='Composite accuracy by generating alpha')
    axes[1, 0].legend(fontsize=8)
    for i, objective in enumerate(('transitions', 'composite', 'synthetic_joint')):
        group = decisions.loc[decisions.objective.eq(objective)]
        for j, name in enumerate(FAMILIES):
            values = group.loc[group.generating_family.eq(name), 'nll_margin_best_wrong_minus_true']
            axes[1, 1].scatter(np.full(len(values), i)+(j-1)*.15, values, alpha=.65, s=16,
                               color=('grey', 'tab:blue', 'tab:orange')[j], label=name if i == 0 else None)
    axes[1, 1].axhline(0, color='black', lw=.8)
    axes[1, 1].set_yscale('symlog', linthresh=1e-7)
    axes[1, 1].set(xticks=range(3), xticklabels=['Transitions', 'Composite', 'Synthetic joint'],
                   ylabel='Best wrong minus true NLL (objective units; symlog)', title='Positive favors generating family')
    axes[1, 1].legend(fontsize=8)
    group = decisions.query("objective == 'composite'").groupby('generating_family').agg(
        unique=('unique_winner', 'mean'), contains_truth=('true_in_tie', 'mean')).reindex(FAMILIES)
    x = np.arange(3)
    axes[1, 2].bar(x-.18, group.unique, width=.36, label='Unique winner')
    axes[1, 2].bar(x+.18, group.contains_truth, width=.36, label='Truth in best/tied set')
    axes[1, 2].set(xticks=x, xticklabels=['No learning', 'RW', 'PH'], ylim=(0, 1.05),
                   title='Boundary ties are not identified families', ylabel='Fraction')
    axes[1, 2].legend(fontsize=8)
    return fig


def load_known_readout_recovery(path):
    """Portable load: output files may have moved between Windows and WSL."""
    import joblib
    path = vlrecover.resolve_host_path(path)
    if path.is_dir():
        path = path/'family_recovery.joblib'
    result = joblib.load(path)
    result['directory'] = str(path.parent)
    return result


def compare_reward_schedules(reference, alternative):
    """Paired recovery comparison; do not compare raw NLL on different data.

    All settings except the reward schedule must match. Each pair uses the
    same family, true alpha, seed/replicate, readout, CV and observation budget.
    Accuracy differences are descriptive with only five independent seeds.
    """
    schedule_keys = ('reward_block_length_range', 'reward_block_length_ranges',
                     'reward_block_range_probabilities', 'reward_block_regime_order',
                     'reward_block_regime_start')
    def stripped(settings):
        result = copy.deepcopy(settings)
        result.pop('runtime', None)
        env = result['design']['simulator_kwargs']['environment_kwargs']
        for key in schedule_keys:
            env.pop(key, None)
        return result
    if stripped(reference['settings']) != stripped(alternative['settings']):
        raise ValueError('Matched comparison permits only reward-schedule changes')
    keys = ['objective', 'generating_family', 'generating_alpha', 'replicate']
    paired = reference['decisions'].merge(alternative['decisions'], on=keys,
        suffixes=('_fixed', '_alternating'), how='outer', validate='one_to_one', indicator=True)
    if not paired['_merge'].eq('both').all():
        raise ValueError('Both schedules must contain identical recovery jobs')
    paired = paired.drop(columns='_merge')
    paired['accuracy_change'] = paired.correct_alternating.astype(int)-paired.correct_fixed.astype(int)
    paired['margin_change'] = (paired.nll_margin_best_wrong_minus_true_alternating
                               -paired.nll_margin_best_wrong_minus_true_fixed)
    paired['improved'] = paired.accuracy_change.gt(0)
    paired['worsened'] = paired.accuracy_change.lt(0)
    def summarize(groups):
        return paired.groupby(groups, as_index=False).agg(
            n=('correct_fixed', 'size'), fixed_correct=('correct_fixed', 'sum'),
            alternating_correct=('correct_alternating', 'sum'),
            fixed_accuracy=('correct_fixed', 'mean'), alternating_accuracy=('correct_alternating', 'mean'),
            accuracy_change=('accuracy_change', 'mean'), improved=('improved', 'sum'), worsened=('worsened', 'sum'),
            median_margin_change=('margin_change', 'median'))
    return dict(paired=paired, summary=summarize(['objective', 'generating_family']),
                by_alpha=summarize(['objective', 'generating_family', 'generating_alpha']),
                reference_directory=reference['directory'], alternative_directory=alternative['directory'],
                settings=dict(reference=reference['settings'], alternative=alternative['settings'],
                    interpretation='Alternating 30/60 mean lengths average 45, not frequency-matched to fixed60; '
                                   'cannot isolate volatility from reward-location change frequency.'))


def save_schedule_comparison(result, directory):
    import joblib
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('paired', 'summary', 'by_alpha'):
        result[name].to_csv(directory/f'schedule_comparison_{name}.csv', index=False)
    joblib.dump(result, directory/'schedule_comparison.joblib', compress=3)
    return directory


def plot_schedule_comparison(result):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    x = np.arange(3)
    colors = ('grey', 'tab:blue', 'tab:orange')
    labels = ['No learning', 'RW', 'PH']
    for column, objective in enumerate(('transitions', 'composite', 'synthetic_joint')):
        summary = result['summary'].loc[result['summary'].objective.eq(objective)].set_index('generating_family').reindex(FAMILIES)
        axes[0, column].bar(x-.18, summary.fixed_accuracy, width=.36, label='Fixed 60')
        axes[0, column].bar(x+.18, summary.alternating_accuracy, width=.36, label='Alternate 25-35 / 55-65')
        for i in range(3):
            for offset, number, color in ((-.18, summary.iloc[i].fixed_correct, 'black'),
                                           (.18, summary.iloc[i].alternating_correct, 'black')):
                height = number/summary.iloc[i]['n']
                axes[0, column].text(i+offset, height+.025, f"{int(number)}/{int(summary.iloc[i]['n'])}",
                                     ha='center', fontsize=8, color=color)
        axes[0, column].set(title=objective, xticks=x, xticklabels=labels, ylim=(0, 1.16), ylabel='Recovery fraction')
        paired = result['paired'].loc[result['paired'].objective.eq(objective)]
        for i, name in enumerate(FAMILIES):
            group = paired.loc[paired.generating_family.eq(name)]
            jitter = np.linspace(-.13, .13, len(group))
            axes[1, column].scatter(i+jitter, group.margin_change, s=18, alpha=.7, color=colors[i])
            axes[1, column].plot([i-.16, i+.16], [group.margin_change.median()]*2, color='black', lw=2)
        axes[1, column].set_yscale('symlog', linthresh=1e-7)
        axes[1, column].axhline(0, color='black', lw=.8)
        axes[1, column].set(xticks=x, xticklabels=labels, title='Paired separation change; positive favors alternating',
                            ylabel='Change in best-wrong minus true NLL (symlog)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc='outside lower center', ncols=2)
    fig.suptitle('Same 35 settings/seeds; only reward-block schedule changed')
    return fig
