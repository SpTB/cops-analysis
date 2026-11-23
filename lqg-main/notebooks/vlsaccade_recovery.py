"""Calibrated event-level observation tests on unchanged VL2 histories.

This is a staged synthetic model, not a closed-loop gaze/reward simulator:
p(states,rewards | learner) p(events | empirical timing)
prod p(landing | past landings, states, targets, learner field).
The independent empirical motor calibration is fixed/known in recovery. Event
times are bootstrapped from entire empirical trials, not detected from noisy
simulated gaze. Landings become subsequent starts but do not change rewards.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr

import vlfamily_recovery as family
import vlrecover
import vlendpoint as endpoints
import vlendpoint_likelihood as spatial
import vlsaccade


def planning_schedule(events, prepared, *, latency_sec, spread_ms=25.):
    """Exact Gaussian interval weights at arbitrary continuous event onsets.

    No support crosses a trial boundary or reaches onset; unsupported initial
    events are excluded identically for all learners. Multiple events within a
    30-Hz interval remain distinct observations and are never deduplicated.
    """
    dt, spread = float(prepared['dt']), float(spread_ms)/1000
    n_trials, samples = np.shape(prepared['states_2d'])
    n_steps = samples-1
    if not 0 < spread < latency_sec or dt <= 0:
        raise ValueError('Require positive spread < latency and positive dt')
    means, sds = np.asarray(prepared['sensory_mean']), np.asarray(prepared['sensory_sd'])
    states = np.asarray(prepared['states_2d'])
    accepted, indices, weights = [], [], []
    for row in events.to_dict('records'):
        trial, onset = int(row['trial']), float(row['onset_sec'])
        center = onset-float(latency_sec)
        lo, hi = center-spread, center+spread
        if not 0 <= trial < n_trials:
            raise ValueError('Schedule trial is outside the observed history')
        if lo < 0 or hi >= onset or hi > n_steps*dt:
            continue
        local = np.arange(max(0, int(np.floor(lo/dt))), min(n_steps, int(np.ceil(hi/dt))))
        if not len(local):
            continue
        w = ndtr((np.minimum((local+1)*dt, hi)-center)/(spread/2))
        w -= ndtr((np.maximum(local*dt, lo)-center)/(spread/2))
        w /= w.sum()
        source = local+trial*n_steps
        target = np.einsum('i,ijk->jk', w, means[source])
        row.update(current_state=int(states[trial, min(int(onset/dt), n_steps)]),
                   intended_state=int(states[trial, min(int(onset/dt), n_steps)]),
                   latency_ms=latency_sec*1000, planning_time_sec=center)
        for k, label in enumerate(('left', 'right')):
            row[f'target_{label}_x_deg'], row[f'target_{label}_y_deg'] = target[k]
            row[f'sensory_sd_{label}_deg'] = float(np.sqrt(w@(sds[source, k]**2)))
        row['pre_p_left'] = float(row['current_state'] == 0)
        row['pre_p_right'] = float(row['current_state'] == 1)
        row['pre_p_nontracking'] = float(row['current_state'] == 2)
        accepted.append(row)
        indices.append(source)
        weights.append(w)
    if not accepted:
        raise ValueError('No empirical event opportunities have causal planning support')
    table = pd.DataFrame(accepted).reset_index(drop=True)
    table['event_id'] = np.arange(len(table))
    table.attrs.update(events.attrs)
    table.attrs['n_excluded_initial_alignment'] = len(events)-len(table)
    selected = np.unique(np.concatenate(indices)).astype(np.int32)
    return table, selected, [np.searchsorted(selected, i) for i in indices], weights


def _trial_metadata(history):
    states, env = history['state_simulation'], history['environment']
    n_trials, samples = np.shape(states['states'])
    return pd.DataFrame(dict(session_id='simulation', trial=np.arange(n_trials),
        duration_sec=(samples-1)*float(states['parameters']['dt']),
        background_noise=np.asarray(env['background_noise_lvl']),
        target_visibility=np.asarray(env['target_visibility'])))


def expand_observation_domain(grid, fields, profile):
    """Retain off-texture saccades on the physical screen.

    Belief/value maps cover the square stimulus texture, not the entire wider
    screen. Zero spatial value is an explicit readout assumption outside that
    texture; linearly interpolate onto a uniform physical-screen grid at least
    as fine as the original grid, with zero outside its support. Never
    silently discard empirical off-texture landings or call texture the screen.
    """
    bounds = np.asarray(profile['bounds_deg'], float)
    if bounds.shape == (4,):
        bounds = bounds[[0, 2, 1, 3]].reshape(2, 2)
    if bounds.shape != (2, 2):
        raise ValueError('Calibration must provide a physical screen rectangle')
    axes = []
    for axis, (lo, hi) in zip((grid.x_deg, grid.y_deg), bounds):
        if lo > axis[0]+1e-8 or hi < axis[-1]-1e-8:
            raise ValueError('Physical screen must contain the complete belief texture')
        spacing = float(np.min(np.diff(axis)))
        axes.append(np.linspace(lo, hi, int(np.ceil((hi-lo)/spacing))+1))
    expanded = spatial.SpatialGrid(*axes)
    raw = np.asarray(fields).reshape(-1, *grid.shape)
    result = np.zeros((len(raw), *expanded.shape))
    from scipy.interpolate import RegularGridInterpolator
    # Batch over events to bound interpolation temporaries as well as replay
    # snapshots. Values are bilinear fields, not probability masses.
    for first in range(0, len(raw), 128):
        part = raw[first:first+128]
        interpolator = RegularGridInterpolator((grid.y_deg, grid.x_deg), part.transpose(1, 2, 0),
            bounds_error=False, fill_value=0.)
        interpolated = interpolator(expanded.points[:, ::-1])
        result[first:first+len(part)] = interpolated.T.reshape(len(part), *expanded.shape)
    return expanded, result


def _fields(maps, rows, weights, grid, events, profile):
    # Arrays are released per candidate/batch, not retained for every fit.
    raw = np.stack([w@maps[i] for i, w in zip(rows, weights)])
    sd = np.sqrt(.5*(events.sensory_sd_left_deg.to_numpy()**2
                      +events.sensory_sd_right_deg.to_numpy()**2))
    source_grid, order = endpoints.spatial_grid(grid)
    expanded, fields = expand_observation_domain(source_grid, raw[:, order], profile)
    # Sensory uncertainty averages over the PHYSICAL screen, not over a
    # silently renormalized texture-edge Gaussian.
    return endpoints.expected_reward_fields(expanded.points, fields.reshape(len(fields), -1), sensory_sd_deg=sd)


def recover_one(config, profile, *, generating_family, generating_alpha, replicate,
                eta=.5, alpha_grid=np.linspace(0, 1, 17), n_folds=3,
                latency_spread_ms=25., endpoint_rho=2., endpoint_value_scale=1.,
                composite_weight=1., count_control=120, bank_batch_size=8,
                snapshot_memory_mb=1024., event_observation_duration_sec=None,
                endpoint_quadrature_order=0, seed=90210):
    """One simulated history, calibrated sequential endpoints, shared CV code.

    The count control scores a nested, uniformly spread subset of the SAME
    generated endpoints; unscored past landings remain observed conditioning
    history. It does not regenerate a different behavioral trajectory.
    """
    started = time.perf_counter()
    grid = np.asarray(alpha_grid, float)
    if (generating_family not in family.FAMILIES or not 0 < eta <= 1
            or grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid))
            or grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0)):
        raise ValueError('Invalid family, eta or finite alpha grid increasing from 0 to 1')
    if generating_alpha not in grid or (generating_family == 'no_learning' and generating_alpha != 0):
        raise ValueError('The generating alpha must lie on the fitted grid; null alpha must be zero')
    if not np.isfinite(snapshot_memory_mb) or snapshot_memory_mb <= 0 or int(bank_batch_size) < 1:
        raise ValueError('Positive replay memory budget and batch size required')
    if not np.isfinite(endpoint_rho) or endpoint_rho < 0 or endpoint_value_scale <= 0:
        raise ValueError('Nonnegative pull and positive common value scale required')
    if (not np.isscalar(endpoint_quadrature_order) or not np.isfinite(endpoint_quadrature_order)
            or int(endpoint_quadrature_order) != endpoint_quadrature_order
            or not 0 <= endpoint_quadrature_order <= 16):
        raise ValueError('endpoint_quadrature_order must be 0 (legacy) or a cell order 1..16')
    sim_config = copy.deepcopy(config)
    sim_config.update(seed=seed, environment_seed=seed+1, reward_error_seed=seed+2)
    generator = 'pearce_hall' if generating_family == 'pearce_hall' else 'rescorla_wagner'
    pars = dict(alpha=float(generating_alpha))
    if generator == 'pearce_hall':
        pars['eta'] = eta
    history = vlrecover.simulate_family_sessions(generator, pars, sim_config, replicate=replicate)[0]
    simulation_seconds = time.perf_counter()-started
    prepared = vlrecover._prepare_associative_jax_session(history, sim_config)
    arrays = {key: vlrecover.jnp.asarray(value) for key, value in prepared.items()}
    event_seed = int(seed+5_000_000+int(replicate)*100_000)
    observed_trials = _trial_metadata(history)
    if event_observation_duration_sec is not None:
        horizon = float(event_observation_duration_sec)
        if not 0 < horizon <= observed_trials.duration_sec.min():
            raise ValueError('Event observation horizon must lie inside every simulated trial')
        observed_trials['duration_sec'] = horizon
    requested = vlsaccade.event_schedule(observed_trials, profile, seed=event_seed)
    events, selected, rows, weights = planning_schedule(requested, prepared,
        latency_sec=float(history['state_simulation']['parameters']['sensorimotor_latency_sec']),
        spread_ms=latency_spread_ms)
    specs = [('no_learning', 0., 0.)]+[(name, float(a), eta if name == 'pearce_hall' else 0.)
        for name in family.FAMILIES[1:] for a in grid if a > 0]
    truth = next(i for i, (name, a, _) in enumerate(specs)
                 if name == generating_family and a == generating_alpha)
    # Start with the generating candidate, then bounded-size shared scans.
    order = [truth]+[i for i in range(len(specs)) if i != truth]
    bytes_per_candidate = len(selected)*len(prepared['grid'])*np.dtype(np.asarray(prepared['initial_shape']).dtype).itemsize
    limit = int(snapshot_memory_mb*1024**2)//max(bytes_per_candidate, 1)
    if limit < 1:
        raise MemoryError(f'One exact replay needs {bytes_per_candidate/1024**2:.0f} MiB; increase snapshot_memory_mb')
    batch_size = min(int(bank_batch_size), limit)
    replay_start = time.perf_counter()
    bank, discrepancy, known = [], None, None
    observed = None
    for first in range(0, len(order), batch_size):
        batch = order[first:first+batch_size]
        vectors = vlrecover.jnp.stack([family._vector(specs[i][1], specs[i][2], arrays['initial_shape'].dtype) for i in batch])
        output = family._shared_bank_jit(vectors, arrays, vlrecover.jnp.asarray(selected),
            vlrecover.jnp.int32(0), int(prepared['latency_steps']))
        output[0].block_until_ready()
        losses, maps, evidence = map(np.asarray, output)
        if first == 0:
            saved = np.asarray(history['state_simulation']['value_difference_evidence_left_minus_right']).ravel()
            discrepancy = float(np.max(np.abs(evidence-saved)))
            if discrepancy > 1e-8:
                raise ValueError(f'Generator/replay discrepancy {discrepancy:g}; refusing mismatched recovery')
            spatial_grid, truth_fields = _fields(maps[0], rows, weights, prepared['grid'], events, profile)
            events, known = vlsaccade.sample_sequential_events(events, spatial_grid, truth_fields,
                profile, rho=endpoint_rho, value_scale=endpoint_value_scale, seed=event_seed+1)
            observed = events[['endpoint_x_deg', 'endpoint_y_deg']].to_numpy(float)
            del truth_fields
        for local, index in enumerate(batch):
            spatial_grid, fields = _fields(maps[local], rows, weights, prepared['grid'], events, profile)
            density = spatial.endpoint_logpdf_cell_quadrature if endpoint_quadrature_order else spatial.endpoint_logpdf
            numerical = dict(quadrature_order=int(endpoint_quadrature_order)) if endpoint_quadrature_order else {}
            logpdf = density(spatial_grid, fields, known['mean'], known['covariance'],
                observed, rho=endpoint_rho, value_scale=endpoint_value_scale, **numerical)
            name, a, e = specs[index]
            bank.append(dict(family=name, alpha=a, eta=e, transition_sum=losses[local].copy(), endpoint_nll=-logpdf))
        del output, losses, maps, fields
    # Stable finite-grid tie order: null first, alpha increasing in each family.
    bank.sort(key=lambda item: (family.FAMILIES.index(item['family']), item['alpha']))
    n_trials, samples = np.shape(history['state_simulation']['states'])
    n_steps, event_trials = samples-1, events.trial.to_numpy(int)
    scored = family.score_recovery_bank(bank, event_trials=event_trials, n_trials=n_trials,
        n_steps=n_steps, generating_family=generating_family, n_folds=n_folds,
        seed=seed+replicate, composite_weight=composite_weight)
    count_control = int(count_control)
    if count_control < 1:
        raise ValueError('count_control must be positive')
    subset = np.unique(np.linspace(0, len(events)-1, min(count_control, len(events))).round().astype(int))
    small_bank = [dict(item, endpoint_nll=item['endpoint_nll'][subset]) for item in bank]
    control = family.score_recovery_bank(small_bank, event_trials=event_trials[subset], n_trials=n_trials,
        n_steps=n_steps, generating_family=generating_family, n_folds=n_folds,
        seed=seed+replicate, composite_weight=composite_weight)
    # The same conditional exposure/path is scored; only endpoint evidence differs.
    for key in ('decisions', 'selections', 'scores'):
        scored[key]['observation_budget'] = 'empirical_count'
        control[key]['observation_budget'] = f'nested_{count_control}'
        scored[key] = pd.concat([scored[key], control[key]], ignore_index=True)
    return dict(**scored, events=events, trials=observed_trials,
        control_indices=subset, control_heldout_losses=control['heldout_losses'],
        event_trials=event_trials, n_steps=n_steps, n_trials=n_trials, n_endpoints=len(events),
        generating_family=generating_family, generating_alpha=generating_alpha, replicate=replicate,
        max_truth_replay_error=discrepancy, endpoint_rho=float(endpoint_rho),
        n_reward_events=int(np.asarray(history['environment']['reward_event_count']).sum()),
        snapshot_batch_size=batch_size, snapshot_bytes_per_candidate=bytes_per_candidate,
        timing=dict(simulation_seconds=simulation_seconds, replay_seconds=time.perf_counter()-replay_start,
                    total_seconds=time.perf_counter()-started))


def run_recovery(config, profile, *, output_root, generating_alphas=(.25, .5, 1.),
                 n_replicates=5, n_jobs=1, resume=True, **kwargs):
    """Checkpoint every independently generated dataset; resume exact settings."""
    import joblib
    settings = dict(schema='calibrated-sequential-saccade-recovery-v2', design=config,
        profile=profile, options=kwargs, generating_alphas=list(generating_alphas), n_replicates=n_replicates,
        conditional_model='states/reward history fixed; sequential landings observed; no landing-to-reward feedback',
        known_readout='empirically calibrated motor controls fixed; rho is an exposed simulation assumption',
        cv='same whole-trial folds and finite alpha grid as previous family-recovery pilot',
        runtime=dict(jax=vlrecover.jax.__version__, devices=[str(d) for d in vlrecover.jax.devices()]))
    def encode(value):
        return json.dumps(value, sort_keys=True, default=lambda x: x.to_dict('records') if isinstance(x, pd.DataFrame)
            else x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x))
    payload = encode(settings)
    identity = copy.deepcopy(settings)
    identity.pop('runtime', None)
    identity['profile'].pop('calibration_seconds', None)
    directory = Path(output_root)/hashlib.sha256(encode(identity).encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    tasks = family.recovery_tasks(generating_alphas, n_replicates).to_dict('records')
    print(f'Calibrated saccade recovery: 0/{len(tasks)}; checkpoints: {directory}', flush=True)
    def task(row):
        path = directory/f"{row['generating_family']}_alpha_{row['generating_alpha']:g}_rep_{row['replicate']:02d}.joblib"
        if resume and path.exists():
            return joblib.load(path), 'loaded'
        result = recover_one(config, profile, **row, **kwargs)
        joblib.dump(result, path, compress=3)
        return result, 'computed'
    if int(n_jobs) == 1:
        results = (task(row) for row in tasks)
    else:
        if any(d.platform != 'cpu' for d in vlrecover.jax.devices()):
            raise ValueError('Use n_jobs=1 for GPU device memory safety')
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=int(n_jobs), return_as='generator_unordered')(delayed(task)(row) for row in tasks)
    all_results = []
    for i, (part, action) in enumerate(results, 1):
        all_results.append(part)
        print(f"Calibrated saccade recovery: {i}/{len(tasks)} ({action}, {part['n_endpoints']} events, "
              f"{part['timing']['total_seconds']:.1f}s)", flush=True)
    result = dict(directory=str(directory), settings=json.loads(payload))
    for key in ('decisions', 'selections', 'scores'):
        pieces = []
        for part in all_results:
            table = part[key].copy()
            for name in ('generating_family', 'generating_alpha', 'replicate', 'n_endpoints', 'max_truth_replay_error'):
                table[name] = part[name]
            pieces.append(table)
        result[key] = pd.concat(pieces, ignore_index=True)
        result[key].to_csv(directory/f'{key}.csv', index=False)
    result['summary'] = result['decisions'].groupby(
        ['observation_budget', 'objective', 'generating_family', 'generating_alpha'], as_index=False).agg(
            accuracy=('correct', 'mean'), n=('correct', 'size'), correct=('correct', 'sum'),
            unique_winner_fraction=('unique_winner', 'mean'), median_margin=('nll_margin_best_wrong_minus_true', 'median'))
    result['summary'].to_csv(directory/'summary.csv', index=False)
    result['timings'] = pd.DataFrame([dict(generating_family=r['generating_family'], generating_alpha=r['generating_alpha'],
        replicate=r['replicate'], n_endpoints=r['n_endpoints'], **r['timing']) for r in all_results])
    result['timings'].to_csv(directory/'timings.csv', index=False)
    result['example_events'], result['example_trials'] = all_results[0]['events'], all_results[0]['trials']
    joblib.dump(result, directory/'saccade_recovery.joblib', compress=3)
    return result


def plot_recovery_comparison(result, legacy=None):
    """Recovery counts, not raw NLL comparisons across observation processes."""
    import matplotlib.pyplot as plt
    budgets = list(result['decisions'].observation_budget.unique())
    series = [('Calibrated: full count' if budget == 'empirical_count' else 'Calibrated: '+budget.replace('nested_', '')+' events',
               result['decisions'].loc[result['decisions'].observation_budget.eq(budget)]) for budget in budgets]
    if legacy is not None:
        series.insert(0, ('Old artificial 120', legacy['decisions']))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
    x, width = np.arange(3), .8/len(series)
    for axis, objective in zip(axes, ('transitions', 'composite', 'synthetic_joint')):
        for i, (label, table) in enumerate(series):
            group = table.loc[table.objective.eq(objective)].groupby('generating_family').correct.agg(['sum', 'size']).reindex(family.FAMILIES)
            offsets = x+(i-(len(series)-1)/2)*width
            heights = group['sum']/group['size']
            axis.bar(offsets, heights, width=width, label=label)
            for pos, height, row in zip(offsets, heights, group.itertuples()):
                axis.text(pos, height+.025, f'{int(row.sum)}/{int(row.size)}', ha='center', fontsize=8)
        axis.set(xticks=x, xticklabels=['No learning', 'RW', 'PH'], ylim=(0, 1.18),
                 ylabel='Correct family fraction', title=objective.replace('synthetic_joint', 'Count-weighted conditional joint'))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=len(series), fontsize=9)
    return fig


def refine_selected_checkpoint(checkpoint, config, profile, *, quadrature_order=3, **options):
    """High-accuracy held-out scoring of ALREADY training-selected parameters.

    Regenerates the identical experienced history (not new endpoints), replays
    only selected parameter pairs, and integrates each original bilinear cell
    with Gauss-Legendre nodes. No parameters are selected using held-out data.
    This verifies numerical robustness; it is not an exact-grid alpha refit.
    """
    started = time.perf_counter()
    name, alpha, rep = (checkpoint[k] for k in ('generating_family', 'generating_alpha', 'replicate'))
    seed, eta = int(options.get('seed', 90210)), float(options.get('eta', .5))
    sim = copy.deepcopy(config)
    sim.update(seed=seed, environment_seed=seed+1, reward_error_seed=seed+2)
    generator = 'pearce_hall' if name == 'pearce_hall' else 'rescorla_wagner'
    pars = dict(alpha=float(alpha))
    if generator == 'pearce_hall':
        pars['eta'] = eta
    history = vlrecover.simulate_family_sessions(generator, pars, sim, replicate=rep)[0]
    prepared = vlrecover._prepare_associative_jax_session(history, sim)
    arrays = {k: vlrecover.jnp.asarray(v) for k, v in prepared.items()}
    original_events = checkpoint['events']
    events, selected, rows, weights = planning_schedule(original_events, prepared,
        latency_sec=float(history['state_simulation']['parameters']['sensorimotor_latency_sec']),
        spread_ms=float(options.get('latency_spread_ms', 25.)))
    if len(events) != len(original_events):
        raise ValueError('Numerical verification must retain every original endpoint')
    for column in ('trial', 'onset_sec', 'endpoint_x_deg', 'endpoint_y_deg', 'target_left_x_deg', 'target_right_y_deg'):
        if not np.allclose(events[column], original_events[column], rtol=0, atol=1e-12):
            raise ValueError(f'Regenerated history/alignment differs in {column}')
    baseline = [vlsaccade.baseline_at_event(profile, r,
        np.array([r['start_x_deg'], r['start_y_deg']]),
        np.array([r['previous_movement_x_deg'], r['previous_movement_y_deg']]))
        for r in events.to_dict('records')]
    means, covariances = np.asarray([x[0] for x in baseline]), np.asarray([x[1] for x in baseline])
    def key(family_name, a):
        return ('no_learning', 0.) if a == 0 else (family_name, float(a))
    specs = {key(r.candidate_family, r.fitted_alpha) for r in checkpoint['selections'].itertuples()}
    truth_key = key(name, alpha)
    ordered = [truth_key]+sorted(specs-{truth_key})
    bytes_each = len(selected)*len(prepared['grid'])*8
    batch_size = min(int(options.get('bank_batch_size', 8)),
        max(1, int(float(options.get('snapshot_memory_mb', 1024))*1024**2)//max(1, bytes_each)))
    observed = events[['endpoint_x_deg', 'endpoint_y_deg']].to_numpy(float)
    endpoint_losses = {}
    for first in range(0, len(ordered), batch_size):
        batch = ordered[first:first+batch_size]
        vectors = vlrecover.jnp.stack([family._vector(a, eta if f == 'pearce_hall' else 0., arrays['initial_shape'].dtype)
                                      for f, a in batch])
        output = family._shared_bank_jit(vectors, arrays, vlrecover.jnp.asarray(selected),
            vlrecover.jnp.int32(0), int(prepared['latency_steps']))
        output[0].block_until_ready()
        maps = np.asarray(output[1])
        if first == 0:
            saved = np.asarray(history['state_simulation']['value_difference_evidence_left_minus_right']).ravel()
            if np.max(np.abs(np.asarray(output[2])-saved)) > 1e-8:
                raise ValueError('Regenerated learner differs from generating evidence')
        for i, spec in enumerate(batch):
            domain, fields = _fields(maps[i], rows, weights, prepared['grid'], events, profile)
            endpoint_losses[spec] = -spatial.endpoint_logpdf_cell_quadrature(domain, fields,
                means, covariances, observed, rho=float(options.get('endpoint_rho', 2.)),
                value_scale=float(options.get('endpoint_value_scale', 1.)), quadrature_order=quadrature_order)
        del output, maps, fields
    trials, n_trials, n_steps = events.trial.to_numpy(int), checkpoint['n_trials'], checkpoint['n_steps']
    shuffled = np.arange(n_trials)
    np.random.default_rng(seed+rep).shuffle(shuffled)
    folds = np.array_split(shuffled, int(options.get('n_folds', 3)))
    decisions, score_rows = [], []
    for budget in checkpoint['selections'].observation_budget.unique():
        subset = np.arange(len(events)) if budget == 'empirical_count' else checkpoint['control_indices']
        event_trials = trials[subset]
        old_losses = checkpoint['heldout_losses'] if budget == 'empirical_count' else checkpoint['control_heldout_losses']
        for objective in family.OBJECTIVES:
            scores = {}
            for f in family.FAMILIES:
                heldout = np.full(len(subset), np.nan)
                selected_fits = checkpoint['selections'].loc[
                    checkpoint['selections'].observation_budget.eq(budget)
                    &checkpoint['selections'].objective.eq(objective)
                    &checkpoint['selections'].candidate_family.eq(f)]
                for row in selected_fits.itertuples():
                    mask = np.isin(event_trials, folds[int(row.fold)-1])
                    heldout[mask] = endpoint_losses[key(f, row.fitted_alpha)][subset[mask]]
                if not np.all(np.isfinite(heldout)):
                    raise ValueError('Refined scores must cover every held-out event exactly once')
                components = family._score(old_losses[objective][f][0], n_steps, heldout,
                    event_trials, np.ones(n_trials, bool), float(options.get('composite_weight', 1.)))
                scores[f] = components[objective]
                score_rows.append(dict(observation_budget=budget, objective=objective, candidate_family=f, **components))
            winner, tied, unique = family._classify(scores)
            wrong = min(v for f, v in scores.items() if f != name)
            decisions.append(dict(observation_budget=budget, objective=objective, winner=winner,
                tied_families=tied, unique_winner=unique, correct=winner == name, true_in_tie=name in tied.split('|'),
                nll_margin_best_wrong_minus_true=wrong-scores[name]))
    return dict(decisions=pd.DataFrame(decisions), scores=pd.DataFrame(score_rows),
        generating_family=name, generating_alpha=alpha, replicate=rep,
        n_endpoints=len(events), quadrature_order=quadrature_order,
        training_selection='unchanged coarse-grid training-only alpha; refined held-out evaluation only',
        n_replayed_candidates=len(ordered), total_seconds=time.perf_counter()-started)


def refine_saved_recovery(directory, profile, *, quadrature_order=3, n_jobs=1, resume=True,
                          source_paths=None, save_aggregate=True):
    """Refine completed checkpoints only; also works before all jobs finish."""
    import joblib
    directory = Path(directory)
    settings = json.loads((directory/'settings.json').read_text(encoding='utf-8'))
    if settings['profile']['profile_id'] != profile['profile_id']:
        raise ValueError('Use the exact independent calibration from the original recovery')
    target = directory/f'cell_quadrature_order{int(quadrature_order)}'
    target.mkdir(parents=True, exist_ok=True)
    paths = sorted(directory.glob('*_rep_*.joblib')) if source_paths is None else sorted(map(Path, source_paths))
    if len(set(paths)) != len(paths) or any(p.resolve().parent != directory.resolve() for p in paths):
        raise ValueError('Verification source paths must uniquely identify checkpoints in this recovery directory')
    if not paths:
        raise ValueError('No completed recovery checkpoints are available')
    def task(path):
        saved = target/path.name
        if resume and saved.exists():
            return joblib.load(saved), 'loaded'
        part = refine_selected_checkpoint(joblib.load(path), settings['design'], profile,
            quadrature_order=quadrature_order, **settings['options'])
        joblib.dump(part, saved, compress=3)
        return part, 'computed'
    if int(n_jobs) == 1:
        results = (task(path) for path in paths)
    else:
        from joblib import Parallel, delayed, parallel_config
        if any(d.platform != 'cpu' for d in vlrecover.jax.devices()):
            raise ValueError('Use one GPU worker')
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=int(n_jobs), return_as='generator_unordered')(delayed(task)(p) for p in paths)
    parts = []
    for i, (part, action) in enumerate(results, 1):
        parts.append(part)
        print(f"High-accuracy held-out scores: {i}/{len(paths)} ({action}, {part['total_seconds']:.1f}s)", flush=True)
    if not save_aggregate:
        return dict(directory=str(target), n_completed=len(parts), parts=parts)
    result = dict(directory=str(target), settings=settings, quadrature_order=quadrature_order,
                  training_selection='unchanged; numerical verification is not alpha re-selection')
    for name in ('decisions', 'scores'):
        tables = []
        for part in parts:
            table = part[name].copy()
            for key in ('generating_family', 'generating_alpha', 'replicate', 'n_endpoints'):
                table[key] = part[key]
            tables.append(table)
        result[name] = pd.concat(tables, ignore_index=True)
        result[name].to_csv(target/f'{name}.csv', index=False)
    result['summary'] = result['decisions'].groupby(
        ['observation_budget', 'objective', 'generating_family', 'generating_alpha'], as_index=False).agg(
            accuracy=('correct', 'mean'), n=('correct', 'size'), correct=('correct', 'sum'),
            unique_winner_fraction=('unique_winner', 'mean'), median_margin=('nll_margin_best_wrong_minus_true', 'median'))
    result['timings'] = pd.DataFrame([{k: part[k] for k in ('generating_family', 'generating_alpha', 'replicate',
                                                         'n_replayed_candidates', 'total_seconds')} for part in parts])
    result['summary'].to_csv(target/'summary.csv', index=False)
    result['timings'].to_csv(target/'timings.csv', index=False)
    joblib.dump(result, target/'refined_recovery.joblib', compress=3)
    return result
