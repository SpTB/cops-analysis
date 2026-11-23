"""Fixed-eta PH profiles on the exact fixed histories used in 0.2.9.

This is a conditional, synthetic, single-example identifiability diagnostic.
Alpha is profiled on an exposed grid (not advertised as a continuous optimum).
Each eta/alpha refits training-only transition and endpoint nuisance parameters.
No regeneration of endpoints, deletion of stays, or per-candidate value scaling.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import vlendpoint as endpoints
import vlendpoint_data as endpoint_data
import vlendpoint_likelihood as readout
import vlendpoint_replay as replay
import vlrecover


DEFAULT_ETA_LEVELS = (0., .1, .25, .5, .75, 1.)
HAZARD_NAMES = ('log_acquisition_multiplier', 'log_loss_multiplier',
                'log_switch_multiplier', 'beta_acquisition', 'beta_loss', 'beta_switch')


def _profile_input_hash(context):
    """Fingerprint exact histories/endpoints, shared by profiles and diagnostics."""
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(
        context['events'], index=True).values.tobytes())
    for value in (context['reference'].event_fields,
                  context['reference'].transition_probabilities,
                  context['following'], context['base_rates'], context['dt']):
        fingerprint.update(np.ascontiguousarray(value).tobytes())
    for part in context['parts']:
        for key, value in sorted(part['prepared']['arrays'].items()):
            array = np.asarray(value)
            fingerprint.update(key.encode())
            fingerprint.update(str((array.shape, array.dtype)).encode())
            fingerprint.update(np.ascontiguousarray(array).tobytes())
    return fingerprint.hexdigest()


def _probabilities(theta, evidence, current, base_rates, dt, xp=np):
    """Same symmetric conditional state probabilities as recovery replay."""
    from scipy.special import expit
    sigmoid = expit if xp is np else vlrecover.jax.nn.sigmoid
    acquisition = base_rates[:, 0]*xp.exp(theta[0])
    loss = base_rates[:, 1]*xp.exp(theta[1])
    switching = base_rates[:, 2]*xp.exp(theta[2])
    left = sigmoid(theta[3]*evidence)
    advantage = xp.where(current == 0, -evidence, evidence)
    loss_rate = 2*loss*sigmoid(theta[4]*advantage)
    switch_rate = switching*xp.exp(xp.clip(theta[5]*advantage, -50., 50.))
    tracked_total = loss_rate+switch_rate
    total = xp.where(current == 2, acquisition, tracked_total)
    stay = xp.exp(-total*dt)
    tracked_event = -xp.expm1(-tracked_total*dt)
    denominator = xp.maximum(tracked_total, 1e-300)
    tracking = xp.stack((xp.where(current == 0, stay, tracked_event*switch_rate/denominator),
                         xp.where(current == 1, stay, tracked_event*switch_rate/denominator),
                         tracked_event*loss_rate/denominator), axis=1)
    nontracking = xp.stack(((-xp.expm1(-acquisition*dt))*left,
                            (-xp.expm1(-acquisition*dt))*(1-left), stay), axis=1)
    return xp.where((current == 2)[:, None], nontracking, tracking)


if vlrecover.jax is not None:
    def _snapshot_scan(alpha, eta, arrays, selected):
        scalars, maps = vlrecover._associative_evidence_one_session_jax(
            vlrecover.jnp.stack((alpha, eta, alpha*0)), arrays, 2,
            snapshot_indices=selected)
        evidence, _, mass, associability = scalars
        return evidence, maps*mass[selected, None], associability

    _snapshot_scan_compiled = vlrecover.jax.jit(_snapshot_scan)

    def _hazard_objective(theta, evidence, current, following, rates, dt):
        p = _probabilities(theta, evidence, current, rates, dt, vlrecover.jnp)
        selected = p[vlrecover.jnp.arange(len(following)), following]
        # A fixed scale improves optimizer stopping on small per-step losses;
        # it changes neither the optimum nor the reported NLL units.
        return -1000*vlrecover.jnp.mean(vlrecover.jnp.log(vlrecover.jnp.maximum(selected, 1e-300)))

    _hazard_value_grad = vlrecover.jax.jit(vlrecover.jax.value_and_grad(_hazard_objective))


def prepare_ph_profile_context(example, events, source_dir, *, case='poorly_recovered',
                               n_sessions=1, max_events=120, event_stride=12,
                               latency_spread_ms=25., coherence='vis_0p8_1',
                               condition_profile=None, tolerance=1e-9):
    """Reuse retained history or regenerate ONCE, then verify against old fit.

    A seed alone is not sufficient: states, truth transition predictions, and
    event fields must agree with the already analyzed example. A GPU/CPU
    difference that changes its history raises, rather than profiling a new
    dataset while keeping old endpoint observations. The old endpoints are
    NEVER sampled again. Source history recreation retains original precision.
    """
    truth = next(candidate for candidate in example['candidates']
                 if candidate.label == example.get('reference_label', 'truth'))
    if truth.metadata.get('family') != 'pearce_hall':
        raise ValueError('This first profiling adapter requires the PH example')
    if 'replay_contexts' in example:
        rebuilt = example
    else:
        rebuilt = replay.prepare_ph_endpoint_example(
            source_dir, case=case, n_sessions=n_sessions, max_events=max_events,
            event_stride=event_stride, latency_spread_ms=latency_spread_ms,
            coherence=coherence, condition_profile=condition_profile,
            candidates=[dict(label='truth', **truth.parameters)], retain_replay_contexts=True)
    regenerated = rebuilt['candidates'][0]
    for column in ('event_id', 'session_id', 'trial', 'onset_sec'):
        if not np.array_equal(events[column].to_numpy(), regenerated.events[column].to_numpy()):
            raise ValueError(f'Regenerated endpoint opportunities differ in {column}; do not mix histories')
    if (not np.array_equal(truth.following_state, regenerated.following_state)
            or not np.array_equal(truth.current_state, regenerated.current_state)):
        raise ValueError('Regenerated state history differs; rerun from an exact saved history')
    transition_difference = float(np.max(np.abs(truth.transition_probabilities-regenerated.transition_probabilities)))
    field_difference = float(np.max(np.abs(truth.event_fields-regenerated.event_fields)))
    if transition_difference > tolerance or field_difference > tolerance:
        raise ValueError('Regenerated predictions/maps differ from the analyzed fit; a seed is not an exact history')
    parts, rates, dt_parts, source_theta_parts = [], [], [], []
    for item in rebuilt['replay_contexts']:
        arrays = item['prepared']['arrays']
        shape = np.asarray(arrays['states_2d']).shape
        n_trials, n_steps = shape[0], shape[1]-1
        rates.append(np.column_stack([np.repeat(np.asarray(arrays[name]), n_steps)
                                       for name in ('acquisition_rate', 'loss_rate', 'switch_rate')]))
        dt_parts.append(np.full(n_trials*n_steps, float(arrays['dt'])))
        source_theta_parts.append(np.array([0., 0., 0., *[float(arrays[name])
                                                        for name in ('beta_acquisition', 'beta_loss', 'beta_switch')]]))
        parts.append(item)
    if not all(np.array_equal(source_theta_parts[0], item) for item in source_theta_parts[1:]):
        raise ValueError('Profile assumes one shared source value mapping across sessions')
    return dict(parts=parts, events=events.copy(), reference=truth,
                current=np.asarray(truth.current_state), following=np.asarray(truth.following_state),
                transition_groups=np.asarray(truth.transition_groups).astype(str),
                transition_session_groups=np.asarray(truth.metadata['transition_session_groups']).astype(str),
                base_rates=np.concatenate(rates), dt=np.concatenate(dt_parts),
                source_theta=source_theta_parts[0],
                verification=dict(max_transition_difference=transition_difference,
                                  max_field_difference=field_difference, tolerance=tolerance),
                source=dict(case=case, n_sessions=n_sessions, source_dir=str(source_dir)))


def replay_alpha_eta(context, alpha, eta):
    """One full-resolution replay; capture only exact event planning snapshots."""
    if vlrecover.jax is None:
        raise ImportError('PH profiling requires JAX, on CPU or GPU')
    evidence_parts, association_parts, fields = [], [], []
    for part in context['parts']:
        arrays = part['prepared']['arrays']
        result = _snapshot_scan_compiled(
            vlrecover.jnp.asarray(alpha, dtype=arrays['initial_shape'].dtype),
            vlrecover.jnp.asarray(eta, dtype=arrays['initial_shape'].dtype),
            arrays, vlrecover.jnp.asarray(part['snapshot_steps']))
        result[0].block_until_ready()
        evidence, raw_maps, associability = map(np.asarray, result)
        shape = np.asarray(arrays['states_2d']).shape
        n_trials, n_steps = shape[0], shape[1]-1
        source = np.maximum(np.arange(n_steps)-int(arrays['latency_steps']), 0)
        evidence_parts.append(evidence.reshape(n_trials, n_steps)[:, source].ravel())
        association_parts.append(associability)
        fields.append(np.stack([weights @ raw_maps[rows] for rows, weights in zip(
            part['event_snapshot_rows'], part['event_snapshot_weights'])]))
    grid, field_values = endpoints.expected_reward_fields(
        context['reference'].grid_deg, np.concatenate(fields), kind='spatial_value',
        sensory_sd_deg=context['reference'].metadata.get('endpoint_sensory_sd_deg', 0.))
    return dict(alpha=float(alpha), eta=float(eta), evidence=np.concatenate(evidence_parts),
                associability=np.concatenate(association_parts), grid=grid, fields=field_values)


def _fit_transition(context, item, train, *, refit=True, maxiter=80,
                    log_rate_bounds=(-3., 3.), beta_bounds=(0., 5.)):
    theta0 = context['source_theta'].copy()
    if not refit:
        return dict(theta=theta0, success=True, message='fixed source transition readout', n_iterations=0)
    from vlrecover import jax, jnp
    arguments = (jnp.asarray(item['evidence'][train]), jnp.asarray(context['current'][train]),
                 jnp.asarray(context['following'][train]), jnp.asarray(context['base_rates'][train]),
                 jnp.asarray(context['dt'][train]))
    bounds = [tuple(log_rate_bounds)]*3+[tuple(beta_bounds)]*3
    theta0 = np.clip(theta0, np.array(bounds)[:, 0], np.array(bounds)[:, 1])
    def objective(theta):
        loss, gradient = _hazard_value_grad(jnp.asarray(theta), *arguments)
        return float(loss), np.asarray(gradient, float)
    fitted = minimize(objective, theta0, jac=True, method='L-BFGS-B', bounds=bounds,
                      options=dict(maxiter=int(maxiter), ftol=1e-12, gtol=1e-7))
    return dict(theta=np.asarray(fitted.x), success=bool(fitted.success),
                message=str(fitted.message), n_iterations=int(fitted.nit),
                at_boundary=bool(np.any(np.isclose(fitted.x, np.array(bounds)[:, 0], atol=1e-5)
                                        |np.isclose(fitted.x, np.array(bounds)[:, 1], atol=1e-5))))


def profile_eta(context, *, eta_levels=DEFAULT_ETA_LEVELS, alpha_grid=np.linspace(0, 1, 9),
                reference_eta=.5, n_folds=3, seed=2026, cv_unit='trial',
                value_scale=1., rho_bounds=(0., 10.), fit_endpoint_scale=False,
                baseline_kwargs=None, refit_transition_readout=True, maxiter=80,
                composite_weight=1., n_bootstrap=500, meaningful_transition_rms=.001,
                meaningful_endpoint_deg=.1, bank_cache=None, reuse_bank=True):
    """Approximate eta profile: reselect alpha and nuisance parameters per fold.

    Objectives are transition NLL, endpoint NLL, and their exposed composite.
    Alpha is optimized over the provided grid only; endpoint rho/noise and the
    six transition nuisance coefficients use continuous bounded optimization.
    The neutral baseline is fitted once per fold on training events and shared
    across all eta/alpha candidates. Source SM3 condition effects remain fixed.

    Profiling changes neither the generating history nor the existing endpoint
    observations. A zero eta with initial associability one is the RW limit.
    Conditional predictions on the same histories are not free-running behavior.
    """
    started = time.perf_counter()
    if vlrecover.jax is None:
        raise ImportError('Eta profiling requires JAX in the selected notebook kernel')
    etas, alphas = np.asarray(eta_levels, float), np.asarray(alpha_grid, float)
    if (etas.ndim != 1 or alphas.ndim != 1 or not len(etas) or not len(alphas)
            or len(np.unique(etas)) != len(etas) or len(np.unique(alphas)) != len(alphas)
            or np.any((etas < 0)|(etas > 1)) or np.any((alphas < 0)|(alphas > 1))
            or not np.all(np.isfinite(np.r_[etas, alphas]))):
        raise ValueError('Unique finite eta and alpha levels in [0,1] are required')
    if not np.any(np.isclose(etas, reference_eta, atol=1e-12, rtol=0)):
        raise ValueError('reference_eta must be one of the tested fixed eta levels')
    if composite_weight < 0 or value_scale <= 0 or meaningful_transition_rms < 0 or meaningful_endpoint_deg < 0:
        raise ValueError('Invalid score weight, common scale, or practical threshold')
    events = context['events']
    observed = events[['endpoint_x_deg', 'endpoint_y_deg']].to_numpy(float)
    folds = endpoints.make_folds(events, n_folds=n_folds, seed=seed, cv_unit=cv_unit)
    groups = context['transition_groups'] if cv_unit == 'trial' else context['transition_session_groups']
    signature = dict(schema='ph-eta-profile-v1', input_hash=_profile_input_hash(context),
                     eta_levels=etas.tolist(), alpha_grid=alphas.tolist())
    signature_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache_file = None if bank_cache is None else Path(bank_cache)/f'eta_bank_{signature_hash[:12]}.joblib'
    bank = None
    if cache_file is not None and reuse_bank and cache_file.exists():
        import joblib
        saved = joblib.load(cache_file)
        if saved['signature'] == signature:
            bank = saved['bank']
            print('Loaded verified alpha/eta replay bank:', cache_file, flush=True)
    replay_start = time.perf_counter()
    if bank is None:
        bank = {}
        total = len(etas)*len(alphas)
        for eta in etas:
            for alpha in alphas:
                bank[(float(eta), float(alpha))] = replay_alpha_eta(context, alpha, eta)
                print(f'Eta-profile replays finished: {len(bank)}/{total}; eta={eta:g}, alpha={alpha:g}', flush=True)
        if cache_file is not None:
            import joblib
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(dict(signature=signature, bank=bank), cache_file, compress=3)
    replay_seconds = time.perf_counter()-replay_start
    rows, selected_rows, selected = [], [], {}
    baseline_models = []
    objectives = dict(transitions='train_transition_nll', endpoints='train_endpoint_nll', composite='train_composite')
    total_tasks = len(folds)*len(etas)
    task = 0
    for fold, (train, test, heldout_groups) in enumerate(folds, 1):
        trans_test = np.isin(groups, heldout_groups)
        trans_train = ~trans_test
        if not trans_test.any() or not trans_train.any():
            raise ValueError('Transition and endpoint CV groups do not align')
        baseline = endpoint_data.fit_endpoint_baseline(events, train, **(baseline_kwargs or {}))
        baseline_models.append(baseline)
        means, covariance = endpoint_data.predict_endpoint_baseline(events, baseline)
        for eta in etas:
            best = {}
            for alpha in alphas:
                item = bank[(float(eta), float(alpha))]
                hazard = _fit_transition(context, item, trans_train, refit=refit_transition_readout,
                                         maxiter=maxiter)
                p = _probabilities(hazard['theta'], item['evidence'], context['current'],
                                   context['base_rates'], context['dt'])
                transition_loss = endpoints._categorical_loss(p, context['following'])
                spatial = readout.fit_spatial_pull(item['grid'], item['fields'], means, covariance,
                                                   observed, train, rho_bounds=rho_bounds,
                                                   fit_scale=fit_endpoint_scale,
                                                   value_scale=value_scale, maxiter=maxiter)
                row = dict(fold=fold, eta=float(eta), alpha=float(alpha), rho=spatial['rho'],
                           endpoint_scale=spatial['endpoint_scale'],
                           train_transition_nll=float(transition_loss[trans_train].mean()),
                           heldout_transition_nll=float(transition_loss[trans_test].mean()),
                           train_endpoint_nll=spatial['training_nll'], heldout_endpoint_nll=spatial['heldout_nll'],
                           transition_converged=hazard['success'], transition_message=hazard['message'],
                           transition_iterations=hazard['n_iterations'],
                           transition_at_boundary=hazard.get('at_boundary', False),
                           endpoint_converged=spatial['optimizer_success'],
                           endpoint_message=spatial['optimizer_message'],
                           pull_identified=spatial['pull_identified'],
                           train_effective_alpha=float((alpha*item['associability'][trans_train]).mean()),
                           heldout_effective_alpha=float((alpha*item['associability'][trans_test]).mean()),
                           **dict(zip(HAZARD_NAMES, hazard['theta'])))
                row['train_composite'] = row['train_transition_nll']+composite_weight*row['train_endpoint_nll']
                row['heldout_composite'] = row['heldout_transition_nll']+composite_weight*row['heldout_endpoint_nll']
                rows.append(row)
                for name, score in objectives.items():
                    if name not in best or row[score] < best[name]['row'][score]:
                        best[name] = dict(row=row.copy(), transition_indices=np.flatnonzero(trans_test),
                                          transition_probability=p[trans_test].copy(),
                                          transition_nll=transition_loss[trans_test].copy(),
                                          event_indices=np.flatnonzero(test), endpoint_nll=-spatial['logpdf'][test].copy(),
                                          endpoint_mean=spatial['mean'][test].copy(),
                                          endpoint_covariance=spatial['covariance'][test].copy(),
                                          fields=item['fields'][test], baseline_mean=means[test],
                                          baseline_covariance=covariance[test], grid=item['grid'])
            for objective, value in best.items():
                row = dict(value['row'], objective=objective)
                row['alpha_at_grid_boundary'] = bool(np.isclose(row['alpha'], [alphas.min(), alphas.max()]).any())
                selected_rows.append(row)
                selected[(fold, float(eta), objective)] = value
            task += 1
            print(f'Eta-profile batches finished: {task}/{total_tasks}; candidate fits: '
                  f'{task*len(alphas)}/{total_tasks*len(alphas)}; fold {fold}/{len(folds)}, '
                  f'eta={eta:g}', flush=True)
    comparisons = []
    for objective in objectives:
        for eta in etas:
            trans_delta, trans_groups, endpoint_delta, event_groups = [], [], [], []
            trans_kl, trans_diff, endpoint_kl, endpoint_separation = [], [], [], []
            for fold in range(1, len(folds)+1):
                candidate = selected[(fold, float(eta), objective)]
                reference = selected[(fold, float(reference_eta), objective)]
                index, event_index = candidate['transition_indices'], candidate['event_indices']
                if not np.array_equal(index, reference['transition_indices']) or not np.array_equal(event_index, reference['event_indices']):
                    raise ValueError('Profile comparisons require identical held-out risk/event rows')
                trans_delta.append(candidate['transition_nll']-reference['transition_nll'])
                trans_groups.append(groups[index])
                endpoint_delta.append(candidate['endpoint_nll']-reference['endpoint_nll'])
                event_groups.append(endpoints._group_ids(events.iloc[event_index], cv_unit))
                p, q = candidate['transition_probability'], reference['transition_probability']
                trans_diff.append((p-q).ravel())
                trans_kl.append(endpoints._sym_kl(p, q))
                density = readout.compare_spatial_fields(
                    candidate['grid'], candidate['fields'], reference['fields'],
                    candidate['baseline_mean'], candidate['baseline_covariance'],
                    rho_a=candidate['row']['rho'], rho_b=reference['row']['rho'], value_scale=value_scale,
                    endpoint_scale_a=candidate['row']['endpoint_scale'],
                    endpoint_scale_b=reference['row']['endpoint_scale'])
                endpoint_kl.append(.5*(density['kl_a_to_b_nats']+density['kl_b_to_a_nats']))
                endpoint_separation.append(density['mean_endpoint_separation_deg'])
            td, ed = np.concatenate(trans_delta), np.concatenate(endpoint_delta)
            tci = endpoints.clustered_mean_interval(td, np.concatenate(trans_groups), n_bootstrap=n_bootstrap, seed=seed)
            eci = endpoints.clustered_mean_interval(ed, np.concatenate(event_groups), n_bootstrap=n_bootstrap, seed=seed)
            trms = float(np.sqrt(np.mean(np.concatenate(trans_diff)**2)))
            emean = float(np.mean(np.concatenate(endpoint_separation)))
            comparisons.append(dict(objective=objective, eta=float(eta), reference_eta=float(reference_eta),
                                    delta_transition_nll=float(td.mean()), transition_ci_low=tci[0], transition_ci_high=tci[1],
                                    delta_endpoint_nll=float(ed.mean()), endpoint_ci_low=eci[0], endpoint_ci_high=eci[1],
                                    transition_probability_rms=trms,
                                    transition_sym_kl=float(np.mean(np.concatenate(trans_kl))),
                                    endpoint_sym_kl=float(np.mean(np.concatenate(endpoint_kl))),
                                    endpoint_mean_separation_deg=emean,
                                    exceeds_transition_threshold=trms > meaningful_transition_rms,
                                    exceeds_endpoint_threshold=emean > meaningful_endpoint_deg,
                                    n_transition_rows=len(td), n_endpoint_events=len(ed)))
    config = dict(signature, reference_eta=float(reference_eta), n_folds=len(folds), seed=seed,
                  cv_unit=cv_unit, value_scale=value_scale, rho_bounds=list(rho_bounds),
                  fit_endpoint_scale=fit_endpoint_scale, baseline_kwargs=baseline_kwargs,
                  refit_transition_readout=refit_transition_readout,
                  transition_readout='three shared log-rate multipliers + three nonnegative value coefficients',
                  source_sm3_condition_effects='fixed', alpha_optimization='exposed finite grid; not a continuous optimum',
                  maxiter=maxiter, composite_weight=composite_weight, n_bootstrap=n_bootstrap,
                  meaningful_transition_rms=meaningful_transition_rms,
                  meaningful_endpoint_deg=meaningful_endpoint_deg,
                  verification=context.get('verification'), source=context.get('source'),
                  endpoint_observations='the same previously generated observations; never resampled')
    result = dict(grid_scores=pd.DataFrame(rows), selected_parameters=pd.DataFrame(selected_rows),
                comparisons=pd.DataFrame(comparisons), selected_predictions=selected,
                baseline_models=baseline_models, config=config,
                replay_bank_file=None if cache_file is None else str(cache_file),
                timing=dict(replay_bank_seconds=replay_seconds, total_seconds=time.perf_counter()-started))
    add_trial_count_diagnostics(result, context['current'], context['transition_groups'])
    return result


def add_trial_count_diagnostics(result, current_state, trial_groups, *, practical_count_change=.1):
    """Change in expected event counts on observed held-out trial risk histories.

    This complements tiny per-step probability RMS values. These counts are
    conditional sums, NOT free-running simulated bout/switch counts. No model
    is selected using this diagnostic. Existing profile results can be enriched
    without replaying or refitting any learner.
    """
    current, groups = np.asarray(current_state), np.asarray(trial_groups)
    rows = []
    selected = result['selected_predictions']
    config = result['config']
    for objective in ('transitions', 'endpoints', 'composite'):
        for eta in config['eta_levels']:
            differences, references, heldout_groups = [], [], []
            for fold in range(1, config['n_folds']+1):
                candidate = selected[(fold, float(eta), objective)]
                reference = selected[(fold, float(config['reference_eta']), objective)]
                indices = candidate['transition_indices']
                states = current[indices]
                def event_probability(p):
                    tracked = states != 2
                    switched = np.where(states == 0, p[:, 1], p[:, 0])*tracked
                    lost = p[:, 2]*tracked
                    acquired = (p[:, 0]+p[:, 1])*(~tracked)
                    return np.c_[switched, lost, acquired]
                reference_event = event_probability(reference['transition_probability'])
                differences.append(event_probability(candidate['transition_probability'])-reference_event)
                references.append(reference_event)
                heldout_groups.append(groups[indices])
            difference, reference_values = np.concatenate(differences), np.concatenate(references)
            event_groups = np.concatenate(heldout_groups)
            for column, name in enumerate(('switch', 'loss', 'acquisition')):
                table = pd.DataFrame(dict(group=event_groups, delta=difference[:, column],
                                           reference=reference_values[:, column])).groupby('group').sum()
                absolute = float(table.delta.abs().mean())
                mean_reference = float(table.reference.mean())
                rows.append(dict(objective=objective, eta=eta, event_type=name,
                                 mean_abs_count_change_per_trial=absolute,
                                 signed_count_change_per_trial=float(table.delta.mean()),
                                 reference_expected_count_per_trial=mean_reference,
                                 relative_absolute_change=absolute/mean_reference if mean_reference else np.nan,
                                 exceeds_count_threshold=absolute > practical_count_change,
                                 n_heldout_trials=len(table)))
    result['trial_event_changes'] = pd.DataFrame(rows)
    result['config']['practical_trial_event_count_change'] = float(practical_count_change)
    return result['trial_event_changes']


def save_eta_profile(result, output_root):
    import joblib
    payload = json.dumps(result['config'], sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory = Path(output_root)/f'eta_profile_{digest}'
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('grid_scores', 'selected_parameters', 'comparisons'):
        result[name].to_csv(directory/f'{name}.csv', index=False)
    if 'trial_event_changes' in result:
        result['trial_event_changes'].to_csv(directory/'trial_event_changes.csv', index=False)
    joblib.dump(result, directory/'eta_profile.joblib', compress=3)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    return directory


def plot_eta_profile(result, *, objective='transitions'):
    """Profiles, compensating parameters, and fixed-history prediction changes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    selected = result['selected_parameters'].query('objective == @objective')
    comparison = result['comparisons'].query('objective == @objective').sort_values('eta')
    if selected.empty:
        raise ValueError('Choose transitions, endpoints, or composite')
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    reference_eta = result['config']['reference_eta']
    for fold, group in selected.groupby('fold'):
        group = group.sort_values('eta')
        reference = group.loc[np.isclose(group.eta, reference_eta)].iloc[0]
        axes[0, 0].plot(group.eta, group['train_'+('endpoint_nll' if objective == 'endpoints'
                                                else 'transition_nll' if objective == 'transitions' else 'composite')]
                        -reference['train_'+('endpoint_nll' if objective == 'endpoints'
                                             else 'transition_nll' if objective == 'transitions' else 'composite')],
                        '.-', label=f'Fold {fold}')
        axes[0, 2].plot(group.eta, group.alpha, '.-', label=f'alpha, F{fold}')
        axes[0, 2].plot(group.eta, group.heldout_effective_alpha, ':', label=f'alpha*A, F{fold}')
        axes[1, 0].plot(group.eta, group.rho, '.-', label=f'Fold {fold}')
    axes[0, 0].set(title=f'Training profile: {objective}', xlabel='Fixed eta',
                    ylabel=f'NLL difference from eta={reference_eta:g}')
    if objective in ('transitions', 'endpoints'):
        prefix = 'transition' if objective == 'transitions' else 'endpoint'
        axes[0, 1].plot(comparison.eta, comparison[f'delta_{prefix}_nll'], '.-')
        axes[0, 1].fill_between(comparison.eta, comparison[f'{prefix}_ci_low'],
                                comparison[f'{prefix}_ci_high'], alpha=.15)
    else:
        axes[0, 1].plot(comparison.eta, comparison.delta_transition_nll
                        +result['config']['composite_weight']*comparison.delta_endpoint_nll, '.-')
    axes[0, 1].set(title='Paired held-out score changes (cluster bootstrap)', xlabel='Fixed eta',
                    ylabel='Delta NLL; negative favors this eta')
    axes[0, 2].set(title='Compensation: fitted alpha and effective rate', xlabel='Fixed eta', ylabel='Learning rate', ylim=(0, 1))
    axes[1, 0].set(title='Endpoint readout refitted at every eta', xlabel='Fixed eta', ylabel='Pull strength rho')
    axes[1, 1].plot(comparison.eta, comparison.transition_probability_rms, '.-', label='Probability RMS')
    axes[1, 1].axhline(result['config']['meaningful_transition_rms'], color='grey', ls='--', label='Practical threshold')
    axes[1, 1].set(title='Change in transition predictions', xlabel='Fixed eta', ylabel='Probability RMS vs reference eta')
    axes[1, 2].plot(comparison.eta, comparison.endpoint_mean_separation_deg, '.-')
    axes[1, 2].axhline(result['config']['meaningful_endpoint_deg'], color='grey', ls='--', label='Practical threshold')
    axes[1, 2].set(title='Change in mean endpoint predictions', xlabel='Fixed eta', ylabel='Mean separation (deg)')
    for axis in axes.ravel():
        axis.axvline(reference_eta, color='black', lw=.7, alpha=.4)
        axis.set_xticks(result['config']['eta_levels'])
        axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axes[0, 0].legend(fontsize=8)
    axes[0, 2].legend(fontsize=7, ncols=2)
    axes[1, 1].legend(fontsize=8)
    return fig


def plot_eta_score_changes(result, *, objective='transitions'):
    """Separate scoring units, for the same training-selected alpha/settings."""
    import matplotlib.pyplot as plt
    table = result['comparisons'].query('objective == @objective').sort_values('eta')
    if table.empty:
        raise ValueError('Choose transitions, endpoints, or composite')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for axis, prefix, unit in zip(axes, ('transition', 'endpoint'), ('transition step', 'endpoint event')):
        axis.plot(table.eta, table[f'delta_{prefix}_nll'], '.-')
        axis.fill_between(table.eta, table[f'{prefix}_ci_low'], table[f'{prefix}_ci_high'], alpha=.2)
        axis.axhline(0, color='black', lw=.8)
        axis.axvline(result['config']['reference_eta'], color='grey', lw=.8)
        axis.set(xlabel='Fixed eta', ylabel=f'Delta NLL (nats / {unit})',
                 title=f'{prefix.title()} scores; alpha selected by {objective}')
        axis.set_xticks(result['config']['eta_levels'])
    return fig


def plot_eta_trial_counts(result, *, objective='transitions'):
    import matplotlib.pyplot as plt
    table = result['trial_event_changes'].query('objective == @objective')
    fig, axis = plt.subplots(figsize=(7, 4), layout='constrained')
    for name, group in table.groupby('event_type', sort=False):
        group = group.sort_values('eta')
        axis.plot(group.eta, group.mean_abs_count_change_per_trial, '.-', label=name)
    axis.axhline(result['config']['practical_trial_event_count_change'], color='grey', ls='--',
                 label='Exposed practical threshold')
    axis.set(xlabel='Fixed eta', ylabel='Mean absolute expected-count change / trial',
              title='Conditional counts on the same held-out state histories')
    axis.set_xticks(result['config']['eta_levels'])
    axis.legend(fontsize=8)
    return fig


def find_eta_replay_bank(result, *cache_directories):
    """Find the exact cached bank, not a similarly named or latest dataset."""
    config = result['config']
    signature = {key: config[key] for key in
                 ('schema', 'input_hash', 'eta_levels', 'alpha_grid')}
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    candidates = [Path(directory)/f'eta_bank_{digest}.joblib'
                  for directory in cache_directories if directory is not None]
    if result.get('replay_bank_file'):
        candidates.insert(0, Path(result['replay_bank_file']))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'Exact eta replay bank eta_bank_{digest}.joblib not found. '
        'Pass its cache directory, or rerun the profile with bank_cache enabled.')


def _paired_composite_interval(td, tg, ed, eg, weight, n_bootstrap, seed):
    """Resample the SAME clusters for both channels; retain their mean units."""
    unique = np.union1d(tg, eg)
    if len(unique) < 2 or n_bootstrap < 2:
        return np.nan, np.nan
    def totals(values, groups):
        return (np.array([values[groups == group].sum() for group in unique]),
                np.array([(groups == group).sum() for group in unique]))
    ts, tn = totals(td, tg)
    es, en = totals(ed, eg)
    draws = np.random.default_rng(seed).integers(len(unique), size=(int(n_bootstrap), len(unique)))
    estimates = (ts[draws].sum(1)/tn[draws].sum(1)
                 +weight*es[draws].sum(1)/en[draws].sum(1))
    return tuple(np.quantile(estimates, [.025, .975]))


def compare_fixed_alpha_eta(context, result, saved_bank, *, alpha=.5,
                            readout_reference_eta=None, objective='composite',
                            n_bootstrap=500):
    """Isolate eta from alpha compensation, using ALREADY fitted candidates.

    Three controls: (1) fixed alpha and fixed training-calibrated readouts,
    (2) fixed alpha, per-eta refitted readouts, (3) original profiled alpha and
    readouts. The first two reuse the given alpha's saved grid fits and replay
    bank; this function runs NO learner replay, alpha search, or optimization.
    Baseline calibration and all nuisance fits use training observations only.

    Frozen readouts are calibrated at the specified reference eta and fixed
    alpha separately in each training fold. They are not generating/oracle
    readouts. Thus separation depends on the chosen common alpha/readout.
    All predictions are conditional on identical histories, not resimulations.
    """
    import joblib
    started = time.perf_counter()
    if isinstance(saved_bank, (str, Path)):
        saved_bank = joblib.load(saved_bank)
    config = result['config']
    signature = {key: config[key] for key in
                 ('schema', 'input_hash', 'eta_levels', 'alpha_grid')}
    if saved_bank['signature'] != signature or _profile_input_hash(context) != config['input_hash']:
        raise ValueError('Replay bank, profile and exact input histories must match')
    etas = np.asarray(config['eta_levels'], float)
    if not np.isfinite(alpha) or not np.any(np.isclose(alpha, config['alpha_grid'], rtol=0, atol=1e-12)):
        raise ValueError('Fixed alpha must already be in the saved profile alpha_grid')
    alpha = float(next(a for a in config['alpha_grid'] if np.isclose(a, alpha, rtol=0, atol=1e-12)))
    anchor = float(config['reference_eta'] if readout_reference_eta is None else readout_reference_eta)
    if not np.any(np.isclose(anchor, etas, rtol=0, atol=1e-12)):
        raise ValueError('readout_reference_eta must be a saved eta level')
    anchor = float(etas[np.isclose(anchor, etas, rtol=0, atol=1e-12)][0])
    if objective not in ('transitions', 'endpoints', 'composite'):
        raise ValueError('objective must be transitions, endpoints, or composite')
    events = context['events']
    observed = events[['endpoint_x_deg', 'endpoint_y_deg']].to_numpy(float)
    folds = endpoints.make_folds(events, n_folds=config['n_folds'], seed=config['seed'], cv_unit=config['cv_unit'])
    groups = (context['transition_groups'] if config['cv_unit'] == 'trial'
              else context['transition_session_groups'])
    modes = ('fixed_alpha_fixed_readout', 'fixed_alpha_refitted_readout',
             'profiled_alpha_refitted_readout')
    predictions, parameter_rows = {}, []
    bank, grid_scores = saved_bank['bank'], result['grid_scores']
    def fitted_row(fold, eta):
        rows = grid_scores.loc[(grid_scores.fold == fold)
                               & np.isclose(grid_scores.eta, eta, rtol=0, atol=1e-12)
                               & np.isclose(grid_scores.alpha, alpha, rtol=0, atol=1e-12)]
        if len(rows) != 1:
            raise ValueError('Expected exactly one saved fit per fold, eta and fixed alpha')
        return rows.iloc[0].to_dict()
    for fold, (_, test, heldout_groups) in enumerate(folds, 1):
        ti, ei = np.flatnonzero(np.isin(groups, heldout_groups)), np.flatnonzero(test)
        means, covariance = endpoint_data.predict_endpoint_baseline(events, result['baseline_models'][fold-1])
        anchor_row = fitted_row(fold, anchor)
        for eta in etas:
            item = bank[(float(eta), alpha)]
            for mode in modes:
                if mode == 'profiled_alpha_refitted_readout':
                    selected = result['selected_predictions'][(fold, float(eta), objective)]
                    if (not np.array_equal(selected['transition_indices'], ti)
                            or not np.array_equal(selected['event_indices'], ei)):
                        raise ValueError('Saved and reconstructed CV folds differ')
                    predictions[(fold, float(eta), mode)] = selected
                    row = dict(selected['row'])
                else:
                    row = dict(anchor_row if mode == 'fixed_alpha_fixed_readout'
                               else fitted_row(fold, eta))
                    theta = np.array([row[name] for name in HAZARD_NAMES])
                    p = _probabilities(theta, item['evidence'][ti], context['current'][ti],
                                       context['base_rates'][ti], context['dt'][ti])
                    spatial = readout.endpoint_predictions(
                        item['grid'], item['fields'][ei], means[ei], covariance[ei], observed[ei],
                        rho=row['rho'], endpoint_scale=row['endpoint_scale'], value_scale=config['value_scale'])
                    predictions[(fold, float(eta), mode)] = dict(
                        row=row, transition_indices=ti, event_indices=ei,
                        transition_probability=p,
                        transition_nll=endpoints._categorical_loss(p, context['following'][ti]),
                        endpoint_nll=-spatial['logpdf'], endpoint_mean=spatial['mean'],
                        fields=item['fields'][ei], grid=item['grid'],
                        baseline_mean=means[ei], baseline_covariance=covariance[ei])
                parameter_rows.append(dict(row, mode=mode, eta=float(eta), fold=fold))
    comparisons = []
    pairs = [(float(eta), anchor, 'vs_reference') for eta in etas]
    if 0. in etas and 1. in etas:
        pairs.append((0., 1., 'eta_0_vs_1'))
    for mode in modes:
        for eta, reference_eta, contrast in pairs:
            td, tg, ed, eg, probability_changes, kls, separations, count_rows, field_changes = ([] for _ in range(9))
            for fold in range(1, len(folds)+1):
                a, b = (predictions[(fold, value, mode)] for value in (eta, reference_eta))
                ti, ei = a['transition_indices'], a['event_indices']
                td.append(a['transition_nll']-b['transition_nll'])
                tg.append(groups[ti])
                ed.append(a['endpoint_nll']-b['endpoint_nll'])
                eg.append(endpoints._group_ids(events.iloc[ei], config['cv_unit']))
                probability_changes.append((a['transition_probability']-b['transition_probability']).ravel())
                density = readout.compare_spatial_fields(
                    a['grid'], a['fields'], b['fields'], a['baseline_mean'], a['baseline_covariance'],
                    rho_a=a['row']['rho'], rho_b=b['row']['rho'], value_scale=config['value_scale'],
                    endpoint_scale_a=a['row']['endpoint_scale'], endpoint_scale_b=b['row']['endpoint_scale'])
                kls.append(.5*(density['kl_a_to_b_nats']+density['kl_b_to_a_nats']))
                separations.append(density['mean_endpoint_separation_deg'])
                field_difference = (a['fields']-b['fields']).reshape(len(ei), -1)
                field_changes.append(np.average(field_difference**2, axis=1, weights=a['grid'].weights))
                current = context['current'][ti]
                difference = a['transition_probability']-b['transition_probability']
                count_rows.append(pd.DataFrame(dict(
                    trial=context['transition_groups'][ti],
                    switch=np.where(current == 0, difference[:, 1], difference[:, 0])*(current != 2),
                    loss=difference[:, 2]*(current != 2),
                    acquisition=(difference[:, 0]+difference[:, 1])*(current == 2))))
            td, tg, ed, eg = map(np.concatenate, (td, tg, ed, eg))
            tci = endpoints.clustered_mean_interval(td, tg, n_bootstrap=n_bootstrap, seed=config['seed'])
            eci = endpoints.clustered_mean_interval(ed, eg, n_bootstrap=n_bootstrap, seed=config['seed'])
            cci = _paired_composite_interval(td, tg, ed, eg, config['composite_weight'], n_bootstrap, config['seed'])
            counts = pd.concat(count_rows).groupby('trial')[['switch', 'loss', 'acquisition']].sum()
            comparisons.append(dict(mode=mode, contrast=contrast, eta=eta, reference_eta=reference_eta,
                transition_probability_rms=float(np.sqrt(np.mean(np.concatenate(probability_changes)**2))),
                endpoint_mean_separation_deg=float(np.mean(np.concatenate(separations))),
                endpoint_sym_kl=float(np.mean(np.concatenate(kls))),
                event_field_rms=float(np.sqrt(np.mean(np.concatenate(field_changes)))),
                delta_transition_nll=float(td.mean()), transition_ci_low=tci[0], transition_ci_high=tci[1],
                delta_endpoint_nll=float(ed.mean()), endpoint_ci_low=eci[0], endpoint_ci_high=eci[1],
                delta_composite=float(td.mean()+config['composite_weight']*ed.mean()),
                composite_ci_low=cci[0], composite_ci_high=cci[1],
                mean_abs_switch_count_change_per_trial=float(counts.switch.abs().mean()),
                mean_abs_loss_count_change_per_trial=float(counts.loss.abs().mean()),
                mean_abs_acquisition_count_change_per_trial=float(counts.acquisition.abs().mean())))
    return dict(comparisons=pd.DataFrame(comparisons), parameters=pd.DataFrame(parameter_rows),
                config=dict(schema='ph-fixed-alpha-diagnostic-v1', input_hash=config['input_hash'],
                            alpha=alpha, readout_reference_eta=anchor, objective=objective,
                            eta_levels=etas.tolist(), composite_weight=config['composite_weight'],
                            n_bootstrap=n_bootstrap, seed=config['seed'], n_folds=len(folds),
                            value_scale=config['value_scale'], n_new_fits=0, n_new_replays=0,
                            uncertainty='paired cluster bootstrap, common draws across channels',
                            frozen_readout='training calibrated at fixed alpha and reference eta, within fold'),
                elapsed_seconds=time.perf_counter()-started)


def plot_fixed_alpha_eta(result):
    """Separate alpha compensation, readout compensation, and raw sensitivity."""
    import matplotlib.pyplot as plt
    table = result['comparisons'].query("contrast == 'vs_reference'")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    labels = dict(fixed_alpha_fixed_readout='Fixed alpha + fixed readout',
                  fixed_alpha_refitted_readout='Fixed alpha + refitted readout',
                  profiled_alpha_refitted_readout='Profiled alpha + refitted readout')
    panels = [('transition_probability_rms', 'Transition probability RMS'),
              ('endpoint_mean_separation_deg', 'Mean endpoint separation (deg)'),
              ('mean_abs_switch_count_change_per_trial', 'Absolute expected switch-count change / trial'),
              ('delta_transition_nll', 'Delta transition NLL (nats / step)'),
              ('delta_endpoint_nll', 'Delta endpoint NLL (nats / endpoint)'),
              ('delta_composite', 'Delta composite score (weight as specified)')]
    for mode, group in table.groupby('mode', sort=False):
        group = group.sort_values('eta')
        for axis, (column, ylabel) in zip(axes.ravel(), panels):
            axis.plot(group.eta, group[column], '.-', label=labels[mode])
            axis.set(xlabel='Fixed eta', ylabel=ylabel)
    for axis in axes.ravel():
        axis.axvline(result['config']['readout_reference_eta'], color='grey', lw=.8)
        axis.axhline(0, color='black', lw=.5)
        axis.set_xticks(result['config']['eta_levels'])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Eta sensitivity with alpha={result['config']['alpha']:g} fixed; same held-out histories")
    return fig


def save_fixed_alpha_eta(result, output_root):
    import joblib
    payload = json.dumps(result['config'], sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    directory = Path(output_root)/f'fixed_alpha_eta_{digest}'
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, directory/'fixed_alpha_eta.joblib', compress=3)
    for key in ('comparisons', 'parameters'):
        result[key].to_csv(directory/f'{key}.csv', index=False)
    (directory/'settings.json').write_text(payload, encoding='utf-8')
    return directory
