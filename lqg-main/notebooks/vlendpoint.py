"""Cross-validated spatial-belief readouts on fixed endpoint observations.

This module deliberately does not turn gaze-derived SM3 labels and gaze
endpoints into independent observations. ``composite_weight`` enables an
explicit composite diagnostic; a latent-state joint gaze model is not fitted.
Learning parameters are selected over supplied candidates, inside each fold.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import vlendpoint_data as endpoint_data
import vlendpoint_likelihood as readout


def spatial_grid(grid_deg):
    """Return a rectangular quadrature grid and permutation of flat fields."""
    points = np.asarray(grid_deg, float)
    x, y = np.unique(points[:, 0]), np.unique(points[:, 1])
    if len(x)*len(y) != len(points):
        raise ValueError('Endpoint quadrature requires a complete rectangular grid')
    order = np.lexsort((points[:, 0], points[:, 1]))
    xx, yy = np.meshgrid(x, y)
    if not np.allclose(points[order], np.c_[xx.ravel(), yy.ravel()]):
        raise ValueError('Duplicate or missing spatial grid cells')
    return readout.SpatialGrid(x, y), order


def expected_reward_fields(grid_deg, fields, *, kind='spatial_value',
                           reward_sigma_deg=None, sensory_sd_deg=0.):
    """Common spatial feature, with explicit representation semantics.

    ``center_probability_mass`` is integrated over ONE physical Gaussian
    reward field. ``spatial_value``/``reward_rate`` already describe space and
    never receive that extra reward convolution. Sensory averaging uses a
    normalized, screen-truncated Gaussian. No candidate normalization occurs.
    The result is a readout feature, not necessarily a calibrated reward rate.
    """
    grid, order = spatial_grid(grid_deg)
    raw = np.asarray(fields, float)
    if raw.ndim != 2 or raw.shape[1] != len(order) or not np.all(np.isfinite(raw)):
        raise ValueError('fields must be finite event x grid arrays')
    if np.any(raw < 0):
        raise ValueError('Spatial reward/value fields cannot be negative')
    raw = raw[:, order].reshape(len(raw), len(grid.y_deg), len(grid.x_deg))
    if kind == 'center_probability_mass':
        if reward_sigma_deg is None or not np.isfinite(reward_sigma_deg) or reward_sigma_deg <= 0:
            raise ValueError('Center beliefs require the physical reward-field width')
        if not np.allclose(raw.sum((1, 2)), 1., atol=1e-6):
            raise ValueError('Center beliefs must be probability masses, not densities')
        # Separable direct convolution preserves the peak-one physical mapping
        # even at screen edges; no per-location reward-kernel renormalization.
        x, y = np.asarray(grid.x_deg), np.asarray(grid.y_deg)
        kx = np.exp(-.5*((x[:, None]-x[None, :])/reward_sigma_deg)**2)
        ky = np.exp(-.5*((y[:, None]-y[None, :])/reward_sigma_deg)**2)
        raw = np.einsum('ai,eij,bj->eab', ky, raw, kx, optimize=True)
    elif kind not in ('spatial_value', 'reward_rate'):
        raise ValueError('Declare spatial_value, reward_rate, or center_probability_mass')
    sd = np.broadcast_to(np.asarray(sensory_sd_deg, float), (len(raw),))
    if not np.all(np.isfinite(sd)) or np.any(sd < 0):
        raise ValueError('Sensory SD must be finite, nonnegative, and candidate independent')
    dx, dy = np.diff(grid.x_deg), np.diff(grid.y_deg)
    if not np.allclose(dx, dx[0]) or not np.allclose(dy, dy[0]):
        if np.any(sd):
            raise ValueError('Sensory averaging currently requires uniformly spaced axes')
    for index, width in enumerate(sd):
        if width:
            sigma = (width/dy[0], width/dx[0])
            area = grid.weights.reshape(grid.shape)
            normalizer = gaussian_filter(area, sigma, mode='constant')
            raw[index] = gaussian_filter(raw[index]*area, sigma, mode='constant')/normalizer
    return grid, raw


def _categorical_loss(probabilities, outcome):
    p = np.asarray(probabilities, float)
    outcome = np.asarray(outcome)
    if p.ndim != 2 or not np.all(np.isfinite(p)) or np.any(p < 0) or not np.allclose(p.sum(1), 1.):
        raise ValueError('Transition probabilities must be finite normalized rows')
    if outcome.ndim == 1:
        if np.any((outcome < 0) | (outcome >= p.shape[1])):
            raise ValueError('Invalid transition outcome category')
        return -np.log(np.maximum(p[np.arange(len(p)), outcome.astype(int)], 1e-300))
    if outcome.shape != p.shape or np.any(outcome < 0) or not np.allclose(outcome.sum(1), 1.):
        raise ValueError('Soft transition targets must be normalized rows')
    return -np.sum(outcome*np.log(np.maximum(p, 1e-300)), axis=1)


def _sym_kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return .5*np.sum((p-q)*(np.log(np.maximum(p, 1e-300))
                           -np.log(np.maximum(q, 1e-300))), axis=1)


def _group_ids(events, cv_unit):
    if cv_unit == 'session':
        groups = events.session_id.astype(str).to_numpy()
    elif cv_unit == 'trial':
        groups = (events.session_id.astype(str)+'/'+events.trial.astype(str)).to_numpy()
    else:
        raise ValueError('cv_unit must be session or trial')
    return groups


def make_folds(events, n_folds=5, seed=2026, cv_unit='trial'):
    """Whole-trial/session folds; never split saccades from one trial."""
    groups = _group_ids(events, cv_unit)
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError('At least two independent CV groups are required')
    if int(n_folds) < 2:
        raise ValueError('n_folds must be at least two')
    np.random.default_rng(seed).shuffle(unique)
    return [(~np.isin(groups, test), np.isin(groups, test), test)
            for test in np.array_split(unique, min(int(n_folds), len(unique)))]


def make_controlled_endpoint_observations(example, *, generating_label='truth',
                                         rho=2., residual_sd_deg=1.5,
                                         value_scale=1., seed=2026):
    """Generate continuous endpoints, NEVER saccades from simulator gaze noise.

    Conditions, targets, states and reward histories are the source simulation;
    event times and start positions are exogenous. The endpoint mapping is an
    explicit new assumption, not a fitted property of the real animal. Identical
    seeds permit a zero-pull negative control. Known latent states are used for
    this synthetic baseline only; empirical analysis uses pre-event filtered
    probabilities or state-independent target controls.
    """
    candidates = example['candidates']
    reference = next(c for c in candidates if c.label == generating_label)
    events = example['events'].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    grid, fields = expected_reward_fields(
        reference.grid_deg, reference.event_fields,
        kind=reference.metadata.get('field_kind', 'spatial_value'),
        reward_sigma_deg=reference.metadata.get('reward_sigma_deg'),
        sensory_sd_deg=reference.metadata.get('endpoint_sensory_sd_deg', 0.))
    n = len(events)
    if 'session_id' not in events:
        events['session_id'] = events.get('session', pd.Series(np.zeros(n, int))).map(lambda x: f'ph_s{int(x):03d}')
    targets = np.stack([events[[f'target_{target}_x_deg', f'target_{target}_y_deg']].to_numpy(float)
                        for target in ('left', 'right')], axis=1)
    starts = .4*targets.mean(1)+rng.normal(0, 1.2, (n, 2))
    states = events.current_state.to_numpy(int)
    left = (targets[:, 0]-starts)*(states == 0)[:, None]
    right = (targets[:, 1]-starts)*(states == 1)[:, None]
    midpoint = .5*(targets[:, 0]+targets[:, 1])-starts
    # During N the neutral baseline permits target attraction without labeling
    # the movement by its eventual landing position.
    left += .25*midpoint*(states == 2)[:, None]
    right += .25*midpoint*(states == 2)[:, None]
    center = np.array([(grid.x_deg[0]+grid.x_deg[-1])/2,
                       (grid.y_deg[0]+grid.y_deg[-1])/2])
    previous = rng.normal(0, .3, (n, 2))
    for name, vector in dict(target_left=left, target_right=right,
                             screen_center=center-starts, previous_movement=previous).items():
        events[f'f_{name}_x'], events[f'f_{name}_y'] = vector.T
    means = starts+.70*left+.70*right+.08*(center-starts)+.12*previous
    covariance = np.broadcast_to(np.eye(2)*float(residual_sd_deg)**2, (n, 2, 2)).copy()
    sampled = readout.sample_endpoints(grid, fields, means, covariance,
                                       rho=rho, value_scale=value_scale, seed=seed+1)
    events[['start_x_deg', 'start_y_deg']] = starts
    events[['endpoint_x_deg', 'endpoint_y_deg']] = sampled['endpoints']
    events[['displacement_x_deg', 'displacement_y_deg']] = sampled['endpoints']-starts
    events['source'] = 'controlled-synthetic-endpoint-not-biological-saccade'
    events.attrs.update(source='controlled-synthetic-endpoints', generating_label=generating_label,
                        generating_rho=rho, generating_residual_sd_deg=residual_sd_deg,
                        source_seed=seed, baseline_uses='known simulation origin state',
                        event_selection='exogenous fixed opportunities, independent of endpoints')
    for candidate in candidates:
        candidate.events = events.copy()
    return events, dict(mean=means, covariance=covariance, sampler=sampled['sampler'],
                        max_proposals=int(np.max(sampled['proposal_counts'])))


def structural_counterexample(*, n_trials=18, events_per_trial=10, rho=3., seed=2026):
    """Two maps identical at BOTH targets, different away from those targets.

    This proves a possible information gain under the proposed readout, not
    that existing PH recovery maps actually have the required differences.
    """
    from vlendpoint_replay import from_exact_fields
    axis = np.linspace(-7, 7, 61)
    xx, yy = np.meshgrid(axis, axis)
    points = np.c_[xx.ravel(), yy.ravel()]
    a = np.exp(-.5*(xx**2+(yy-2.)**2)/.8**2).ravel()
    b = np.exp(-.5*(xx**2+(yy+2.)**2)/.8**2).ravel()
    n = int(n_trials)*int(events_per_trial)
    events = pd.DataFrame(dict(event_id=np.arange(n), session_id='structural',
                               trial=np.repeat(np.arange(n_trials), events_per_trial),
                               onset_sec=np.tile(np.arange(events_per_trial), n_trials)+.5,
                               current_state=np.tile([0, 1], (n+1)//2)[:n],
                               target_left_x_deg=-2., target_left_y_deg=0.,
                               target_right_x_deg=2., target_right_y_deg=0.))
    probabilities = np.tile([.96, .02, .02], (n, 1))
    groups = ('structural/'+events.trial.astype(str)).to_numpy()
    candidates = [from_exact_fields(
        label=label, parameters={}, grid_deg=points,
        event_fields=np.broadcast_to(field, (n, len(field))).copy(), events=events,
        transition_probabilities=probabilities, current_state=np.zeros(n, int),
        following_state=np.zeros(n, int), transition_groups=groups,
        metadata={'field_kind': 'spatial_value', 'synthetic': True})
        for label, field in [('map_A', a), ('map_B', b)]]
    # Symmetric target geometry gives EXACT equal A/B target values, including
    # any isotropic sensory average. Use neutral target-control gain zero so
    # the spatial effect cannot be selected by an endpoint-derived target label.
    rng = np.random.default_rng(seed)
    starts = rng.normal(0, .4, (n, 2))
    for name, vec in dict(target_left=np.c_[np.full(n, -2.), np.zeros(n)]-starts,
                          target_right=np.c_[np.full(n, 2.), np.zeros(n)]-starts,
                          screen_center=-starts, previous_movement=rng.normal(0, .1, (n, 2))).items():
        events[f'f_{name}_x'], events[f'f_{name}_y'] = vec.T
    events[['start_x_deg', 'start_y_deg']] = starts
    means = np.zeros((n, 2))
    cov = np.broadcast_to(np.eye(2)*1.8**2, (n, 2, 2)).copy()
    grid, fa = expected_reward_fields(points, candidates[0].event_fields)
    endpoints = readout.sample_endpoints(grid, fa, means, cov, rho=rho, seed=seed+1)['endpoints']
    events[['endpoint_x_deg', 'endpoint_y_deg']] = endpoints
    events[['displacement_x_deg', 'displacement_y_deg']] = endpoints-starts
    events.attrs.update(source='structural-synthetic-counterexample', generating_label='map_A', generating_rho=rho)
    for candidate in candidates:
        candidate.events = events.copy()
    return dict(events=events, candidates=candidates, reference_label='map_A',
                metadata=dict(kind='structural counterexample, not empirical evidence', seed=seed))


def cross_validate_endpoints(events, candidates, *, n_folds=5, seed=2026,
                             cv_unit='trial', value_scale=1., rho_bounds=(0., 10.),
                             fit_endpoint_scale=False, composite_weight=0.,
                             transition_match_kl=1e-5, max_matched_pairs=10,
                             baseline_kwargs=None, maxiter=80, n_bootstrap=500,
                             transition_refitter=None, common_pull_rho=1.):
    """Profile the SAME endpoint observation model for every learner candidate.

    Required candidate attributes: label, parameters, grid_deg,event_fields,
    events,transition_probabilities,following_state,transition_groups,metadata.
    Transition groups must use the same session or session/trial keys as event
    CV groups. Transition readout parameters are held fixed in this diagnostic;
    the supplied probabilities are NOT refitted here. Learning candidates are
    selected on training groups only. Full histories may update beliefs using
    held-out experience, as a conditional replay, not a future-session forecast.

    Pair selection uses TRAINING transition KL only. The practical-equivalence
    tolerance is descriptive, not a significance test. Endpoint distinction is
    assessed out of sample after nuisance rho (and optional scale) profiling.
    """
    started = time.perf_counter()
    if not np.isfinite(value_scale) or value_scale <= 0:
        raise ValueError('Provide a single positive, fixed cross-candidate value_scale')
    if not np.isfinite(composite_weight) or composite_weight < 0:
        raise ValueError('composite_weight must be nonnegative')
    if not np.isfinite(transition_match_kl) or transition_match_kl < 0:
        raise ValueError('transition_match_kl must be nonnegative')
    candidates = list(candidates)
    if len(candidates) < 1 or len({c.label for c in candidates}) != len(candidates):
        raise ValueError('Need distinct candidate labels')
    required = ['session_id', 'trial', 'event_id', 'endpoint_x_deg', 'endpoint_y_deg']
    if not set(required).issubset(events):
        raise ValueError(f'Events require {required}')
    events = events.reset_index(drop=True).copy()
    points = events[['endpoint_x_deg', 'endpoint_y_deg']].to_numpy(float)
    if not np.all(np.isfinite(points)):
        raise ValueError('Invalid endpoints: apply one model-independent mask before fitting')
    prepared, transition_losses = {}, {}
    reference = candidates[0]
    def candidate_groups(candidate):
        return np.asarray(candidate.metadata.get('transition_session_groups', candidate.transition_groups)
                          if cv_unit == 'session' else candidate.transition_groups).astype(str)
    reference_groups = candidate_groups(reference)
    transition_weights = np.asarray(reference.metadata.get(
        'transition_row_mass', np.ones(len(reference_groups))), float)
    if (transition_weights.shape != (len(reference_groups),) or np.any(transition_weights < 0)
            or not np.all(np.isfinite(transition_weights))):
        raise ValueError('Invalid common transition risk weights')
    for candidate in candidates:
        if not candidate.events.event_id.reset_index(drop=True).equals(events.event_id):
            raise ValueError('Every candidate must predict exactly the same ordered events')
        if not np.array_equal(reference_groups, candidate_groups(candidate)):
            raise ValueError('All candidates require identical transition risk rows/groups')
        if not np.array_equal(reference.following_state, candidate.following_state):
            raise ValueError('All candidates require the same observed transition outcomes')
        if not np.array_equal(transition_weights, np.asarray(candidate.metadata.get(
                'transition_row_mass', np.ones(len(reference_groups))), float)):
            raise ValueError('Candidate-dependent transition risk weights are not allowed')
        grid, fields = expected_reward_fields(
            candidate.grid_deg, candidate.event_fields,
            kind=candidate.metadata.get('field_kind', 'spatial_value'),
            reward_sigma_deg=candidate.metadata.get('reward_sigma_deg'),
            sensory_sd_deg=candidate.metadata.get('endpoint_sensory_sd_deg', 0.),
        )
        if prepared:
            first_grid = next(iter(prepared.values()))[0]
            if not np.array_equal(grid.x_deg, first_grid.x_deg) or not np.array_equal(grid.y_deg, first_grid.y_deg):
                raise ValueError('All candidates must share spatial domain, grid, and normalization support')
        if candidate.metadata.get('transition_requires_refit', False) and transition_refitter is None:
            raise ValueError('Empirical transition predictions require a training-only transition_refitter')
        if len(fields) != len(events):
            raise ValueError('Field-event alignment mismatch')
        # Do not let out-of-domain rows silently disappear for one candidate.
        if (np.any(points[:, 0] < grid.x_deg[0]) or np.any(points[:, 0] > grid.x_deg[-1])
                or np.any(points[:, 1] < grid.y_deg[0]) or np.any(points[:, 1] > grid.y_deg[-1])):
            raise ValueError('Observed endpoint lies outside field grid; fix common domain/mask first')
        prepared[candidate.label] = grid, fields
        transition_losses[candidate.label] = _categorical_loss(
            candidate.transition_probabilities, candidate.following_state)
    folds = make_folds(events, n_folds, seed, cv_unit)
    parameter_rows, prediction_rows, pair_rows, selections, baseline_rows = [], [], [], [], []
    baseline_models = []
    detail = None
    for fold, (train, test, test_groups) in enumerate(folds, 1):
        baseline = endpoint_data.fit_endpoint_baseline(events, train, **(baseline_kwargs or {}))
        baseline_models.append(baseline)
        means, covariance = endpoint_data.predict_endpoint_baseline(events, baseline)
        grid0, field0 = prepared[reference.label]
        null_prediction = readout.fit_spatial_pull(
            grid0, field0, means, covariance, points, train, rho_bounds=(0., 0.),
            value_scale=value_scale, fit_scale=fit_endpoint_scale, maxiter=maxiter)
        trans_test = np.isin(reference_groups, test_groups)
        trans_train = ~trans_test
        # Reject mismatched group conventions instead of silently making every
        # transition a training observation.
        all_event_groups = set(_group_ids(events, cv_unit))
        if not (set(test_groups) & set(reference_groups)) or not trans_test.any() or not trans_train.any():
            raise ValueError('Transition groups do not match the requested event CV grouping')
        if not all_event_groups.issubset(set(reference_groups)):
            raise ValueError('Event CV groups are absent from transition labels')
        fitted, fold_probabilities, fold_losses = {}, {}, {}
        for candidate in candidates:
            if transition_refitter is None:
                probabilities = candidate.transition_probabilities
                transition_optimizer = None
            else:
                transition_optimizer = transition_refitter(candidate, trans_train)
                probabilities = (transition_optimizer['probabilities']
                                 if isinstance(transition_optimizer, dict) else transition_optimizer)
            fold_probabilities[candidate.label] = np.asarray(probabilities)
            fold_losses[candidate.label] = _categorical_loss(probabilities, candidate.following_state)
            grid, fields = prepared[candidate.label]
            fit = readout.fit_spatial_pull(grid, fields, means, covariance, points, train,
                                          rho_bounds=rho_bounds, value_scale=value_scale,
                                          fit_scale=fit_endpoint_scale, maxiter=maxiter)
            fitted[candidate.label] = fit
            train_transition = float(np.average(fold_losses[candidate.label][trans_train],
                                                weights=transition_weights[trans_train]))
            test_transition = float(np.average(fold_losses[candidate.label][trans_test],
                                               weights=transition_weights[trans_test]))
            train_endpoint = float(-np.asarray(fit['logpdf'])[train].mean())
            test_endpoint = float(-np.asarray(fit['logpdf'])[test].mean())
            composite = train_transition+composite_weight*train_endpoint
            parameter_rows.append(dict(
                fold=fold, candidate=candidate.label, **candidate.parameters,
                rho=float(fit['rho']), endpoint_scale=float(fit['endpoint_scale']),
                pull_identified=bool(fit.get('pull_identified', True)),
                converged=bool(fit['optimizer_success']), message=str(fit['optimizer_message']),
                transition_converged=(transition_optimizer.get('optimizer_success')
                                      if isinstance(transition_optimizer, dict) else None),
                train_endpoint_nll=train_endpoint, heldout_endpoint_nll=test_endpoint,
                train_transition_nll=train_transition, heldout_transition_nll=test_transition,
                train_composite=composite,
                heldout_composite=test_transition+composite_weight*test_endpoint,
                n_train=int(train.sum()), n_test=int(test.sum()),
            ))
            pred = events.loc[test, required].copy()
            # Ragged quadrature arrays in attrs are input metadata, not columns;
            # pandas compares attrs during concat and ndarray equality is not scalar.
            pred.attrs = {}
            pred['fold'], pred['candidate'] = fold, candidate.label
            pred['nll'] = -np.asarray(fit['logpdf'])[test]
            pred['null_nll'] = -np.asarray(null_prediction['logpdf'])[test]
            pred['improvement_nats'] = pred.null_nll-pred.nll
            pred[['predicted_x_deg', 'predicted_y_deg']] = np.asarray(fit['mean'])[test]
            pred[['neutral_x_deg', 'neutral_y_deg']] = np.asarray(null_prediction['mean'])[test]
            pred['squared_error_deg2'] = np.sum((np.asarray(fit['mean'])[test]-points[test])**2, axis=1)
            prediction_rows.append(pred)
        local = pd.DataFrame(parameter_rows).query('fold == @fold')
        for objective, column in (('endpoints', 'train_endpoint_nll'),
                                  ('transitions', 'train_transition_nll'),
                                  ('composite', 'train_composite')):
            selected = local.loc[local[column].idxmin()]
            selections.append(dict(fold=fold, objective=objective, candidate=selected.candidate,
                                   heldout_endpoint_nll=selected.heldout_endpoint_nll,
                                   heldout_transition_nll=selected.heldout_transition_nll,
                                   heldout_composite=selected.heldout_composite))
        matches = []
        for i, a in enumerate(candidates):
            for b in candidates[i+1:]:
                p, q = fold_probabilities[a.label], fold_probabilities[b.label]
                divergence = float(_sym_kl(p[trans_train], q[trans_train]).mean())
                if divergence <= transition_match_kl:
                    field_difference = float(np.sqrt(np.mean((prepared[a.label][1][train]
                                                             -prepared[b.label][1][train])**2)))
                    matches.append((divergence, field_difference, a, b))
        # Among equivalent TRAINING transitions, prioritize largest TRAINING
        # map differences. No held-out endpoint scores enter pair selection.
        for divergence, train_field_rms, a, b in sorted(matches, key=lambda item: -item[1])[:max_matched_pairs]:
            ga, fa = prepared[a.label]
            gb, fb = prepared[b.label]
            if not np.array_equal(ga.x_deg, gb.x_deg) or not np.array_equal(ga.y_deg, gb.y_deg):
                raise ValueError('Paired endpoint discrimination requires a shared grid')
            fit_a, fit_b = fitted[a.label], fitted[b.label]
            comparison = readout.compare_spatial_fields(
                ga, fa[test], fb[test], means[test], covariance[test],
                rho_a=fit_a['rho'], rho_b=fit_b['rho'], value_scale=value_scale,
                endpoint_scale_a=fit_a['endpoint_scale'], endpoint_scale_b=fit_b['endpoint_scale'])
            common = readout.compare_spatial_fields(
                ga, fa[test], fb[test], means[test], covariance[test],
                rho_a=common_pull_rho, rho_b=common_pull_rho, value_scale=value_scale)
            difference = np.asarray(fit_b['logpdf'])[test]-np.asarray(fit_a['logpdf'])[test]
            groups = _group_ids(events.loc[test], cv_unit)
            interval = clustered_mean_interval(difference, groups, n_bootstrap=n_bootstrap, seed=seed+fold)
            pair_rows.append(dict(
                fold=fold, candidate_a=a.label, candidate_b=b.label,
                training_transition_sym_kl=divergence,
                training_field_rms=train_field_rms,
                heldout_field_rms=float(np.sqrt(np.mean((fa[test]-fb[test])**2))),
                heldout_transition_sym_kl=float(_sym_kl(fold_probabilities[a.label][trans_test],
                                                       fold_probabilities[b.label][trans_test]).mean()),
                common_rho_endpoint_sym_kl=float(.5*(common['kl_a_to_b_nats']
                                                    +common['kl_b_to_a_nats']).mean()),
                endpoint_sym_kl=float(.5*(comparison['kl_a_to_b_nats']
                                          +comparison['kl_b_to_a_nats']).mean()),
                endpoint_mean_separation_deg=float(np.mean(comparison['mean_endpoint_separation_deg'])),
                paired_nll_a_minus_b=float(difference.mean()),
                paired_ci_low=interval[0], paired_ci_high=interval[1],
                n_test=int(test.sum()), n_test_groups=len(np.unique(groups)),
            ))
            if detail is None:
                selected_index = np.flatnonzero(test)[0]
                detail = dict(grid=ga, field_a=fa[selected_index], field_b=fb[selected_index],
                              event=events.iloc[selected_index].to_dict(),
                              mean=means[selected_index], covariance=covariance[selected_index],
                              candidate_a=a.label, candidate_b=b.label,
                              rho_a=fit_a['rho'], rho_b=fit_b['rho'], value_scale=value_scale)
        baseline_rows.append(dict(fold=fold, **{k: v for k, v in baseline.items()
                                               if np.isscalar(v) or isinstance(v, str)}))
        print(f'Endpoint folds finished: {fold}/{len(folds)}; '
              f'{len(candidates)} candidates, {len(matches)} training-matched pairs', flush=True)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    metrics = predictions.groupby('candidate', sort=False).agg(
        heldout_endpoint_nll=('nll', 'mean'), baseline_nll=('null_nll', 'mean'),
        improvement_nats=('improvement_nats', 'mean'), mse_deg2=('squared_error_deg2', 'mean'),
        n_events=('event_id', 'size')).reset_index()
    metrics['rmse_deg'] = np.sqrt(metrics.mse_deg2)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(events, index=True).values.tobytes())
    candidate_settings = []
    for candidate in candidates:
        for array in (candidate.grid_deg, candidate.event_fields, candidate.transition_probabilities,
                      candidate.following_state):
            fingerprint.update(np.ascontiguousarray(array).tobytes())
        candidate_settings.append(dict(label=candidate.label, parameters=candidate.parameters,
                                       field_kind=candidate.metadata.get('field_kind', 'spatial_value')))
    return dict(metrics=metrics, parameters=pd.DataFrame(parameter_rows), predictions=predictions,
                selections=pd.DataFrame(selections), matched_pairs=pd.DataFrame(pair_rows),
                baseline_folds=pd.DataFrame(baseline_rows), baseline_models=baseline_models, detail=detail,
                runtime_sec=time.perf_counter()-started,
                config=dict(schema='vl2-endpoint-composite-v1', n_folds=len(folds), seed=seed,
                            cv_unit=cv_unit, value_scale=value_scale, rho_bounds=list(rho_bounds),
                            fit_endpoint_scale=fit_endpoint_scale, composite_weight=composite_weight,
                            transition_match_kl=transition_match_kl,
                            common_pull_rho=common_pull_rho,
                            candidates=candidate_settings, input_fingerprint=fingerprint.hexdigest(),
                            baseline_kwargs=baseline_kwargs, maxiter=maxiter,
                            max_matched_pairs=max_matched_pairs, n_bootstrap=n_bootstrap,
                            transition_parameters=('fixed source diagnostic readout; not independent model CV'
                                                   if transition_refitter is None else 'refitted on training folds'),
                            data_source=events.attrs.get('source', 'supplied endpoint observations')))


def clustered_mean_interval(values, groups, *, n_bootstrap=500, seed=2026):
    """Cluster bootstrap of event-weighted mean; no iid-saccade standard error."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 2 or n_bootstrap < 2:
        return np.nan, np.nan
    sums = np.array([values[groups == group].sum() for group in unique])
    counts = np.array([(groups == group).sum() for group in unique])
    draws = np.random.default_rng(seed).integers(len(unique), size=(int(n_bootstrap), len(unique)))
    estimates = sums[draws].sum(1)/counts[draws].sum(1)
    return tuple(np.quantile(estimates, [.025, .975]))


def save_endpoint_analysis(result, output_root, *, metadata=None):
    """Save compact tables plus reproducible result/settings in a hashed folder."""
    import joblib
    settings = {**result['config'], **(metadata or {})}
    payload = json.dumps(settings, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    output = Path(output_root)/digest
    output.mkdir(parents=True, exist_ok=True)
    for name in ('metrics', 'parameters', 'predictions', 'selections', 'matched_pairs', 'baseline_folds'):
        result[name].to_csv(output/f'{name}.csv', index=False)
    joblib.dump(result, output/'endpoint_analysis.joblib', compress=3)
    (output/'settings.json').write_text(payload, encoding='utf-8')
    return output


def plot_endpoint_fit(result):
    import matplotlib.pyplot as plt
    metrics, parameters = result['metrics'], result['parameters']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    x = np.arange(len(metrics))
    axes[0].bar(x, metrics.improvement_nats, color='teal')
    axes[0].axhline(0, color='black', lw=.8)
    axes[0].set(ylabel='Held-out improvement (nats / endpoint)', title='Positive favors spatial pull')
    axes[1].bar(x, metrics.rmse_deg, color='slateblue')
    axes[1].set(ylabel='2D endpoint RMSE (deg)', title='Mean prediction; not full-density accuracy')
    for axis in axes[:2]:
        axis.set_xticks(x, metrics.candidate, rotation=70, ha='right')
    for label, group in parameters.groupby('candidate', sort=False):
        axes[2].plot(group.fold, group.rho, '.-', label=label)
    axes[2].set(xlabel='Fold', ylabel='Fitted spatial-pull strength rho', title='Training-only nuisance parameter')
    axes[2].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left')
    return fig


def plot_baseline_validation(result):
    """OOF endpoints and baseline errors; no selection by endpoint direction."""
    import matplotlib.pyplot as plt
    # Every candidate shares the same baseline; count each event only once.
    observations = result['predictions'].drop_duplicates('event_id')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for axis, dimension in zip(axes[:2], ('x', 'y')):
        true = observations[f'endpoint_{dimension}_deg']
        predicted = observations[f'neutral_{dimension}_deg']
        axis.scatter(predicted, true, s=10, alpha=.5)
        limits = [min(true.min(), predicted.min()), max(true.max(), predicted.max())]
        axis.plot(limits, limits, 'k--', lw=1)
        axis.set(xlabel=f'Neutral predicted {dimension} (deg)', ylabel=f'Observed {dimension} (deg)',
                 title='Held-out sensory–motor baseline')
    for dimension in ('x', 'y'):
        residual = observations[f'endpoint_{dimension}_deg']-observations[f'neutral_{dimension}_deg']
        axes[2].hist(residual, bins=20, histtype='step', label=dimension)
    axes[2].set(xlabel='Neutral endpoint residual (deg)', ylabel='Events', title='Check offsets and tails')
    axes[2].legend()
    return fig


def plot_learning_profiles(result, parameter_names=None):
    """Profiled fold scores; held-out panels are diagnostics, not selection."""
    import matplotlib.pyplot as plt
    table = result['parameters']
    if parameter_names is None:
        parameter_names = [name for name in ('alpha', 'eta', 'positive_learning_rate',
                                              'negative_learning_rate', 'alpha_slow',
                                              'alpha_gap', 'fast_weight') if name in table]
    n = max(len(parameter_names), 1)
    fig, axes = plt.subplots(2, n, figsize=(5*n, 7), squeeze=False, layout='constrained')
    if not parameter_names:
        for axis in axes.ravel():
            axis.text(.5, .5, 'No learner parameters in this structural example', ha='center')
            axis.set_axis_off()
        return fig
    for j, name in enumerate(parameter_names):
        for fold, group in table.groupby('fold'):
            # Other learner parameters remain at their candidate values; this
            # is a scatter of the profiled candidate set, not a continuous CI.
            for i, score in enumerate(('train_endpoint_nll', 'heldout_endpoint_nll')):
                axes[i, j].scatter(group[name], group[score], s=22, alpha=.7, label=f'Fold {fold}')
                axes[i, j].set(xlabel=name, ylabel='NLL (nats / endpoint)',
                               title=('Training selection' if i == 0 else 'Held-out diagnostic only'))
    axes[0, 0].legend()
    return fig


def plot_matched_transition_endpoints(result):
    import matplotlib.pyplot as plt
    pairs = result['matched_pairs']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
    if pairs.empty:
        for axis in axes:
            axis.text(.5, .5, 'No pairs met the TRAINING transition tolerance', ha='center', va='center')
            axis.set_axis_off()
        return fig
    for pair, group in pairs.groupby(['candidate_a', 'candidate_b'], sort=False):
        label = ' vs '.join(pair)
        axes[0].scatter(group.training_transition_sym_kl, group.endpoint_sym_kl, label=label, alpha=.6)
        axes[1].scatter(group.endpoint_mean_separation_deg, group.endpoint_sym_kl, alpha=.6)
    axes[0].set(xlabel='Training transition symmetric KL / step',
                ylabel='Held-out endpoint symmetric KL / event', title='Structural predictive separation')
    axes[1].set(xlabel='Mean endpoint separation (deg)', ylabel='Endpoint symmetric KL / event',
                title='Can different maps make different movements?')
    axes[0].legend(fontsize=6, loc='upper left')
    shown = pairs.head(12)
    centers = (shown.paired_ci_low+shown.paired_ci_high)/2
    finite = np.isfinite(centers)
    axes[2].errorbar(shown.paired_nll_a_minus_b[finite], np.arange(len(shown))[finite],
                    xerr=np.vstack([np.maximum(shown.paired_nll_a_minus_b[finite]-shown.paired_ci_low[finite], 0),
                                    np.maximum(shown.paired_ci_high[finite]-shown.paired_nll_a_minus_b[finite], 0)]),
                    fmt='o', ms=3)
    axes[2].axvline(0, color='black', lw=.8)
    axes[2].set_yticks(np.arange(len(shown)),
                      [f'{row.candidate_a} vs {row.candidate_b}, F{row.fold}'
                       for row in shown.itertuples()], fontsize=6)
    axes[2].set(xlabel='Held-out NLL(A) - NLL(B), nats / endpoint',
                ylabel='Pair × fold (first 12)', title='Observed separation; trial/session bootstrap CI')
    return fig


def plot_endpoint_spatial_comparison(result):
    """One preselected matched pair/event; common field color scale."""
    import matplotlib.pyplot as plt
    detail = result.get('detail')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    if detail is None:
        for axis in axes:
            axis.text(.5, .5, 'No matched pair selected', ha='center')
            axis.set_axis_off()
        return fig
    grid, a, b = detail['grid'], detail['field_a'], detail['field_b']
    maximum = max(float(np.max(a)), float(np.max(b)))
    extent = [grid.x_deg[0], grid.x_deg[-1], grid.y_deg[0], grid.y_deg[-1]]
    for axis, field, title in zip(axes[:2], (a, b), (detail['candidate_a'], detail['candidate_b'])):
        artist = axis.imshow(field, origin='lower', extent=extent, vmin=0, vmax=maximum, cmap='magma')
        axis.scatter(*detail['mean'], marker='x', color='cyan', label='Neutral endpoint mean')
        event = detail['event']
        axis.scatter(event['endpoint_x_deg'], event['endpoint_y_deg'], facecolor='none', edgecolor='lime', label='Endpoint')
        axis.set(title=title, xlabel='Horizontal (deg)', ylabel='Vertical (deg)')
    fig.colorbar(artist, ax=axes[:2], label='Spatial readout feature (common units)')
    difference = b-a
    limit = max(float(np.max(np.abs(difference))), 1e-12)
    artist = axes[2].imshow(difference, origin='lower', extent=extent, vmin=-limit, vmax=limit, cmap='coolwarm')
    axes[2].set(title='Feature B - A', xlabel='Horizontal (deg)', ylabel='Vertical (deg)')
    fig.colorbar(artist, ax=axes[2], label='Feature difference')
    return fig


def quadrature_check(grid, fields, means, covariance, endpoints, *, rho=1., value_scale=1.):
    """Compare original and midpoint-refined quadrature of SAME bilinear field.

    This checks density integration, not whether the underlying learning grid
    itself resolves the reward field. Reports max absolute log-density change.
    """
    x = np.sort(np.r_[grid.x_deg, (grid.x_deg[1:]+grid.x_deg[:-1])/2])
    y = np.sort(np.r_[grid.y_deg, (grid.y_deg[1:]+grid.y_deg[:-1])/2])
    fine = readout.SpatialGrid(x, y)
    from scipy.interpolate import RegularGridInterpolator
    raw = np.asarray(fields)
    refined = np.stack([RegularGridInterpolator((grid.y_deg, grid.x_deg), field)(fine.points[:, ::-1])
                        .reshape(fine.shape) for field in raw])
    coarse_score = readout.endpoint_logpdf(grid, raw, means, covariance, endpoints, rho=rho, value_scale=value_scale)
    fine_score = readout.endpoint_logpdf(fine, refined, means, covariance, endpoints, rho=rho, value_scale=value_scale)
    return pd.DataFrame(dict(coarse_logpdf=coarse_score, refined_logpdf=fine_score,
                             absolute_change_nats=np.abs(coarse_score-fine_score)))
