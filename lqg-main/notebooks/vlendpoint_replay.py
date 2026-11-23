"""Causal spatial-field adapters for the endpoint likelihood experiment.

This module deliberately does not infer saccades from simulator gaze.  Its PH
example uses externally scheduled endpoint *opportunities* on a fixed recovered
history; endpoint observations must be generated or loaded separately.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SpatialFieldReplay:
    label: str
    parameters: dict
    grid_deg: np.ndarray
    event_fields: np.ndarray
    events: pd.DataFrame
    transition_probabilities: np.ndarray
    current_state: np.ndarray
    following_state: np.ndarray
    transition_groups: np.ndarray
    metadata: dict = field(default_factory=dict)

    def validate(self):
        self.grid_deg = np.asarray(self.grid_deg, dtype=float)
        self.event_fields = np.asarray(self.event_fields, dtype=float)
        self.transition_probabilities = np.asarray(self.transition_probabilities, dtype=float)
        if (self.grid_deg.ndim != 2 or self.grid_deg.shape[1] != 2
                or not np.all(np.isfinite(self.grid_deg))):
            raise ValueError('grid_deg must be finite G x 2 degree coordinates')
        if self.event_fields.shape != (len(self.events), len(self.grid_deg)):
            raise ValueError('event_fields must be event x spatial-grid, aligned to events')
        if not np.all(np.isfinite(self.event_fields)) or np.any(self.event_fields < 0):
            raise ValueError('Spatial values must be finite and nonnegative')
        if 'event_id' not in self.events or self.events.event_id.duplicated().any():
            raise ValueError('Events require unique event_id values')
        p = self.transition_probabilities
        if (p.ndim != 2 or p.shape[1] < 2 or not np.all(np.isfinite(p))
                or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-6)):
            raise ValueError('Transition predictions must be finite normalized T x K rows, K>=2')
        for name in ('current_state', 'transition_groups'):
            array = np.asarray(getattr(self, name))
            if array.shape != (len(p),):
                raise ValueError(f'{name} must align with every transition row')
            setattr(self, name, array)
        if (not np.issubdtype(self.current_state.dtype, np.integer)
                or np.any((self.current_state < 0) | (self.current_state > 2))):
            raise ValueError('current_state must use integer states 0, 1, 2')
        following = np.asarray(self.following_state)
        if following.shape == (len(p),):
            if (not np.issubdtype(following.dtype, np.integer)
                    or np.any((following < 0) | (following >= p.shape[1]))):
                raise ValueError('following_state hard labels must index transition outcomes')
        elif following.shape == p.shape:
            if (not np.all(np.isfinite(following)) or np.any(following < 0)
                    or not np.allclose(following.sum(axis=1), 1, atol=1e-6)):
                raise ValueError('following_state soft targets must be normalized T x K rows')
        else:
            raise ValueError('following_state must be T hard labels or T x K soft outcomes')
        self.following_state = following
        if self.metadata.get('field_kind', 'spatial_value') not in ('spatial_value', 'reward_rate'):
            raise ValueError('Convert center probabilities to spatial values before the readout')
        return self


ADAPTERS = {}


def portable_replay_contexts(contexts):
    """Save exact fixed replay inputs without pickling device-specific arrays."""
    output = []
    for context in contexts:
        part = dict(context)
        prepared = dict(part['prepared'])
        prepared['arrays'] = {name: np.asarray(value) for name, value in prepared['arrays'].items()}
        part['prepared'] = prepared
        output.append(part)
    return output


def register_adapter(name, callback):
    """Register callback(history, parameters, events, config)->SpatialFieldReplay.

    The callback owns causal learning updates only.  It must use the supplied
    fixed event schedule and return EXACT pre-event fields, not trial-end maps.
    Every family then shares the endpoint observation and scoring machinery.
    """
    if not callable(callback):
        raise TypeError('An adapter must be callable')
    ADAPTERS[str(name)] = callback


def center_mass_to_value(grid_deg, center_mass, reward_sigma_deg):
    """Apply the known peak-one physical reward Gaussian exactly once.

    Input entries are probability MASSES per possible-center grid cell, so no
    cell-area factor is inserted.  Output is expected reward-field height.
    Sensory averaging, when required, remains the observation model's job.
    """
    grid = np.asarray(grid_deg, dtype=float)
    mass = np.asarray(center_mass, dtype=float)
    sigma = float(reward_sigma_deg)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('A known positive reward_sigma_deg is required')
    if (mass.ndim != 2 or mass.shape[1] != len(grid)
            or np.any(mass < 0) or not np.all(np.isfinite(mass))
            or not np.allclose(mass.sum(axis=1), 1, atol=1e-6)):
        raise ValueError('Center maps must be normalized probability masses')
    result = np.empty_like(mass)
    for begin in range(0, len(grid), 128):
        stop = min(begin+128, len(grid))
        difference = grid[:, None, :]-grid[None, begin:stop, :]
        kernel = np.exp(-.5*np.sum(difference*difference, axis=-1)/sigma**2)
        result[:, begin:stop] = mass @ kernel
    return result


def from_exact_fields(*, label, parameters, grid_deg, event_fields, events,
                      transition_probabilities, current_state, following_state,
                      transition_groups, field_kind='spatial_value',
                      reward_sigma_deg=None, metadata=None):
    """Family-independent entry point for externally replayed causal fields.

    ``spatial_value``/``reward_rate`` fields pass through UNNORMALIZED. A center
    distribution requires an explicit known physical reward width. Units and
    spatial origin must already agree with event positions.  Exact timestamps
    and absence of future observations are the caller/adapter's responsibility.
    """
    values = np.asarray(event_fields, dtype=float)
    info = dict(metadata or {})
    info['source_field_kind'] = str(field_kind)
    if field_kind == 'center_probability_mass':
        if reward_sigma_deg is None:
            raise ValueError('Center probability maps require reward_sigma_deg; no width is inferred')
        values = center_mass_to_value(grid_deg, values, reward_sigma_deg)
        info['physical_reward_kernel_applied'] = True
        info['reward_sigma_deg'] = float(reward_sigma_deg)
        field_kind = 'spatial_value'
    elif field_kind not in ('spatial_value', 'reward_rate'):
        raise ValueError('field_kind must explicitly identify center mass, spatial value, or reward rate')
    info['field_kind'] = field_kind
    info.setdefault('coordinate_unit', 'visual_degree')
    info.setdefault('candidate_normalization', 'none')
    return SpatialFieldReplay(
        str(label), dict(parameters), np.asarray(grid_deg), values,
        events.copy(), np.asarray(transition_probabilities),
        np.asarray(current_state), np.asarray(following_state),
        np.asarray(transition_groups), info,
    ).validate()


def gaussian_planning_alignment(n_trials, n_steps, dt, latency_sec,
                                event_stride=12, max_events=400,
                                latency_spread_ms=25.0):
    """Return an exogenous schedule and causal Gaussian snapshot weights.

    Planning is centered at opportunity onset minus sensorimotor latency.
    Support is +/- ``latency_spread_ms`` and Gaussian SD is half that value,
    matching existing value-learning alignment.  No support crosses trial
    boundaries or reaches/passes the movement onset.  This does not detect or
    select saccades using generated endpoints.
    """
    dt, latency_sec = float(dt), float(latency_sec)
    spread = float(latency_spread_ms)/1000
    if (n_trials < 1 or n_steps < 2 or event_stride < 1 or max_events < 1
            or dt <= 0 or latency_sec <= spread or spread <= 0):
        raise ValueError('Positive dimensions/durations and latency larger than Gaussian half-window are required')
    from scipy.special import ndtr
    source_time = np.arange(n_steps)*dt
    schedule = []
    for trial in range(int(n_trials)):
        for step in range(int(event_stride), int(n_steps), int(event_stride)):
            onset = step*dt
            center = onset-latency_sec
            if center-spread < 0:
                continue
            lo, hi = center-spread, min(center+spread, np.nextafter(onset, -np.inf))
            indices = np.flatnonzero((source_time < hi) & (source_time+dt > lo)
                                     & (source_time < onset))
            if not len(indices):
                continue
            # Piecewise-constant pre-update fields, integrated over each source
            # interval. This is the same Gaussian-CDF quadrature as empirical
            # endpoint_data, not point weights that depend on sampling phase.
            weights = (ndtr((np.minimum(source_time[indices]+dt, hi)-center)/(spread/2))
                       -ndtr((np.maximum(source_time[indices], lo)-center)/(spread/2)))
            weights /= weights.sum()
            schedule.append((trial, step, indices+trial*n_steps, weights))
    if len(schedule) > int(max_events):
        choose = np.linspace(0, len(schedule)-1, int(max_events)).round().astype(int)
        schedule = [schedule[index] for index in choose]
    if not schedule:
        raise ValueError('No valid exogenous opportunities under the latency window')
    return schedule


def replay_empirical_rw_snapshots(prepared, parameters, snapshot_indices, *,
                                 eligibility_time_constant_sec=.9,
                                 refractory_period_sec=.25,
                                 screen_center_px=None,
                                 reward_sigma_deg=None):
    """Exact selected-onset empirical RW fields using the existing JAX scan.

    This consumes the existing ``_rw_prepared`` cache, NOT saved trial-end
    snapshots. Returned times index ``prepared['ordered']`` before that row's
    reward/omission updates.  The endpoint-data alignment builder can average
    these snapshots at each event's pre-onset planning support.

    ``screen_center_px`` is explicit: when omitted, coordinates use the original
    pixel origin divided by px/degree. Never infer screen center from prior mean.
    Task-informed center weights require known reward sigma and one physical
    kernel; direct model-free values are not convolved with that kernel.
    """
    import vallearn

    if vallearn.jax is None:
        raise ImportError('Exact empirical RW snapshots require JAX')
    indices = np.asarray(snapshot_indices, dtype=np.int32)
    n = len(prepared['ordered'])
    if (indices.ndim != 1 or not len(indices) or np.any(np.diff(indices) <= 0)
            or indices[0] < 0 or indices[-1] >= n):
        raise ValueError('snapshot_indices must be nonempty, sorted, unique, and in the ordered history')
    alpha_pos = float(parameters.get('positive_learning_rate', parameters.get('alpha_positive', np.nan)))
    alpha_neg = float(parameters.get('negative_learning_rate', parameters.get('alpha_negative', np.nan)))
    if not np.all(np.isfinite([alpha_pos, alpha_neg])) or not (0 <= alpha_pos <= 1 and 0 <= alpha_neg <= 1):
        raise ValueError('Supply positive_learning_rate and negative_learning_rate in [0, 1]')
    arrays, initial, maximum = vallearn.prepare_rw_jax_arrays(prepared)
    values, snapshots = vallearn._rw_value_scan_jax(
        vallearn.jnp.asarray([alpha_pos, alpha_neg], dtype=initial.dtype),
        arrays, initial, maximum, float(eligibility_time_constant_sec),
        float(refractory_period_sec),
        snapshot_indices=vallearn.jnp.asarray(indices, dtype=vallearn.jnp.int32),
    )
    snapshots.block_until_ready()
    raw = np.asarray(snapshots).reshape(len(indices), -1)
    center = np.zeros(2) if screen_center_px is None else np.asarray(screen_center_px, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError('screen_center_px must be a finite two-vector')
    grid_px = np.column_stack((np.asarray(prepared['grid_x']).ravel(),
                               np.asarray(prepared['grid_y']).ravel()))
    grid_deg = (grid_px-center)/float(prepared['px_per_degree'])
    if prepared.get('reward_model') == 'model-free':
        fields = raw
        source = 'raw_associative_spatial_value'
        physical_applied = False
    elif prepared.get('reward_model', 'task-informed') == 'task-informed':
        if reward_sigma_deg is None:
            raise ValueError('Task-informed empirical RW requires explicit reward_sigma_deg')
        fields = center_mass_to_value(grid_deg, raw/raw.sum(axis=1, keepdims=True), reward_sigma_deg)
        source = 'normalized_associative_center_weights_not_bayesian_posterior'
        physical_applied = True
    else:
        raise ValueError('Unknown empirical reward_model semantics')
    return {
        'grid_deg': grid_deg, 'snapshot_steps': indices, 'spatial_fields': fields,
        'raw_associative_fields': raw, 'target_values': np.asarray(values),
        'snapshot_onset_abs': prepared['ordered'].iloc[indices].step_onset_abs.to_numpy(float),
        'metadata': {
            'field_kind': 'spatial_value', 'source_field_kind': source,
            'physical_reward_kernel_applied': physical_applied,
            'snapshot_timing': 'before_step_reward_and_omission_updates',
            'coordinate_unit': 'visual_degree',
            'coordinate_origin': ('screen_center' if screen_center_px is not None
                                  else 'original_pixel_origin'),
        },
    }


def prepare_empirical_rw_endpoint_example(
    session, *, events=None, raw_events=None,
    learning_rate_pairs=((.25, 0.), (.5, 0.), (1., 0.)),
    grid_shape=41, initial_reward_probability=.5,
    eligibility_time_constant_sec=.9, refractory_period_sec=None,
    prior_sd_deg=12., reward_model='model-free', latency_spread_ms=25.,
    max_gap_sec=.075, min_bout_age_sec=0., threshold_sd_points=40.,
    event_kwargs=None,
):
    """Prepare real saccades and exact empirical RW fields for fold refitting.

    This is a runnable single-session bridge, not a trial-end-map approximation.
    Endpoint events and planning quadrature are fixed across all candidates.
    The existing RW update code and joint VL2 transition controls are reused.
    Transition probabilities remain explicit UNFIT uniform placeholders until
    :func:`refit_empirical_transition` is called with each fold's training mask.
    Learning rates in this first comparison are a training-selectable candidate
    set, not continuously optimized. Reward probability is fixed explicitly,
    so no held-out reward-rate estimation is smuggled into fold scaling.
    """
    import vallearn
    import vallearn_joint
    import vlendpoint_data

    if events is not None and raw_events is not None:
        raise ValueError('Supply already built events or raw_events, not both')
    predictor = str(session.get('predictor_state_estimate', session.get('state_estimate', ''))).lower()
    if predictor not in ('filtered', 'predictive'):
        raise ValueError('Empirical reward learning requires session-declared filtered or predictive predictor states, not smoothed states')
    if not len(learning_rate_pairs):
        raise ValueError('Supply at least one learning-rate pair')
    pairs = [tuple(map(float, pair)) for pair in learning_rate_pairs]
    if any(len(pair) != 2 or any(not 0 <= value <= 1 for value in pair) for pair in pairs):
        raise ValueError('Every learning-rate pair must contain positive and negative rates in [0,1]')
    if len(set(pairs)) != len(pairs):
        raise ValueError('Learning-rate candidates must be unique')
    if refractory_period_sec is None:
        refractory_period_sec = vallearn.reward_refractory_period_sec(session, fallback=.25)
    event_options = dict(event_kwargs or {})
    event_options.setdefault('latency_half_width_ms', float(latency_spread_ms))
    event_options.setdefault('latency_gaussian_sd_ms', float(latency_spread_ms)/2)
    event_options.setdefault('max_gap_sec', float(max_gap_sec))
    endpoint_events = (vlendpoint_data.build_endpoint_events(session, raw_events=raw_events, **event_options)
                       if events is None else (events.copy() if isinstance(events, pd.DataFrame)
                                               else pd.DataFrame(events)))
    if not len(endpoint_events):
        raise ValueError('No endpoint events were available')
    if 'session_id' not in endpoint_events or endpoint_events.session_id.nunique() != 1:
        raise ValueError('This empirical helper takes exactly one source session')
    if 'event_id' not in endpoint_events:
        endpoint_events.insert(0, 'event_id', np.arange(len(endpoint_events)))
    if {'latency_ms', 'trial', 'onset_sec'}.difference(endpoint_events.columns):
        raise ValueError('Built events need trial,onset_sec,latency_ms')
    sid = str(endpoint_events.session_id.iloc[0])
    initial = vallearn.build_rescorla_wagner_belief(
        session['ex'], session['steps'], session['events'],
        grid_shape=grid_shape, prior_sd_deg=prior_sd_deg,
        learning_rate=pairs[0][0], negative_learning_rate=pairs[0][1],
        eligibility_time_constant_sec=eligibility_time_constant_sec,
        refractory_period_sec=float(refractory_period_sec),
        initial_reward_probability=initial_reward_probability,
        store_steps=True, store_belief_diagnostics=False,
        store_snapshot_beliefs=False, value_only=True, return_prepared=True,
        engine='auto', reward_model=reward_model,
    )
    prepared = initial['_rw_prepared']
    ordered = prepared['ordered']
    # Rebuild quadrature against the EXACT ordered table consumed by RW,
    # never reinterpret original DataFrame index labels as array positions.
    alignment = vlendpoint_data.build_event_alignment(
        ordered, endpoint_events, half_width_ms=float(latency_spread_ms),
        gaussian_sd_ms=float(latency_spread_ms)/2, max_gap_sec=max_gap_sec,
    )
    invalid = [item['reason'] for item in alignment if not item['valid']]
    if invalid:
        raise ValueError('Fixed endpoint events are not covered by the ordered RW history: '+', '.join(invalid[:5]))
    snapshots = np.unique(np.concatenate([item['indices'] for item in alignment])).astype(np.int32)
    reward_sigma_deg = None
    if str(reward_model).replace('_', '-') != 'model-free':
        sigmas = ordered.reward_sigma_px.to_numpy(float)/float(prepared['px_per_degree'])
        if not np.all(np.isfinite(sigmas)) or not np.allclose(sigmas, sigmas[0]):
            raise ValueError('Task-informed field conversion currently requires one known reward width per session')
        reward_sigma_deg = float(sigmas[0])

    # This fixed task-informed reference supplies shared value standardization;
    # only the TRAINING rows determine means/SD in every later hazard fit.
    ideal_model = vallearn.build_initial_value_models(
        session, models=('ideal_observer',), grid_shape=grid_shape,
        prior_sd_deg=prior_sd_deg, threshold_sd_points=threshold_sd_points,
    )['ideal_observer']
    ideal_frame = vallearn_joint._joint_transition_frame(
        ideal_model, latency_spread_ms=latency_spread_ms,
        max_gap_sec=max_gap_sec, min_bout_age_sec=min_bout_age_sec,
    )[0]
    key_columns = ['trial', 'step', 'step_onset_abs']
    built = []
    for positive, negative in pairs:
        parameters = dict(positive_learning_rate=positive, negative_learning_rate=negative)
        replay = replay_empirical_rw_snapshots(
            prepared, parameters, snapshots,
            eligibility_time_constant_sec=eligibility_time_constant_sec,
            refractory_period_sec=float(refractory_period_sec),
            reward_sigma_deg=reward_sigma_deg,
        )
        fields = np.stack([
            item['weights']@replay['spatial_fields'][np.searchsorted(snapshots, item['indices'])]
            for item in alignment
        ])
        model_steps = ordered.copy()
        values = replay['target_values']
        for number, name in enumerate(('belief_value_left', 'belief_value_right', 'belief_value_delta_left_minus_right')):
            model_steps[name] = values[:, number]
        model = dict(initial)
        model['steps'] = model_steps
        frame = vallearn_joint._joint_transition_frame(
            model, latency_spread_ms=latency_spread_ms,
            max_gap_sec=max_gap_sec, min_bout_age_sec=min_bout_age_sec,
        )[0]
        built.append(dict(parameters=parameters, grid_deg=replay['grid_deg'],
                          event_fields=fields, frame=frame, field_metadata=replay['metadata']))
    reference_keys = pd.MultiIndex.from_frame(ideal_frame[key_columns])
    for candidate in built:
        reference_keys = reference_keys.intersection(
            pd.MultiIndex.from_frame(candidate['frame'][key_columns]), sort=False,
        )
    if not len(reference_keys):
        raise ValueError('No common valid joint transition rows across candidate and ideal frames')

    def common_frame(frame):
        keys = pd.MultiIndex.from_frame(frame[key_columns])
        index = keys.get_indexer(reference_keys)
        if np.any(index < 0) or keys.duplicated().any():
            raise ValueError('Transition frame keys must be unique and align exactly')
        return frame.iloc[index].reset_index(drop=True)

    ideal_frame = common_frame(ideal_frame)
    outcome = None
    candidates_out = []
    for candidate in built:
        frame = common_frame(candidate['frame'])
        xi = frame.loc[:, vallearn_joint.XI_COLUMNS].to_numpy(float).reshape(-1, 3, 3)
        mass = xi.sum(axis=(1, 2))
        soft = xi.reshape(-1, 9)/mass[:, None]
        if outcome is None:
            outcome = soft
        elif not np.array_equal(outcome, soft):
            raise ValueError('Candidate-dependent transition outcomes are not permitted')
        transition_groups = np.asarray([f'{sid}/{trial}' for trial in frame.trial])
        sensory = np.sqrt(.5*(endpoint_events.sensory_sd_left_deg.to_numpy(float)**2
                              +endpoint_events.sensory_sd_right_deg.to_numpy(float)**2))
        if not np.all(np.isfinite(sensory)):
            raise ValueError('Empirical events require finite per-target sensory SD for the spatial readout')
        metadata = {
            **candidate['field_metadata'], 'schema': 'empirical-rw-endpoint-v1',
            'family': 'rescorla_wagner', 'event_type': endpoint_events.attrs.get('event_source', 'external-events'),
            'transition_requires_refit': True,
            'transition_probability_status': 'UNFIT uniform placeholder; fold refit required',
            'transition_frame': frame, 'ideal_frame': ideal_frame,
            'transition_session_groups': np.full(len(frame), sid),
            'transition_row_mass': mass,
            'transition_outcome_definition': 'posterior xi mass normalized over nine origin-destination outcomes',
            'transition_probability_definition': 'conditional P(destination|origin)/3; adds constant log(3) to CE',
            'endpoint_sensory_sd_deg': sensory,
            'predictor_state_estimate': predictor,
            'outcome_state_estimate': session.get('outcome_state_estimate', 'unspecified'),
            'candidate_normalization': 'none for model-free raw field',
            'causal_planning_quadrature': alignment,
            'planning_field_approximation': 'piecewise constant pre-update field within each source step',
            'refractory_period_sec': float(refractory_period_sec),
            'initial_reward_probability': initial_reward_probability,
            'min_bout_age_sec': float(min_bout_age_sec),
        }
        parameters = candidate['parameters']
        label = f'rw_pos_{parameters["positive_learning_rate"]:g}_neg_{parameters["negative_learning_rate"]:g}'
        candidates_out.append(from_exact_fields(
            label=label, parameters=parameters, grid_deg=candidate['grid_deg'],
            event_fields=candidate['event_fields'], events=endpoint_events,
            transition_probabilities=np.full((len(frame), 9), 1/9),
            current_state=xi.sum(axis=2).argmax(axis=1).astype(int),
            following_state=soft, transition_groups=transition_groups, metadata=metadata,
        ))
    return {'candidates': candidates_out, 'events': endpoint_events,
            'reference_label': candidates_out[0].label,
            'metadata': {'source': 'empirical-session', 'session_id': sid,
                         'transition_requires_refit': True, 'n_transition_rows': len(ideal_frame),
                         'n_endpoint_events': len(endpoint_events),
                         'warning': 'Composite likelihood: SM3 posterior outcomes and endpoints share gaze data'}}


def refit_empirical_transition(candidate, train_mask, *, maxiter=80, backend='jax',
                               l2=1e-3, gamma_bounds=(0., 5.), likelihood='discrete'):
    """Fit this candidate's VL2 controls/scales on training transitions only.

    Returns predictions for every retained transition row and optimizer details.
    This does not mutate the candidate or present in-sample fits as held-out
    predictions. Flattening conditional 3x3 probabilities and dividing by three
    produces a normalized nine-outcome distribution; its posterior CE differs
    from the original conditional score by the candidate-invariant log(3).
    """
    import vallearn_joint

    candidate.validate()
    frame = candidate.metadata.get('transition_frame')
    ideal = candidate.metadata.get('ideal_frame')
    if frame is None or ideal is None:
        raise ValueError('Candidate has no exact empirical transition/ideal frames')
    train = np.asarray(train_mask)
    if train.dtype != bool or train.shape != (len(frame),) or train.sum() < 2:
        raise ValueError('train_mask must select at least two training transition rows')
    arrays = vallearn_joint._prepare_fold_arrays(frame, ideal, train)
    fitted = vallearn_joint._fit_joint_hazard(
        frame, ideal, train, threshold_smoothness=None,
        cost_bounds=(0., 0.), gamma_bounds=gamma_bounds, l2=l2,
        maxiter=maxiter, optimizer_backend=backend, arrays=arrays,
        likelihood=likelihood,
    )
    return {
        'probabilities': np.asarray(fitted['probability']).reshape(-1, 9)/3,
        'optimizer_success': bool(fitted['success']), 'message': str(fitted['message']),
        'theta': fitted['theta'], 'training_nll': float(fitted['training_nll']),
        'n_training_rows': int(train.sum()), 'timing': fitted['timing'],
        'training_mask': train.copy(), 'likelihood': likelihood,
        'value_mean': float(arrays['value_mean']), 'value_sd': float(arrays['value_sd']),
    }


def prepare_ph_endpoint_example(source_dir, *, n_sessions=1,
                                case='poorly_recovered', event_stride=12,
                                max_events=400, latency_spread_ms=25.,
                                grid_values=(0., .5, 1.), candidates=None,
                                association='strong', coherence='vis_0p8_1',
                                regime='fixed_60', condition_profile=None,
                                retain_replay_contexts=False):
    """Recreate a saved PH recovery history and replay selected causal fields.

    All candidates see identical generated observations and endpoint opportunity
    times.  Generation uses original precision/seeds; diagnostic replay uses
    float64.  No endpoint outcome is read from the simulator's reward-gaze proxy.
    This helper is intentionally a controlled sensitivity benchmark, not a fit
    of biological saccades or a claim that PH is the true learner.
    ``retain_replay_contexts`` optionally keeps prepared fixed-history inputs
    for later alpha/eta profiling, without saving a time-by-space map tensor.
    """
    import vlsensitivity
    import vlrecover

    results, settings = vlsensitivity.load_ph_recovery(Path(source_dir))
    examples = vlsensitivity.choose_ph_examples(
        results, association=association, coherence=coherence, regime=regime,
    )
    if case not in set(examples.case):
        raise ValueError(f'case must be one of {tuple(examples.case)}')
    row = examples.loc[examples.case.eq(case)].iloc[0]
    config = vlsensitivity.ph_config_for_row(settings, row, condition_profile)
    if not 1 <= int(n_sessions) <= int(row.n_sessions):
        raise ValueError('n_sessions must be between one and the original session count')
    config['n_sessions'] = int(n_sessions)
    config['compact_recovery_sessions'] = False
    truth = {'alpha': float(row.true_alpha), 'eta': float(row.true_eta)}
    recovered = {'alpha': float(row.fitted_alpha), 'eta': float(row.fitted_eta)}
    histories = vlrecover.simulate_family_sessions(
        'pearce_hall', truth, config, replicate=int(row.replicate),
    )
    replay_config = copy.deepcopy(config)
    replay_config['jax_precision'] = 'float64'
    if candidates is None:
        candidate_records = [dict(label='truth', **truth), dict(label='recovered', **recovered)]
        candidate_records += [dict(label=f'grid_{a:g}_{e:g}', alpha=a, eta=e)
                              for a, e in itertools.product(grid_values, repeat=2)
                              if (a, e) not in ((truth['alpha'], truth['eta']),
                                                (recovered['alpha'], recovered['eta']))]
    else:
        candidate_records = pd.DataFrame(candidates).to_dict('records')
    if len({record['label'] for record in candidate_records}) != len(candidate_records):
        raise ValueError('Candidate labels must be unique')
    for record in candidate_records:
        if any(not 0 <= float(record[name]) <= 1 for name in ('alpha', 'eta')):
            raise ValueError('PH alpha and eta must lie in [0, 1]')

    accumulated = {record['label']: dict(fields=[], probabilities=[]) for record in candidate_records}
    event_frames, current_parts, following_parts, group_parts = [], [], [], []
    session_group_parts = []
    global_step, global_event, global_group = 0, 0, 0
    spatial_grid = None
    alignment_metadata = []
    replay_contexts = []
    for session_index, history in enumerate(histories):
        prepared = vlsensitivity.prepare_history(history, replay_config)
        state = history['state_simulation']
        session_id = f'ph_s{session_index:03d}'
        n_trials, n_samples = np.asarray(state['states']).shape
        n_steps, dt = n_samples-1, float(prepared['dt'])
        latency = float(state['parameters']['sensorimotor_latency_sec'])
        budget = max(1, int(max_events)//len(histories)+(session_index < int(max_events)%len(histories)))
        schedule = gaussian_planning_alignment(
            n_trials, n_steps, dt, latency, event_stride=event_stride,
            max_events=budget, latency_spread_ms=latency_spread_ms,
        )
        selected = np.unique(np.concatenate([item[2] for item in schedule])).astype(np.int32)
        if retain_replay_contexts:
            replay_contexts.append(dict(
                prepared={key: value for key, value in prepared.items() if key != 'observed'},
                snapshot_steps=selected,
                event_snapshot_rows=[np.searchsorted(selected, item[2]) for item in schedule],
                event_snapshot_weights=[item[3] for item in schedule],
                session_id=session_id,
            ))
        rows = []
        sensory_mean = np.asarray(prepared['arrays']['sensory_mean'])
        sensory_sd = np.asarray(prepared['arrays']['sensory_sd'])
        for local_event, (trial, step, indices, weights) in enumerate(schedule):
            planning_targets = np.sum(sensory_mean[indices]*weights[:, None, None], axis=0)
            planning_sd = np.sqrt(np.sum(sensory_sd[indices]**2*weights[:, None], axis=0))
            index = trial*n_steps+step
            row_event = {
                'event_id': global_event+local_event, 'session': session_index,
                'session_id': session_id,
                'trial': trial, 'step': step, 'transition_index': global_step+index,
                'group_id': global_group+trial, 'onset_sec': step*dt,
                'planning_center_sec': step*dt-latency,
                'planning_support_min_sec': float(np.min(indices % n_steps)*dt),
                'planning_support_max_sec': float(np.max(indices % n_steps)*dt),
                'latency_sec': latency, 'latency_spread_ms': float(latency_spread_ms),
                'current_state': int(prepared['context']['current_state'][index]),
                'synthetic_opportunity': True,
            }
            for target, name in enumerate(('left', 'right')):
                for dimension, coordinate in enumerate(('x', 'y')):
                    row_event[f'target_{name}_{coordinate}_deg'] = planning_targets[target, dimension]
                row_event[f'sensory_sd_{name}_deg'] = planning_sd[target]
            for source, name in (('coherence', 'coherence'), ('background', 'background'),
                                 ('reward_center_x', 'reward_center_x_deg'),
                                 ('reward_center_y', 'reward_center_y_deg')):
                if source in prepared['context']:
                    row_event[name] = prepared['context'][source][index]
            rows.append(row_event)
        event_frames.append(pd.DataFrame(rows))
        current_parts.append(np.asarray(prepared['context']['current_state']))
        following_parts.append(np.asarray(prepared['context']['following_state']))
        group_parts.append(np.repeat(
            np.asarray([f'{session_id}/{trial}' for trial in range(n_trials)]), n_steps,
        ))
        session_group_parts.append(np.full(n_trials*n_steps, session_id))
        for record in candidate_records:
            parameters = {name: float(record[name]) for name in ('alpha', 'eta')}
            replay = vlsensitivity.ADAPTERS['pearce_hall'](
                prepared, parameters, replay_config, selected,
            )
            # maps are normalized for plotting only; restore raw field amplitude
            # before any endpoint feature. No candidate-specific normalization.
            raw_fields = replay.maps*replay.field_mass[selected, None]
            event_fields = np.stack([
                np.sum(raw_fields[np.searchsorted(selected, indices)]*weights[:, None], axis=0)
                for _, _, indices, weights in schedule
            ])
            accumulated[record['label']]['fields'].append(event_fields)
            accumulated[record['label']]['probabilities'].append(replay.probabilities)
            print(f'Endpoint fields: session {session_index+1}/{len(histories)}, '
                  f'{record["label"]}, {len(schedule)} causal opportunities', flush=True)
        if spatial_grid is None:
            spatial_grid = prepared['grid']
        elif not np.array_equal(spatial_grid, prepared['grid']):
            raise ValueError('Every session must use the identical spatial grid')
        alignment_metadata.append(dict(session=session_index, dt=dt, latency_sec=latency,
                                       n_opportunities=len(schedule), n_snapshots=len(selected)))
        global_step += n_trials*n_steps
        global_group += n_trials
        global_event += len(schedule)
    events = pd.concat(event_frames, ignore_index=True)
    metadata = {
        'schema': 'vlendpoint-spatial-replay-v1', 'family': 'pearce_hall',
        'field_kind': 'spatial_value', 'source_field_kind': 'associative_shape',
        'field_units': 'raw_associative_shape', 'coordinate_unit': 'visual_degree',
        'coordinate_origin': 'screen_center', 'candidate_normalization': 'none',
        'physical_reward_kernel_applied': False,
        'snapshot_timing': 'step_onset_before_interval_rewards_and_omissions',
        'event_type': 'exogenous_synthetic_endpoint_opportunity_not_detected_saccade',
        'latency_alignment': 'Gaussian +/- spread; SD=spread/2; no future or trial wrap',
        'planning_field_approximation': 'interval-CDF quadrature of piecewise constant pre-update fields',
        'source_example_selection': 'chosen using prior recovery fits; source transition scores are diagnostic, not unbiased new model CV',
        'latency_spread_ms': float(latency_spread_ms),
        'source_dir': str(source_dir), 'source_case': str(case),
        'generation_precision': config['jax_precision'], 'replay_precision': 'float64',
        'session_alignment': alignment_metadata,
        'transition_session_groups': np.concatenate(session_group_parts),
        'endpoint_sensory_sd_deg': np.sqrt(.5*(
            events.sensory_sd_left_deg.to_numpy()**2
            +events.sensory_sd_right_deg.to_numpy()**2
        )),
    }
    output_candidates = []
    for record in candidate_records:
        pieces = accumulated[record['label']]
        output_candidates.append(from_exact_fields(
            label=record['label'], parameters={key: float(record[key]) for key in ('alpha', 'eta')},
            grid_deg=spatial_grid, event_fields=np.concatenate(pieces['fields']),
            events=events, transition_probabilities=np.concatenate(pieces['probabilities']),
            current_state=np.concatenate(current_parts), following_state=np.concatenate(following_parts),
            transition_groups=np.concatenate(group_parts), metadata=metadata,
        ))
    output = {
        'candidates': output_candidates, 'events': events, 'source_row': row.to_dict(),
        'generation_config': config, 'replay_config': replay_config,
        'reference_label': 'truth', 'recovered_label': 'recovered',
        'reference_parameters': truth, 'recovered_parameters': recovered,
        'metadata': metadata,
    }
    if retain_replay_contexts:
        output['replay_contexts'] = replay_contexts
    return output
