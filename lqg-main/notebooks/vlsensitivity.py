"""Belief-to-behavior diagnostics on fixed histories, independent of learner family.

Spatial maps are probability *masses on grid cells*, not densities. A normalized
associative value field is explicitly not called a Bayesian posterior. Adapters
may register any learner that returns aligned SpatialReplay objects. Built-in
adapters reuse the recovery JAX recurrence for PE, RW, PH and dual-timescale.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import vlrecover
import vlsim


@dataclass
class SpatialReplay:
    grid_deg: np.ndarray
    snapshot_steps: np.ndarray
    maps: np.ndarray
    target_values: np.ndarray
    raw_difference: np.ndarray
    scaled_difference: np.ndarray
    delayed_difference: np.ndarray
    probabilities: np.ndarray
    field_mass: np.ndarray
    context: dict
    map_kind: str = 'normalized_associative_value_field'

    def validate(self):
        n = len(self.probabilities)
        if self.probabilities.ndim != 2 or self.probabilities.shape[1] < 2:
            raise ValueError('probabilities must be time x mutually exclusive outcomes')
        if self.maps.shape != (len(self.snapshot_steps), len(self.grid_deg)):
            raise ValueError('Maps, selected timepoints, and spatial grid are misaligned')
        if (not len(self.snapshot_steps) or np.any(np.diff(self.snapshot_steps) <= 0)
                or self.snapshot_steps[0] < 0 or self.snapshot_steps[-1] >= n):
            raise ValueError('Snapshot indices must be sorted, unique, and inside the history')
        for array in (self.target_values, self.raw_difference, self.scaled_difference,
                      self.delayed_difference, self.field_mass):
            if len(array) != n:
                raise ValueError('Diagnostic arrays must share one causal time axis')
        for array in (self.maps, self.probabilities):
            if (not np.all(np.isfinite(array)) or np.any(array < 0)
                    or not np.allclose(array.sum(axis=1), 1, atol=1e-6)):
                raise ValueError('Maps and outcome probabilities must be finite normalized masses')
        for key, array in self.context.items():
            if len(array) != n:
                raise ValueError(f'Context {key!r} has the wrong time axis')
        if 'following_state' in self.context:
            following = np.asarray(self.context['following_state'])
            if (not np.issubdtype(following.dtype, np.integer)
                    or np.any((following < 0) | (following >= self.probabilities.shape[1]))):
                raise ValueError('following_state must index the predicted outcome categories')
        if 'outcome_weights' in self.context:
            weights = np.asarray(self.context['outcome_weights'])
            if (weights.shape != self.probabilities.shape or not np.all(np.isfinite(weights))
                    or np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1)):
                raise ValueError('outcome_weights must be normalized, time x outcome soft targets')
        return self


ADAPTERS = {}
PARAMETER_BOUNDS = {}


def register_adapter(name, replay, parameter_bounds):
    """Register replay(history, parameters, config, snapshot_steps)->SpatialReplay.

    The adapter owns model-specific updates, value readout, latency and behavior.
    All returned arrays must refer to the same fixed observations and decision
    times. Optional context['following_state'] enables observed-data NLL.
    """
    ADAPTERS[name] = replay
    PARAMETER_BOUNDS[name] = dict(parameter_bounds)


if vlrecover.jax is not None:
    def _diagnostic_replay(vector, arrays, family_code, snapshot_steps):
        vector = vlrecover.jnp.pad(vector, (0, max(3-vector.shape[0], 0)))
        scalars, maps = vlrecover._associative_evidence_one_session_jax(
            vector, arrays, family_code, snapshot_indices=snapshot_steps,
        )
        evidence, values, field_mass, associability = scalars
        probabilities, delayed = vlrecover._transition_nll_one_session_jax(
            evidence, arrays, return_probabilities=True,
        )
        return evidence, values, field_mass, associability, maps, probabilities, delayed

    _diagnostic_replay_compiled = vlrecover.jax.jit(_diagnostic_replay, static_argnums=(2,))


def select_snapshot_steps(history, stride=120, max_snapshots=600):
    """Sample onsets, trial boundaries, and reward-adjacent steps.

    Reward +1 means the following decision onset, not the exact instant after
    delivery. The full temporal resolution is always used for behavior/NLL.
    """
    if int(stride) < 1 or int(max_snapshots) < 2:
        raise ValueError('stride must be positive and max_snapshots at least two')
    counts = np.asarray(history['environment']['reward_event_count'])
    n_trials, n_steps = counts.shape
    events = np.flatnonzero(counts.ravel())
    indices = np.unique(np.r_[
        np.arange(0, counts.size, int(stride)),
        np.arange(n_trials)*n_steps, np.arange(1, n_trials+1)*n_steps-1,
        events, np.minimum(events+1, counts.size-1),
    ])
    if len(indices) > int(max_snapshots):
        indices = indices[np.linspace(0, len(indices)-1, int(max_snapshots)).round().astype(int)]
    return indices.astype(np.int32)


def prepare_history(history, config):
    """Prepare reusable JAX inputs and labels once for a simulated session."""
    if vlrecover.jax is None:
        raise ImportError('Built-in sensitivity adapters require JAX')
    arrays = vlrecover._prepare_associative_jax_session(history, config)
    state, environment = history['state_simulation'], history['environment']
    n_trials, n_samples = np.asarray(state['states']).shape
    n_steps = n_samples-1
    dt = float(state['parameters']['dt'])
    trial = np.repeat(np.arange(n_trials), n_steps)
    step = np.tile(np.arange(n_steps), n_trials)
    blocks = np.asarray(environment['reward_block_index'])
    starts = np.flatnonzero(np.r_[True, np.diff(blocks) != 0])
    trials_since_jump = np.arange(n_trials)-starts[np.searchsorted(starts, np.arange(n_trials), side='right')-1]
    counts = np.asarray(environment['reward_event_count'])
    time_since_reward = np.full(counts.shape, np.inf)
    event_times = vlrecover._reward_event_time_array(history)[1]
    for t in range(n_trials):
        previous = -np.inf
        for k in range(n_steps):
            time_since_reward[t, k] = k*dt-previous
            if counts[t, k]:
                previous = event_times[t, k]
    context = {
        'trial': trial, 'step': step, 'time_in_trial_sec': step*dt,
        'current_state': np.asarray(arrays['current_state']),
        'following_state': np.asarray(arrays['following_state']),
        'reward_block': np.repeat(blocks, n_steps),
        'trials_since_jump': np.repeat(trials_since_jump, n_steps),
        'time_since_reward_sec': time_since_reward.ravel(),
        'origin': np.where(np.asarray(arrays['current_state']) == vlsim.NONTRACKING,
                           'acquisition', 'tracking'),
        'clipping_enabled': np.full(n_trials*n_steps, bool(config['replay_kwargs']['clip_value_difference'])),
        'value_scale': np.full(n_trials*n_steps, float(config['replay_kwargs']['rw_value_difference_scale'])),
    }
    # Use scheduled conditions, including the distinct control condition.
    for source, destination in (
        ('trial_target_visibility', 'coherence'),
        ('trial_background_noise_lvl', 'background'),
    ):
        values = state['parameters'].get(source)
        if values is None:
            values = environment.get('target_visibility' if destination == 'coherence' else 'background_noise_lvl')
        if values is not None:
            context[destination] = np.repeat(np.asarray(values), n_steps)
    if 'trial_reward_center_deg' in environment:
        centers = np.asarray(environment['trial_reward_center_deg'])
        context['reward_center_x'] = np.repeat(centers[:, 0], n_steps)
        context['reward_center_y'] = np.repeat(centers[:, 1], n_steps)
    context['post_reward_window'] = np.where(
        context['time_since_reward_sec'] <= .5, 'within_0.5s', 'later_or_unrewarded',
    )
    context['block_phase'] = np.where(context['trials_since_jump'] < 5, 'first_5_trials', 'later')
    sensory_mean = np.asarray(arrays['sensory_mean'])
    separation = np.linalg.norm(sensory_mean[:, 0]-sensory_mean[:, 1], axis=1)
    combined_sd = np.sqrt(np.sum(np.asarray(arrays['sensory_sd'])**2, axis=1))
    ratio = separation/np.maximum(combined_sd, 1e-12)
    context['sensory_separation'] = np.where(ratio < 1, 'below_1_SD',
                                            np.where(ratio < 3, '1_to_3_SD', 'above_3_SD'))
    dtype = vlrecover._jax_float_dtype(config)
    jax_arrays = {
        key: vlrecover.jnp.asarray(value, dtype=(
            vlrecover.jnp.bool_ if np.asarray(value).dtype == np.bool_
            else vlrecover.jnp.int32 if np.issubdtype(np.asarray(value).dtype, np.integer)
            else dtype
        )) for key, value in arrays.items()
    }
    return {'arrays': jax_arrays, 'context': context, 'dt': dt,
            'grid': np.asarray(arrays['grid']), 'observed': history}


def _associative_adapter(family):
    def replay(prepared, parameters, config, snapshot_steps):
        arrays = prepared['arrays']
        vector = vlrecover._encode_parameters(family, parameters)
        outputs = _diagnostic_replay_compiled(
            vlrecover.jnp.asarray(vector, dtype=arrays['initial_shape'].dtype),
            arrays, vlrecover._ASSOCIATIVE_FAMILY_CODES[family],
            vlrecover.jnp.asarray(snapshot_steps, dtype=vlrecover.jnp.int32),
        )
        outputs[0].block_until_ready()
        evidence, values, mass, _, maps, probabilities, delayed = map(np.asarray, outputs)
        raw = values[:, vlsim.TLEFT]-values[:, vlsim.TRIGHT]
        return SpatialReplay(
            prepared['grid'], np.asarray(snapshot_steps), maps, values, raw,
            evidence, delayed.ravel(), probabilities.reshape(-1, 3), mass,
            prepared['context'],
        ).validate()
    return replay


for _family, _bounds in {
    'positive_evidence': {'alpha': (0., 1.)},
    'rescorla_wagner': {'alpha': (0., 1.)},
    'pearce_hall': {'alpha': (0., 1.), 'eta': (0., 1.)},
    'dual_timescale': {'alpha_slow': (0., 1.), 'alpha_gap': (0., 1.), 'fast_weight': (0., 1.)},
}.items():
    register_adapter(_family, _associative_adapter(_family), _bounds)


def compare_replays(reference, candidate, mask=None):
    """Compare aligned maps and categorical predictions; all divergences use nats.

    KL is conditional on the visited histories, not a prediction of divergence
    between future closed-loop trajectories. NLL uses observed next states.
    Map statistics use only selected snapshots; behavior statistics use all steps.
    """
    reference.validate()
    candidate.validate()
    if (reference.map_kind != candidate.map_kind
            or not np.array_equal(reference.snapshot_steps, candidate.snapshot_steps)
            or not np.array_equal(reference.grid_deg, candidate.grid_deg)):
        raise ValueError('Comparisons require common map semantics, times, and grid')
    if reference.probabilities.shape != candidate.probabilities.shape:
        raise ValueError('Predictive outcome definitions must agree')
    for key in ('trial', 'step', 'current_state', 'following_state', 'outcome_weights'):
        if key in reference.context and (key not in candidate.context or not np.array_equal(
                reference.context[key], candidate.context[key])):
            raise ValueError(f'Reference and candidate histories differ in {key}')
    n = len(reference.probabilities)
    mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    snapshot_mask = mask[reference.snapshot_steps]
    p, q = reference.maps[snapshot_mask], candidate.maps[snapshot_mask]
    midpoint = (p+q)/2
    tiny = np.finfo(float).tiny
    def kl(a, b):
        return np.sum(a*(np.log(np.maximum(a, tiny))-np.log(np.maximum(b, tiny))), axis=1)
    js = .5*(kl(p, midpoint)+kl(q, midpoint))
    grid = reference.grid_deg
    def spread(maps):
        center = maps @ grid
        return np.sqrt(np.maximum(maps @ np.sum(grid*grid, axis=1)
                                  -np.sum(center*center, axis=1), 0))
    p_behavior, q_behavior = reference.probabilities[mask], candidate.probabilities[mask]
    behavior_kl = kl(p_behavior, q_behavior)
    def rms(value):
        return float(np.sqrt(np.mean(np.asarray(value, float)**2))) if np.size(value) else np.nan
    result = {
        'n_steps': int(mask.sum()), 'n_map_snapshots': int(snapshot_mask.sum()),
        'mean_map_js': float(js.mean()) if len(js) else np.nan,
        'mean_map_tv': float(np.abs(p-q).sum(axis=1).mean()/2) if len(p) else np.nan,
        'map_location_difference_deg': float(np.linalg.norm(
            grid[p.argmax(axis=1)]-grid[q.argmax(axis=1)], axis=1,
        ).mean()) if len(p) else np.nan,
        'map_spread_rms_difference_deg': rms(spread(q)-spread(p)),
        'target_values_rms': rms(candidate.target_values[mask]-reference.target_values[mask]),
        'raw_difference_rms': rms(candidate.raw_difference[mask]-reference.raw_difference[mask]),
        'scaled_difference_rms': rms(candidate.scaled_difference[mask]-reference.scaled_difference[mask]),
        'delayed_difference_rms': rms(candidate.delayed_difference[mask]-reference.delayed_difference[mask]),
        'probability_rms': rms(q_behavior-p_behavior),
        'conditional_kl_per_step': float(behavior_kl.mean()) if len(behavior_kl) else np.nan,
        'conditional_kl_sum': float(behavior_kl.sum()),
        'clipped_fraction': float(np.mean(
            (np.abs(candidate.scaled_difference[mask]) >= 1-1e-7)
            & candidate.context.get('clipping_enabled', np.zeros(n, bool))[mask],
        )) if mask.any() else np.nan,
        'mean_abs_log_field_mass_ratio': float(np.mean(np.abs(np.log(
            np.maximum(candidate.field_mass[mask], tiny)/np.maximum(reference.field_mass[mask], tiny),
        )))) if mask.any() else np.nan,
    }
    if 'value_scale' in reference.context and 'value_scale' in candidate.context:
        result['unclipped_scaled_difference_rms'] = rms(
            candidate.raw_difference[mask]/candidate.context['value_scale'][mask]
            -reference.raw_difference[mask]/reference.context['value_scale'][mask],
        )
    if reference.probabilities.shape[1] == 3 and 'current_state' in reference.context:
        current = np.asarray(reference.context['current_state'])[mask]
        tracked = current != vlsim.NONTRACKING
        other = np.where(current == vlsim.TLEFT, vlsim.TRIGHT, vlsim.TLEFT)
        difference = q_behavior-p_behavior
        result['switch_probability_rms'] = rms(difference[np.arange(len(current))[tracked], other[tracked]])
        result['loss_probability_rms'] = rms(difference[tracked, vlsim.NONTRACKING])
        result['acquisition_probability_rms'] = rms(difference[~tracked, :2])
    if 'outcome_weights' in reference.context:
        weights = np.asarray(reference.context['outcome_weights'])[mask]
        reference_nll = -np.sum(weights*np.log(np.maximum(p_behavior, tiny)))
        candidate_nll = -np.sum(weights*np.log(np.maximum(q_behavior, tiny)))
        result.update(reference_nll=float(reference_nll), candidate_nll=float(candidate_nll),
                      delta_nll=float(candidate_nll-reference_nll))
    elif 'following_state' in reference.context:
        following = np.asarray(reference.context['following_state'])[mask]
        reference_nll = -np.log(np.maximum(p_behavior[np.arange(len(following)), following], tiny)).sum()
        candidate_nll = -np.log(np.maximum(q_behavior[np.arange(len(following)), following], tiny)).sum()
        result.update(reference_nll=float(reference_nll), candidate_nll=float(candidate_nll),
                      delta_nll=float(candidate_nll-reference_nll))
    return result


def candidate_table(family, reference_parameters, fitted_parameters=None, grid_values=(0, .25, .5, .75, 1),
                    local_fraction=.05):
    """Grid plus one-at-a-time perturbations in fractions of each allowed range."""
    import itertools
    if not 0 < local_fraction <= 1:
        raise ValueError('local_fraction must be in (0, 1]')
    if not len(grid_values) or any(not 0 <= value <= 1 for value in grid_values):
        raise ValueError('grid_values must contain fractions of the allowed range in [0, 1]')
    bounds = PARAMETER_BOUNDS[family]
    names = list(bounds)
    rows = [{'label': 'reference', 'role': 'reference', **reference_parameters}]
    if fitted_parameters is not None:
        rows.append({'label': 'recovered', 'role': 'recovered', **fitted_parameters})
    for values in itertools.product(grid_values, repeat=len(names)):
        parameters = dict(reference_parameters)
        parameters.update({name: low+fraction*(high-low)
                           for (name, (low, high)), fraction in zip(bounds.items(), values)})
        rows.append({'label': 'grid_'+'_'.join(f'{v:g}' for v in values), 'role': 'grid', **parameters})
    for name, (low, high) in bounds.items():
        for direction in (-1, 1):
            parameters = dict(reference_parameters)
            parameters[name] = float(np.clip(parameters[name]+direction*local_fraction*(high-low), low, high))
            rows.append({'label': f'local_{name}_{direction:+d}', 'role': 'local',
                         'local_parameter': name, 'local_direction': direction, **parameters})
    return pd.DataFrame(rows)


def run_case(histories, family, config, candidates, *, snapshot_stride=120, max_snapshots=600,
             detail_candidate='recovered', prepare=None, snapshot_selector=None):
    """Replay session by session; save small summaries, not every candidate map."""
    if family not in ADAPTERS:
        raise KeyError(f'Register an adapter for {family!r} first')
    bounds = PARAMETER_BOUNDS[family]
    rows, slices, information = [], [], np.zeros((len(bounds), len(bounds)))
    detail = None
    started = time.perf_counter()
    reference_row = candidates.loc[candidates.role.eq('reference')].iloc[0]
    for session_index, history in enumerate(histories):
        prepared = (prepare_history if prepare is None else prepare)(history, config)
        snapshots = (select_snapshot_steps(history, snapshot_stride, max_snapshots)
                     if snapshot_selector is None else snapshot_selector(history))
        reference_parameters = {name: float(reference_row[name]) for name in bounds}
        if family == 'dual_timescale':
            reference_parameters['alpha_fast'] = reference_parameters['alpha_slow']+(1-reference_parameters['alpha_slow'])*reference_parameters['alpha_gap']
        replay = ADAPTERS[family]
        reference = replay(prepared, reference_parameters, config, snapshots)
        cache = {}
        locals_by_name = {}
        for index, row in candidates.iterrows():
            parameters = {name: float(row[name]) for name in bounds}
            if family == 'dual_timescale':
                parameters['alpha_fast'] = parameters['alpha_slow']+(1-parameters['alpha_slow'])*parameters['alpha_gap']
            key = tuple(parameters[name] for name in bounds)
            if key not in cache:
                cache[key] = replay(prepared, parameters, config, snapshots)
            candidate = cache[key]
            # Drop large outputs immediately except for local derivatives and
            # one illustrative comparison; cache only a few repeated vectors.
            result = compare_replays(reference, candidate)
            row_metadata = {**row.to_dict(), **parameters}
            rows.append({**row_metadata, 'session': session_index, **result})
            for column in ('coherence', 'origin', 'post_reward_window', 'block_phase', 'sensory_separation'):
                if column not in reference.context:
                    continue
                labels = np.asarray(reference.context[column])
                for value in np.unique(labels):
                    slices.append({**row_metadata, 'session': session_index,
                                   'slice': column, 'level': str(value),
                                   **compare_replays(reference, candidate, labels == value)})
            if row.role == 'local':
                locals_by_name[(row.local_parameter, int(row.local_direction))] = (
                    parameters[row.local_parameter], candidate.probabilities,
                )
            if row.label == detail_candidate and session_index == 0:
                detail = {'reference': reference, 'candidate': candidate,
                          'parameters': parameters}
            print(f'Sensitivity replay: session {session_index+1}/{len(histories)}, '
                  f'candidate {index+1}/{len(candidates)} ({row.label})', flush=True)
            # Only exact duplicates of the baseline/recovered/local vectors
            # benefit from retention; a whole dense grid would exhaust memory.
            if row.role == 'grid':
                cache.pop(key, None)
        derivatives = []
        for name, (low, high) in bounds.items():
            left_x, left_p = locals_by_name[(name, -1)]
            right_x, right_p = locals_by_name[(name, 1)]
            derivatives.append((right_p-left_p)/((right_x-left_x)/(high-low)))
        derivative = np.stack(derivatives, axis=-1)
        weighted = derivative/np.sqrt(np.maximum(reference.probabilities[..., None], 1e-12))
        information += np.einsum('tip,tiq->pq', weighted, weighted)
    eigenvalues, eigenvectors = np.linalg.eigh(information)
    return {
        'family': family, 'summary': pd.DataFrame(rows), 'slices': pd.DataFrame(slices),
        'information': information, 'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors, 'parameter_names': list(bounds), 'detail': detail,
        'runtime_sec': time.perf_counter()-started,
    }


def load_ph_recovery(source_dir):
    source_dir = Path(source_dir)
    results = pd.read_csv(source_dir/'within_family_recovery.csv')
    settings = json.loads((source_dir/'within_family_recovery_config.json').read_text())
    return results, settings


def choose_ph_examples(results, *, association='strong', coherence='vis_0p8_1', regime='fixed_60'):
    """Pick largest/smallest joint parameter errors within one design stratum."""
    subset = results.loc[
        results.association_level.eq(association) & results.coherence_design.eq(coherence)
        & results.reward_regime_label.eq(regime)
    ].copy()
    if subset.empty:
        raise ValueError('No PH fits match the selected association/coherence/regime')
    subset['parameter_error'] = np.hypot(subset.fitted_alpha-subset.true_alpha,
                                        subset.fitted_eta-subset.true_eta)
    selected = pd.DataFrame([subset.loc[subset.parameter_error.idxmin()],
                             subset.loc[subset.parameter_error.idxmax()]])
    selected.insert(0, 'case', ['well_recovered', 'poorly_recovered'])
    return selected.reset_index(drop=True)


def ph_config_for_row(settings, row, condition_profile=None):
    config = copy.deepcopy(settings['base_recovery_config'])
    # Python tuple strings are serialized in the CSV; literal_eval also handles
    # a single-element tuple without guessing its syntax.
    import ast
    levels = tuple(ast.literal_eval(row.coherence_levels)) if isinstance(row.coherence_levels, str) else tuple(row.coherence_levels)
    profile = pd.DataFrame(config['simulator_kwargs']['condition_profile']
                           if condition_profile is None else condition_profile)
    profile = vlrecover.filter_condition_profile(profile, levels)
    ratio = float(settings['association_rate_ratios'][row.association_level])
    association = {'level': row.association_level, 'rate_ratio_at_max_value': ratio,
                   'value_mean': 0., 'value_sd': 1.,
                   **{f'beta_{name}_value': float(np.log(ratio))
                      for name in ('acquisition', 'loss', 'switch')}}
    config.update(association=association, n_sessions=int(row.n_sessions), visibility_levels=levels)
    config['simulator_kwargs'].update(
        condition_profile=profile, target_visibility=float(np.mean(levels)),
        **{key: association[key] for key in ('value_mean', 'value_sd', 'beta_acquisition_value',
                                            'beta_loss_value', 'beta_switch_value')},
    )
    environment = config['simulator_kwargs']['environment_kwargs']
    environment['trial_conditions'] = profile.to_dict('records')
    regime = settings['reward_regimes'][row.reward_regime_label]
    ranges = tuple(tuple(bounds) for bounds in regime['ranges'])
    environment.pop('reward_block_length_ranges', None)
    environment.pop('reward_block_range_probabilities', None)
    if len(ranges) == 1 and ranges[0][0] == ranges[0][1]:
        environment['reward_block_length_range'] = ranges[0]
    else:
        environment.pop('reward_block_length_range', None)
        environment['reward_block_length_ranges'] = ranges
        environment['reward_block_range_probabilities'] = regime['probabilities']
    config['jax_precision'] = settings['jax_precision']
    return config


def run_ph_examples(source_dir, *, n_sessions=1, association='strong',
                    coherence='vis_0p8_1', regime='fixed_60',
                    grid_values=(0, .25, .5, .75, 1), local_fraction=.05,
                    snapshot_stride=120, max_snapshots=600, output_dir=None,
                    condition_profile=None, reuse_saved=True):
    results, settings = load_ph_recovery(source_dir)
    run_settings = {
        'source_dir': str(source_dir), 'n_sessions': n_sessions, 'association': association,
        'coherence': coherence, 'regime': regime, 'grid_values': list(grid_values),
        'local_fraction': local_fraction, 'snapshot_stride': snapshot_stride,
        'max_snapshots': max_snapshots,
        'condition_profile': (None if condition_profile is None else
                              pd.DataFrame(condition_profile).to_dict('records')),
        'source_hash': hashlib.sha256(
            (Path(source_dir)/'within_family_recovery.csv').read_bytes()
            +(Path(source_dir)/'within_family_recovery_config.json').read_bytes()
        ).hexdigest(),
        'schema': 'vl2-belief-sensitivity-v1',
    }
    if output_dir is not None and reuse_saved:
        output = _result_directory(output_dir, run_settings)
        if all((output/name).exists() for name in (
                'well_recovered.joblib', 'poorly_recovered.joblib', 'selected_examples.csv')):
            print('Loading matching sensitivity results:', output, flush=True)
            return load_cases(output)
    examples = choose_ph_examples(results, association=association, coherence=coherence, regime=regime)
    cases = {}
    for _, row in examples.iterrows():
        config = ph_config_for_row(settings, row, condition_profile)
        if not 1 <= int(n_sessions) <= int(row.n_sessions):
            raise ValueError('Replay between 1 and the original number of sessions')
        config['n_sessions'] = int(n_sessions)
        config['compact_recovery_sessions'] = False
        truth = {'alpha': float(row.true_alpha), 'eta': float(row.true_eta)}
        fitted = {'alpha': float(row.fitted_alpha), 'eta': float(row.fitted_eta)}
        started = time.perf_counter()
        histories = vlrecover.simulate_family_sessions(
            'pearce_hall', truth, config, replicate=int(row.replicate),
        )
        simulation_sec = time.perf_counter()-started
        # Keep original generation precision but diagnose replay in float64.
        replay_config = copy.deepcopy(config)
        replay_config['jax_precision'] = 'float64'
        candidates = candidate_table('pearce_hall', truth, fitted, grid_values, local_fraction)
        case = run_case(histories, 'pearce_hall', replay_config, candidates,
                        snapshot_stride=snapshot_stride, max_snapshots=max_snapshots)
        case.update(simulation_sec=simulation_sec, source_row=row.to_dict(),
                    replay_n_sessions=int(n_sessions), reference_parameters=truth,
                    recovered_parameters=fitted)
        cases[row.case] = case
        del histories
    if output_dir is not None:
        saved_directory = save_cases(cases, examples, output_dir, settings=run_settings)
        for case in cases.values():
            case['saved_directory'] = str(saved_directory)
    return cases, examples


def _result_directory(output_dir, settings):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    return Path(output_dir)/digest


def save_cases(cases, examples, output_dir, *, settings):
    import joblib
    output = _result_directory(output_dir, settings)
    output.mkdir(parents=True, exist_ok=True)
    examples.to_csv(output/'selected_examples.csv', index=False)
    for name, case in cases.items():
        case['summary'].to_csv(output/f'{name}_summary.csv', index=False)
        case['slices'].to_csv(output/f'{name}_slices.csv', index=False)
        # Prepared JAX/history arrays are only needed while replaying, not plotting.
        saved = dict(case)
        if saved.get('detail') is not None:
            saved['detail'] = {k: v for k, v in saved['detail'].items() if k != 'prepared'}
        joblib.dump(saved, output/f'{name}.joblib', compress=3)
    (output/'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print('Sensitivity outputs:', output, flush=True)
    return output


def load_cases(output_dir):
    """Load this module's own saved results without simulation/replay."""
    import joblib
    output = Path(output_dir)
    cases = {path.stem: joblib.load(path) for path in sorted(output.glob('*.joblib'))}
    if not cases:
        raise FileNotFoundError(f'No sensitivity results under {output}')
    for case in cases.values():
        case['saved_directory'] = str(output)
    return cases, pd.read_csv(output/'selected_examples.csv')


def plot_pipeline(case):
    import matplotlib.pyplot as plt
    summary = case['summary'].groupby(['label', 'role'], as_index=False).mean(numeric_only=True)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for role, group in summary.groupby('role'):
        axes[0].scatter(group.mean_map_js, group.conditional_kl_per_step, label=role, alpha=.75)
        axes[1].scatter(group.raw_difference_rms, group.probability_rms, label=role, alpha=.75)
    axes[0].set(xlabel='Mean spatial-map JS (nats)', ylabel='Conditional predictive KL / step (nats)',
                title='Do spatial differences reach behavior?')
    axes[1].set(xlabel='Raw value-difference RMS change', ylabel='Outcome probability RMS change',
                title='Value-to-behavior readout')
    axes[0].legend(frameon=False)
    names = case['parameter_names']
    for i, value in enumerate(case['eigenvalues']):
        axes[2].bar(i, max(value, 1e-15))
    axes[2].set(xticks=np.arange(len(names)), xticklabels=[f'mode {i+1}' for i in range(len(names))],
                ylabel='Local conditional sensitivity information', yscale='log',
                title='Weak and strong parameter directions')
    figure.suptitle(case.get('source_row', {}).get('case', case['family']))
    return figure, axes


def plot_profiles(case):
    import matplotlib.pyplot as plt
    table = case['summary'].loc[case['summary'].role.eq('grid')]
    table = table.groupby(case['parameter_names'], as_index=False).agg(
        delta_nll=('delta_nll', 'sum'), mean_map_js=('mean_map_js', 'mean'),
    )
    names = case['parameter_names']
    n_panels = len(names)+(len(names) == 2)
    figure, axes = plt.subplots(1, n_panels, figsize=(5*n_panels, 3.8),
                               constrained_layout=True, squeeze=False)
    for axis, name in zip(axes.ravel(), names):
        profile = table.groupby(name).delta_nll.min()
        axis.plot(profile.index, profile-profile.min(), 'o-')
        axis.axvline(case['reference_parameters'][name], color='green', ls='--', label='generating')
        axis.axvline(case['recovered_parameters'][name], color='tab:orange', ls=':', label='recovered')
        axis.set(xlabel=name, ylabel='NLL minus grid minimum', title='Coarse grid profile')
        axis.legend(frameon=False)
    if len(names) == 2:
        surface = table.pivot(index=names[1], columns=names[0], values='delta_nll')
        mesh = axes.ravel()[-1].pcolormesh(
            surface.columns.to_numpy(), surface.index.to_numpy(),
            surface.to_numpy()-np.nanmin(surface.to_numpy()), shading='nearest',
        )
        axes.ravel()[-1].set(xlabel=names[0], ylabel=names[1], title='Coarse likelihood surface',
                             xlim=(0, 1), ylim=(0, 1))
        figure.colorbar(mesh, ax=axes.ravel()[-1], label='NLL minus tested-grid minimum')
    return figure, axes


def plot_context(case, candidate='recovered'):
    import matplotlib.pyplot as plt
    table = case['slices'].loc[case['slices'].label.eq(candidate)]
    columns = list(table['slice'].unique())
    figure, axes = plt.subplots(2, len(columns), figsize=(4*len(columns), 6),
                               constrained_layout=True, squeeze=False)
    for j, column in enumerate(columns):
        subset = table.loc[table['slice'].eq(column)]
        for i, metric in enumerate(('mean_map_js', 'conditional_kl_per_step')):
            weight = 'n_map_snapshots' if i == 0 else 'n_steps'
            values = []
            levels = sorted(subset.level.unique())
            for level in levels:
                group = subset.loc[subset.level.eq(level)].dropna(subset=[metric])
                values.append(np.average(group[metric], weights=group[weight]) if len(group) else np.nan)
            axes[i, j].bar(np.arange(len(levels)), values)
            axes[i, j].set(xticks=np.arange(len(levels)), xticklabels=levels,
                           ylabel=metric, title=column)
            axes[i, j].tick_params(axis='x', rotation=25)
    return figure, axes


def plot_map_example(case, snapshot=None):
    import matplotlib.pyplot as plt
    detail = case['detail']
    reference, candidate = detail['reference'], detail['candidate']
    differences = np.abs(reference.maps-candidate.maps).sum(axis=1)/2
    index = int(np.argmax(differences)) if snapshot is None else int(snapshot)
    x_grid = np.unique(reference.grid_deg[:, 0])
    y_grid = np.unique(reference.grid_deg[:, 1])
    extent = [reference.grid_deg[:, 0].min(), reference.grid_deg[:, 0].max(),
              reference.grid_deg[:, 1].min(), reference.grid_deg[:, 1].max()]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    maximum = max(reference.maps[index].max(), candidate.maps[index].max())
    for axis, values, title in zip(axes[:2], (reference.maps[index], candidate.maps[index]),
                                   ('Generating parameters', 'Recovered parameters')):
        if len(x_grid)*len(y_grid) == len(reference.grid_deg):
            image = np.full((len(y_grid), len(x_grid)), np.nan)
            image[np.searchsorted(y_grid, reference.grid_deg[:, 1]),
                  np.searchsorted(x_grid, reference.grid_deg[:, 0])] = values
            shown = axis.imshow(image, origin='lower', extent=extent,
                                vmin=0, vmax=maximum, cmap='magma')
        else:
            shown = axis.scatter(reference.grid_deg[:, 0], reference.grid_deg[:, 1],
                                 c=values, vmin=0, vmax=maximum, cmap='magma', s=20)
            axis.set_aspect('equal')
        point = reference.grid_deg[np.argmax(values)]
        axis.plot(*point, '+', color='cyan', ms=12, mew=2)
        step = reference.snapshot_steps[index]
        if 'reward_center_x' in reference.context:
            axis.plot(reference.context['reward_center_x'][step],
                      reference.context['reward_center_y'][step],
                      '+', color='lime', ms=14, mew=2)
        axis.set(xlabel='Horizontal (deg)', ylabel='Vertical (deg)', title=title)
    figure.colorbar(shown, ax=list(axes[:2]), label='Normalized field mass / cell')
    step = reference.snapshot_steps[index]
    trial = reference.context['trial'][step]
    mask = reference.context['trial'] == trial
    time_axis = reference.context['time_in_trial_sec'][mask]
    axes[2].plot(time_axis, reference.delayed_difference[mask], label='generating')
    axes[2].plot(time_axis, candidate.delayed_difference[mask], '--', label='recovered')
    axes[2].axvline(reference.context['time_in_trial_sec'][step], color='black', ls=':')
    axes[2].set(xlabel='Time in trial (s)', ylabel='Delayed value difference',
                title=f'Trial {trial+1}\nLargest sampled map difference')
    axes[2].legend(frameon=False)
    return figure, axes
