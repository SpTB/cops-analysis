"""Small endpoint-replay regression tests; no full PH simulations or real data.

Run with the project venv. If the checkout omits old ignored data-loader
modules, set VSG_DEPENDENCY_DIR to the active notebooks directory. Heavy tests
are explicitly skipped (with an explanation) when JAX/dependencies are absent.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
dependency_directory = os.environ.get('VSG_DEPENDENCY_DIR')
if dependency_directory:
    sys.path.append(dependency_directory)

import vlendpoint_replay as replay


def _heavy(test):
    try:
        vallearn = importlib.import_module('vallearn')
        if vallearn.jax is None:
            raise ImportError('JAX is not installed')
        return vallearn
    except ImportError as error:
        test.skipTest(f'Optional empirical/JAX test unavailable: {error}; set VSG_DEPENDENCY_DIR if needed')


def _grid():
    x, y = np.meshgrid(np.arange(-1., 2.), np.arange(-1., 2.))
    return np.column_stack((x.ravel(), y.ravel()))


class SpatialFieldContractTests(unittest.TestCase):
    def test_center_mass_receives_exactly_one_physical_kernel(self):
        grid = _grid()
        mass = np.zeros((1, len(grid)))
        mass[0, 4] = 1.
        field = replay.center_mass_to_value(grid, mass, .5)
        expected = np.exp(-.5*np.sum(grid*grid, axis=1)/.5**2)
        np.testing.assert_allclose(field[0], expected, atol=1e-14)
        self.assertEqual(field[0, 4], 1.)
        with self.assertRaises(ValueError):
            replay.center_mass_to_value(grid, mass*2, .5)

    def test_direct_values_are_not_renormalized_or_reward_smoothed(self):
        values = np.arange(9., dtype=float)[None, :]+1
        candidate = replay.from_exact_fields(
            label='external', parameters={}, grid_deg=_grid(),
            event_fields=values, events=pd.DataFrame({'event_id': [1]}),
            transition_probabilities=np.array([[.2, .3, .5]]),
            current_state=np.array([0]), following_state=np.array([1]),
            transition_groups=np.array(['session/1']),
        )
        np.testing.assert_array_equal(candidate.event_fields, values)
        self.assertEqual(candidate.metadata['candidate_normalization'], 'none')
        with self.assertRaises(ValueError):
            replay.from_exact_fields(
                label='center', parameters={}, grid_deg=_grid(),
                event_fields=np.ones((1, 9))/9,
                events=pd.DataFrame({'event_id': [1]}),
                transition_probabilities=np.array([[.2, .3, .5]]),
                current_state=np.array([0]), following_state=np.array([1]),
                transition_groups=np.array(['session/1']),
                field_kind='center_probability_mass',
            )

    def test_nine_outcome_soft_posterior_contract(self):
        candidate = replay.from_exact_fields(
            label='empirical', parameters={}, grid_deg=_grid(),
            event_fields=np.ones((1, 9)), events=pd.DataFrame({'event_id': [0]}),
            transition_probabilities=np.full((2, 9), 1/9),
            current_state=np.array([0, 2]), following_state=np.full((2, 9), 1/9),
            transition_groups=np.array(['s/1', 's/2']),
        )
        self.assertEqual(candidate.following_state.shape, (2, 9))
        candidate.following_state[0, 0] = 5
        with self.assertRaises(ValueError):
            candidate.validate()

    def test_gaussian_interval_alignment_matches_empirical_builder(self):
        import vlendpoint_data

        n_trials, n_steps, dt = 2, 80, 1/30
        schedule = replay.gaussian_planning_alignment(
            n_trials, n_steps, dt, .213, event_stride=12, max_events=10,
        )
        events = pd.DataFrame([
            dict(trial=trial, onset_sec=step*dt, latency_ms=213.)
            for trial, step, _, _ in schedule
        ])
        steps = pd.DataFrame({
            'trial': np.repeat(np.arange(n_trials), n_steps),
            'gaze_t_rel_sec': np.tile(np.arange(n_steps)*dt, n_trials),
        })
        empirical = vlendpoint_data.build_event_alignment(steps, events)
        for (trial, step, indices, weights), alignment in zip(schedule, empirical):
            self.assertTrue(alignment['valid'])
            np.testing.assert_array_equal(indices, alignment['indices'])
            np.testing.assert_allclose(weights, alignment['weights'], atol=1e-12)
            self.assertTrue(np.all(indices//n_steps == trial))
            self.assertTrue(np.all(indices % n_steps < step))


class ExactEmpiricalRWTests(unittest.TestCase):
    def test_optional_hook_preserves_values_and_is_future_reward_invariant(self):
        vallearn = _heavy(self)
        jnp = vallearn.jnp
        n = 5
        arrays = {}
        for key in ('left_x', 'left_y', 'right_x', 'right_y',
                    'evidence_left_x', 'evidence_left_y',
                    'evidence_right_x', 'evidence_right_y'):
            arrays[key] = jnp.tile(jnp.asarray([.2, .6, .2]), (n, 1))
        for key in ('left_valid', 'right_valid', 'evidence_left_valid', 'evidence_right_valid'):
            arrays[key] = jnp.ones(n, dtype=jnp.bool_)
        arrays.update(
            evidence_p_left=jnp.ones(n), evidence_p_right=jnp.zeros(n),
            trial_start=jnp.asarray([True, False, False, False, False]),
            onset=jnp.arange(n)*.1, offset=(jnp.arange(n)+1)*.1,
            event_times_padded=(jnp.arange(n)*.1+.05)[:, None],
            event_counts=jnp.asarray([0, 0, 0, 1, 0]), event_rate=jnp.ones(n)*.5,
        )
        initial = jnp.ones((3, 3))
        arguments = (jnp.asarray([.5, .1]), arrays, initial, jnp.asarray(10.), .9, .25)
        standard = vallearn._rw_value_scan_jax(*arguments)
        values, snapshots = vallearn._rw_value_scan_jax(
            *arguments, snapshot_indices=jnp.asarray([0, 2, 3, 4]),
        )
        np.testing.assert_array_equal(standard, values)
        np.testing.assert_array_equal(snapshots[0], initial)
        changed = dict(arrays)
        changed['event_counts'] = jnp.asarray([0, 0, 0, 0, 0])
        _, no_reward = vallearn._rw_value_scan_jax(
            arguments[0], changed, *arguments[2:],
            snapshot_indices=jnp.asarray([0, 2, 3, 4]),
        )
        np.testing.assert_array_equal(snapshots[:3], no_reward[:3])
        self.assertFalse(np.array_equal(snapshots[3], no_reward[3]))

    def test_empirical_prepare_and_training_only_transition_refit(self):
        _heavy(self)
        session, raw_events = _small_empirical_session()
        example = replay.prepare_empirical_rw_endpoint_example(
            session, raw_events=raw_events, learning_rate_pairs=((.25, 0.), (.5, 0.)),
            grid_shape=7, refractory_period_sec=.25,
        )
        self.assertEqual(len(example['events']), 9)
        self.assertEqual(len(example['candidates']), 2)
        candidate = example['candidates'][0]
        self.assertEqual(candidate.event_fields.shape, (9, 49))
        self.assertTrue(candidate.metadata['transition_requires_refit'])
        self.assertEqual(candidate.following_state.shape[1], 9)
        train = np.asarray([group.endswith('/1') or group.endswith('/2')
                            for group in candidate.transition_groups])
        fit = replay.refit_empirical_transition(candidate, train, maxiter=2)
        np.testing.assert_allclose(fit['probabilities'].sum(axis=1), 1.)
        frame = candidate.metadata['ideal_frame']
        train_values = np.concatenate((
            frame.latency_aligned_value_left.to_numpy(),
            frame.latency_aligned_value_right.to_numpy(),
        ))[np.tile(train, 2)]
        self.assertAlmostEqual(fit['value_mean'], train_values.mean())
        self.assertEqual(fit['n_training_rows'], train.sum())
        # A deliberately tiny optimizer budget need not converge; failures are
        # surfaced explicitly and are not disguised as successful recovery.
        self.assertIn('optimizer_success', fit)
        import vlendpoint

        with self.assertRaisesRegex(ValueError, 'transition_refitter'):
            vlendpoint.cross_validate_endpoints(
                example['events'], example['candidates'], n_folds=3,
                n_bootstrap=2, maxiter=2,
            )
        fitted = vlendpoint.cross_validate_endpoints(
            example['events'], example['candidates'], n_folds=3,
            baseline_kwargs={'minimum_training_events': 5},
            transition_refitter=lambda item, selected: replay.refit_empirical_transition(
                item, selected, maxiter=2,
            ), n_bootstrap=2, maxiter=2,
        )
        self.assertEqual(len(fitted['parameters']), 6)
        self.assertEqual(len(fitted['predictions']), 18)
        self.assertTrue(np.all(np.isfinite(fitted['parameters'].heldout_transition_nll)))
        self.assertEqual(fitted['config']['transition_parameters'], 'refitted on training folds')


def _small_empirical_session():
    rows, raw_events = [], []
    probabilities = [.8, .1, .1]
    for trial in range(1, 4):
        for step in range(60):
            time = step/30
            onset = trial*3+time
            row = dict(
                trial=trial, step=step, step_onset_abs=onset, step_offset_abs=onset+1/30,
                gaze_t_rel_sec=time, gaze_x_px=50+np.sin(time), gaze_y_px=50.,
                t_left_x_px=40+2*np.sin(time), t_left_y_px=45.,
                t_right_x_px=60., t_right_y_px=55., reward_sigma_px=35., reward_sigma_deg=3.5,
                reward_center_x_px=55., reward_center_y_px=55., reward_threshold=250.,
                reward_radius_px=30., gauss_scalar=10., dense_reward_sample_rate_hz=30.,
                sensory_sd_TLeft_deg=.8, sensory_sd_TRight_deg=1.,
                sm3_sensorimotor_latency_ms=200., background_noise=1., target_visibility=.8,
                choice_p_left=.8, choice_p_right=.1, choice_p_nontracking=.1,
            )
            for origin, name_origin in enumerate('LRN'):
                for destination, name_destination in enumerate('LRN'):
                    row['choice_xi_'+name_origin+name_destination] = (
                        probabilities[origin]*probabilities[destination]
                    )
            rows.append(row)
        for time in (.6, 1.1, 1.6):
            raw_events.append(dict(trial=trial, onset_sec=time, offset_sec=time+.04,
                                   start_x_deg=5., start_y_deg=5., endpoint_x_deg=5.2,
                                   endpoint_y_deg=5.1, gaze_complete=True))
    session = dict(
        ex=SimpleNamespace(setup=SimpleNamespace(screenRect=np.array([0, 0, 100, 100]))),
        steps=pd.DataFrame(rows), events=pd.DataFrame(columns=['trial', 'step', 'reward_time_abs']),
        session_id='emp_s1', predictor_state_estimate='filtered', outcome_state_estimate='smoothed',
    )
    return session, pd.DataFrame(raw_events)


if __name__ == '__main__':
    unittest.main(verbosity=2)
