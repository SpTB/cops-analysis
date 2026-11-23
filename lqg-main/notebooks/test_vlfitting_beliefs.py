"""Common-value and exact spatial-replay contracts for current notebooks."""
from types import SimpleNamespace as NS
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import rewlearn
import vlfitting_beliefs as beliefs
import vlfitting_learners as learners
from test_vlfitting_learners import fixture


def session_fixture():
    session = fixture()
    session['ex'] = NS(setup=NS(screenRect=np.array([-10., -10., 10., 10.])),
        exp=NS(CoPs=NS(ctl=NS(reward_type='mult', independent_accumulation=0))))
    steps = session['steps']
    for key, value in dict(reward_sigma_px=1., reward_sigma_deg=1., reward_radius_px=3.,
            reward_threshold=8., gauss_scalar=4., dense_reward_sample_rate_hz=30.,
            reward_center_x_px=3., reward_center_y_px=-2.).items():
        steps[key] = value
    return session


def history_fixture(session=None, **kwargs):
    session = session_fixture() if session is None else session
    return learners.prepare_history(session, grid_shape=7,
        sensory_representation='provided', **kwargs)


PARAMETERS = {
    'no_learning': {'alpha': 0.}, 'positive_evidence': {'alpha': 2.},
    'rescorla_wagner': {'alpha': 2.}, 'pearce_hall': {'alpha': 2., 'eta': .7},
    'dual_timescale': {'alpha_slow': .5, 'alpha_fast': 3., 'fast_weight': .4},
}


class BeliefContracts(unittest.TestCase):
    @staticmethod
    def inspector_fit(model='rescorla_wagner', **parameters):
        return dict(config=dict(models=[model], grid_shape=7,
            sensory_representation='provided', value_scaling='uniform_density'),
            fold_parameters=pd.DataFrame([dict(model=model, fold=1, **parameters)]))

    def test_common_prior_matches_current_gaussian_preparation_exactly(self):
        changed = history_fixture()
        changed['_jax_arrays'] = 'obsolete'
        changed['_jax_arrays_signature'] = 'obsolete'
        expected = history_fixture(prior_type='gaussian', prior_sd_deg=12.)
        beliefs.initialize_history_prior(changed, 12.)
        np.testing.assert_array_equal(changed['initial_shape'], expected['initial_shape'])
        self.assertNotIn('_jax_arrays', changed)
        self.assertNotIn('_jax_arrays_signature', changed)
        beliefs.initialize_history_prior(changed, None)
        np.testing.assert_array_equal(changed['initial_shape'], np.full(49, .5))

    def test_trial_only_snapshots_preserve_full_replay_and_trial_start_maps(self):
        session, history = session_fixture(), history_fixture()
        for family in ('rescorla_wagner', 'pearce_hall', 'dual_timescale'):
            with self.subTest(family=family):
                full = beliefs._snapshot_model(session, history, family, PARAMETERS[family])
                compact = beliefs._snapshot_model(session, history, family, PARAMETERS[family],
                    store_reward_event_snapshots=False)
                np.testing.assert_array_equal(full['snapshot_beliefs'], compact['snapshot_beliefs'])
                np.testing.assert_array_equal(full['steps'].belief_value_left, compact['steps'].belief_value_left)
                zeros = full['reward_event_snapshots'].event_in_trial.eq(0)
                np.testing.assert_array_equal(full['reward_event_snapshot_beliefs'][zeros],
                    compact['reward_event_snapshot_beliefs'])
                self.assertTrue(compact['reward_event_snapshots'].event_in_trial.eq(0).all())

    def test_ideal_trial_only_snapshots_preserve_observer_and_start_posteriors(self):
        session, history = session_fixture(), history_fixture()
        full = beliefs.prepare_ideal_reference(session, history, store_snapshots=True)
        compact = beliefs.prepare_ideal_reference(session, history, store_snapshots=True,
            store_reward_event_snapshots=False)
        np.testing.assert_array_equal(full['values'], compact['values'])
        first, second = full['inspector_model'], compact['inspector_model']
        np.testing.assert_array_equal(first['snapshot_beliefs'], second['snapshot_beliefs'])
        zeros = first['reward_event_snapshots'].event_in_trial.eq(0)
        np.testing.assert_allclose(first['reward_event_snapshot_beliefs'][zeros],
            second['reward_event_snapshot_beliefs'], atol=1e-16, rtol=1e-14)

    def test_legacy_stream_hook_does_not_change_observer_equations(self):
        session = session_fixture()
        args = (session['ex'], session['steps'], session['events'])
        original = rewlearn.build_ideal_reward_belief(*args, grid_shape=7,
            store_reward_event_snapshots=True)
        observations = []
        streamed = rewlearn.build_ideal_reward_belief(*args, grid_shape=7,
            store_reward_event_snapshots=True,
            step_belief_consumer=lambda row, belief: observations.append(belief.copy()))
        for key in ('steps', 'events', 'snapshots', 'reward_event_snapshots'):
            pd.testing.assert_frame_equal(original[key], streamed[key])
        for key in ('prior', 'snapshot_beliefs', 'reward_event_snapshot_beliefs'):
            np.testing.assert_array_equal(original[key], streamed[key])
        self.assertEqual(len(observations), len(session['steps']))
        compact = rewlearn.build_ideal_reward_belief(*args, grid_shape=7,
            store_step_rows=False, store_reward_event_snapshots=True)
        self.assertTrue(compact['steps'].empty)
        np.testing.assert_array_equal(compact['snapshot_beliefs'], original['snapshot_beliefs'])

    def test_explicit_axes_and_uniform_prior_are_exact(self):
        session, history = session_fixture(), history_fixture()
        axis = history['axis']
        result = rewlearn.build_ideal_reward_belief(session['ex'], session['steps'],
            session['events'], grid_shape=7, prior_sd_deg=None, grid_axes_px=(axis, axis))
        np.testing.assert_array_equal(result['x_axis_px'], axis)
        np.testing.assert_array_equal(result['prior'], np.ones((7, 7))/49)
        with self.assertRaisesRegex(ValueError, 'grid_axes_px'):
            rewlearn.build_ideal_reward_belief(session['ex'], session['steps'],
                session['events'], grid_shape=7, grid_axes_px=(axis[::-1], axis))

    def test_ideal_reference_equals_explicit_reward_field_sensory_overlap(self):
        session, history = session_fixture(), history_fixture()
        beliefs.initialize_history_prior(history, 12.)
        history['value_scale'] = 1/(history['grid_cell_area']*49)
        result = beliefs.prepare_ideal_reference(session, history, store_snapshots=True)
        posterior = []
        rewlearn.build_ideal_reward_belief(session['ex'], session['steps'], session['events'],
            grid_shape=7, grid_axes_px=beliefs._axes_px(history),
            step_belief_consumer=lambda row, belief: posterior.append(belief.copy()))
        axis = history['axis']
        gaussian = np.exp(-.5*(axis[:, None]-axis[None, :])**2)
        expected = []
        for i, belief in enumerate(posterior):
            field = gaussian @ belief @ gaussian.T
            field /= field.sum()
            j = history['inverse_order'][i]
            kernel = (history['factor_y'][j].T[:, None, :]
                * history['factor_x'][j].T[None, :, :]).reshape(-1, 2)
            expected.append(field.ravel() @ kernel*history['readout_scale']/history['value_scale'])
        np.testing.assert_allclose(result['values'], expected, rtol=2e-14, atol=2e-14)
        self.assertEqual(result['inspector_model']['parameters']['spatial_field_kind'], 'center_belief')
        self.assertFalse(result['inspector_model']['reward_event_snapshots'].empty)

    def test_reference_is_causal_and_does_not_use_true_center_metadata(self):
        session = session_fixture()
        history = history_fixture(session)
        first = beliefs.prepare_ideal_reference(session, history)
        session['steps'][['reward_center_x_px', 'reward_center_y_px']] += 100.
        second = beliefs.prepare_ideal_reference(session, history)
        np.testing.assert_array_equal(first['values'], second['values'])
        session['events'].loc[session['events'].index[-1], 'reward_time_abs'] += .01
        changed = beliefs.prepare_ideal_reference(session, history)
        np.testing.assert_array_equal(first['values'][:75], changed['values'][:75])

    def test_virtual_rows_preserve_every_original_prediction_for_all_families(self):
        session = session_fixture()
        # Exercise releases at onset, offset and multiple releases in one row.
        session['events'] = pd.concat([session['events'], pd.DataFrame([
            dict(trial=1, step=1, reward_time_abs=0.),
            dict(trial=1, step=1, reward_time_abs=.1),
            dict(trial=1, step=15, reward_time_abs=1.41),
            dict(trial=1, step=15, reward_time_abs=1.49),
        ])], ignore_index=True)
        history = history_fixture(session)
        beliefs.initialize_history_prior(history, 12.)
        virtual, metadata, first_rows = beliefs._virtual_snapshot_history(session, history)
        for family, parameters in PARAMETERS.items():
            with self.subTest(family=family):
                original = learners.replay_values(family, parameters, history)
                extended, maps = learners.replay_values(family, parameters, virtual,
                    snapshot_indices={index for index, _, _ in metadata})
                np.testing.assert_allclose(extended[first_rows], original, rtol=1e-14, atol=1e-14)
                self.assertEqual(len([row for _, kind, row in metadata if kind == 'event' and row['event_in_trial'] > 0]), 2*len(session['events']))
                initial = next(index for index, kind, row in metadata if kind == 'trial' and row['phase'] == 'initial')
                np.testing.assert_allclose(maps[initial], history['initial_shape']/history['initial_shape'].sum())

    def test_virtual_rows_preserve_censored_intervals_and_refractory_behavior(self):
        session = session_fixture()
        history = history_fixture(session)
        history['learning_interval_observed'][10:25] = False
        for family, parameters in PARAMETERS.items():
            with self.subTest(family=family):
                original = learners.replay_values(family, parameters, history)
                virtual, metadata, first_rows = beliefs._virtual_snapshot_history(session, history)
                extended = learners.replay_values(family, parameters, virtual)
                np.testing.assert_allclose(extended[first_rows], original, rtol=1e-14, atol=1e-14)

    def test_reward_maps_are_exactly_before_and_after_the_release_update(self):
        session = session_fixture()
        session['steps'] = session['steps'].iloc[:1].copy()
        session['sensory_mean_deg'] = session['sensory_mean_deg'][:1]
        session['sensory_sd_deg'] = session['sensory_sd_deg'][:1]
        session['events'] = pd.DataFrame([dict(trial=1, step=1, reward_time_abs=.05)])
        history = history_fixture(session)
        beliefs.initialize_history_prior(history, 12.)
        model = beliefs._snapshot_model(session, history, 'rescorla_wagner', {'alpha': 2.})
        fx, fy = history['factor_x'][0], history['factor_y'][0]
        kernels = (fy.T[:, None, :]*fx.T[None, :, :]).reshape(-1, 2)
        cue = kernels @ history['probabilities'][0]
        trace = (1-np.exp(-.05/history['eligibility_tau']))*cue*history['credit_scale']
        initial = history['initial_shape']
        before = np.clip(initial-2*trace*float(cue @ initial)*.05, 1e-9, history['maximum_rate'])
        after = np.clip(before+2*trace, 1e-9, history['maximum_rate'])
        events = model['reward_event_snapshots']
        for phase, expected in [('pre_reward', before), ('post_reward', after)]:
            row = events.index[events.event_in_trial.eq(1) & events.phase.eq(phase)][0]
            np.testing.assert_allclose(model['reward_event_snapshot_beliefs'][row].ravel(),
                expected/expected.sum(), rtol=1e-14, atol=1e-14)

    def test_snapshot_models_use_current_fitted_parameters_and_common_prior(self):
        session = session_fixture()
        rows = [dict(model=model, fold=1, **parameters) for model, parameters in PARAMETERS.items()]
        rows.append(dict(model='ideal_observer', fold=1))
        fitted = dict(config=dict(models=['no_learning', 'ideal_observer', 'positive_evidence',
            'rescorla_wagner', 'pearce_hall', 'dual_timescale'], grid_shape=7,
            sensory_representation='provided', prior_sd_deg=12., value_scaling='uniform_density'),
            fold_parameters=pd.DataFrame(rows))
        models = beliefs.build_value_inspector_models(session, fitted)
        self.assertEqual(tuple(models), ('No learning', 'Perfect learner', 'Positive evidence',
            'RW', 'PH (reward-triggered)', 'Dual timescale'))
        for label, model in models.items():
            self.assertEqual(model['snapshot_beliefs'].shape, (3, 7, 7))
            self.assertEqual(model['reward_event_snapshot_beliefs'].shape, (20, 7, 7))
            np.testing.assert_allclose(model['snapshot_beliefs'][0], models['No learning']['snapshot_beliefs'][0], rtol=1e-14)
        self.assertEqual(models['RW']['parameters']['alpha'], 2.)
        self.assertEqual(models['PH (reward-triggered)']['parameters']['eta'], .7)
        self.assertEqual(models['Dual timescale']['parameters']['alpha_fast'], 3.)

    def test_inspector_filters_animal_parameters_and_accepts_one_model_string(self):
        session = session_fixture()
        session['animal'] = 'lychee'
        fitted = dict(config=dict(models=['rescorla_wagner'], grid_shape=7,
            sensory_representation='provided', value_scaling='uniform_density'),
            fold_parameters=pd.DataFrame([
                dict(model='rescorla_wagner', animal='lychee', fold=1, alpha=1.),
                dict(model='rescorla_wagner', animal='kaki', fold=1, alpha=5.)]))
        models = beliefs.build_value_inspector_models(session, fitted, models='rescorla_wagner')
        self.assertEqual(tuple(models), ('RW',))
        self.assertEqual(models['RW']['parameters']['alpha'], 1.)
        np.testing.assert_array_equal(models['RW']['prior'], np.ones((7, 7))/49)

    def test_injected_learner_owns_both_preparation_and_snapshot_replay(self):
        session = session_fixture()
        calls = []
        def prepare(*args, **kwargs):
            calls.append('prepare')
            return learners.prepare_history(*args, **kwargs)
        def replay(*args, **kwargs):
            calls.append('replay')
            return learners.replay_values(*args, **kwargs)
        module = NS(prepare_history=prepare, replay_values=replay)
        model = beliefs.build_value_inspector_models(session,
            self.inspector_fit(alpha=2.), learner_module=module)['RW']
        self.assertEqual(calls, ['prepare', 'replay'])
        self.assertEqual(model['parameters']['alpha'], 2.)

    def test_frozen_history_prior_scaling_and_censoring_are_reused_without_mutation(self):
        session = session_fixture()
        history = history_fixture(session)
        history['initial_shape'] = np.linspace(.1, 1., 49)
        history['value_scale'] = 17.
        history['learning_interval_observed'][3:9] = False
        history['_jax_arrays'] = 'must remain untouched'
        before = copy.deepcopy(history)
        def no_preparation(*args, **kwargs):
            self.fail('Frozen history must not be prepared again')
        module = NS(prepare_history=no_preparation, replay_values=learners.replay_values)
        fit = self.inspector_fit(alpha=2.)
        fit['config']['missing_history_policy'] = 'pause'
        fit['history_coverage'] = pd.DataFrame([dict(session_id='frozen', missing_history_trials=[1])])
        session['session_id'] = 'frozen'
        actual = beliefs.build_value_inspector_models(session, fit,
            learner_module=module, prepared_history=history)['RW']
        expected = beliefs._snapshot_model(session, history, 'rescorla_wagner', {'alpha':2.},
            learner_module=module)
        np.testing.assert_array_equal(actual['prior'].ravel(), before['initial_shape']/before['initial_shape'].sum())
        np.testing.assert_array_equal(actual['snapshot_beliefs'], expected['snapshot_beliefs'])
        np.testing.assert_array_equal(actual['steps'].belief_value_left, expected['steps'].belief_value_left)
        self.assertEqual(actual['parameters']['value_scale'], 17.)
        self.assertEqual(history['_jax_arrays'], 'must remain untouched')
        for key, value in before.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(history[key], value)
            elif isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(history[key], value)

    def test_frozen_history_rejects_wrong_clocks_rewards_grid_and_physical_identity(self):
        session = session_fixture()
        session['session_id'] = 'correct'
        fitted = self.inspector_fit(alpha=2.)
        for kind in ('clocks', 'rewards', 'grid', 'identity', 'order'):
            with self.subTest(kind=kind):
                history = history_fixture(session)
                if kind == 'clocks':
                    history['onset'][0] += .001
                elif kind == 'rewards':
                    history['event_count'][:] = 0
                elif kind == 'grid':
                    history['axis'][1] = history['axis'][0]
                elif kind == 'identity':
                    history['coverage']['session_id'] = 'different'
                else:
                    history['order'] = history['order'].copy()
                    history['order'][1] = history['order'][0]
                with self.assertRaisesRegex(ValueError, 'prepared_history'):
                    beliefs.build_value_inspector_models(session, fitted, prepared_history=history)

    def test_frozen_dt_eight_gain_and_point_one_weight_use_the_injected_recurrence(self):
        source = Path(__file__).resolve().parents[3]/'artifacts/vl2_empirical_all_20261102/src/vlfitting_learners.py'
        if not source.is_file():
            self.skipTest('Frozen six-model cluster package is not present in this checkout')
        spec = importlib.util.spec_from_file_location('_inspector_test_frozen_learners', source)
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)
        session = session_fixture()
        history = history_fixture(session)
        parameters = dict(alpha_slow=.4, alpha_fast=8., fast_weight=.1)
        fit = self.inspector_fit('dual_timescale', **parameters)
        actual = beliefs.build_value_inspector_models(session, fit,
            learner_module=frozen, prepared_history=history)['Dual timescale']
        expected = frozen.replay_values('dual_timescale', parameters, history, engine='numpy')
        np.testing.assert_allclose(actual['steps'][['belief_value_left', 'belief_value_right']],
            expected, rtol=1e-13, atol=1e-13)
        self.assertEqual(actual['parameters']['alpha_fast'], 8.)
        self.assertEqual(actual['parameters']['fast_weight'], .1)

    def test_injected_ideal_builder_is_used_for_the_current_widget_adapter(self):
        session = session_fixture()
        calls = []
        def frozen_builder(*args, **kwargs):
            calls.append(kwargs.get('grid_shape'))
            return rewlearn.build_ideal_reward_belief(*args, **kwargs)
        fit = self.inspector_fit('ideal_observer')
        model = beliefs.build_value_inspector_models(session, fit,
            reward_belief_builder=frozen_builder)['Perfect learner']
        self.assertEqual(calls, [7])
        self.assertEqual(model['name'], 'ideal_observer')

    def test_legacy_plotters_accept_current_models_and_event_maps(self):
        import vallearn
        import matplotlib.pyplot as plt
        session, history = session_fixture(), history_fixture()
        model = beliefs._snapshot_model(session, history, 'pearce_hall', PARAMETERS['pearce_hall'])
        figure, _ = vallearn.plot_value_trial_belief_inspector(session, model, 1)
        plt.close(figure)
        figure, _ = vallearn.plot_value_reward_event_inspector(session, model, 1, 1, 'post_reward')
        plt.close(figure)

    def test_trial_specific_plot_wrappers_preserve_history_and_center_markers(self):
        import matplotlib.pyplot as plt
        session = session_fixture()
        session['steps'].loc[session['steps'].trial.eq(2),
            ['reward_center_x_px', 'reward_center_y_px']] = [-4., 5.]
        coordinates = ['gaze_x_px', 'gaze_y_px', 't_left_x_px', 't_left_y_px',
            't_right_x_px', 't_right_y_px']
        session['events'] = session['events'].merge(
            session['steps'][['trial', 'step']+coordinates], on=['trial', 'step'])
        original_steps = session['steps'].copy(deep=True)
        original_events = session['events'].copy(deep=True)
        model = beliefs._snapshot_model(session, history_fixture(session),
            'pearce_hall', PARAMETERS['pearce_hall'])
        model['true_center_px'] = np.array([3., -2.])
        for trial, expected in [(0, [3., -2.]), (1, [3., -2.]), (2, [-4., 5.])]:
            figure, axes = beliefs.plot_value_trial_belief_inspector(
                session, model, trial, show_rewarded_locations=True)
            marker = next(line for line in axes[0].lines if line.get_label() == 'true center')
            np.testing.assert_array_equal([marker.get_xdata()[0], marker.get_ydata()[0]], expected)
            if trial == 2:
                # The overlay still contains rewards from BOTH trials.
                overlay = next(collection for collection in axes[0].collections
                    if collection.get_label().startswith('rewarded target locations'))
                self.assertEqual(len(overlay.get_offsets()), len(original_events))
            plt.close(figure)
        figure, axes = beliefs.plot_value_reward_event_inspector(session, model, 2, 1, 'post_reward')
        marker = next(line for line in axes[0].lines if line.get_label() == 'true center')
        np.testing.assert_array_equal([marker.get_xdata()[0], marker.get_ydata()[0]], [-4., 5.])
        plt.close(figure)
        pd.testing.assert_frame_equal(session['steps'], original_steps)
        pd.testing.assert_frame_equal(session['events'], original_events)
        np.testing.assert_array_equal(model['true_center_px'], [3., -2.])

    def test_single_center_plot_wrapper_retains_stale_model_center_validation(self):
        session = session_fixture()
        model = beliefs._snapshot_model(session, history_fixture(session),
            'pearce_hall', PARAMETERS['pearce_hall'])
        model['true_center_px'] = np.array([100., 100.])
        with self.assertRaisesRegex(ValueError, "reward center does not match"):
            beliefs.plot_value_trial_belief_inspector(session, model, 1)


if __name__ == '__main__':
    unittest.main()
