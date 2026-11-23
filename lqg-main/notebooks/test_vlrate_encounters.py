"""Geometry selection, eligibility timing and immutable-history audit tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import vlrecover
import vlsim
import vlrate_encounters as audit
import vlph_dynamics as dynamics
from test_vlrate_jax import rate_config
from test_vlph_trace import tiny_prepared
import vlrate


class EncounterSelectionTests(unittest.TestCase):
    def fixture(self):
        n_trials, n_steps = 8, 10
        states = np.zeros(n_trials*n_steps, int)
        mean = np.broadcast_to(np.array([[-6., 0.], [6., 0.]]), (len(states), 2, 2)).copy()
        prepared = dict(n_intervals=np.asarray(n_steps), dt=np.asarray(.1),
            current_state=states, sensory_mean=mean, cue_sd=np.full((len(states), 2), .7))
        schedule = dict(reward_block_start_trial_zero_based=np.array([0, 4]),
            reward_block_index=np.repeat([0, 1], 4), reward_centers_deg=np.array([[-6., 0.], [6., 0.]]),
            target_position_deg=mean.reshape(n_trials, n_steps, 2, 2),
            target_visibility=np.full(n_trials, .9), parameters=dict(reward_sigma_deg=3.5))
        trace = dict(eligible_duration_sec=np.full(len(states), .1), has_reward=np.zeros(len(states), bool))
        return prepared, schedule, trace

    def test_visits_independent_of_rewards_and_respect_trials_states_refractory(self):
        prepared, schedule, trace = self.fixture()
        trace['eligible_duration_sec'][40:50] = 0.
        prepared['current_state'][52:54] = 2
        visits, coverage = audit.select_visits(prepared, schedule, trace,
            radii=(2.,), window_trials=2)
        self.assertTrue((visits.site == 'old').all())
        self.assertFalse((visits.start_index == 40).any())
        early = visits.loc[visits.phase == 'early']
        self.assertEqual(list(early.start_index), [50, 54])
        self.assertEqual(list(early.stop_index), [52, 60])
        altered = copy.deepcopy(trace)
        altered['has_reward'][::3] = True
        other, _ = audit.select_visits(prepared, schedule, altered, radii=(2.,), window_trials=2)
        pd.testing.assert_frame_equal(visits.drop(columns='n_rewards'), other.drop(columns='n_rewards'))
        self.assertGreater(other.n_rewards.sum(), 0)
        self.assertEqual(len(coverage), 6)
        self.assertTrue(all((visits.start_index//10) == ((visits.stop_index-1)//10)))

    def test_overlap_is_not_called_diagnostic(self):
        prepared, schedule, trace = self.fixture()
        schedule['reward_centers_deg'][:] = np.array([[-1., 0.], [1., 0.]])
        prepared['sensory_mean'][:] = 0.
        visits, coverage = audit.select_visits(prepared, schedule, trace,
            radii=(3.5,), window_trials=2)
        self.assertTrue(visits.empty)
        self.assertEqual(coverage.n_visits.sum(), 0)

    def test_stable_matching_is_geometry_only_without_replacement(self):
        rows = [dict(visit_id=i, block=1, site='old', radius_deg=2., coherence=.9,
                    phase=phase, start_index=i*10, distance_deg=distance, duration_sec=.5)
                for i, (phase, distance) in enumerate([('early', .5), ('early', .7), ('stable', .6)])]
        result = audit.matched_visits(pd.DataFrame(rows))
        self.assertEqual(len(result), 1)
        self.assertEqual(result.stable_visit_id.iloc[0], 2)


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class EligibilityAndEndToEndTests(unittest.TestCase):
    def test_eligibility_moments_match_public_trace_including_n_and_deadtime(self):
        for mode in ('legacy', 'rate_local', 'rate_shared'):
            arrays = tiny_prepared()
            arrays.update(vlrate.prepared_metadata(arrays['grid'], dict(associative_update=mode)))
            trace = vlrecover.associative_internal_trace('pearce_hall', dict(alpha=.3, eta=.5), arrays)
            center, parity = audit.eligibility_centroids(arrays, trace)
            self.assertLess(parity, 1e-12)
            self.assertTrue(np.all(np.isfinite(center)))
            self.assertEqual(center.shape, (len(arrays['current_state']), 2))

    def test_tiny_full_audit_reconstructs_geometry_but_never_behavior(self):
        config = rate_config('legacy', n_trials=6, trial_duration_sec=.4)
        config['simulator_kwargs']['environment_kwargs']['reward_block_length_range'] = (3, 3)
        config['simulator_kwargs']['environment_kwargs']['geometry'] = vlsim.cops_task_geometry()
        config['simulator_kwargs']['value_difference_scale'] = config['replay_kwargs']['rw_value_difference_scale']
        config['simulator_kwargs']['environment_kwargs']['reward_threshold_points'] = 20.
        history = vlrecover._simulate_one_associative_session_jax('pearce_hall',
            dict(alpha=.5, eta=.5), config['simulator_kwargs'])
        prepared = vlrecover._prepare_associative_jax_session(history, config)
        delta, trace = dynamics._trace(dict(alpha=.5, eta=.5), prepared)
        anchors = dynamics.evidence_anchors(history, trace)
        # Use a broad site radius and no field-contrast filter just for tiny
        # selection coverage. Production uses prespecified 2/3.5 deg and .25.
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source/'settings.json').write_text(json.dumps(dict(design=config), default=lambda value: value.tolist()))
            joblib.dump(dict(history=history, truth_delta=delta, anchors=anchors),
                        source/'alpha_0.5_eta_0.5_rep_00.joblib')
            original_states = history['state_simulation']['states'].copy()
            original_events = history['environment']['reward_event_count'].copy()
            with patch.object(vlrecover, 'simulate_family_sessions', side_effect=AssertionError('No behavior simulation')), \
                 patch.object(vlrecover, '_simulate_one_associative_session_jax', side_effect=AssertionError('No behavior simulation')):
                result = audit.analyze_history(source, updates=('rate_shared',), eta_levels=(.1, .5, 1.),
                    radii=(30.,), window_trials=2, minimum_field_contrast=0.,
                    minimum_visit_sec=0., minimum_eligible_sec=.001)
            self.assertGreater(len(result['visits']), 0)
            self.assertEqual(len(result['timings']), 1)
            self.assertLess(result['timings'].sensory_mean_error.max(), 1e-12)
            self.assertLess(result['timings'].generating_delta_parity.max(), 1e-12)
            self.assertIn('end_last_pre_step', result['probes'].edge.unique())
            np.testing.assert_array_equal(history['state_simulation']['states'], original_states)
            np.testing.assert_array_equal(history['environment']['reward_event_count'], original_events)
            reference = result['probes'].loc[result['probes'].eta == .5]
            np.testing.assert_allclose(reference.map_js_reference, 0, atol=1e-15)


if __name__ == '__main__':
    unittest.main()
