"""Contracts for arbitrary-onset alignment and shared recovery scoring."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import vlfamily_recovery as family
import vlsaccade_recovery as recovery
import vlendpoint_likelihood as spatial


class AlignmentTests(unittest.TestCase):
    def test_resume_identity_ignores_calibration_timing_but_not_scientific_profile(self):
        def fake_recovery(config, profile, **task):
            decisions = pd.DataFrame([dict(objective='transitions', observation_budget='empirical_count', correct=True, unique_winner=True,
                nll_margin_best_wrong_minus_true=.1)])
            return dict(**{name: decisions.copy() for name in ('decisions', 'selections', 'scores')},
                **{name: task[name] for name in ('generating_family', 'generating_alpha', 'replicate')},
                n_endpoints=2, max_truth_replay_error=0., events=pd.DataFrame(), trials=pd.DataFrame(),
                timing=dict(simulation_seconds=0., replay_seconds=0., total_seconds=0.))
        with TemporaryDirectory() as directory, patch.object(recovery, 'recover_one', side_effect=fake_recovery) as fitted:
            first = recovery.run_recovery({}, dict(profile_id='a', calibration_seconds=1.),
                output_root=directory, generating_alphas=(.5,), n_replicates=1)
            second = recovery.run_recovery({}, dict(profile_id='a', calibration_seconds=2.),
                output_root=directory, generating_alphas=(.5,), n_replicates=1)
            self.assertEqual(first['directory'], second['directory'])
            self.assertEqual(fitted.call_count, 3)
            third = recovery.run_recovery({}, dict(profile_id='b', calibration_seconds=2.),
                output_root=directory, generating_alphas=(.5,), n_replicates=1)
            self.assertNotEqual(first['directory'], third['directory'])
            self.assertEqual(fitted.call_count, 6)

    def test_full_physical_screen_is_retained_with_explicit_zero_outside_texture(self):
        grid = spatial.SpatialGrid(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
        expanded, fields = recovery.expand_observation_domain(grid, np.ones((2, 9)),
            dict(bounds_deg=[[-3., 3.], [-2., 2.]]))
        np.testing.assert_allclose([expanded.x_deg[0], expanded.x_deg[-1]], [-3, 3])
        np.testing.assert_allclose([expanded.y_deg[0], expanded.y_deg[-1]], [-2, 2])
        self.assertEqual(fields.shape, (2, *expanded.shape))
        self.assertEqual(fields[0, 0, 0], 0.)
        self.assertEqual(fields[0, 2, 3], 1.)
        np.testing.assert_allclose(np.diff(expanded.x_deg), np.diff(expanded.x_deg)[0])

    def test_alignment_is_causal_trial_local_and_preserves_close_events(self):
        prepared = dict(dt=np.array(.1), states_2d=np.zeros((2, 11), int),
            sensory_mean=np.zeros((20, 2, 2)), sensory_sd=np.ones((20, 2)))
        prepared['sensory_mean'][10:] = 50
        events = pd.DataFrame(dict(trial=[0, 0, 0, 1], onset_sec=[.05, .61, .62, .61]))
        table, selected, rows, weights = recovery.planning_schedule(events, prepared,
            latency_sec=.2, spread_ms=25.)
        self.assertEqual(len(table), 3)
        self.assertEqual(table.attrs['n_excluded_initial_alignment'], 1)
        for row, indices, w in zip(table.itertuples(), rows, weights):
            source = selected[indices]
            self.assertTrue(np.all(source//10 == row.trial))
            self.assertTrue(np.all((source % 10)*.1 < row.onset_sec))
            self.assertAlmostEqual(w.sum(), 1.)
        self.assertAlmostEqual(table.iloc[-1].target_left_x_deg, 50.)
        self.assertAlmostEqual(table.iloc[0].target_left_x_deg, 0.)

    def test_score_bank_count_control_does_not_change_transition_choices(self):
        bank = [dict(family=name, alpha=0. if name == 'no_learning' else .5,
                     transition_sum=np.full(6, i+1.), endpoint_nll=np.linspace(1., 2., 60)+i)
                for i, name in enumerate(family.FAMILIES)]
        trials = np.repeat(np.arange(6), 10)
        kwargs = dict(n_trials=6, n_steps=10, generating_family='pearce_hall', n_folds=3, seed=123)
        full = family.score_recovery_bank(bank, event_trials=trials, **kwargs)
        subset = np.arange(0, 60, 5)
        small = family.score_recovery_bank([dict(item, endpoint_nll=item['endpoint_nll'][subset]) for item in bank],
            event_trials=trials[subset], **kwargs)
        pd.testing.assert_frame_equal(full['selections'].query("objective == 'transitions'").reset_index(drop=True),
                                     small['selections'].query("objective == 'transitions'").reset_index(drop=True))
        with self.assertRaisesRegex(ValueError, 'finite, aligned'):
            family.score_recovery_bank([dict(bank[0], endpoint_nll=np.ones(1))], event_trials=trials, **kwargs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
