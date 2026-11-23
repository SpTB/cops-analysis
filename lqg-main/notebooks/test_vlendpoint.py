"""Integration tests for fixed-history endpoint/CV diagnostics."""
import copy
import unittest

import numpy as np

import vlendpoint as analysis


class IntegrationTests(unittest.TestCase):
    def test_center_kernel_once_and_value_passthrough(self):
        x = np.linspace(-3, 3, 9)
        xx, yy = np.meshgrid(x, x)
        points = np.c_[xx.ravel(), yy.ravel()]
        mass = np.zeros((1, len(points)))
        mass[0, len(points)//2] = 1
        _, mapped = analysis.expected_reward_fields(points, mass, kind='center_probability_mass', reward_sigma_deg=1)
        np.testing.assert_allclose(mapped[0], np.exp(-.5*(xx*xx+yy*yy)))
        _, value = analysis.expected_reward_fields(points, mass, kind='spatial_value')
        np.testing.assert_array_equal(value.ravel(), mass.ravel())

    def test_structural_separation_and_training_only_pairs(self):
        example = analysis.structural_counterexample(n_trials=9, events_per_trial=8)
        result = analysis.cross_validate_endpoints(example['events'], example['candidates'],
                                                  n_folds=3, n_bootstrap=20)
        self.assertTrue((result['matched_pairs'].training_transition_sym_kl == 0).all())
        self.assertTrue((result['matched_pairs'].common_rho_endpoint_sym_kl > 0).all())
        self.assertEqual(len(result['predictions']), 2*len(example['events']))
        self.assertTrue(result['parameters'].converged.all())

    def test_session_folds_and_input_fingerprint(self):
        example = analysis.structural_counterexample(n_trials=9, events_per_trial=5)
        events = example['events']
        events['session_id'] = events.trial.map(lambda x: f's{x//3}')
        groups = events.session_id.to_numpy()
        for candidate in example['candidates']:
            candidate.events = events.copy()
            candidate.metadata['transition_session_groups'] = groups
            candidate.transition_groups = (events.session_id+'/'+events.trial.astype(str)).to_numpy()
        result = analysis.cross_validate_endpoints(events, example['candidates'], cv_unit='session',
                                                  n_folds=3, n_bootstrap=10, fit_endpoint_scale=True)
        self.assertEqual(len(result['baseline_models']), 3)
        self.assertEqual(len(result['config']['input_fingerprint']), 64)
        changed = copy.deepcopy(example['candidates'])
        changed[1].grid_deg = changed[1].grid_deg*1.01
        with self.assertRaisesRegex(ValueError, 'share spatial domain'):
            analysis.cross_validate_endpoints(events, changed, n_folds=3)


if __name__ == '__main__':
    unittest.main()
