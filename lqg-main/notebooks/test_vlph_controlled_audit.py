"""Controlled audits must preserve timing and the exact PH recurrence."""
import unittest
import numpy as np

import vlph_controlled_audit as audit


@unittest.skipIf(audit.vlrecover.jax is None, 'Optional JAX unavailable')
class ControlledAuditTests(unittest.TestCase):
    def test_schedule_and_initial_rate(self):
        arrays = audit.controlled_prepared(grid_size=9, initial_expected_rate=.5,
                                            prior_amplitude=.1)
        self.assertAlmostEqual(float(arrays['initial_reward_rate']), 5.)
        reward_times = arrays['event_time'][arrays['event_count'] > 0]
        self.assertEqual(len(reward_times), 73)
        self.assertFalse(((reward_times >= 90) & (reward_times < 122)).any())
        self.assertTrue((arrays['current_state'][arrays['onset'] < 120] == 0).all())
        self.assertTrue((arrays['current_state'][arrays['onset'] >= 120] == 1).all())
        self.assertEqual(arrays['trial_start'].sum(), 1)
        self.assertAlmostEqual(float(arrays['refractory_period']), .25)

    def test_reconstruction_matches_exact_trace_and_refractory(self):
        case = audit.run_case(label='tiny', grid_size=9, duration=6., dt=.1)
        t = case['trace']
        self.assertLess(t.reconstruction_mass_error.max(), 1e-11)
        self.assertFalse((t.negative_floor_clipped_cells > 0).any())
        self.assertFalse((t.positive_cap_clipped_cells > 0).any())
        # Two actual events at2 and4; each blocks exactly.25s.
        self.assertAlmostEqual(t.eligible_duration_sec.sum(), 5.5, places=12)

    def test_gauge_scaling_preserves_rates_and_normalized_values(self):
        base = audit.run_case(label='base', grid_size=9, duration=6., dt=.1)
        other = audit.run_case(label='other', grid_size=9, duration=6., dt=.1,
            prior_amplitude=.1, alpha=.05, maximum_shape=base['settings']['cap']*.1)
        summary = audit._gauge_summary(base, other, .1)
        for name, value in summary.items():
            if name.startswith('max_abs'):
                self.assertLess(value, 1e-11, name)
        self.assertTrue(summary['bounds_inactive'])

    def test_default_upper_bound_matches_current_parameterization(self):
        arrays = audit.controlled_prepared(grid_size=9, initial_expected_rate=.5,
                                            prior_amplitude=.1)
        expected = 1/(1-np.exp(-5/30))
        self.assertAlmostEqual(float(arrays['maximum_shape']), expected)
        with self.assertRaises(ValueError):
            audit.controlled_prepared(prior_amplitude=0)
        with self.assertRaises(ValueError):
            audit.controlled_prepared(grid_size=2)


if __name__ == '__main__':
    unittest.main()
