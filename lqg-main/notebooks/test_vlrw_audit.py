"""Known-rate controls for stage 1, without modifying learner equations."""
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import vlrate
import vlrecover
import vlrw_audit as audit


class HazardTests(unittest.TestCase):
    def generate(self, rate=.5, duration=10000., dt=.1, seed=8):
        onset = np.arange(round(duration/dt))*dt
        starts = np.arange(len(onset)) == 0
        return onset, audit.releases_from_hazard(np.full(len(onset), rate),
            onset, onset+dt, starts, seed=seed)

    def test_known_rate_uses_eligible_exposure_and_exact_refractory(self):
        onset, (events, times, exposure) = self.generate()
        release = times[events.astype(bool)]
        self.assertTrue(np.all(np.diff(release) >= .25-1e-10))
        self.assertTrue(np.all(release >= onset[events.astype(bool)]))
        self.assertTrue(np.all(release <= onset[events.astype(bool)]+.1))
        self.assertAlmostEqual(events.sum()/exposure.sum(), .5, delta=.03)
        self.assertLess(events.sum()/(onset[-1]+.1), .48)
        self.assertTrue(np.all((exposure >= 0) & (exposure <= .1+1e-10)))

    def test_zero_rate_never_generates_rewards(self):
        _, (events, times, exposure) = self.generate(rate=0, duration=1)
        self.assertEqual(events.sum(), 0)
        np.testing.assert_allclose(exposure, .1)

    def test_trial_reset_does_not_generate_artificial_events(self):
        onset = np.tile(np.arange(10)*.1, 3)
        starts = np.arange(len(onset)) % 10 == 0
        events, _, exposure = audit.releases_from_hazard(np.zeros(len(onset)),
            onset, onset+.1, starts)
        self.assertEqual(events.sum(), 0)
        np.testing.assert_allclose(exposure, .1)

    def test_invalid_intervals_rejected(self):
        with self.assertRaises(ValueError):
            audit.releases_from_hazard([.5], [0], [1], [True])

    def test_uncertain_cue_truth_equals_full_probability_integral(self):
        axis = vlrate.grid_axis(9, 10., 'rate_shared')
        x, y = np.meshgrid(axis, axis)
        grid = np.c_[x.ravel(), y.ravel()]
        means = np.array([[[2., 1.], [-2., 3.]], [[1., 2.], [3., -1.]]])
        sds = np.array([[.7, 1.], [1.5, .8]])
        px, py = vlrate.gaussian_axis_masses(grid, means, sds)
        field = .2+np.exp(-.5*np.sum(grid**2, axis=1)/4)
        states = np.array([0, 1])
        truth = audit._cue_rate(px, py, states, field)
        direct = [vlrate.gaussian_mass(grid, means[i, s], np.asarray(sds[i, s]))@field
                  for i, s in enumerate(states)]
        np.testing.assert_allclose(truth, direct, atol=1e-14)


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class ProductionTests(unittest.TestCase):
    def test_preparation_has_flat_prior_and_correct_reset_semantics(self):
        arrays, _ = audit.prepare_case('reversal_trial_resets', {},
            duration_sec=36., dt=.1, grid_size=9)
        self.assertEqual(arrays['trial_start'].sum(), 2)
        np.testing.assert_allclose(arrays['initial_shape'], .5)
        self.assertEqual(float(arrays['ph_initial_associability']), 1.)
        self.assertEqual(len(arrays['states_2d']), 2)

    def test_moving_width_control_keeps_identical_sm3_means(self):
        source = Path(__file__).resolve().parents[3]/'artifacts/phEvidenceDynamicsVL2/d7f06cbf5ba5/settings.json'
        if not source.exists():
            self.skipTest('Optional archived SM3 design unavailable')
        design = json.loads(source.read_text())['design']
        fixed, _ = audit.prepare_case('reversal_moving_fixed_sd', design,
            duration_sec=36., dt=.1, grid_size=9)
        sm3, _ = audit.prepare_case('reversal_moving_sm3', design,
            duration_sec=36., dt=.1, grid_size=9)
        np.testing.assert_array_equal(fixed['sensory_mean'], sm3['sensory_mean'])
        np.testing.assert_allclose(fixed['sensory_sd'], .7)
        self.assertGreater(np.ptp(sm3['sensory_sd']), .1)

    def test_small_end_to_end_actual_rw_overlap_exposure_and_snapshot_parity(self):
        with patch.object(audit.vlsim, 'simulate_ideal_learner_closed_loop',
                          side_effect=AssertionError('Behavior must not be simulated')):
            result = audit.analyze_case('reversal_typical', {}, gains=(.2, 1.),
                duration_sec=24., dt=.1, grid_size=9, bin_sec=2., tail_sec=4.)
        checks = result['timings']
        for name in ('eligibility_mass_error', 'generator_exposure_error',
                     'rw_eta_zero_parity', 'reward_increment_parity'):
            self.assertLess(checks[name].max(), 1e-10)
        np.testing.assert_allclose(checks.a_min, 1)
        np.testing.assert_allclose(checks.a_max, 1)
        self.assertEqual(set(checks['update']), {'rate_shared', 'rate_local'})
        self.assertEqual(set(result['summary']['gain']), {.2, 1.})
        self.assertTrue(np.isfinite(result['probes'].predicted_rate).all())
        self.assertGreater(len(result['adaptation']), 0)


if __name__ == '__main__':
    unittest.main()
