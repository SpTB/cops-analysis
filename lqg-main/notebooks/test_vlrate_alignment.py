"""The recovery likelihood must score the generator's actual delay buffer."""
import unittest
import numpy as np

import vlrecover


class AlignmentMetadataTests(unittest.TestCase):
    def observed(self, backend, **parameters):
        return dict(simulation_backend=backend,
                    state_simulation=dict(parameters=parameters))

    def test_new_modes_match_recorded_backend_and_explicit_delay(self):
        config = dict(replay_kwargs=dict(associative_update="rate_local"))
        self.assertEqual(vlrecover._readout_delay_steps(self.observed("jax"), config, 6), 7)
        self.assertEqual(vlrecover._readout_delay_steps(self.observed("numpy"), config, 6), 6)
        self.assertEqual(vlrecover._readout_delay_steps(
            self.observed("jax", readout_delay_steps=8), config, 6), 8)

    def test_legacy_scoring_is_preserved_and_explicit_migration_available(self):
        observed = self.observed("jax", readout_delay_steps=7)
        self.assertEqual(vlrecover._readout_delay_steps(observed, {}, 6), 6)
        self.assertEqual(vlrecover._readout_delay_steps(
            observed, dict(transition_alignment="simulator"), 6), 7)
        with self.assertRaises(ValueError):
            vlrecover._readout_delay_steps(observed, dict(transition_alignment="wrong"), 6)
        with self.assertRaises(ValueError):
            vlrecover._readout_delay_steps(self.observed("jax", readout_delay_steps=-1),
                dict(transition_alignment="simulator"), 6)


@unittest.skipIf(vlrecover.jax is None, "Optional JAX unavailable")
class FifoLikelihoodTests(unittest.TestCase):
    def test_scorer_matches_literal_fifo_and_manual_probability_likelihood(self):
        # Abruptly changing evidence catches a one-step mismatch that constant
        # field/parity tests cannot detect. Also test nominal zero delay.
        evidence = np.array([0., 1., -.7, .3, -.2, .9, -.8, .4])
        for nominal in (0, 2):
            states = np.array([[2, 0, 0, 1, 1, 2, 1, 0, 0]], np.int32)
            arrays = dict(states_2d=states, latency_steps=np.asarray(nominal),
                readout_delay_steps=np.asarray(nominal+1),
                acquisition_rate=np.array([.8]), loss_rate=np.array([.2]),
                switch_rate=np.array([.3]), dt=np.asarray(.1),
                beta_acquisition=np.asarray(2.), beta_loss=np.asarray(1.), beta_switch=np.asarray(2.))
            jarrays = {key:vlrecover.jnp.asarray(value) for key,value in arrays.items()}
            probability, delayed = vlrecover._transition_nll_one_session_jax(
                vlrecover.jnp.asarray(evidence), jarrays, return_probabilities=True)
            buffer = np.full(nominal+1, evidence[0])
            expected = []
            for value in evidence:
                expected.append(buffer[0])
                buffer = np.r_[buffer[1:], value]
            np.testing.assert_array_equal(np.asarray(delayed)[0], expected)
            correct = np.asarray(probability)[0, np.arange(len(evidence)), states[0,1:]]
            manual = -np.log(correct).sum()
            loss = vlrecover._transition_nll_one_session_jax(vlrecover.jnp.asarray(evidence), jarrays)
            self.assertAlmostEqual(float(loss), float(manual), places=12)


if __name__ == "__main__":
    unittest.main()
