"""Shared candidate replay must implement the same local/shared-rate learner."""
import unittest

import numpy as np

import vlrate
import vlrecover
import vlfamily_recovery as family
from test_vlph_trace import tiny_prepared


def prepared(mode, cached=False):
    arrays = tiny_prepared()
    axis = vlrate.grid_axis(5, 1.5, mode)
    xx, yy = np.meshgrid(axis, axis)
    arrays['grid'] = np.c_[xx.ravel(), yy.ravel()]
    arrays['initial_shape'] = np.linspace(.2, .9, len(arrays['grid']))
    if mode != 'legacy':
        arrays['initial_shape'] *= .5
        arrays['initial_reward_rate'] = np.asarray(1.)
    arrays.update(vlrate.prepared_metadata(arrays['grid'], dict(associative_update=mode)))
    states = np.array([[0, 0, 2, 1, 0, 0, 1]]*2, np.int32)
    arrays.update(states_2d=states, following_state=states[:, 1:].ravel(),
        latency_steps=np.asarray(1), readout_delay_steps=np.asarray(2),
        acquisition_rate=np.array([.7, .9]), loss_rate=np.array([.2, .15]),
        switch_rate=np.array([.3, .4]), dt=np.asarray(.1),
        beta_acquisition=np.asarray(1.2), beta_loss=np.asarray(.8),
        beta_switch=np.asarray(1.5))
    # Includes vanishingly narrow onset cues, wide cues, reward, blocked
    # refractory intervals, tracking changes, N and a trial-boundary reset.
    arrays['sensory_sd'][0] = .001
    arrays['cue_sd'] = arrays['sensory_sd'].copy()
    if cached:
        arrays['sensory_mass_x'], arrays['sensory_mass_y'] = vlrate.gaussian_axis_masses(
            arrays['grid'], arrays['sensory_mean'], arrays['sensory_sd'])
    return arrays


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class SharedBankRateTests(unittest.TestCase):
    def test_all_modes_match_public_replay_maps_evidence_and_trial_nll(self):
        jnp = vlrecover.jnp
        selected = jnp.asarray([0, 1, 2, 3, 6, 7, 11])
        vectors = jnp.asarray([[0., 0., 0.], [.5, 0., 0.], [.5, .1, 0.],
                               [.5, .5, 0.], [1., 1., 0.]])
        for mode in ('legacy', 'rate_local', 'rate_shared'):
            for cached in ((False,) if mode == 'legacy' else (False, True)):
                with self.subTest(mode=mode, cached=cached):
                    raw = prepared(mode, cached)
                    arrays = {key: jnp.asarray(value) for key, value in raw.items()}
                    losses, maps, evidence = family._shared_bank_jit(
                        vectors, arrays, selected, jnp.int32(3), 1)
                    for index, vector in enumerate(vectors):
                        expected_loss, expected_maps, expected_evidence = family._replay_known_jit(
                            vector, arrays, selected)
                        np.testing.assert_allclose(losses[index], expected_loss, atol=2e-12, rtol=2e-12)
                        np.testing.assert_allclose(maps[index], expected_maps, atol=2e-12, rtol=2e-12)
                        # Snapshot zero is the PRE-update prior, not the first
                        # omission/reward update; all later snapshots are too.
                        np.testing.assert_array_equal(maps[index, 0], raw['initial_shape'])
                        trace = vlrecover.associative_internal_trace('pearce_hall',
                            dict(alpha=float(vector[0]), eta=float(vector[1])), raw)
                        np.testing.assert_allclose(expected_evidence, trace['delta_pre_step'],
                                                   atol=2e-12, rtol=2e-12)
                        if index == 3:
                            np.testing.assert_allclose(evidence, expected_evidence, atol=2e-12, rtol=2e-12)
                            full_probability, _ = vlrecover._transition_nll_one_session_jax(
                                evidence, arrays, return_probabilities=True)
                            states = raw['states_2d']
                            chosen = np.asarray(full_probability)[np.arange(2)[:, None],
                                np.arange(6)[None, :], states[:, 1:]]
                            np.testing.assert_allclose(losses[index], -np.log(chosen).sum(1),
                                                       atol=2e-12, rtol=2e-12)

    def test_ph_eta_zero_remains_rw_and_nontracking_shared_has_no_omission_update(self):
        arrays = prepared('rate_shared')
        arrays['event_count'][:] = 0
        trace = vlrecover.associative_internal_trace('pearce_hall', dict(alpha=.5, eta=0.), arrays)
        rw = vlrecover.associative_internal_trace('rescorla_wagner', dict(alpha=.5), arrays)
        np.testing.assert_allclose(trace['delta_pre_step'], rw['delta_pre_step'], atol=1e-14)
        np.testing.assert_array_equal(trace['negative_update_l1'][arrays['current_state'] == 2], 0.)


if __name__ == '__main__':
    unittest.main()
