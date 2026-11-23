"""Known-readout family recovery: exact recurrences and selection contracts."""
import unittest
from unittest.mock import patch
import copy

import numpy as np
import pandas as pd

import vlfamily_recovery as family
import vlrecover
import vlsim


class SelectionTests(unittest.TestCase):
    def test_schedule_comparison_pairs_replicates_and_rejects_other_changes(self):
        settings = dict(design={'simulator_kwargs': {'environment_kwargs': {'reward_block_length_range': [60, 60]},
                                                     'n_trials': 270}}, options={'eta': .5})
        decisions = pd.DataFrame([
            dict(objective='transitions', generating_family='pearce_hall', generating_alpha=.5,
                 replicate=i, correct=correct, nll_margin_best_wrong_minus_true=margin)
            for i, correct, margin in ((0, False, -.1), (1, True, .2))])
        reference = dict(settings=settings, decisions=decisions, directory='fixed')
        alternate = copy.deepcopy(reference)
        alternate['directory'] = 'alternate'
        alternate['settings']['design']['simulator_kwargs']['environment_kwargs'] = dict(
            reward_block_length_ranges=[[25, 35], [55, 65]], reward_block_regime_order='alternating')
        alternate['decisions']['correct'] = [True, True]
        alternate['decisions']['nll_margin_best_wrong_minus_true'] = [.1, .3]
        comparison = family.compare_reward_schedules(reference, alternate)
        self.assertEqual(comparison['summary'].iloc[0].fixed_correct, 1)
        self.assertEqual(comparison['summary'].iloc[0].alternating_correct, 2)
        self.assertEqual(comparison['summary'].iloc[0].improved, 1)
        np.testing.assert_allclose(comparison['paired'].margin_change, [.2, .1])
        alternate['settings']['options']['eta'] = 1.
        with self.assertRaisesRegex(ValueError, 'only reward-schedule changes'):
            family.compare_reward_schedules(reference, alternate)

    def test_alternating_blocks_and_fixed_design_share_targets_and_location_sequence(self):
        states = dict(states=np.zeros((270, 3), dtype=np.int8), parameters={'dt': 1/30})
        fixed = vlsim.simulate_task_environment(states, reward_block_length_range=(60, 60),
                                               integrate_rewards=False, seed=90211)
        for start in (0, 1):
            alternating = vlsim.simulate_task_environment(states, reward_block_length_ranges=((25, 35), (55, 65)),
                reward_block_regime_order='alternating', reward_block_regime_start=start,
                integrate_rewards=False, seed=90211)
            regimes = alternating['reward_block_regime_index']
            lengths = alternating['reward_block_lengths']
            bounds = np.array([[25, 35], [55, 65]])[regimes]
            np.testing.assert_array_equal(regimes, (np.arange(len(regimes))+start) % 2)
            self.assertEqual(lengths.sum(), 270)
            self.assertTrue(np.all(lengths[:-1] >= bounds[:-1, 0]))
            self.assertTrue(np.all(lengths <= bounds[:, 1]))
            np.testing.assert_array_equal(fixed['target_position_deg'], alternating['target_position_deg'])
            common = min(len(fixed['reward_centers_deg']), len(alternating['reward_centers_deg']))
            np.testing.assert_array_equal(fixed['reward_centers_deg'][:common], alternating['reward_centers_deg'][:common])

    def test_random_block_default_unchanged_and_ambiguous_order_rejected(self):
        states = dict(states=np.zeros((270, 3), dtype=np.int8), parameters={'dt': 1/30})
        kwargs = dict(reward_block_length_ranges=((25, 35), (55, 65)), integrate_rewards=False, seed=7)
        old = vlsim.simulate_task_environment(states, **kwargs)
        explicit = vlsim.simulate_task_environment(states, reward_block_regime_order='random', **kwargs)
        np.testing.assert_array_equal(old['reward_block_lengths'], explicit['reward_block_lengths'])
        np.testing.assert_array_equal(old['reward_block_regime_index'], explicit['reward_block_regime_index'])
        with self.assertRaisesRegex(ValueError, 'do not use range probabilities'):
            vlsim.simulate_task_environment(states, reward_block_regime_order='alternating',
                                           reward_block_range_probabilities=(.5, .5), **kwargs)

    def test_task_balance_null_not_duplicated_and_degenerate_alphas_rejected(self):
        tasks = family.recovery_tasks(n_replicates=5)
        self.assertEqual(len(tasks), 35)
        self.assertEqual(len(tasks.query("generating_family == 'no_learning'")), 5)
        with self.assertRaises(ValueError):
            family.recovery_tasks(alphas=(0., .5))

    def test_boundary_ties_remain_explicit(self):
        winner, tied, unique = family._classify({name: 1. for name in family.FAMILIES})
        self.assertEqual(winner, 'no_learning')
        self.assertEqual(len(tied.split('|')), 3)
        self.assertFalse(unique)

    def test_composite_and_count_weighted_scores_have_distinct_units(self):
        values = family._score(np.array([10., 20., 30.]), 10, np.array([2., 3.]),
                               np.array([0, 1]), np.array([True, True, False]), 1.)
        self.assertEqual(values['transitions'], 1.5)
        self.assertEqual(values['endpoints'], 2.5)
        self.assertEqual(values['composite'], 4.)
        self.assertEqual(values['synthetic_joint'], 1.75)


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class ExactReplayTests(unittest.TestCase):
    def test_shared_bank_matches_existing_recurrence_maps_evidence_and_losses(self):
        jnp = vlrecover.jnp
        axis = np.linspace(-1, 1, 3)
        xx, yy = np.meshgrid(axis, axis)
        n_trials, n_steps = 2, 6
        n = n_trials*n_steps
        arrays = dict(initial_shape=jnp.ones(9), maximum_shape=jnp.asarray(20.),
            grid=jnp.asarray(np.c_[xx.ravel(), yy.ravel()]),
            sensory_mean=jnp.tile(jnp.asarray([[[-.7, 0.], [.7, 0.]]]), (n, 1, 1)),
            sensory_sd=jnp.ones((n, 2))*.5, cue_sd=jnp.ones((n, 2))*.4,
            current_state=jnp.asarray([0, 0, 1, 2, 0, 1]*n_trials),
            following_state=jnp.asarray([0, 1, 2, 0, 1, 1]*n_trials),
            states_2d=jnp.asarray([[0, 0, 1, 2, 0, 1, 1]]*n_trials),
            trial_start=jnp.tile(jnp.asarray([True]+[False]*(n_steps-1)), n_trials),
            onset=jnp.tile(jnp.arange(n_steps)*.1, n_trials),
            offset=jnp.tile((jnp.arange(n_steps)+1)*.1, n_trials),
            event_count=jnp.asarray([0, 1, 0, 0, 0, 0]*n_trials),
            event_time=jnp.tile(jnp.arange(n_steps)*.1+.05, n_trials),
            initial_reward_rate=jnp.asarray(.5), eligibility_tau=jnp.asarray(.9),
            refractory_period=jnp.asarray(.25), ph_initial_associability=jnp.asarray(1.),
            ph_outcome_interval=jnp.asarray(1.), value_scale=jnp.asarray(.05),
            clip_value_difference=jnp.asarray(False), latency_steps=jnp.asarray(1),
            acquisition_rate=jnp.ones(n_trials)*.7, loss_rate=jnp.ones(n_trials)*.2,
            switch_rate=jnp.ones(n_trials)*.3, dt=jnp.asarray(.1),
            beta_acquisition=jnp.asarray(1.2), beta_loss=jnp.asarray(.8), beta_switch=jnp.asarray(1.5))
        vectors = jnp.asarray([[0., 0., 0.], [.5, 0., 0.], [.5, .5, 0.], [1., .5, 0.]])
        selected = jnp.asarray([0, 2, 5, 8, 10])
        bank_loss, bank_maps, truth_evidence = family._shared_bank_jit(vectors, arrays, selected, jnp.int32(2), 1)
        for i, vector in enumerate(vectors):
            loss, maps, evidence = family._replay_known_jit(vector, arrays, selected)
            np.testing.assert_allclose(bank_loss[i], loss, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(bank_maps[i], maps, rtol=1e-12, atol=1e-12)
            if i == 2:
                np.testing.assert_allclose(truth_evidence, evidence, rtol=1e-12, atol=1e-12)
        # zero eta must remain the exact RW limit, not a different learner.
        output_rw = vlrecover._associative_evidence_one_session_jax(vectors[1], arrays, 1, snapshot_indices=selected)
        np.testing.assert_allclose(output_rw[1]*output_rw[0][2][selected, None], bank_maps[1], atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
