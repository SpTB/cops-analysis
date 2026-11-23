"""Map-free associative tracing must preserve the exact learning recurrence."""

import unittest

import numpy as np

import vlrecover


def tiny_prepared():
    """Two trials, with one mid-step reward and a refractory gap each."""
    axis = np.linspace(-1., 1., 3)
    xx, yy = np.meshgrid(axis, axis)
    n = 12
    onset = np.tile(np.arange(6)*.1, 2)
    return dict(
        initial_shape=np.linspace(.2, .9, 9), maximum_shape=np.asarray(2.),
        grid=np.c_[xx.ravel(), yy.ravel()],
        sensory_mean=np.tile([[[-.7, 0.], [.7, 0.]]], (n, 1, 1)),
        sensory_sd=np.full((n, 2), .5), cue_sd=np.full((n, 2), .5),
        current_state=np.tile([0, 0, 2, 1, 0, 0], 2).astype(np.int32),
        trial_start=np.tile([True, False, False, False, False, False], 2),
        onset=onset, offset=onset+.1,
        event_count=np.tile([0, 1, 0, 0, 0, 0], 2).astype(np.int32),
        event_time=onset+.05, initial_reward_rate=np.asarray(.5),
        eligibility_tau=np.asarray(.9), refractory_period=np.asarray(.25),
        ph_initial_associability=np.asarray(.7), ph_outcome_interval=np.asarray(1.),
        value_scale=np.asarray(1.), clip_value_difference=np.asarray(False),
    )


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class AssociativeTraceTests(unittest.TestCase):
    def test_trace_default_evidence_parity_all_associative_families(self):
        arrays = tiny_prepared()
        cases = (
            ('positive_evidence', {'alpha': .6}),
            ('rescorla_wagner', {'alpha': .6}),
            ('pearce_hall', {'alpha': .6, 'eta': .4}),
            ('dual_timescale', {'alpha_slow': .2, 'alpha_gap': .5, 'fast_weight': .7}),
        )
        for family, parameters in cases:
            vector = vlrecover._encode_parameters(family, parameters)
            vector = vlrecover.jnp.asarray(np.pad(vector, (0, max(3-len(vector), 0))))
            jarrays = {k: vlrecover.jnp.asarray(v) for k, v in arrays.items()}
            original = vlrecover._associative_evidence_one_session_jax(
                vector, jarrays, vlrecover._ASSOCIATIVE_FAMILY_CODES[family])
            trace = vlrecover.associative_internal_trace(family, parameters, arrays)
            np.testing.assert_allclose(trace['delta_pre_step'], original, atol=1e-15)
            for name, value in trace.items():
                self.assertEqual(len(value), 12, name)
                self.assertLessEqual(value.ndim, 2, name)
            self.assertEqual(trace['target_values_pre_step'].shape, (12, 2))

    def test_reward_uses_existing_associability_then_updates_for_later(self):
        alpha, eta = .6, .4
        trace = vlrecover.associative_internal_trace(
            'pearce_hall', {'alpha': alpha, 'eta': eta}, tiny_prepared())
        reward = trace['has_reward']
        np.testing.assert_allclose(
            trace['associability_post_reward'][reward],
            (1-eta)*trace['associability_pre_reward'][reward]
            +eta*trace['reward_surprise'][reward], atol=1e-15)
        np.testing.assert_allclose(
            trace['positive_update_l1'][reward],
            alpha*trace['associability_pre_reward'][reward]
            *trace['trace_mass_at_reward'][reward], atol=1e-15)
        np.testing.assert_array_equal(trace['positive_update_l1'][~reward], 0.)
        self.assertTrue(np.isnan(trace['reward_surprise'][~reward]).all())
        self.assertTrue(np.isnan(trace['expected_rate_at_reward_per_s'][~reward]).all())
        self.assertTrue(np.isnan(trace['event_time_sec'][~reward]).all())

    def test_exact_midstep_durations_refractory_and_trial_start_reset(self):
        trace = vlrecover.associative_internal_trace(
            'pearce_hall', {'alpha': .6, 'eta': .4}, tiny_prepared())
        np.testing.assert_allclose(
            trace['eligible_duration_sec'], np.tile([.1, .05, 0., 0., .1, .1], 2),
            atol=1e-15)
        reward = trace['has_reward']
        np.testing.assert_allclose(trace['eligible_duration_pre_reward_sec'][reward], .05)
        np.testing.assert_array_equal(trace['eligible_duration_post_reward_sec'][reward], 0.)
        np.testing.assert_allclose(trace['first_reward_time_sec'], .15)
        np.testing.assert_array_equal(np.flatnonzero(trace['is_first_reward_in_trial']), [1, 7])
        np.testing.assert_array_equal(trace['trial_index'], np.repeat([0, 1], 6))
        np.testing.assert_array_equal(trace['step_index'], np.tile(np.arange(6), 2))
        # Associability is persistent across trials, while eligibility/refractory
        # reset. A new trial does not restart psychological learning.
        self.assertAlmostEqual(trace['associability_pre_step'][6],
                               trace['associability_post_step'][5])
        self.assertGreater(trace['eligible_duration_sec'][6], 0.)
        blocked = trace['eligible_duration_sec'] == 0
        np.testing.assert_array_equal(trace['negative_update_l1'][blocked], 0.)
        np.testing.assert_array_equal(trace['associability_pre_step'][blocked],
                                      trace['associability_post_step'][blocked])

    def test_segment_adaptation_and_mass_accounting_are_exact(self):
        eta = .4
        trace = vlrecover.associative_internal_trace(
            'pearce_hall', {'alpha': .6, 'eta': eta}, tiny_prepared())
        adaptation = -np.expm1(-eta*trace['eligible_duration_pre_reward_sec'])
        expected = (
            trace['associability_pre_step']+adaptation*(
                trace['omission_surprise_pre_segment']-trace['associability_pre_step']))
        np.testing.assert_allclose(trace['associability_pre_reward'], expected, atol=1e-15)
        np.testing.assert_allclose(
            trace['shape_mass_post_step']-trace['shape_mass_pre_step'],
            trace['positive_update_l1']-trace['negative_update_l1'], atol=1e-14)

    def test_eta_zero_and_clipping_report_actual_updates(self):
        arrays = tiny_prepared()
        arrays['initial_shape'] = np.full(9, 1.999999999999)
        arrays['ph_initial_associability'] = np.asarray(1.)
        arrays['initial_reward_rate'] = np.asarray(0.)
        ph = vlrecover.associative_internal_trace(
            'pearce_hall', {'alpha': 1., 'eta': 0.}, arrays)
        rw = vlrecover.associative_internal_trace(
            'rescorla_wagner', {'alpha': 1.}, arrays)
        for key in ph:
            # Different static family compilations can differ by an ulp in
            # diagnostic reductions despite identical mathematical recurrence.
            np.testing.assert_allclose(ph[key], rw[key], atol=1e-14, rtol=1e-14)
        np.testing.assert_array_equal(ph['associability_post_step'], 1.)
        self.assertLess(ph['positive_update_l1'].max(), 1e-9)
        self.assertGreater(ph['trace_mass_at_reward'][ph['has_reward']].max(), .01)

    def test_separate_snapshot_mode_and_invalid_family_guard(self):
        arrays = {k: vlrecover.jnp.asarray(v) for k, v in tiny_prepared().items()}
        with self.assertRaisesRegex(ValueError, 'separate replay modes'):
            vlrecover._associative_evidence_one_session_jax(
                vlrecover.jnp.asarray([.5, .5, 0.]), arrays, 2,
                snapshot_indices=vlrecover.jnp.asarray([0]), trace_mode=True)
        with self.assertRaisesRegex(ValueError, 'No associative internal trace'):
            vlrecover.associative_internal_trace('change_point', {}, tiny_prepared())

    def test_float32_prepared_inputs_preserve_scan_dtype(self):
        arrays = tiny_prepared()
        arrays = {key: value.astype(np.float32) if np.issubdtype(
            np.asarray(value).dtype, np.floating) else value
            for key, value in arrays.items()}
        trace = vlrecover.associative_internal_trace(
            'pearce_hall', {'alpha': .6, 'eta': .4}, arrays)
        self.assertEqual(trace['associability_pre_step'].dtype, np.float32)
        self.assertTrue(np.isfinite(trace['delta_pre_step']).all())


if __name__ == '__main__':
    unittest.main()
