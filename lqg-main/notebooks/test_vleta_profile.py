"""Small PH profiling tests, without rerunning the source 270-trial dataset."""
import copy
import unittest

import numpy as np
import pandas as pd

import vleta_profile as profile
import vlendpoint
import vlendpoint_replay
import vlrecover


def tiny_context():
    example = vlendpoint.structural_counterexample(n_trials=6, events_per_trial=4)
    events = example['events']
    current = np.tile([0, 1, 2, 0], 6)
    following = np.roll(current, 1)
    rates = np.tile([.7, .2, .3], (len(events), 1))
    return dict(events=events, reference=example['candidates'][0], current=current,
                following=following, transition_groups=('structural/'+events.trial.astype(str)).to_numpy(),
                transition_session_groups=np.full(len(events), 'structural'), base_rates=rates,
                dt=np.full(len(events), .1), source_theta=np.array([0, 0, 0, 1., 1., 1.]),
                parts=[], verification={'synthetic_test': True})


@unittest.skipIf(vlrecover.jax is None, 'Optional JAX unavailable')
class ProfileTests(unittest.TestCase):
    def test_transition_formula_matches_recovery(self):
        arrays = dict(states_2d=vlrecover.jnp.asarray([[0, 0, 1, 2, 0]]),
                      latency_steps=vlrecover.jnp.asarray(1), acquisition_rate=vlrecover.jnp.asarray([.7]),
                      loss_rate=vlrecover.jnp.asarray([.2]), switch_rate=vlrecover.jnp.asarray([.3]),
                      beta_acquisition=vlrecover.jnp.asarray(1.), beta_loss=vlrecover.jnp.asarray(1.5),
                      beta_switch=vlrecover.jnp.asarray(.8), dt=vlrecover.jnp.asarray(.1))
        evidence = vlrecover.jnp.asarray([-.4, .2, .5, .7])
        expected, delayed = vlrecover._transition_nll_one_session_jax(evidence, arrays, return_probabilities=True)
        actual = profile._probabilities(np.array([0, 0, 0, 1., 1.5, .8]), np.asarray(delayed).ravel(),
                                         np.array([0, 0, 1, 2]), np.tile([.7, .2, .3], (4, 1)), np.full(4, .1))
        np.testing.assert_allclose(actual, np.asarray(expected).reshape(4, 3), atol=1e-14)

    def test_training_only_hazard_fit_and_normalized_predictions(self):
        context = tiny_context()
        train = np.arange(len(context['current'])) % 3 != 0
        item = dict(evidence=np.linspace(-1, 1, len(train)))
        fitted = profile._fit_transition(context, item, train, maxiter=5)
        altered = copy.deepcopy(context)
        altered['following'][~train] = (altered['following'][~train]+1) % 3
        again = profile._fit_transition(altered, item, train, maxiter=5)
        np.testing.assert_array_equal(fitted['theta'], again['theta'])
        probabilities = profile._probabilities(fitted['theta'], item['evidence'], context['current'],
                                                context['base_rates'], context['dt'])
        np.testing.assert_allclose(probabilities.sum(1), 1.)

    def test_all_eta_levels_reprofile_alpha_and_no_test_selection(self):
        from unittest.mock import patch
        context = tiny_context()
        def replay(context, alpha, eta):
            grid, fields = vlendpoint.expected_reward_fields(context['reference'].grid_deg,
                                                             context['reference'].event_fields)
            return dict(alpha=alpha, eta=eta, grid=grid, fields=fields*alpha*(1+eta),
                        evidence=np.linspace(-1, 1, len(context['current']))*alpha*(1+.1*eta),
                        associability=np.ones(len(context['current']))/(1+eta))
        with patch.object(profile, 'replay_alpha_eta', side_effect=replay):
            fitted = profile.profile_eta(context, alpha_grid=(0., .5, 1.), n_folds=2,
                                          n_bootstrap=5, maxiter=10, refit_transition_readout=False,
                                          baseline_kwargs={'minimum_training_events': 5})
        self.assertEqual(len(fitted['grid_scores']), 6*3*2)
        self.assertEqual(len(fitted['selected_parameters']), 6*2*3)
        self.assertEqual(set(fitted['comparisons'].eta), set(profile.DEFAULT_ETA_LEVELS))
        references = fitted['comparisons'].loc[fitted['comparisons'].eta.eq(.5)]
        np.testing.assert_allclose(references.delta_transition_nll, 0.)
        np.testing.assert_allclose(references.delta_endpoint_nll, 0.)
        np.testing.assert_allclose(references.transition_probability_rms, 0.)
        np.testing.assert_allclose(references.endpoint_mean_separation_deg, 0., atol=1e-12)
        for (_, eta, objective), selected in fitted['selected_predictions'].items():
            row = selected['row']
            self.assertEqual(row['eta'], eta)
            self.assertIn(row['alpha'], (0., .5, 1.))
            score = {'transitions': 'train_transition_nll', 'endpoints': 'train_endpoint_nll',
                     'composite': 'train_composite'}[objective]
            grid = fitted['grid_scores']
            local = grid.loc[(grid.fold == row['fold']) & (grid.eta == eta)]
            self.assertAlmostEqual(row[score], local[score].min())
        reference_counts = fitted['trial_event_changes'].query('eta == .5')
        np.testing.assert_allclose(reference_counts.mean_abs_count_change_per_trial, 0.)

    def test_eta_zero_is_exact_rw_limit(self):
        jnp = vlrecover.jnp
        axis = np.linspace(-1, 1, 3)
        xx, yy = np.meshgrid(axis, axis)
        n = 6
        arrays = dict(initial_shape=jnp.ones(9), maximum_shape=jnp.asarray(2.),
                      grid=jnp.asarray(np.c_[xx.ravel(), yy.ravel()]),
                      sensory_mean=jnp.tile(jnp.asarray([[[-.7, 0.], [.7, 0.]]]), (n, 1, 1)),
                      sensory_sd=jnp.ones((n, 2))*.5, cue_sd=jnp.ones((n, 2))*.5,
                      current_state=jnp.zeros(n, dtype=jnp.int32),
                      trial_start=jnp.asarray([True]+[False]*(n-1)),
                      onset=jnp.arange(n)*.1, offset=(jnp.arange(n)+1)*.1,
                      event_count=jnp.asarray([0, 1, 0, 0, 0, 0]), event_time=jnp.arange(n)*.1+.05,
                      initial_reward_rate=jnp.asarray(.5), eligibility_tau=jnp.asarray(.9),
                      refractory_period=jnp.asarray(.25), ph_initial_associability=jnp.asarray(1.),
                      ph_outcome_interval=jnp.asarray(1.), value_scale=jnp.asarray(1.),
                      clip_value_difference=jnp.asarray(False))
        vector = jnp.asarray([.5, 0., 0.])
        ph = vlrecover._associative_evidence_one_session_jax(vector, arrays, 2, snapshot_indices=jnp.arange(n))
        rw = vlrecover._associative_evidence_one_session_jax(vector, arrays, 1, snapshot_indices=jnp.arange(n))
        for a, b in zip(ph[0], rw[0]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ph[1], rw[1])

    def test_fixed_alpha_diagnostic_reuses_saved_fits_without_optimization(self):
        from unittest.mock import patch
        context = tiny_context()
        bank = {}
        def replay(context, alpha, eta):
            grid, fields = vlendpoint.expected_reward_fields(
                context['reference'].grid_deg, context['reference'].event_fields)
            item = dict(alpha=alpha, eta=eta, grid=grid, fields=fields*alpha*(1+eta),
                        evidence=np.linspace(-1, 1, len(context['current']))*alpha*(1+eta),
                        associability=np.ones(len(context['current']))/(1+eta))
            bank[(float(eta), float(alpha))] = item
            return item
        with patch.object(profile, 'replay_alpha_eta', side_effect=replay):
            fitted = profile.profile_eta(context, alpha_grid=(.5,), n_folds=2,
                n_bootstrap=5, maxiter=5, refit_transition_readout=False,
                baseline_kwargs={'minimum_training_events': 5})
        signature = {key: fitted['config'][key] for key in
                     ('schema', 'input_hash', 'eta_levels', 'alpha_grid')}
        saved = dict(signature=signature, bank=bank)
        with (patch.object(profile, 'replay_alpha_eta', side_effect=AssertionError('No replay')),
              patch.object(profile, '_fit_transition', side_effect=AssertionError('No fit'))):
            result = profile.compare_fixed_alpha_eta(context, fitted, saved, alpha=.5, n_bootstrap=5)
        self.assertEqual(result['config']['n_new_fits'], 0)
        self.assertEqual(len(result['comparisons']), 3*7)
        reference = result['comparisons'].query("contrast == 'vs_reference' and eta == .5")
        np.testing.assert_allclose(reference.delta_composite, 0.)
        np.testing.assert_allclose(reference.endpoint_mean_separation_deg, 0., atol=1e-12)
        fixed = result['parameters'].query("mode == 'fixed_alpha_fixed_readout'")
        self.assertTrue(fixed.alpha.eq(.5).all())
        self.assertTrue(fixed.groupby('fold').rho.nunique().eq(1).all())
        refitted = result['comparisons'].query("mode == 'fixed_alpha_refitted_readout'")
        profiled = result['comparisons'].query("mode == 'profiled_alpha_refitted_readout'")
        np.testing.assert_allclose(refitted.delta_composite, profiled.delta_composite, atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'saved profile alpha_grid'):
            profile.compare_fixed_alpha_eta(context, fitted, saved, alpha=.25)
        mismatched = copy.deepcopy(context)
        mismatched['following'][0] = (mismatched['following'][0]+1) % 3
        with self.assertRaisesRegex(ValueError, 'must match'):
            profile.compare_fixed_alpha_eta(mismatched, fitted, saved)


if __name__ == '__main__':
    unittest.main(verbosity=2)
