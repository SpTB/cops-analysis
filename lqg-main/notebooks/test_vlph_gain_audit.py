"""Unchanged-PH sensitivity, known readout and prescribed-exposure safeguards."""
import unittest
from unittest.mock import patch

import numpy as np

import vlrecover
import vlrw_audit
import vlph_gain_audit as audit


def tiny_design():
    return dict(replay_kwargs=dict(belief_grid_shape=9, rw_value_difference_scale=.01),
        simulator_kwargs=dict(belief_grid_shape=9, sensorimotor_latency_sec=.2,
            beta_acquisition_value=1.2, beta_loss_value=1.2, beta_switch_value=1.2,
            condition_profile=[dict(acquisition_rate_per_s=.8, loss_rate_per_s=.05,
                                   switch_rate_per_s=.1)],
            environment_kwargs=dict(geometry=dict(normalized_unit_deg=10.792999250480166))))


class ProfileTests(unittest.TestCase):
    def test_profile_contains_references_and_scales_around_them(self):
        values = audit.alpha_candidates((.12943203646762824, .5, 1.))
        self.assertTrue(all(a in values for a in (.12943203646762824, .5, 1., .475, .525)))
        self.assertTrue(np.all((values > 0) & (values <= 1)))

    def test_expected_kl_nonnegative_and_zero_for_same_probabilities(self):
        p = np.array([[.2,.3,.5], [1.,0.,0.]])
        np.testing.assert_allclose(audit.expected_kl(p,p), 0)
        self.assertGreater(audit.expected_kl(p,np.full((2,3),1/3)).sum(), 0)

    def test_profile_uses_kl_and_ties_prefer_reference_alpha(self):
        specs = [(a,e) for e in (.1,.5) for a in (.2,.4,.6)]
        ri = specs.index((.4,.5))
        kl = np.array([4.,2.,3.,1.,0.,2.])
        self.assertEqual(audit.select_profile(kl,specs,eta=.1,reference_index=ri), 1)
        self.assertEqual(audit.select_profile(np.zeros(6),specs,eta=.1,reference_index=ri), 1)

    def test_known_readout_is_fixed_and_not_stage1_zero_controls(self):
        prepared, _ = vlrw_audit.prepare_case('reversal_typical', {},
            duration_sec=24.,dt=.1,grid_size=9)
        result = audit.attach_known_readout(prepared,tiny_design())
        self.assertEqual(float(result['beta_switch']),1.2)
        self.assertEqual(float(prepared['beta_switch']),0.)
        self.assertEqual(int(result['readout_delay_steps']),3)
        np.testing.assert_allclose(result['loss_rate'],.05)


@unittest.skipIf(vlrecover.jax is None,'Optional JAX unavailable')
class ProductionTests(unittest.TestCase):
    def test_identity_mass_and_full_eligibility_agree(self):
        prepared, _ = vlrw_audit.prepare_case('reversal_short_visits', {},
            duration_sec=24.,dt=.1,grid_size=9)
        trace = vlrecover.associative_internal_trace('pearce_hall',dict(alpha=.5,eta=.5),prepared)
        other,error = audit.credit_by_origin(prepared,trace)
        self.assertLess(error,1e-12)
        self.assertTrue(np.all((other[np.isfinite(other)]>=0) & (other[np.isfinite(other)]<=1)))
        self.assertGreater(np.nanmax(other),.1)

    def test_probability_bank_matches_original_readout_and_is_outcome_independent(self):
        prepared, _ = vlrw_audit.prepare_case('reversal_typical', {},duration_sec=24.,dt=.1,grid_size=9)
        prepared = audit.attach_known_readout(prepared,tiny_design())
        delta = np.linspace(-2,2,len(prepared['current_state']))[None,:]
        p,delayed = audit.probability_bank(delta,prepared,clipped=True)
        arrays = {k:vlrecover.jnp.asarray(v) for k,v in prepared.items()}
        expected,d = vlrecover._transition_nll_one_session_jax(
            vlrecover.jnp.asarray(np.clip(delta[0],-1,1)),arrays,return_probabilities=True)
        np.testing.assert_allclose(p[0],np.asarray(expected).reshape(-1,3),atol=1e-14)
        np.testing.assert_allclose(delayed[0],np.asarray(d).ravel())
        modified = dict(prepared, following_state=np.zeros_like(prepared['following_state']))
        modified['states_2d'] = prepared['states_2d'].copy()
        # Only the final next-state entry can change without altering current states.
        modified['states_2d'][:,-1] = 2
        other,_ = audit.probability_bank(delta,modified,clipped=True)
        np.testing.assert_array_equal(p,other)

    def test_tiny_full_audit_profiles_expected_predictions_not_imposed_events(self):
        with patch.object(vlrecover,'simulate_family_sessions',side_effect=AssertionError('No new behavior')):
            result = audit.analyze_case('reversal_typical',tiny_design(),duration_sec=24.,dt=.1,
                grid_size=9,reference_alphas=(.2,.8),alpha_grid=(.1,.2,.4,.8),
                eta_levels=(0.,.1,.5,1.),snapshot_sec=2.,bin_sec=2.)
        profiles = result['profiles']
        fixed = profiles.loc[profiles['mode']=='fixed_alpha'].set_index(['reference_alpha','eta','readout'])
        profiled = profiles.loc[profiles['mode']=='profiled_alpha'].set_index(['reference_alpha','eta','readout'])
        self.assertTrue((profiled.reference_kl_total<=fixed.reference_kl_total+1e-12).all())
        np.testing.assert_allclose(fixed.xs(.5,level='eta').reference_kl_total,0,atol=1e-12)
        checks = result['timings']
        self.assertLess(checks.reward_increment_parity.max(),1e-10)
        self.assertLess(checks.bank_parity.max(),1e-10)
        self.assertEqual(len(result['credit']),1)
        self.assertTrue(np.isfinite(profiles.raw_map_rms).all())
        self.assertGreater(len(result['pairs']),0)


if __name__=='__main__':
    unittest.main()
