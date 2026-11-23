"""Validation infrastructure must preserve provenance and separate fit controls."""
import copy
import unittest
import numpy as np
import pandas as pd
import vlrate_validation as validation


def small_config():
    return dict(replay_kwargs=dict(belief_grid_shape=31,rw_value_difference_scale=.001),
        simulator_kwargs=dict(environment_kwargs=dict(geometry=dict(normalized_unit_deg=10.))),
        n_sessions=1)


class ConfigurationTests(unittest.TestCase):
    def test_physical_scale_anchored_once_not_per_candidate(self):
        original = small_config()
        snapshot = copy.deepcopy(original)
        first = validation.rate_configuration(original,"rate_local",grid_size=61)
        second = validation.rate_configuration(first,"rate_shared",grid_size=21)
        self.assertEqual(original,snapshot)
        self.assertEqual(first["replay_kwargs"]["rw_initial_reward_rate_per_s"],.5)
        self.assertEqual(first["transition_alignment"],"simulator")
        self.assertEqual(first["replay_kwargs"]["rw_value_difference_scale"],.001/(20/30)**2)
        self.assertEqual(first["replay_kwargs"]["rw_value_difference_scale"],
                         second["replay_kwargs"]["rw_value_difference_scale"])

    def test_legacy_remains_original_scale(self):
        config = validation.rate_configuration(small_config(),"legacy")
        self.assertEqual(config["replay_kwargs"]["rw_value_difference_scale"],.001)
        self.assertFalse(config["resume_legacy_checkpoints"])

    def test_invalid_configuration_rejected(self):
        for kwargs in (dict(update="wrong"),dict(update="rate_local",grid_size=2),
                       dict(update="rate_local",initial_rate=0),
                       dict(update="rate_local",maximum_rate_per_s=.1)):
            with self.assertRaises(ValueError):
                validation.rate_configuration(small_config(),**kwargs)


class RecoverySummaryTests(unittest.TestCase):
    def test_profile_and_known_alpha_can_differ(self):
        bank = pd.DataFrame(dict(alpha=[.5,.5,.1,.1],eta=[.1,.5,.1,.5],nll=[10.,9.,8.,11.]))
        result = validation.summarize_recovery_bank(bank,.5,.5)
        self.assertEqual(result["recovered_eta"],.1)
        self.assertEqual(result["recovered_eta_known_alpha"],.5)
        self.assertEqual(result["eta_profile_margin"],1.)
        self.assertFalse(result["exact_eta_grid_recovery"])

    def test_missing_truth_is_not_silently_used_as_recovery(self):
        bank = validation.candidate_table(alphas=(.5,),etas=(.1,1.)).assign(nll=0.)
        with self.assertRaisesRegex(ValueError,"Generating parameters"):
            validation.summarize_recovery_bank(bank,.5,.5)

    def test_candidate_grid_is_explicit_and_validated(self):
        self.assertEqual(len(validation.candidate_table()),30)
        for kwargs in (dict(alphas=(-.1,)),dict(etas=(np.nan,)),dict(etas=())):
            with self.assertRaises(ValueError):
                validation.candidate_table(**kwargs)


class ControlledPreparationTests(unittest.TestCase):
    def test_new_modes_keep_fixed_domain_and_physical_half_rate(self):
        for grid in (21,31,61):
            for mode in ("rate_local","rate_shared"):
                arrays = validation.controlled_arrays(mode,grid_size=grid,duration=5.)
                area = float(arrays["grid_cell_area"])
                self.assertAlmostEqual(area*grid**2,(2*10.793)**2)
                np.testing.assert_allclose(arrays["initial_shape"],.5)
                self.assertEqual(float(arrays["initial_reward_rate"]),1.)
                self.assertEqual(float(arrays["maximum_shape"]),30.)

    def test_legacy_initialization_remains_unmodified(self):
        arrays = validation.controlled_arrays("legacy",grid_size=21,duration=5.)
        np.testing.assert_allclose(arrays["initial_shape"],1.)
        self.assertEqual(float(arrays["initial_reward_rate"]),.5)
        self.assertAlmostEqual(float(arrays["grid"][:,0].max()),10.793)


class MetricUnitsTests(unittest.TestCase):
    def test_update_integrals_account_for_cell_area_and_legacy_multiplier(self):
        grid = np.array([(x,y) for y in (0.,2.,4.) for x in (0.,2.,4.)])
        prepared = dict(grid=grid,grid_cell_area=np.asarray(4.),initial_reward_rate=np.asarray(.5),
                        maximum_shape=np.asarray(30.),clip_value_difference=np.asarray(False))
        trace = dict(eligible_duration_pre_reward_sec=np.array([1.,1.]),
            eligible_duration_post_reward_sec=np.zeros(2),has_reward=np.array([True,False]),
            expected_rate_pre_segment_per_s=np.ones(2)*.5,
            expected_rate_post_segment_per_s=np.ones(2)*.5,delta_pre_step=np.zeros(2),
            reward_surprise=np.array([.6,np.nan]),associability_pre_step=np.ones(2),
            negative_update_l1=np.array([2.,3.]),positive_update_l1=np.array([1.,0.]),
            negative_clip_l1=np.array([.1,0.]),positive_clip_l1=np.zeros(2),
            field_min_post_step=np.ones(2),field_max_post_step=np.ones(2)*2.)
        result = validation.trace_metrics(trace,prepared)
        self.assertEqual(result["total_negative_update_l1"],5.)
        self.assertEqual(result["total_negative_update_l1_physical_spatial_integral"],10.)
        self.assertEqual(result["minimum_physical_rate_per_s"],.5)
        self.assertEqual(result["maximum_physical_rate_per_s"],1.)


if __name__ == "__main__":
    unittest.main()
