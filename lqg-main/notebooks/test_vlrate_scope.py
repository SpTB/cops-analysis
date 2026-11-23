"""Associative rate options must not migrate task-informed CP replay models."""
import copy
import unittest

import numpy as np

import vlrecover
import vlsim


def tiny_cp_observed():
    """One 0.2-second observed history; array preparation only, no simulation."""
    state_parameters = dict(dt=.1, trial_acquisition_rate_per_s=1.,
        trial_loss_rate_per_s=.2, trial_switch_rate_per_s=.3,
        sensorimotor_latency_sec=.2, readout_delay_steps=3)
    task_parameters = dict(reward_update_hz=10., reward_threshold_points=250.,
        reward_block_length_range=(3, 5), reward_sigma_deg=3.5,
        reward_point_scalar=5., reward_duration_sec=.25,
        reward_min_shift_deg=5., reward_min_radius_deg=5., reward_max_radius_deg=10.)
    return dict(simulation_backend="jax", state_simulation=dict(
        states=np.zeros((1, 3), dtype=np.int32), parameters=state_parameters,
        sensory_target_mean_deg=np.zeros((1, 3, 2, 2)),
        sensory_target_sd_deg=np.full((1, 3, 2), .01)),
        environment=dict(geometry=dict(normalized_unit_deg=10.),
            parameters=task_parameters,
            reward_event_count=np.zeros((1, 2), dtype=np.int32),
            reward_event_times_sec=[np.array([])],
            reward_emission=dict(closeness=np.ones((1, 2))),
            target_position_deg=np.zeros((1, 3, 2, 2))))


def cp_config(mode):
    replay = dict(belief_grid_shape=5, prior_type="gaussian", prior_sd_deg=8.,
        rw_initial_reward_rate_per_s=.5, rw_sensory_sd_typical_speed_deg=1.,
        rw_sensory_beta_velocity=0., rw_initial_sensory_sd_deg=.01,
        rw_eligibility_time_constant_sec=.9, rw_refractory_period_sec=.25,
        ph_initial_associability=1., ph_outcome_interval_sec=1.,
        rw_value_difference_scale=.01, ideal_value_difference_scale=1.,
        clip_value_difference=False, threshold_sd_points=1.,
        associative_update=mode, associative_reference_area_deg2=1.,
        associative_max_rate_per_s=30.)
    return dict(replay_kwargs=replay, n_sessions=1,
        association=dict(beta_acquisition_value=1., beta_loss_value=1., beta_switch_value=1.))


@unittest.skipIf(vlrecover.jax is None, "Optional JAX unavailable")
class ChangePointScopeTests(unittest.TestCase):
    def test_rate_modes_preserve_cp_grid_field_width_and_default_alignment(self):
        observed = tiny_cp_observed()
        expected = vlrecover._prepare_change_point_jax_session(observed, cp_config("legacy"))
        np.testing.assert_array_equal(np.unique(expected["grid"][:, 0]), np.linspace(-10., 10., 5))
        self.assertEqual(float(expected["sensory_sd"].min()), 2.5)
        self.assertEqual(int(expected["readout_delay_steps"]), 2)
        for mode in ("rate_local", "rate_shared"):
            config = cp_config(mode)
            untouched = copy.deepcopy(config)
            actual = vlrecover._prepare_change_point_jax_session(observed, config)
            with self.subTest(mode=mode):
                for key in ("grid", "initial_shape", "initial_reward_rate", "maximum_shape",
                            "sensory_sd", "cue_sd", "initial_joint", "allowed_location",
                            "readout_delay_steps", "associative_update_code"):
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
                self.assertEqual(config, untouched)
                self.assertNotIn("sensory_mass_x", actual)

    def test_explicit_transition_alignment_is_preserved_for_cp(self):
        observed = tiny_cp_observed()
        for mode in ("legacy", "rate_local", "rate_shared"):
            config = cp_config(mode)
            config["transition_alignment"] = "simulator"
            actual = vlrecover._prepare_change_point_jax_session(observed, config)
            with self.subTest(mode=mode):
                self.assertEqual(int(actual["readout_delay_steps"]), 3)
                self.assertEqual(int(actual["associative_update_code"]), 0)
                self.assertEqual(config["transition_alignment"], "simulator")
                self.assertEqual(config["replay_kwargs"]["associative_update"], mode)

    def test_other_rate_knobs_do_not_change_cp_likelihood_arrays(self):
        observed = tiny_cp_observed()
        expected = vlrecover._prepare_change_point_jax_session(observed, cp_config("legacy"))
        config = cp_config("rate_shared")
        config["replay_kwargs"].update(associative_reference_area_deg2=4.,
                                       associative_max_rate_per_s=15.)
        actual = vlrecover._prepare_change_point_jax_session(observed, config)
        for key in ("grid", "initial_shape", "maximum_shape", "sensory_sd", "initial_joint",
                    "allowed_location", "threshold", "value_scale", "readout_delay_steps",
                    "associative_reference_area"):
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

    def test_invalid_unused_associative_options_do_not_break_cp_preparation(self):
        observed = tiny_cp_observed()
        config = cp_config("not-an-associative-model-option")
        config["replay_kwargs"].update(associative_reference_area_deg2=-1.,
                                       associative_max_rate_per_s=0.)
        actual = vlrecover._prepare_change_point_jax_session(observed, config)
        self.assertEqual(int(actual["associative_update_code"]), 0)
        self.assertEqual(float(actual["associative_reference_area"]), 1.)


class NumpyTaskInformedScopeTests(unittest.TestCase):
    def options(self):
        return dict(n_trials=1, trial_duration_sec=.3, dt=.1, belief_grid_shape=5,
                    acquisition_rate_per_s=1., loss_rate_per_s=.2, switch_rate_per_s=.3,
                    rw_sensory_sd_typical_speed_deg=1., reward_sensory_sd_deg=1.,
                    prior_sd_deg=8., seed=31, environment_seed=32, reward_error_seed=33,
                    environment_kwargs={"reward_block_length_range": (3, 5)})

    def test_unused_rate_options_do_not_change_ideal_or_cp_simulation(self):
        for simulate in (vlsim.simulate_ideal_learner_closed_loop,
                         vlsim.simulate_bayesian_change_point_closed_loop):
            expected = simulate(**self.options())
            for mode in ("rate_local", "rate_shared", "invalid-unused-option"):
                actual = simulate(**self.options(), associative_update=mode,
                    associative_reference_area_deg2=-1., associative_max_rate_per_s=0.)
                with self.subTest(simulator=simulate.__name__, mode=mode):
                    for key in ("states", "values", "value_difference_evidence_left_minus_right"):
                        np.testing.assert_array_equal(actual["state_simulation"][key],
                                                      expected["state_simulation"][key])
                    parameters = actual["state_simulation"]["parameters"]
                    self.assertEqual(parameters["associative_update"], "legacy")
                    self.assertEqual(parameters["associative_field_units"], "raw_shape")

    def test_ideal_and_no_learning_replay_ignore_unused_rate_options(self):
        observed = vlsim.simulate_ideal_learner_closed_loop(**self.options())
        observed["agent"] = "force-replay-not-the-generator-cache"
        for candidate in ("ideal_observer", "no_learning"):
            expected = vlsim._replay_value_evidence(observed, candidate, belief_grid_shape=5,
                                                  prior_sd_deg=8.)
            actual = vlsim._replay_value_evidence(observed, candidate, belief_grid_shape=5,
                prior_sd_deg=8., associative_update="invalid-unused-option",
                associative_reference_area_deg2=-1., associative_max_rate_per_s=0.)
            with self.subTest(candidate=candidate):
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
