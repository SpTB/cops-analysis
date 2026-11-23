"""NumPy/JAX recurrence, generation, gradient and bound parity for rate modes."""
import inspect
import unittest

import numpy as np

import vlrecover
import vlrate
import vlsim
from test_vlrate_numpy import simulation_options
from test_vlph_trace import tiny_prepared


CASES = (
    ("positive_evidence", dict(alpha=.6),
     vlsim.simulate_positive_event_accumulator_closed_loop, dict(positive_learning_rate=.6)),
    ("rescorla_wagner", dict(alpha=.6),
     vlsim.simulate_prediction_error_rw_closed_loop, dict(rw_learning_rate=.6)),
    ("pearce_hall", dict(alpha=.6, eta=.4),
     vlsim.simulate_pearce_hall_closed_loop, dict(learning_rate_scale=.6, associability_rate=.4)),
    ("dual_timescale", dict(alpha_fast=.6, alpha_slow=.2, alpha_gap=.5, fast_weight=.7),
     vlsim.simulate_dual_timescale_prediction_error_closed_loop,
     dict(fast_learning_rate=.6, slow_learning_rate=.2, fast_weight=.7)),
)


def rate_config(mode, **overrides):
    common = {
        name: parameter.default
        for name, parameter in inspect.signature(
            vlsim.simulate_ideal_learner_closed_loop).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    common.update(simulation_options(
        n_trials=2, trial_duration_sec=.8, associative_update=mode,
        reward_error_seed=2035, jax_precision="float64"))
    common.update(overrides)
    replay = dict(common)
    replay.update(ideal_value_difference_scale=1., rw_value_difference_scale=.01)
    return dict(
        association={name: common[name] for name in (
            "beta_acquisition_value", "beta_loss_value", "beta_switch_value")},
        replay_kwargs=replay, simulator_kwargs=common, jax_precision="float64")


@unittest.skipIf(vlrecover.jax is None, "Optional JAX unavailable")
class JaxRateTests(unittest.TestCase):
    def test_nontracking_hazard_is_zero_but_local_residual_credit_can_decay(self):
        for mode in ("rate_local", "rate_shared"):
            arrays = tiny_prepared()
            arrays.update(vlrate.prepared_metadata(
                arrays["grid"], {"associative_update": mode}))
            arrays["initial_reward_rate"] = np.asarray(1.)
            arrays["event_count"][:] = 0
            trace = vlrecover.associative_internal_trace(
                "pearce_hall", dict(alpha=.6, eta=.4), arrays)
            nontracking = arrays["current_state"] == 2
            np.testing.assert_array_equal(
                trace["omission_surprise_pre_segment"][nontracking], 0.)
            np.testing.assert_allclose(
                trace["associability_post_step"][nontracking],
                trace["associability_pre_step"][nontracking]*np.exp(-.4*.1),
                atol=1e-15)
            if mode == "rate_shared":
                np.testing.assert_array_equal(trace["negative_update_l1"][nontracking], 0.)
            else:
                self.assertTrue(np.all(trace["negative_update_l1"][nontracking] > 0.))

    def test_numpy_generation_matches_jax_replay_all_families_and_modes(self):
        for mode in ("legacy", "rate_local", "rate_shared"):
            config = rate_config(mode)
            for family, parameters, simulator, sim_parameters in CASES:
                with self.subTest(mode=mode, family=family):
                    common = dict(config["simulator_kwargs"])
                    common.pop("jax_precision")
                    observed = simulator(**sim_parameters, **common)
                    arrays = vlrecover._prepare_associative_jax_session(observed, config)
                    trace = vlrecover.associative_internal_trace(family, parameters, arrays)
                    expected = observed["state_simulation"][
                        "value_difference_evidence_left_minus_right"].ravel()
                    np.testing.assert_allclose(trace["delta_pre_step"], expected,
                                               atol=2e-13, rtol=2e-12)
                    np.testing.assert_allclose(
                        trace["associability_pre_step"],
                        observed["state_simulation"]["associability"].ravel(),
                        atol=2e-13, rtol=2e-12)
                    blocked = trace["eligible_duration_sec"] == 0.
                    self.assertTrue(blocked.any())
                    np.testing.assert_array_equal(trace["negative_update_l1"][blocked], 0.)
                    # Includes trial onset's extremely narrow sensory cue.
                    self.assertLess(arrays["cue_sd"].min(), .01)

    def test_jax_generated_evidence_matches_independent_numpy_replay(self):
        for mode in ("legacy", "rate_local", "rate_shared"):
            config = rate_config(mode)
            for family, parameters, _, _ in CASES:
                with self.subTest(mode=mode, family=family):
                    observed = vlrecover._simulate_one_associative_session_jax(
                        family, parameters, config["simulator_kwargs"])
                    actual = vlrecover._candidate_evidence(observed, family, parameters, config)
                    np.testing.assert_allclose(
                        actual, observed["state_simulation"][
                            "value_difference_evidence_left_minus_right"],
                        atol=2e-13, rtol=2e-12)

    def test_forward_gradients_match_finite_difference_and_trace_evidence(self):
        for mode in ("rate_local", "rate_shared"):
            config = rate_config(mode)
            common = dict(config["simulator_kwargs"])
            common.pop("jax_precision")
            observed = vlsim.simulate_pearce_hall_closed_loop(
                learning_rate_scale=.6, associability_rate=.4, **common)
            arrays = vlrecover._prepare_associative_jax_session(observed, config)
            arrays = {key: vlrecover.jnp.asarray(value) for key, value in arrays.items()}
            for family, parameters, _, _ in CASES:
                with self.subTest(mode=mode, family=family):
                    vector = vlrecover.jnp.asarray(vlrecover._encode_parameters(family, parameters))
                    code = vlrecover._ASSOCIATIVE_FAMILY_CODES[family]
                    weight = vlrecover.jnp.linspace(.1, 1., len(arrays["onset"]))
                    def objective(candidate):
                        evidence = vlrecover._associative_evidence_one_session_jax(
                            candidate, arrays, code)
                        return vlrecover.jnp.sum(weight*evidence)
                    objective = vlrecover.jax.jit(objective)
                    gradient = np.asarray(vlrecover.jax.jacfwd(objective)(vector))
                    finite = []
                    for index in range(len(vector)):
                        offset = np.zeros(len(vector)); offset[index] = 1e-5
                        finite.append(float((objective(vector+offset)-objective(vector-offset))/(2e-5)))
                    self.assertTrue(np.isfinite(gradient).all())
                    np.testing.assert_allclose(gradient, finite, atol=3e-8, rtol=2e-5)

    def test_extreme_gain_reports_clipping_and_preserves_numpy_parity(self):
        for mode in ("rate_local", "rate_shared"):
            config = rate_config(mode, associative_reference_area_deg2=1e5,
                                 associative_max_rate_per_s=.501)
            common = dict(config["simulator_kwargs"])
            common.pop("jax_precision")
            observed = vlsim.simulate_pearce_hall_closed_loop(
                learning_rate_scale=.6, associability_rate=.4, **common)
            arrays = vlrecover._prepare_associative_jax_session(observed, config)
            trace = vlrecover.associative_internal_trace(
                "pearce_hall", dict(alpha=.6, eta=.4), arrays)
            np.testing.assert_allclose(
                trace["delta_pre_step"], observed["state_simulation"][
                    "value_difference_evidence_left_minus_right"].ravel(),
                atol=2e-13, rtol=2e-12)
            self.assertGreater(trace["negative_clip_l1"].sum(), 0.)
            self.assertGreater(trace["positive_clip_l1"].sum(), 0.)
            rate = observed["belief"]["associative_final_rate_per_s"]
            self.assertTrue(np.isfinite(rate).all())
            self.assertGreaterEqual(rate.min(), 1e-9)
            self.assertLessEqual(rate.max(), .501)


if __name__ == "__main__":
    unittest.main()
