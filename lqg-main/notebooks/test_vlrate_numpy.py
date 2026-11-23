"""Opt-in physical-rate simulation/replay contracts and legacy protection."""
import copy
import unittest

import numpy as np

import vlsim


def simulation_options(**overrides):
    options = dict(
        n_trials=3, trial_duration_sec=4., dt=.1,
        acquisition_rate_per_s=1., loss_rate_per_s=.2,
        switch_rate_per_s=.3, belief_grid_shape=11,
        rw_sensory_sd_typical_speed_deg=1., reward_sensory_sd_deg=1.,
        value_difference_scale=.01, clip_value_difference=False,
        environment_kwargs={"reward_threshold_points": 20.},
        seed=2036, environment_seed=2027,
    )
    options.update(overrides)
    return options


class NumpyRateTests(unittest.TestCase):
    def test_explicit_legacy_is_bitwise_default(self):
        default = vlsim.simulate_pearce_hall_closed_loop(
            learning_rate_scale=.6, associability_rate=.4, **simulation_options())
        explicit = vlsim.simulate_pearce_hall_closed_loop(
            learning_rate_scale=.6, associability_rate=.4,
            **simulation_options(associative_update="legacy"))
        for key in ("states", "values", "associability",
                    "value_difference_evidence_left_minus_right"):
            np.testing.assert_array_equal(
                default["state_simulation"][key], explicit["state_simulation"][key])

    def test_simulation_matches_forced_replay_all_associative_families(self):
        cases = (
            (vlsim.simulate_positive_event_accumulator_closed_loop,
             dict(positive_learning_rate=.6), "positive_event", dict(
                 rw_positive_learning_rate=.6, rw_negative_learning_rate=0.)),
            (vlsim.simulate_prediction_error_rw_closed_loop,
             dict(rw_learning_rate=.6), "rw", dict(
                 rw_positive_learning_rate=.6, rw_negative_learning_rate=.6)),
            (vlsim.simulate_pearce_hall_closed_loop,
             dict(learning_rate_scale=.6, associability_rate=.4), "pearce_hall", dict(
                 rw_positive_learning_rate=.6, rw_negative_learning_rate=.6,
                 ph_associability_rate=.4)),
            (vlsim.simulate_dual_timescale_prediction_error_closed_loop,
             dict(fast_learning_rate=.6, slow_learning_rate=.2, fast_weight=.7),
             "dual", dict(dual_fast_learning_rate=.6, dual_slow_learning_rate=.2,
                          dual_fast_weight=.7)),
        )
        for mode in ("legacy", "rate_local", "rate_shared"):
            for function, kwargs, candidate, replay_kwargs in cases:
                with self.subTest(mode=mode, candidate=candidate):
                    result = function(**kwargs, **simulation_options(associative_update=mode))
                    expected = result["state_simulation"][
                        "value_difference_evidence_left_minus_right"]
                    # Deliberately disable the same-candidate shortcut.
                    replay_history = copy.deepcopy(result)
                    replay_history["agent"] = "force_exact_replay"
                    actual = vlsim._replay_value_evidence(
                        replay_history, candidate, belief_grid_shape=11,
                        rw_value_difference_scale=.01, clip_value_difference=False,
                        associative_update=mode, **replay_kwargs)
                    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)

    def test_new_mode_shortcut_cannot_reuse_different_units_or_grid(self):
        result = vlsim.simulate_pearce_hall_closed_loop(
            learning_rate_scale=.6, associability_rate=.4,
            **simulation_options(associative_update="rate_local"))
        result["state_simulation"]["value_difference_evidence_left_minus_right"][:] = 123.
        kwargs = dict(belief_grid_shape=11, rw_value_difference_scale=.01,
                      clip_value_difference=False, rw_positive_learning_rate=.6,
                      rw_negative_learning_rate=.6, ph_associability_rate=.4,
                      associative_update="rate_local")
        np.testing.assert_array_equal(vlsim._replay_value_evidence(
            result, "pearce_hall", **kwargs), 123.)
        for changes in (
            dict(associative_update="legacy"),
            dict(associative_update="rate_shared"),
            dict(associative_reference_area_deg2=2.),
            dict(associative_max_rate_per_s=20.),
            dict(rw_initial_reward_rate_per_s=.4),
            dict(belief_grid_shape=13),
        ):
            actual = vlsim._replay_value_evidence(
                result, "pearce_hall", **dict(kwargs, **changes))
            self.assertFalse(np.any(actual == 123.), changes)

    def test_eta_zero_equals_rw_for_both_new_formulations(self):
        for mode in ("rate_local", "rate_shared"):
            kwargs = simulation_options(associative_update=mode)
            rw = vlsim.simulate_prediction_error_rw_closed_loop(rw_learning_rate=.6, **kwargs)
            ph = vlsim.simulate_pearce_hall_closed_loop(
                learning_rate_scale=.6, associability_rate=0., **kwargs)
            for key in ("states", "values", "associability"):
                np.testing.assert_array_equal(
                    rw["state_simulation"][key], ph["state_simulation"][key])
            np.testing.assert_array_equal(
                rw["belief"]["associative_final_rate_per_s"],
                ph["belief"]["associative_final_rate_per_s"])

    def test_flat_readout_is_exactly_grid_invariant(self):
        expected = None
        for n in (11, 21, 31):
            result = vlsim.simulate_prediction_error_rw_closed_loop(
                rw_learning_rate=0., **simulation_options(
                    n_trials=1, trial_duration_sec=.4, belief_grid_shape=n,
                    prior_type="uniform", associative_update="rate_shared"))
            values = result["state_simulation"]["values"]
            half_range = result["environment"]["geometry"]["normalized_unit_deg"]
            np.testing.assert_allclose(values, 1./(2*half_range)**2, atol=1e-17)
            if expected is not None:
                np.testing.assert_allclose(values, expected, atol=1e-17)
            expected = values

    def test_positive_gain_independent_of_initial_rate(self):
        results = []
        for rate in (.1, .5):
            results.append(vlsim.simulate_positive_event_accumulator_closed_loop(
                positive_learning_rate=.6, **simulation_options(
                    associative_update="rate_local", prior_type="uniform",
                    rw_initial_reward_rate_per_s=rate,
                    beta_acquisition_value=0., beta_loss_value=0., beta_switch_value=0.)))
        np.testing.assert_array_equal(
            results[0]["state_simulation"]["states"], results[1]["state_simulation"]["states"])
        np.testing.assert_allclose(
            results[0]["belief"]["associative_final_rate_per_s"]-.1,
            results[1]["belief"]["associative_final_rate_per_s"]-.5,
            atol=3e-15, rtol=2e-13)

    def test_refractory_freezes_learning_and_associability(self):
        for mode in ("rate_local", "rate_shared"):
            result = vlsim.simulate_pearce_hall_closed_loop(
                learning_rate_scale=.6, associability_rate=.4,
                **simulation_options(
                    n_trials=1, trial_duration_sec=.5,
                    associative_update=mode, rw_refractory_period_sec=10.,
                    environment_kwargs={"reward_threshold_points": 20.,
                                        "reward_duration_sec": 10.},
                    store_reward_event_snapshots=True))
            rows = result["belief"]["reward_event_snapshots"]
            maps = result["belief"]["reward_event_snapshot_beliefs"]
            last_after = maps[np.flatnonzero(rows["phase"].eq("post_reward"))[-1]]
            np.testing.assert_allclose(
                last_after, result["belief"]["snapshot_beliefs"][-1], atol=1e-9)
            associability = result["state_simulation"]["associability"][0]
            np.testing.assert_array_equal(associability[1:], associability[1])

    def test_ph_no_cue_does_not_manufacture_expected_reward(self):
        # Current-cue reward hazard is zero in N, independently of residual
        # eligibility. Both new formulations therefore share N surprise.
        for mode in ("rate_local", "rate_shared"):
            result = vlsim.simulate_pearce_hall_closed_loop(
                learning_rate_scale=.6, associability_rate=.4,
                **simulation_options(
                    n_trials=1, trial_duration_sec=.5,
                    associative_update=mode, initial_tracking_probability=0.,
                    acquisition_rate_per_s=0.))
            initial = result["belief"]["snapshot_beliefs"][0]
            np.testing.assert_allclose(initial, result["belief"]["snapshot_beliefs"][-1],
                                       atol=3e-18, rtol=3e-16)
            t = np.arange(5)*.1
            np.testing.assert_allclose(result["state_simulation"]["associability"][0, :5],
                                       np.exp(-.4*t), atol=1e-15)

    def test_invalid_rate_configuration_rejected(self):
        for invalid in (
            dict(associative_update="unrecognized"),
            dict(associative_update="rate_local", associative_max_rate_per_s=.5),
            dict(associative_reference_area_deg2=0.),
        ):
            with self.assertRaises(ValueError):
                vlsim.simulate_prediction_error_rw_closed_loop(
                    **simulation_options(**invalid))


if __name__ == "__main__":
    unittest.main()
