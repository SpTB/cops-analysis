"""Independent regression tests for the surprise-gated empirical learner.

Default tests are NumPy-only. Opt into tiny CPU JAX parity/derivative checks
with RUN_SURPRISE_JAX_TESTS=1 and JAX_PLATFORMS=cpu. No empirical fit is run.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlfitting_learners as reference
import vlfitting_surprise as surprise


def history(count=6, *, initial=None, interval=.25, reorder=True):
    """Small hand-constructed history, with exact binary epoch intervals."""
    axis = np.array([-1., 0., 1.])
    fx = np.tile([[1., 0., 0.], [0., 0., 1.]], (count, 1, 1))
    fy = np.tile([[0., 1., 0.], [0., 1., 0.]], (count, 1, 1))
    onset = 1_790_000_000. + np.arange(count) * interval
    events = np.zeros((count, 2))
    counts = np.zeros(count, int)
    for row in (1, 3, 4):
        if row < count:
            counts[row] = 1
            events[row, 0] = onset[row] + interval / 2
    observed = np.ones(count, bool)
    if count > 3:
        observed[3] = False
    reset = np.zeros(count, bool)
    reset[[0, count // 2]] = True
    order = np.roll(np.arange(count), 1) if reorder else np.arange(count)
    xx, yy = np.meshgrid(axis, axis)
    return dict(
        n_steps=count, axis=axis, grid=np.column_stack((xx.ravel(), yy.ravel())),
        grid_cell_area=1., initial_shape=(np.full(9, .5) if initial is None else np.asarray(initial, float)),
        factor_x=fx, factor_y=fy, probabilities=np.tile([.8, .15], (count, 1)),
        onset=onset, offset=onset+interval, trial_start=reset,
        event_times=events, event_count=counts, learning_interval_observed=observed,
        order=order, inverse_order=np.argsort(order), credit_scale=1., readout_scale=1.,
        eligibility_tau=.9, refractory_period=.25, maximum_rate=30., value_scale=1.,
        texture_center_px=np.array([100., 100.]), px_per_degree=10.,
        reward_map_rect_px=np.array([80., 80., 120., 120.]), jax_precision="float64",
    )


def states_for(prepared, gains=None, persistence=10.):
    states = []
    def observe(state):
        states.append({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()})
    values = surprise.replay_values(
        gains or dict(gain_base=.7, gain_high=2.5), prepared,
        persistence_sec=persistence, engine="numpy", state_callback=observe,
    )
    return values, states


def state_at(states, phase, row):
    matches = [s for s in states if s["phase"] == phase and s["ordered_row"] == row]
    if len(matches) != 1:
        raise AssertionError(f"Expected one {phase} state at {row}, got {len(matches)}")
    return matches[0]


class DetectorTests(unittest.TestCase):
    def test_equal_predictive_rates_are_neutral(self):
        for rate in (.001, .5, 4.):
            for duration in (0., .03, 2.):
                for count in (0, 1, 2):
                    with self.subTest(rate=rate, duration=duration, count=count):
                        self.assertAlmostEqual(float(surprise.detector_increment(
                            rate, rate, duration, event_count=count)), 0., places=14)

    def test_zero_tracking_mass_is_neutral_even_at_release(self):
        self.assertEqual(float(surprise.detector_increment(0., 0., 1., event_count=0)), 0.)
        self.assertEqual(float(surprise.detector_increment(0., 0., 0., event_count=1)), 0.)

    def test_reward_at_underpredicted_location_favors_flat(self):
        actual = surprise.detector_increment(.1, .5, 0., event_count=1)
        self.assertAlmostEqual(float(actual), np.log(5.), places=13)

    def test_expected_hotspot_reward_supports_current_map(self):
        actual = surprise.detector_increment(2., .5, 0., event_count=1)
        self.assertAlmostEqual(float(actual), np.log(.25), places=13)

    def test_omission_at_old_hotspot_favors_flat(self):
        actual = surprise.detector_increment(2., .5, 1., event_count=0)
        self.assertAlmostEqual(float(actual), 1.5, places=13)

    def test_omission_at_predicted_low_rate_supports_current_map(self):
        actual = surprise.detector_increment(.1, .5, 1., event_count=0)
        self.assertAlmostEqual(float(actual), -.4, places=13)

    def test_positive_reference_and_zero_current_is_finite(self):
        actual = surprise.detector_increment(0., .5, 0., event_count=1)
        self.assertTrue(np.isfinite(actual))
        self.assertGreater(float(actual), 0.)

    def test_reward_log_ratio_is_invariant_to_tiny_common_rate_scale(self):
        for scale in (1., 1e-30, 1e-200):
            with self.subTest(scale=scale):
                actual = surprise.detector_increment(.1*scale, .5*scale, 0., event_count=1)
                self.assertAlmostEqual(float(actual), np.log(5.), places=12)

    def test_readiness_has_declared_scale_and_bounds(self):
        self.assertEqual(float(surprise.readiness(0.)), 0.)
        self.assertAlmostEqual(float(surprise.readiness(np.log(2.))), .5, places=14)
        for z in (0., .001, 1., 10., 1000.):
            a = float(surprise.readiness(z))
            self.assertGreaterEqual(a, 0.)
            self.assertLessEqual(a, 1.)


class NumpyReplayTests(unittest.TestCase):
    def test_equal_gains_reproduce_rw_at_multiple_persistences(self):
        prepared = history()
        for gain in (0., .7, 2.):
            expected = reference.replay_values(
                "rescorla_wagner", dict(alpha=gain), copy.deepcopy(prepared), engine="numpy")
            for persistence in (.1, 10., 100.):
                with self.subTest(gain=gain, persistence=persistence):
                    actual = surprise.replay_values(dict(gain_base=gain, gain_high=gain),
                        copy.deepcopy(prepared), persistence_sec=persistence, engine="numpy")
                    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-15)

    def test_uniform_zero_baseline_has_no_spatial_surprise(self):
        prepared = history()
        values, states = states_for(prepared, dict(gain_base=0., gain_high=4.))
        for state in states:
            self.assertAlmostEqual(float(state["z"]), 0., places=13)
            self.assertAlmostEqual(float(state["associability"]), 0., places=13)
            self.assertAlmostEqual(float(state["gain"]), 0., places=13)
            np.testing.assert_array_equal(state["rate"], prepared["initial_shape"])
        expected = reference.replay_values("rescorla_wagner", dict(alpha=0.), prepared, engine="numpy")
        np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-15)

    def test_gain_stays_between_baseline_and_high(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        _, states = states_for(history(initial=initial))
        self.assertEqual(float(states[0]["z"]), 0.)
        self.assertEqual(float(states[0]["gain"]), .7)
        self.assertTrue(any(s["z"] > 0 for s in states))
        for s in states:
            expected = .7+(2.5-.7)*(1.-np.exp(-s["z"]))
            self.assertAlmostEqual(float(s["gain"]), float(expected), places=13)
            self.assertGreaterEqual(s["gain"], .7-1e-14)
            self.assertLessEqual(s["gain"], 2.5+1e-14)

    def test_missing_interval_freezes_detector_and_field(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        prepared = history(count=3, initial=initial, reorder=False)
        prepared["event_count"][:] = 0
        prepared["event_times"][:] = 0
        prepared["probabilities"][:] = [1., 0.]
        prepared["learning_interval_observed"][1] = False
        _, states = states_for(prepared)
        first = state_at(states, "post_step", 0)
        missing = state_at(states, "post_step", 1)
        self.assertGreater(first["z"], 0.)
        self.assertEqual(first["z"], missing["z"])
        np.testing.assert_array_equal(first["rate"], missing["rate"])
        np.testing.assert_array_equal(missing["eligibility"], np.zeros(9))

    def test_censored_reward_does_not_change_readiness_or_field(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        prepared = history(count=3, initial=initial, reorder=False)
        prepared["probabilities"][:] = [1., 0.]
        prepared["learning_interval_observed"][1] = False
        _, states = states_for(prepared)
        previous = state_at(states, "post_step", 0)
        before = state_at(states, "pre_reward", 1)
        after = state_at(states, "post_reward", 1)
        self.assertGreater(previous["z"], 0.)
        self.assertEqual(before["z"], previous["z"])
        self.assertEqual(after["z"], previous["z"])
        np.testing.assert_array_equal(after["rate"], previous["rate"])

    def test_zero_tracking_cue_freezes_detector_not_ordinary_omission(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        prepared = history(count=2, initial=initial, reorder=False)
        prepared["event_count"][:] = 0
        prepared["event_times"][:] = 0
        prepared["probabilities"][:] = [[1., 0.], [0., 0.]]
        _, states = states_for(prepared)
        previous = state_at(states, "post_step", 0)
        nontracking = state_at(states, "post_step", 1)
        self.assertGreater(previous["z"], 0.)
        self.assertEqual(nontracking["z"], previous["z"])
        np.testing.assert_array_equal(nontracking["rate"], previous["rate"])

    def test_persistence_decays_neutral_positive_evidence_at_declared_rate(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        probe = history(count=1, initial=initial, reorder=False)
        probe["event_count"][:] = 0
        probe["probabilities"][:] = [1., 0.]
        _, first_states = states_for(probe)
        first = state_at(first_states, "post_step", 0)
        r = first["rate"]
        left_fraction = (r.mean()-r[5])/(r[3]-r[5])
        self.assertTrue(0 < left_fraction < 1)
        final_z = {}
        for persistence in (.1, 10.):
            prepared = history(count=2, initial=initial, reorder=False)
            prepared["event_count"][:] = 0
            prepared["event_times"][:] = 0
            prepared["probabilities"][:] = [[1., 0.], [left_fraction, 1-left_fraction]]
            prepared["trial_start"][:] = True
            _, states = states_for(prepared, persistence=persistence)
            previous = state_at(states, "post_step", 0)
            following = state_at(states, "post_step", 1)
            expected = previous["z"]*np.exp(-.25/persistence)
            self.assertAlmostEqual(following["z"], expected, places=12)
            final_z[persistence] = following["z"]
        self.assertGreater(final_z[10.], final_z[.1])

    def test_constant_rate_detector_has_exact_subdivision_semigroup(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        terminal = []
        for count, interval in ((1, 1.), (4, .25)):
            prepared = history(count=count, interval=interval, initial=initial, reorder=False)
            prepared["event_count"][:] = 0
            prepared["event_times"][:] = 0
            prepared["probabilities"][:] = [1., 0.]
            prepared["learning_interval_observed"][:] = True
            _, states = states_for(prepared, dict(gain_base=0., gain_high=0.))
            terminal.append(state_at(states, "post_step", count-1)["z"])
        expected = 10.*(-np.expm1(-1./10.))*(initial[3]-initial.mean())
        np.testing.assert_allclose(terminal, [expected, expected], rtol=1e-13, atol=1e-14)

    def test_trial_start_preserves_readiness_but_clears_eligibility(self):
        initial = np.full(9, .1)
        initial[3] = 2.
        prepared = history(count=2, initial=initial, reorder=False)
        prepared["event_count"][:] = 0
        prepared["event_times"][:] = 0
        prepared["probabilities"][:] = [1., 0.]
        prepared["trial_start"][:] = True
        _, states = states_for(prepared)
        previous = state_at(states, "post_step", 0)
        next_start = state_at(states, "pre_step", 1)
        self.assertGreater(previous["z"], 0.)
        self.assertEqual(next_start["z"], previous["z"])
        self.assertEqual(next_start["gain"], previous["gain"])
        np.testing.assert_array_equal(next_start["eligibility"], np.zeros(9))

    def test_reward_uses_pre_event_gain_and_pre_update_evidence(self):
        initial = np.ones(9)
        initial[3] = .1
        prepared = history(count=1, initial=initial, reorder=False)
        prepared["probabilities"][:] = [1., 0.]
        prepared["event_count"][0] = 1
        prepared["event_times"][0, 0] = prepared["onset"][0]+.125
        _, states = states_for(prepared)
        before = state_at(states, "pre_reward", 0)
        after = state_at(states, "post_reward", 0)
        self.assertEqual(before["gain"], .7)
        self.assertEqual(before["z"], 0.)
        expected = np.clip(before["rate"]+before["gain"]*before["eligibility"], 1e-9, 30.)
        np.testing.assert_allclose(after["rate"], expected, rtol=1e-14, atol=1e-15)
        self.assertGreater(after["z"], 0.)
        self.assertGreater(after["gain"], before["gain"])
        expected_evidence = np.log(before["rate"].mean()/before["rate"][3])
        self.assertAlmostEqual(float(after["z"]), expected_evidence, places=12)

    def test_forced_refractory_tail_adds_no_evidence_or_decay(self):
        initial = np.ones(9)
        initial[3] = .1
        prepared = history(count=1, initial=initial, reorder=False)
        prepared["probabilities"][:] = [1., 0.]
        prepared["event_count"][0] = 1
        prepared["event_times"][0, 0] = prepared["onset"][0]+.125
        _, states = states_for(prepared)
        released = state_at(states, "post_reward", 0)
        tail = state_at(states, "post_step", 0)
        self.assertGreater(released["z"], 0.)
        self.assertEqual(tail["z"], released["z"])
        np.testing.assert_array_equal(tail["rate"], released["rate"])

    def test_reward_detector_does_not_depend_on_soft_tracking_mass(self):
        initial = np.ones(9)
        initial[3] = .1
        expected = np.log(initial.mean()/initial[3])
        for mass in (1., 1e-30, 1e-200):
            prepared = history(count=1, initial=initial, reorder=False)
            prepared["probabilities"][:] = [mass, 0.]
            prepared["event_count"][0] = 1
            prepared["event_times"][0, 0] = prepared["onset"][0]
            _, states = states_for(prepared, dict(gain_base=0., gain_high=0.))
            after = state_at(states, "post_reward", 0)
            with self.subTest(mass=mass):
                self.assertAlmostEqual(float(after["z"]), expected, places=12)
                np.testing.assert_array_equal(after["rate"], initial)

    def test_release_inside_forced_refractory_does_not_add_evidence(self):
        initial = np.ones(9)
        initial[3] = .1
        prepared = history(count=1, initial=initial, reorder=False)
        prepared["probabilities"][:] = [1., 0.]
        prepared["event_count"][0] = 2
        prepared["event_times"][0] = prepared["onset"][0]+np.array([.125, .1875])
        _, states = states_for(prepared)
        released = [s for s in states if s["phase"] == "post_reward"]
        self.assertEqual(len(released), 2)
        self.assertGreater(released[0]["z"], 0.)
        self.assertEqual(released[1]["z"], released[0]["z"])
        np.testing.assert_array_equal(released[1]["rate"], released[0]["rate"])

    def test_values_are_pre_step_and_returned_in_original_row_order(self):
        prepared = history()
        actual, states = states_for(prepared)
        chronological = []
        for i in range(prepared["n_steps"]):
            state = state_at(states, "pre_step", i)
            fx, fy = prepared["factor_x"][i], prepared["factor_y"][i]
            kernels = (fy.T[:, None, :]*fx.T[None, :, :]).reshape(-1, 2)
            b = state["rate"]/state["rate"].sum()
            chronological.append(b @ kernels)
        expected = np.asarray(chronological)[prepared["inverse_order"]]
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)

    def test_clipping_is_observable_without_changing_result(self):
        initial = np.full(9, .1)
        initial[3] = 20.
        prepared = history(count=1, initial=initial, interval=2., reorder=False)
        prepared["probabilities"][:] = [1., 0.]
        prepared["event_count"][:] = 0
        seen = []
        gains = dict(gain_base=5., gain_high=5.)
        actual = surprise.replay_values(gains, prepared, engine="numpy", clip_callback=seen.append)
        expected = surprise.replay_values(gains, prepared, engine="numpy")
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(seen)
        self.assertGreater(sum(row["lower_hits"] for row in seen), 0)

    def test_invalid_gains_and_persistence_are_rejected(self):
        for gains in (dict(gain_base=-1., gain_high=2.), dict(gain_base=2., gain_high=1.),
                      dict(gain_base=np.nan, gain_high=2.), dict(gain_base=1., gain_high=np.inf)):
            with self.subTest(gains=gains), self.assertRaises(ValueError):
                surprise.replay_values(gains, history(), engine="numpy")
        for persistence in (0., -1., np.nan, np.inf):
            with self.subTest(persistence=persistence), self.assertRaises(ValueError):
                surprise.replay_values(dict(gain_base=1., gain_high=2.), history(),
                    persistence_sec=persistence, engine="numpy")


@unittest.skipUnless(os.environ.get("RUN_SURPRISE_JAX_TESTS") == "1", "opt-in CPU-only JAX checks")
class JaxReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("JAX_PLATFORMS", "cpu") != "cpu":
            raise unittest.SkipTest("Run JAX tests in a fresh CPU-only process")
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        import jax
        jax.config.update("jax_enable_x64", True)
        if any(device.platform != "cpu" for device in jax.devices()):
            raise unittest.SkipTest("CPU-only JAX test process required")
        cls.jax = jax

    def test_numpy_jax_parity(self):
        for persistence in (.5, 10., 50.):
            for gain_base, gain_high in ((.7, 2.5), (1., 1.), (0., 3.)):
                with self.subTest(persistence=persistence, base=gain_base, high=gain_high):
                    h = history()
                    pars = dict(gain_base=gain_base, gain_high=gain_high)
                    expected = surprise.replay_values(pars, h, persistence_sec=persistence, engine="numpy")
                    actual = surprise.replay_values(pars, h, persistence_sec=persistence, engine="jax")
                    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-13)

    def test_forward_derivative_matches_finite_differences(self):
        import jax.numpy as jnp
        initial = np.full(9, .2)
        initial[3] = 2.
        h = history(count=5, initial=initial)
        h["event_count"][:] = 0
        h["event_times"][:] = 0
        h["learning_interval_observed"][:] = True
        h["probabilities"][:] = [1., 0.]
        arrays = reference.prepare_jax_arrays(h)
        point = np.array([.7, 2.3])
        multiplier = np.arange(1, 11).reshape(5, 2)
        def objective(vector):
            values = surprise.replay_jax(vector, arrays, h["inverse_order"], persistence_sec=10.)
            return jnp.sum(values*jnp.asarray(multiplier))
        gradient = np.asarray(self.jax.jacfwd(objective)(jnp.asarray(point)))
        finite = np.empty(2)
        for i in range(2):
            delta = np.zeros(2)
            delta[i] = 1e-5
            finite[i] = (float(objective(point+delta))-float(objective(point-delta)))/(2e-5)
        self.assertGreater(abs(float(gradient[1])), 1e-10, "Fixture must exercise the surprise boost")
        np.testing.assert_allclose(gradient, finite, rtol=2e-5, atol=2e-7)

    def test_mixed_precision_retains_float64_clock_parity(self):
        h = history()
        pars = dict(gain_base=.7, gain_high=2.5)
        expected = surprise.replay_values(pars, h, engine="numpy")
        h["jax_precision"] = "mixed"
        actual = surprise.replay_values(pars, h, engine="jax")
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7)

    def test_tiny_tracking_mass_reward_boost_has_jax_invariance(self):
        initial = np.ones(9)
        initial[3] = .1
        results = []
        for mass in (1., 1e-200):
            h = history(count=3, initial=initial)
            h["probabilities"][:] = [1., 0.]
            h["probabilities"][0] = [mass, 0.]
            h["event_count"][0] = 1
            h["event_times"][0, 0] = h["onset"][0]
            pars = dict(gain_base=.7, gain_high=2.5)
            expected = surprise.replay_values(pars, h, engine="numpy")
            actual = np.asarray(surprise.replay_values(pars, h, engine="jax"))
            np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-13)
            results.append(actual)
        np.testing.assert_allclose(results[0], results[1], rtol=3e-11, atol=3e-13)


if __name__ == "__main__":
    unittest.main()
