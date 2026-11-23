"""Standalone tests: no MATLAB, JAX, experiment files or fitted models needed."""
import copy
import unittest

import numpy as np
import pandas as pd

import vlendpoint_data as endpoint


def session_fixture():
    n, dt = 80, .01
    time = np.arange(n)*dt
    gaze = np.zeros((n, 2))
    # Two saccades, one in tracking and one in nontracking context.
    gaze[40:, 0] = 2.0
    gaze[60:, 1] = 2.0
    p = np.tile([.9, .05, .05], (n, 1))
    p[50:] = [.05, .05, .9]
    steps = pd.DataFrame({
        "trial": np.ones(n, int), "step": np.arange(n), "gaze_t_rel_sec": time,
        "gaze_x_deg": gaze[:, 0], "gaze_y_deg": gaze[:, 1], "gaze_valid": True,
        "t_left_x_deg": -3+.1*time, "t_left_y_deg": time,
        "t_right_x_deg": 3-.1*time, "t_right_y_deg": -time,
        "choice_p_left": p[:, 0], "choice_p_right": p[:, 1], "choice_p_nontracking": p[:, 2],
        "sm3_sensorimotor_latency_ms": 200., "sensory_sd_TLeft_deg": .5,
        "sensory_sd_TRight_deg": .6, "background_noise": 1, "target_visibility": .8,
        "reward_center_x_px": 10., "reward_center_y_px": 30.,
        "reward_event_count_in_step": 0,
    })
    return {"steps": steps, "session_id": "synthetic", "screen_center_deg": [0., 0.],
            "predictor_state_estimate": "filtered"}


class EventTests(unittest.TestCase):
    def test_event_selection_and_causal_probabilities(self):
        session = session_fixture()
        events = endpoint.build_endpoint_events(session, detector="legacy")
        self.assertEqual(len(events), 2)
        self.assertEqual(events.attrs["event_source"], "step-sampled-pilot")
        self.assertGreater(events.iloc[1].pre_p_nontracking, .5)
        self.assertTrue(np.all(events.pre_probability_time_sec < events.onset_sec))
        for row, alignment in zip(events.itertuples(), events.attrs["step_alignment"]):
            self.assertTrue(alignment["valid"])
            self.assertAlmostEqual(alignment["weights"].sum(), 1)
            source = session["steps"].iloc[alignment["indices"]]
            self.assertTrue(np.all(source.gaze_t_rel_sec < row.onset_sec))
            self.assertAlmostEqual(row.planning_time_sec, row.onset_sec-.2)

    def test_no_reward_or_post_onset_predictor_leakage(self):
        original = session_fixture()
        first = endpoint.build_endpoint_events(original, detector="legacy")
        changed = copy.deepcopy(original)
        changed["steps"]["reward_center_x_px"] = -10000
        changed["steps"]["reward_event_count_in_step"] = 999
        changed["steps"].loc[40:, ["choice_p_left", "choice_p_right", "choice_p_nontracking"]] = [.01, .98, .01]
        changed["steps"].loc[40:, ["t_left_x_deg", "t_left_y_deg"]] = 1000
        second = endpoint.build_endpoint_events(changed, detector="legacy")
        predictor_columns = [name for name in first if name.startswith("f_") or name.startswith("pre_p_")]
        np.testing.assert_allclose(first.iloc[0][predictor_columns].astype(float), second.iloc[0][predictor_columns].astype(float))
        self.assertEqual(first.iloc[0].event_id, second.iloc[0].event_id)
        # Perturbing the *first endpoint* changes the response but not its causal design.
        raw = pd.DataFrame({"trial": [1], "onset_sec": [.39], "offset_sec": [.40],
                            "start_x_deg": [0.], "start_y_deg": [0.],
                            "endpoint_x_deg": [2.], "endpoint_y_deg": [0.], "gaze_complete": [True]})
        before = endpoint.build_endpoint_events(original, raw_events=raw)
        raw.loc[0, "endpoint_x_deg"] = -3
        after = endpoint.build_endpoint_events(original, raw_events=raw)
        np.testing.assert_allclose(before[predictor_columns], after[predictor_columns])
        self.assertNotEqual(before.endpoint_x_deg.iloc[0], after.endpoint_x_deg.iloc[0])
        # Neither future gaze nor future filtered probabilities can enter this
        # fixed event's pre-onset motor design.
        changed = copy.deepcopy(original)
        changed["steps"].loc[40:, ["gaze_x_deg", "gaze_y_deg"]] = [500., -100.]
        future_changed = endpoint.build_endpoint_events(changed, raw_events=raw)
        np.testing.assert_allclose(after[predictor_columns], future_changed[predictor_columns])

    def test_smoothed_not_silently_used(self):
        session = session_fixture()
        session["predictor_state_estimate"] = "smoothed"
        events = endpoint.build_endpoint_events(session, detector="legacy")
        self.assertTrue(events.pre_p_left.isna().all())
        self.assertFalse(events.state_weighting_available.any())
        np.testing.assert_allclose(events.f_target_left_x, events.target_left_x_deg-events.start_x_deg)
        with self.assertRaises(ValueError):
            endpoint.resolve_filtered_probabilities(session, columns=("choice_p_left", "choice_p_right", "choice_p_nontracking"), source="smoothed")

    def test_missing_gaze_does_not_bridge(self):
        session = session_fixture()
        session["steps"].loc[40, "gaze_x_deg"] = np.nan
        events = endpoint.build_endpoint_events(session, detector="legacy")
        self.assertEqual(len(events), 1)
        self.assertGreater(events.onset_sec.iloc[0], .5)
        # An explicitly invalid event is excluded, never repaired/interpolated.
        raw = pd.DataFrame({"trial": [1, 1], "onset_sec": [.39, .59], "offset_sec": [.40, .60],
                            "start_x_deg": [0., 2.], "start_y_deg": [0., 0.],
                            "endpoint_x_deg": [2., 2.], "endpoint_y_deg": [0., 2.],
                            "gaze_complete": [True, True]})
        result = endpoint.build_endpoint_events(session, raw_events=raw)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.attrs["excluded"]["missing-gaze-or-gap"], 1)
        with self.assertRaises(ValueError):
            endpoint.build_endpoint_events(session, raw_events=raw.drop(columns="gaze_complete"))

    def test_calibration_and_alignment_no_future(self):
        session = session_fixture()
        steps = session["steps"]
        for prefix in ("gaze", "t_left", "t_right"):
            for axis in "xy":
                steps[f"{prefix}_{axis}_px"] = 50*steps.pop(f"{prefix}_{axis}_deg")
        steps["reward_sigma_px"], steps["reward_sigma_deg"] = 175., 3.5
        result = endpoint.build_endpoint_events(session, detector="legacy")
        self.assertAlmostEqual(result.endpoint_x_deg.iloc[0], 2)
        with self.assertRaises(ValueError):
            endpoint.build_endpoint_events(session, detector="legacy", pixels_per_degree=25)
        events = pd.DataFrame({"trial": [1], "onset_sec": [.4], "latency_ms": [10.]})
        alignment = endpoint.build_event_alignment(steps, events)
        self.assertFalse(alignment[0]["valid"])

    def test_explicit_screen_bounds_reject_not_clip(self):
        session = session_fixture()
        events = endpoint.build_endpoint_events(session, detector="legacy", screen_bounds_deg=[-5, -1, 5, 1])
        self.assertEqual(len(events), 1)
        self.assertEqual(events.endpoint_y_deg.iloc[0], 0.)
        raw = pd.DataFrame({"trial": [1, 1], "onset_sec": [.39, .59], "offset_sec": [.40, .60],
                            "start_x_deg": [0., 2.], "start_y_deg": [0., 0.],
                            "endpoint_x_deg": [2., 200.], "endpoint_y_deg": [0., 2.],
                            "gaze_complete": [True, True]})
        events = endpoint.build_endpoint_events(session, raw_events=raw, screen_bounds_deg=[-5, -5, 5, 5])
        self.assertEqual(len(events), 1)
        self.assertEqual(events.attrs["excluded"]["outside-screen-bounds"], 1)

    def test_missing_clock_is_not_silently_interpolated(self):
        session = session_fixture()
        session["steps"].loc[40, "gaze_t_rel_sec"] = np.nan
        with self.assertRaisesRegex(ValueError, "partially missing sample timestamps"):
            endpoint.build_endpoint_events(session, detector="legacy")


class BaselineTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(17)
        n = 120
        x = rng.normal(size=(n, 2, 4))
        start = rng.normal(size=(n, 2))
        y = start+np.einsum("ncp,p->nc", x, [.5, .2, .1, -.1])+rng.normal(scale=.1, size=(n, 2))
        events = pd.DataFrame({"event_id": np.arange(n), "start_x_deg": start[:, 0], "start_y_deg": start[:, 1],
                               "endpoint_x_deg": y[:, 0], "endpoint_y_deg": y[:, 1],
                               "amplitude_deg": np.linalg.norm(y-start, axis=1), "duration_sec": .03,
                               "background_noise": 1, "target_visibility": np.repeat([.8, 1.], n//2)})
        for column, name in enumerate(endpoint.DEFAULT_FEATURES):
            events[f"f_{name}_x_deg"], events[f"f_{name}_y_deg"] = x[:, 0, column], x[:, 1, column]
        return events

    def test_fit_uses_training_only(self):
        events = self.fixture()
        train = np.arange(len(events)) < 80
        fit = endpoint.fit_endpoint_baseline(events, train)
        means, covariance = endpoint.predict_endpoint_baseline(events, fit)
        self.assertEqual(means.shape, (120, 2))
        self.assertEqual(covariance.shape, (120, 2, 2))
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) >= .2**2-1e-12))
        changed = events.copy()
        changed.loc[~train, ["endpoint_x_deg", "endpoint_y_deg", "amplitude_deg", "duration_sec"]] = 99999
        other = endpoint.fit_endpoint_baseline(changed, train)
        np.testing.assert_array_equal(fit["global"]["coefficients"], other["global"]["coefficients"])
        np.testing.assert_array_equal(fit["global"]["covariance"], other["global"]["covariance"])
        future_means, future_cov = endpoint.predict_endpoint_baseline(changed, fit)
        np.testing.assert_array_equal(means, future_means)
        np.testing.assert_array_equal(covariance, future_cov)

    def test_restrict_basis(self):
        events = self.fixture()
        train = np.ones(len(events), bool)
        with self.assertRaises(ValueError):
            endpoint.fit_endpoint_baseline(events, train, features=("amplitude_deg",))
        fit = endpoint.fit_endpoint_baseline(events, train, by_condition=False)
        self.assertEqual(fit["strata"], {})

    def test_intercept_absorbs_fixed_calibration(self):
        events = self.fixture()
        fit = endpoint.fit_endpoint_baseline(events, np.ones(len(events), bool), by_condition=False)
        changed = events.copy()
        changed["endpoint_x_deg"] += 1.3
        changed["endpoint_y_deg"] -= .7
        fitted = endpoint.fit_endpoint_baseline(changed, np.ones(len(events), bool), by_condition=False)
        np.testing.assert_allclose(fitted["global"]["coefficients"], fit["global"]["coefficients"], atol=1e-12)
        np.testing.assert_allclose(fitted["global"]["intercept_deg"]-fit["global"]["intercept_deg"], [1.3, -.7], atol=1e-12)
        np.testing.assert_allclose(fitted["global"]["covariance"], fit["global"]["covariance"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
