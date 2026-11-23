"""Empirical event-process calibration and staged sequential generation tests."""
import copy
import json
import unittest

import numpy as np
import pandas as pd

import vlendpoint_likelihood as spatial
import vlsaccade


def empirical_fixture():
    rng = np.random.default_rng(91)
    center = np.array([5., 7.])
    trials, records = [], []
    for trial in range(10):
        trials.append(dict(session_id="calibration", trial=trial, duration_sec=20.,
                           background_noise=1., target_visibility=.8 if trial % 2 else 1.))
        if trial in (1, 4):
            continue
        previous = np.zeros(2)
        for event, onset in enumerate((1., 4., 8., 13.)):
            start = rng.normal(0, .5, 2)
            left, right = rng.uniform(-3, 3, (2, 2))
            movement = (.4*(left-start)+.1*(right-start)-.05*start+.05*previous
                        +np.array([.15, -.1])+rng.normal(0, .25, 2))
            row = dict(session_id="calibration", trial=trial, onset_sec=onset,
                       offset_sec=onset+.04+.005*event)
            for name, xy in (("start", start), ("endpoint", start+movement),
                             ("target_left", left), ("target_right", right)):
                row[f"{name}_x_deg"], row[f"{name}_y_deg"] = xy+center
            records.append(row)
            previous = movement
    return pd.DataFrame(records), pd.DataFrame(trials), center


class CalibratedEventTests(unittest.TestCase):
    def setUp(self):
        self.events, self.trials, self.center = empirical_fixture()
        self.profile = vlsaccade.calibrate_event_process(
            self.events, self.trials, screen_bounds_deg=[-5, -3, 15, 17],
            min_condition_trials=1, minimum_condition_events=5,
        )
        self.grid = spatial.SpatialGrid(np.linspace(-10, 10, 81), np.linspace(-10, 10, 81))

    def test_calibration_counts_include_zero_trials_and_coordinates_recenter(self):
        self.assertEqual(self.profile["n_calibration_trials"], 10)
        self.assertEqual(self.profile["n_calibration_events"], 32)
        self.assertEqual(self.profile["timing_summary"]["zero_event_trial_fraction"], .2)
        self.assertEqual(self.profile["state_weighting"], "state-independent")
        np.testing.assert_array_equal(self.profile["bounds_deg"], [[-10, 10], [-10, 10]])
        first = self.events.iloc[0][["start_x_deg", "start_y_deg"]].to_numpy(float)-self.center
        np.testing.assert_allclose(self.profile["templates"][0]["initial_start_deg"], first)
        self.assertEqual(len(self.profile["condition_motors"]), 2)
        # NumPy values need the standard explicit encoder, but dictionary keys
        # themselves are portable JSON strings, not unsupported tuples.
        json.dumps(self.profile, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value))

    def test_training_trial_mask_excludes_all_heldout_endpoint_information(self):
        mask = np.arange(len(self.trials)) < 7
        left = vlsaccade.calibrate_event_process(
            self.events, self.trials, train_mask=mask, screen_bounds_deg=[-5, -3, 15, 17])
        changed = self.events.copy()
        changed.loc[changed.trial >= 7, ["endpoint_x_deg", "endpoint_y_deg"]] = 1e9
        right = vlsaccade.calibrate_event_process(
            changed, self.trials, train_mask=mask, screen_bounds_deg=[-5, -3, 15, 17])
        np.testing.assert_array_equal(left["global_motor"]["gains"], right["global_motor"]["gains"])
        self.assertEqual(left["profile_id"], right["profile_id"])
        self.assertEqual(left["n_calibration_trials"], 7)
        with self.assertRaises(ValueError):
            vlsaccade.calibrate_event_process(self.events, self.trials, train_mask=np.ones(len(self.events), bool),
                                              screen_bounds_deg=[-5, -3, 15, 17])

    def target_trials(self, n=30, duration=20.):
        return pd.DataFrame(dict(session_id="simulation", trial=np.arange(n), duration_sec=duration,
                                 background_noise=1., target_visibility=1.))

    def scheduled(self):
        schedule = vlsaccade.event_schedule(self.target_trials(4), self.profile, seed=12)
        schedule["target_left_x_deg"], schedule["target_left_y_deg"] = -2., 0.
        schedule["target_right_x_deg"], schedule["target_right_y_deg"] = 2., 0.
        schedule["intended_state"] = 0
        return schedule

    def test_whole_train_bootstrap_is_deterministic_and_never_rescales(self):
        target = self.target_trials(50)
        first = vlsaccade.event_schedule(target, self.profile, seed=7)
        second = vlsaccade.event_schedule(target, self.profile, seed=7)
        pd.testing.assert_frame_equal(first, second)
        audit = first.attrs["trial_audit"]
        self.assertEqual(len(audit), 50)
        self.assertGreater(int((audit.n_events == 0).sum()), 0)
        self.assertEqual(int(audit.n_events.sum()), len(first))
        self.assertTrue(set(first.onset_sec).issubset({1., 4., 8., 13.}))
        cropped = vlsaccade.event_schedule(self.target_trials(5, duration=10), self.profile, seed=8)
        self.assertTrue(np.all(cropped.offset_sec <= 10))
        self.assertTrue(set(cropped.onset_sec).issubset({1., 4., 8.}))
        with self.assertRaisesRegex(ValueError, "No empirical donor exposure"):
            vlsaccade.event_schedule(self.target_trials(5, duration=21), self.profile)
        with self.assertRaises(ValueError):
            vlsaccade.event_schedule(self.target_trials(5, duration=10), self.profile, duration_policy="require_equal")

    def test_sequential_starts_sampling_and_scoring_use_same_history(self):
        schedule = self.scheduled()
        field = np.broadcast_to(np.linspace(0, 1, len(self.grid.x_deg)), self.grid.shape)
        first, known = vlsaccade.sample_sequential_events(schedule, self.grid, field, self.profile,
                                                         rho=2., seed=91)
        second, other = vlsaccade.sample_sequential_events(schedule, self.grid, field, self.profile,
                                                          rho=2., seed=91)
        pd.testing.assert_frame_equal(first, second)
        np.testing.assert_allclose(known["mean"], other["mean"])
        for _, group in first.groupby("trial", sort=False):
            np.testing.assert_allclose(group[["start_x_deg", "start_y_deg"]].to_numpy()[1:],
                                       group[["endpoint_x_deg", "endpoint_y_deg"]].to_numpy()[:-1])
        logpdf = spatial.endpoint_logpdf(
            self.grid, field, known["mean"], known["covariance"],
            first[["endpoint_x_deg", "endpoint_y_deg"]].to_numpy(), rho=2.)
        self.assertTrue(np.all(np.isfinite(logpdf)))
        self.assertEqual(known["n_trials_including_zero"], 4)

    def test_state_independent_baseline_has_no_hidden_state_gating_or_endpoint_predictor(self):
        row = self.scheduled().iloc[0].to_dict()
        a = vlsaccade.baseline_at_event(self.profile, row, np.array([.1, .2]), np.array([.3, .1]))
        row.update(intended_state=2, pre_p_left=0., pre_p_right=0., pre_p_nontracking=1.,
                   endpoint_x_deg=1e10, endpoint_y_deg=-1e10, amplitude_deg=1e20)
        b = vlsaccade.baseline_at_event(self.profile, row, np.array([.1, .2]), np.array([.3, .1]))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertTrue(np.all(np.diag(a[1]) >= self.profile["noise_floor_deg"]**2))

    def test_callback_receives_causal_geometry_and_zero_pull_is_map_invariant(self):
        schedule = self.scheduled()
        schedule["endpoint_x_deg"] = 1e10  # stale endpoints are not passed to callback
        callback_rows = []
        def field_callback(index, row):
            self.assertNotIn("endpoint_x_deg", row)
            self.assertIn("start_x_deg", row)
            callback_rows.append(index)
            return np.zeros(self.grid.shape)
        first, _ = vlsaccade.sample_sequential_events(schedule, self.grid, None, self.profile,
                                                     rho=0., seed=2, field_callback=field_callback)
        second, _ = vlsaccade.sample_sequential_events(schedule, self.grid,
                                                      np.ones(self.grid.shape)*91, self.profile,
                                                      rho=0., seed=2)
        np.testing.assert_array_equal(first[["endpoint_x_deg", "endpoint_y_deg"]],
                                       second[["endpoint_x_deg", "endpoint_y_deg"]])
        self.assertEqual(callback_rows, list(range(len(schedule))))

    def test_filtered_weights_must_be_declared_causal_and_explicit_state_path_at_onset(self):
        events = self.events.copy()
        events["pre_p_left"], events["pre_p_right"], events["pre_p_nontracking"] = .6, .3, .1
        with self.assertRaises(ValueError):
            vlsaccade.calibrate_event_process(events, self.trials, screen_bounds_deg=[-5, -3, 15, 17],
                                              probability_source="smoothed")
        states = np.tile(np.arange(201) % 3, (3, 1))
        schedule = vlsaccade.event_schedule(self.target_trials(3), self.profile,
                                            seed=12, state_path=states, dt=.1)
        for row in schedule.itertuples():
            self.assertEqual(row.intended_state, states[row.trial, int(np.floor((row.onset_sec+1e-10)/.1))])

    def test_motor_mask_preserves_all_timing_events_and_does_not_read_missing_probabilities(self):
        source = self.events.copy()
        source["pre_p_left"], source["pre_p_right"], source["pre_p_nontracking"] = .6, .3, .1
        motor_mask = np.arange(len(source)) % 3 != 0
        source.loc[~motor_mask, ["pre_p_left", "pre_p_right", "pre_p_nontracking"]] = np.nan
        mask = np.arange(len(self.trials)) < 8
        profile = vlsaccade.calibrate_event_process(
            source, self.trials, train_mask=mask, motor_event_mask=motor_mask,
            state_weighting="filtered", screen_bounds_deg=[-5, -3, 15, 17],
        )
        expected_timing = int((source.trial < 8).sum())
        expected_motor = int(((source.trial < 8).to_numpy() & motor_mask).sum())
        self.assertEqual(profile["n_timing_calibration_events"], expected_timing)
        self.assertEqual(profile["n_motor_calibration_events"], expected_motor)
        self.assertEqual(sum(template["n_events"] for template in profile["templates"]), expected_timing)
        self.assertEqual(profile["state_weighting"], "filtered")
        changed = source.copy()
        changed.loc[changed.trial >= 8, ["endpoint_x_deg", "endpoint_y_deg"]] = 1e10
        other = vlsaccade.calibrate_event_process(
            changed, self.trials, train_mask=mask, motor_event_mask=motor_mask,
            state_weighting="filtered", screen_bounds_deg=[-5, -3, 15, 17],
        )
        self.assertEqual(profile["profile_id"], other["profile_id"])
        np.testing.assert_array_equal(profile["global_motor"]["gains"], other["global_motor"]["gains"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
