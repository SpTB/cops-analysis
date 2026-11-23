"""Isolated scientific/numerical checks for conditional behavioral kernels.

These tests use simulated observed responses, not biological session data.
Run from this directory with ``python -m unittest test_systemid -v``.
"""
import unittest
import warnings

import numpy as np
import pandas as pd

import systemid


def synthetic_prepared(kind="gain", seed=17, n_trials=12, events_per_trial=70):
    """White displacement inputs with known gain, shape, or additive bias."""
    rng = np.random.default_rng(seed)
    n = n_trials*events_per_trial
    e = pd.DataFrame({
        "group": np.repeat([f"session::trial={i}" for i in range(n_trials)], events_per_trial),
        "session_id": "session", "trial": np.repeat(np.arange(n_trials), events_per_trial),
        "condition": "condition", "bg": 1., "coherence": .8, "n_targets": 2,
        "p_reference": rng.uniform(0, 1, n), "p_alternative": rng.uniform(0, 1, n),
        "separation": rng.uniform(1, 5, n), "input_time": rng.uniform(0, 20, n),
    })
    for axis in ("x", "y"):
        for key in ("u_reference", "u_alternative", "error_reference", "error_alternative",
                    "reference_position", "gaze", "previous_velocity"):
            e[f"{key}_{axis}"] = rng.normal(size=n)
        e[f"reward_direction_{axis}"] = rng.normal(size=n)
    edges = np.arange(9)*.05
    kernel = np.array([0., 0., 2., 6., 4., 1., 0., 0.])
    alternative = .2*kernel
    p = e.p_reference.to_numpy()-.5
    y = np.empty((n, len(kernel), 2))
    for ai, axis in enumerate(("x", "y")):
        h = np.broadcast_to(kernel, (n, len(kernel))).copy()
        if kind == "gain":
            h *= (1+1.2*p[:, None])
        elif kind == "timing":
            # Earlier response at high proximity, no change in integral.
            shift = np.array([0., 1., 3., 0., -3., -1., 0., 0.])
            h += p[:, None]*shift
        y[:, :, ai] = e[f"u_reference_{axis}"].to_numpy()[:, None]*h
        y[:, :, ai] += e[f"u_alternative_{axis}"].to_numpy()[:, None]*alternative
        if kind == "bias":
            y[:, :, ai] += 5*e.p_reference.to_numpy()[:, None]*e[f"reward_direction_{axis}"].to_numpy()[:, None]
        y[:, :, ai] += rng.normal(scale=.04, size=(n, len(kernel)))
    return {"events": e, "response_velocity": y, "lag_edges": edges,
            "lag_sec": (edges[1:]+edges[:-1])/2,
            "input_autocorrelation": pd.DataFrame(), "config": {}}, kernel


class ResponseKernelTests(unittest.TestCase):
    def test_gain_recovery_and_whole_trial_folds(self):
        prepared, h = synthetic_prepared("gain")
        result = systemid.fit_response_kernels(prepared, n_folds=3, ridge=1e-6, verbose=False)
        e = prepared["events"]
        folds = pd.DataFrame({"group": e.group, "fold": result["fold_assignment"]})
        self.assertEqual(int(folds.groupby("group").fold.nunique().max()), 1)
        fitted = result["full_fit"]["proximity_gain"]
        self.assertAlmostEqual(float(fitted["gain_slope"][0]), 1.2, delta=.06)
        summary = result["summary"].set_index("model")
        self.assertLess(summary.loc["proximity_gain", "sse"], .01*summary.loc["proximity_bias", "sse"])
        # Refit nuisance and main effects after updating gain: otherwise an
        # artificial advantage for the shape model appears under pure gain.
        self.assertLess(summary.loc["proximity_gain", "sse"], 1.15*summary.loc["proximity_shape", "sse"])
        estimated = systemid._curve(result["full_fit"]["proximity_shape"], "condition", "x", "reference", .5)
        np.testing.assert_allclose(estimated, h, atol=.04)
        self.assertAlmostEqual(float(estimated@np.diff(prepared["lag_edges"])), float(h.sum()*.05), delta=.01)

    def test_temporal_shape_without_integral_gain_change(self):
        prepared, _ = synthetic_prepared("timing")
        result = systemid.fit_response_kernels(prepared, n_folds=3, ridge=1e-6, verbose=False)
        fit = result["full_fit"]["proximity_shape"]
        low = systemid._curve(fit, "condition", "x", "reference", .1)
        high = systemid._curve(fit, "condition", "x", "reference", .9)
        lag = prepared["lag_sec"]
        self.assertAlmostEqual(float(low.sum()), float(high.sum()), delta=.08)
        self.assertLess(float(high@lag/high.sum()), float(low@lag/low.sum())-.02)
        summary = result["summary"].set_index("model")
        self.assertLess(summary.loc["proximity_shape", "sse"], .03*summary.loc["proximity_gain", "sse"])

    def test_additive_pull_is_not_motion_modulation(self):
        prepared, _ = synthetic_prepared("bias")
        result = systemid.fit_response_kernels(prepared, n_folds=3, ridge=1e-6, verbose=False)
        slopes = result["full_fit"]["proximity_gain"]["gain_slope"]
        self.assertLess(float(np.max(np.abs(slopes))), .025)
        summary = result["summary"].set_index("model")
        self.assertLess(summary.loc["proximity_bias", "sse"], .01*summary.loc["baseline", "sse"])

    def test_null_white_input_ccg_matches_fir(self):
        prepared, h = synthetic_prepared("null", n_trials=20, events_per_trial=100)
        result = systemid.fit_response_kernels(prepared, n_folds=2, ridge=1e-6,
                                             models=("baseline",), verbose=False)
        ccg = systemid.ccg_table(prepared)
        low = ccg[(ccg.role == "reference") & (ccg.axis == "x") & (ccg.proximity_level == "low_proximity")]
        curve = systemid._curve(result["full_fit"]["baseline"], "condition", "x", "reference", .5)
        np.testing.assert_allclose(curve, h, atol=.03)
        np.testing.assert_allclose(low.kernel_per_sec.to_numpy(), h, atol=.2)

    def test_condition_support_reduces_fold_count(self):
        prepared, _ = synthetic_prepared("null", n_trials=6, events_per_trial=20)
        prepared["events"]["condition"] = np.where(prepared["events"].trial < 3, "first", "second")
        with warnings.catch_warnings(record=True) as caught:
            assignment, folds = systemid._fold_assignment(prepared["events"], 5, 1)
        self.assertEqual(folds, 3)
        self.assertTrue(caught)
        for c in ("first", "second"):
            self.assertEqual(set(assignment[prepared["events"].condition == c]), {0, 1, 2})

    def test_parallel_folds_match_serial(self):
        prepared, _ = synthetic_prepared(n_trials=6, events_per_trial=10)
        kwargs = dict(n_folds=2, models=("baseline", "proximity_shape"), verbose=False)
        serial = systemid.fit_response_kernels(prepared, n_jobs=1, **kwargs)
        parallel = systemid.fit_response_kernels(prepared, n_jobs=2, **kwargs)
        for model in kwargs["models"]:
            np.testing.assert_allclose(serial["predictions"][model], parallel["predictions"][model], rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(serial["fold_summary"], parallel["fold_summary"])


class NativeEyePreparationTests(unittest.TestCase):
    def trial(self):
        time = np.arange(0, 1.501, .001)
        gaze = np.c_[2*time, -time]
        target = np.array([[[0., 0.], [5., 0.]], [[1., 0.], [4., 0.]],
                           [[1., 1.], [4., 1.]]])
        return {"session_id": "session", "trial": 1, "time": time,
                "gaze": gaze, "step_time": np.array([0., .2, .4]),
                "targets": target, "reward_center": np.array([2., 2.]),
                "reward_sigma": 3.5, "bg": 1., "coherence": .8,
                "n_targets": 2, "bounds": np.array([-20., 20., -20., 20.])}

    def test_constant_velocity_units(self):
        prepared = systemid.prepare_response_data([self.trial()], lag_window_sec=.3,
                                                 lag_bin_sec=.1, boundary_margin_deg=0, reference_source="pre_gaze_nearest")
        np.testing.assert_allclose(prepared["response_velocity"],
                                   np.broadcast_to([2., -1.], (2, 3, 2)), atol=1e-10)

    def test_missing_gap_remains_undefined(self):
        trial = self.trial()
        trial["gaze"][(trial["time"] > .3) & (trial["time"] < .4)] = np.nan
        prepared = systemid.prepare_response_data([trial], lag_window_sec=.3,
                                                 lag_bin_sec=.1, boundary_margin_deg=0, reference_source="pre_gaze_nearest")
        self.assertTrue(np.all(np.isnan(prepared["response_velocity"][0, 1])))
        self.assertTrue(np.all(np.isfinite(prepared["response_velocity"][0, 0])))

    def test_reference_never_uses_future_gaze(self):
        trial = self.trial()
        original = systemid.prepare_response_data([trial], lag_window_sec=.2,
                                                  lag_bin_sec=.1, boundary_margin_deg=0, reference_source="pre_gaze_nearest")
        # Reverse future gaze placement while preserving all pre-input data.
        trial["gaze"][trial["time"] >= .2] = np.array([5., 0.])
        changed = systemid.prepare_response_data([trial], lag_window_sec=.2,
                                                 lag_bin_sec=.1, boundary_margin_deg=0, reference_source="pre_gaze_nearest")
        self.assertEqual(int(original["events"].iloc[0].reference_identity),
                         int(changed["events"].iloc[0].reference_identity))

    def test_two_target_default_requires_states(self):
        with self.assertRaisesRegex(ValueError, "SM3 states are not attached"):
            systemid.prepare_response_data([self.trial()])

    def test_filtered_reference_is_strictly_pre_input(self):
        trial = self.trial()
        # Gaze is nearest T1; the preceding state says T2. A state exactly
        # at the first input must not override this causal reference.
        trial.update(state_time=np.array([.19, .2, .39, .4]),
                     state_probabilities=np.array([[.01, .98, .01], [.98, .01, .01],
                                                   [.01, .98, .01], [.01, .01, .98]]),
                     state_max_age_sec=.05)
        result = systemid.prepare_response_data([trial], lag_window_sec=.2,
                                                lag_bin_sec=.1, boundary_margin_deg=0)
        self.assertEqual(result["events"].reference_identity.tolist(), [2, 2])
        self.assertTrue((result["events"].state_source_time < result["events"].input_time).all())

    def test_one_target_default_is_model_free(self):
        trial = self.trial()
        trial["n_targets"] = 1
        trial["targets"][:, 1] = np.nan
        result = systemid.prepare_response_data([trial], lag_window_sec=.2,
                                                lag_bin_sec=.1, boundary_margin_deg=0)
        self.assertEqual(set(result["events"].reference_source), {"model-free"})

    def test_combined_tasks_keep_distinct_conditions_clusters_and_trial_centers(self):
        trials = []
        for name, center in (("exp1", [0., 0.]), ("rewSwitches", [10., 0.])):
            trial = self.trial()
            trial.update(dataset=name, condition_dataset=name,
                         source_folder="experimental" if name == "exp1" else name,
                         source_session_id="session", session_id=f"{name}::session",
                         date="2026.07.03", reward_center=np.asarray(center))
            trials.append(trial)
        selection = {"dataset": "both", "n_targets": [2]}
        prepared = systemid.prepare_response_data(
            {"trials": trials, "selection": selection}, lag_window_sec=.2,
            lag_bin_sec=.1, boundary_margin_deg=0, reference_source="pre_gaze_nearest")
        events = prepared["events"]
        self.assertEqual(events.group.nunique(), 2)
        self.assertEqual(events.condition.nunique(), 2)
        self.assertEqual(set(events.dataset), {"exp1", "rewSwitches"})
        self.assertEqual(set(prepared["audit"].dataset), {"exp1", "rewSwitches"})
        self.assertTrue(events.groupby("dataset").condition.first().str.startswith("dataset=").all())
        self.assertEqual(prepared["selection"], selection)
        # The original center remains trial-specific, never the final block's.
        first = events.groupby("dataset", sort=False).first()
        self.assertAlmostEqual(first.loc["exp1", "p_reference"], 1.)
        self.assertLess(first.loc["rewSwitches", "p_reference"], .02)

    def test_single_dataset_tag_preserves_existing_condition(self):
        original = self.trial()
        tagged = dict(original, dataset="exp1", condition_dataset="")
        self.assertEqual(systemid._condition(original), systemid._condition(tagged))


class MultiConditionGroupTests(unittest.TestCase):
    def test_combined_tasks_stay_together_in_same_day_cv(self):
        prepared, _ = synthetic_prepared(n_trials=12, events_per_trial=8)
        e = prepared["events"]
        e["dataset"] = np.where(e.trial%2 == 0, "exp1", "rewSwitches")
        e["condition_dataset"] = e["dataset"]
        e["date"] = (e.trial//2).astype(str)
        e["session_id"] = e.dataset+"::"+e.date
        e["group"] = e.session_id+"::trial="+e.trial.astype(str)
        e["condition"] = [systemid._condition(row) for row in e.to_dict("records")]
        assignment, _ = systemid._fold_assignment(e, 3, 2026, cv_unit="day")
        self.assertEqual(pd.DataFrame({"date": e.date, "fold": assignment})
                         .groupby("date").fold.nunique().max(), 1)
        for fold in np.unique(assignment):
            self.assertEqual(set(e.loc[assignment != fold, "dataset"]), {"exp1", "rewSwitches"})

    def test_combined_condition_labels_preserve_fast_reference_parity(self):
        import systemid_fast
        prepared, _ = synthetic_prepared(n_trials=6, events_per_trial=20)
        events = prepared["events"]
        events["condition_dataset"] = np.where(events.trial%2 == 0, "exp1", "rewSwitches")
        events["condition"] = [systemid._condition(row) for row in events.to_dict("records")]
        conditions = systemid._condition_order(events)
        self.assertEqual(len(conditions), 2)
        reference = systemid._fit_models_reference(
            events, prepared["response_velocity"], conditions, .001, systemid.MODELS)
        fast = systemid_fast.fit_models(
            events, prepared["response_velocity"], conditions, .001, systemid.MODELS)
        for model in systemid.MODELS:
            np.testing.assert_allclose(systemid._predict(reference[model], events),
                                       systemid._predict(fast[model], events),
                                       rtol=1e-8, atol=1e-8)

    def test_day_folds_do_not_split_difficulty_conditions(self):
        prepared, _ = synthetic_prepared(n_trials=12, events_per_trial=10)
        e = prepared["events"]
        e["date"] = (e.trial//2).astype(str)
        e["condition"] = np.where(e.trial%2 == 0, "easy", "hard")
        assignment, _ = systemid._fold_assignment(e, 3, 1, cv_unit="day")
        self.assertEqual(pd.DataFrame({"date": e.date, "fold": assignment}).groupby("date").fold.nunique().max(), 1)
        for fold in np.unique(assignment):
            self.assertEqual(set(e.loc[assignment != fold, "condition"]), {"easy", "hard"})
        result = systemid.fit_response_kernels(prepared, n_folds=3, cv_unit="day",
                                               models=("baseline",), verbose=False)
        boot = systemid.bootstrap_kernels(result, model="baseline", n_bootstrap=2,
                                          resample_unit="day", verbose=False)
        self.assertTrue(boot["condition_coverage"].estimated.all())


if __name__ == "__main__":
    unittest.main()
