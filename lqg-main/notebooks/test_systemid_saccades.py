"""Small synthetic regression tests; no MATLAB/raw experiment files needed."""
import copy
import unittest

import numpy as np

import systemid_saccades as sm
from functools import partial

# These existing regression fixtures define exact historical onset semantics.
# REMoDNaV-default contracts have dedicated tests in test_cops_saccades.py.
legacy_tables = partial(sm.build_saccade_tables, detector="legacy")
legacy_detection = partial(sm.detect_saccades, detector="legacy")


def synthetic_trial(number=1):
    time = np.arange(0, 2.001, 0.001)
    gaze = np.zeros((len(time), 2))
    gaze[:, 0] = 2*np.clip((time-0.4)/0.03, 0, 1)
    gaze[:, 1] = 1.5*np.clip((time-1.3)/0.025, 0, 1)
    step_time = np.arange(0, 2.001, 1/30)
    rng = np.random.default_rng(number)
    targets = np.zeros((len(step_time), 2, 2))
    targets[:, 0] = np.array([3., 2.])+np.cumsum(rng.normal(0, 0.1, (len(step_time), 2)), axis=0)
    targets[:, 1] = np.array([-4., -3.])+np.cumsum(rng.normal(0, 0.1, (len(step_time), 2)), axis=0)
    return {"session_id": "synthetic", "trial": number, "time": time,
            "gaze": gaze, "valid": np.ones(len(time), bool),
            "step_time": step_time, "targets": targets,
            "reward_center": np.array([5., 5.]), "reward_sigma": 3.5,
            "coherence": 0.8, "bg": 1, "reward_times": np.array([0.8]),
            "n_targets": 2, "state_time": step_time,
            "state_probabilities": np.tile([0.98, 0.01, 0.01], (len(step_time), 1))}


class SaccadeTests(unittest.TestCase):
    def test_combined_task_conditions_are_separate_and_cv_is_stratified(self):
        trials = []
        for dataset in ("exp1", "rewSwitches"):
            for number in range(1, 5):
                trial = synthetic_trial(number)
                trial.update(dataset=dataset, condition_dataset=dataset,
                             source_session_id="synthetic",
                             source_folder="experimental" if dataset == "exp1" else dataset,
                             session_id=f"{dataset}::synthetic", date="2026.07.03")
                trials.append(trial)
        tables = legacy_tables(trials, bin_width=.1)
        self.assertEqual(tables["risk"].trial_uid.nunique(), 8)
        self.assertEqual(set(tables["events"].dataset), {"exp1", "rewSwitches"})
        self.assertEqual(set(tables["selection_audit"].dataset), {"exp1", "rewSwitches"})
        result = sm.fit_saccade_models(tables, n_folds=3, maxiter=15, verbose=False)
        self.assertEqual(len(result["settings"]["condition_levels"]), 2)
        self.assertTrue(all(c.startswith("dataset=") for c in result["settings"]["condition_levels"]))
        prediction = result["predictions"]
        self.assertEqual(set(prediction.dataset), {"exp1", "rewSwitches"})
        fold_table = prediction[["trial_uid", "fold", "dataset"]].drop_duplicates()
        self.assertEqual(len(fold_table), 8)
        for fold in fold_table.fold.unique():
            self.assertEqual(set(fold_table.loc[fold_table.fold != fold, "dataset"]),
                             {"exp1", "rewSwitches"})

    def test_single_task_tag_keeps_existing_numeric_fits(self):
        legacy = [synthetic_trial(i) for i in range(1, 5)]
        tagged = [dict(t, dataset="exp1", condition_dataset="") for t in legacy]
        a = sm.fit_saccade_models(legacy_tables(legacy, bin_width=.1),
                                 n_folds=2, maxiter=15, verbose=False)
        b = sm.fit_saccade_models(legacy_tables(tagged, bin_width=.1),
                                 n_folds=2, maxiter=15, verbose=False)
        self.assertEqual(a["settings"]["condition_levels"], b["settings"]["condition_levels"])
        np.testing.assert_allclose(
            a["predictions"][["prediction", "nll", "pred_dx", "pred_dy"]].to_numpy(),
            b["predictions"][["prediction", "nll", "pred_dx", "pred_dy"]].to_numpy(),
            atol=0., rtol=0., equal_nan=True)

    def test_two_targets_require_states_by_default_without_fallback(self):
        trial = synthetic_trial()
        del trial["state_time"], trial["state_probabilities"]
        with self.assertRaisesRegex(ValueError, "SM3|filtered|state"):
            legacy_tables([trial])
        # An explicit model-free request remains available.
        tables = legacy_tables([trial], reference_source="model-free")
        self.assertEqual(len(tables["events"]), 2)

    def test_one_target_does_not_need_sm3(self):
        trial = synthetic_trial()
        del trial["state_time"], trial["state_probabilities"]
        trial["n_targets"] = 1
        trial["targets"][:, 1] = np.nan
        tables = legacy_tables([trial])
        self.assertEqual(len(tables["events"]), 2)
        self.assertTrue((tables["events"]["reference_identity"] == 1).all())

    def test_sm3_state_is_strictly_prior_and_not_nearest_gaze(self):
        trial = synthetic_trial()
        trial["state_time"] = np.array([0., .399, .4, 1.29, 1.3, 2.])
        trial["state_probabilities"] = np.array([
            [.98, .01, .01], [.98, .01, .01], [.01, .98, .01],
            [.01, .98, .01], [.98, .01, .01], [.98, .01, .01],
        ])
        trial["state_max_age_sec"] = 0.5
        at_onset = sm._trial_features(trial, .4, ((0., .1),), 0.,
                                      reference_source="pre_filtered")
        after_onset = sm._trial_features(trial, np.nextafter(.4, np.inf),
                                         ((0., .1),), 0.,
                                         reference_source="pre_filtered")
        self.assertEqual(at_onset["reference_identity"], 1)
        self.assertEqual(after_onset["reference_identity"], 2)
        # The post-onset change is deliberately ignored for the endpoint row.
        tables = legacy_tables([trial])
        self.assertEqual(tables["events"]["reference_identity"].tolist(), [1, 2])

    def test_future_loss_does_not_discard_endpoint_and_uncertainty_is_audited(self):
        trial = synthetic_trial()
        trial["state_time"] = np.array([0., .399, .401, 2.])
        trial["state_probabilities"] = np.array([
            [.98, .01, .01], [.98, .01, .01], [.01, .01, .98], [.01, .01, .98],
        ])
        trial["state_max_age_sec"] = 2.0
        tables = legacy_tables([trial])
        self.assertEqual(len(tables["events"]), 1)
        self.assertAlmostEqual(tables["events"].iloc[0]["time"], .4)
        self.assertGreater(len(tables["selection_audit"]), 0)

    def test_threshold_uses_unconditional_probabilities_including_nontracking(self):
        trial = synthetic_trial()
        trial["state_probabilities"][:] = [.89, .01, .10]
        tables = legacy_tables([trial], hard_threshold=.9)
        self.assertTrue(tables["events"].empty)
        self.assertTrue(tables["risk"].empty)
        self.assertGreater(tables["selection_audit"]["queries"].sum(), 0)

    def test_known_trial_missing_states_is_excluded_not_whole_batch_error(self):
        missing = synthetic_trial(2)
        missing["state_time"] = np.empty(0)
        missing["state_probabilities"] = np.empty((0, 3))
        tables = legacy_tables([synthetic_trial(1), missing])
        self.assertEqual(set(tables["events"]["trial"]), {1})
        self.assertEqual(set(tables["risk"]["trial"]), {1})
        excluded = tables["selection_audit"].loc[
            tables["selection_audit"]["trial"] == 2]
        self.assertEqual(set(excluded["selection_reason"]), {"before_first_state"})
        self.assertGreater(excluded["queries"].sum(), 0)

    def test_risk_exposure_stops_at_state_expiry_before_sm3_gap(self):
        trial = synthetic_trial()
        trial["state_time"] = np.array([0., .2, .6, 2.])
        trial["state_probabilities"] = np.tile([.98, .01, .01], (4, 1))
        trial["state_max_age_sec"] = .03
        tables = legacy_tables([trial], bin_width=.05)
        risk = tables["risk"]
        self.assertGreater(len(risk), 0)
        # No interval that begins with fresh evidence may extend beyond its
        # expiry into the following absent-prediction period.
        for interval in risk.itertuples():
            state_index = np.searchsorted(trial["state_time"], interval.time,
                                          side="left") - 1
            self.assertGreaterEqual(state_index, 0)
            expiry = trial["state_time"][state_index] + .03
            self.assertLessEqual(interval.stop, expiry + 1e-12)
        self.assertFalse(np.any((risk["time"] < .23) & (risk["stop"] > .23+1e-12)))

    def test_native_timing_and_amplitude(self):
        trial = synthetic_trial()
        found = legacy_detection(trial["time"], trial["gaze"])
        self.assertEqual(len(found), 2)
        np.testing.assert_allclose(found["onset"], [0.4, 1.3], atol=0.001)
        np.testing.assert_allclose(found["amplitude"], [2, 1.5], atol=0.01)

    def test_no_detection_across_missing_gap(self):
        trial = synthetic_trial()
        missing = (trial["time"] > 0.405) & (trial["time"] < 0.425)
        trial["gaze"][missing] = np.nan
        trial["valid"][missing] = False
        found = legacy_detection(trial["time"], trial["gaze"], trial["valid"])
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found["onset"].iloc[0], 1.3)
        tables = legacy_tables([trial])
        risk = tables["risk"]
        self.assertFalse(np.any((risk["time"] < 0.425) & (risk["stop"] > 0.405)))

    def test_endpoints_do_not_define_predictors(self):
        trial = synthetic_trial()
        original = legacy_tables([trial])["events"].iloc[0]
        changed = copy.deepcopy(trial)
        changed["targets"][changed["step_time"] >= 0.4] += 100
        modified = legacy_tables([changed])["events"].iloc[0]
        for column in original.index:
            if column.startswith(("near_", "far_")):
                self.assertEqual(original[column], modified[column], column)

    def test_risk_exposure_and_event_count(self):
        trial = synthetic_trial()
        tables = legacy_tables([trial])
        self.assertEqual(tables["risk"]["event"].sum(), 2)
        self.assertTrue((tables["risk"]["exposure"] > 0).all())
        # Missing first-bin history and detected saccades remove some exposure;
        # all remaining intervals are retained, not case-control subsampled.
        self.assertGreater(tables["risk"]["exposure"].sum(), 1.8)

    def test_whole_trial_cv_and_metrics(self):
        trials = [synthetic_trial(i) for i in range(1, 7)]
        tables = legacy_tables({"trials": trials}, bin_width=0.1)
        result = sm.fit_saccade_models(tables, n_folds=3, maxiter=30, verbose=False)
        assignments = result["fold_assignment"]
        self.assertEqual(assignments["trial_uid"].nunique(), 6)
        self.assertEqual(len(assignments), 6)
        pred = result["predictions"]
        self.assertTrue((pred.groupby("trial_uid")["fold"].nunique() == 1).all())
        self.assertEqual(set(pred["model"]), {"baseline", "proximity_bias", "proximity_sensitivity"})
        self.assertTrue(np.isfinite(result["fold_metrics"]["rmse"].dropna()).all())
        hazard = pred.loc[pred["component"] == "initiation"]
        self.assertTrue(np.isfinite(hazard["nll"]).all())
        self.assertTrue(hazard["prediction"].between(0, 1).all())

    def test_condition_offsets_shared_by_all_nested_models(self):
        trials = [synthetic_trial(i) for i in range(1, 9)]
        for i, trial in enumerate(trials):
            trial["bg"] = 0 if i % 2 else 1
            trial["coherence"] = 1.0 if i % 2 else 0.8
            trial["n_targets"] = 2
        tables = legacy_tables(trials, bin_width=0.1)
        result = sm.fit_saccade_models(tables, n_folds=2, maxiter=15,
                                       n_jobs=2, verbose=False)
        expected = {"condition|bg=0,coh=1,nT=2", "condition|bg=1,coh=0.8,nT=2"}
        self.assertEqual(len(result["settings"]["condition_levels"]), 2)
        coefficients = result["parameters"]
        for component in ("initiation", "endpoint"):
            for model in ("baseline", "proximity_bias", "proximity_sensitivity"):
                selected = coefficients.loc[(coefficients["component"] == component) &
                                             (coefficients["model"] == model), "feature"]
                self.assertEqual(set(selected[selected.str.startswith("condition|")]), expected)


if __name__ == "__main__":
    unittest.main()
