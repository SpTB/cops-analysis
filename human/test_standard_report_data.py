"""Meaningful aggregation and signed-calibration provenance checks."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.io import savemat

from standard_report_data import (_weighted_finite, _sum_histograms,
                                  _pool_trials, _calibration_vectors, _sha,
                                  _recording_date, _attach_reward_centers,
                                  _fold_policy_prose)


class StandardReportDataTests(unittest.TestCase):
    def test_recording_balanced_policy_keeps_accepted_t001_prose(self):
        bundle = dict(scientific_settings=dict(fold_policy="recording_condition_balanced",
                      fold_policy_note="Balance every recording and condition"))
        paragraph, methods = _fold_policy_prose(bundle, 1, 2)
        self.assertEqual(paragraph, "Whole-trial folds are balanced by recording and condition within this one-day session; held-out trials do not test a new recording or day.")
        self.assertIn("recording-by-condition counts are balanced", methods)

    def test_sparse_or_default_policy_claims_only_condition_balance(self):
        note = "A recording/condition cell has fewer than two trials"
        bundle = dict(scientific_settings=dict(fold_policy="condition_balanced", fold_policy_note=note))
        for value in (bundle, {}):
            paragraph, methods = _fold_policy_prose(value, 1, 2)
            self.assertIn("balanced by condition", paragraph)
            self.assertIn("balanced by condition", methods)
            self.assertNotIn("balanced by recording", paragraph)
            self.assertNotIn("recording-by-condition counts are balanced", methods)
        self.assertIn(note, _fold_policy_prose(bundle, 1, 2)[0])
        self.assertNotIn("balanced by recording", _fold_policy_prose(bundle, 1, 1)[0])

    def test_same_day_recordings_are_one_session(self):
        a = _recording_date(dict(recording_date="2026-11-23", qc_dir="missing", session_id="1532"))
        b = _recording_date(dict(recording_date="2026-11-23", qc_dir="missing", session_id="1617"))
        c = _recording_date(dict(recording_date="2026-11-24", qc_dir="missing", session_id="0900"))
        self.assertEqual(len({a, b}), 1)
        self.assertEqual(len({a, b, c}), 2)
        with self.assertRaises(ValueError):
            _recording_date(dict(qc_dir="missing", session_id="1532"))

    def test_display_reward_centers_come_from_frozen_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.mat"
            savemat(path, {"trialMeta": dict(trialIdx=np.array([2, 1]),
                rewardCenterPx=np.array([[1046., 697.], [561., 487.]]))})
            trials = pd.DataFrame(dict(trialIndex=[1, 2], rewardCenterXpx=[141., 626.]))
            result = _attach_reward_centers(trials, path)
            self.assertEqual(result.rewardCenterDisplayXpx.tolist(), [561., 1046.])
            self.assertEqual(result.rewardCenterXpx.tolist(), [141., 626.])

    def test_finite_support_uses_sample_denominator(self):
        fraction, total = _weighted_finite([
            dict(nEyeSamplesMain=10, weightedFiniteFractionMain=.1),
            dict(nEyeSamplesMain=90, weightedFiniteFractionMain=.9)])
        self.assertEqual(total, 100)
        self.assertAlmostEqual(fraction, .82)

    def test_histograms_require_identical_edges(self):
        h = dict(flipIntervalEdgesMs=[0, 1, 2], flipIntervalCounts=[3, 4],
                 eyeIntervalEdgesMs=[0, 1], eyeIntervalCounts=[7], nFlipIntervals=7,
                 nEyeIntervals=7, flipIntervalsOutsideBins=0, eyeIntervalsOutsideBins=0)
        result = _sum_histograms([dict(timingHistograms=h), dict(timingHistograms=h)])
        self.assertEqual(result["flipIntervalCounts"], [6, 8])
        changed = deepcopy(h); changed["flipIntervalEdgesMs"] = [0, 1, 3]
        with self.assertRaises(ValueError):
            _sum_histograms([dict(timingHistograms=h), dict(timingHistograms=changed)])

    def test_colliding_source_indices_map_to_distinct_analysis_ids(self):
        def table(vis):
            return pd.DataFrame(dict(trialIndex=[1, 4, 5], selectedForCCG=[0, 1, 1],
                background=[1, 1, 1], visibility=[vis, vis, vis]))
        mapping = pd.DataFrame(dict(globalTrialIndex=[1, 2, 3, 4], sessionIndex=[1, 1, 2, 2],
                                   originalTrialIndex=[4, 5, 4, 5], background=[1]*4,
                                   visibility=[.6, .6, .7, .7]))
        result = _pool_trials([table(.6), table(.7)], mapping, ["a", "b"])
        self.assertEqual(result.trialIndex.tolist(), [1, 2, 3, 4])
        self.assertEqual(result.originalTrialIndex.tolist(), [4, 5, 4, 5])
        with self.assertRaises(ValueError):
            _pool_trials([table(.6), table(.7)], mapping.iloc[:-1], ["a", "b"])

    def test_signed_calibration_comes_from_saved_vectors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cal.mat"
            target = np.array([2., -3.]); errors = np.array([[.3, .4], [-.6, .8]])
            summary = dict(targetDeg=target, gazeDeg=target+errors, errorDeg=errors,
                           radialErrorDeg=np.array([.5, 1.]), nSamples=np.array([51, 49]))
            savemat(path, {"ex": {"eyeCal": {"validation": {"summary": summary}}}})
            epoch = dict(calibrationFile=str(path), sourceSha256=_sha(path), epochId=2, sessionId="a")
            validation = pd.DataFrame([dict(presentationIndex=1, targetXdeg=2., targetYdeg=-3.,
                                            rightRadialErrorDeg=.5, leftRadialErrorDeg=1.)])
            before = path.read_bytes()
            result = _calibration_vectors(epoch, validation)
            np.testing.assert_allclose(result.errorYdeg, [.4, .8])
            np.testing.assert_allclose(result.errorXdeg, [.3, -.6])
            self.assertEqual(result.eye.tolist(), ["right", "left"])
            self.assertEqual(path.read_bytes(), before)
            validation.loc[0, "leftRadialErrorDeg"] = 2.
            with self.assertRaises(ValueError):
                _calibration_vectors(epoch, validation)


if __name__ == "__main__":
    unittest.main()
