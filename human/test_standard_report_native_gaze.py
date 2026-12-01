"""Check full native timing, visible targets and the task's logged reward resets."""

import unittest

import numpy as np

from standard_report_native_gaze import _eye_trace, _reward_trace, _target_trace


class NativeGazeExamplesTest(unittest.TestCase):
    def test_eye_trace_retains_pre_go_samples_and_native_timestamp_gaps(self):
        tracker = np.array([10., 10.002, 10.004, 10.016, 10.018])
        values = np.vstack((np.arange(1., 6.), [10.] * 5, [0.] * 5,
                            [5., 5., np.nan, 5., 5.], [20.] * 5, [0.] * 5))
        trial = {"Eye": {"source": "eyelink", "n": 5, "v": values,
                         "t": tracker, "ptbStart": 100., "trackerStart": 10.}}
        times, xy = _eye_trace({}, trial, 99.999, 100.020)
        np.testing.assert_allclose(times, [100., 100.002, 100.004, 100.016, 100.016, 100.018])
        np.testing.assert_allclose(xy[:, 0], [3., 3.5, 3., np.nan, 4.5, 5.], equal_nan=True)
        np.testing.assert_allclose(xy[:, 1], [15., 15., 15., np.nan, 15., 15.], equal_nan=True)

    def test_target_trace_follows_displayed_frames_and_masks_blank_frames(self):
        trial = {
            "target_num": 1, "flip_info": [[100., 0], [100.5, 0], [101., 0], [102., 0]],
            "frameStep": [np.nan, 1, 2, np.nan], "syncOffTime": 102.1,
            "targetPositions": [{"targ1": {"pos_abs": [2, 3]}}, {"targ1": {"pos_abs": [4, 5]}}],
        }
        times, xy = _target_trace(trial, 100., 102.3)
        np.testing.assert_allclose(times, [100., 100.5, 101., 102., 102.1])
        np.testing.assert_allclose(xy[:, 0], [[np.nan, np.nan], [2., 3.], [4., 5.],
                                            [np.nan, np.nan], [np.nan, np.nan]], equal_nan=True)

    def test_reward_trace_uses_weighted_updates_and_accepted_reset_times(self):
        trial = {"target_num": 2, "rewardThreshold": 3., "rewardUpdateTimesSec": [1., 1.25, 1.5],
                 "scaledReward": [99., 99., 99.], "weightedRewardEvidence": [1., 3., 2.]}
        times, evidence, threshold = _reward_trace(trial, 100., 100.5, 102., np.array([101.251]))
        np.testing.assert_allclose(times, [0., .5, .75, .751, .751, 1., 1.5])
        np.testing.assert_allclose(evidence[:, 0], [0., 1., 4., 4., 0., 2., 2.])
        self.assertEqual(threshold, 3.)
        self.assertIsNone(_reward_trace(trial, 100., 100.5, 102., np.array([101.001])))
        trial.pop("rewardUpdateTimesSec")
        self.assertIsNone(_reward_trace(trial, 100., 100.5, 102., np.array([101.251])))

    def test_independent_accumulators_reset_only_the_crossing_target(self):
        trial = {"target_num": 2, "rewardThreshold": 3., "rewardUpdateTimesSec": [1., 1.25, 1.5],
                 "weightedRewardEvidence": [1., 3., 2.],
                 "weightedRewardEvidencePerTarget": [[1., 1.], [3., 1.], [1., 1.]]}
        _, evidence, _ = _reward_trace(trial, 100., 100.5, 102., np.array([101.251]))
        np.testing.assert_allclose(evidence[4:], [[0., 2.], [1., 3.], [1., 3.]])


if __name__ == "__main__":
    unittest.main()
