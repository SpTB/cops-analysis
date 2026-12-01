import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

from standard_report_directions import add_directional_choice


class DirectionalChoiceTests(unittest.TestCase):
    def test_crossings_axis_ties_and_ambiguous_first_entry(self):
        steps = pd.DataFrame(dict(
            trialIndex=[3] * 6 + [9], step=[1, 2, 3, 4, 5, 6, 1],
            state=[1, 1, 2, 2, 1, 1, 1],
            scoreMask=[True, True, True, True, False, True, True],
            tiedMAP=[False, False, False, False, False, True, False],
            nValidNativeSamples=[10, 6, 5, 4, 100, 100, 1],
        ))
        events = pd.DataFrame(dict(
            trialIndex=[3, 3, 3, 9, 9, 9], eventNo=[1, 2, 3, 1, 2, 3],
            stopStep=[3, 2, 1, 1, 1, 1], stopTimeRelSec=[1, 2, 3, 1, 2, 3],
            enteredLeft=[True, False, False, False, True, True],
            enteredRight=[False, True, True, False, True, False],
            status=["target_entry", "reward_tie_or_invalid", "target_entry",
                    "neither_entered", "both_entered", "target_entry"],
        ))
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "models.mat"
            x1 = [[10, 40], [40, 10], [10, 10], [20, 20], [10, 10], [10, 10]]
            x2 = [[50, 10], [10, 40], [10, 40], [10, 20], [50, 50], [50, 50]]
            savemat(input_file, dict(trialMeta=dict(trialIdx=[3, 9]),
                                    step=np.tile(np.arange(1, 7), (2, 1)),
                                    x1=np.stack([x1, x1]), x2=np.stack([x2, x2])))
            result = add_directional_choice(pd.DataFrame({"trialIndex": [9, 3]}),
                                            steps, events, input_file)

        self.assertEqual(result.trialIndex.tolist(), [9, 3])
        first, second = result.iloc[1], result.iloc[0]
        self.assertEqual((first.nTrackLeft, first.nTrackLeftEligible), (14, 20))
        self.assertEqual((first.nTrackUp, first.nTrackUpEligible), (6, 21))
        self.assertEqual((first.nSaccadeLeft, first.nSaccadeLeftEligible), (1, 2))
        self.assertEqual((first.nSaccadeUp, first.nSaccadeUpEligible), (2, 3))
        self.assertTrue(np.isnan(first.firstLeftFraction))
        self.assertEqual(first.firstUpFraction, 1)
        self.assertEqual(second.saccadeLeftFraction, 1)
        self.assertTrue(np.isnan(second.firstLeftFraction))
        self.assertTrue(np.isnan(second.firstUpFraction))
