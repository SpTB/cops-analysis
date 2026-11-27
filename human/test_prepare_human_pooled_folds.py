"""Meaningful allocation invariants independent of optimizer implementation."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from scipy.io import savemat

from prepare_human_pooled_folds import balanced_folds, run


def fixture():
    rows = []
    for session, sizes in (("1532", [6, 2, 10, 9, 7, 4]), ("1617", [9, 5, 8, 10, 6, 10])):
        for condition, n in zip([(-1, 1), (1, 1), (1, .9), (1, .8), (1, .7), (1, .6)], sizes):
            for _ in range(n):
                rows.append(dict(globalTrialIndex=len(rows)+1, sessionLabel=session,
                    originalTrialIndex=sum(row["sessionLabel"] == session for row in rows)+4,
                    background=condition[0], visibility=condition[1]))
    return pd.DataFrame(rows)


class FoldTests(unittest.TestCase):
    def test_whole_trial_session_and_condition_balance(self):
        folds, audit = balanced_folds(fixture())
        self.assertEqual(len(folds), 86)
        self.assertFalse(folds.trial_no.duplicated().any())
        self.assertEqual(sorted(audit["heldOutCounts"]), [28, 29, 29])
        for keys in (["backgroundNoiseLvl", "targetVisibility"], ["sessionLabel", "backgroundNoiseLvl", "targetVisibility"]):
            for _, group in folds.groupby(keys):
                counts = group.fold.value_counts().reindex([1,2,3], fill_value=0).to_numpy()
                self.assertLessEqual(np.ptp(counts), 1)
                self.assertTrue(np.all(len(group)-counts > 0))
        tiny = folds[(folds.sessionLabel == "1532") & (folds.backgroundNoiseLvl == 1) & (folds.targetVisibility == 1)]
        self.assertEqual(tiny.fold.nunique(), 2)
        for fold in [1,2,3]:
            held = set(folds.loc[folds.fold == fold, "trial_no"])
            trained = set(folds.loc[folds.fold != fold, "trial_no"])
            self.assertFalse(held & trained)
            self.assertEqual(len(held | trained), 86)

    def test_deterministic_and_independent_of_mapping_order(self):
        first, audit = balanced_folds(fixture())
        second, other = balanced_folds(fixture().sample(frac=1, random_state=9))
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(audit, other)
        different, _ = balanced_folds(fixture(), seed=9)
        self.assertFalse(first.fold.equals(different.fold))

    def test_reject_duplicate_and_insufficient_session_cells(self):
        data = fixture()
        with self.assertRaises(ValueError):
            balanced_folds(pd.concat([data, data.iloc[:1]]))
        tiny = data[(data.sessionLabel == "1532") & (data.background == 1) & (data.visibility == 1)]
        with self.assertRaises(ValueError):
            balanced_folds(data.drop(tiny.index[:1]))

    def test_cli_preserves_binary_condition_values_and_rejects_rounding(self):
        data = fixture()
        data.loc[data.visibility == .6, "visibility"] = np.nextafter(.6, 1.)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            input_path, mapping, output = [directory/name for name in ("inputs.mat", "mapping.csv", "folds.csv")]
            savemat(input_path, dict(trialMeta=dict(trialIdx=data.globalTrialIndex.to_numpy(),
                backgroundNoiseLvl=data.background.to_numpy(), targetVisibility=data.visibility.to_numpy())))
            data.to_csv(mapping, index=False, float_format="%.17g")
            args = SimpleNamespace(input=input_path, mapping=mapping, output=output, n_folds=3, seed=20261124)
            with redirect_stdout(io.StringIO()):
                run(args)
                run(args)  # Exact repeat is immutable and reproducible.
            actual = pd.read_csv(output, float_precision="round_trip")
            self.assertTrue(np.array_equal(actual.targetVisibility, data.visibility))
            self.assertTrue(output.with_suffix(".json").exists())
            data.to_csv(mapping, index=False, float_format="%.6g")
            with self.assertRaisesRegex(ValueError, "Mapping condition differs"):
                run(args)


if __name__ == "__main__":
    unittest.main()
