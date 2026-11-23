"""Reward-block quality fractions use nominal two-target background trials.

The MAT fixture contains pre-gaze-filter metadata. The mocked loader returns
only the independently selected usable rows, exactly as tid.load_tid_data
does before day/block eligibility is evaluated. No MATLAB or fits are run.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

import sm_day


def _metadata(blocks, *, targets=None, background=None, visibility=None):
    blocks = np.asarray(blocks, dtype=int)
    n_trials = len(blocks)
    within = np.zeros(n_trials, dtype=int)
    for block in np.unique(blocks):
        within[blocks == block] = np.arange(1, np.sum(blocks == block) + 1)
    return {
        "trialIdx": np.arange(1, n_trials + 1),
        "targetNum": np.full(n_trials, 2) if targets is None else np.asarray(targets),
        "backgroundNoiseLvl": np.ones(n_trials) if background is None else np.asarray(background),
        "targetVisibility": np.ones(n_trials) if visibility is None else np.asarray(visibility),
        "jointBlockIdx": blocks,
        "jointBlockTrialIdx": within,
    }


class RewardBlockEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.raw = self.root / "ly_10.00.mat"
        self.raw.touch()
        self.export = self.root / "cached.mat"

    def prepare(self, meta, usable_rows, **overrides):
        rows = np.asarray(usable_rows, dtype=int)
        savemat(self.export, {"trialMeta": meta})
        data = {
            "trial_idx": np.asarray(meta["trialIdx"])[rows],
            "joint_block": np.asarray(meta["jointBlockIdx"])[rows],
            "joint_block_trial": np.asarray(meta["jointBlockTrialIdx"])[rows],
            "background": np.asarray(meta["backgroundNoiseLvl"])[rows],
            "visibility": np.asarray(meta["targetVisibility"])[rows],
            "reward_center": np.zeros((len(rows), 2)),
        }
        options = dict(
            split_internal_blocks=True, merge_short_blocks=False,
            min_per_condition_trials=1, n_folds=1,
            min_block_trials=0, min_usable_block_fraction=0.5,
        )
        options.update(overrides)
        with patch.object(sm_day.sessionio, "list_session_files", return_value=[self.raw]), \
             patch.object(sm_day.sessionio, "ensure_modeling_export", return_value=self.export), \
             patch.object(sm_day.tid, "load_tid_data", return_value=data):
            return sm_day.prepare_sm_day("unused", "lychee", "2026.10.22", **options)

    def test_exactly_half_of_nominal_two_target_trials_passes(self):
        day = self.prepare(_metadata([1] * 20), range(10))
        block = day["block_table"].iloc[0]
        self.assertTrue(block.included)
        self.assertEqual(block.nominal_two_target_trials, 20)
        self.assertEqual(block.usable_two_target_trials, 10)
        self.assertEqual(block.usable_fraction, 0.5)
        self.assertEqual(len(day["blocks"]), 1)

    def test_fraction_below_half_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "usable fraction"):
            self.prepare(_metadata([1] * 21), range(10))

    def test_single_target_and_control_trials_do_not_enter_denominator(self):
        # 20 eligible background trials, 20 one-target trials and 50 controls.
        # The first 10 eligible trials are usable: 10/20, not 10/90.
        meta = _metadata(
            [1] * 90, targets=[2] * 20 + [1] * 20 + [2] * 50,
            background=[1] * 40 + [-1] * 50,
        )
        day = self.prepare(meta, range(10))
        block = day["block_table"].iloc[0]
        self.assertTrue(block.included)
        self.assertEqual(block.total_trials, 90)
        self.assertEqual(block.nominal_two_target_trials, 20)
        self.assertEqual(block.usable_fraction, 0.5)

    def test_each_internal_block_has_its_own_nominal_denominator(self):
        # Add one-target trials only to block 1. This must not change its
        # denominator or contaminate block 2's nominal count.
        meta = _metadata([1] * 40 + [2] * 12,
                         targets=[2] * 20 + [1] * 20 + [2] * 12)
        day = self.prepare(meta, list(range(10)) + list(range(40, 49)))
        audit = day["block_table"].set_index("block")
        self.assertEqual(audit.loc[1, "nominal_two_target_trials"], 20)
        self.assertEqual(audit.loc[2, "nominal_two_target_trials"], 12)
        self.assertEqual(audit.loc[1, "usable_fraction"], 0.5)
        self.assertEqual(audit.loc[2, "usable_fraction"], 0.75)
        self.assertTrue(audit.included.all())

    def test_nominal_condition_counts_include_unusable_trials(self):
        meta = _metadata([1] * 20, visibility=[0.8] * 12 + [1.0] * 8)
        day = self.prepare(meta, list(range(6)) + list(range(12, 20)))
        block = day["blocks"][0]
        self.assertEqual(block["nominal_condition_counts"][(1.0, 0.8)], 12)
        self.assertEqual(block["usable_condition_counts"][(1.0, 0.8)], 6)
        self.assertEqual(day["block_table"].iloc[0].usable_fraction, 14 / 20)

    def test_nominal_support_does_not_replace_usable_cv_support(self):
        # Quality fraction passes, but four usable trials cannot provide
        # five folds. Removing the absolute length rule must not bypass CV.
        with self.assertRaisesRegex(ValueError, "no condition passed"):
            self.prepare(_metadata([1] * 6), range(4),
                         min_per_condition_trials=5, n_folds=5)

    def test_sparse_conditions_are_removed_after_quality_fraction_is_computed(self):
        meta = _metadata([1] * 20, visibility=[0.8] * 10 + [1.0] * 10)
        day = self.prepare(meta, list(range(4)) + list(range(10, 20)),
                           min_per_condition_trials=5, n_folds=5)
        audit = day["block_table"].iloc[0]
        self.assertTrue(audit.included)
        self.assertEqual(audit.nominal_two_target_trials, 20)
        self.assertEqual(audit.usable_two_target_trials, 14)
        self.assertEqual(audit.retained_two_target_trials, 10)
        self.assertEqual(audit.usable_fraction, 0.7)
        self.assertEqual(len(day["blocks"][0]["data"]["trial_idx"]), 10)

    def test_zero_usable_internal_block_remains_in_audit(self):
        meta = _metadata([1] * 10 + [2] * 10)
        day = self.prepare(meta, range(10))
        audit = day["block_table"].set_index("block")
        self.assertEqual(len(audit), 2)
        self.assertFalse(audit.loc[2, "included"])
        self.assertEqual(audit.loc[2, "nominal_two_target_trials"], 10)
        self.assertEqual(audit.loc[2, "usable_two_target_trials"], 0)
        self.assertEqual(audit.loc[2, "usable_fraction"], 0)

    def test_exp1_keeps_existing_absolute_length_rule(self):
        # This change is for internally split reward-switch blocks, not exp1.
        with self.assertRaisesRegex(ValueError, "minimum is 80"):
            self.prepare(_metadata([1] * 79), range(79),
                         split_internal_blocks=False, min_block_trials=80,
                         min_usable_block_fraction=0)
        day = self.prepare(_metadata([1] * 80), range(80),
                           split_internal_blocks=False, min_block_trials=80,
                           min_usable_block_fraction=0)
        self.assertEqual(len(day["blocks"]), 1)

    def test_pooled_support_keeps_block_when_every_condition_has_under_five_trials(self):
        meta = _metadata([1] * 20, visibility=np.repeat([.6, .7, .8, .9, 1.], 4))
        day = self.prepare(meta, range(20), min_per_condition_trials=5, n_folds=5,
                           pooled_condition_support=True)
        self.assertEqual(len(day["blocks"]), 1)
        self.assertEqual(len(day["blocks"][0]["data"]["trial_idx"]), 20)
        self.assertEqual(len(day["blocks"][0]["conditions"]), 5)
        self.assertTrue(day["block_table"].iloc[0].included)
        self.assertEqual(day["block_table"].iloc[0].retained_two_target_trials, 20)

    def test_pooled_support_does_not_bypass_block_quality_fraction(self):
        with self.assertRaisesRegex(ValueError, "usable fraction"):
            self.prepare(_metadata([1] * 21), range(10),
                         pooled_condition_support=True)


if __name__ == "__main__":
    unittest.main()
