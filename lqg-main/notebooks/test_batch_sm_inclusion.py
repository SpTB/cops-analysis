"""Incremental batch reuse follows retained trials, not old criteria labels."""
import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import batch_sm


def day_data(extra=False):
    blocks = []
    for block in (1, 2):
        trials = [10 * block + 1, 10 * block + 2]
        if extra and block == 2:
            trials.append(10 * block + 3)
        blocks.append({
            "block": block, "raw_path": Path("/old/mount/ly_14.32.mat"),
            "raw_paths": (Path("/old/mount/ly_14.32.mat"),),
            "internal_blocks": (block,),
            "data": {"trial_idx": trials, "background": [1.0] * len(trials),
                     "visibility": [0.8] * len(trials)},
        })
    return {"blocks": blocks, "block_table": pd.DataFrame({"block": [1, 2]}),
            "config": {"min_block_trials": 30}}


class InclusionSignatureTests(unittest.TestCase):
    def test_reward_switch_defaults_do_not_override_explicit_choices(self):
        config = batch_sm._base_config(split_internal_blocks=True)
        self.assertEqual(config["min_block_trials"], 0)
        self.assertEqual(config["min_usable_block_fraction"], 0.5)
        self.assertEqual(config["min_per_condition_trials"], 1)
        self.assertTrue(config["pooled_condition_support"])
        self.assertFalse(config["fit_independent"])
        explicit = batch_sm._base_config(split_internal_blocks=True,
            min_block_trials=12, min_usable_block_fraction=0.0,
            min_per_condition_trials=1)
        self.assertEqual(explicit["min_block_trials"], 12)
        self.assertEqual(explicit["min_usable_block_fraction"], 0.0)
        self.assertEqual(explicit["min_per_condition_trials"], 1)
        usual = batch_sm._base_config()
        self.assertEqual(usual["min_block_trials"], 80)
        self.assertEqual(usual["min_per_condition_trials"], 10)
        self.assertEqual(usual["min_usable_block_fraction"], 0.0)

    def test_same_retained_data_ignores_policy_drive_and_analysis_number(self):
        old = day_data()
        new = copy.deepcopy(old)
        new["config"]["min_block_trials"] = 0
        for block in new["blocks"]:
            block["block"] += 50
            block["raw_path"] = r"V:\new\mount\ly_14.32.mat"
            block["raw_paths"] = (block["raw_path"],)
        self.assertTrue(batch_sm._same_day_inclusion(new, old))

    def test_new_trial_new_condition_or_new_physical_block_requires_refit(self):
        self.assertFalse(batch_sm._same_day_inclusion(day_data(extra=True), day_data()))
        changed = day_data()
        changed["blocks"][0]["data"]["visibility"][0] = 0.9
        self.assertFalse(batch_sm._same_day_inclusion(changed, day_data()))
        changed = day_data()
        changed["blocks"][0]["internal_blocks"] = (9,)
        self.assertFalse(batch_sm._same_day_inclusion(changed, day_data()))

    def test_missing_legacy_provenance_is_not_assumed_compatible(self):
        self.assertFalse(batch_sm._same_day_inclusion({}, {}))
        self.assertFalse(batch_sm._same_day_inclusion(day_data(), None))

    def test_both_models_select_latest_complete_pair(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "fits").mkdir()
            (root / "preds").mkdir()
            for model in ("SM", "SM3"):
                stem = batch_sm._stem("lychee", "2026.10.08", model)
                for version, modified in (("", 100), ("_v02", 200)):
                    (root / "fits" / (stem + version + ".joblib")).touch()
                    pred = root / "preds" / (stem + version + "_predictions.csv")
                    pred.touch()
                    os.utime(pred, (modified, modified))
                # An orphan prediction must not displace the latest pair.
                (root / "preds" / (stem + "_v03_predictions.csv")).touch()
                fit, pred = batch_sm._saved_paths(root, "lychee", "2026.10.08", model)
                self.assertEqual(fit.name, stem + "_v02.joblib")
                self.assertEqual(pred.name, stem + "_v02_predictions.csv")


class IncrementalInclusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.paths = {}
        for model in ("SM", "SM3"):
            fit, pred = root / (model + ".joblib"), root / (model + ".csv")
            fit.touch()
            pred.touch()
            self.paths[model] = fit, pred
        self.days = pd.DataFrame([{"animal": "lychee", "date": "2026.10.08"}])

    def run_options(self):
        return dict(split_internal_blocks=True, min_blocks=2,
                    min_block_trials=0, include_no_background=False)

    def paths_for(self, root, animal, date, model):
        return self.paths[model]

    def test_sm_skips_existing_fit_when_actual_membership_is_unchanged(self):
        current = day_data()
        artifact = {"two_stage": {"day_data": day_data(), "block_results": [{}, {}]}}
        with patch.object(batch_sm, "discover_sm_days", return_value=self.days), \
             patch.object(batch_sm, "_saved_paths", side_effect=self.paths_for), \
             patch.object(batch_sm, "_prepare_day", return_value=current) as prepare, \
             patch.object(batch_sm.sm_day, "load_sm_day_fit", return_value=artifact), \
             patch.object(batch_sm, "_fit_two_state_initialization") as fit:
            result = batch_sm.fit_sm_batch("raw", "exports", "save", **self.run_options())
        self.assertEqual(result["summary"].iloc[0].status, "skipped-existing")
        prepare.assert_called_once()
        fit.assert_not_called()

    def test_sm_refits_changed_membership_without_overwriting(self):
        current = day_data(extra=True)
        artifact = {"two_stage": {"day_data": day_data(), "block_results": [{}, {}]}}
        fitted = {"day_data": current, "block_results": [{}, {}]}
        with patch.object(batch_sm, "discover_sm_days", return_value=self.days), \
             patch.object(batch_sm, "_saved_paths", side_effect=self.paths_for), \
             patch.object(batch_sm, "_prepare_day", return_value=current) as prepare, \
             patch.object(batch_sm.sm_day, "load_sm_day_fit", return_value=artifact), \
             patch.object(batch_sm, "_fit_two_state_initialization", return_value=fitted) as fit, \
             patch.object(batch_sm.sm_day, "fit_sm_day_random_effect_cv", return_value={}), \
             patch.object(batch_sm.sm_day, "save_sm_day_random_effect_cv", return_value={
                 "fit": "new_v02.joblib", "predictions": "new_v02.csv"}) as save:
            result = batch_sm.fit_sm_batch("raw", "exports", "save", **self.run_options())
        self.assertEqual(result["summary"].iloc[0].status, "saved")
        prepare.assert_called_once()
        self.assertIs(fit.call_args.args[0], current)
        self.assertFalse(save.call_args.kwargs["overwrite"])

    def test_sm3_rebuilds_a_stale_sm_initialization(self):
        current = day_data(extra=True)
        old = day_data()
        old_sm = {"two_stage": {"day_data": old, "block_results": [{}, {}]}}
        old_sm3 = {"independent": {"day_data": old}}
        fitted = {"day_data": current, "block_results": [{}, {}]}
        with patch.object(batch_sm, "discover_sm_days", return_value=self.days), \
             patch.object(batch_sm, "_saved_paths", side_effect=self.paths_for), \
             patch.object(batch_sm, "_prepare_day", return_value=current) as prepare, \
             patch.object(batch_sm.sm3_day, "load_sm3_day_fit", return_value=old_sm3), \
             patch.object(batch_sm.sm_day, "load_sm_day_fit", return_value=old_sm), \
             patch.object(batch_sm, "_fit_two_state_initialization", return_value=fitted) as fit, \
             patch.object(batch_sm.sm3_day, "fit_sm3_day_independent", return_value={}) as independent, \
             patch.object(batch_sm.sm3_day, "fit_sm3_day_random_effect_cv", return_value={}), \
             patch.object(batch_sm.sm3_day, "save_sm3_day_random_effect_cv", return_value={
                 "fit": "new_v02.joblib", "predictions": "new_v02.csv"}) as save:
            result = batch_sm.fit_sm3_batch("raw", "exports", "save", **self.run_options())
        self.assertEqual(result["summary"].iloc[0].status, "saved")
        prepare.assert_called_once()
        self.assertIs(fit.call_args.args[0], current)
        self.assertIs(independent.call_args.args[0], fitted)
        self.assertFalse(save.call_args.kwargs["overwrite"])

    def test_sm3_skips_existing_fit_when_actual_membership_is_unchanged(self):
        current = day_data()
        artifact = {"independent": {"day_data": day_data()}}
        with patch.object(batch_sm, "discover_sm_days", return_value=self.days), \
             patch.object(batch_sm, "_saved_paths", side_effect=self.paths_for), \
             patch.object(batch_sm, "_prepare_day", return_value=current) as prepare, \
             patch.object(batch_sm.sm3_day, "load_sm3_day_fit", return_value=artifact), \
             patch.object(batch_sm, "_fit_two_state_initialization") as fit, \
             patch.object(batch_sm.sm3_day, "fit_sm3_day_independent") as independent:
            result = batch_sm.fit_sm3_batch("raw", "exports", "save", **self.run_options())
        self.assertEqual(result["summary"].iloc[0].status, "skipped-existing")
        prepare.assert_called_once()
        fit.assert_not_called()
        independent.assert_not_called()

    def test_one_block_is_still_ineligible_even_if_old_pair_exists(self):
        current = day_data()
        current["blocks"] = current["blocks"][:1]
        with patch.object(batch_sm, "discover_sm_days", return_value=self.days), \
             patch.object(batch_sm, "_saved_paths", side_effect=self.paths_for), \
             patch.object(batch_sm, "_prepare_day", return_value=current), \
             patch.object(batch_sm.sm_day, "load_sm_day_fit") as load:
            result = batch_sm.fit_sm_batch("raw", "exports", "save", **self.run_options())
        self.assertEqual(result["summary"].iloc[0].status, "failed")
        self.assertIn("Only 1 eligible block", result["summary"].iloc[0].error)
        load.assert_not_called()

    def test_exp1_existing_fit_still_skips_without_preprocessing(self):
        artifact = {"two_stage": {"block_results": [{}, {}]}}
        with patch.object(batch_sm, "discover_sm_days", return_value=self.days), \
             patch.object(batch_sm, "_saved_paths", side_effect=self.paths_for), \
             patch.object(batch_sm, "_prepare_day") as prepare, \
             patch.object(batch_sm.sm_day, "load_sm_day_fit", return_value=artifact), \
             patch.object(batch_sm, "_fit_two_state_initialization") as fit:
            result = batch_sm.fit_sm_batch("raw", "exports", "save",
                                          include_no_background=False)
        self.assertEqual(result["summary"].iloc[0].status, "skipped-existing")
        prepare.assert_not_called()
        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
