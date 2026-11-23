"""Rate conventions must never silently reuse incompatible recovery results.

All tests use tiny serialized sentinels or intercept simulation. No task history,
learner trajectory, optimizer, or JAX compilation is run by this test module.
"""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib

import vlrate
import vlrecover


class SimulationReached(RuntimeError):
    pass


ROW = {"parameter_id": "pearce_hall_checkpoint_contract", "family": "pearce_hall",
       "alpha": .5, "eta": .5}


def configuration(mode):
    options = dict(associative_update=mode, associative_reference_area_deg2=1.,
                   associative_max_rate_per_s=30.)
    return dict(simulator_kwargs=options.copy(),
                replay_kwargs=dict(options, rw_value_difference_scale=.01),
                simulation_backend="numpy", n_sessions=1,
                resume_legacy_checkpoints=True, likelihood="discrete")


def checkpoint_name(config):
    """Independent expected public filename contract, not an imported helper."""
    semantic_hash = joblib.hash((vlrate.SCHEMA, config))[:12]
    mode = config["replay_kwargs"]["associative_update"]
    return (f"v8rate_{mode}_{semantic_hash}_numpy_{ROW['parameter_id']}"
            "_rep000.joblib")


def invoke(directory, config):
    return vlrecover._recovery_job(
        ROW, 0, config, directory, True, 1, "numpy", "auto", 1, 1, "auto", False)


def sentinel(label):
    return dict(family="pearce_hall", parameter_id=ROW["parameter_id"],
                replicate=0, provenance=label)


class CheckpointIsolationTests(unittest.TestCase):
    def test_legacy_v5_still_loads_without_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            old_path = Path(directory)/f"v5_numpy_{ROW['parameter_id']}_rep000.joblib"
            joblib.dump(sentinel("old-v5"), old_path)
            with patch.object(vlrecover, "simulate_family_sessions", side_effect=SimulationReached):
                result = invoke(directory, configuration("legacy"))
            self.assertEqual(result["provenance"], "old-v5")

    def test_new_modes_refuse_v5_even_when_legacy_resume_enabled(self):
        for mode in ("rate_local", "rate_shared"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                old_path = Path(directory)/f"v5_numpy_{ROW['parameter_id']}_rep000.joblib"
                joblib.dump(sentinel("must-not-be-used"), old_path)
                with patch.object(vlrecover, "simulate_family_sessions", side_effect=SimulationReached):
                    with self.assertRaises(SimulationReached):
                        invoke(directory, configuration(mode))

    def test_corrected_alignment_cannot_resume_old_nominal_checkpoint(self):
        config = configuration("legacy")
        config["transition_alignment"] = "simulator"
        with tempfile.TemporaryDirectory() as directory:
            joblib.dump(sentinel("old-nominal"),
                Path(directory)/f"v5_numpy_{ROW['parameter_id']}_rep000.joblib")
            with patch.object(vlrecover, "simulate_family_sessions", side_effect=SimulationReached):
                with self.assertRaises(SimulationReached):
                    invoke(directory, config)

    def test_matching_semantic_checkpoint_loads_without_simulation(self):
        for mode in ("rate_local", "rate_shared"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                config = configuration(mode)
                joblib.dump(sentinel(mode), Path(directory)/checkpoint_name(config))
                with patch.object(vlrecover, "simulate_family_sessions", side_effect=SimulationReached):
                    result = invoke(directory, config)
                self.assertEqual(result["provenance"], mode)

    def test_mode_reference_area_and_readout_changes_invalidate_checkpoint(self):
        original = configuration("rate_local")
        alternatives = []
        other_mode = configuration("rate_shared")
        alternatives.append(other_mode)
        for section, key, value in (
                ("replay_kwargs", "associative_reference_area_deg2", 2.),
                ("replay_kwargs", "rw_value_difference_scale", .02),
                ("replay_kwargs", "associative_max_rate_per_s", 15.)):
            alternative = copy.deepcopy(original)
            alternative[section][key] = value
            if key.startswith("associative_"):
                alternative["simulator_kwargs"][key] = value
            alternatives.append(alternative)
        with tempfile.TemporaryDirectory() as directory:
            joblib.dump(sentinel("old-semantics"), Path(directory)/checkpoint_name(original))
            for alternative in alternatives:
                with self.subTest(config=alternative):
                    self.assertNotEqual(checkpoint_name(original), checkpoint_name(alternative))
                    with patch.object(vlrecover, "simulate_family_sessions", side_effect=SimulationReached):
                        with self.assertRaises(SimulationReached):
                            invoke(directory, alternative)

    def test_schema_revision_invalidates_rate_checkpoint(self):
        config = configuration("rate_local")
        with tempfile.TemporaryDirectory() as directory:
            joblib.dump(sentinel("old-schema"), Path(directory)/checkpoint_name(config))
            with patch.object(vlrate, "SCHEMA", vlrate.SCHEMA+"-next"), \
                    patch.object(vlrecover, "simulate_family_sessions", side_effect=SimulationReached):
                with self.assertRaises(SimulationReached):
                    invoke(directory, config)


class SimulationCacheIsolationTests(unittest.TestCase):
    @staticmethod
    def key(config):
        return vlrecover._simulation_session_cache_key(
            "pearce_hall", {"alpha": .5, "eta": .5}, config, 0, 0)

    def test_cache_keys_distinguish_mode_gain_units_and_readout(self):
        original = configuration("rate_local")
        variants = [configuration("legacy"), configuration("rate_shared")]
        for key, value in (("associative_reference_area_deg2", 2.),
                           ("associative_max_rate_per_s", 15.),
                           ("rw_value_difference_scale", .02)):
            changed = copy.deepcopy(original)
            changed["replay_kwargs"][key] = value
            if key.startswith("associative_"):
                changed["simulator_kwargs"][key] = value
            variants.append(changed)
        original_key = self.key(original)
        variant_keys = [self.key(variant) for variant in variants]
        self.assertNotIn(original_key, variant_keys)
        self.assertEqual(len(set(variant_keys)), len(variant_keys))

    def test_independent_session_cache_reuses_across_count_and_scoring_changes(self):
        original = configuration("rate_local")
        expanded = copy.deepcopy(original)
        expanded["n_sessions"] = 20
        expanded["likelihood"] = "event_exposure"
        self.assertEqual(self.key(original), self.key(expanded))

    def test_simulation_and_replay_units_must_agree_before_any_simulation(self):
        for key, value in (("associative_update", "rate_shared"),
                           ("associative_reference_area_deg2", 2.),
                           ("associative_max_rate_per_s", 15.)):
            config = configuration("rate_local")
            config["replay_kwargs"][key] = value
            with self.subTest(key=key), patch.object(vlrecover, "_simulate_one_session") as simulate:
                with self.assertRaisesRegex(ValueError, "Simulation and replay associative settings must match"):
                    vlrecover.simulate_family_sessions("pearce_hall", {"alpha": .5, "eta": .5}, config)
                simulate.assert_not_called()

    def test_matching_units_with_no_sessions_do_not_require_a_simulator(self):
        config = configuration("rate_local")
        config["n_sessions"] = 0
        with patch.object(vlrecover, "_simulate_one_session") as simulate:
            self.assertEqual(vlrecover.simulate_family_sessions(
                "pearce_hall", {"alpha": .5, "eta": .5}, config), [])
            simulate.assert_not_called()


class CompletedCheckpointLoaderTests(unittest.TestCase):
    def write_examples(self, directory):
        examples = (
            ("legacy", None, None),
            ("local-a-old", "rate_local", "configuration-a"),
            ("shared-a", "rate_shared", "configuration-a"),
            ("local-b", "rate_local", "configuration-b"),
            ("local-a-new", "rate_local", "configuration-a"),
        )
        for index, (label, mode, key) in enumerate(examples, 1):
            record = sentinel(label)
            if mode is not None:
                record.update(associative_update=mode, associative_config_key=key)
            path = Path(directory)/f"{index}_{label}.joblib"
            joblib.dump(record, path)
            # Explicit times isolate newest-result behavior from filesystem
            # timestamp resolution and path enumeration order.
            os.utime(path, (1000+index, 1000+index))

    def test_loader_keeps_different_modes_and_configurations(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_examples(directory)
            result = vlrecover.load_recovery_checkpoints(directory)
            self.assertEqual(len(result), 4)
            self.assertEqual(set(result.provenance),
                             {"legacy", "local-a-new", "shared-a", "local-b"})
            self.assertEqual(set(result.associative_update),
                             {"legacy", "rate_local", "rate_shared"})
            self.assertEqual(result.loc[result.provenance == "legacy", "associative_config_key"].iloc[0],
                             "legacy")

    def test_loader_filter_selects_before_configuration_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_examples(directory)
            for selection in ("rate_local", ("rate_local",)):
                with self.subTest(selection=selection):
                    result = vlrecover.load_recovery_checkpoints(
                        directory, associative_updates=selection)
                    self.assertEqual(len(result), 2)
                    self.assertEqual(set(result.provenance), {"local-a-new", "local-b"})

    def test_loader_can_select_legacy_and_multiple_conventions(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_examples(directory)
            result = vlrecover.load_recovery_checkpoints(
                directory, associative_updates=("legacy", "rate_shared"))
            self.assertEqual(set(result.provenance), {"legacy", "shared-a"})


if __name__ == "__main__":
    unittest.main()
