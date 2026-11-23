"""Reward/gaze MATLAB calls pin the same local exporters as SM batches."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import rewlearn
import sessionio


class RewardExporterPathTests(unittest.TestCase):
    def test_gaze_export_uses_verified_local_preamble(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.mat", root / "cache.mat"
            source.touch()
            calls = []

            def run(arguments, **kwargs):
                calls.append(arguments)
                destination.touch()
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(rewlearn.shutil, "which", return_value="matlab"), \
                 patch.object(sessionio, "matlab_exporter_preamble", return_value="PINNED_GAZE; ") as pin, \
                 patch.object(rewlearn.subprocess, "run", side_effect=run):
                self.assertEqual(rewlearn.ensure_step_gaze_export(source, destination), destination.resolve())
            pin.assert_called_once_with("exportCoPsTwoTargetLqg")
            command = calls[0][-1]
            self.assertTrue(command.startswith("PINNED_GAZE; "))
            self.assertIn("'mainOnly',false", command)
            self.assertIn(str(source.resolve()).replace("\\", "/"), command)
            self.assertIn(str(destination.resolve()).replace("\\", "/"), command)

    def test_compact_export_uses_verified_local_preamble(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.mat", root / "cache.mat"
            source.touch()

            def run(arguments, **kwargs):
                destination.touch()
                self.assertTrue(arguments[-1].startswith("PINNED_COMPACT; "))
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(rewlearn.shutil, "which", return_value="matlab"), \
                 patch.object(sessionio, "matlab_exporter_preamble", return_value="PINNED_COMPACT; ") as pin, \
                 patch.object(rewlearn.subprocess, "run", side_effect=run):
                self.assertEqual(rewlearn.ensure_reward_learning_ex_export(source, destination), destination.resolve())
            pin.assert_called_once_with("exportCoPsRewardLearningEx")

    def test_relative_paths_are_absolute_before_matlab_changes_directory(self):
        with TemporaryDirectory() as directory:
            previous = Path.cwd()
            os.chdir(directory)
            try:
                Path("source.mat").touch()
                expected_output = Path("cache.mat").resolve()

                def run(arguments, **kwargs):
                    command = arguments[-1]
                    self.assertIn(str(Path("source.mat").resolve()).replace("\\", "/"), command)
                    self.assertIn(str(expected_output).replace("\\", "/"), command)
                    expected_output.touch()
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                with patch.object(rewlearn.shutil, "which", return_value="matlab"), \
                     patch.object(sessionio, "matlab_exporter_preamble", return_value="cd('exporter'); "), \
                     patch.object(rewlearn.subprocess, "run", side_effect=run):
                    self.assertEqual(rewlearn.ensure_step_gaze_export("source.mat", "cache.mat"), expected_output)
            finally:
                os.chdir(previous)

    def test_existing_gaze_cache_never_requires_matlab_or_changes_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.mat", root / "cache.mat"
            source.touch()
            destination.write_bytes(b"existing cache")
            os.utime(destination, (source.stat().st_mtime + 10,) * 2)
            with patch.object(rewlearn.shutil, "which", side_effect=AssertionError("Must reuse")), \
                 patch.object(rewlearn.subprocess, "run", side_effect=AssertionError("Must reuse")):
                self.assertEqual(rewlearn.ensure_step_gaze_export(source, destination), destination.resolve())
            self.assertEqual(destination.read_bytes(), b"existing cache")


if __name__ == "__main__":
    unittest.main()
