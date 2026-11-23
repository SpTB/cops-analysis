"""Modeling exports must come from this checkout and satisfy their schema.

MATLAB itself is mocked: the fixtures exercise the same on-disk acceptance
and non-overwriting publication paths used by the real batch.
"""
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

import sessionio


class ModelingExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.raw = self.root / "raw" / "lychee" / "2026.10.01" / "rewSwitches" / "ly_14.32.mat"
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(b"raw file must remain unchanged")
        self.outputs = self.root / "modeling"
        self.folder = self.outputs / "lychee" / "2026.10.01"
        self.canonical = self.folder / "2026.10.01_b01_n3.mat"
        self.command = None

    @staticmethod
    def write_export(path, *, version=5, missing=(), invalid=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "trialIdx": np.array([1, 2, 3]),
            "jointBlockIdx": np.array([1.0, 1.0, 2.0]),
            "jointBlockTrialIdx": np.array([1.0, 2.0, 1.0]),
        }
        for key in missing:
            meta.pop(key)
        if invalid:
            meta.update(invalid)
        savemat(path, {
            "formatVersion": version,
            "opts": {"includePreTrials": True},
            "x1": np.zeros((3, 4, 2)),
            "x2": np.zeros((3, 4, 2)),
            "gaze": np.zeros((3, 4, 2)),
            "mask": np.ones((3, 4), dtype=bool),
            "trialMeta": meta,
        })

    def fake_matlab(self, **fixture):
        def run(arguments, **kwargs):
            self.command = arguments[-1]
            matches = re.findall(
                r"exportCoPsTwoTargetLqg\('(?:[^']|'')*',\s*'((?:[^']|'')*)'",
                self.command,
            )
            self.assertTrue(matches, "MATLAB command must call the intended exporter")
            self.write_export(matches[-1].replace("''", "'"), **fixture)
            return SimpleNamespace(returncode=0, stdout="mock MATLAB export", stderr="")
        return run

    def ensure(self):
        from cops_matlab import MatlabRuntime
        with patch("cops_matlab.resolve_matlab", return_value=MatlabRuntime(
            "mock-matlab", False, "native-test",
        )):
            return sessionio.ensure_modeling_export(
                self.raw, output_root=self.outputs, block_num=1,
                minimum_format_version=5, matlab_executable="mock-matlab",
            )

    def test_command_pins_this_checkout_and_verifies_resolution(self):
        with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab()):
            result = self.ensure()
        expected = Path(sessionio.__file__).resolve().parents[2] / "exportCoPsTwoTargetLqg.m"
        self.assertIn("addpath('" + str(expected.parent).replace("\\", "/") + "'", self.command)
        self.assertIn("which('exportCoPsTwoTargetLqg')", self.command)
        self.assertEqual(result, self.canonical)
        self.assertEqual(self.raw.read_bytes(), b"raw file must remain unchanged")

    def test_missing_local_exporter_refuses_global_matlab_fallback(self):
        absent_module = self.root / "isolated_checkout" / "notebooks" / "sessionio.py"
        with patch.object(sessionio, "__file__", str(absent_module)):
            with self.assertRaisesRegex(FileNotFoundError, "global-path fallback"):
                sessionio.resolve_matlab_exporter()

    def test_exporter_outside_analysis_checkout_is_not_used(self):
        absent_module = self.root / "isolated_checkout" / "lqg-main" / "notebooks" / "sessionio.py"
        (self.root / "exportCoPsTwoTargetLqg.m").touch()
        with patch.object(sessionio, "__file__", str(absent_module)):
            with self.assertRaisesRegex(FileNotFoundError, "global-path fallback"):
                sessionio.resolve_matlab_exporter()

    def test_preamble_uses_checkout_directory_without_changing_saved_path(self):
        command = sessionio.matlab_exporter_preamble()
        self.assertIn("cd('", command)
        self.assertIn("'-begin'", command)
        self.assertIn("clear exportCoPsTwoTargetLqg", command)
        self.assertIn("CoPs:WrongExporter", command)
        self.assertNotIn("savepath", command)

    def test_rejects_new_v4_before_canonical_publication(self):
        with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab(version=4)):
            with self.assertRaisesRegex((ValueError, RuntimeError), r"(?i)(format|version).*(4|5)"):
                self.ensure()
        self.assertFalse(self.canonical.exists())
        self.assertEqual(self.raw.read_bytes(), b"raw file must remain unchanged")

    def test_new_v5_requires_both_block_labels(self):
        for field in ("jointBlockIdx", "jointBlockTrialIdx"):
            with self.subTest(field=field):
                with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab(missing=(field,))):
                    with self.assertRaisesRegex((ValueError, RuntimeError), field):
                        self.ensure()
                self.assertFalse(self.canonical.exists())

    def test_new_v5_requires_finite_positive_integer_block_labels(self):
        for value in (np.array([1.0, np.nan, 2.0]), np.array([1.0, 0.0, 2.0]), np.array([1.0, 1.5, 2.0])):
            with self.subTest(value=value):
                with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab(invalid={"jointBlockIdx": value})):
                    with self.assertRaisesRegex((ValueError, RuntimeError), "jointBlockIdx"):
                        self.ensure()
                self.assertFalse(self.canonical.exists())

    def test_new_v5_requires_one_block_label_per_exported_trial(self):
        with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab(invalid={"jointBlockIdx": np.array([1.0, 2.0])})):
            with self.assertRaisesRegex((ValueError, RuntimeError), "jointBlockIdx"):
                self.ensure()
        self.assertFalse(self.canonical.exists())

    def test_reuses_valid_v5_cache_without_matlab_or_byte_changes(self):
        self.write_export(self.canonical)
        before = self.canonical.read_bytes()
        with patch.object(sessionio.subprocess, "run") as matlab:
            result = self.ensure()
        matlab.assert_not_called()
        self.assertEqual(result, self.canonical)
        self.assertEqual(before, self.canonical.read_bytes())

    def test_v5_cache_missing_labels_is_not_silently_reused(self):
        self.write_export(self.canonical, missing=("jointBlockIdx",))
        before = self.canonical.read_bytes()
        with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab()):
            with self.assertRaises((FileExistsError, ValueError, RuntimeError)):
                self.ensure()
        self.assertEqual(before, self.canonical.read_bytes())

    def test_incompatible_collision_preserves_old_file_and_names_it(self):
        self.write_export(self.canonical, version=4)
        before = self.canonical.read_bytes()
        with patch.object(sessionio.subprocess, "run", side_effect=self.fake_matlab()):
            with self.assertRaises((FileExistsError, ValueError, RuntimeError)) as caught:
                self.ensure()
        self.assertIn(self.canonical.name, str(caught.exception))
        self.assertEqual(before, self.canonical.read_bytes())


if __name__ == "__main__":
    unittest.main()
