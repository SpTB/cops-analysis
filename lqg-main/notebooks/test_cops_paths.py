"""Shared defaults and cross-platform spelling, without network access."""
from pathlib import Path
import os
import unittest
from unittest.mock import patch

import cops_paths


class CoPsPathTests(unittest.TestCase):
    def test_default_has_read_only_share_subfolder(self):
        with patch.dict(os.environ, {"COPS_DATA_ROOT": ""}):
            self.assertEqual(cops_paths.data_root(), cops_paths.host_path(r"V:\lsr-nienborg\data\CoPs"))

    def test_wsl_translation_includes_extra_folder(self):
        value = cops_paths.host_path(r"V:\lsr-nienborg\data\CoPs", host_os="posix")
        self.assertEqual(value.as_posix(), "/mnt/v/lsr-nienborg/data/CoPs")

    def test_explicit_path_overrides_environment(self):
        with patch.dict(os.environ, {"COPS_DATA_ROOT": "wrong-root"}):
            self.assertEqual(cops_paths.data_root("selected-root"), Path("selected-root"))

    def test_environment_is_read_on_every_call(self):
        with patch.dict(os.environ, {"COPS_DATA_ROOT": "one-root"}):
            self.assertEqual(cops_paths.data_root(), Path("one-root"))
            os.environ["COPS_DATA_ROOT"] = "another-root"
            self.assertEqual(cops_paths.data_root(), Path("another-root"))

    def test_explicit_legacy_path_is_not_silently_rewritten(self):
        self.assertEqual(cops_paths.host_path(r"Y:\data\CoPs", host_os="posix").as_posix(), "/mnt/y/data/CoPs")

    def test_native_linux_path_and_spaces_preserved(self):
        self.assertEqual(cops_paths.host_path("/data/local copy/CoPs", host_os="posix").as_posix(), "/data/local copy/CoPs")


if __name__ == "__main__":
    unittest.main()
