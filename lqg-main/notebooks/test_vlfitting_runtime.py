"""Runtime setup tests need no physical GPU, network drive, or MATLAB."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import vlfitting_runtime as runtime


class RuntimeContracts(unittest.TestCase):
    def test_existing_root_accepts_both_without_requiring_animal_dirs(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(runtime.validate_data_root(directory, animal="both"), Path(directory))

    def test_missing_windows_mount_error_is_actionable(self):
        with patch.object(runtime.Path, "is_dir", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "sudo mount -t drvfs 'Y:' /mnt/y") as caught:
                runtime.validate_data_root("/mnt/y/data/CoPs", animal="lychee")
        self.assertIn("not a GPU/JAX", str(caught.exception))
        self.assertIn("COPS_DATA_ROOT", str(caught.exception))

    def test_native_missing_root_does_not_invent_a_windows_drive(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError) as caught:
                runtime.validate_data_root(Path(directory)/"missing")
        self.assertNotIn("sudo mount", str(caught.exception))

    def fake_jax(self, gpu=True):
        config = SimpleNamespace(update=lambda *args: None)
        calls = []
        def devices(backend):
            calls.append(backend)
            if backend == "gpu" and not gpu:
                raise RuntimeError("CUDA unavailable")
            return [SimpleNamespace(platform=backend)]
        def put(array, device):
            self.assertIsInstance(array, np.ndarray)
            self.assertEqual(runtime.os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
            return SimpleNamespace(block_until_ready=lambda: None)
        return SimpleNamespace(config=config, devices=devices, device_put=put, __version__="test"), calls

    def test_auto_prefers_gpu_and_disables_preallocation_before_import(self):
        fake, calls = self.fake_jax()
        def importer(name):
            self.assertEqual(name, "jax")
            self.assertEqual(runtime.os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
            return fake
        with TemporaryDirectory() as directory, patch.dict(runtime.os.environ, {}, clear=False), patch.object(runtime.importlib, "import_module", side_effect=importer):
            result = runtime.configure_jax(cache_dir=directory)
        self.assertEqual(calls, ["gpu"])
        self.assertEqual(result["platform"], "gpu")

    def test_auto_falls_back_to_cpu_but_explicit_gpu_raises(self):
        fake, calls = self.fake_jax(gpu=False)
        with TemporaryDirectory() as directory, patch.dict(runtime.os.environ, {}, clear=False), patch.object(runtime.importlib, "import_module", return_value=fake):
            result = runtime.configure_jax(cache_dir=directory)
            with self.assertRaisesRegex(RuntimeError, "GPU JAX was requested"):
                runtime.configure_jax("gpu", cache_dir=directory)
        self.assertEqual(result["platform"], "cpu")
        self.assertIn("CUDA unavailable", result["fallback_reason"])
        self.assertEqual(calls[:2], ["gpu", "cpu"])

    def test_cpu_selection_does_not_probe_gpu(self):
        fake, calls = self.fake_jax()
        with TemporaryDirectory() as directory, patch.dict(runtime.os.environ, {}, clear=False), patch.object(runtime.importlib, "import_module", return_value=fake):
            result = runtime.configure_jax("cpu", cache_dir=directory)
        self.assertEqual(calls, ["cpu"])
        self.assertEqual(result["platform"], "cpu")


if __name__ == "__main__":
    unittest.main()
