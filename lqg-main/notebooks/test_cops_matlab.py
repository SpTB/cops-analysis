"""Native and WSL Windows-MATLAB dispatch without a MATLAB dependency."""
import ast
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cops_matlab
import sessionio


class MatlabDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"COPS_MATLAB_EXECUTABLE": ""})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_native_windows_prefers_matlab_on_path(self):
        with patch.object(cops_matlab, "_is_windows", return_value=True), \
             patch.object(cops_matlab, "_is_wsl", return_value=False), \
             patch.object(cops_matlab.shutil, "which", return_value=r"C:\MATLAB\bin\matlab.exe"), \
             patch.object(cops_matlab, "_windows_matlab_candidates") as candidates:
            runtime = cops_matlab.resolve_matlab()
        self.assertEqual(runtime.executable, r"C:\MATLAB\bin\matlab.exe")
        self.assertFalse(runtime.windows_interop)
        self.assertEqual(runtime.backend, "windows")
        candidates.assert_not_called()

    def test_native_linux_matlab_is_preferred_even_in_wsl(self):
        with patch.object(cops_matlab, "_is_windows", return_value=False), \
             patch.object(cops_matlab, "_is_wsl", return_value=True), \
             patch.object(cops_matlab.shutil, "which", side_effect=lambda name: "/opt/MATLAB/bin/matlab" if name == "matlab" else None), \
             patch.object(cops_matlab, "_windows_matlab_candidates") as candidates:
            runtime = cops_matlab.resolve_matlab()
        self.assertEqual(runtime.executable, "/opt/MATLAB/bin/matlab")
        self.assertFalse(runtime.windows_interop)
        self.assertEqual(runtime.backend, "linux")
        candidates.assert_not_called()

    def test_wsl_falls_back_to_windows_executable_on_path(self):
        executable = "/mnt/c/Program Files/MATLAB/R2023a/bin/matlab.exe"
        with patch.object(cops_matlab, "_is_windows", return_value=False), \
             patch.object(cops_matlab, "_is_wsl", return_value=True), \
             patch.object(cops_matlab.shutil, "which", side_effect=lambda name: executable if name == "matlab.exe" else None):
            runtime = cops_matlab.resolve_matlab()
        self.assertEqual(runtime.executable, executable)
        self.assertTrue(runtime.windows_interop)
        self.assertEqual(runtime.backend, "wsl-windows")

    def test_wsl_uses_newest_program_files_candidate(self):
        newest = Path("/mnt/c/Program Files/MATLAB/R2026b/bin/matlab.exe")
        older = Path("/mnt/c/Program Files/MATLAB/R2023a/bin/matlab.exe")
        with patch.object(cops_matlab, "_is_windows", return_value=False), \
             patch.object(cops_matlab, "_is_wsl", return_value=True), \
             patch.object(cops_matlab.shutil, "which", return_value=None), \
             patch.object(cops_matlab, "_windows_matlab_candidates", return_value=[newest, older]):
            runtime = cops_matlab.resolve_matlab()
        self.assertEqual(runtime.executable, str(newest))
        self.assertTrue(runtime.windows_interop)

    def test_native_linux_does_not_attempt_windows_fallback(self):
        with patch.object(cops_matlab, "_is_windows", return_value=False), \
             patch.object(cops_matlab, "_is_wsl", return_value=False), \
             patch.object(cops_matlab.shutil, "which", return_value=None), \
             patch.object(cops_matlab, "_windows_matlab_candidates") as candidates:
            with self.assertRaisesRegex(FileNotFoundError, "MATLAB"):
                cops_matlab.resolve_matlab()
        candidates.assert_not_called()

    def test_explicit_executable_overrides_environment_and_discovery(self):
        with TemporaryDirectory() as folder:
            executable = Path(folder).resolve() / "selected matlab.exe"
            executable.touch()
            with patch.dict(os.environ, {"COPS_MATLAB_EXECUTABLE": "wrong-from-env"}), \
                 patch.object(cops_matlab, "_is_windows", return_value=True), \
                 patch.object(cops_matlab, "_is_wsl", return_value=False), \
                 patch.object(cops_matlab.shutil, "which", return_value=None):
                runtime = cops_matlab.resolve_matlab(executable)
        self.assertEqual(runtime.executable, str(executable))
        self.assertFalse(runtime.windows_interop)

    def test_environment_executable_is_honored(self):
        with TemporaryDirectory() as folder:
            executable = Path(folder).resolve() / "environment matlab.exe"
            executable.touch()
            with patch.dict(os.environ, {"COPS_MATLAB_EXECUTABLE": str(executable)}), \
                 patch.object(cops_matlab, "_is_windows", return_value=True), \
                 patch.object(cops_matlab, "_is_wsl", return_value=False):
                runtime = cops_matlab.resolve_matlab()
        self.assertEqual(runtime.executable, str(executable))

    def test_invalid_override_does_not_silently_fall_back(self):
        with TemporaryDirectory() as folder:
            missing = Path(folder).resolve() / "missing-matlab.exe"
            with patch.dict(os.environ, {"COPS_MATLAB_EXECUTABLE": str(missing)}), \
                 patch.object(cops_matlab, "_is_windows", return_value=True), \
                 patch.object(cops_matlab.shutil, "which", return_value=None), \
                 patch.object(cops_matlab, "_windows_matlab_candidates") as candidates:
                with self.assertRaisesRegex(FileNotFoundError, "MATLAB|executable|override"):
                    cops_matlab.resolve_matlab()
        candidates.assert_not_called()


class MatlabPathTests(unittest.TestCase):
    def setUp(self):
        self.runtime = cops_matlab.MatlabRuntime(
            executable="/mnt/c/MATLAB/bin/matlab.exe",
            windows_interop=True, backend="wsl-windows")

    def test_absolute_windows_drive_and_unc_paths_are_preserved(self):
        for value in (r"V:\lsr-nienborg\data\CoPs\source.mat",
                      r"\\server\share\folder with spaces\source.mat"):
            with self.subTest(value=value), \
                 patch.object(cops_matlab.subprocess, "run", side_effect=AssertionError("No translation needed")):
                self.assertEqual(self.runtime.path(value), value)

    def test_wslpath_receives_literal_arguments_without_a_shell(self):
        value = "/mnt/c/data's folder/with spaces/input.mat"
        translated = "C:\\data's folder\\with spaces\\input.mat"
        completed = subprocess.CompletedProcess([], 0, translated + "\n", "")
        with patch.object(cops_matlab.subprocess, "run", return_value=completed) as run:
            actual = self.runtime.path(value)
        self.assertEqual(actual, translated)
        self.assertEqual(run.call_args.args[0], ["wslpath", "-w", "-a", value])
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_failed_wslpath_translation_is_not_guessed(self):
        with patch.object(cops_matlab.subprocess, "run", return_value=
                          subprocess.CompletedProcess([], 1, "", "mount unavailable")):
            with self.assertRaisesRegex((RuntimeError, ValueError), "wslpath|translat|mount"):
                self.runtime.path("/unmounted/data.mat")

    def test_empty_wslpath_result_is_rejected(self):
        with patch.object(cops_matlab.subprocess, "run", return_value=
                          subprocess.CompletedProcess([], 0, "\n", "")):
            with self.assertRaises((RuntimeError, ValueError)):
                self.runtime.path("/mnt/c/source.mat")

    def test_host_path_translates_windows_and_unc_inputs_for_wsl(self):
        with TemporaryDirectory() as directory:
            expected = Path(directory).resolve() / "cache.mat"
            for value in (r"C:\cache\file.mat", r"\\server\share\file.mat"):
                with self.subTest(value=value), \
                     patch.object(cops_matlab, "_is_wsl", return_value=True), \
                     patch.object(cops_matlab, "_wslpath", return_value=str(expected)) as convert:
                    self.assertEqual(self.runtime.host_path(value), expected)
                convert.assert_called_once_with(value, windows=False)


class MatlabCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.exporter = self.root / "current checkout" / "exportCoPsTwoTargetLqg.m"
        self.exporter.parent.mkdir()
        self.exporter.touch()
        self.runtime = cops_matlab.MatlabRuntime("matlab", False, "windows")

    def build(self, **kwargs):
        with patch.object(sessionio, "resolve_matlab_exporter", return_value=self.exporter):
            return cops_matlab.build_export_command(
                self.runtime, "exportCoPsTwoTargetLqg",
                self.root / "data's source.mat", self.root / "cache's output.mat", **kwargs)

    def test_command_pins_and_verifies_the_exact_checkout(self):
        command = self.build(options={"mainOnly": False, "includePreTrials": True})
        self.assertIn("which('exportCoPsTwoTargetLqg')", command)
        self.assertIn("'-begin'", command)
        self.assertIn("clear exportCoPsTwoTargetLqg", command)
        self.assertIn("CoPs:WrongExporter", command)
        self.assertIn("current checkout", command)
        self.assertNotIn("savepath", command)
        self.assertIn("'mainOnly',false", command)
        self.assertIn("'includePreTrials',true", command)

    def test_apostrophes_are_matlab_escaped_not_shell_escaped(self):
        command = self.build(options={"note": "value's note"})
        self.assertIn("data''s source.mat", command)
        self.assertIn("cache''s output.mat", command)
        self.assertIn("value''s note", command)

    def test_untrusted_function_and_option_keys_cannot_be_executed(self):
        with self.assertRaises((ValueError, TypeError)):
            cops_matlab.build_export_command(
                self.runtime, "exporter);system('bad')", "source.mat", "cache.mat")
        with self.assertRaises((ValueError, TypeError)):
            self.build(options={"name');system('bad')": True})

    def test_nonfinite_and_nonprimitive_options_are_rejected(self):
        for value in (float("nan"), float("inf"), [1, 2], object()):
            with self.subTest(value=type(value).__name__), self.assertRaises((ValueError, TypeError)):
                self.build(options={"setting": value})

    def test_wsl_command_translates_exporter_input_and_output(self):
        translated = []

        def translate(value):
            translated.append(str(value))
            return "C:\\translated\\" + Path(value).name

        runtime = cops_matlab.MatlabRuntime("matlab.exe", True, "wsl-windows")
        with patch.object(sessionio, "resolve_matlab_exporter", return_value=self.exporter), \
             patch.object(cops_matlab.MatlabRuntime, "path", side_effect=translate):
            command = cops_matlab.build_export_command(
                runtime, "exportCoPsTwoTargetLqg", self.root / "source.mat", self.root / "cache.mat")
        self.assertIn(str(self.exporter), translated)
        self.assertIn(str(self.root / "source.mat"), translated)
        self.assertIn(str(self.root / "cache.mat"), translated)
        self.assertIn("translated", command)


class MatlabDispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source.mat"
        self.source.touch()
        self.output = self.root / "cache.mat"
        self.runtime = cops_matlab.MatlabRuntime("selected-matlab", False, "windows")

    def execute(self, **kwargs):
        return cops_matlab.run_matlab_export(
            "exportCoPsTwoTargetLqg", self.source, self.output,
            options={"mainOnly": False}, **kwargs)

    def test_success_uses_argument_vector_and_returns_completed_process(self):
        completed = subprocess.CompletedProcess([], 0, "exported", "")

        def run(args, **kwargs):
            self.output.touch()
            return completed

        with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
             patch.object(cops_matlab, "build_export_command", return_value="PINNED_EXPORT;"), \
             patch.object(cops_matlab.subprocess, "run", side_effect=run) as call:
            actual = self.execute(timeout_seconds=123)
        self.assertIs(actual, completed)
        self.assertEqual(call.call_args.args[0], ["selected-matlab", "-batch", "PINNED_EXPORT;"])
        self.assertEqual(call.call_args.kwargs["timeout"], 123)
        self.assertFalse(call.call_args.kwargs.get("shell", False))

    def test_mathworks_5001_reports_the_actual_startup_failure(self):
        failed = subprocess.CompletedProcess([], 1, "", "MathWorks services error 5001")
        with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
             patch.object(cops_matlab, "build_export_command", return_value="EXPORT;"), \
             patch.object(cops_matlab.subprocess, "run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "5001"):
                self.execute()
        self.assertFalse(self.output.exists())

    def test_successful_exit_without_output_is_not_success(self):
        with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
             patch.object(cops_matlab, "build_export_command", return_value="EXPORT;"), \
             patch.object(cops_matlab.subprocess, "run", return_value=
                          subprocess.CompletedProcess([], 0, "no file written", "")):
            with self.assertRaisesRegex(RuntimeError, "output|file|export"):
                self.execute()

    def test_timeout_is_actionable_and_does_not_silently_retry(self):
        with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
             patch.object(cops_matlab, "build_export_command", return_value="EXPORT;"), \
             patch.object(cops_matlab.subprocess, "run", side_effect=
                          subprocess.TimeoutExpired(["matlab"], 7, output="partial output")) as run:
            with self.assertRaisesRegex(RuntimeError, "timeout|timed out|exceeded"):
                self.execute(timeout_seconds=7)
        run.assert_called_once()

    def test_requested_minimum_schema_is_enforced_after_export(self):
        from scipy.io import savemat

        for version in (4, 5):
            with self.subTest(version=version):
                def run(args, **kwargs):
                    savemat(self.output, {"formatVersion": version})
                    return subprocess.CompletedProcess(args, 0, "exported", "")

                with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
                     patch.object(cops_matlab, "build_export_command", return_value="EXPORT;"), \
                     patch.object(cops_matlab.subprocess, "run", side_effect=run):
                    if version < 5:
                        with self.assertRaisesRegex(ValueError, "formatVersion=4.*5"):
                            self.execute(minimum_format_version=5)
                    else:
                        self.assertEqual(self.execute(minimum_format_version=5).returncode, 0)

    def test_raw_source_cannot_be_used_as_output(self):
        with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
             patch.object(cops_matlab.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "overwrite.*raw"):
                cops_matlab.run_matlab_export("exportCoPsTwoTargetLqg", self.source, self.source)
        run.assert_not_called()

    def test_inaccessible_raw_source_does_not_launch_matlab(self):
        with patch.object(cops_matlab, "resolve_matlab", return_value=self.runtime), \
             patch.object(cops_matlab.subprocess, "run") as run:
            with self.assertRaisesRegex(FileNotFoundError, "source.*accessible"):
                cops_matlab.run_matlab_export("exportCoPsTwoTargetLqg", self.root / "missing.mat", self.output)
        run.assert_not_called()

    def test_wsl_dispatch_accepts_direct_windows_source_and_output_arguments(self):
        source = r"V:\raw data\source.mat"
        output = r"C:\cache data\cache.mat"
        runtime = cops_matlab.MatlabRuntime("matlab.exe", True, "wsl-windows")

        def translate(value, *, windows):
            self.assertFalse(windows)
            return {source: str(self.source), output: str(self.output)}[value]

        def run(args, **kwargs):
            self.output.touch()
            return subprocess.CompletedProcess(args, 0, "exported", "")

        with patch.object(cops_matlab, "resolve_matlab", return_value=runtime), \
             patch.object(cops_matlab, "_is_wsl", return_value=True), \
             patch.object(cops_matlab, "_wslpath", side_effect=translate) as convert, \
             patch.object(cops_matlab, "build_export_command", return_value="WINDOWS_EXPORT;") as build, \
             patch.object(cops_matlab.subprocess, "run", side_effect=run):
            result = cops_matlab.run_matlab_export("exportCoPsTwoTargetLqg", source, output)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(convert.call_count, 2)
        self.assertEqual(build.call_args.args[2:4], (self.source, self.output))

    def test_runtime_module_does_not_import_jax(self):
        source = Path(cops_matlab.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        self.assertFalse(any(name == "jax" or name.startswith("jax.") for name in imported))


if __name__ == "__main__":
    unittest.main()
