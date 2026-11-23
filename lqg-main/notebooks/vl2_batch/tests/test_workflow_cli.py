"""Subprocess and delivery integration; tiny data, no MATLAB/GPU/SSH/Slurm."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

NOTEBOOKS = Path(__file__).resolve().parents[2]
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))


class WorkflowCLI(unittest.TestCase):
    def test_required_new_session_cannot_be_silently_omitted(self):
        from vl2_batch.config import initial_config
        from vl2_batch.workflow import _check_cohort
        config = initial_config(animal="kaki", dataset="rewSwitches")
        config["study"]["n_folds"] = 2
        rows = [dict(session_id=name, animal="kaki", dataset="rewSwitches")
                for name in ("old_a", "old_b")]
        config["data"]["required_session_ids"] = ["old_a", "new_session"]
        with self.assertRaisesRegex(ValueError, "new_session.*not silently omitted"):
            _check_cohort(rows, config)
        config["data"]["required_session_ids"] = ["old_a", "old_b"]
        _check_cohort(rows, config)

    @classmethod
    def setUpClass(cls):
        from test_workflow_integration import fixture
        from vl2_batch import preparation
        cls.workspace = tempfile.TemporaryDirectory()
        cls.root = Path(cls.workspace.name).resolve()
        jobs, core, beliefs, fake_rewlearn, cls.calls = fixture()
        cls.bundle = cls.root/"bundle"
        with patch.dict(sys.modules, {"rewlearn": fake_rewlearn}):
            preparation.prepare_bundle(jobs, cls.bundle, cls.root/"fixture_cache",
                core=core, beliefs=beliefs, n_folds=2, seed=2026,
                prepare_options={"engine": "numpy", "jax_precision": "float64"},
                source_hashes={"fixture.py": "0"*64}, progress=lambda *_args: None)

    @classmethod
    def tearDownClass(cls):
        cls.workspace.cleanup()

    def subprocess_cli(self, *args, cold_import_check=False):
        env = dict(os.environ, PYTHONPATH=str(NOTEBOOKS), PYTHONDONTWRITEBYTECODE="1")
        if cold_import_check:
            script = (
                "import runpy,sys; sys.argv=['vl2_batch']+sys.argv[1:]\n"
                "try: runpy.run_module('vl2_batch',run_name='__main__')\n"
                "except SystemExit as error:\n"
                " assert error.code in (None,0), error.code\n"
                "assert 'numpy' not in sys.modules, 'numpy imported by metadata-only CLI'\n"
                "assert 'jax' not in sys.modules, 'JAX imported by metadata-only CLI'\n"
                "print('IMPORTS_CLEAN',file=sys.stderr)\n"
            )
            command = [sys.executable, "-B", "-c", script, *map(str, args)]
        else:
            command = [sys.executable, "-B", "-m", "vl2_batch", *map(str, args)]
        return subprocess.run(command, env=env, cwd=self.root, text=True,
                              capture_output=True, timeout=90)

    def project(self, name):
        from vl2_batch.config import initial_config
        from vl2_batch.common import atomic_json
        folder = self.root/name
        folder.mkdir()
        config = initial_config(animal="both", dataset="rewSwitches", inputs=self.bundle,
                                base=folder, direct=True)
        config["study"].update(n_folds=2, seed=2026, engine="numpy")
        path = folder/"project.json"
        atomic_json(path, config)
        return path, config

    def prepare(self, path):
        result = self.subprocess_cli("prepare", "--config", path)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout), result.stderr

    def test_help_and_init_do_not_import_numerical_libraries(self):
        help_result = self.subprocess_cli("--help", cold_import_check=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("IMPORTS_CLEAN", help_result.stderr)
        output = self.root/"cold_project.json"
        init = self.subprocess_cli("init", "--output", output,
            "--animal", "both", cold_import_check=True)
        self.assertEqual(init.returncode, 0, init.stderr)
        self.assertIn("IMPORTS_CLEAN", init.stderr)
        self.assertTrue(json.loads(output.read_text())["resources"]["require_preflight_approval"])

    def test_adopt_repeat_and_model_bounds_change_reuse_inputs(self):
        from vl2_batch.common import atomic_json
        path, config = self.project("reuse")
        first, _ = self.prepare(path)
        receipt = json.loads((Path(first["delivery"])/"delivery.json").read_text())
        input_archive = Path(receipt["input_archive"]["path"])
        input_stat = input_archive.stat()
        second, stderr = self.prepare(path)
        self.assertTrue(second["prepared_inputs_reused"])
        self.assertTrue(second["reused"])
        self.assertEqual(first["delivery"], second["delivery"])
        self.assertIn("REUSE complete delivery", stderr)
        config["study"]["gain_bounds"] = [0., 8.]
        atomic_json(path, config)
        changed, _ = self.prepare(path)
        changed_receipt = json.loads((Path(changed["delivery"])/"delivery.json").read_text())
        self.assertNotEqual(changed["delivery"], first["delivery"])
        self.assertTrue(Path(changed["bundle_path"]).samefile(self.bundle))
        self.assertEqual(changed_receipt["input_archive"]["path"], str(input_archive))
        self.assertEqual(input_archive.stat().st_mtime_ns, input_stat.st_mtime_ns)
        self.assertEqual(self.calls, {"load": 4, "prepare": 4, "ideal": 4})

    def test_policy_mismatch_stops_before_any_archive(self):
        from vl2_batch.common import atomic_json
        path, config = self.project("policy_mismatch")
        config["study"]["missing_history_policy"] = "pause"
        atomic_json(path, config)
        result = self.subprocess_cli("prepare", "--config", path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing_history_policy", result.stderr)
        self.assertFalse(list(path.parent.rglob("*.tar.gz")))
        self.assertFalse(path.with_suffix(".last_delivery.json").exists())

    def test_missing_delivery_archive_cannot_be_reported_ready(self):
        path, _ = self.project("missing_archive")
        first, _ = self.prepare(path)
        receipt = json.loads((Path(first["delivery"])/"delivery.json").read_text())
        archive = Path(receipt["code_archive"])
        archive.unlink()
        retry = self.subprocess_cli("prepare", "--config", path)
        if retry.returncode == 0:
            # Either repair automatically or stop with an actionable error;
            # silently returning READY for the broken receipt is never valid.
            self.assertTrue(archive.is_file(), retry.stdout+retry.stderr)
            with tarfile.open(archive, "r:gz") as source:
                self.assertTrue(source.getmembers())
        else:
            self.assertIn("VL2 ERROR", retry.stderr)

    def test_send_uses_config_pointer_and_mocked_transfer_only(self):
        from vl2_batch import cli
        path, _ = self.project("send")
        prepared, _ = self.prepare(path)
        with patch.object(cli, "send_delivery", return_value={"uploaded": True, "submitted": True}) as send, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["send", "--config", str(path), "--submit"]), 0)
        send.assert_called_once_with(prepared["delivery"], submit=True)
        commands = []
        events = []
        def execute(command, **kwargs):
            commands.append((command, kwargs))
            events.append("launch")
        with patch("vl2_batch.transfer.upload_archives", side_effect=lambda *a, **kw: events.append("upload")) as upload:
            cli.send_delivery(prepared["delivery"], submit=True, runner=execute)
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[0]["delivery"], prepared["delivery"])
        self.assertEqual(events, ["upload", "launch"])
        self.assertEqual([command[0][0] for command in commands], ["ssh"])
        self.assertTrue(all(options == {"check": True} for _, options in commands))
        self.assertNotIn("<printed-run-id>", commands[0][0][-1])
        self.assertIn("launch.sh", commands[0][0][-1])

    def test_upload_failure_never_launches_cluster_jobs(self):
        from vl2_batch.cli import send_delivery
        path, _ = self.project("failed_upload")
        prepared, _ = self.prepare(path)
        error = subprocess.CalledProcessError(1, ["sftp"])
        with patch("vl2_batch.transfer.upload_archives", side_effect=error), \
                patch("subprocess.run") as runner, self.assertRaises(subprocess.CalledProcessError):
            send_delivery(prepared["delivery"], submit=True)
        runner.assert_not_called()

    def test_changed_archive_is_rejected_before_transfer(self):
        from vl2_batch.cli import send_delivery
        path, _ = self.project("corrupt_archive")
        prepared, _ = self.prepare(path)
        receipt = json.loads((Path(prepared["delivery"])/"delivery.json").read_text())
        archive = Path(receipt["code_archive"])
        # Corruption is a fixture operation on a fresh temporary delivery only.
        with archive.open("ab") as stream:
            stream.write(b"changed after READY")
        with self.assertRaises((OSError, ValueError, RuntimeError)), patch("subprocess.run") as runner:
            send_delivery(prepared["delivery"], submit=True, runner=runner)
        runner.assert_not_called()

    def test_changed_config_cannot_send_an_old_frozen_study(self):
        from vl2_batch import cli
        from vl2_batch.common import atomic_json
        path, config = self.project("changed_config")
        self.prepare(path)
        config["study"]["gain_bounds"] = [0., 8.]
        atomic_json(path, config)
        with patch.object(cli, "send_delivery") as send, self.assertRaises(ValueError):
            cli.main(["send", "--config", str(path), "--submit"])
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
