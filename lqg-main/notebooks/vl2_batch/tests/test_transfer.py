"""First upload, partial resume and complete-file skip without real SSH."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

NOTEBOOKS = Path(__file__).resolve().parents[2]
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))

from vl2_batch import transfer


class ArchiveTransfer(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.delivery_id = 'a' * 20
        code = self.root / ('vl2_code_' + self.delivery_id + '.tar.gz')
        code.write_bytes(b'frozen code archive')
        bundle_id, manifest_hash = 'b' * 64, 'c' * 64
        inputs = self.root / ('vl2_inputs_' + bundle_id[:20] + '_' + manifest_hash[:12] + '.tar.gz')
        inputs.write_bytes(b'frozen input archive' * 3)
        self.receipt = dict(delivery=str(self.root), delivery_id=self.delivery_id,
                            login='tester@helix.nih.gov', ssh_login='tester@biowulf.nih.gov',
                            identity=dict(remote={}, bundle_id=bundle_id, input_manifest_sha256=manifest_hash),
                            bundle_id=bundle_id, code_archive=str(code), code_archive_bytes=code.stat().st_size,
                            code_archive_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
                            input_archive=dict(path=str(inputs), bytes=inputs.stat().st_size,
                                               sha256=hashlib.sha256(inputs.read_bytes()).hexdigest()))
        self.frozen = self.root / 'upload.sftp'
        self.frozen.write_text('!do not execute untrusted frozen batch\n', encoding='utf8')
        self.receipt['sftp_batch'] = str(self.frozen)
        self.commands = []
        self.batches = []

    def tearDown(self):
        self.temporary.cleanup()

    def runner(self, sizes):
        def run(command, **options):
            self.commands.append((command, options))
            if command[0] == 'ssh':
                records = '\n'.join(transfer.STATE_PREFIX + str(index) + '\t' + str(size)
                                    for index, size in enumerate(sizes))
                return SimpleNamespace(stdout='Transfer host banner\n' + records + '\nWelcome\n')
            batch = Path(command[command.index('-b') + 1])
            self.assertEqual(batch.parent.parent, self.root)
            self.batches.append(batch.read_text(encoding='utf8'))
            return SimpleNamespace(returncode=0)
        return run

    def upload(self, sizes):
        return transfer.upload_archives(self.receipt, runner=self.runner(sizes), progress=lambda *_: None)

    def test_first_upload_creates_missing_targets_before_reput(self):
        frozen_before = self.frozen.read_bytes()
        result = self.upload([0, 0])
        self.assertEqual(result['transferred'], 2)
        self.assertEqual([state['state'] for state in result['archives']], ['new', 'new'])
        self.assertEqual([command[0][0] for command in self.commands], ['ssh', 'sftp'])
        self.assertEqual(self.commands[0][0][2], 'tester@helix.nih.gov')
        script = shlex.split(self.commands[0][0][-1])[2]
        self.assertIn('(set -C; : > "$target")', script)
        self.assertIn('[ ! -L "$target" ]', script)
        self.assertEqual(len(self.batches[0].splitlines()), 2)
        self.assertTrue(all(line.startswith('reput ') for line in self.batches[0].splitlines()))
        self.assertEqual(self.frozen.read_bytes(), frozen_before)
        self.assertFalse(list(self.root.glob('.vl2-upload-*')))

    def test_partial_resumes_but_complete_archive_is_not_reputed(self):
        result = self.upload([5, self.receipt['input_archive']['bytes']])
        self.assertEqual(result['transferred'], 1)
        self.assertEqual(result['skipped'], 1)
        self.assertEqual([state['state'] for state in result['archives']], ['partial', 'complete'])
        self.assertIn(Path(self.receipt['code_archive']).name, self.batches[0])
        self.assertNotIn(Path(self.receipt['input_archive']['path']).name, self.batches[0])
        script = shlex.split(self.commands[0][0][-1])[2]
        self.assertIn('sha256sum -- "$target"', script)
        self.assertIn(self.receipt['input_archive']['sha256'], script)
        self.assertIn('Complete archive SHA-256 mismatch', script)

    def test_all_complete_skips_sftp(self):
        result = self.upload([self.receipt['code_archive_bytes'], self.receipt['input_archive']['bytes']])
        self.assertEqual(result['transferred'], 0)
        self.assertEqual(len(self.commands), 1)
        self.assertFalse(self.batches)

    def test_unsafe_remote_state_never_starts_sftp(self):
        for stdout in ('', transfer.STATE_PREFIX + '0\t1\n',
                       transfer.STATE_PREFIX + '0\t999999\n' + transfer.STATE_PREFIX + '1\t0\n',
                       transfer.STATE_PREFIX + '0\t0\n' + transfer.STATE_PREFIX + '0\t0\n',
                       transfer.STATE_PREFIX + '0\tinvalid\n'):
            calls = []
            def runner(command, **options):
                calls.append(command)
                return SimpleNamespace(stdout=stdout)
            with self.subTest(stdout=stdout), self.assertRaises(RuntimeError):
                transfer.upload_archives(self.receipt, runner=runner, progress=lambda *_: None)
            self.assertEqual(len(calls), 1)

    def test_preflight_failure_never_starts_sftp(self):
        calls = []
        def runner(command, **options):
            calls.append(command)
            raise subprocess.CalledProcessError(1, command)
        with self.assertRaises(subprocess.CalledProcessError):
            transfer.upload_archives(self.receipt, runner=runner, progress=lambda *_: None)
        self.assertEqual(len(calls), 1)

    def test_shell_metacharacters_are_quoted_and_batch_never_executes_shell(self):
        root = "/data/tester's project/$(touch BAD); echo nope"
        self.receipt['identity']['remote']['root'] = root
        self.upload([0, 0])
        script = shlex.split(self.commands[0][0][-1])[2]
        self.assertIn('root=' + shlex.quote(root), script)
        self.assertIn(shlex.quote(root + '/uploads/' + Path(self.receipt['code_archive']).name), script)
        self.assertEqual(len(self.batches[0].splitlines()), 2)
        self.assertNotIn('!do not execute', self.batches[0])

    def test_invalid_identity_or_path_rejected_before_ssh(self):
        for field, value in (('login', '-oProxyCommand=bad@host'), ('delivery_id', '../bad')):
            original = self.receipt[field]
            self.receipt[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.upload([0, 0])
            self.receipt[field] = original
        self.receipt['identity']['remote']['root'] = '/data/tester/../somewhere'
        with self.assertRaises(ValueError):
            self.upload([0, 0])
        self.assertFalse(self.commands)

    def test_sftp_quotes_and_rejects_injected_commands(self):
        self.assertEqual(transfer._sftp_quote('space [literal] "quoted"'), '"space [literal] \\"quoted\\""')
        for value in ('archive\n!command', 'archive\rcommand', 'archive\x00command'):
            with self.assertRaises(ValueError):
                transfer._sftp_quote(value)


@unittest.skipUnless(sys.platform != 'win32' and shutil.which('sh'), 'POSIX shell unavailable on this host')
class PreflightShell(unittest.TestCase):
    """Execute only the generated metadata script against disposable local files."""
    setUp = ArchiveTransfer.setUp
    tearDown = ArchiveTransfer.tearDown

    def preflight(self):
        root, targets = transfer._archive_targets(self.receipt)
        result = subprocess.run(shlex.split(transfer._preflight_command(root, targets)),
                                text=True, capture_output=True)
        return result, targets

    def test_local_shell_first_partial_complete_and_corrupt(self):
        self.receipt['identity']['remote']['root'] = (self.root / "remote's $(literal)").as_posix()
        result, targets = self.preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(transfer._remote_sizes(result.stdout, targets), [0, 0])
        Path(targets[0]['remote']).write_bytes(targets[0]['local'].read_bytes()[:5])
        result, targets = self.preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(transfer._remote_sizes(result.stdout, targets), [5, 0])
        self.assertEqual(Path(targets[0]['remote']).read_bytes(), targets[0]['local'].read_bytes()[:5])
        for target in targets:
            Path(target['remote']).write_bytes(target['local'].read_bytes())
        result, targets = self.preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(transfer._remote_sizes(result.stdout, targets), [target['bytes'] for target in targets])
        Path(targets[0]['remote']).write_bytes(b'x' * targets[0]['bytes'])
        result, _ = self.preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('SHA-256 mismatch', result.stderr)

    def test_local_shell_rejects_oversize_directory_and_symlink(self):
        self.receipt['identity']['remote']['root'] = (self.root / 'remote').as_posix()
        result, targets = self.preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        target = Path(targets[0]['remote'])
        target.write_bytes(b'x' * (targets[0]['bytes'] + 1))
        result, _ = self.preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('larger than expected', result.stderr)
        target.unlink()
        target.mkdir()
        result, _ = self.preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Not a regular file', result.stderr)
        target.rmdir()
        sentinel = self.root / 'unrelated'
        sentinel.write_bytes(b'keep unrelated data')
        target.symlink_to(sentinel)
        result, _ = self.preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('symlink', result.stderr)
        self.assertEqual(sentinel.read_bytes(), b'keep unrelated data')


if __name__ == '__main__':
    unittest.main()
