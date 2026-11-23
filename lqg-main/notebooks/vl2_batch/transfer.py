"""OpenSSH archive transfer without changing an immutable delivery.

OpenSSH ``reput`` requires an existing, smaller destination. A metadata-only
SSH preflight creates missing files without clobbering partial uploads and
verifies complete files before omitting them from the temporary SFTP batch.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tempfile

from .common import progress as default_progress

STATE_PREFIX = 'VL2_ARCHIVE_STATE_V1\t'


def _sftp_quote(path):
    """Quote for SFTP's parser, not for a local or remote shell."""
    value = str(path)
    if any(char in value for char in '\r\n\x00'):
        raise ValueError('Archive paths must not contain newlines or NUL')
    # Quoting also makes OpenSSH escape literal glob characters in local paths.
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


def _archive_targets(receipt):
    login = receipt['login']
    if not isinstance(login, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', login):
        raise ValueError('SSH/SFTP login must be user@hostname without shell options')
    remote = receipt.get('identity', {}).get('remote', {})
    root = remote.get('root') or '/data/' + login.split('@')[0] + '/vl2_batches'
    if (not isinstance(root, str) or not root.startswith('/') or root == '/'
            or '..' in root.split('/') or any(char in root for char in '\r\n\x00"\\')):
        raise ValueError('Remote root must be an absolute, non-root path without traversal')
    root = root.rstrip('/')
    upload = root + '/uploads'
    delivery_id = receipt['delivery_id']
    if not isinstance(delivery_id, str) or not re.fullmatch(r'[0-9a-f]{20}', delivery_id):
        raise ValueError('Invalid content-addressed delivery ID')
    code = Path(receipt['code_archive'])
    if code.name != 'vl2_code_' + delivery_id + '.tar.gz':
        raise ValueError('Code archive name does not match the frozen delivery ID')
    targets = [dict(local=code, remote=upload + '/' + code.name,
                    bytes=receipt['code_archive_bytes'], sha256=receipt['code_archive_sha256'])]
    cached = receipt.get('input_archive')
    if cached:
        archive = Path(cached['path'])
        bundle_id = receipt.get('bundle_id') or receipt.get('identity', {}).get('bundle_id', '')
        manifest_hash = receipt.get('identity', {}).get('input_manifest_sha256', '')
        if not re.fullmatch(r'[0-9a-f]{20,64}', bundle_id) or not re.fullmatch(r'[0-9a-f]{64}', manifest_hash):
            raise ValueError('Invalid frozen input identity')
        expected_name = 'vl2_inputs_' + bundle_id[:20] + '_' + manifest_hash[:12] + '.tar.gz'
        if archive.name != expected_name:
            raise ValueError('Input archive name does not match the frozen input identity')
        targets.append(dict(local=archive, remote=upload + '/' + archive.name,
                            bytes=cached['bytes'], sha256=cached['sha256']))
    for target in targets:
        if (not isinstance(target['bytes'], int) or isinstance(target['bytes'], bool)
                or target['bytes'] <= 0):
            raise ValueError('Archive byte counts must be positive integers')
        if not isinstance(target['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', target['sha256']):
            raise ValueError('Archive SHA-256 must be a lowercase hexadecimal digest')
        if not target['local'].is_file() or target['local'].stat().st_size != target['bytes']:
            raise ValueError('Local archive is missing or changed; rerun prepare before transferring')
        target['local'] = target['local'].resolve()
        _sftp_quote(target['local'].as_posix())
        _sftp_quote(target['remote'])
    return root, targets


def _preflight_command(root, targets):
    """Return a POSIX-shell command; every data value is shell-quoted."""
    script = r'''set -eu
umask 077
fail() { printf '%s\n' "VL2 upload preflight: $*" >&2; exit 1; }
check_archive() {
    index=$1
    target=$2
    expected=$3
    digest=$4
    [ ! -L "$target" ] || fail "Refusing symlink: $target"
    if [ ! -e "$target" ]; then
        # Noclobber uses exclusive creation: never truncate a racing upload.
        (set -C; : > "$target") || {
            [ ! -L "$target" ] && [ -f "$target" ] || fail "Cannot create: $target"
        }
    fi
    [ ! -L "$target" ] && [ -f "$target" ] || fail "Not a regular file: $target"
    size=$(stat -c %s -- "$target") || fail "Cannot stat: $target"
    case "$size" in ''|*[!0-9]*) fail "Invalid file size: $target" ;; esac
    [ "$size" -le "$expected" ] || fail "Remote archive is larger than expected: $target"
    if [ "$size" -eq "$expected" ]; then
        actual=$(sha256sum -- "$target") || fail "Cannot hash: $target"
        actual=${actual%% *}
        [ "$actual" = "$digest" ] || fail "Complete archive SHA-256 mismatch: $target"
    fi
    printf 'VL2_ARCHIVE_STATE_V1\t%s\t%s\n' "$index" "$size"
}
'''
    script += 'root=' + shlex.quote(root) + '\n'
    script += 'upload=' + shlex.quote(root + '/uploads') + '\n'
    script += '[ ! -L "$root" ] && [ ! -L "$upload" ] || fail "Refusing symlink upload directory"\n'
    script += 'mkdir -p -- "$upload"\n'
    script += '[ -d "$upload" ] && [ ! -L "$upload" ] || fail "Not an upload directory"\n'
    for index, target in enumerate(targets):
        values = [index, target['remote'], target['bytes'], target['sha256']]
        script += 'check_archive ' + ' '.join(shlex.quote(str(value)) for value in values) + '\n'
    # Explicit sh works even when the account's configured login shell is not sh.
    return 'sh -c ' + shlex.quote(script)


def _remote_sizes(stdout, targets):
    if not isinstance(stdout, str):
        raise RuntimeError('SSH upload preflight did not return archive states')
    sizes = {}
    for line in stdout.splitlines():
        if not line.startswith(STATE_PREFIX):
            continue  # Site banners may appear before or after our records.
        record = line[len(STATE_PREFIX):].split('\t')
        if len(record) != 2 or not all(re.fullmatch(r'[0-9]+', value) for value in record):
            raise RuntimeError('Malformed SSH upload preflight state')
        index, size = map(int, record)
        if index >= len(targets) or index in sizes or size > targets[index]['bytes']:
            raise RuntimeError('Unexpected SSH upload preflight state')
        sizes[index] = size
    if len(sizes) != len(targets):
        raise RuntimeError('Incomplete SSH upload preflight states; no archives transferred')
    return [sizes[index] for index in range(len(targets))]


def upload_archives(receipt, *, runner=None, progress=default_progress):
    """Upload missing/partial archives and hash-verify existing complete ones.

    The frozen human-facing upload.sftp is deliberately not executed or edited:
    all effective commands are reconstructed from the validated receipt.
    """
    runner = runner or subprocess.run
    root, targets = _archive_targets(receipt)
    progress('UPLOAD CHECK: connecting to the transfer host; checking archive sizes and complete-file SHA-256.')
    result = runner(['ssh', '-oBatchMode=no', receipt['login'], _preflight_command(root, targets)],
                    check=True, stdout=subprocess.PIPE, text=True)
    sizes = _remote_sizes(result.stdout, targets)
    pending = []
    states = []
    for target, size in zip(targets, sizes):
        state = 'complete' if size == target['bytes'] else ('new' if size == 0 else 'partial')
        states.append(dict(remote=target['remote'], state=state, remote_bytes=size, bytes=target['bytes']))
        progress('UPLOAD ' + state.upper() + ': ' + PurePosixPath(target['remote']).name)
        if state != 'complete':
            pending.append('reput ' + _sftp_quote(target['local'].as_posix()) + ' ' + _sftp_quote(target['remote']))
    if pending:
        # Keep temporary state beside this user's delivery, avoiding Windows
        # system-temp ACL surprises; never rewrite any frozen delivery artifact.
        with tempfile.TemporaryDirectory(prefix='.vl2-upload-', dir=Path(receipt['delivery'])) as folder:
            batch = Path(folder) / 'upload.sftp'
            batch.write_text('\n'.join(pending) + '\n', encoding='utf8')
            runner(['sftp', '-oBatchMode=no', '-b', str(batch), receipt['login']], check=True)
    return dict(archives=states, transferred=len(pending), skipped=len(targets) - len(pending))
