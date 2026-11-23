"""Small atomic, recoverable local caches for expensive preparation stages.

Local joblib payloads are trusted intermediates only; cluster inputs remain
pickle-free. Invalid entries are quarantined, never silently deleted.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import uuid

SCHEMA = 'vl2-preparation-cache-v1'


def canonical(value):
    def encode(item):
        if isinstance(item, Path):
            return str(item.resolve())
        if hasattr(item, 'item'):
            return item.item()
        raise TypeError(f'Cache identity is not JSON serializable: {type(item).__name__}')
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      default=encode).encode('utf8')


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')
    temporary.replace(path)


def publish_directory(source, destination, *, timeout=2., retry_interval=.05):
    """Bound transient Windows scanner handles without redoing computation.

    Only PermissionError is retried. Existing destinations are never replaced;
    a persistent denial is reraised with the completed staging files intact.
    """
    source, destination = Path(source), Path(destination)
    deadline = time.monotonic()+float(timeout)
    while True:
        try:
            source.rename(destination)
            return
        except PermissionError:
            if destination.exists() or time.monotonic() >= deadline:
                raise
            time.sleep(min(float(retry_interval), max(0., deadline-time.monotonic())))


def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == 'nt':
        # os.kill(pid, 0) is not a safe Windows process-existence probe.
        import ctypes
        ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p
        ctypes.windll.kernel32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        ctypes.windll.kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        ctypes.windll.kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.windll.kernel32.GetLastError() == 5
        status = ctypes.c_ulong()
        try:
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(status)):
                return True
            return status.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class StageCache:
    def __init__(self, root, *, progress=None, lock_timeout=60.):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.progress = progress
        self.lock_timeout = float(lock_timeout)
        self.stats = {'hits': {}, 'misses': {}, 'quarantined': []}
        self._hash_memo = {}

    def _emit(self, text):
        if self.progress is not None:
            self.progress(text)

    def _entry(self, stage, key):
        if not stage.replace('_', '').isalnum() or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('Unsafe cache stage/key')
        return self.root/stage/key

    def _sha(self, path):
        stat = path.stat()
        identity = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        if identity not in self._hash_memo:
            self._hash_memo[identity] = file_hash(path)
        return self._hash_memo[identity]

    def inspect(self, stage, identity):
        key = fingerprint(identity)
        folder = self._entry(stage, key)
        marker = folder/'cache_entry.json'
        if not marker.is_file():
            return None
        try:
            entry = json.loads(marker.read_text(encoding='utf8'))
            if entry.get('schema') != SCHEMA or entry.get('key') != key or entry.get('identity') != json.loads(canonical(identity)):
                return None
            for relative, record in entry['files'].items():
                path = (folder/relative).resolve()
                if not path.is_relative_to(folder) or not path.is_file():
                    return None
                stat = path.stat()
                # Trusted local entries are content-hashed at publication.
                # Unchanged size AND nanosecond mtime let later invocations
                # avoid re-reading gigabytes just to resume preparation.
                # Any stat change requires a fresh content checksum; transfer
                # verification remains an explicit full-hash bundle command.
                if stat.st_size != record['bytes'] or (stat.st_mtime_ns != record.get('mtime_ns')
                                                       and self._sha(path) != record['sha256']):
                    return None
            return folder, entry
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @contextmanager
    def lock(self, stage, identity):
        key = fingerprint(identity)
        directory = self.root/'.locks'
        directory.mkdir(exist_ok=True)
        path = directory/(stage+'_'+key+'.json')
        started = time.monotonic()
        owner = {'host': socket.gethostname(), 'pid': os.getpid(), 'token': uuid.uuid4().hex,
                 'created': time.time()}
        while True:
            try:
                with path.open('x', encoding='utf8') as stream:
                    json.dump(owner, stream)
                break
            except FileExistsError:
                try:
                    existing = json.loads(path.read_text(encoding='utf8'))
                    if existing.get('host') == owner['host'] and not _pid_alive(int(existing.get('pid', -1))):
                        # This exact cache-owned lock is recoverable once its
                        # local owner has exited. Never remove a live lock.
                        path.unlink()
                        continue
                except (ValueError, OSError, TypeError):
                    # A concurrent writer may not have finished its tiny JSON.
                    pass
                if time.monotonic()-started >= self.lock_timeout:
                    raise TimeoutError(f'Preparation cache is locked: {path}; do not start duplicate preparation')
                time.sleep(.1)
        try:
            yield
        finally:
            try:
                current = json.loads(path.read_text(encoding='utf8'))
                if current.get('token') == owner['token']:
                    path.unlink()
            except (FileNotFoundError, ValueError):
                pass

    def get_or_create(self, stage, identity, build, *, kind='joblib', label=''):
        """Return (payload or directory, hit), committing only complete stages."""
        if kind not in {'joblib', 'directory'}:
            raise ValueError('Unknown preparation cache kind')
        key = fingerprint(identity)
        with self.lock(stage, identity):
            checked = self.inspect(stage, identity)
            if checked is not None:
                folder, entry = checked
                self.stats['hits'][stage] = self.stats['hits'].get(stage, 0)+1
                self._emit(f'CACHE HIT {stage}: {label or key[:12]}')
                if entry['kind'] == 'directory':
                    return folder, True
                try:
                    from cops_artifacts import load_joblib_portable
                except ImportError:
                    import joblib
                    return joblib.load(folder/'payload.joblib'), True
                return load_joblib_portable(folder/'payload.joblib'), True
            final = self._entry(stage, key)
            if final.exists():
                quarantine = self.root/'.quarantine'/f'{stage}_{key}_{time.time_ns()}'
                quarantine.parent.mkdir(exist_ok=True)
                if not final.resolve().is_relative_to(self.root):
                    raise ValueError('Cache target escaped root')
                final.rename(quarantine)
                self.stats['quarantined'].append(str(quarantine))
                self._emit('Preserved invalid cache in '+str(quarantine))
            self.stats['misses'][stage] = self.stats['misses'].get(stage, 0)+1
            self._emit(f'BUILD {stage}: {label or key[:12]}')
            work = self.root/'.staging'/f'{stage}_{key}_{uuid.uuid4().hex}'
            work.mkdir(parents=True)
            started = time.perf_counter()
            try:
                if kind == 'directory':
                    build(work)
                else:
                    import joblib
                    payload = build()
                    joblib.dump(payload, work/'payload.joblib', compress=0)
                files = {str(path.relative_to(work)).replace('\\', '/'):
                         {'bytes': path.stat().st_size, 'mtime_ns':path.stat().st_mtime_ns,
                          'sha256': self._sha(path)}
                         for path in sorted(work.rglob('*')) if path.is_file()}
                if not files:
                    raise ValueError('A completed preparation stage produced no files')
                atomic_json(work/'cache_entry.json', {'schema': SCHEMA, 'stage': stage, 'key': key,
                    'identity': json.loads(canonical(identity)), 'kind': kind, 'files': files,
                    'seconds': time.perf_counter()-started})
                final.parent.mkdir(exist_ok=True)
                publish_directory(work, final)
                self._emit(f'SAVED {stage}: {label or key[:12]} ({time.perf_counter()-started:.1f}s)')
                return (final if kind == 'directory' else payload), False
            except BaseException as error:
                # Preserve partial files for diagnosis, without publishing a
                # cache hit or deleting completed preceding stages.
                atomic_json(work/'failure.json', {'stage': stage, 'error': repr(error),
                    'seconds': time.perf_counter()-started})
                raise
