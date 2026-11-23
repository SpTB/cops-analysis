"""Small dependency-free workflow utilities."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name+f'.{os.getpid()}.pending')
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str)+'\n', encoding='utf8')
    pending.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str,
                                    allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def publish_directory(source, destination):
    """Atomic rename; tolerate short Windows indexer/virus-scanner locks only."""
    source,destination=Path(source),Path(destination)
    for attempt in range(21):
        try:
            return source.rename(destination)
        except PermissionError:
            if os.name!='nt' or attempt==20:
                raise
            time.sleep(.1)


def progress(message):
    print(message, file=sys.stderr, flush=True)


def runtime_module(name):
    """Standalone runtime modules keep their historical import names."""
    import importlib
    root = Path(__file__).resolve().parent/'runtime'
    path = str(root)
    if path not in sys.path:
        sys.path.insert(0, path)
    module = importlib.import_module(name)
    if Path(module.__file__).resolve().parent != root.resolve():
        raise RuntimeError(f'{name} was imported from another frozen batch; use a fresh Python process')
    return module
