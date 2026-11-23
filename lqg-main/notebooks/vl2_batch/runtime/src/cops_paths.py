"""Shared raw-data location for CoPs notebooks on Windows and WSL.

V: exposes the read_only share, so its root contains an extra lsr-nienborg
directory. Outputs/caches keep their separately configured writable roots.
Set COPS_DATA_ROOT to override the default without editing every notebook.
"""
from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath


DEFAULT_DATA_ROOT_WINDOWS = r"V:\lsr-nienborg\data\CoPs"


def host_path(value, *, host_os=None):
    """Translate an absolute Windows drive path, without pretending to mount it."""
    raw = os.fspath(value)
    host_os = os.name if host_os is None else host_os
    windows = PureWindowsPath(raw)
    if host_os != "nt" and len(windows.drive) == 2 and windows.drive[1] == ":" and windows.root:
        return Path("/mnt")/windows.drive[0].lower()/Path(*windows.parts[1:])
    return Path(raw).expanduser()


def data_root(path=None):
    """Explicit path > COPS_DATA_ROOT > V:\\lsr-nienborg\\data\\CoPs.

    Only a path is returned. No network connections, mounts, exports or data
    writes are performed here. Native Linux paths and local copies work too.
    """
    if path is None:
        path = os.environ.get("COPS_DATA_ROOT", "").strip() or DEFAULT_DATA_ROOT_WINDOWS
    return host_path(path)
