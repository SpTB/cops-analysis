"""Portable loading of trusted, user-owned CoPs joblib artifacts.

Foreign concrete pathlib objects are retained as pure path metadata. Loading
does not mount drives, rewrite stored provenance, or patch pathlib globally.
As with joblib.load, pickle can execute code: never load untrusted artifacts.
"""
from __future__ import annotations

import inspect
import os
from pathlib import PurePosixPath, PureWindowsPath
import warnings


def _portable_path_class(module, name, host_os=None):
    host_os = os.name if host_os is None else host_os
    if module == "pathlib":
        if name == "WindowsPath" and host_os != "nt":
            return PureWindowsPath
        if name == "PosixPath" and host_os == "nt":
            return PurePosixPath
    return None


def load_joblib_portable(filename, mmap_mode=None, ensure_native_byte_order="auto"):
    """Load modern joblib files, preserving foreign-OS paths as metadata.

    Compressed/uncompressed files and numpy-array memory mapping use joblib's
    own readers. Only this unpickler's class resolution changes, so concurrent
    readers cannot observe a temporarily replaced pathlib class. To OPEN a
    stored Windows path under WSL, convert it with the host-path resolver; a
    pure path deliberately does not pretend the Windows drive is mounted.
    """
    from joblib.numpy_pickle import NumpyUnpickler, _validate_fileobject_and_memmap

    if ensure_native_byte_order == "auto":
        ensure_native_byte_order = mmap_mode is None
    if ensure_native_byte_order and mmap_mode is not None:
        raise ValueError("Native byte ordering requires mmap_mode=None")

    class PortableUnpickler(NumpyUnpickler):
        def find_class(self, module, name):
            replacement = _portable_path_class(module, name)
            return replacement if replacement is not None else super().find_class(module, name)

    def read(stream, source_name, validated_mmap):
        if isinstance(stream, str):
            raise ValueError("This pre-0.10 joblib artifact must be re-saved with a modern joblib before portable loading")
        options = {"mmap_mode": validated_mmap}
        # joblib <1.5 has no explicit byte-order argument; retain its default.
        if "ensure_native_byte_order" in inspect.signature(NumpyUnpickler).parameters:
            options["ensure_native_byte_order"] = ensure_native_byte_order
        unpickler = PortableUnpickler(source_name, stream, **options)
        result = unpickler.load()
        if unpickler.compat_mode:
            warnings.warn("Re-save this legacy joblib artifact with the current joblib", DeprecationWarning, stacklevel=3)
        return result

    if hasattr(filename, "read"):
        source_name = str(getattr(filename, "name", ""))
        with _validate_fileobject_and_memmap(filename, source_name, mmap_mode) as (stream, mode):
            return read(stream, source_name, mode)
    source_name = os.fspath(filename)
    with open(source_name, "rb") as stream:
        with _validate_fileobject_and_memmap(stream, source_name, mmap_mode) as (validated, mode):
            return read(validated, source_name, mode)
