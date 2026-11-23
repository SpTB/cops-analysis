"""OS-independent trusted-joblib loading, including concrete foreign paths."""
import io
import pathlib
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pytest

import cops_artifacts as artifacts


class SerializedConcretePath:
    def __init__(self, name, parts):
        self.name, self.parts = name, parts

    def __reduce__(self):
        # Write the foreign constructor without instantiating it on this OS.
        return getattr(pathlib, self.name), self.parts


@pytest.mark.parametrize("compress", [0, 3])
def test_foreign_paths_compression_numpy_and_no_global_patch(tmp_path, compress):
    foreign = "PosixPath" if artifacts.os.name == "nt" else "WindowsPath"
    parts = ("/tmp", "model.joblib") if foreign == "PosixPath" else ("C:\\analysis", "model.joblib")
    path = tmp_path/"model.joblib"
    source = {"path": SerializedConcretePath(foreign, parts), "values": np.arange(48).reshape(8, 6)}
    joblib.dump(source, path, compress=compress)
    windows_before, posix_before = pathlib.WindowsPath, pathlib.PosixPath
    loaded = artifacts.load_joblib_portable(path)
    expected_class = pathlib.PurePosixPath if foreign == "PosixPath" else pathlib.PureWindowsPath
    assert type(loaded["path"]) is expected_class
    assert loaded["path"] == expected_class(*parts)
    np.testing.assert_array_equal(loaded["values"], source["values"])
    assert pathlib.WindowsPath is windows_before and pathlib.PosixPath is posix_before
    with ThreadPoolExecutor(max_workers=4) as workers:
        copies = list(workers.map(lambda _: artifacts.load_joblib_portable(path), range(12)))
    assert all(type(item["path"]) is expected_class for item in copies)
    assert pathlib.WindowsPath is windows_before and pathlib.PosixPath is posix_before


def test_windows_saved_path_under_posix_resolution_without_os_patch(tmp_path, monkeypatch):
    path = tmp_path/"windows.joblib"
    joblib.dump({"path": SerializedConcretePath("WindowsPath", ("Y:\\data\\CoPs", "lychee"))}, path, compress=3)
    resolve = artifacts._portable_path_class
    monkeypatch.setattr(artifacts, "_portable_path_class", lambda module, name: resolve(module, name, host_os="posix"))
    loaded = artifacts.load_joblib_portable(path)
    assert type(loaded["path"]) is pathlib.PureWindowsPath
    assert str(loaded["path"]) == r"Y:\data\CoPs\lychee"


def test_native_paths_file_object_and_memmap(tmp_path):
    path = tmp_path/"native.joblib"
    array = np.arange(64, dtype=float)
    joblib.dump({"path": tmp_path, "array": array}, path)
    loaded = artifacts.load_joblib_portable(path, mmap_mode="r")
    assert loaded["path"] == tmp_path
    assert isinstance(loaded["array"], np.memmap)
    np.testing.assert_array_equal(loaded["array"], array)
    buffer = io.BytesIO()
    joblib.dump({"array": array}, buffer, compress=3)
    buffer.seek(0)
    np.testing.assert_array_equal(artifacts.load_joblib_portable(buffer)["array"], array)


def test_memmap_rejects_forced_native_byte_order(tmp_path):
    with pytest.raises(ValueError, match="mmap_mode"):
        artifacts.load_joblib_portable(tmp_path/"unused.joblib", mmap_mode="r", ensure_native_byte_order=True)
