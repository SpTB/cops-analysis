"""Run local MATLAB exporters natively or through WSL's Windows interop.

Importing this module does not launch MATLAB, configure JAX, mount drives,
or change a user's MATLAB path. Existing export caches remain the callers'
responsibility. A missing cache can use Windows MATLAB from a WSL kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math
import numbers
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import shutil
import subprocess


def _is_windows():
    return os.name == "nt"


def _is_wsl():
    return not _is_windows() and (
        "microsoft" in platform.release().lower()
        or bool(os.environ.get("WSL_DISTRO_NAME"))
    )


def _windows_absolute(value):
    return bool(PureWindowsPath(os.fspath(value)).is_absolute())


def _wslpath(value, *, windows):
    """Translate a single path with WSL's own converter, never a shell."""
    raw = os.fspath(value)
    arguments = ["wslpath", "-w" if windows else "-u", "-a", raw]
    try:
        completed = subprocess.run(
            arguments, capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Could not translate path {raw!r} for Windows MATLAB using wslpath. "
            "Check WSL interoperability; no drive was mounted automatically."
        ) from error
    translated = (completed.stdout or "").strip()
    if completed.returncode != 0 or not translated:
        detail = "\n".join(part.strip() for part in (
            completed.stdout or "", completed.stderr or "",
        ) if part.strip())
        raise RuntimeError(
            f"wslpath could not translate {raw!r} for Windows MATLAB. "
            "Check the existing Windows/WSL mount and interoperability. "
            + detail[-5000:]
        )
    return translated


@dataclass(frozen=True)
class MatlabRuntime:
    executable: str
    windows_interop: bool
    backend: str

    def host_path(self, value):
        """Resolve a file using the Python host's accessible path spelling."""
        raw = os.fspath(value)
        if _is_wsl() and _windows_absolute(raw):
            raw = _wslpath(raw, windows=False)
        return Path(raw).expanduser().resolve()

    def path(self, value):
        """Return the absolute spelling this MATLAB process can access.

        Absolute Windows and UNC paths are preserved. WSL-native paths use
        wslpath rather than assuming all paths live under /mnt/c; Linux-only
        files may be accessible to Windows via the distribution's UNC share.
        """
        raw = os.fspath(value)
        if self.windows_interop:
            if _windows_absolute(raw):
                return raw
            # Callers normally supply resolved paths. Keeping an absolute
            # POSIX string intact also makes platform-independent tests sane.
            absolute = raw if raw.startswith("/") else str(Path(raw).expanduser().resolve())
            return _wslpath(absolute, windows=True)
        if _is_windows() and _windows_absolute(raw):
            return raw
        return str(Path(raw).expanduser().resolve())


def _windows_matlab_candidates():
    """Existing standard Windows installations, newest release first."""
    paths = []
    for folder in (
        Path("/mnt/c/Program Files/MATLAB"),
        Path("/mnt/c/Program Files (x86)/MATLAB"),
    ):
        if folder.is_dir():
            paths.extend(path for path in folder.glob("R*/bin/matlab.exe") if path.is_file())

    def key(path):
        match = re.fullmatch(r"R(\d{4})([ab])", path.parent.parent.name)
        return (int(match[1]), match[2], str(path)) if match else (0, "", str(path))

    return sorted(set(paths), key=key, reverse=True)


def _runtime(executable):
    interop = _is_wsl() and str(executable).lower().endswith(".exe")
    return MatlabRuntime(str(executable), interop,
                         "wsl-windows" if interop else "windows" if _is_windows() else "linux")


def _explicit_runtime(value):
    raw = os.fspath(value).strip()
    if not raw:
        raise ValueError("The MATLAB executable override must not be empty")
    command = shutil.which(raw)
    if command:
        return _runtime(command)
    host_path = _wslpath(raw, windows=False) if _is_wsl() and _windows_absolute(raw) else raw
    path = Path(host_path).expanduser()
    if path.is_file():
        if not _is_windows() and not _is_wsl() and _windows_absolute(raw):
            raise FileNotFoundError("A Windows MATLAB executable requires Windows or WSL interoperability")
        return _runtime(path.resolve())
    raise FileNotFoundError(
        f"Configured MATLAB executable is not available: {raw!r}. "
        "Correct matlab_executable/COPS_MATLAB_EXECUTABLE; a strict override "
        "does not silently fall back to another MATLAB installation."
    )


def resolve_matlab(executable=None):
    """Prefer native MATLAB, automatically discover Windows MATLAB in WSL.

    Explicit argument > COPS_MATLAB_EXECUTABLE > native PATH > WSL Windows
    PATH > standard Windows installation folders. An explicit override is
    strict and never changes installations silently after an error.
    """
    if executable is not None:
        return _explicit_runtime(executable)
    override = os.environ.get("COPS_MATLAB_EXECUTABLE", "").strip()
    if override:
        return _explicit_runtime(override)
    native = shutil.which("matlab")
    if native:
        return _runtime(native)
    if _is_wsl():
        windows = shutil.which("matlab.exe")
        if windows:
            return _runtime(windows)
        candidates = _windows_matlab_candidates()
        if candidates:
            return _runtime(candidates[0])
        raise FileNotFoundError(
            "MATLAB is required once to create this missing preprocessing cache. "
            "No native MATLAB or Windows matlab.exe was found from WSL. "
            "Set COPS_MATLAB_EXECUTABLE to the installed Windows matlab.exe "
            "(for example /mnt/c/Program Files/MATLAB/R2023a/bin/matlab.exe). "
            "Check Windows interoperability and the drive mount; nothing was installed or mounted."
        )
    raise FileNotFoundError(
        "MATLAB is required once to create this missing preprocessing cache. "
        "MATLAB was not found on PATH; set COPS_MATLAB_EXECUTABLE or "
        "matlab_executable to an existing local MATLAB executable."
    )


def _matlab_literal(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, numbers.Real) and math.isfinite(float(value)):
        return repr(int(value)) if isinstance(value, numbers.Integral) else repr(float(value))
    raise TypeError("MATLAB export options must be booleans, strings, or finite real numbers")


def build_export_command(runtime, function_name, source_path, output_path, options=None):
    """Compose a verified exporter call from paths and plain option values."""
    if not re.fullmatch(r"[A-Za-z]\w*", function_name):
        raise ValueError("function_name must be a MATLAB function identifier")
    from sessionio import matlab_exporter_preamble
    preamble = (matlab_exporter_preamble(function_name, path_transform=runtime.path)
                if runtime.windows_interop else matlab_exporter_preamble(function_name))
    source_spelling = runtime.path(source_path)
    output_spelling = runtime.path(output_path)
    if _windows_absolute(source_spelling):
        source_spelling = source_spelling.replace("\\", "/")
    if _windows_absolute(output_spelling):
        output_spelling = output_spelling.replace("\\", "/")
    source = _matlab_literal(source_spelling)
    destination = _matlab_literal(output_spelling)
    arguments = [source, destination]
    if options is not None:
        if not isinstance(options, Mapping):
            raise TypeError("MATLAB export options must be a mapping")
        items = []
        for name, value in options.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z]\w*", name):
                raise ValueError("MATLAB option keys must be field identifiers")
            items.extend((_matlab_literal(name), _matlab_literal(value)))
        arguments.append("struct(" + ",".join(items) + ")")
    return preamble + function_name + "(" + ",".join(arguments) + ");"


def _process_detail(completed):
    return "\n".join(part.strip() for part in (
        completed.stdout or "", completed.stderr or "",
    ) if part.strip())[-12000:]


def run_matlab_export(function_name, source_path, output_path, *, options=None,
                      timeout_seconds=1800, matlab_executable=None,
                      minimum_format_version=None):
    """Run one data export; never run fitting or fall back to another model.

    The returned process result retains stdout/stderr. Errors include the
    MathWorks/interoperability details instead of being mislabeled as a GPU
    or JAX problem. A failed export is not retried on another installation.
    """
    runtime = resolve_matlab(matlab_executable)
    source = runtime.host_path(source_path)
    output = runtime.host_path(output_path)
    if source == output:
        raise ValueError("A MATLAB export must not overwrite its raw source")
    if not source.is_file():
        raise FileNotFoundError(f"MATLAB export source is not accessible: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = build_export_command(runtime, function_name, source, output, options)
    print(f"MATLAB preprocessing [{runtime.backend}]: {function_name} -> {output}", flush=True)
    print(f"MATLAB executable: {runtime.executable}", flush=True)
    try:
        completed = subprocess.run(
            [runtime.executable, "-batch", command], capture_output=True,
            text=True, errors="replace", timeout=float(timeout_seconds), check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"MATLAB preprocessing timed out after {timeout_seconds}s "
            f"[{runtime.backend}]. No learning-model fit was started by this export. "
            "Check the MATLAB process and its startup/license state before retrying."
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"Could not launch MATLAB preprocessing [{runtime.backend}] at "
            f"{runtime.executable!r}. Check Windows/WSL interoperability and "
            "MATLAB availability. This is not a JAX/GPU fitting failure."
        ) from error
    if completed.returncode != 0 or not output.is_file():
        detail = _process_detail(completed)
        hint = (" MathWorks service/license startup failed (5001); open the same "
                "Windows MATLAB installation and check sign-in/network availability."
                if "5001" in detail else "")
        raise RuntimeError(
            f"MATLAB {function_name} preprocessing failed [{runtime.backend}], "
            f"exit code {completed.returncode}; output exists={output.is_file()}."
            + hint + ("\n" + detail if detail else "")
        )
    if minimum_format_version is not None:
        from scipy.io import loadmat
        raw = loadmat(output, simplify_cells=True, variable_names=["formatVersion"])
        actual = int(raw.get("formatVersion", 0))
        if actual < int(minimum_format_version):
            raise ValueError(
                f"MATLAB produced incompatible export {output}: formatVersion={actual}; "
                f"required >= {minimum_format_version}. Check the pinned exporter."
            )
    return completed
