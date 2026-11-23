"""Small, explicit Windows/WSL runtime setup for empirical VL2 notebooks.

Importing this module never imports JAX, mounts a drive, or launches MATLAB.
Call configure_jax before importing the analysis/loaders in a fresh kernel.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import platform
import re
import sys
import warnings


def is_wsl():
    return os.name != "nt" and ("microsoft" in platform.release().lower()
        or bool(os.environ.get("WSL_DISTRO_NAME")))


def _host_path(value):
    raw = os.fspath(value)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", raw):
        raw = f"/mnt/{raw[0].lower()}/"+raw[3:].replace("\\", "/")
    return Path(raw).expanduser()


def validate_data_root(data_root, animal=None):
    """Fail before exception aggregation when raw storage is not accessible.

    Only the root is required here: a missing animal/date may legitimately be
    skipped by the flexible loader. A drive-letter translation is not a mount.
    This function deliberately does not create directories or mount anything.
    """
    path = _host_path(data_root)
    try:
        if path.is_dir():
            return path
    except PermissionError as error:
        raise PermissionError(f"Cannot access DATA_ROOT {path}; check filesystem/share permissions.") from error
    text = (f"DATA_ROOT is not accessible: {path}. This is a storage/path error, "
            "not a GPU/JAX or model-fitting error. ")
    display_path = str(path).replace("\\", "/")
    match = re.match(r"^/mnt/([a-z])(?:/|$)", display_path)
    if match:
        drive = match[1]
        text += (f"The Windows drive {drive.upper()}: is translated to /mnt/{drive}, "
                 "but Windows network/mapped drives are not necessarily mounted in WSL. "
                 "In an Ubuntu terminal, mount the drive/share, for example:\n"
                 f"  sudo mkdir -p /mnt/{drive}\n"
                 f"  sudo mount -t drvfs '{drive.upper()}:' /mnt/{drive} -o ro\n"
                 f"  ls '{display_path}'\n"
                 "If the drive letter is unavailable in WSL, use its actual \\\\server\\share "
                 "as the drvfs source instead. Mounting may require your Windows network/VPN access. ")
    text += ("Alternatively set DATA_ROOT (or COPS_DATA_ROOT before starting the notebook) "
             "to an existing Linux-visible copy/mount. No drive was mounted automatically.")
    raise FileNotFoundError(text)


def configure_jax(device="auto", *, preallocate=False, memory_fraction=.70,
                  cache_dir=None, enable_x64=True):
    """Prefer one GPU, fall back to CPU at setup only, and show actual placement.

    'gpu' is strict, 'cpu' is explicit, 'auto' prefers GPU and otherwise uses
    JAX CPU. No fallback/retry is attempted after a fit has started. Mixed
    learner dynamics still need enable_x64=True for float64 NLL accumulation.
    Memory environment settings cannot reclaim an already initialized pool;
    restart an existing kernel when changing those settings.
    """
    requested = str(device).strip().lower()
    if requested not in {"auto", "gpu", "cpu"}:
        raise ValueError("device must be auto, gpu or cpu")
    fraction = float(memory_fraction)
    if not 0 < fraction <= 1:
        raise ValueError("memory_fraction must be in (0, 1]")
    previously_imported = "jax" in sys.modules
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true" if preallocate else "false"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(fraction)
    try:
        jax = importlib.import_module("jax")
    except ImportError as error:
        raise ImportError("JAX is not installed in this notebook kernel. Select the existing "
                          "'Python (vsg-lqg GPU/WSL)' kernel, or install CPU JAX in this environment.") from error
    jax.config.update("jax_enable_x64", bool(enable_x64))
    gpu_error = None
    devices = []
    if requested != "cpu":
        try:
            devices = list(jax.devices("gpu"))
        except RuntimeError as error:
            gpu_error = str(error)
        if requested == "gpu" and not devices:
            raise RuntimeError("GPU JAX was requested but no usable GPU backend is available. "
                "Use the GPU/WSL kernel; check nvidia-smi and any JAX_PLATFORMS=cpu override. "
                f"Backend detail: {gpu_error or 'no devices'}")
    if not devices:
        devices = list(jax.devices("cpu"))
    if not devices:
        raise RuntimeError("No JAX devices are available in this kernel")
    chosen = devices[0]
    jax.config.update("jax_default_device", chosen)
    # Smoke actual placement, not just device enumeration; no benchmark/fit.
    import numpy as np
    probe = jax.device_put(np.asarray([1.], dtype=np.float64 if enable_x64 else np.float32), chosen)
    probe.block_until_ready()
    if cache_dir is None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home()/".cache")))
        cache_dir = cache_root/"cops"/"fitVL2"/"jax"
    cache_dir = _host_path(cache_dir)
    cache_error = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    except OSError as error:
        cache_error = str(error)
        warnings.warn(f"JAX disk cache unavailable ({cache_dir}); fitting can still run: {error}", RuntimeWarning)
    result = dict(requested_device=requested, platform=chosen.platform,
        device=str(chosen), devices=[str(d) for d in devices],
        jax_version=jax.__version__, python_executable=sys.executable,
        wsl=is_wsl(), x64_enabled=bool(enable_x64), preallocate=bool(preallocate),
        memory_fraction=fraction, compilation_cache=str(cache_dir),
        cache_error=cache_error, fallback_reason=gpu_error if chosen.platform == "cpu" else None,
        jax_previously_imported=previously_imported,
        environment_platforms=os.environ.get("JAX_PLATFORMS"))
    if previously_imported:
        result["memory_note"] = "If JAX already initialized this kernel, restart it for new GPU memory settings to take effect."
    return result
