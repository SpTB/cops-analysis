#!/usr/bin/env bash
set -euo pipefail

# Run this inside Ubuntu/WSL after its first-launch user setup. The virtual
# environment is intentionally separate from the Windows vsg-lqg environment.
repo_dir="${1:-$(pwd)}"
venv_dir="${2:-${repo_dir}/.venv-jax-gpu}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is unavailable; install it in Ubuntu first." >&2
  exit 1
fi

if ! python3 -m venv --help >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3-venv
fi

python3 -m venv "${venv_dir}"
"${venv_dir}/bin/python" -m pip install --upgrade pip setuptools wheel
"${venv_dir}/bin/python" -m pip install \
  "jax[cuda13]" numpy pandas scipy matplotlib joblib numba \
  scikit-learn h5py ipykernel jupyterlab

"${venv_dir}/bin/python" -m ipykernel install --user \
  --name vsg-lqg-gpu --display-name "Python (vsg-lqg GPU/WSL)"

# Avoid claiming nearly all display-GPU memory at process startup. This is
# friendlier to WSL/Windows desktop workloads and still lets JAX grow its pool
# as the recovery requires it. Users can override this before launching Python.
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
"${venv_dir}/bin/python" - <<'PY'
import jax
import jax.numpy as jnp

devices = jax.devices()
print("JAX version:", jax.__version__)
print("Default backend:", jax.default_backend())
print("Devices:", devices)
if jax.default_backend() != "gpu":
    raise SystemExit("CUDA JAX installed, but no GPU backend was detected")

x = jnp.ones((1024, 1024), dtype=jnp.float32)
y = (x @ x).block_until_ready()
print("GPU smoke-test sum:", float(y.sum()))
PY

cat <<EOF

GPU environment is ready:
  ${venv_dir}

For this recovery workload, begin with one Python process and let JAX own the
GPU. In notebook 0.2.7, use:
  N_JOBS = 1
  OPTIMIZER_BACKEND = 'jax'
  JAX_PRECISION = 'mixed'
EOF
