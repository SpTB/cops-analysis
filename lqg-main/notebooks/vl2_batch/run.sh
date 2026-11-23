#!/bin/bash
# Local Windows/WSL preparation, not a Slurm script.
set -euo pipefail
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
NOTEBOOK_DIR=$(dirname -- "$PACKAGE_DIR")
LOCAL_PYTHON=${COPS_LOCAL_PYTHON:-"${NOTEBOOK_DIR}/../.venv-jax-gpu/bin/python"}
if [[ ! -x "$LOCAL_PYTHON" ]]; then
    echo "Set COPS_LOCAL_PYTHON to your analysis environment's Python executable." >&2
    exit 1
fi
cd -- "$NOTEBOOK_DIR"
exec "$LOCAL_PYTHON" -B -m vl2_batch "$@"
