#!/bin/bash
# Login-node setup imports only the Python standard library; no numerical work.
set -euo pipefail
umask 077
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ENV_DIR=${COPS_ENV_DIR:-"/data/$USER/envs/cops-recovery"}
PYTHON_MODULE=${COPS_PYTHON_MODULE:-python/3.12}
if [[ "$PYTHON_MODULE" != none ]] && type module >/dev/null 2>&1; then
    module load "$PYTHON_MODULE" || echo "Module load failed; trying the configured Python environment." >&2
fi
PYTHON="$ENV_DIR/bin/python"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON. Set COPS_ENV_DIR to your existing environment directory." >&2; exit 2; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
echo "Launching reusable VL2 batch from $PACKAGE_DIR" >&2
exec "$PYTHON" -u -B "$PACKAGE_DIR/vl2_launch.py" "$@"
