#!/bin/bash
# All requested resources are supplied explicitly by vl2_cluster.py.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=USR1@120
set -euo pipefail
umask 077
RUN_ROOT=$(cd -- "${1:?Run directory required}" && pwd -P)
TASK_SELECTOR=${2:?Task ID or array mapping required}
PACKAGE_DIR=$(cd -- "${3:?Package directory required}" && pwd -P)
ENV_DIR=${COPS_ENV_DIR:-"/data/$USER/envs/cops-recovery"}
PYTHON_MODULE=${COPS_PYTHON_MODULE:-python/3.12}
if [[ "$PYTHON_MODULE" != none ]]; then module load "$PYTHON_MODULE"; fi
PYTHON="$ENV_DIR/bin/python"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
if [[ "$TASK_SELECTOR" == @* ]]; then
    read -r TASK_ID DEVICE < <("$PYTHON" -B "$PACKAGE_DIR/vl2_array_worker.py" \
        --run "$RUN_ROOT" --map "${TASK_SELECTOR#@}" --index "${SLURM_ARRAY_TASK_ID:?}")
else
    TASK_ID="$TASK_SELECTOR"
    DEVICE=$("$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); t=next(t for t in d["tasks"] if t["id"]==sys.argv[3]); p=dict(r[t["role"]]); p.update(r.get("fit_by_model",{}).get(t.get("model"),{}) if t["role"]=="fit" else {}); print("gpu" if p.get("gpus",0) else "cpu")' "$RUN_ROOT/design.json" "$RUN_ROOT/resources.json" "$TASK_ID")
fi
echo "Starting task $TASK_ID on $DEVICE; Slurm job ${SLURM_JOB_ID:?}, array element ${SLURM_ARRAY_TASK_ID:-none}"
TASK_ROOT="/lscratch/${SLURM_JOB_ID:?}/vl2_${TASK_ID}"
mkdir -p "$TASK_ROOT/tmp" "$TASK_ROOT/jax" "$TASK_ROOT/cache"
export TMPDIR="$TASK_ROOT/tmp" XDG_CACHE_HOME="$TASK_ROOT/cache"
export VLRECOVER_JAX_CACHE_DIR="$TASK_ROOT/jax"
export JAX_COMPILATION_CACHE_DIR="$TASK_ROOT/jax"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTEROP_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
if [[ "$DEVICE" == gpu ]]; then export JAX_PLATFORMS=cuda
else export JAX_PLATFORMS=cpu; fi
cd -- "$PACKAGE_DIR"
exec srun --ntasks=1 --cpu-bind=cores "$PYTHON" -u -B vl2_cluster.py worker \
    --run "$RUN_ROOT" --task-id "$TASK_ID" --device "$DEVICE"
