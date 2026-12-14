#!/bin/bash
#SBATCH --job-name=rj_w1_snap
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/w1_snap_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/w1_snap_%j.err
set -euo pipefail

TASK_NAME="${1:-reach}"
SHARD_SPEC="${2:-}"
ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
OUT_DIR="$ROOT/outputs/wave1_h1_wrist_a100"
mkdir -p "$OUT_DIR" "$ROOT/logs"

SHARD_ARG=""
if [ -n "$SHARD_SPEC" ]; then
  SHARD_ARG="--shard $SHARD_SPEC"
fi

singularity exec --bind /scratch:/scratch "$SIF" bash -c "
  set -eo pipefail
  source '$ROOT/env_burst.sh'
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  cd '$ROOT/code'
  PYTHONUNBUFFERED=1 python scripts/probe_h1_wrist.py \
    --repo '$ROOT/robo_jepa' \
    --models '$ROOT/models' \
    --tasks '$TASK_NAME' \
    --sizes 300m \
    --n-setups 20 \
    --selection stratified \
    --radii 0.02,0.05,0.10,0.15,0.20,0.30 \
    --collect-only \
    --fast-reset 1 \
    $SHARD_ARG \
    --out-dir '$OUT_DIR'
"
