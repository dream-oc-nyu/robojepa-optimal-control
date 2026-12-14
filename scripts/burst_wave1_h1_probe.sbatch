#!/bin/bash
#SBATCH --job-name=rj_wave1_h1
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=75G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/wave1_h1_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/wave1_h1_%j.err
set -euo pipefail

ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
OUT_DIR="$ROOT/outputs/wave1_h1_wrist_a100"
mkdir -p "$OUT_DIR" "$ROOT/logs"

nvidia-smi
TELEM_LOG="$OUT_DIR/gpu_telemetry_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1 > "$TELEM_LOG" 2>/dev/null &
TELEM_PID=$!
trap 'kill "$TELEM_PID" 2>/dev/null || true' EXIT

singularity exec --nv --bind /scratch:/scratch --bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro "$SIF" bash -c "
  set -eo pipefail
  source '$ROOT/env_burst.sh'
  cd '$ROOT/code'
  echo \"[wave1] Selected renderer: MUJOCO_GL=\$MUJOCO_GL PYOPENGL_PLATFORM=\$PYOPENGL_PLATFORM\"
  PYTHONUNBUFFERED=1 python scripts/probe_h1_wrist.py \
    --repo '$ROOT/robo_jepa' \
    --models '$ROOT/models' \
    --tasks reach,objreach \
    --sizes 300m,1b \
    --n-setups 20 \
    --selection stratified \
    --radii 0.02,0.05,0.10,0.15,0.20,0.30 \
    --precision fp16 \
    --out-dir '$OUT_DIR' \
    2>&1 | tee '$OUT_DIR/run.log'
"
