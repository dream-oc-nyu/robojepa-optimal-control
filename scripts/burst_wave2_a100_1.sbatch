#!/bin/bash
#SBATCH --job-name=rj_w2_a100
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=75G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/w2_%x_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/w2_%x_%j.err
set -euo pipefail

# Dedicated 1xA100-40GB Burst launcher for Wave 2 paired high-n benchmarks (OptimRL + EffAI).
# Each shard gets its own dedicated 10 CPUs + 75G RAM + 1 A100-40GB (zero CPU/PCIe contention,
# immediate release on shard completion, 1 Hz nvidia-smi power/VRAM telemetry).
# Positional args: $1=WAVE $2=N_SETUPS $3=SHARD_SPEC (e.g. 0/4) $4=PRECISION $5=COMPILED $6=EXTRA_ARGS
WAVE="${1:-${WAVE:-2a_reach_300m}}"
N_SETUPS="${2:-${N_SETUPS:-20}}"
SHARD_SPEC="${3:-${SHARD_SPEC:-0/1}}"
PRECISION="${4:-${PRECISION:-fp16}}"
COMPILED="${5:-${COMPILED:-1}}"
EXTRA_ARGS="${6:-${EXTRA_ARGS:-}}"

ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
BATCH_PROFILE="${BATCH_PROFILE:-$ROOT/outputs/optimal_batches_a100_wave2.json}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/wave2_a100_${PRECISION}}"
CACHE_DIR="$ROOT/cache/inductor_${PRECISION}"

mkdir -p "$OUT_DIR" "$ROOT/logs" "$CACHE_DIR"
nvidia-smi
TELEM_LOG="$ROOT/logs/gpu_telemetry_${WAVE}_s${SHARD_SPEC//\//of}_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1 > "$TELEM_LOG" 2>/dev/null &
TELEM_PID=$!
trap 'kill -TERM "$TELEM_PID" 2>/dev/null || true' TERM INT EXIT

singularity exec --nv \
  --bind /scratch:/scratch \
  --bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro \
  "$SIF" bash -c "
  set -eo pipefail
  source '$ROOT/env_burst.sh'
  echo \"[wave2] WAVE=$WAVE shard=$SHARD_SPEC prec=$PRECISION compiled=$COMPILED MUJOCO_GL=\$MUJOCO_GL\"
  export PLAN_COMPILE_SCOPE=model
  export TORCHINDUCTOR_CACHE_DIR='$CACHE_DIR'
  export TORCHINDUCTOR_FX_GRAPH_CACHE=1
  export TORCHINDUCTOR_COMPILE_THREADS=8
  cd '$ROOT/code'
  PYTHONUNBUFFERED=1 python scripts/run_final_suite.py \
    --wave '$WAVE' \
    --n-setups '$N_SETUPS' \
    --selection stratified \
    --compiled '$COMPILED' \
    --precision '$PRECISION' \
    --batch-profile '$BATCH_PROFILE' \
    --shard '$SHARD_SPEC' \
    --gpu 0 \
    --port-base 7400 \
    --repo '$ROOT/robo_jepa' \
    --models '$ROOT/models' \
    --out-dir '$OUT_DIR' \
    $EXTRA_ARGS
"
