#!/bin/bash
#SBATCH --job-name=rj_w0_single
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=75G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:15:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/w0_single_%x_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/w0_single_%x_%j.err
set -euo pipefail

# Parameterized single/multi-scale Wave 0 A100 profiler using full env/robo_jepa
# and --keep-batch-order 1 (B=8..1024 before B=1) to keep GPU active between compiles
# and warm the shared Inductor cache for Wave 2.
# Args: $1=SIZES (e.g. "1b" or "22m,50m,100m") $2=PRECISION ("bf16"|"fp16") $3=OUT_SUBDIR
SIZES="${1:-1b}"
PRECISION="${2:-bf16}"
OUT_SUBDIR="${3:-wave0_a100_${PRECISION}_${SIZES//,/_}}"

ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
OUT_DIR="$ROOT/outputs/$OUT_SUBDIR"
CACHE_DIR="$ROOT/cache/inductor_${PRECISION}"
mkdir -p "$OUT_DIR" "$ROOT/logs" "$CACHE_DIR" "$ROOT/tmp/mpl" "$ROOT/home"

nvidia-smi
TELEM_LOG="$OUT_DIR/gpu_telemetry_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1 > "$TELEM_LOG" 2>/dev/null &
TELEM_PID=$!
trap 'kill "$TELEM_PID" 2>/dev/null || true' EXIT

singularity exec --nv --bind /scratch:/scratch "$SIF" bash -c "
  set -eo pipefail
  source '$ROOT/env_burst.sh'
  export PLAN_COMPILE_SCOPE=model
  export TORCHINDUCTOR_CACHE_DIR='$CACHE_DIR'
  export TORCHINDUCTOR_FX_GRAPH_CACHE=1
  export TORCHINDUCTOR_COMPILE_THREADS=8
  cd '$ROOT/code'
  PYTHONUNBUFFERED=1 python scripts/profile_predictor_batches.py \
    --sizes '$SIZES' \
    --batches 8,16,32,64,128,256,512,1024,1 \
    --keep-batch-order 1 \
    --modes eager,compiled \
    --precision '$PRECISION' \
    --compile-dynamic 1 \
    --warmup 3 \
    --iters 10 \
    --out-dir '$OUT_DIR' \
    2>&1 | tee '$OUT_DIR/run.log'
"
