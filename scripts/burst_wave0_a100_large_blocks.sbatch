#!/bin/bash
#SBATCH --job-name=rj_w0_blk
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=75G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/w0_a100_blocks_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/w0_a100_blocks_%j.err
set -euo pipefail

# Per-block torch.compile (PLAN_COMPILE_SCOPE=blocks) across 300m, 1b, 2b on A100 bf16:
# compiles 1 block structure (~20-30s) and reuses across all 24-40 layers -> eliminates 20-min watchdog risk!
ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
PY_BIN="$ROOT/env/robo_jepa/bin"
OUT_DIR="$ROOT/outputs/wave0_a100_bf16_blocks"
mkdir -p "$OUT_DIR" "$ROOT/logs" "$ROOT/cache/inductor_blocks" "$ROOT/tmp/mpl" "$ROOT/home"

nvidia-smi
TELEM_LOG="$OUT_DIR/gpu_telemetry_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1 > "$TELEM_LOG" 2>/dev/null &
TELEM_PID=$!
trap 'kill "$TELEM_PID" 2>/dev/null || true' EXIT

singularity exec --nv --bind /scratch:/scratch "$SIF" bash -c "
  set -eo pipefail
  export PATH='$PY_BIN':\$PATH
  export HOME='$ROOT/home'
  export TMPDIR='$ROOT/tmp'
  export XDG_CACHE_HOME='$ROOT/cache/xdg'
  export TORCH_HOME='$ROOT/cache/torch'
  export TORCHINDUCTOR_CACHE_DIR='$ROOT/cache/inductor_blocks'
  export TORCHINDUCTOR_FX_GRAPH_CACHE=1
  export TORCHINDUCTOR_COMPILE_THREADS=8
  export PLAN_COMPILE_SCOPE=blocks
  export MPLCONFIGDIR='$ROOT/tmp/mpl'
  export PYTHONNOUSERSITE=1
  export REPO='$ROOT/robo_jepa'
  export MODELS='$ROOT/models'
  cd '$ROOT/code'
  PYTHONUNBUFFERED=1 python scripts/profile_predictor_batches.py \
    --sizes 22m,50m,100m,300m,1b,2b \
    --batches 1,8,16,32,64,128,256,512,1024 \
    --modes eager,compiled \
    --precision bf16 \
    --compile-dynamic 1 \
    --warmup 3 \
    --iters 10 \
    --out-dir '$OUT_DIR' \
    2>&1 | tee '$OUT_DIR/run.log'
"
