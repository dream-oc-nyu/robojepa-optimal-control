#!/bin/bash
#SBATCH --job-name=effai_w0_stat
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=75G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/effai_w0_stat_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/effai_w0_stat_%j.err
set -euo pipefail

# Tests static-shape torch.compile (dynamic=False) in bf16 on A100 across 22M..1B
# so we verify honestly whether static shapes give faster large-batch CEM throughput than dynamic=True!
ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
if [ -f "$ROOT/ENV_READY" ] && [ -x "$ROOT/env/robo_jepa/bin/python" ]; then
  PY_BIN="$ROOT/env/robo_jepa/bin"
else
  PY_BIN=/scratch/ask9184/robojepa-burst/pilot-027296f08f6330d0/env/rjq/bin
fi

OUT_DIR="$ROOT/outputs/effai_wave0_a100_bf16_static"
mkdir -p "$OUT_DIR" "$ROOT/logs" "$ROOT/cache/inductor_static" "$ROOT/tmp/mpl" "$ROOT/home"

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
  export TORCHINDUCTOR_CACHE_DIR='$ROOT/cache/inductor_static'
  export TORCHINDUCTOR_FX_GRAPH_CACHE=1
  export MPLCONFIGDIR='$ROOT/tmp/mpl'
  export PYTHONNOUSERSITE=1
  export REPO='$ROOT/robo_jepa'
  export MODELS='$ROOT/models'
  cd '$ROOT/code'
  PYTHONUNBUFFERED=1 python scripts/profile_predictor_batches.py \
    --sizes 22m,50m,100m,300m,1b \
    --batches 1,8,16,32,64,128,256,512,1024 \
    --modes compiled \
    --precision bf16 \
    --compile-dynamic 0 \
    --warmup 3 \
    --iters 10 \
    --out-dir '$OUT_DIR' \
    2>&1 | tee '$OUT_DIR/run.log'
"
