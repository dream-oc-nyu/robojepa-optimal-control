#!/bin/bash
#SBATCH --job-name=rj_wave2_2a100
#SBATCH --partition=c24m170-a100-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=150G
#SBATCH --gres=gpu:a100:2
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/w2_%x_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/w2_%x_%j.err
set -euo pipefail

# Generic 2xA100 Burst launcher for Wave 2 paired high-n benchmarks (OptimRL + EffAI).
# Positional args: $1=WAVE $2=N_SETUPS $3=SHARD_OFFSET $4=TOTAL_SHARDS $5=EXTRA_ARGS
WAVE="${1:-${WAVE:-2a_reach_300m}}"
N_SETUPS="${2:-${N_SETUPS:-20}}"
SHARD_OFFSET="${3:-${SHARD_OFFSET:-0}}"
TOTAL_SHARDS="${4:-${TOTAL_SHARDS:-2}}"
EXTRA_ARGS="${5:-${EXTRA_ARGS:-}}"

ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
BATCH_PROFILE="${BATCH_PROFILE:-$ROOT/outputs/optimal_batches_a100_wave2.json}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/wave2_a100_bf16}"

mkdir -p "$OUT_DIR" "$ROOT/logs" "$ROOT/cache/inductor_bf16"
nvidia-smi
TELEM_LOG="$ROOT/logs/gpu_telemetry_${WAVE}_s${SHARD_OFFSET}of${TOTAL_SHARDS}_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1 > "$TELEM_LOG" 2>/dev/null &
TELEM_PID=$!

SHARD_A="$((SHARD_OFFSET))/${TOTAL_SHARDS}"
SHARD_B="$((SHARD_OFFSET + 1))/${TOTAL_SHARDS}"

run_worker() {
  local gpu_idx=$1
  local shard_spec=$2
  local port_base=$3
  local log_file="$ROOT/logs/${WAVE}_s${shard_spec//\//of}_g${gpu_idx}_${SLURM_JOB_ID:-local}.log"
  echo "[wave2] Starting worker GPU=${gpu_idx} shard=${shard_spec} port_base=${port_base} -> ${log_file}"
  singularity exec --nv --bind /scratch:/scratch --bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro "$SIF" bash -c "
    set -eo pipefail
    source '$ROOT/env_burst.sh'
    export PLAN_COMPILE_SCOPE=model
    export TORCHINDUCTOR_CACHE_DIR='$ROOT/cache/inductor_bf16'
    export TORCHINDUCTOR_FX_GRAPH_CACHE=1
    export TORCHINDUCTOR_COMPILE_THREADS=8
    cd '$ROOT/code'
    PYTHONUNBUFFERED=1 python scripts/run_final_suite.py \
      --wave '$WAVE' \
      --n-setups '$N_SETUPS' \
      --selection stratified \
      --compiled 1 \
      --precision bf16 \
      --batch-profile '$BATCH_PROFILE' \
      --shard '$shard_spec' \
      --gpu '$gpu_idx' \
      --port-base '$port_base' \
      --repo '$ROOT/robo_jepa' \
      --models '$ROOT/models' \
      --out-dir '$OUT_DIR' \
      $EXTRA_ARGS
  " > "$log_file" 2>&1
}

run_worker 0 "$SHARD_A" 7400 &
PID0=$!
run_worker 1 "$SHARD_B" 7600 &
PID1=$!

trap 'kill -TERM "$PID0" "$PID1" "$TELEM_PID" 2>/dev/null || true' TERM INT EXIT

RC0=0; wait "$PID0" || RC0=$?
RC1=0; wait "$PID1" || RC1=$?
echo "[wave2] Finished WAVE=$WAVE: GPU0 rc=$RC0, GPU1 rc=$RC1"
[ "$RC0" -eq 0 ] && [ "$RC1" -eq 0 ]
