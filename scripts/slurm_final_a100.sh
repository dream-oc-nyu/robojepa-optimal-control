#!/bin/bash
# Ready-to-submit 2xA100 Slurm launcher for the unified RoboJEPA final benchmark suite.
#
# Supports TWO documented Slurm submission modes:
#
#   Mode A — Single 2xA100 allocation (DEFAULT, runs two independent GPU workers in parallel):
#     WAVE=2a_reach_300m BATCH_PROFILE=$OUT/optimal_batches.json \
#       sbatch scripts/slurm_final_a100.sh
#     # Inside the allocation, launches:
#     #   Worker 0: --shard 0/2 --gpu 0 --port-base 7400
#     #   Worker 1: --shard 1/2 --gpu 1 --port-base 7600
#     # with PLAN_COMPILE=1 PLAN_PRECISION=bf16 exported uniformly to all planners.
#
#   Mode B — Slurm job array of 2 x 1xA100 jobs (override gres/cpus/mem on sbatch CLI):
#     WAVE=2b_objreach BATCH_PROFILE=$OUT/optimal_batches.json \
#       sbatch --array=0-1 --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G \
#       scripts/slurm_final_a100.sh
#     # Each array task k in {0, 1} runs one worker:
#     #   --shard k/2 --gpu 0 --port-base $((7400 + k * 200))
#
# Optional environment variables:
#   ENV_SETUP      path to cluster env file (see scripts/env_setup.example.sh)
#   RJ_ROOT        path to robojepa-optimal-control checkout (default: script repo root)
#   WAVE           2a_reach_300m | 2a_reach_scales | 2b_objreach | 2c_obstacle | 2d_push | custom
#   N_SETUPS       canonical setups per task (default: 20)
#   SELECTION      stratified (default) | prefix
#   BATCH_PROFILE  path to Wave-0 optimal_batches.json (optional)
#   PLAN_COMPILE   1 (default) | 0
#   PLAN_PRECISION bf16 (default on A100) | fp16 | fp32
#   Extra CLI flags passed to sbatch after the script name are forwarded to run_final_suite.py.
#
#SBATCH --job-name=robojepa_final_a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.log

set -eo pipefail  # omit -u: conda activation hooks reference unset variables

HERE="${RJ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
mkdir -p "$HERE/slurm_logs"

if [ -n "${ENV_SETUP:-}" ] && [ -f "$ENV_SETUP" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SETUP"
elif [ -n "${SCRATCH:-}" ] && [ -x "$SCRATCH/miniforge3/bin/conda" ]; then
  eval "$("$SCRATCH/miniforge3/bin/conda" shell.bash hook)"
  conda activate "$SCRATCH/miniforge3/envs/robo_jepa"
  export REPO="${REPO:-$SCRATCH/robo_jepa}"
  export MODELS="${MODELS:-$SCRATCH/checkpoints}"
  export OUT="${OUT:-$SCRATCH/outputs/final_suite}"
  export TORCH_HOME="${TORCH_HOME:-$SCRATCH/.cache/torch}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/.cache}"
fi

: "${REPO:?Set REPO (or ENV_SETUP) to the robo_jepa checkout}"
: "${MODELS:?Set MODELS (or ENV_SETUP) to the checkpoint root}"
: "${OUT:?Set OUT (or ENV_SETUP) to the output directory}"

export PLAN_COMPILE="${PLAN_COMPILE:-1}"
export PLAN_PRECISION="${PLAN_PRECISION:-bf16}"
export FAST_SERVER_WAIT="${FAST_SERVER_WAIT:-1}"
export DETERMINISTIC="${DETERMINISTIC:-1}"

WAVE="${WAVE:-2a_reach_300m}"
N_SETUPS="${N_SETUPS:-20}"
SELECTION="${SELECTION:-stratified}"
BATCH_PROFILE="${BATCH_PROFILE:-}"

cd "$HERE"
nvidia-smi -L || true

COMMON_ARGS=(
  scripts/run_final_suite.py
  --wave "$WAVE"
  --n-setups "$N_SETUPS"
  --selection "$SELECTION"
  --compiled "$PLAN_COMPILE"
  --precision "$PLAN_PRECISION"
  --repo "$REPO"
  --models "$MODELS"
  --out-dir "$OUT"
)
if [ -n "$BATCH_PROFILE" ]; then
  COMMON_ARGS+=(--batch-profile "$BATCH_PROFILE")
fi
if [ $# -gt 0 ]; then
  COMMON_ARGS+=("$@")
fi

run_py() {
  if declare -F run_in_env > /dev/null; then
    run_in_env python "$@"
  else
    python "$@"
  fi
}

# ── Mode B: Slurm array job (--array=0-1 --gres=gpu:a100:1) ────────────────────────────────────────────
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  N_SHARDS="${SLURM_ARRAY_TASK_COUNT:-2}"
  SHARD_ID="${SLURM_ARRAY_TASK_ID}"
  PORT_BASE=$((7400 + SHARD_ID * 200))
  echo "=== [$(date -u)] Mode B (Array) worker shard=${SHARD_ID}/${N_SHARDS} gpu=0 port_base=${PORT_BASE} ==="
  run_py "${COMMON_ARGS[@]}" --shard "${SHARD_ID}/${N_SHARDS}" --gpu 0 --port-base "$PORT_BASE"
  exit $?
fi

# ── Mode A: Single 2xA100 allocation (two parallel workers on GPU 0 and GPU 1) ─────────────────────────
LOG_DIR="$OUT/worker_logs"
mkdir -p "$LOG_DIR"
JOB_TAG="${SLURM_JOB_ID:-local_$$}"
LOG0="$LOG_DIR/${WAVE}_${JOB_TAG}_gpu0_shard0of2.log"
LOG1="$LOG_DIR/${WAVE}_${JOB_TAG}_gpu1_shard1of2.log"

echo "=== [$(date -u)] Mode A (2xA100) launching parallel workers (PLAN_COMPILE=${PLAN_COMPILE} PLAN_PRECISION=${PLAN_PRECISION}) ==="
echo "  Worker 0: --shard 0/2 --gpu 0 --port-base 7400  -> $LOG0"
echo "  Worker 1: --shard 1/2 --gpu 1 --port-base 7600  -> $LOG1"

PID0=""
PID1=""
cleanup() {
  [ -n "$PID0" ] && kill "$PID0" 2>/dev/null || true
  [ -n "$PID1" ] && kill "$PID1" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

run_py "${COMMON_ARGS[@]}" --shard 0/2 --gpu 0 --port-base 7400 > "$LOG0" 2>&1 &
PID0=$!

run_py "${COMMON_ARGS[@]}" --shard 1/2 --gpu 1 --port-base 7600 > "$LOG1" 2>&1 &
PID1=$!

RC0=0
RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?

trap - INT TERM EXIT

echo "=== [$(date -u)] Workers finished: gpu0_rc=${RC0}, gpu1_rc=${RC1} ==="
if [ "$RC0" -ne 0 ]; then
  echo "--- Tail of $LOG0 ---" >&2
  tail -40 "$LOG0" >&2 || true
fi
if [ "$RC1" -ne 0 ]; then
  echo "--- Tail of $LOG1 ---" >&2
  tail -40 "$LOG1" >&2 || true
fi
[ "$RC0" -eq 0 ] && [ "$RC1" -eq 0 ]
