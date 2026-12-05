#!/bin/bash
# One shard of scripts/submit_all.sh (which sets ENV_SETUP, SHARD and RJ_ROOT).
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eo pipefail  # no -u: conda's activation scripts read unset variables
source "$ENV_SETUP"
export GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}  # the job's GPU
export SHARD
cd "$RJ_ROOT"
nvidia-smi -L || true
echo "SHARD=$SHARD bash scripts/run.sh $*"
if declare -F run_in_env > /dev/null; then
  run_in_env bash scripts/run.sh "$@"
else
  bash scripts/run.sh "$@"
fi
