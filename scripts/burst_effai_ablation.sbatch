#!/bin/bash
#SBATCH --job-name=effai_ablat
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=75G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/effai_ablat_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/effai_ablat_%j.err
set -euo pipefail

# EffAI Controlled Closed-Loop Systems Ablation on A100 bf16 (Reach n=10 stratified across all 10 kitchens):
#   GPU 0: Eager (uncompiled) + Legacy B=16 CEM vs Max-Batched B* CEM + Ray-GN + GN-SeqRayLS on 22M & 300M
#   GPU 1: Compiled (blocks) + Legacy B=16 CEM vs Max-Batched B* CEM + Ray-GN + GN-SeqRayLS on 22M & 300M
# Produces exact end-to-end closed-loop Joules/ep, Peak VRAM, and wall-clock ablation for EffAI!
ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
OUT_DIR="$ROOT/outputs/effai_closedloop_ablation_a100"
mkdir -p "$OUT_DIR" "$ROOT/logs" "$ROOT/cache/inductor_fp16"

nvidia-smi
TELEM_LOG="$OUT_DIR/gpu_telemetry_effai_ablat_${1:-both}_${SLURM_JOB_ID:-local}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu --format=csv -l 1 > "$TELEM_LOG" 2>/dev/null &
TELEM_PID=$!
trap 'kill -TERM "$TELEM_PID" 2>/dev/null || true' TERM INT EXIT

# Create tiny legacy B=16 batch profile alongside our measured optimal profile
cat > "$OUT_DIR/legacy_b16_profile.json" <<'JSON'
{"sizes": {"22m": {"h1": 16, "h5": 16}, "300m": {"h1": 16, "h5": 16}}}
JSON

run_arm() {
  local gpu_idx=$1
  local compiled=$2
  local port_base=$3
  local tag_mode=$4
  local log_file="$ROOT/logs/effai_ablat_${tag_mode}_g${gpu_idx}_${SLURM_JOB_ID:-local}.log"
  singularity exec --nv --bind /scratch:/scratch --bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro "$SIF" bash -c "
    set -eo pipefail
    source '$ROOT/env_burst.sh'
    export PLAN_COMPILE_SCOPE=model
    export TORCHINDUCTOR_CACHE_DIR='$ROOT/cache/inductor_fp16'
    export TORCHINDUCTOR_FX_GRAPH_CACHE=1
    export TORCHINDUCTOR_COMPILE_THREADS=8
    cd '$ROOT/code'
    # Arm A: Legacy B=16 batching (CEM-128, CEM-Heavy)
    PYTHONUNBUFFERED=1 python scripts/run_final_suite.py \
      --wave custom --tasks reach --sizes 22m,300m \
      --planners cem128,cem_heavy \
      --n-setups 10 --selection stratified \
      --compiled '$compiled' --precision fp16 \
      --batch-profile '$OUT_DIR/legacy_b16_profile.json' \
      --tag-prefix '${tag_mode}_b16_' \
      --gpu '$gpu_idx' --port-base '$port_base' \
      --repo '$ROOT/robo_jepa' --models '$ROOT/models' --out-dir '$OUT_DIR'
    # Arm B: Optimal Max-Batched B* (CEM-128, CEM-Heavy, Ray-GN, GN-SeqRayLS)
    PYTHONUNBUFFERED=1 python scripts/run_final_suite.py \
      --wave custom --tasks reach --sizes 22m,300m \
      --planners cem128,cem_heavy,ray_gn_r010,gn_ls_seq \
      --n-setups 10 --selection stratified \
      --compiled '$compiled' --precision fp16 \
      --batch-profile '$ROOT/outputs/optimal_batches_a100_wave2.json' \
      --tag-prefix '${tag_mode}_bopt_' \
      --gpu '$gpu_idx' --port-base '$((port_base + 50))' \
      --repo '$ROOT/robo_jepa' --models '$ROOT/models' --out-dir '$OUT_DIR'
  " > "$log_file" 2>&1
}

# Run eager then compiled sequentially on dedicated 1xA100-40GB (or override ARM=eager|comp|roofline)
ARM="${1:-both}"
if [ "$ARM" = "eager" ] || [ "$ARM" = "both" ]; then
  run_arm 0 0 7400 "eager"
fi
if [ "$ARM" = "comp" ] || [ "$ARM" = "both" ]; then
  run_arm 0 1 7600 "comp"
fi
if [ "$ARM" = "roofline" ]; then
  log_file="$ROOT/logs/effai_ablat_roofline_g0_${SLURM_JOB_ID:-local}.log"
  singularity exec --nv --bind /scratch:/scratch --bind /usr/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d:ro "$SIF" bash -c "
    set -eo pipefail
    source '$ROOT/env_burst.sh'
    export PLAN_COMPILE_SCOPE=model
    export PLAN_CEM_ROOFLINE=1
    export TORCHINDUCTOR_CACHE_DIR='$ROOT/cache/inductor_fp16'
    export TORCHINDUCTOR_FX_GRAPH_CACHE=1
    export TORCHINDUCTOR_COMPILE_THREADS=8
    cd '$ROOT/code'
    PYTHONUNBUFFERED=1 python scripts/run_final_suite.py \
      --wave custom --tasks reach --sizes 22m,300m \
      --planners cem128,cem_heavy \
      --n-setups 10 --selection stratified \
      --compiled 1 --precision fp16 --cem-roofline 1 --batch-scenes 1 \
      --batch-profile '$ROOT/outputs/optimal_batches_a100_wave2.json' \
      --tag-prefix 'comp_roof_' \
      --gpu 0 --port-base 7800 \
      --repo '$ROOT/robo_jepa' --models '$ROOT/models' --out-dir '$OUT_DIR'
  " > "$log_file" 2>&1
fi
echo "[effai_ablat] Finished ARM=$ARM cleanly!"
