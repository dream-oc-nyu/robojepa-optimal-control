#!/usr/bin/env bash
# Turnkey H200 Scale-Up Benchmark for RoboJEPA Optimal Control (NYU ROB-GY 6323)
#
# Runs the empirically promoted planners from our 22M / 100M / 300M study across larger
# released RoboJEPA predictors (1B, 2B, 4B) on an H200 (141 GB HBM3e, fast BF16/FP16).
#
# Quick start on H200 machine:
#   export REPO=/path/to/robo_jepa
#   export MODELS=/path/to/checkpoints     # must contain vjepa2_1_vitG_384.pt
#   export OUT=/path/to/h200_outputs
#   bash scripts/run_h200_scaleup.sh 1b    # or: bash scripts/run_h200_scaleup.sh "1b 2b 4b"
#
# Optional env overrides:
#   DOWNLOAD=1          auto-download missing predictor checkpoints from dl.fbaipublicfiles.com
#   REACH_SEEDS="0 1 2 3 4 5 6 7"
#   OBS_SEEDS="0 1 2 3 4"
#   PUSH_SEEDS="0 1 2 3 4"
#   PLAN_CHUNK=64       H200 can batch 64-128 rollouts cleanly in 141 GB VRAM
#   RUN_HEAVY_CEM=1     include official-scale heavy CEM (256x10/6 on Reach, 512x8/6 on H=5)

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${REPO:?set REPO to the facebookresearch/robo_jepa clone}"
: "${MODELS:?set MODELS to the checkpoint root containing vjepa2_1_vitG_384.pt}"
: "${OUT:?set OUT to the output directory}"

SIZES=${1:-"1b 2b"}
DOWNLOAD=${DOWNLOAD:-1}
REACH_SEEDS=${REACH_SEEDS:-"0 1 2 3 4 5 6 7"}
OBS_SEEDS=${OBS_SEEDS:-"0 1 2 3 4"}
PUSH_SEEDS=${PUSH_SEEDS:-"0 1 2 3 4"}
RUN_HEAVY_CEM=${RUN_HEAVY_CEM:-1}
export PLAN_CHUNK=${PLAN_CHUNK:-64}

declare -A CKPT_STEP=( [22m]=150k [50m]=120k [100m]=150k [300m]=300k [1b]=300k [2b]=450k [4b]=450k [8b]=300k )

ensure_model() {
  local sz=$1
  local st=${CKPT_STEP[$sz]:?}
  local dir="$MODELS/wm-$sz"
  mkdir -p "$dir"
  [ -f "$dir/config.json" ] || cp "$REPO/configs/released/wm-$sz/config.json" "$dir/config.json"
  if [ ! -e "$dir/encoder.pth.tar" ]; then
    if [ -f "$MODELS/vjepa2_1_vitG_384.pt" ]; then
      ln -sf "$MODELS/vjepa2_1_vitG_384.pt" "$dir/encoder.pth.tar"
    elif [ -f "$MODELS/wm-300m/encoder.pth.tar" ]; then
      ln -sf "$MODELS/wm-300m/encoder.pth.tar" "$dir/encoder.pth.tar"
    else
      echo "ERROR: encoder not found at $MODELS/vjepa2_1_vitG_384.pt" >&2
      exit 1
    fi
  fi
  local ckpt="$dir/cooldown_${sz}_${st}.pth.tar"
  if [ ! -f "$ckpt" ]; then
    if [ "$DOWNLOAD" = "1" ]; then
      echo "=== Downloading wm-$sz ($st) ==="
      wget -c -O "$ckpt" "https://dl.fbaipublicfiles.com/robojepa/wm/wm-${sz}/cooldown_${sz}_${st}.pth.tar"
    else
      echo "ERROR: missing $ckpt (set DOWNLOAD=1 to fetch automatically)" >&2
      exit 1
    fi
  fi
}

cd "$HERE"
export PYTHONPATH="$HERE:$HERE/planners:${PYTHONPATH:-}"

for sz in $SIZES; do
  ensure_model "$sz"
done

# 1. Cross-Scale Geometry, Contraction & Detour Separability Probe across all requested sizes (~5-10 min on H200)
SIZES_CSV=$(echo "$SIZES" | tr ' ' ',')
echo "=== [$(date -u)] STAGE 1: Cross-Scale Geometry Probe ($SIZES_CSV) ==="
python planners/probe_geometry.py \
  --repo "$REPO" --models "$MODELS" --task obstacle --paper 1 --scene 0 --seeds 0,1 \
  --sizes "$SIZES_CSV" --probes A,B,C --sim-fd-scales 0.02 \
  --out-dir "$OUT/probe_h200"

# 2. Per-Scale Closed-Loop Benchmarks (Only Promoted Winners + Official CEM Reference!)
for sz in $SIZES; do
  st=${CKPT_STEP[$sz]}
  echo "=== [$(date -u)] MODEL SCALE: wm-$sz ($st) ==="

  # ── 2A. Reach PAPER=1 (H=1): Ray-GN L1 & L2 vs Budgeted CEM & Heavy CEM ──
  PAPER=1 TASK=reach SCENE=0 PLANNER=gn_fd PLAN_LOSS=l1 PLAN_IGNORE_BOX=1 \
    PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 \
    TAG="${sz}_gn_l1_unboxed" bash scripts/run_task.sh "$sz" "$st" $REACH_SEEDS

  PAPER=1 TASK=reach SCENE=0 PLANNER=gn_fd PLAN_LOSS=l2 PLAN_IGNORE_BOX=1 \
    PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 \
    TAG="${sz}_gn_l2_unboxed" bash scripts/run_task.sh "$sz" "$st" $REACH_SEEDS

  PAPER=1 TASK=reach SCENE=0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 \
    TAG="${sz}_cem_128_raw" bash scripts/run_task.sh "$sz" "$st" $REACH_SEEDS

  if [ "$RUN_HEAVY_CEM" = "1" ]; then
    PAPER=1 TASK=reach SCENE=0 PLANNER=cem SAMPLES=16 NUM_BATCHES=16 CEM_ITERS=10 STEP_CEM=6 CUTOFF=20 \
      TAG="${sz}_cem_heavy" bash scripts/run_task.sh "$sz" "$st" $REACH_SEEDS
  fi

  # ── 2B. ObstacleReach PAPER=1 (H=5, 15D): Dual-View vs View-0, CEM vs Ray-GN vs Hybrid CEM->GN ──
  PAPER=1 TASK=obstacle SCENE=0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 \
    TAG="${sz}_cem_128" bash scripts/run_task.sh "$sz" "$st" $OBS_SEEDS

  PAPER=1 TASK=obstacle SCENE=0 VIEW_W=1,0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 \
    TAG="${sz}_cem_128_v0" bash scripts/run_task.sh "$sz" "$st" $OBS_SEEDS

  PAPER=1 TASK=obstacle SCENE=0 PLANNER=gn_fd PLAN_LOSS=l1 PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 PLAN_GN_ITERS=4 PLAN_MAX_ROLLOUTS=140 \
    TAG="${sz}_gn_fd" bash scripts/run_task.sh "$sz" "$st" $OBS_SEEDS

  PAPER=1 TASK=obstacle SCENE=0 VIEW_W=1,0 PLANNER=cem_gn PLAN_PROPOSAL_N=64 PLAN_TOP_M=2 \
    PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 PLAN_GN_ITERS=2 PLAN_MAX_ROLLOUTS=160 \
    TAG="${sz}_cem_gn_v0" bash scripts/run_task.sh "$sz" "$st" $OBS_SEEDS

  if [ "$RUN_HEAVY_CEM" = "1" ]; then
    PAPER=1 TASK=obstacle SCENE=0 PLANNER=cem SAMPLES=32 NUM_BATCHES=16 CEM_ITERS=8 STEP_CEM=6 CUTOFF=20 \
      TAG="${sz}_cem_512_heavy" bash scripts/run_task.sh "$sz" "$st" $OBS_SEEDS
  fi

  # ── 2C. ObjectPush PAPER=1 (H=5, 15D, SCENE=4) ──
  PAPER=1 TASK=push SCENE=4 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 \
    TAG="${sz}_cem_128" bash scripts/run_task.sh "$sz" "$st" $PUSH_SEEDS

  PAPER=1 TASK=push SCENE=4 VIEW_W=1,0 PLANNER=cem_gn PLAN_PROPOSAL_N=64 PLAN_TOP_M=2 \
    PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 PLAN_GN_ITERS=2 PLAN_MAX_ROLLOUTS=160 \
    TAG="${sz}_cem_gn_v0" bash scripts/run_task.sh "$sz" "$st" $PUSH_SEEDS
done

echo "=== [$(date -u)] H200 SCALE-UP COMPLETE ==="
echo "Summarize with:"
echo "  METRIC=ncr   python planners/summarize.py closed $OUT/reach_paper"
echo "  METRIC=final python planners/summarize.py closed $OUT/obstacle_paper"
echo "  METRIC=final python planners/summarize.py closed $OUT/push_paper"
