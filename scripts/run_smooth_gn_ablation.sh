#!/bin/bash
# Comprehensive Smooth-GN vs. Plain-GN vs. Ray-GN vs. CEM Ablation & 5-Scale Study
# Covers:
#   Stage 1: 5-Scale H=1 Reach (22M, 50M, 100M, 300M, 1B; SCENE=0, seeds 0-3, rho=0.30m ball, fp16)
#   Stage 2: 300M Smooth-GN Hyperparameter & Wall-Clock Ablations (M in {4,8,16,32,64}, sigma in {0,0.03,0.07,0.10,0.20},
#            fp32 vs fp16, IRLS vs L2, patch weighting PLAN_PATCH_POW=4, box 0.10 vs ball 0.10/0.30)
#   Stage 3: Canonical 20-Setup ObjectReach (300M & 1B, seeds 375..991, rho=0.10m ball, fp16)
#   Stage 4: Multi-step H=5 ObstacleReach (300M & 1B, seeds 0-1) + 300M ObjectPush (SCENE=4, seeds 0-1)
set -euo pipefail

if [ -f /workspace/robojepa-planner-20261202/env.sh ]; then
  source /workspace/robojepa-planner-20261202/env.sh
  cd "$ROOT/code"
else
  HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  cd "$HERE"
  ROOT="${ROOT:-$HERE}"
fi

mkdir -p "$ROOT/logs"
export FAST_SERVER_WAIT=1
export PAPER=1

run_if_missing() {
  local out_sub="$1" tag="$2" expected="$3"
  shift 3
  local dir="$OUT/$out_sub/$tag"
  local have=0
  if [ -d "$dir" ]; then
    have=$(ls "$dir"/ep_ts*_0.npz 2>/dev/null | wc -l || true)
  fi
  if [ "$have" -ge "$expected" ]; then
    echo "=== [$(date -u)] SKIP $out_sub/$tag (already $have/$expected npz) ==="
    return 0
  fi
  echo "=== [$(date -u)] START $out_sub/$tag ($have/$expected npz) ==="
  "$@"
}

run_objreach20() {
  local size="$1" step="$2" tag="$3"
  shift 3
  local dir="$OUT/objreach_paper/$tag"
  local have=0
  [ -d "$dir" ] && have=$(ls "$dir"/ep_ts*_0.npz 2>/dev/null | wc -l || true)
  if [ "$have" -ge 20 ]; then
    echo "=== [$(date -u)] SKIP objreach_paper/$tag ($have/20 npz) ==="
    return 0
  fi
  echo "=== [$(date -u)] START objreach_paper/$tag ($have/20 npz) ==="
  while IFS='|' read -r sc obj seeds; do
    local missing=""
    for s in $seeds; do
      [ -f "$dir/ep_ts${s}_0.npz" ] || missing="$missing $s"
    done
    [ -z "$missing" ] && continue
    env "$@" TASK=objreach SCENE=$sc OBJECT=$obj TAG=$tag bash scripts/run_task.sh "$size" "$step" $missing
  done < <(python - << 'PY'
setups = [375, 382, 391, 442, 475, 518, 527, 593, 712, 733, 736, 772, 777, 780, 808, 887, 930, 940, 981, 991]
objs = ["banana", "can", "mug"]
groups = {}
for s in setups:
    key = (s % 9, objs[s % 3])
    groups.setdefault(key, []).append(s)
for (sc, obj), ss in sorted(groups.items()):
    print(f"{sc}|{obj}|" + " ".join(str(x) for x in ss))
PY
  )
}

echo "================================================================="
echo "=== [$(date -u)] STAGE 1: 5-Scale Reach (22M/50M/100M/300M/1B) ==="
echo "================================================================="

# 22M (150k): plain GN & Smooth-GN (CEM-128, CEM-Heavy, Ray-GN already completed)
run_if_missing reach_paper 22m_gn_plain_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_EPS=0.01 TAG=22m_gn_plain_r030 \
  bash scripts/run_task.sh 22m 150k 0 1 2 3

run_if_missing reach_paper 22m_gn_smooth_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=22m_gn_smooth_r030 \
  bash scripts/run_task.sh 22m 150k 0 1 2 3

# 50M (120k): CEM-128, Ray-GN L1, plain GN, Smooth-GN
run_if_missing reach_paper 50m_cem_128_raw 4 \
  env TASK=reach SCENE=0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 MAXNORM=0.30 TAG=50m_cem_128_raw \
  bash scripts/run_task.sh 50m 120k 0 1 2 3

run_if_missing reach_paper 50m_gn_l1_unboxed 4 \
  env TASK=reach SCENE=0 PLANNER=gn_fd PLAN_FP32=0 PLAN_LOSS=l1 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 TAG=50m_gn_l1_unboxed \
  bash scripts/run_task.sh 50m 120k 0 1 2 3

run_if_missing reach_paper 50m_gn_plain_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_EPS=0.01 TAG=50m_gn_plain_r030 \
  bash scripts/run_task.sh 50m 120k 0 1 2 3

run_if_missing reach_paper 50m_gn_smooth_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=50m_gn_smooth_r030 \
  bash scripts/run_task.sh 50m 120k 0 1 2 3

# 100M (150k): CEM-128, Ray-GN L1, plain GN, Smooth-GN
run_if_missing reach_paper 100m_cem_128_raw 4 \
  env TASK=reach SCENE=0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 MAXNORM=0.30 TAG=100m_cem_128_raw \
  bash scripts/run_task.sh 100m 150k 0 1 2 3

run_if_missing reach_paper 100m_gn_l1_unboxed 4 \
  env TASK=reach SCENE=0 PLANNER=gn_fd PLAN_FP32=0 PLAN_LOSS=l1 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 TAG=100m_gn_l1_unboxed \
  bash scripts/run_task.sh 100m 150k 0 1 2 3

run_if_missing reach_paper 100m_gn_plain_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_EPS=0.01 TAG=100m_gn_plain_r030 \
  bash scripts/run_task.sh 100m 150k 0 1 2 3

run_if_missing reach_paper 100m_gn_smooth_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=100m_gn_smooth_r030 \
  bash scripts/run_task.sh 100m 150k 0 1 2 3

# 300M (300k): plain GN & Smooth-GN (CEM-128, Adam, L-BFGS, CEM-Heavy, Ray-GN already completed)
run_if_missing reach_paper 300m_gn_plain_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_EPS=0.01 TAG=300m_gn_plain_r030 \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

run_if_missing reach_paper 300m_gn_smooth_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_r030 \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

# 1B (300k): plain GN & Smooth-GN (CEM-128 & Ray-GN L1/L2 already completed)
run_if_missing reach_paper 1b_gn_plain_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=8 GN_ITERS=10 GN_EPS=0.01 TAG=1b_gn_plain_r030 \
  bash scripts/run_task.sh 1b 300k 0 1 2 3

run_if_missing reach_paper 1b_gn_smooth_r030 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=8 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=1b_gn_smooth_r030 \
  bash scripts/run_task.sh 1b 300k 0 1 2 3

echo SMOOTH_GN_STAGE1_DONE > "$ROOT/logs/smooth_gn_stage1_scales.done"

echo "================================================================="
echo "=== [$(date -u)] STAGE 2: 300M Smooth-GN Hyperparam & Wall-Clock ==="
echo "================================================================="

# Sample count sweep: M in {4, 8, 16, 64} (M=32 already done in Stage 1)
for M in 4 8 16 64; do
  run_if_missing reach_paper "300m_gn_smooth_m${M}" 4 \
    env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=${M} GN_SIGMA_DECAY=0.7 TAG="300m_gn_smooth_m${M}" \
    bash scripts/run_task.sh 300m 300k 0 1 2 3
done

# Sigma sweep: sigma in {0.03, 0.07, 0.10} (0.0 & 0.20 already done in Stage 1)
for spec in "0.03:s003" "0.07:s007" "0.10:s010"; do
  sig="${spec%%:*}"; sfx="${spec##*:}"
  run_if_missing reach_paper "300m_gn_smooth_${sfx}" 4 \
    env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=${sig} GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG="300m_gn_smooth_${sfx}" \
    bash scripts/run_task.sh 300m 300k 0 1 2 3
done

# Precision wall-clock ablation: PLAN_FP32=1 vs fp16 (exact Mingyuan default)
run_if_missing reach_paper 300m_gn_smooth_fp32 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=1 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_fp32 \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

# Objective & Patch weighting ablations (300M Reach)
run_if_missing reach_paper 300m_gn_smooth_irls 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 GN_LOSS=irls TAG=300m_gn_smooth_irls \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

run_if_missing reach_paper 300m_gn_smooth_patch 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.30 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 PLAN_PATCH_POW=4 TAG=300m_gn_smooth_patch \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

# Domain ablations: clipped box 0.10 & Siddharth s0.07 ball 0.10
run_if_missing reach_paper 300m_gn_smooth_box010 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_box010 \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

run_if_missing reach_paper 300m_gn_smooth_s007_ball010 4 \
  env TASK=reach SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.07 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_s007_ball010 \
  bash scripts/run_task.sh 300m 300k 0 1 2 3

echo SMOOTH_GN_STAGE2_DONE > "$ROOT/logs/smooth_gn_stage2_ablations.done"

echo "================================================================="
echo "=== [$(date -u)] STAGE 3: Table-I ObjectReach (n=20, 300M & 1B) ==="
echo "================================================================="

run_objreach20 300m 300k 300m_t1_gn_plain_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_EPS=0.01

run_objreach20 300m 300k 300m_t1_gn_smooth_m16_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7

run_objreach20 300m 300k 300m_t1_gn_smooth_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7

run_objreach20 300m 300k 300m_t1_gn_smooth_s007_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.07 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7

run_objreach20 300m 300k 300m_t1_gn_smooth_patch_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 PLAN_PATCH_POW=4

run_objreach20 1b 300k 1b_t1_gn_smooth_m16_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=8 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7

run_objreach20 1b 300k 1b_t1_gn_smooth_r010 \
  PLANNER=gn PLAN_FP32=0 PLAN_BOX=0 PLAN_BALL_R=0.10 PLAN_CHUNK=8 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7

echo SMOOTH_GN_STAGE3_DONE > "$ROOT/logs/smooth_gn_stage3_objreach20.done"

echo "================================================================="
echo "=== [$(date -u)] STAGE 4: H=5 ObstacleReach & ObjectPush ==="
echo "================================================================="

run_if_missing obstacle_paper 300m_gn_smooth_m16 2 \
  env TASK=obstacle SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_m16 \
  bash scripts/run_task.sh 300m 300k 0 1

run_if_missing obstacle_paper 300m_gn_smooth_m16_v0 2 \
  env TASK=obstacle SCENE=0 VIEW_W=1,0 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_m16_v0 \
  bash scripts/run_task.sh 300m 300k 0 1

run_if_missing obstacle_paper 300m_gn_smooth_m32 2 \
  env TASK=obstacle SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_m32 \
  bash scripts/run_task.sh 300m 300k 0 1

run_if_missing obstacle_paper 300m_gn_smooth_m16_patch 2 \
  env TASK=obstacle SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 PLAN_PATCH_POW=4 TAG=300m_gn_smooth_m16_patch \
  bash scripts/run_task.sh 300m 300k 0 1

run_if_missing push_paper 300m_gn_smooth_m16 2 \
  env TASK=push SCENE=4 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 TAG=300m_gn_smooth_m16 \
  bash scripts/run_task.sh 300m 300k 0 1

run_if_missing push_paper 300m_gn_smooth_m16_patch 2 \
  env TASK=push SCENE=4 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=16 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 PLAN_PATCH_POW=4 TAG=300m_gn_smooth_m16_patch \
  bash scripts/run_task.sh 300m 300k 0 1

run_if_missing obstacle_paper 1b_gn_smooth_m16 2 \
  env TASK=obstacle SCENE=0 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=4 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 TAG=1b_gn_smooth_m16 \
  bash scripts/run_task.sh 1b 300k 0 1

run_if_missing obstacle_paper 1b_gn_smooth_m16_v0 2 \
  env TASK=obstacle SCENE=0 VIEW_W=1,0 PLANNER=gn PLAN_FP32=0 PLAN_CHUNK=4 GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=16 GN_SIGMA_DECAY=0.7 TAG=1b_gn_smooth_m16_v0 \
  bash scripts/run_task.sh 1b 300k 0 1

nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
echo SMOOTH_GN_ALL_DONE > "$ROOT/logs/smooth_gn_all_done.done"
