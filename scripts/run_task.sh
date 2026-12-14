#!/bin/bash
# Adapted from facebookresearch/robo_jepa, scripts/deployment/examples/reproduce_*.sh:
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved. Licensed under CC BY-NC-SA 4.0 (LICENSE).
# Changed: the four scripts merged into one (TASK), the CEM call routed through planners/run_client.py.
#
# One task, one planner, a list of setup seeds: starts the RoboCasa env server, then the official policy_client.py
# through planners/run_client.py (which swaps mpc_utils.cem for PLANNER and logs every planning call). Run it where
# the robo_jepa environment is active, on a GPU machine.
#
#   REPO=<robo_jepa clone> MODELS=<checkpoints> OUT=<outputs> TASK=push SCENE=7 PLANNER=cem \
#       bash scripts/run_task.sh <size> <step> <seed> [seed ...]
#
# MODELS/wm-<size>/ holds cooldown_<size>_<step>.pth.tar, config.json and encoder.pth.tar (README, Setup).
# Every seed listed runs in one client process, against one env server. Results go to OUT/<task>_paper/<TAG>/ (with
# PAPER=0 OUT/<task>/<TAG>/; TAG defaults to the planner and its budget).
#
# TASK (default reach): reach | objreach | obstacle | push, with the settings of the official
# scripts/deployment/examples/reproduce_*.sh. The seed picks the start and the goal; SCENE is the env's scene seed
# (reach, objreach, obstacle; default 0) or the target kitchen (push: 1-10, default 4, as reproduce_push.sh; larger
# values are taken mod 10, 0 = 10). ObjectReach carries OBJECT (default banana).
# PAPER=1 (default): the env settings of the paper's Table 14 where the official scripts differ; PAPER=0: the
# official scripts' settings, which are easier:
#   Reach          start-goal 0.25-0.35 m (script: 0-0.30), a held-out target kitchen (script: a pretraining one)
#   ObjectReach    start-goal 0.11-0.26 m in a held-out target kitchen, [1,2,3,4,5,6,8,9,10][SCENE % 9], scene seed 0
#   ObstacleReach  start-goal 0.25-0.50 m (script: 0.40-0.80), 18 steps (script: 5), obstacle clearance and jitter
#                  0.05 m and the four obstacle classes of obstacle_reach_golden_target.json
#   ObjectPush     unchanged: reproduce_push.sh already matches Table 14
# Either way the predictor runs in fp16 without compiling, not the paper's compiled bf16.
# The CEM settings default to the official ones (CEM_ITERS, STEP_CEM, SAMPLES, NUM_BATCHES, CUTOFF).
set -e
SIZE=$1; STEP=$2; shift 2; SEEDS="$@"
# 1B to 8B: plan in fp16 by default, for speed and memory
case $SIZE in 1b|2b|4b|8b) export PLAN_FP32=${PLAN_FP32:-0} ;; esac
TASK=${TASK:-reach}
[ "$TASK" = push ] && SCENE=${SCENE:-4} || SCENE=${SCENE:-0}
PAPER=${PAPER:-1}
if [ "$PAPER" != 1 ] && [ "$TASK" != push ]; then
  echo "run_task.sh: note: PAPER=$PAPER is the official scripts' easier setting, not the paper's Table 14" >&2
fi
if [ "$TASK" = obstacle ]; then
  ROLLOUT=${ROLLOUT:-5}; EMBODIMENT=${EMBODIMENT:-3}
  TASK_FLAGS="--obstacle_reach_task --reach_clear_radius 1.0 --kitchen_split target"
  if [ "$PAPER" = 1 ]; then
    # the paper-era settings recorded in obstacle_reach_golden_target.json: with the default clearance (0.12) the two
    # sides of the coffee machine are >= 0.51 m apart and no pair fits 0.25-0.50 m; and with the coffee machine alone
    # some kitchens (half width 0.21-0.25 m) still have none, hence its four classes
    TOTAL_STEPS=18
    TASK_FLAGS="$TASK_FLAGS --obstacle_classes StandMixer Blender CoffeeMachine Toaster"
    TASK_FLAGS="$TASK_FLAGS --reach_min_distance 0.25 --reach_max_distance 0.50 --obstacle_clearance_m 0.05 --obstacle_lateral_jitter_std 0.05"
  else
    TOTAL_STEPS=5
    TASK_FLAGS="$TASK_FLAGS --obstacle_classes CoffeeMachine --reach_min_distance 0.40 --reach_max_distance 0.80"
  fi
elif [ "$TASK" = push ]; then
  ROLLOUT=${ROLLOUT:-5}; EMBODIMENT=${EMBODIMENT:-3}; TOTAL_STEPS=18
  K=$((SCENE % 10)); [ $K = 0 ] && K=10  # the target layouts are 1-10
  TASK_FLAGS="--object_push_task --object_push_target_kitchen_id $K --object_push_object_name flourbag001"
  TASK_FLAGS="$TASK_FLAGS --object_push_forward_cone_deg 60 --object_push_clear_radius 1.0"
elif [ "$TASK" = objreach ]; then
  # a scripted top-down grasp at reset, then carry the object to the goal
  ROLLOUT=${ROLLOUT:-1}; EMBODIMENT=${EMBODIMENT:-2}; TOTAL_STEPS=5
  OBJECT=${OBJECT:-banana}
  TASK_FLAGS="--object_reach_task --object_reach_object_name $OBJECT --object_reach_max_distance 0.15"
  TASK_FLAGS="$TASK_FLAGS --object_reach_clear_radius 1.0 --object_reach_max_retries 3"
  OS=$SCENE  # the scene seed, as reproduce_object_reach.sh
  if [ "$PAPER" = 1 ]; then
    # a pinned target kitchen (the golden file's kitchens 1-6, 8-10), with scene seed 0 as the flag's help asks
    KS=(1 2 3 4 5 6 8 9 10); K=${KS[$((SCENE % 9))]}; OS=0
    TASK_FLAGS="$TASK_FLAGS --object_reach_target_kitchen_id $K --object_reach_min_distance 0.11 --object_reach_max_pair_distance 0.26"
  fi
else
  ROLLOUT=${ROLLOUT:-1}; EMBODIMENT=${EMBODIMENT:-2}; TOTAL_STEPS=5
  if [ "$PAPER" = 1 ]; then
    TASK_FLAGS="--reach_task --reach_min_distance 0.25 --reach_max_distance 0.35 --reach_clear_radius 1.0 --kitchen_split target"
  else
    TASK_FLAGS="--reach_task --reach_max_distance 0.30 --reach_clear_radius 1.0"
  fi
fi
# the planners' action domain (planners/core.py, action_domain) depends on the embodiment: the clipped one (2: reach,
# objreach) sees 0.05 m x action_repeat per axis; the state-delta one (3: obstacle, push) passes translation in
# metres, unclipped, so the only bound is the client's maxnorm ball (0.3 below)
export EMBODIMENT
CEM_ITERS=${CEM_ITERS:-15}; STEP_CEM=${STEP_CEM:-10}; SAMPLES=${SAMPLES:-16}; NUM_BATCHES=${NUM_BATCHES:-64}
CUTOFF=${CUTOFF:-20}  # CEM's elite count
# MAXNORM: radius (m) of cem()'s translation ball (the official scripts: 0.3), and of every planner's ball with
# PLAN_BOX=0. On reach and objreach the model sees each axis as clamp(a / action_repeat / 0.05, -1, 1), so beyond
# 0.10 m it cannot tell actions apart while the blocking env executes them in full; MAXNORM=0.1 keeps CEM there.
MAXNORM=${MAXNORM:-0.3}
export PLANNER=${PLANNER:-cem}
case "$PLANNER" in
  cem|cem_box)
    TAG=${TAG:-${PLANNER}_${SAMPLES}x${NUM_BATCHES}_${CEM_ITERS}-${STEP_CEM}}
    ;;
  adam|lbfgs)  # candidates and iterations (planners.py; defaults exported so tag and config.txt name them)
    PLAN_K=${PLAN_K:-8}
    [ "$PLANNER" = lbfgs ] && PLAN_ITERS=${PLAN_ITERS:-10} || PLAN_ITERS=${PLAN_ITERS:-20}
    export PLAN_K PLAN_ITERS
    TAG=${TAG:-${PLANNER}_k${PLAN_K}_it${PLAN_ITERS}}
    ;;
  gn_fd)
    [ "$ROLLOUT" -le 1 ] && _GN_DEF=6 || _GN_DEF=4
    PLAN_GN_ITERS=${PLAN_GN_ITERS:-$_GN_DEF}
    PLAN_FD_MODE=${PLAN_FD_MODE:-central}
    PLAN_FD_STEP=${PLAN_FD_STEP:-0.02}
    export PLAN_GN_ITERS PLAN_FD_MODE PLAN_FD_STEP
    TAG=${TAG:-${PLANNER}_${PLAN_FD_MODE}_it${PLAN_GN_ITERS}}
    ;;
  cem_gn)
    [ "$ROLLOUT" -le 1 ] && _GN_DEF=4 || _GN_DEF=3
    PLAN_PROPOSAL_N=${PLAN_PROPOSAL_N:-64}
    PLAN_TOP_M=${PLAN_TOP_M:-1}
    PLAN_GN_ITERS=${PLAN_GN_ITERS:-$_GN_DEF}
    export PLAN_PROPOSAL_N PLAN_TOP_M PLAN_GN_ITERS
    TAG=${TAG:-${PLANNER}_n${PLAN_PROPOSAL_N}_m${PLAN_TOP_M}_it${PLAN_GN_ITERS}}
    ;;
  cem_lbfgs)
    PLAN_PROPOSAL_N=${PLAN_PROPOSAL_N:-64}
    PLAN_K=${PLAN_K:-4}
    PLAN_ITERS=${PLAN_ITERS:-10}
    export PLAN_PROPOSAL_N PLAN_K PLAN_ITERS
    TAG=${TAG:-${PLANNER}_n${PLAN_PROPOSAL_N}_k${PLAN_K}_it${PLAN_ITERS}}
    ;;
  h_gn)
    TAG=${TAG:-h_gn}
    ;;
  *)
    TAG=${TAG:-${PLANNER}}
    ;;
esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # the repo root
: "${REPO:?set REPO to the robo_jepa clone}" "${MODELS:?set MODELS to the checkpoint folder}" "${OUT:?set OUT}"
SWEEP=$TASK; [ "$PAPER" = 1 ] && SWEEP=${TASK}_paper
RUN=$OUT/$SWEEP/$TAG; mkdir -p "$RUN"
export PLAN_LOG=$RUN/plan_log.jsonl  # one line per planning call (planners.make_planner)
# from the Slurm job id when there is one: jobs that share a node then never pick the same port
PORT=${PORT:-$((10000 + ${SLURM_JOB_ID:-$RANDOM} % 20000))}
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl} CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONPATH="$REPO:$REPO/scripts/deployment:${PYTHONPATH:-}"
export LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=$((PORT + 20000))

SRC=$MODELS/wm-$SIZE
CKPT=/tmp/robojepa_ckpt_${SIZE}_${STEP}_$$; mkdir -p "$CKPT"
ln -sf "$SRC/cooldown_${SIZE}_${STEP}.pth.tar" "$CKPT/world_model.pth.tar"
ln -sf "$SRC/config.json" "$CKPT/config.json"
ln -sf "$SRC/encoder.pth.tar" "$CKPT/encoder.pth.tar"

TASKS=$(mktemp -d /tmp/robojepa_tasks_XXXXXX)  # the client runs every .json in it, in sorted file order
if [ -n "${SETUP_TUPLES:-}" ]; then
  for _tup in $SETUP_TUPLES; do
    IFS=':' read -r _sc _sd _ob <<< "$_tup"
    if [ "$TASK" = push ]; then
      printf '{"init":{"mode":"init","object_push_task_seed":%d},"goal":{"mode":"goal","object_push_task_seed":%d}}' "$_sd" "$_sd" > "$TASKS/ts$_sd.json"
    elif [ "$TASK" = objreach ]; then
      printf '{"init":{"mode":"init","seed":%d,"object_reach_task_seed":%d,"object_reach_object_name":"%s"},"goal":{"mode":"goal","seed":%d,"object_reach_task_seed":%d,"object_reach_object_name":"%s"}}' "$OS" "$_sd" "${_ob:-$OBJECT}" "$OS" "$_sd" "${_ob:-$OBJECT}" > "$TASKS/ts$_sd.json"
    else
      printf '{"init":{"mode":"init","seed":%d,"reach_task_seed":%d},"goal":{"mode":"goal","seed":%d,"reach_task_seed":%d}}' "$_sc" "$_sd" "$_sc" "$_sd" > "$TASKS/ts$_sd.json"
    fi
  done
else
  for s in $SEEDS; do
    if [ "$TASK" = push ]; then
      printf '{"init":{"mode":"init","object_push_task_seed":%d},"goal":{"mode":"goal","object_push_task_seed":%d}}' "$s" "$s" > "$TASKS/ts$s.json"
    elif [ "$TASK" = objreach ]; then
      printf '{"init":{"mode":"init","seed":%d,"object_reach_task_seed":%d,"object_reach_object_name":"%s"},"goal":{"mode":"goal","seed":%d,"object_reach_task_seed":%d,"object_reach_object_name":"%s"}}' "$OS" "$s" "$OBJECT" "$OS" "$s" "$OBJECT" > "$TASKS/ts$s.json"
    else
      printf '{"init":{"mode":"init","seed":%d,"reach_task_seed":%d},"goal":{"mode":"goal","seed":%d,"reach_task_seed":%d}}' "$SCENE" "$s" "$SCENE" "$s" > "$TASKS/ts$s.json"
    fi
  done
fi
export TASK_DIR=$TASKS  # planners.make_planner: which seed each planning call belongs to
VIEW_W=${VIEW_W:-0.5,0.5}  # the cost's weights of the left and the wrist camera
{ echo "seeds=$SEEDS task=$TASK paper=$PAPER steps=$TOTAL_STEPS scene=$SCENE env_flags=$TASK_FLAGS"
  echo "embodiment=$EMBODIMENT size=$SIZE step=$STEP rollout=$ROLLOUT cem=$CEM_ITERS/$STEP_CEM samples=$SAMPLES x $NUM_BATCHES cutoff=$CUTOFF maxnorm=$MAXNORM"
  env | grep -E '^(PLANNER|PLAN_[A-Z0-9_]+|MPPI_[A-Z0-9_]+|GN_[A-Z0-9_]+|GD_[A-Z0-9_]+|CMA_[A-Z0-9_]+)=' | sort
  echo "VIEW_W=$VIEW_W"; } >> "$RUN/config.txt"

# as the official scripts: the reach tasks pass their scene seed and a placeholder inner task, ObjectReach its scene
# seed (0 with PAPER=1), push scene seed 0 (its kitchen is pinned by --object_push_target_kitchen_id)
SCENE_FLAGS="--seed $SCENE --task_name CloseStandMixerHead --reach_task_seed $SCENE"
[ "$TASK" = push ] && SCENE_FLAGS="--seed 0"
[ "$TASK" = objreach ] && SCENE_FLAGS="--seed $OS --task_name ObjectReachKitchen --object_reach_task_seed $OS"
cd "$REPO"
python scripts/deployment/robots/robocasa/robot_env_server.py \
  --port "$PORT" --camera_names robot0_agentview_left robot0_eye_in_hand \
  --camera_width 320 --camera_height 240 --robot PandaOmron --chunk_size 4 \
  --wm_embodiment franka_omron_state_delta $SCENE_FLAGS --blocking_control \
  --blocking_pos_tol 0.001 --blocking_max_steps 200 \
  $TASK_FLAGS > "$RUN/env_server.log" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
if [ "${FAST_SERVER_WAIT:-0}" = "1" ]; then
  python -c "
import socket, time, sys
for _ in range(90):
    s = socket.socket()
    try:
        s.connect(('127.0.0.1', int('$PORT')))
        s.close()
        time.sleep(2)
        sys.exit(0)
    except OSError:
        s.close()
        time.sleep(1)
sys.exit(1)
" || true
else
  sleep 45
fi
kill -0 $SERVER 2>/dev/null || { echo "env server died, see $RUN/env_server.log"; tail -20 "$RUN/env_server.log"; exit 1; }

echo "== $TAG: planner=$PLANNER cem=$CEM_ITERS/$STEP_CEM samples=$SAMPLES x $NUM_BATCHES cutoff=$CUTOFF seeds=$SEEDS"
python "$HERE/planners/run_client.py" \
  --checkpoint_path "$CKPT" --host localhost --port "$PORT" \
  --embed_dim 1664 --image_size 240 320 --use_cameras 0 1 --camera_id 0 2 \
  --embodiment_id $EMBODIMENT --task_path "$TASKS" --episodes 1 --init_ep 0 \
  --total_steps $TOTAL_STEPS --rollout $ROLLOUT --cem $CEM_ITERS --step_cem $STEP_CEM --cutoff $CUTOFF \
  --samples $SAMPLES --num_batches $NUM_BATCHES --maxnorm $MAXNORM --maxgripper 0.99 \
  --robot_init_std 0.3 --gripper_init_std 0.8 \
  --momentum_std 0.70 --momentum_mean_gripper 0.15 --momentum_std_gripper 0.45 \
  --execution_prefix 1 --closed_loop_context_len 2 --gamma 0.99 \
  --translation_only --use_cache --load_compiled false --action_substeps 1 \
  --bypass_input --view_weights ${VIEW_W//,/ } \
  --output_filename "$RUN/ep"
