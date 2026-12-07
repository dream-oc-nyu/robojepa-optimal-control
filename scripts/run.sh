#!/bin/bash
# One planner preset on one task over a list of setups, the same command for every planner:
#
#   REPO=<robo_jepa clone> MODELS=<checkpoints> OUT=<outputs> bash scripts/run.sh <task> <preset> <size> <step> [setups]
#   e.g. bash scripts/run.sh obstacle gn_smooth 300m 300k
#
# task: reach | objreach | obstacle | push. preset: a line of scripts/presets.sh. setups: a file of "scene seed [object]"
# lines (default setups/<task>.txt). Always the paper's env settings (PAPER=1). Each (scene, object) group of setups
# is one call of scripts/run_task.sh; all of them write to OUT/<task>_paper/<preset>_<size>/ (TAG overrides the name;
# PART=a appends _a, for one list split over several jobs: pool them with summarize.py's "+").
# SHARD=i/n: every n-th setup from the i-th, into <name>_shard<i>of<n>; i = 1 ... n cover the list once.
# DRY=1 prints the run_task.sh calls instead of running them.
set -e
[ $# -ge 4 ] || { sed -n '2,12p' "$0"; exit 1; }
TASK=$1; PRESET=$2; SIZE=$3; STEP=$4
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SETUPS=${5:-$HERE/setups/$TASK.txt}
SHARD_I=1; SHARD_N=1
if [ -n "${SHARD:-}" ]; then
  [[ "$SHARD" =~ ^([0-9]+)/([0-9]+)$ ]] && SHARD_I=${BASH_REMATCH[1]} SHARD_N=${BASH_REMATCH[2]} \
    && [ "$SHARD_I" -ge 1 ] && [ "$SHARD_I" -le "$SHARD_N" ] || { echo "SHARD must be i/n with 1 <= i <= n"; exit 1; }
fi
source "$HERE/scripts/presets.sh"
preset "$PRESET" "$TASK"
_TR=; [ "${PLAN_TR:-0}" = 1 ] && _TR=_tr${PLAN_TR_R0:+_r$PLAN_TR_R0}  # trust-radius runs (planners.Feedback)
TAG=${TAG:-${PRESET}${SEARCH:+_$SEARCH}${_TR}_${SIZE}${PART:+_$PART}}
[ -z "${SHARD:-}" ] || TAG=${TAG}_shard${SHARD_I}of${SHARD_N}
export TASK PAPER=1 TAG
export FAST_SERVER_WAIT=${FAST_SERVER_WAIT:-1}  # start as soon as the env server answers, not after 45 s

# the groups in file order: "scene object" -> its seeds. A group that fails is reported and the rest still run.
FAILED=""
while IFS='|' read -r KEY SEEDS; do
  read -r SCENE OBJECT <<< "$KEY"
  if [ "${DRY:-0}" = 1 ]; then
    echo "TASK=$TASK PAPER=1 SCENE=$SCENE${OBJECT:+ OBJECT=$OBJECT} TAG=$TAG bash scripts/run_task.sh $SIZE $STEP$SEEDS"
  else
    SCENE=$SCENE OBJECT=$OBJECT bash "$HERE/scripts/run_task.sh" "$SIZE" "$STEP" $SEEDS || FAILED="$FAILED$SEEDS"
  fi
done < <(grep -v '^\s*\(#\|$\)' "$SETUPS" | awk -v i="$SHARD_I" -v n="$SHARD_N" '(NR - 1) % n == i - 1' \
  | awk '{k = $1 " " $3; if (!(k in s)) o[n++] = k; s[k] = s[k] " " $2}
  END {for (i = 0; i < n; i++) print o[i] "|" s[o[i]]}')
[ -z "$FAILED" ] || { echo "failed setups:$FAILED"; exit 1; }
