#!/bin/bash
# Every task's setups as Slurm jobs, one shard (scripts/run.sh with SHARD=i/n) per job. See README, "Run the full
# comparison".
#
#   ENV_SETUP=<file> bash scripts/submit_all.sh <size> <step> <preset> [preset ...]
#
# Options: TASKS, PER_JOB_<task>, SHARDS="3 7", DRY=1, CHECK=1 (done / missing). Cluster: SBATCH_ACCOUNT,
# SBATCH_PARTITION, SBATCH_TIMELIMIT (default 04:00:00), SBATCH_GRES (default gpu:1), SBATCH_ARGS.
set -e
[ $# -ge 3 ] || { sed -n '2,8p' "$0"; exit 1; }
SIZE=$1; STEP=$2; shift 2; PRESETS="$*"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TASKS=${TASKS:-reach objreach obstacle push}
[ -n "${ENV_SETUP:-}" ] && [ -f "$ENV_SETUP" ] || { echo "set ENV_SETUP to your environment file (scripts/env_setup.example.sh)"; exit 1; }
ENV_SETUP=$(cd "$(dirname "$ENV_SETUP")" && pwd)/$(basename "$ENV_SETUP")
unset TAG PART SHARD

per_job() {  # fits a 4 h job; a budget-ladder preset (<planner>_r<B>) above 128 rollouts per call gets B/128 times fewer
  local var=PER_JOB_$2
  if [ -n "${!var:-}" ]; then echo "${!var}"; return; fi
  case $1 in grid) per_job cem_r375 "$2"; return ;; grid_fine) per_job cem_r1458 "$2"; return ;; esac  # same rollouts
  local b=${1##*_r} n
  if [[ $1 =~ _r[0-9]+$ ]] && [ "$b" -gt 128 ]; then
    n=$(per_job "${1%_r*}" "$2")
    n=$(( n * 128 / b )); echo $(( n > 1 ? n : 1 )); return
  fi
  if [ "$1" = cem1024 ]; then
    case $2 in reach|objreach) echo 6 ;; *) echo 1 ;; esac
  else
    case $SIZE in  # larger predictors plan more slowly, so fewer setups per job
      1b)    case $2 in reach) echo 20 ;; objreach) echo 10 ;; *) echo 3 ;; esac ;;
      2b|4b) case $2 in reach) echo 12 ;; objreach) echo 6 ;; *) echo 2 ;; esac ;;
      8b)    case $2 in reach) echo 4 ;; objreach) echo 2 ;; *) echo 1 ;; esac ;;
      *)     case $2 in reach) echo 40 ;; objreach) echo 20 ;; obstacle) echo 4 ;; push) echo 5 ;; esac ;;
    esac
  fi
}
setups() { grep -v '^\s*\(#\|$\)' "$HERE/setups/$1.txt" | awk '{print $2}'; }
nshards() { local total; total=$(setups "$2" | wc -l); local per; per=$(per_job "$1" "$2"); echo $(( (total + per - 1) / per )); }
shard_setups() { setups "$1" | awk -v i="$2" -v n="$3" '(NR - 1) % n == i - 1'; }  # as run.sh

if [ "${CHECK:-0}" = 1 ]; then
  source "$ENV_SETUP"
  : "${OUT:?ENV_SETUP must export OUT}"
  for preset in $PRESETS; do
    for task in $TASKS; do
      _TR=; [ "${PLAN_TR:-0}" = 1 ] && _TR=_tr${PLAN_TR_R0:+_r$PLAN_TR_R0}  # as run.sh names trust-radius runs
      dirs=$(cd "$OUT/${task}_paper" 2>/dev/null && ls -d ${preset}${SEARCH:+_$SEARCH}${_TR}_${SIZE}_shard*of* 2>/dev/null || true)
      done_seeds=$(for d in $dirs; do ls "$OUT/${task}_paper/$d" | sed -n 's/^ep_ts\([0-9]*\)_0\.npz$/\1/p'; done | sort -u)
      missing=$(comm -23 <(setups "$task" | sort -u) <(echo "$done_seeds" | grep . | sort -u) | sort -n)
      total=$(setups "$task" | wc -l)
      ndone=$(echo "$done_seeds" | grep -c . || true)
      echo "$task $preset: $ndone of $total setups${missing:+, missing: $(echo $missing)}"
      if [ -n "$missing" ]; then
        n=$(nshards "$preset" "$task"); todo=""
        for i in $(seq 1 "$n"); do
          [ -z "$(comm -12 <(shard_setups "$task" "$i" "$n" | sort -u) <(echo "$missing" | sort -u))" ] || todo="$todo $i"
        done
        echo "  rerun: SHARDS=\"${todo# }\" TASKS=$task bash scripts/submit_all.sh $SIZE $STEP $preset"
      fi
      [ -z "$dirs" ] || echo "  pool:  METRIC=final python planners/summarize.py closed $OUT/${task}_paper $(echo $dirs | tr ' ' '+')"
    done
  done
  exit 0
fi

export SBATCH_TIMELIMIT=${SBATCH_TIMELIMIT:-04:00:00} SBATCH_GRES=${SBATCH_GRES:-gpu:1}
export ENV_SETUP RJ_ROOT=$HERE
mkdir -p "$HERE/slurm_logs"
for preset in $PRESETS; do
  for task in $TASKS; do
    n=$(nshards "$preset" "$task")
    if { [ "$preset" = cem1024 ] || [ "$SIZE" = 8b ]; } && { [ "$task" = obstacle ] || [ "$task" = push ]; }; then
      echo "note: one $task episode of $preset at $SIZE may take over 4 h; raise SBATCH_TIMELIMIT where the cluster allows" >&2
    fi
    for i in ${SHARDS:-$(seq 1 "$n")}; do
      [ "$i" -ge 1 ] && [ "$i" -le "$n" ] || { echo "shard $i: $task has shards 1-$n"; exit 1; }
      name=rj_${task}_${preset}_${i}of${n}
      cmd=(sbatch --job-name="$name" --output="$HERE/slurm_logs/%x_%j.log" ${SBATCH_ARGS:-}
           "$HERE/scripts/slurm_job.sh" "$task" "$preset" "$SIZE" "$STEP")
      if [ "${DRY:-0}" = 1 ]; then
        echo "SHARD=$i/$n ${cmd[*]}"
      else
        SHARD=$i/$n "${cmd[@]}"
      fi
    done
  done
done
