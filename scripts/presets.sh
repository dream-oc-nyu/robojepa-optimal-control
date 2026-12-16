# The planner settings scripts/run.sh compares, one preset per line. Sourced by run.sh: `preset <name> <task>` exports
# the variables of scripts/run_task.sh and planners/planners.py. To add a planner, add a line.
#
# Every planner on a task searches the same set per step: the per-axis box [-0.10, 0.10] on reach and objreach (what
# the model sees: 0.05 m per world-model step, 2 steps per action); on obstacle and push, whose steps reach the model
# unclipped, the client's maxnorm ball (radius 0.3), the default of every planner there (PLAN_BOX unset).
# SEARCH=ball: on reach and objreach every planner, CEM included, searches the l2 ball of radius 0.10 per step instead
# (the largest ball inside that box; MAXNORM=0.10 for cem(), PLAN_BOX=0 for the others); obstacle and push unchanged.
# Run folders then carry _ball in their name.
# PLAN_CHUNK: what fits a 48 GB GPU with the 300M (a set PLAN_CHUNK wins).

preset() {
  local chunk=16
  case $2 in
    reach|objreach)
      if [ "${SEARCH:-box}" = ball ]; then export PLAN_BOX=0 MAXNORM=0.10; else export PLAN_BOX=0.10; fi
      chunk=8 ;;
    obstacle|push)  unset PLAN_BOX ;;
    *) echo "unknown task $2" >&2; return 1 ;;
  esac
  [ "$1" != cmaes ] || chunk=8
  case ${SIZE:-} in 1b|2b|4b) chunk=4 ;; 8b) chunk=2 ;; esac  # 1B to 8B: fit a 48 GB GPU
  export PLAN_CHUNK=${PLAN_CHUNK:-$chunk}
  case $1 in
    cem1024)   export PLANNER=cem SAMPLES=16 NUM_BATCHES=64 CEM_ITERS=15 STEP_CEM=10 CUTOFF=20 ;;  # the paper's CEM
    cem32)     export PLANNER=cem SAMPLES=32 NUM_BATCHES=1 CEM_ITERS=15 STEP_CEM=10 CUTOFF=4 ;;
    mppi)      export PLANNER=mppi MPPI_SAMPLES=32 MPPI_ITERS=10 MPPI_SIGMA=0.20 ;;
    cmaes)     export PLANNER=cmaes CMA_SAMPLES=32 CMA_ITERS=10 CMA_SIGMA=0.10 ;;
    gd)        export PLANNER=gd GD_ITERS=10 GD_LR=0.3 GD_EPS=0.01 ;;
    gd_smooth) export PLANNER=gd GD_ITERS=10 GD_LR=0.3 GD_SIGMA=0.20 GD_SAMPLES=32 GD_SIGMA_DECAY=0.7 ;;
    gn)        export PLANNER=gn GN_ITERS=10 GN_EPS=0.01 ;;
    gn_smooth) export PLANNER=gn GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 ;;
    gn_smooth_s0.07) export PLANNER=gn GN_ITERS=10 GN_SIGMA=0.07 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 ;;  # sigma ~ 2/3 of the 0.10 ball
    adam)      export PLANNER=adam ;;   # run_task.sh's defaults
    lbfgs)     export PLANNER=lbfgs ;;  # run_task.sh's defaults
    ray_gn)    export PLANNER=gn_fd  # reach/objreach: run_task.sh's defaults (central, 0.02, 6 iterations)
               case $2 in  # obstacle/push (H=5): the README's settings, as run_h200_scaleup.sh runs them
                 obstacle|push) export PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 PLAN_GN_ITERS=4 PLAN_MAX_ROLLOUTS=140 ;;
               esac ;;
    gn_smooth_patch) export PLANNER=gn GN_ITERS=10 GN_SIGMA=0.20 GN_SAMPLES=32 GN_SIGMA_DECAY=0.7 PLAN_PATCH_POW=4 ;;
    *) echo "unknown preset $1" >&2; return 1 ;;
  esac
}
