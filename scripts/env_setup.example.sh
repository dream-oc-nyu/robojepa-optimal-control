# ENV_SETUP template for scripts/submit_all.sh: copy to scripts/env_setup.sh (ignored by git) and edit.
# The paths are the defaults of robo_jepa's scripts/setup_env.sh (Setup, step 1).

: "${SCRATCH:?set SCRATCH as when you ran robo_jepa/scripts/setup_env.sh}"
source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCH/miniforge3/envs/robo_jepa"

export REPO=$SCRATCH/robo_jepa   # facebookresearch/robo_jepa at f93106f
export MODELS=$SCRATCH/models    # holds wm-<size>/
export OUT=$SCRATCH/outputs

# A container instead of conda: drop the two conda lines and define run_in_env, e.g.
# run_in_env() {
#   singularity exec --nv -B /scratch "$HOME/cuda.sif" bash -c \
#     'source "$SCRATCH/miniforge3/etc/profile.d/conda.sh" && conda activate "$SCRATCH/miniforge3/envs/robo_jepa" && "$@"' _ "$@"
# }
