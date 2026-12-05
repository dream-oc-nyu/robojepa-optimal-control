# ENV_SETUP template for scripts/submit_all.sh: copy to scripts/env_setup.sh (ignored by git) and edit.

eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"
conda activate robo_jepa

export REPO=$HOME/robo_jepa      # facebookresearch/robo_jepa at f93106f
export MODELS=$HOME/checkpoints  # holds wm-<size>/
export OUT=$HOME/outputs

# A container instead of conda: drop the two conda lines and define run_in_env, e.g.
# run_in_env() {
#   singularity exec --nv -B /scratch "$HOME/cuda.sif" bash -c \
#     'source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate robo_jepa && "$@"' _ "$@"
# }
