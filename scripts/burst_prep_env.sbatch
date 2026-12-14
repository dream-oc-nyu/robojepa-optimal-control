#!/bin/bash
#SBATCH --job-name=rj_prep_env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH --time=02:00:00
set -euo pipefail

ROOT=/scratch/ask9184/robojepa-final
CONDA_ROOT=/scratch/ask9184/robojepa-burst/pilot-027296f08f6330d0/env/miniforge3
ENV_PREFIX="$ROOT/env/robo_jepa"
CACHE="$ROOT/cache"
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif

mkdir -p "$ROOT/env" "$CACHE/conda_pkgs" "$CACHE/pip" "$CACHE/xdg" "$ROOT/home" "$ROOT/tmp"

# Wait up to 5 minutes for prep_models to finish cloning robo_jepa at f93106f, else clone directly
for _ in $(seq 1 60); do
  [ -f "$ROOT/robo_jepa/environment.yml" ] && break
  sleep 5
done
if [ ! -f "$ROOT/robo_jepa/environment.yml" ]; then
  git clone https://github.com/facebookresearch/robo_jepa.git "$ROOT/robo_jepa_envclone"
  git -C "$ROOT/robo_jepa_envclone" checkout f93106f
  REPO_SRC="$ROOT/robo_jepa_envclone"
else
  REPO_SRC="$ROOT/robo_jepa"
fi

echo "[prep_env] Building RoboJEPA + RoboCasa365 conda env at $ENV_PREFIX using $SIF"
singularity exec --bind /scratch:/scratch "$SIF" bash -c "
  set -euo pipefail
  export HOME='$ROOT/home'
  export TMPDIR='$ROOT/tmp'
  export SCRATCH='$ROOT'
  export CONDA_ROOT='$CONDA_ROOT'
  export ENV_PREFIX='$ENV_PREFIX'
  export CACHE='$CACHE'
  export ROBOCASA_ASSETS=1
  bash '$REPO_SRC/scripts/setup_env.sh'
  # Ensure matplotlib + scipy + pytest are present (already in environment.yml, verify)
  '$ENV_PREFIX/bin/python' -c 'import torch, robocasa, robosuite, mujoco, matplotlib, scipy, zmq; print(\"ALL_IMPORTS_OK\", torch.__version__, mujoco.__version__)'
"

# Write a clean reusable env_burst.sh for all GPU jobs
cat > "$ROOT/env_burst.sh" <<'ENVEOF'
export ROOT=/scratch/ask9184/robojepa-final
export REPO="$ROOT/robo_jepa"
export MODELS="$ROOT/models"
export OUT="$ROOT/outputs"
export HOME="$ROOT/home"
export TMPDIR="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export TORCH_HOME="$ROOT/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export MPLCONFIGDIR="$ROOT/tmp/mpl"
export PATH="$ROOT/env/robo_jepa/bin:$PATH"
export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR" "$OUT" "$TORCHINDUCTOR_CACHE_DIR"
ENVEOF

date -Is > "$ROOT/ENV_READY"
echo "[prep_env] DONE"
