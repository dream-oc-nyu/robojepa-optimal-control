#!/bin/bash
#SBATCH --job-name=rj_prep_models
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
set -euo pipefail

ROOT=/scratch/ask9184/robojepa-final
OLD_MODELS=/scratch/ask9184/robojepa-burst/assets-fdda799c8aabef60/models
OLD_VJEPA=/scratch/ask9184/robojepa-burst/pilot-027296f08f6330d0/vendor/vjepa2

mkdir -p "$ROOT/models" "$ROOT/code" "$ROOT/logs" "$ROOT/outputs" "$ROOT/cache/torch/hub" "$ROOT/cache/inductor" "$ROOT/tmp"

# 1. Unpack our final-report planners/scripts/setups
if [ -f "$ROOT/code_final.tar.gz" ]; then
  tar -xzf "$ROOT/code_final.tar.gz" -C "$ROOT/code"
fi

# 2. Clone facebookresearch/robo_jepa at pinned commit f93106f
if [ ! -d "$ROOT/robo_jepa/.git" ]; then
  git clone https://github.com/facebookresearch/robo_jepa.git "$ROOT/robo_jepa"
fi
git -C "$ROOT/robo_jepa" fetch --all --tags || true
git -C "$ROOT/robo_jepa" checkout f93106f

# 3. Seed offline torch.hub cache for facebookresearch/vjepa2
if [ -d "$OLD_VJEPA" ] && [ ! -e "$ROOT/cache/torch/hub/facebookresearch_vjepa2_main" ]; then
  ln -s "$OLD_VJEPA" "$ROOT/cache/torch/hub/facebookresearch_vjepa2_main"
fi

# 4. Symlink existing 30GB encoder & 22M/50M/100M checkpoints
ln -sf "$OLD_MODELS/vjepa2_1_vitG_384.pt" "$ROOT/models/vjepa2_1_vitG_384.pt"

for pair in "22m:150k" "50m:120k" "100m:150k"; do
  sz="${pair%%:*}"; st="${pair##*:}"
  mkdir -p "$ROOT/models/wm-$sz"
  ln -sf "$OLD_MODELS/wm-$sz/cooldown_${sz}_${st}.pth.tar" "$ROOT/models/wm-$sz/cooldown_${sz}_${st}.pth.tar"
  ln -sf "$ROOT/robo_jepa/configs/released/wm-$sz/config.json" "$ROOT/models/wm-$sz/config.json"
  ln -sf "$ROOT/models/vjepa2_1_vitG_384.pt" "$ROOT/models/wm-$sz/encoder.pth.tar"
done

# 5. Download 300M, 1B, and 2B checkpoints in parallel from official Meta URLs
dl_ckpt() {
  local sz=$1 st=$2
  local dir="$ROOT/models/wm-$sz"
  local dst="$dir/cooldown_${sz}_${st}.pth.tar"
  local url="https://dl.fbaipublicfiles.com/robojepa/wm/wm-${sz}/cooldown_${sz}_${st}.pth.tar"
  mkdir -p "$dir"
  echo "[prep_models] Downloading $url -> $dst"
  curl -fsSL --retry 4 --retry-delay 5 -C - -o "$dst.part" "$url"
  mv -f "$dst.part" "$dst"
  ln -sf "$ROOT/robo_jepa/configs/released/wm-$sz/config.json" "$dir/config.json"
  ln -sf "$ROOT/models/vjepa2_1_vitG_384.pt" "$dir/encoder.pth.tar"
  ls -lh "$dst"
}

dl_ckpt 300m 300k &
PID1=$!
dl_ckpt 1b 300k &
PID2=$!
dl_ckpt 2b 450k &
PID3=$!

wait "$PID1" "$PID2" "$PID3"

echo "[prep_models] All models staged:"
ls -lh "$ROOT/models"/wm-*/cooldown_*.pth.tar
date -Is > "$ROOT/MODELS_READY"
echo "[prep_models] DONE"
