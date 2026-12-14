#!/bin/bash
#SBATCH --job-name=final_cpu
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/ask9184/robojepa-final/logs/final_cpu_%j.out
#SBATCH --error=/scratch/ask9184/robojepa-final/logs/final_cpu_%j.err
set -euo pipefail
ROOT=/scratch/ask9184/robojepa-final
SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif

singularity exec --bind /scratch:/scratch "$SIF" bash -c "
  set -eo pipefail
  source $ROOT/env_burst.sh
  cd $ROOT/code
  python scripts/analyze_final_results.py \
    --root $ROOT/outputs/wave2_a100_fp16 \
    --out-dir $ROOT/outputs/wave2_a100_fp16/analysis_final
  python scripts/analyze_effai_telemetry.py \
    --profiles rtx8000_fp16=$ROOT/outputs/wave0_rtx8000_fp16/batch_profile.json \
               a100_fp16_o1=$ROOT/outputs/wave0_a100_fp16_all8/batch_profile.json \
    --telemetry-dirs wave2_a100=$ROOT/logs \
                     effai_ablation=$ROOT/outputs/effai_closedloop_ablation_a100 \
                     wave0_4b=$ROOT/outputs/wave0_a100_fp16_4b \
                     wave0_8b=$ROOT/outputs/wave0_a100_fp16_8b \
                     wave1_4b=$ROOT/outputs/wave1_h1_wrist_4b8b \
                     wave1_8b=$ROOT/outputs/wave1_h1_wrist_8b \
    --suite-summary $ROOT/outputs/wave2_a100_fp16/analysis_final/summary_metrics.csv \
    --suite-root $ROOT/outputs/wave2_a100_fp16 \
    --out-dir $ROOT/outputs/effai_analysis_final
"
