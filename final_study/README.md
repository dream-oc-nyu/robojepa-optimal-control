# RoboJEPA Optimal Control — Final Study Results & Report Hub (`22M–8B`, A100-40GB)

**Authors:** Ashesh Kaji, Siddharth Nilol, Mingyuan Yan, Jetasri Gupta, and Yazan Matarweh  
**Course:** ROB-GY 6323 (Optimal Control and Reinforcement Learning, NYU)  
**Corpus:** **2,843 homogeneous A100-SXM4-40GB closed-loop episodes** (`2,563` main benchmark + `280` 4-stage CEM systems ablation), **134 single-call cross-hardware batch roofline points** (`22M–8B` A100 + `22M–1B` RTX 8000), **4-scale offline `H=1` probes** (`300M–8B`, `n=20` stratified), and **222 1 Hz `nvidia-smi` power/VRAM telemetry logs** (`1.34M GPU-s`, `249.8 MJ`).

---

## Quick Navigation

| Artifact | Path | What It Contains |
|---|---|---|
| **Final Report (PDF)** | [`report/final_report.pdf`](report/final_report.pdf) | Camera-ready 8-page IEEE report (audited 1-to-1 against all CSV/JSON receipts) |
| **Overleaf Source Bundle** | [`report/final_report.tex`](report/final_report.tex) | Self-contained LaTeX + `IEEEtran.cls` + `report/figures/fig{1..4}_*.pdf` (verified standalone compile) |
| **Main Closed-Loop Tables** | [`data/final_analysis/summary_metrics.csv`](data/final_analysis/summary_metrics.csv) | All 135 planner-task-scale runs (`2,563` episodes) with bootstrap CIs, steady-state time, VRAM, rollouts |
| **Paired Wilcoxon + Holm Stats** | [`data/final_analysis/pairwise_stats.json`](data/final_analysis/pairwise_stats.json) | All `1,752` paired comparisons across exact `(scene, seed[, object])` intersections |
| **Seed & Path Provenance** | [`data/final_analysis/claim_receipts.json`](data/final_analysis/claim_receipts.json) | Exact setup-tuple provenance for every reported run |
| **Hardware, Power & Energy** | [`data/final_effai/effai_pareto_table.csv`](data/final_effai/effai_pareto_table.csv) | Per-run Watts, Joules/ep, mJ/rollout, Peak VRAM, Pareto flags + [`effai_hardware_table.csv`](data/final_effai/effai_hardware_table.csv) |
| **4-Stage CEM Systems Ablation** | [`data/effai_4stage/summary_metrics.csv`](data/effai_4stage/summary_metrics.csv) | `280` episodes exposing the upstream `gc.collect()` naive-compile regression and `cem_roofline` fix |
| **Single-Call Batch Roofline** | [`data/wave0_roofline/a100_fp16_all8_batch_profile.json`](data/wave0_roofline/a100_fp16_all8_batch_profile.json) | `B in [1, 1024]` compiled `O(1)` vs. eager across all 8 scales (`22M–8B`) + RTX 8000 (`22M–1B`) |
| **Offline `H=1` Contraction Probes** | [`data/wave1_h1_probe/`](data/wave1_h1_probe/) | `300M`, `1B`, `4B`, `8B` (`n=20` stratified) predictor vs. real ViT-G anti-goal & clip-wall measurements |

---

## Core Findings (Addressing All 6 Preliminary Report 2 Feedback Items)

Our controlled study shows that frozen world-model planning is governed by **three separable laws — step geometry, GPU batch saturation, and predictor faithfulness**:

1. **Super-unit ray extrapolation is the causal key to second-order convergence (`Reach 300M`, `n=20`):**
   - Classical `GN+Armijo` ($\alpha \le 1$) and Nocedal–Wright `GN+TR` both **collapse at `0.177`** (`24.5 cm` error).
   - Unlocking sequential super-unit steps (`GN+SeqLS`, `1–16×`) jumps **`+0.718` to `0.895`** (`p_Holm = 0.015`).
   - Parallel **`Ray-GN`** ranks **#1 across all 18 evaluated planners at `0.980`** (`0.59 cm`, `290` rollouts, `85.6%` of accepted steps picking $\alpha \ge 4$), matching `56.3k`-rollout `CEM-Official` (`0.926`, `p_raw = 0.452`) at **`194×` fewer rollouts, `75×` faster steady-state time (`12.4 s` vs. `931.3 s`), `3.2×` less VRAM (`5.7` vs. `18.4 GB`), and `45.7×` less measured GPU energy (`2.82` vs. `128.8 kJ`)**.
2. **Wall-clock advantage over light sampling follows the Hardware Saturation Crossover Law (`22M–8B`):**
   - Fixing upstream `mpc_utils.cem` (removing per-batch `gc.collect()`, which caused naive `torch.compile` to run **`1.14×–4.65×` slower than eager**, and repeating KV caches in HBM2e) plus uniform `O(1)` KV compilation makes roofline `CEM-128` faster in steady-state wall clock on unsaturated **`22M–1B`** models (`3.6–19.2 s` vs. `5.0–22.4 s`, trading away `16–24` reward points on `4/5` scales except `50M`).
   - Every scale doubling from `1B → 8B` halves the 40 GB OOM ceiling (`B = 128 → 64 → 32 → 16`) and collapses `H=1` batching gain from **`9.6×` (`22M`) to `2.9×` (`8B`)**. From **`2B` through `8B`**, `Ray-GN` crosses over and beats even roofline `CEM-128` in **both accuracy and raw steady-state wall clock** (`1.43×–1.76×` faster on `Reach`; `1.65×–1.88×` faster on `ObjectReach`).
3. **Action clipping and predictor smoothing define clear faithfulness boundaries (`300M–8B`):**
   - Restricting search to the unclipped `ρ = 0.10 m` ball rescues `L-BFGS` (`+0.324` compiled on `300M`; `+0.715` eager on `n=11` paired `1B ObjectReach`; `1B` backward compile exceeds `20 min`, so `1B L-BFGS` ran eager `fp16`).
   - Offline `H=1` probes (`n=20`) isolate predictor-only anti-goal contraction (`50–95%` on `Reach` vs. `0%` in real ViT-G at `10–30 cm`) and the direct `±10 cm` clip-wall plateau across all four scales. Scaling `300M → 8B` cuts `10 cm` contraction **`5×` on `ObjectReach`** (`50% → 10%`), driving `Ray-GN+Patch` to **`0.831` (`4B`) and `0.801` (`8B`)** vs. `0.376–0.488` for `CEM-128` (`p_Holm < 1e-3`).
4. **Cost geometry must match task geometry (honest scope boundaries):**
   - Patch weighting degrades whole-arm `Reach` (`22M–2B` vs. `ρ = 0.30`) yet drives small-object `ObjectReach`.
   - On non-convex multi-step `H=5` `ObstacleReach` (`1B–8B`), wide Gaussian smoothing (`Smooth-GN`: `0.664` at `1B`, `Smooth+Patch`: `0.746` at `300M`) and sampling (`0.444–0.503`) outperform local `Ray-GN+Patch` (`0.262–0.408`).
   - On `H=5` `ObjectPush`, `300M–1B` stall near floor (`0.002–0.103`), while `4B`/`8B` unlock the first substantive pushing (`0.194` `4B CEM-128 V0 [n=10]`; `0.226` `8B Ray-GN+Patch [n=11]`, narrowing to `0.178 vs. 0.149` on `n=10` paired, `p_raw = 0.91`).

---

## Reproducing Figures, Report, and Unit Tests

```bash
# 1. Run all 67 CPU unit tests (classical GN, 3D Grid, O(1) KV compile, roofline CEM, analysis & EffAI telemetry)
pytest tests/test_classical_gn.py tests/test_effai_telemetry.py tests/test_final_suite_and_analysis.py tests/test_grid_oracle.py tests/test_wave0_infra.py

# 2. Regenerate all 4 IEEE figures directly from final_study/data/
python scripts/make_final_figures.py \
  --w2-csv final_study/data/final_analysis/summary_metrics.csv \
  --effai-csv final_study/data/effai_4stage/summary_metrics.csv \
  --wave0-a100 final_study/data/wave0_roofline/a100_fp16_all8_batch_profile.json \
  --wave0-rtx final_study/data/wave0_roofline/rtx8000_fp16_batch_profile.json \
  --wave1-csvs final_study/data/wave1_h1_probe/h1_wrist_probe_summary_300m_1b.csv \
               final_study/data/wave1_h1_probe/h1_wrist_probe_summary_4b.csv \
               final_study/data/wave1_h1_probe/h1_wrist_probe_summary_8b.csv \
  --out-dir final_study/report/figures

# 3. Rebuild final_report.pdf cleanly
(cd final_study/report && pdflatex final_report.tex && pdflatex final_report.tex)
```
