# Reproduction Guide

Every result in [`findings/README.md`](README.md) and [`findings/reports/prelim_report_2.pdf`](reports/prelim_report_2.pdf) can be reproduced with the commands below using the shared four-task runner (`scripts/run_task.sh`).

---

## 0. Environment Setup

```bash
export REPO=/path/to/robo_jepa          # official facebookresearch/robo_jepa clone
export MODELS=/path/to/checkpoints      # contains wm-22m/, wm-100m/, wm-300m/, wm-1b/
export OUT=/path/to/outputs             # output directory for .npz + plan_log.jsonl
```

> **Turing / pre-Ampere GPUs (e.g., RTX 8000 `sm_75`):** `planners/run_client.py` automatically detects pre-Ampere GPUs and expands GQA KV heads bit-identically so `1B+` checkpoints run without FlashAttention. For `1B` on 48 GB VRAM, pass `PLAN_CHUNK=16`.

---

## 1. Run CPU Unit Tests (No GPU / No Checkpoints Required)

```bash
# Planner math, domain projection, ray extrapolation, rollout counter & determinism (11 tests, ~8s CPU)
CUDA_VISIBLE_DEVICES="" REPO=$REPO pytest tests/test_planners.py -v

# Offline visualization, dashboard builder & probe plotting (3 tests, no torch needed)
pytest tests/test_viz.py -v
```

---

## 2. Cross-Scale Geometry Probes (`Probe A / B / C`: `22M → 1B`)

```bash
# Run on GPU (~5-10 min for 22m,100m,300m; ~5 min for 1b)
REPO=$REPO MODELS=$MODELS TASK=obstacle SEEDS=0,1 SIZES=22m,100m,300m,1b \
  OUT=$OUT/probe_stage1 python planners/probe_geometry.py

# Re-plot probe cards offline from saved JSONs (CPU only)
python planners/probe_geometry.py --plot-only findings/probes/probe_*.json --out-dir /tmp/probe_cards
```

---

## 3. Unified $H=1$ Table-I Benchmark (`n=20`, Seeds `375..991`)

Canonical 20 setups:
```bash
SETUPS="375 382 391 442 475 518 527 593 712 733 736 772 777 780 808 887 930 940 981 991"
```

### A. `Ray-GN (L1)` on `Reach` (`300M` or `1B`, $\rho = 0.10\text{ m}$ or $0.30\text{ m}$)
```bash
# 300M Reach (rho=0.10 m) — swap PLAN_BALL_R=0.30 for rho=0.30 m
PAPER=1 TASK=reach SCENE=0 FAST_SERVER_WAIT=1 \
  PLANNER=gn_fd PLAN_LOSS=l1 PLAN_IGNORE_BOX=1 PLAN_BALL_R=0.10 \
  PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 \
  TAG=300m_t1_gn_r010 bash scripts/run_task.sh 300m 300k $SETUPS

# 1B Reach (rho=0.10 m; add PLAN_CHUNK=16 for 48GB GPUs)
PLAN_CHUNK=16 PAPER=1 TASK=reach SCENE=0 FAST_SERVER_WAIT=1 \
  PLANNER=gn_fd PLAN_LOSS=l1 PLAN_IGNORE_BOX=1 PLAN_BALL_R=0.10 \
  PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 \
  TAG=1b_t1_gn_r010 bash scripts/run_task.sh 1b 300k $SETUPS
```

### B. `Ray-GN (L1)` on `ObjectReach` (`300M` or `1B`, $\rho = 0.10\text{ m}$ or $0.30\text{ m}$)
Grouping setups by `(kitchen = s % 9, object = {banana, can, mug}[s % 3])` runs only 8 simulator starts instead of 20 with bit-identical resets (`FAST_SERVER_WAIT=1`):
```bash
OBJS=(banana can mug)
for s in $SETUPS; do
  O=${OBJS[$((s % 3))]}
  PLAN_CHUNK=16 PAPER=1 TASK=objreach SCENE=$s OBJECT=$O FAST_SERVER_WAIT=1 \
    PLANNER=gn_fd PLAN_LOSS=l1 PLAN_IGNORE_BOX=1 PLAN_BALL_R=0.10 \
    PLAN_FD_MODE=central PLAN_FD_STEP=0.02 PLAN_GN_ITERS=6 \
    TAG=1b_t1_gn_r010 bash scripts/run_task.sh 1b 300k $s
done
```

### C. Curved-Manifold Ablation (`Plain GN 1×` vs. `Ray-GN` on `300M Reach`, seeds `0 1 2 3`)
```bash
# Plain damped GN (alpha = 1 only — reproduces 24.79 cm stall)
PAPER=1 TASK=reach SCENE=0 PLANNER=gn_fd PLAN_LOSS=l1 PLAN_IGNORE_BOX=1 PLAN_BALL_R=0.30 \
  PLAN_GN_STEP_ALPHAS=1.0 TAG=300m_gn_l1_unboxed_noextrap bash scripts/run_task.sh 300m 300k 0 1 2 3

# Ray-GN (default alpha = 0.25,1,2,4,8,16 — reproduces 0.38 cm in 22s)
PAPER=1 TASK=reach SCENE=0 PLANNER=gn_fd PLAN_LOSS=l1 PLAN_IGNORE_BOX=1 PLAN_BALL_R=0.30 \
  TAG=300m_gn_l1_unboxed bash scripts/run_task.sh 300m 300k 0 1 2 3
```

---

## 4. Multi-Step `ObstacleReach` & `ObjectPush` (`H=5`, Seeds `0 1`)

```bash
# 300M ObstacleReach: dual-view CEM-128 vs. View-0 CEM-128 vs. Ray-GN 15D vs. side-camera CEM->GN
PAPER=1 TASK=obstacle SCENE=0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 \
  TAG=300m_cem_128 bash scripts/run_task.sh 300m 300k 0 1

PAPER=1 TASK=obstacle SCENE=0 VIEW_W=1,0 PLANNER=cem SAMPLES=16 NUM_BATCHES=2 CEM_ITERS=4 STEP_CEM=4 CUTOFF=8 \
  TAG=300m_cem_128_v0 bash scripts/run_task.sh 300m 300k 0 1

PAPER=1 TASK=obstacle SCENE=0 PLANNER=gn_fd PLAN_LOSS=l1 PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 \
  PLAN_GN_ITERS=4 PLAN_MAX_ROLLOUTS=140 TAG=300m_gn_fd bash scripts/run_task.sh 300m 300k 0 1

PAPER=1 TASK=obstacle SCENE=0 VIEW_W=1,0 PLANNER=cem_gn PLAN_PROPOSAL_N=64 PLAN_TOP_M=2 \
  PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 PLAN_GN_ITERS=2 PLAN_MAX_ROLLOUTS=160 \
  TAG=300m_cem_gn_v0 bash scripts/run_task.sh 300m 300k 0 1

# 300M ObjectPush (SCENE=4)
PAPER=1 TASK=push SCENE=4 VIEW_W=1,0 PLANNER=cem_gn PLAN_PROPOSAL_N=64 PLAN_TOP_M=2 \
  PLAN_FD_MODE=forward PLAN_FD_STEP=0.03 PLAN_GN_ITERS=2 PLAN_MAX_ROLLOUTS=160 \
  TAG=300m_cem_gn_v0 bash scripts/run_task.sh 300m 300k 0 1
```

For compiled `bf16` scale-up on **H200 (`1B / 2B / 4B`)**, see [`scripts/run_h200_scaleup.sh`](../scripts/run_h200_scaleup.sh).

---

## 5. Summarize Runs, Export Tables & Rebuild Reports

```bash
# Standard table from any run folder
METRIC=final python planners/summarize.py closed $OUT/objreach_paper

# Export CSV + JSON + exact paired Wilcoxon statistics
python findings/export_results.py --runs-dir $OUT --out-dir findings

# Rebuild TREE.md and interactive dashboard.html
python viz/build_dashboard.py --tree findings/tree.json --out-dir findings

# Recompile Preliminary Report 2 (strict 4-page IEEE PDF)
cd findings/reports/prelim_report_2 && pdflatex prelim_report_2.tex && pdflatex prelim_report_2.tex
```
