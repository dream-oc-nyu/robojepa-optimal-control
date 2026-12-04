# Findings Hub — Geometry-Aware Action Optimization on Frozen RoboJEPA

> **Quick links:**
> [Preliminary Report 2 (4p IEEE PDF)](reports/prelim_report_2.pdf) ·
> [Report + Technical Appendix (6p PDF)](reports/prelim_report_2_with_appendix.pdf) ·
> [3-Page Team Brief (PDF)](reports/team_brief/robojepa_gn_brief.pdf) ·
> [Reproduce Everything](REPRODUCE.md) ·
> [Experiment Tree](TREE.md) ·
> [All 56 Runs (CSV)](results_summary.csv) ·
> [Full JSON + Wilcoxon Tests](results_summary.json)

---

## 1. The Big Picture (Intuition First)

Think of world-model MPC as **a runner (the optimizer) following a compass (the frozen world model)**. Across **56 closed-loop runs** (including all **8/8 Table-I 20-setup conditions = 160 episodes**) and **4-scale geometry probes (`22M → 100M → 300M → 1B`)**, our study maps **three distinct regimes**:

1. **Single-step tasks (`H=1`: `Reach`, `ObjectReach`) — The compass is accurate; old runners were broken.**
   - Wide sampling/L-BFGS ($\rho=0.30\text{ m}$) stepped past RoboJEPA's $\pm 10\text{ cm}$ per-axis action clip and overshot.
   - Plain Gauss–Newton (`1×`) pointed in the right direction but stalled millimeters short (`24.79 cm` error) due to curved-manifold step shrinkage.
   - Our derivative-free **Ray-Extrapolated Gauss–Newton (`Ray-GN`)** sweeps six projected step lengths ($\alpha \in \{0.25, 1, 2, 4, 8, 16\}$) in **one batched forward pass** (zero backpropagation), cutting rollouts **`58–218×`** vs. CEM and **scaling positively from `300M → 1B` inside $\rho=0.10\text{ m}$** (`ObjectReach` `0.673 → 0.741`, $p=0.028$; error `-31%`, $p=0.011$).
   - **Scaling synergy:** Outside $\rho=0.10\text{ m}$ ($\rho=0.30\text{ m}$), `1B` yields *zero* gain on `ObjectReach` ($p=0.77$) and significantly degrades `Reach` ($p=0.040$).
2. **Multi-step obstacle avoidance (`H=5`: `ObstacleReach`) — Sensor bias vs. model-bias exploitation.**
   - On `300M`, wrist camera (`View 1`) contracts toward unrelated goals (**Probe B**), while fixed side camera (`View 0`) still ranks obstacle detours cleanly (**Probe C: `2/2` wins**). Scoring on `View 0` lifts `CEM-128` on both seeds (`0.493 → 0.556`), and side-camera `CEM→GN` clears the StandMixer to `13.3 cm` (`0.585` mean).
   - On the released short-horizon `1B` checkpoint, **Probe C predicted a detour inversion *before* closed-loop testing** (`-0.0055` margin, `0/2`). Overnight `1B` runs confirmed this across all 4 planners: sharper local optimizers (`Ray-GN` `0.306`, `CEM→GN` `0.292`) exploited the misranked minimum *harder* than noisy `CEM-128` (`0.430`), while `View 0` still lifted `1B CEM` NCR by `+58%` (`0.231 → 0.365`).
3. **Contact-rich pushing (`H=5`: `ObjectPush`, `300M`) — World-model physics ceiling.**
   - Both `CEM-128` (`0.000`) and `CEM→GN` (`0.001`) fail to push the flour bag on `300M`, confirming multi-step non-prehensile contact requires larger predictors (`2B/4B` on H200) or model adaptation (LoRA straightening).

![Frozen RoboJEPA architecture and Ray-GN mechanism](figures/fig1_ieee_geometry.png)

---

## 2. Unified $H=1$ Benchmark ($n=20$ Setups, All 8/8 `Ray-GN` Conditions Complete)

All `Ray-GN (L1)` runs evaluated on the canonical 20 setups (`375..991`, `PAPER=1`, `0/20` dropped objects on `ObjectReach`).

| Planner | $\rho$ (m) | 1B Reach Final | 1B Reach NCR | 1B ObjReach Final | 1B ObjReach NCR | 300M Reach Final | 300M Reach NCR | 300M ObjReach Final | 300M ObjReach NCR | Eq. Fwd / Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CEM (official)$^\dagger$ | 0.3 | 0.927 | **0.828** | 0.396 | 0.381 | 0.903 | 0.811 | 0.230 | 0.242 | 56,320 |
| CEM-3$^\dagger$ | 0.3 | 0.893 | 0.819 | 0.495 | 0.438 | 0.949 | **0.853** | 0.237 | 0.286 | 15,360 |
| CEM-3$^\dagger$ | 0.1 | 0.942 | 0.802 | 0.677 | 0.584 | 0.941 | 0.791 | 0.432 | 0.422 | 15,360 |
| L-BFGS ($K=32$)$^\dagger$ | 0.3 | 0.884 | 0.784 | 0.310 | 0.267 | 0.930 | 0.830 | 0.207 | 0.227 | ~5,800 |
| L-BFGS ($K=32$)$^\dagger$ | 0.1 | **0.944** | 0.800 | 0.545 | 0.502 | **0.950** | 0.794 | 0.301 | 0.369 | ~5,900 |
| **Ray-GN (L1, ours)** | 0.3 | 0.901 (0.967)$^\ddagger$ | 0.732 | 0.653 (0.884) | 0.538 | 0.918 (0.983)$^\ddagger$ | 0.760 | **0.684** (0.890) | **0.612** | 270–311 |
| **Ray-GN (L1, ours)** | 0.1 | 0.885 (0.967)$^\ddagger$ | 0.650 | **0.741** (0.935) | **0.629** | 0.862 (0.963)$^\ddagger$ | 0.620 | 0.673 (0.879) | 0.592 | **258–302** |

*Parentheses = medians. $^\dagger$Team baseline suite ($n=20$). $^\ddagger$Single-start `Reach` stalls on identical seed `442` across all 4 cells (`0.000`); excluding `442`, $\rho=0.3$ averages `0.966` (300M, `17/20 < 1 cm`) and `0.949` (1B, `10/20 < 1 cm`).*

### Exact Paired Wilcoxon Tests ($n=20$, Matched Setups)
| Comparison | Final $\Delta$ ($p$) | NCR $\Delta$ ($p$) | $d_T$ cm $\Delta$ ($p$) |
|---|---:|---:|---:|
| **`ObjectReach` $\rho=0.1$: 1B vs. 300M** | **`+0.068` (`p=0.028`)** | `+0.037` (`p=0.070`) | **`-2.52` (`p=0.011`)** |
| **`ObjectReach` $\rho=0.3$: 1B vs. 300M** | `-0.031` (`p=0.766`) | `-0.074` (`p=0.210`) | `-0.98` (`p=0.674`) |
| **`1B ObjectReach`: $\rho=0.1$ vs. $\rho=0.3$** | `+0.087` (`p=0.098`) | `+0.092` (`p=0.098`) | `-1.81` (`p=0.229`) |
| **`Reach` $\rho=0.1$: 1B vs. 300M** | `+0.023` (`p=0.768`) | `+0.030` (`p=0.133`) | `-0.88` (`p=0.927`) |
| **`Reach` $\rho=0.3$: 1B vs. 300M** | **`-0.017` (`p=0.040`)** | `-0.028` (`p=0.177`) | **`+0.53` (`p=0.024`)** |

![Closed-loop results across horizons and scales](figures/fig2_ieee_results.png)

---

## 3. Controlled Same-GPU Ablations (`H=1` Reach & `H=5` ObstacleReach / ObjectPush)

### Curved-Manifold Ablation & Pareto (`300M Reach`, $n=4$, $\rho=0.3\text{ m}$, RTX 8000 uncompiled fp16)
| Planner | Rollouts | Bwd | Plan (s) | In-Loop (s) | $d_T$ (cm) $\downarrow$ | Final $r_T$ $\uparrow$ | NCR $\uparrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain GN (`1×` step, ablation) | 215 | 0 | 23 | 43 | 24.79 | 0.146 | 0.090 |
| CEM-128 | 640 | 0 | 39 | 64 | 3.19 | 0.890 | 0.697 |
| Adam (autodiff, $K=4$) | 260 | 240 | 84 | 108 | 1.23 | 0.958 | 0.827 |
| L-BFGS (autodiff, $K=4$) | 238 | 218 | 77 | 99 | 10.52 | 0.723 | 0.668 |
| CEM-Heavy (8.7k rollouts) | 8,704 | 0 | 527 | 557 | 0.58 | 0.980 | **0.854** |
| **Ray-GN (L1, ours)** | **278** | **0** | **22** | **41** | 0.38 | 0.987 | 0.838 |
| **Ray-GN (L2, ours)** | 308 | 0 | 24 | 45 | **0.33** | **0.988** | 0.838 |

### Multi-Step `ObstacleReach` (`H=5`, $n=2$, seeds 0 & 1) — `300M` vs. Short-Horizon `1B`
| Planner | 300M Final (s0 / s1) | 300M NCR | 1B Final (s0 / s1) | 1B NCR |
|---|---:|---:|---:|---:|
| `CEM-128` (Dual) | `0.493` (`0.722 / 0.264`) | `0.462` | **`0.430`** (`0.594 / 0.265`) | `0.231` |
| `CEM-128` (View 0) | `0.556` (`0.763 / 0.349`) | **`0.466`** | `0.391` (`0.580 / 0.203`) | **`0.365`** (`+58%`) |
| `Ray-GN` (15D Dual) | `0.519` (`0.611 / 0.428`) | `0.435` | `0.306` (`0.426 / 0.186`) | `0.219` |
| `CEM→GN` (View 0) | **`0.585`** (`0.441 / 0.730`) | `0.324` | `0.292` (`0.446 / 0.139`) | `0.156` |

### `300M ObjectPush` (`H=5`, `SCENE=4`, $n=2$)
- `300m_cem_128`: Final `0.000`, NCR `0.005`, $d_T = 16.63\text{ cm}$ (`2,304` rollouts, `751 s` plan).
- `300m_cem_gn_v0`: Final `0.001`, NCR `0.001`, $d_T = 12.11\text{ cm}$ (`2,718` rollouts, `915 s` plan).

![Scaling vs wrist-camera drift and latency attribution](figures/fig3_ieee_latency.png)

---

## 4. Directory Map

| Path | What It Contains |
|---|---|
| [`planners/gn_planners.py`](../planners/gn_planners.py) | `Ray-GN` (`gn_fd`), `CEM→GN` (`cem_gn`), `cem_lbfgs`, `cem_box`, `h_gn`, and `ActionDomain` projection |
| [`planners/planners.py`](../planners/planners.py) | Unified planner registry (`cem`, `adam`, `lbfgs`, `gn_fd`, `cem_gn`, `cem_lbfgs`, `cem_box`, `h_gn`) |
| [`planners/probe_geometry.py`](../planners/probe_geometry.py) | Cross-scale geometry probe (`Probe A` autodiff vs. FD, `Probe B` wrist drift, `Probe C` detour margin) |
| [`scripts/run_task.sh`](../scripts/run_task.sh) | Unified 4-task runner (`PAPER=1`, `FAST_SERVER_WAIT=1`, all `PLANNER=` modes) |
| [`scripts/run_h200_scaleup.sh`](../scripts/run_h200_scaleup.sh) | Turnkey H200 `bf16` compiled scale-up script for `1B / 2B / 4B` |
| [`viz/`](../viz/) | Side-by-side MP4 reel renderer (`render_reel.py`) & experiment dashboard builder (`build_dashboard.py`) |
| [`tests/`](../tests/) | Pure-CPU unit tests: `test_planners.py` (11 tests / 16 subtests) & `test_viz.py` (3 tests) |
| [`findings/REPRODUCE.md`](REPRODUCE.md) | Copy-paste reproduction commands for every experiment, probe, figure, and test |
| [`findings/results_summary.csv`](results_summary.csv) | Flat table of all 56 closed-loop runs (exported by [`export_results.py`](export_results.py)) |
| [`findings/results_summary.json`](results_summary.json) | Per-seed metrics + all 8 exact paired Wilcoxon tests |
| [`findings/probes/`](probes/) | Raw JSON probe outputs (`22M`, `100M`, `300M`, `1B`) + [`probe_card.png`](probes/probe_card.png) |
| [`findings/reports/`](reports/) | Final 4p IEEE Preliminary Report 2, 6p Appendix version, Overleaf LaTeX sources, and 3p Team Brief |
| [`findings/TREE.md`](TREE.md) | Chronological decision log from Stage 0 smoke tests through Stage 3D |
