# Action Optimization in Planning with Learned World Models: A Study on RoboJEPA

ROB-GY 6323 group project, Fall 2026: Jetasri Gupta, Ashesh Kaji, Yazan Matarweh, Siddarth Nilol, Mingyuan Yan (alphabetical by last name).

RoboJEPA ([paper](https://arxiv.org/abs/2610.10515), [website](https://robojepa.github.io/)) plans by solving, at
every step,

$$
\min_{u_0, \dots, u_{N-1}} J(u) = \text{dist}(z_N,\ z_\text{goal}), \qquad z_{n+1} = P(z_{0:n},\ u_{0:n}), \qquad z_0 = E(o_t),
$$

with the encoder $E$ and the predictor $P$ fixed. The paper uses CEM. We keep the model fixed and change only the
optimizer, and compare how well each one plans and what it costs. This repository runs one optimizer in the paper's
four tasks (Reach, ObjectReach, ObstacleReach, ObjectPush) and logs the cost of every planning step (predictor
rollouts, wall time, peak GPU memory) next to the task's reward.

## Latest Findings & Reproducibility (Dec 2026 — Ray-GN, Geometry Probes & 22M–1B Scaling)

> **Start here for integrated planners, results, figures, reports, and copy-paste reproduction commands:**
> - **[`findings/README.md`](findings/README.md)** — Complete results hub across 56 closed-loop runs (all 8/8 Table-I 20-setup conditions on 300M & 1B, controlled same-GPU Pareto, `H=5` `ObstacleReach` 300M/1B, `ObjectPush`, and 4-scale geometry probes `22M → 1B`).
> - **[`findings/REPRODUCE.md`](findings/REPRODUCE.md)** — Exact commands to reproduce every planner, probe, unit test, figure, and H200 `1B/2B/4B` scale-up run.
> - **[`findings/reports/prelim_report_2.pdf`](findings/reports/prelim_report_2.pdf)** (4p IEEE report) & **[`prelim_report_2_with_appendix.pdf`](findings/reports/prelim_report_2_with_appendix.pdf)** (6p with Algorithm 1 & full controlled tables).
> - **[`findings/TREE.md`](findings/TREE.md)** & **[`findings/results_summary.csv`](findings/results_summary.csv)** — Chronological decision DAG and machine-readable benchmark tables.
>
> *(Earlier archived Nov 14 standalone diagnostic snapshot: [`studies/ashesh/README.md`](studies/ashesh/README.md).)*

## Built on

The official code, [facebookresearch/robo_jepa](https://github.com/facebookresearch/robo_jepa): the world model, the
tasks and the planning loop. It is used unchanged and not copied here; this repository only swaps its CEM for another
optimizer.

## Layout

```
planners/
  planners.py        unified planner registry (cem, adam, lbfgs, gn_fd, cem_gn, cem_lbfgs, cem_box, h_gn)
  gn_planners.py     Ray-Extrapolated Gauss-Newton (Ray-GN), CEM->GN, ActionDomain projection
  probe_geometry.py  cross-scale geometry & detour probe (Probes A, B, C across 22M->1B)
  run_client.py      runs the official client with the chosen planner (+ Turing GQA SDPA & font fallbacks)
  summarize.py       tables from run folders (rollouts, backwards, plan_s, in-loop wall_s, J_exec)
  compare_runs.py    checks that two runs are the same episodes
  draw_setups.py     random setup seeds
scripts/
  run_task.sh        one task, one planner, a list of setups (+ FAST_SERVER_WAIT=1)
  run_h200_scaleup.sh  turnkey H200 bf16 compiled launcher for 1B / 2B / 4B predictors
viz/
  render_reel.py     side-by-side trajectory MP4 / filmstrip / Pareto card renderer
  build_dashboard.py generates TREE.md and interactive HTML dashboard from tree.json
tests/
  test_planners.py   CPU unit tests for Ray-GN, CEM->GN, domain projection & determinism (11 tests)
  test_viz.py        offline visualization & probe plotting tests (3 tests)
findings/
  README.md          navigable results hub, figures, tables & intuition
  REPRODUCE.md       copy-paste reproduction commands
  results_summary.*  all 56 runs + exact paired Wilcoxon p-values (CSV & JSON)
  probes/, figures/, reports/
```

## Setup

1. Clone `facebookresearch/robo_jepa` and set up its environment with its `scripts/setup_env.sh`
2. Download the V-JEPA 2.1 encoder and a predictor (links in the official README), and arrange them as

```
$MODELS/wm-300m/cooldown_300m_300k.pth.tar
$MODELS/wm-300m/config.json        # from robo_jepa/configs/released/wm-300m/
$MODELS/wm-300m/encoder.pth.tar    # the encoder (a link is fine)
```

## Run

```bash
export REPO=~/robo_jepa MODELS=~/checkpoints OUT=~/outputs

TASK=push PLANNER=cem bash scripts/run_task.sh 300m 300k 0 1 2   # predictor size, checkpoint step, setups
METRIC=final python planners/summarize.py closed $OUT/push      # one row per run
```

| Setting | |
|---|---|
| `TASK` | `reach`, `objreach`, `obstacle` or `push`, with the settings of the official `reproduce_*.sh` |
| `PAPER=1` | the paper's settings (its Table 14) instead; the differences are listed at the top of `scripts/run_task.sh` |
| `SCENE` | the kitchen |
| `PLANNER` | the optimizer (see Planners) |
| `PLAN_SEED_OFFSET=k` | other random samples on the same setup |
| `DETERMINISTIC=0` | turns off the deterministic GPU kernels |
| `METRIC=final` | `summarize.py` scores by the final reward instead of the paper's NCR |

- Results: `$OUT/<task>/<run>/`, or `$OUT/<task>_paper/<run>/` with `PAPER=1`
- Each planning call: one line in `<run>/plan_log.jsonl`: time, rollouts, GPU memory, the model's $J$ after each plan step, and for CEM $J$ per iteration (the fields are listed in `make_planner`)
- The same setup, run again, gives the same episode; `python planners/compare_runs.py $OUT/<task> <run a> <run b>` checks it, bit for bit
- New setup seeds: `python planners/draw_setups.py <generator seed> <how many>`

## Example: CEM with 1024 samples against 32

The comparison in our preliminary report: ObjectReach, the paper's settings, the 300M predictor, 20 setups.

```bash
OBJS=(banana can mug)  # the paper's three objects, in turn
for s in 375 382 391 442 475 518 527 593 712 733 736 772 777 780 808 887 930 940 981 991; do
  O=${OBJS[$((s % 3))]}  # one process per setup; SCENE = the setup picks the kitchen
  PAPER=1 TASK=objreach SCENE=$s OBJECT=$O TAG=cem1024 bash scripts/run_task.sh 300m 300k $s
  PAPER=1 TASK=objreach SCENE=$s OBJECT=$O TAG=cem32 SAMPLES=32 NUM_BATCHES=1 CUTOFF=4 \
    bash scripts/run_task.sh 300m 300k $s
done
python planners/summarize.py closed $OUT/objreach_paper cem1024 cem32
```

Time per setup on one GPU: about 30 min with 1024 samples, a few minutes with 32.

## Planners

| `PLANNER` | |
|---|---|
| `cem` | the official CEM, the baseline |
| `adam` | gradient-based shooting: Adam on the plan's translations, by backpropagation through the predictor |
| `lbfgs` | the same with L-BFGS (strong-Wolfe line search), as in LEAP ([arXiv:2609.03294](https://arxiv.org/abs/2609.03294)) without its learned proposal and state term |
| `gn_fd` | **Ray-Extrapolated Gauss–Newton (`Ray-GN`)**: derivative-free finite-difference damped Gauss–Newton (IRLS L1 or L2) with batched projected ray sweep ($\alpha \in \{0.25, 1, 2, 4, 8, 16\}$) |
| `cem_gn` | **Side-camera hybrid (`CEM→GN`)**: 64-trajectory in-domain proposal followed by diverse top-$M$ `Ray-GN` refinement (pair with `VIEW_W=1,0` on $H=5$ `ObstacleReach`) |
| `cem_lbfgs` | in-domain proposal followed by top-$K$ L-BFGS shooting refinement |
| `cem_box` | domain-aware CEM respecting the per-step box (`PLAN_BOX`) or $\ell_2$ ball (`PLAN_BALL_R`) |
| `h_gn` | coarse-to-fine threshold-switched CEM/GN baseline (see negative-control ablations in `findings/`) |

Key `Ray-GN` / domain settings (see `planners/gn_planners.py` and [`findings/REPRODUCE.md`](findings/REPRODUCE.md) for full list):
- `PLAN_IGNORE_BOX=1 PLAN_BALL_R=0.10` (or `0.30`): optimize inside the unclipped $\ell_2$ ball $\rho = 0.10\text{ m}$ (or $0.30\text{ m}$).
- `PLAN_LOSS=l1` (default for `gn_fd`/`cem_gn`), `PLAN_FD_MODE=central` (`H=1`) or `forward` (`H=5`), `PLAN_FD_STEP=0.02` (`H=1`) or `0.03` (`H=5`), `PLAN_GN_ITERS=6` (`H=1`) or `4` (`H=5`), `VIEW_W=1,0` (side camera only for $H=5$).
- `PLAN_CHUNK=16`: chunk large forward batches for 1B+ checkpoints on 48 GB GPUs; `FAST_SERVER_WAIT=1`: poll server socket instead of fixed 45 s sleep.

Settings of `adam` and `lbfgs`: `PLAN_K` candidates (default 8: the warm start and perturbations of it),
`PLAN_ITERS` (default 20 Adam, 10 L-BFGS), `PLAN_LR`, and `PLAN_LOSS`; the rest are at the top of
`planners/planners.py`. `PLAN_LOSS` is the cost they descend: by default `l2`, the mean squared feature error, which is
smooth; or `l1`. They still choose and report plans by the L1 cost CEM minimizes, so the planners stay comparable.

The gradient planners patch two parts of the official rollout while they run: its KV cache stores keys and values
detached and in place, and its pose update goes through numpy. Both are restored afterwards, and the forward values
are unchanged. Runs are tagged `<planner>_k<K>_it<iters>`, and `summarize.py` also counts their backward passes.

A new planner is a function with the same inputs and outputs as the official `cem()`, added to `PLANNERS` in
`planners/planners.py` (the top of that file says how).

## Reference

```bibtex
@article{zholus2026robojepa,
  title  = {RoboJEPA: Scaling Robotic Latent World Models},
  author = {Zholus, Artem and Beltran-Velez, Nicolas and Yuan, Jianhao and Chandar, Sarath and
            Nagarajan, Tushar and Severo, Daniel and Sinha, Koustuv and Drozdzal, Michal and
            Romero Soriano, Adriana and Bohg, Jeannette and Ballas, Nicolas and Assran, Mahmoud},
  journal = {arXiv preprint arXiv:2610.10515},
  year   = {2026}
}
```

## License

CC BY-NC-SA 4.0, the same as the official RoboJEPA code (see `LICENSE`).
