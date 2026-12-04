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

## Built on

The official code, [facebookresearch/robo_jepa](https://github.com/facebookresearch/robo_jepa): the world model, the
tasks and the planning loop. It is used unchanged and not copied here; this repository only swaps its CEM for another
optimizer.

## Layout

```
planners/
  planners.py        the planner registry, solve() (the entry every planner shares) and make_planner (the log)
  core.py            what every planner shares: the problem of a call, its cost, rollouts, the action domain
  sampling.py        mppi, cmaes
  gauss_newton.py    gn, gd (derivatives from rollouts: central differences or Gaussian smoothing)
  shooting.py        adam, lbfgs (gradients by backpropagation through the predictor)
  ray_gn.py          gn_fd (Ray-GN), cem_gn, cem_lbfgs, cem_box, h_gn
  probe_geometry.py  cross-scale geometry & detour probe (Probes A, B, C across 22M->1B)
  run_client.py      runs the official client with the chosen planner (+ Turing GQA SDPA & font fallbacks)
  summarize.py       tables from run folders (rollouts, backwards, plan_s, in-loop wall_s, J_exec)
  compare_runs.py    checks that two runs are the same episodes
  draw_setups.py     random setup seeds
scripts/
  run.sh             one preset on one task over a setup list (the entry for comparisons)
  presets.sh         the planner settings run.sh uses, one line each
  run_task.sh        one task, one planner, a list of setups (+ FAST_SERVER_WAIT=1)
  run_h200_scaleup.sh  turnkey H200 bf16 compiled launcher for 1B / 2B / 4B predictors
viz/
  render_reel.py     side-by-side trajectory MP4 / filmstrip / Pareto card renderer
  build_dashboard.py generates TREE.md and interactive HTML dashboard from tree.json
setups/
  <task>.txt         the setups every planner is compared on
tests/
  test_planners.py   CPU unit tests for Ray-GN, CEM->GN, domain projection & determinism (11 tests)
  test_viz.py        offline visualization & probe plotting tests (3 tests)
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
| `PLAN_BOX=b` | the planners search each coordinate of a step in [-b, b] metres; `PLAN_BOX=0`: the ball of radius `PLAN_BALL_R` (default the client's `maxnorm`, 0.3). Unset: the box 0.05 x `action_repeat` on `reach` and `objreach` (what the model can see), the ball on `obstacle` and `push` (their steps reach the model unclipped). Not used by `cem` |
| `PLAN_FP32=0` or `1` | 1 (default): the planners roll out in fp32; 0: in fp16, as `cem` does |
| `PLAN_CHUNK=n` | the planners roll out n plans at a time (default 32); smaller uses less GPU memory |
| `DETERMINISTIC=0` | turns off the deterministic GPU kernels |
| `METRIC=final` | `summarize.py` scores by the final reward instead of the paper's NCR |

- Results: `$OUT/<task>/<run>/`, or `$OUT/<task>_paper/<run>/` with `PAPER=1`
- Each planning call: one line in `<run>/plan_log.jsonl`: time, rollouts, GPU memory, the model's $J$ after each plan step, $J$ per iteration (the fields are listed in `make_planner`)
- The same setup, run again, gives the same episode; `python planners/compare_runs.py $OUT/<task> <run a> <run b>` checks it, bit for bit
- New setup seeds: `python planners/draw_setups.py <generator seed> <how many>`

## Compare planners on the same setups

```bash
bash scripts/run.sh obstacle gn_smooth 300m 300k   # task, preset, predictor size, checkpoint step
bash scripts/run.sh obstacle ray_gn 300m 300k      # another planner: only the preset changes
METRIC=final python planners/summarize.py closed $OUT/obstacle_paper gn_smooth_300m ray_gn_300m
```

- Setups: `setups/<task>.txt`, one per line (`scene seed [object]`); another file as the 5th argument
- Presets: `scripts/presets.sh`, one line per planner with its settings; every planner on a task searches the same set per step (the box [-0.10, 0.10] per axis on `reach` and `objreach`, the ball of radius 0.3 on `obstacle` and `push`)
- Always `PAPER=1`; results in `$OUT/<task>_paper/<preset>_<size>/`
- `PART=a`: appends `_a` to the folder, for one setup list split over several jobs (pool them with `+` in `summarize.py`); `DRY=1`: prints the `run_task.sh` calls only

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
| `cmaes` | CMA-ES: random plans drawn from a Gaussian around the current plan and cut back to the box; each iteration moves the centre of the Gaussian to a weighted average of the best half of the samples (the best weighted most) and also learns its shape and spread from where the good samples lay: it stretches along directions that keep paying off, and grows or shrinks overall with how steadily the centre moves; it returns the best plan seen; `CMA_SAMPLES` samples per iteration (default 32), `CMA_ITERS` iterations (10), `CMA_SIGMA` the starting spread in metres (0.1) |
| `gd` | Gradient descent: each iteration measures how J changes with each action coordinate (central differences, 2 rollouts per coordinate, plus 1 for J itself), then takes one step downhill, cut back to the box, and returns the best plan seen; `GD_ITERS` iterations (default 10), `GD_LR` the step size: the step is this times the slope (0.3), `GD_EPS` the difference step in metres (0.01). Gaussian smoothing, off by default: with `GD_SIGMA` above 0 the slope is estimated from random nearby plans instead of central differences; `GD_SAMPLES` random plans per iteration (default 32, plus 1 rollout for J itself), `GD_SIGMA` the starting size of their random changes in metres (0: off), multiplied by `GD_SIGMA_DECAY` after each iteration (0.7) |
| `gn` | Gauss-Newton: each iteration measures how the distance to the goal changes with each action coordinate (central differences, 2 rollouts per coordinate), then tries five step sizes in one batch and keeps the best step if it lowers the cost; `GN_ITERS` iterations at most (default 10), `GN_EPS` the difference step in metres (0.01), `GN_LOSS` `l2` the squared distance or `irls` reweighted so that it lowers J itself (l2), `GN_STEP` `clip` the step cut back to the box or `qp` the best step inside the box (clip), `GN_STARTS` extra random starts besides the current plan (0). Gaussian smoothing, off by default: with `GN_SIGMA` above 0 the slope is estimated from random nearby plans instead of central differences; `GN_SAMPLES` random plans per iteration (default 32), `GN_SIGMA` the starting size of their random changes in metres (0: off), multiplied by `GN_SIGMA_DECAY` after each iteration (0.7); an iteration whose steps do not lower the cost then keeps the plan and tries again with smaller changes instead of stopping, until the size falls below 0.001 |
| `mppi` | MPPI: random changes around the current plan, each weighted by exp(-J / temperature); `MPPI_SAMPLES` changes per iteration (default 32), `MPPI_ITERS` iterations (10), `MPPI_SIGMA` their starting size in metres (0.2), multiplied by `MPPI_DECAY` after each iteration (0.7), `MPPI_TEMP` the temperature as a fraction of the spread of the samples' J (0.1) |
| `adam` | gradient-based shooting: Adam on the plan's translations, by backpropagation through the predictor |
| `lbfgs` | the same with L-BFGS (strong-Wolfe line search), as in LEAP ([arXiv:2609.03294](https://arxiv.org/abs/2609.03294)) without its learned proposal and state term |
| `gn_fd` | **Ray-Extrapolated Gauss–Newton (`Ray-GN`)**: derivative-free finite-difference damped Gauss–Newton (IRLS L1 or L2) with batched projected ray sweep ($\alpha \in \{0.25, 1, 2, 4, 8, 16\}$) |
| `cem_gn` | **Side-camera hybrid (`CEM→GN`)**: 64-trajectory in-domain proposal followed by diverse top-$M$ `Ray-GN` refinement (pair with `VIEW_W=1,0` on $H=5$ `ObstacleReach`) |
| `cem_lbfgs` | in-domain proposal followed by top-$K$ L-BFGS shooting refinement |
| `cem_box` | domain-aware CEM respecting the per-step box or $\ell_2$ ball (`PLAN_BOX`) |
| `h_gn` | coarse-to-fine threshold-switched CEM/GN baseline |

Key `Ray-GN` / domain settings (see `planners/ray_gn.py` for the full list):
- `PLAN_BOX=0 PLAN_BALL_R=0.10` (or `0.30`): optimize inside the unclipped $\ell_2$ ball $\rho = 0.10\text{ m}$ (or $0.30\text{ m}$).
- `PLAN_LOSS=l1` (default for `gn_fd`/`cem_gn`), `PLAN_FD_MODE=central` (`H=1`) or `forward` (`H=5`), `PLAN_FD_STEP=0.02` (`H=1`) or `0.03` (`H=5`), `PLAN_GN_ITERS=6` (`H=1`) or `4` (`H=5`), `VIEW_W=1,0` (side camera only for $H=5$).
- `PLAN_CHUNK=16`: chunk large forward batches for 1B+ checkpoints on 48 GB GPUs; `FAST_SERVER_WAIT=1`: poll server socket instead of fixed 45 s sleep.

Settings of `adam` and `lbfgs`: `PLAN_K` candidates (default 8: the warm start and perturbations of it),
`PLAN_ITERS` (default 20 Adam, 10 L-BFGS), `PLAN_LR`, and `PLAN_LOSS`; the rest are at the top of
`planners/planners.py`. `PLAN_LOSS` is the cost they descend: by default `l2`, the mean squared feature error, which is
smooth; or `l1`. They still choose and report plans by the L1 cost CEM minimizes, so the planners stay comparable.

The gradient planners patch two parts of the official rollout while they run: its KV cache stores keys and values
detached and in place, and its pose update goes through numpy. Both are restored afterwards, and the forward values
are unchanged. Runs are tagged `<planner>_k<K>_it<iters>`, and `summarize.py` also counts their backward passes.

Every planner but `cem` is a function `plan(problem, x0)` that returns the plan and, if it has them, the plan's
per-view similarities; `solve()` in `planners/planners.py` builds the problem, the start `x0` (the previous plan), the
action domain and the precision for all of them, and returns what the official `cem()` returns. A new planner is such
a function added to `PLANNERS` (the top of `planners/core.py` says what `problem` offers).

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
