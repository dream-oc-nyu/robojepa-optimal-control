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
  planners.py      the planners
  run_client.py    runs the official client with the chosen planner
  summarize.py     tables from run folders
  compare_runs.py  checks that two runs are the same episodes
  draw_setups.py   random setup seeds
scripts/
  run_task.sh      one task, one planner, a list of setups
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

Settings of `adam` and `lbfgs`: `PLAN_K` candidates (default 8: the warm start and perturbations of it),
`PLAN_ITERS` (default 20 Adam, 10 L-BFGS), `PLAN_LR`, and `PLAN_LOSS`; the rest are at the top of
`planners/planners.py`. `PLAN_LOSS` is the cost they descend: by default `l2`, the mean squared feature error, which is
smooth; or `l1`. They still choose and report plans by the L1 cost CEM minimizes, so the planners stay comparable.

The gradient planners patch two parts of the official rollout while they run: its KV cache stores keys and values
detached and in place, and its pose update goes through numpy. Both are restored afterwards, and the forward values
are unchanged. Runs are tagged `<planner>_k<K>_it<iters>`, and `summarize.py` also counts their backward passes.

### Feedback from execution: rho and a trust radius

After each executed step, every planner's log line records how much of the predicted decrease of $J$ was realized:

$$
\rho = \frac{J(z_{t-1}) - J(z_t)}{J(P(z_{t-1}, 0)) - J(P(z_{t-1}, u_0))},
$$

with $z$ the encoded observations and $u_0$ the executed action. The predicted decrease is measured against the
zero action's prediction, not against the encoded $J$, because predicted and encoded latents differ by an offset
that doesn't depend on the action. This costs one extra rollout per call (`feedback_rollouts`). It is on by default
and doesn't change the actions (`PLAN_RHO=0` turns it off).

`PLAN_TR=1` turns $\rho$ into a trust radius $\Delta$ on the per-step translation. Each call is planned with
`maxnorm` $=\Delta$, so CEM samples and the gradient planners search inside it. $\Delta$ starts at `PLAN_TR_R0`
(5 cm) every episode, halves when $\rho <$ 0.25, doubles when $\rho >$ 0.75 and the step reached the boundary, and
stays within [`PLAN_TR_MIN`, the client's `maxnorm`]. CEM's initial std scales with $\Delta$, and the warm start
is projected into the ball. The thresholds and factors are environment variables, listed at the top of
`planners/planners.py`. Runs are tagged `<tag>_tr`.

```bash
TASK=obstacle PAPER=1 PLANNER=lbfgs PLAN_TR=1 bash scripts/run_task.sh 300m 300k <seeds>
python planners/summarize.py rho $OUT/obstacle_paper    # does rho track physical progress?
```

`summarize.py rho` lines up each step's $\rho$ with the physical decrease in distance over the same step. It
reports how often steps with $\rho <$ 0.25 made no progress, compared with steps with $\rho \ge$ 0.25, and the rank
correlations of the realized and predicted decreases of $J$ with physical progress.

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
