"""The grid oracle (planners/grid.py), its presets and summarize.py oracle, on a stub predictor (CPU).

    REPO=<robo_jepa clone> python tests/test_grid.py

The stub's J has one narrow well (width 2 cm) at q, near a corner of the 0.10 m box, and is flat everywhere else, so
a local optimizer started at the zero action sees no slope. Checks: the grid finds q to within half its final
spacing with exactly (1 + GRID_ZOOMS) x GRID_N^3 rollouts; on the 0.10 m ball, where q lies outside, it returns the
ball's point nearest q and stays inside; the same call gives the same plan twice; it refuses plans of more than one
step, and so do the presets on obstacle and push; summarize.py oracle pairs runs with the oracle setup by setup.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ.get("REPO", "")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import core  # noqa: E402
import planners  # noqa: E402
import summarize  # noqa: E402

V, D = 2, 6
q = torch.tensor([0.08, -0.08, 0.08])
v = torch.linspace(0.5, 1.5, V * D)


def well(x):  # [N, 3] -> features [N, V, D]: v scaled by a Gaussian well around q
    return torch.exp(-((x - q) ** 2).sum(-1) / (2 * 0.02**2))[:, None, None] * v.view(1, V, D)


goal = v.view(1, 1, V, 1, 1, D)  # = well(q): J(q) = 0, J = mean|v| far from q


def fake_rollout(wm_state, actions, step_func, device, use_cache, repeat=1, count=True, every=False):
    if count:
        core.ROLLOUTS += len(actions)
    F = torch.stack([well(actions[:, h, :3]) for h in range(actions.shape[1])], 1)  # [N, R, V, D]
    return F.permute(0, 2, 1, 3).flatten(2) if every else F[:, -1]


R = [1]


def problem():
    p = core.Problem(None, goal, None, None, "cpu", True, maxnorm=0.3, repeat=1, embodiment=2)
    p.R = R[0]
    return p


core.rollout_features = fake_rollout
core.make_problem = lambda world_model, wm_state, goal_features, kw, patch_w=None: problem()


def run(**env):
    for k in ("PLAN_BOX", "PLAN_BALL_R", "GRID_N", "GRID_ZOOMS"):
        os.environ.pop(k, None)
    os.environ.update(env)
    core.ROLLOUTS = 0
    core.EXTRA.clear()
    _, plans, _ = planners.solve("grid", None, None, goal, translation_only=True, prev_actions=None,
                                 rollout=R[0], total_steps=5, global_step=0)
    return plans[0][-1, :3], core.ROLLOUTS, dict(core.EXTRA)


# the box: q found to within half the final spacing (1.25 cm), with 3 x 125 rollouts
x, n, extra = run(PLAN_BOX="0.10")
assert n == 375 and extra["grid_spacing_cm"] == 1.25, (n, extra)
assert (x - q).abs().max() <= 0.00625 + 1e-6 and x.abs().max() <= 0.10 + 1e-6, x
x2, _, _ = run(PLAN_BOX="0.10")
assert torch.equal(x, x2), (x, x2)  # deterministic
print(f"grid, box: found {[round(v, 4) for v in x.tolist()]} for q = {[round(v, 4) for v in q.tolist()]}")
x, n, extra = run(PLAN_BOX="0.10", GRID_N="9", GRID_ZOOMS="1")  # grid_fine
assert n == 1458 and abs(extra["grid_spacing_cm"] - 0.625) < 1e-9 and (x - q).abs().max() <= 0.003125 + 1e-6, (n, x)

# the ball: q lies outside; the best point inside is the ball's point nearest q
x, n, _ = run(PLAN_BOX="0", PLAN_BALL_R="0.10")
nearest = q / q.norm() * 0.10
assert x.norm() <= 0.10 + 1e-6 and (x - nearest).norm() < 0.01, (x, nearest)
print(f"grid, ball: found {[round(v, 4) for v in x.tolist()]}, nearest point to q {[round(v, 4) for v in nearest.tolist()]}")

# more than one step: refused
R[0] = 2
try:
    run(PLAN_BOX="0.10")
    raise AssertionError("grid planned 2 steps")
except NotImplementedError:
    pass
R[0] = 1

# the presets
sh = os.path.join(HERE, "..", "scripts", "presets.sh")
out = subprocess.run(["bash", "-c", f'source "{sh}"; preset grid objreach && echo $PLANNER $GRID_N $GRID_ZOOMS'],
                     capture_output=True, text=True)
assert out.stdout.split() == ["grid", "5", "2"], out
out = subprocess.run(["bash", "-c", f'source "{sh}"; preset grid obstacle'], capture_output=True, text=True)
assert out.returncode != 0 and "one-step" in out.stderr, out
print("grid presets: ok")

# summarize.py oracle: the oracle and a planner on two shared setups
root = tempfile.mkdtemp()
for tag, rewards, J1, rollouts in (("grid_300m", {0: [0.5, 0.9], 1: [0.4, 0.8]}, 0.10, 375),
                                   ("cem128_300m", {0: [0.3, 0.7], 1: [0.5, 0.9]}, 0.13, 128)):
    d = os.path.join(root, tag)
    os.makedirs(d)
    with open(os.path.join(d, "plan_log.jsonl"), "w") as f:
        for seed in rewards:
            for t in range(2):
                f.write(json.dumps(dict(seed=seed, global_step=t, rollouts=rollouts,
                                        seconds=1.0, J_exec=J1)) + "\n")
    for seed, r in rewards.items():
        np.savez(os.path.join(d, f"ep_ts{seed}_0.npz"), env_info_reach_reward=np.array(r),
                 env_info_reach_distance_to_goal=0.2 * (1 - np.array(r)))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    summarize.oracle(root, ["grid_300m"])
row = next(line for line in buf.getvalue().splitlines() if line.startswith("| `cem128_300m`"))
cells = [c.strip() for c in row.strip("|").split("|")]
# NCR: run 0.5, 0.7 (mean 0.6); oracle 0.7, 0.6 (mean 0.65); gap 0.2, -0.1; run > oracle on setup 1; J1 +0.03
assert cells[1:4] == ["2", "0.600", "0.650"] and cells[4].startswith("+0.050") and cells[5] == "1", cells
assert cells[6] == "+0.0300" and cells[7] == "128", cells
print(buf.getvalue())
print("grid oracle: ok")
