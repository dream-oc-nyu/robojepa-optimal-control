"""PLAN_BUDGET (core.Problem.features, solve) on a stub predictor, without the world model (CPU).

    REPO=<robo_jepa clone> python tests/test_budget.py

The stub's features are a fixed linear map of the plan's last step, and the goal is the features of a point inside the
box, so J has a known minimum. Checks: with PLAN_BUDGET, smoothed GN and Ray-GN never spend more rollouts than the
budget, a cut-off call returns the best plan any counted rollout scored (budget_stop in EXTRA), and that plan scores
no worse than the start; a budget of 0 (default) changes nothing; a budget that only fits the start returns the start.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import core  # noqa: E402
import planners  # noqa: E402

V, D = 2, 6
torch.manual_seed(0)
A = torch.randn(3, V * D)
target = torch.tensor([0.04, -0.03, 0.05])
goal = (target @ A).view(1, 1, V, 1, 1, D)


def fake_rollout(wm_state, actions, step_func, device, use_cache, repeat=1, count=True, every=False):
    if count:
        core.ROLLOUTS += len(actions)
    F = (actions[:, :, :3] @ A).view(len(actions), actions.shape[1], V, D)  # per step
    return F.permute(0, 2, 1, 3).flatten(2) if every else F[:, -1]


def problem():
    p = core.Problem(None, goal, None, None, "cpu", True, maxnorm=0.3, repeat=1, embodiment=2)
    p.R = 1
    return p


core.rollout_features = fake_rollout
core.make_problem = lambda world_model, wm_state, goal_features, kw, patch_w=None: problem()
KEYS = ("PLAN_BUDGET", "PLAN_BOX", "GN_ITERS", "GN_SIGMA", "GN_SAMPLES", "PLAN_MAX_ROLLOUTS", "PLAN_GN_ITERS")


def run(name, **env):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(PLAN_BOX="0.10", **env)
    core.ROLLOUTS, core.BACKWARDS = 0, 0
    core.EXTRA.clear()
    _, plans, _ = planners.solve(name, None, None, goal, translation_only=True, prev_actions=None,
                                 rollout=1, total_steps=5, global_step=0)
    x = plans[0][:, :3]
    J = problem().score.J((x[-1:] @ A).view(1, V, D)).item()
    return x, J, core.ROLLOUTS, dict(core.EXTRA)


J0 = problem().score.J((torch.zeros(1, 3) @ A).view(1, V, D)).item()
smooth = dict(GN_ITERS="50", GN_SIGMA="0.2", GN_SAMPLES="8")

x, J_free, n_free, extra = run("gn", **smooth)
assert "budget_stop" not in extra and n_free > 60, (n_free, extra)  # no budget: runs to its own end
for b in (20, 40, 60):
    x, J, n, extra = run("gn", PLAN_BUDGET=str(b), **smooth)
    assert n <= b, (b, n)
    assert extra.get("budget_stop") and J <= J0 + 1e-6, (b, J, J0, extra)
    print(f"gn (smoothed) budget {b:3d}: rollouts {n:3d}, J {J:.4f} (start {J0:.4f}, unbudgeted {J_free:.4f})")
x, J, n, extra = run("gn", PLAN_BUDGET="3", **smooth)  # only the start fits (1 rollout): the start comes back
assert n <= 3 and extra.get("budget_stop") and torch.allclose(x, torch.zeros(1, 3)), (n, x)

x, J_free, n_free, _ = run("gn_fd", PLAN_GN_ITERS="50")
for b in (16, 32):
    x, J, n, extra = run("gn_fd", PLAN_GN_ITERS="50", PLAN_MAX_ROLLOUTS=str(b), PLAN_BUDGET=str(b))
    assert n <= b, (b, n)
    assert J <= J0 + 1e-6, (b, J, J0)
    print(f"gn_fd budget {b:3d}: rollouts {n:3d}, J {J:.4f} (unbudgeted {n_free} rollouts, J {J_free:.4f})")
print("PLAN_BUDGET: ok")
