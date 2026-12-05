"""The pieces every planner shares (planners/core.py) and the entry solve() of planners.py, without the world model
(CPU).

    REPO=<robo_jepa clone> python tests/test_toolkit.py

project keeps plans inside the box and the maxnorm ball; previous_plan starts from the client's previous plan; solve
passes it to the planner and returns what cem() returns; the action domain is the box 0.05 m x action_repeat on the
clipped embodiment, the maxnorm ball on EMBODIMENT=3, and what PLAN_BOX / PLAN_BALL_R set.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import core  # noqa: E402
import planners  # noqa: E402

torch.manual_seed(0)
tol = 1e-6

# project: inside the box per coordinate and inside the ball; a plan already inside both stays as it is
box, maxnorm = 0.10, 0.15
X = torch.randn(256, 3, 3) * 0.2
P = core.project(X, box, maxnorm)
assert P.abs().max() <= box + tol, f"project leaves the box: {P.abs().max():.4f} > {box}"
assert P.norm(dim=-1).max() <= maxnorm + tol, f"project leaves the ball: {P.norm(dim=-1).max():.4f} > {maxnorm}"
inside = torch.tensor([[[0.02, -0.03, 0.05]]])
assert torch.equal(core.project(inside, box, maxnorm), inside), "project moved a plan that was inside"
print("project: ok")

# previous_plan: the client passes the steps of its last plan not yet executed (policy_client.py:
# prev_actions = action[execution_prefix:]), so the shift is already done there; previous_plan takes the translation
# of the first R of them and fills the rest with zeros (each planner projects it onto its domain)
prev = torch.tensor([[0.01, 0.02, -0.03, 9, 9, 9, 9], [0.20, -0.20, 0.04, 9, 9, 9, 9]])
x = core.previous_plan(prev, 3, "cpu")
want = torch.tensor([[0.01, 0.02, -0.03], [0.20, -0.20, 0.04], [0.0, 0.0, 0.0]])
assert torch.allclose(x, want), f"previous_plan with 2 previous steps and R = 3:\n{x}\nexpected\n{want}"
x = core.previous_plan(prev, 1, "cpu")
assert torch.allclose(x, want[:1]), f"previous_plan with R = 1 should keep the first previous step only, got {x}"
for empty in (None, torch.zeros(0, 7)):
    x = core.previous_plan(empty, 3, "cpu")
    assert x.shape == (3, 3) and not x.any(), f"previous_plan without a previous plan should be zeros, got {x}"
print("previous_plan: ok")


# solve, on a stub problem whose features are the plan itself, seen by V = 2 views, and a stub planner that returns
# a fixed plan without its sims
class Stub:
    def __init__(self, R):
        goal = torch.rand(1, 1, 2, R, 1, 3)  # flatten(3, 5) -> [1, 1, V, D], D = R * 3
        self.score = core.Scorer(goal, None, "cpu")
        self.R, self.device, self.domain = R, "cpu", core.ActionDomain(kind="box", radius=0.10)

    def features(self, X, count=True):
        if count:
            core.ROLLOUTS += len(X)
        return X.flatten(1)[:, None].repeat(1, 2, 1)  # [N, V, D]


seen = {}
for R in (1, 3):
    stub = Stub(R)
    x = torch.rand(R, 3) * 0.1
    core.make_problem = lambda *a, **k: stub  # noqa: E731

    def plan_stub(problem, x0):
        seen["x0"] = x0
        return x, None

    planners.PLANNERS["stub"] = plan_stub
    core.ROLLOUTS = 0
    out = planners.solve("stub", None, None, None, prev_actions=prev)
    assert torch.allclose(seen["x0"], want[:R]), f"solve should pass the previous plan as x0, got {seen['x0']}"
    assert core.ROLLOUTS == 0, "solve's rollout of the final plan must not count"
    assert isinstance(out, tuple) and len(out) == 3, "solve should return (rewards, means, stds)"
    rewards, means, stds = out
    assert all(isinstance(v, list) and len(v) == 1 for v in out), "each of rewards, means, stds: a list of one entry"
    assert rewards[-1].shape == (2,), f"rewards[-1] should be per view, [V] = [2], got {tuple(rewards[-1].shape)}"
    assert torch.allclose(rewards[-1], stub.score.per_view_sims(stub.features(x[None]))[0]), "rewards != sims"
    assert means[-1].shape == (R, 7), f"means[-1] should be [R, 7], got {tuple(means[-1].shape)}"
    assert torch.equal(means[-1][:, :3], x) and not means[-1][:, 3:].any(), "means[-1] should be the plan, zero rest"
    assert stds[-1].shape == (R, 7) and not stds[-1].any(), "stds[-1] should be zeros like means[-1]"
    assert all(v[-1].device.type == "cpu" for v in out), "the client expects CPU tensors"
del planners.PLANNERS["stub"]
print("solve: ok")

# the action domain: what the model sees per coordinate, 0.05 m x action_repeat; the maxnorm ball on the unclipped
# embodiment (EMBODIMENT=3); PLAN_BOX=b > 0 sets the box, PLAN_BOX=0 the ball (radius PLAN_BALL_R, default maxnorm).
# Problem.box and Problem.maxnorm are the same set as project() takes it
goal = torch.rand(1, 1, 2, 1, 1, 3)
for k in ("PLAN_BOX", "PLAN_BALL_R", "EMBODIMENT"):
    os.environ.pop(k, None)


def problem(repeat, **env):
    os.environ.update(env)
    p = core.Problem(None, goal, None, None, "cpu", True, 0.3, repeat)
    for k in env:
        os.environ.pop(k)
    return p


p = problem(2)
assert p.domain.is_box and abs(p.box - 0.10) < tol and p.maxnorm == 0.3, f"default box, action_repeat 2: {p.box}"
p = problem(2, PLAN_BOX="0.3")
assert p.domain.is_box and abs(p.box - 0.3) < tol, f"PLAN_BOX=0.3 should set the box, got {p.box}"
p = problem(1, EMBODIMENT="3")
assert p.domain.kind == "ball" and p.box == p.maxnorm == 0.3, f"EMBODIMENT=3: the ball 0.3, got {p.domain}"
p = problem(2, EMBODIMENT="2")
assert p.domain.is_box and abs(p.box - 0.10) < tol, f"EMBODIMENT=2: the box should stay 0.10, got {p.box}"
p = problem(2, EMBODIMENT="2", PLAN_BOX="0")
assert p.domain.kind == "ball" and p.box == p.maxnorm == 0.3, f"PLAN_BOX=0: the ball 0.3, got {p.domain}"
p = problem(2, PLAN_BOX="0", PLAN_BALL_R="0.2")
assert p.domain.label() == "ball(0.2)" and p.box == p.maxnorm == 0.2, f"PLAN_BALL_R=0.2: got {p.domain}"
print("action domain: ok")
print("toolkit: ok")
