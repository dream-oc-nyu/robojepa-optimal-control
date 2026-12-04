"""The pieces every planner of planners.py shares, without the world model (CPU).

    REPO=<robo_jepa clone> python tests/test_toolkit.py

project keeps plans inside the box and the maxnorm ball; initial_x starts from the client's previous plan; _result
returns what cem() returns; Problem.box is 0.05 m x action_repeat (maxnorm with EMBODIMENT=3) unless PLAN_BOX is set.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import planners  # noqa: E402

torch.manual_seed(0)
tol = 1e-6

# project: inside the box per coordinate and inside the ball; a plan already inside both stays as it is
box, maxnorm = 0.10, 0.15
X = torch.randn(256, 3, 3) * 0.2
P = planners.project(X, box, maxnorm)
assert P.abs().max() <= box + tol, f"project leaves the box: {P.abs().max():.4f} > {box}"
assert P.norm(dim=-1).max() <= maxnorm + tol, f"project leaves the ball: {P.norm(dim=-1).max():.4f} > {maxnorm}"
inside = torch.tensor([[[0.02, -0.03, 0.05]]])
assert torch.equal(planners.project(inside, box, maxnorm), inside), "project moved a plan that was inside"
print("project: ok")

# initial_x: the client passes the steps of its last plan not yet executed (policy_client.py:
# prev_actions = action[execution_prefix:]), so the shift is already done there; initial_x takes the translation of
# the first R of them, fills the rest with zeros and clamps to the box
prev = torch.tensor([[0.01, 0.02, -0.03, 9, 9, 9, 9], [0.20, -0.20, 0.04, 9, 9, 9, 9]])
x = planners.initial_x(prev, 3, box, "cpu")
want = torch.tensor([[0.01, 0.02, -0.03], [0.10, -0.10, 0.04], [0.0, 0.0, 0.0]])
assert torch.allclose(x, want), f"initial_x with 2 previous steps and R = 3:\n{x}\nexpected\n{want}"
x = planners.initial_x(prev, 1, box, "cpu")
assert torch.allclose(x, want[:1]), f"initial_x with R = 1 should keep the first previous step only, got {x}"
for empty in (None, torch.zeros(0, 7)):
    x = planners.initial_x(empty, 3, box, "cpu")
    assert x.shape == (3, 3) and not x.any(), f"initial_x without a previous plan should be zeros, got {x}"
print("initial_x: ok")


# _result, on a stub problem whose features are the plan itself, seen by V = 2 views
class Stub:
    def __init__(self, R):
        goal = torch.rand(1, 1, 2, R, 1, 3)  # flatten(3, 5) -> [1, 1, V, D], D = R * 3
        self.score = planners.Scorer(goal, None, "cpu")

    def features(self, X, count=True):
        if count:
            planners.ROLLOUTS += len(X)
        return X.flatten(1)[:, None].repeat(1, 2, 1)  # [N, V, D]


for R in (1, 3):
    stub = Stub(R)
    x = torch.rand(R, 3) * 0.1
    planners.ROLLOUTS = 0
    out = planners._result(stub, x)
    assert planners.ROLLOUTS == 0, "_result's rollout of the final plan must not count"
    assert isinstance(out, tuple) and len(out) == 3, "_result should return (rewards, means, stds)"
    rewards, means, stds = out
    assert all(isinstance(v, list) and len(v) == 1 for v in out), "each of rewards, means, stds: a list of one entry"
    assert rewards[-1].shape == (2,), f"rewards[-1] should be per view, [V] = [2], got {tuple(rewards[-1].shape)}"
    assert torch.allclose(rewards[-1], stub.score.per_view_sims(stub.features(x[None]))[0]), "rewards != sims"
    assert means[-1].shape == (R, 7), f"means[-1] should be [R, 7], got {tuple(means[-1].shape)}"
    assert torch.equal(means[-1][:, :3], x) and not means[-1][:, 3:].any(), "means[-1] should be the plan, zero rest"
    assert stds[-1].shape == (R, 7) and not stds[-1].any(), "stds[-1] should be zeros like means[-1]"
    assert all(v[-1].device.type == "cpu" for v in out), "the client expects CPU tensors"
print("_result: ok")

# Problem.box: what the model sees per coordinate, 0.05 m x action_repeat; maxnorm on the unclipped embodiment
# (EMBODIMENT=3); PLAN_BOX sets it
goal = torch.rand(1, 1, 2, 1, 1, 3)
os.environ.pop("PLAN_BOX", None)
os.environ.pop("EMBODIMENT", None)
p = planners.Problem(None, goal, None, None, "cpu", True, 0.3, 2)
assert abs(p.box - 0.10) < tol and p.maxnorm == 0.3, f"default box with action_repeat 2: {p.box}, expected 0.10"
os.environ["PLAN_BOX"] = "0.3"
p = planners.Problem(None, goal, None, None, "cpu", True, 0.3, 2)
os.environ.pop("PLAN_BOX")
assert abs(p.box - 0.3) < tol, f"PLAN_BOX=0.3 should set the box, got {p.box}"
os.environ["EMBODIMENT"] = "3"
p = planners.Problem(None, goal, None, None, "cpu", True, 0.3, 1)
assert abs(p.box - 0.3) < tol, f"EMBODIMENT=3: the box should be maxnorm 0.3, got {p.box}"
os.environ["EMBODIMENT"] = "2"
p = planners.Problem(None, goal, None, None, "cpu", True, 0.3, 2)
os.environ.pop("EMBODIMENT")
assert abs(p.box - 0.10) < tol, f"EMBODIMENT=2: the box should stay 0.10, got {p.box}"
print("Problem.box: ok")
print("toolkit: ok")
