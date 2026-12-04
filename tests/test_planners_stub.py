"""The sampling planners of planners.py on a stub problem with a known optimum, without the world model (CPU).

    REPO=<robo_jepa clone> python tests/test_planners_stub.py

The stub's "features" are the actions themselves and J(x) = ||x - c||^2 summed over the plan, so the optimum is c
(inside the box). Each planner, started from the zero action, must end close to c with the rollouts it reports.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import planners  # noqa: E402


class Score:
    def __init__(self, c):
        self.c = c

    def J(self, F):
        return ((F - self.c) ** 2).flatten(1).sum(-1)

    def per_view_sims(self, F):
        return -self.J(F)[:, None]


class Stub:
    def __init__(self, c, box=0.10):
        self.box, self.maxnorm, self.device, self.score = box, 0.3, "cpu", Score(c)

    def features(self, X, count=True):
        if count:
            planners.ROLLOUTS += len(X)
        return X


torch.manual_seed(0)
for R in (1, 3):
    c = torch.tensor([0.06, -0.04, 0.08]).repeat(R, 1)
    stub = Stub(c)
    planners._problem = lambda *a, **k: stub  # noqa: E731
    cases = {
        "mppi": (planners._mppi, {"MPPI_SAMPLES": "64", "MPPI_ITERS": "15", "MPPI_SIGMA": "0.2"}),
        "cmaes": (planners._cmaes, {"CMA_SAMPLES": "16", "CMA_ITERS": "40", "CMA_SIGMA": "0.05"}),
    }
    for name, (fn, env) in cases.items():
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        planners.ROLLOUTS = 0
        _, means, _ = fn(None, None, None, rollout=R, prev_actions=None)
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        x = means[-1][:R, :3]
        err = (x - c).norm().item()
        tol = 0.01
        print(f"H={R} {name:16s} |x - c| = {err:.4f}, rollouts {planners.ROLLOUTS}")
        assert err < tol, (name, R, err)
print("sampling planners: ok")
