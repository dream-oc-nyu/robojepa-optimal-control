"""Gauss-Newton (gn) of planners.py on a stub problem with a known optimum, without the world model (CPU).

    REPO=<robo_jepa clone> python tests/test_gauss_newton.py

The stub's "features" are f(x) = x + 2 x^3 per coordinate of the plan x [R, 3], scored by the real Scorer with the
goal f(c), so the optimum is c (inside the box) for both the l2 and the l1 cost. Checks: the residual's squared norm
is the l2 cost, finite_difference_features gives the true Jacobian, and _gauss_newton, started from the zero action,
ends close to c with the default step, GN_STEP=qp, GN_LOSS=irls, GN_STARTS and the smoothed Jacobian (GN_SIGMA).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import planners  # noqa: E402


def f(X):
    return X + 2 * X**3


class Stub:
    def __init__(self, c, box=0.10):
        self.box, self.maxnorm, self.device = box, 0.3, "cpu"
        self.score = planners.Scorer(f(c).view(1, 1, len(c), 1, 1, 3), None, "cpu")  # goal features [1, V, D] = f(c)

    def features(self, X, count=True):  # [N, R, 3]: R plays the views, 3 the feature dimension
        if count:
            planners.ROLLOUTS += len(X)
        return f(X)


torch.manual_seed(0)
for R in (1, 3):
    c = torch.tensor([0.06, -0.04, 0.08]).repeat(R, 1)
    stub = Stub(c)
    planners._problem = lambda *a, **k: stub  # noqa: E731

    x = torch.rand(R, 3) * 0.1 - 0.05
    F = stub.features(x[None], count=False)
    l2 = (((F - f(c)) ** 2).mean(-1) * stub.score.w).sum(-1)
    assert torch.allclose((stub.score.residual(F) ** 2).sum(-1), l2), "residual"

    eps = 0.01
    Fp, Fm = planners.finite_difference_features(stub, x, eps)
    jac = ((Fp - Fm) / (2 * eps)).view(3 * R, 3 * R)  # row j = d f / d x_j
    err = (jac - torch.diag(1 + 6 * x.flatten() ** 2)).abs().max().item()
    print(f"H={R} finite differences: max error {err:.1e}")
    assert err < 1e-3, ("finite differences", R, err)

    cases = {"default": {}, "GN_STEP=qp": {"GN_STEP": "qp"}, "GN_LOSS=irls": {"GN_LOSS": "irls"},
             "GN_STARTS=2": {"GN_STARTS": "2"}, "GN_SIGMA=0.05": {"GN_SIGMA": "0.05", "GN_ITERS": "10"}}
    for name, env in cases.items():
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        planners.ROLLOUTS = 0
        _, means, _ = planners._gauss_newton(None, None, None, rollout=R, prev_actions=None)
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        err = (means[-1][:R, :3] - c).norm().item()
        print(f"H={R} {name:14s} |x - c| = {err:.1e}, rollouts {planners.ROLLOUTS}")
        assert err < 1e-3, (name, R, err)
print("gauss-newton: ok")
