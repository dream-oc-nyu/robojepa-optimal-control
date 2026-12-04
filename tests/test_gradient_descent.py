"""Gradient descent (gd) of planners.py on a stub problem with a known optimum, without the world model (CPU).

    REPO=<robo_jepa clone> python tests/test_gradient_descent.py

The stub's "features" are the actions themselves and J(x) = sum over the plan's steps of (x - c)' A (x - c), a
quadratic with its optimum c inside the box. Checks: _gradient_descent, started from the zero action, ends close to
c, with central differences and with the smoothed gradient (GD_SIGMA > 0); and after a few steps it is where
torch.optim.SGD is with the same learning rate (central differences are exact on a quadratic).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import planners  # noqa: E402

c = torch.tensor([[0.05, -0.08, 0.02], [0.1, 0.0, -0.03]])
A = torch.tensor([[1.0, 0.3, 0.0], [0.3, 2.0, 0.1], [0.0, 0.1, 0.5]])


class Score:
    def J(self, F):
        d = F - c
        return torch.einsum("nhi,ij,nhj->n", d, A, d)

    def per_view_sims(self, F):
        return -self.J(F)[:, None]


class Stub:
    box, maxnorm, device, score = 0.3, 0.3, "cpu", Score()

    def features(self, X, count=True):
        if count:
            planners.ROLLOUTS += len(X)
        return X


planners._problem = lambda *a, **k: Stub()  # noqa: E731


def solve(**env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    planners.ROLLOUTS, planners.TRACE[:] = 0, []
    _, means, _ = planners._gradient_descent(None, None, None, rollout=2, prev_actions=None)
    for k, v in old.items():
        os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return means[-1][:, :3].double()


err = (solve(GD_LR=0.3, GD_ITERS=60) - c).abs().max().item()
print(f"reaches the optimum: max |x - c| = {err:.1e}, rollouts {planners.ROLLOUTS}")
assert err < 0.01, err

torch.manual_seed(0)
err = (solve(GD_LR=0.3, GD_ITERS=60, GD_SIGMA=0.05, GD_SIGMA_DECAY=0.9) - c).abs().max().item()
print(f"reaches it with the smoothed gradient: max |x - c| = {err:.1e}, rollouts {planners.ROLLOUTS}")
assert err < 0.01, err

K, lr = 6, 0.05
mine = solve(GD_LR=lr, GD_ITERS=K, GD_EPS=0.001)
p = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
sgd = torch.optim.SGD([p], lr=lr)
for _ in range(K):
    sgd.zero_grad()
    d = p - c.double()
    torch.einsum("hi,ij,hj->", d, A.double(), d).backward()
    sgd.step()
gap = (mine - p.detach()).abs().max().item()
print(f"same as torch.optim.SGD after {K} steps: max gap {gap:.1e} (moved {p.detach().abs().max().item():.3f})")
assert gap < 1e-5, gap
print("gradient descent: ok")
