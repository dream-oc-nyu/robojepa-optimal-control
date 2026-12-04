"""Checks gauss_newton.smoothed_jacobian on residuals with a known Jacobian, without the world model (CPU, seconds).

    REPO=<robo_jepa clone> python tests/test_smoothed_jacobian.py

1. Linear residual r(x) = A x + b: the least-squares fit is exact for any sigma, so the estimate equals A.
2. Quadratic residual r_i(x) = (x - c_i)^2 summed per coordinate: the smoothed Jacobian at x is the Jacobian at x
   (smoothing a quadratic adds a constant), so the estimate converges to 2 (x - c_i) as samples grow.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import gauss_newton  # noqa: E402


class Stub:
    """the two methods smoothed_jacobian uses: features(X [N, 1, 3]) -> [N, 1, m], score.residual(F) -> [N, m]."""

    def __init__(self, fn):
        self.fn = fn
        self.score = self

    def features(self, X, count=True):
        return self.fn(X.view(len(X), -1))[:, None, :]

    def residual(self, F):
        return F.flatten(1)


torch.manual_seed(0)
A, b = torch.randn(3, 50), torch.randn(50)
lin = Stub(lambda X: X @ A + b)
x = torch.tensor([[0.02, -0.05, 0.08]])
r = lin.features(x[None]).flatten()
for sigma in (0.001, 0.05, 0.3):
    G = gauss_newton.smoothed_jacobian(lin, x, r, sigma, 16)
    err = (G - A).abs().max().item()
    print(f"linear, sigma {sigma}: max |G - A| = {err:.2e}")
    assert err < 1e-3, err

C = torch.randn(50, 3) * 0.05
quad = Stub(lambda X: ((X[:, None, :] - C[None]) ** 2).sum(-1))
r = quad.features(x[None]).flatten()
true = (2 * (x.flatten()[None] - C)).T  # [3, 50], row j = dr/dx_j
for samples in (32, 4096):
    G = gauss_newton.smoothed_jacobian(quad, x, r, 0.05, samples)
    rel = ((G - true).norm() / true.norm()).item()
    print(f"quadratic, sigma 0.05, {samples} samples: relative error {rel:.3f}")
assert rel < 0.1, rel
print("smoothed_jacobian: ok")
