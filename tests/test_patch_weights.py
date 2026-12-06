"""Patch weighting (core.patch_weights, PLAN_PATCH_POW) on random tensors, without the world model (CPU).

    REPO=<robo_jepa clone> python tests/test_patch_weights.py

Checks: patch_weights has mean 1 per view, gives an unchanged patch weight 0 and follows its formula; a Scorer without
weights computes exactly what it did before patch weighting existed, and one with all weights 1 the same values; with
weights, J, J2, the sims and ||r||^2 are the weighted sums they claim to be; cem()'s objective patch_l1 equals the
Scorer's weighted sims.
"""

import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import torch  # noqa: E402

import core  # noqa: E402

torch.manual_seed(0)
V, H, W, C = 2, 3, 4, 5
P, D = H * W, H * W * C
goal = torch.randn(1, 1, V, H, W, C)
obs = torch.randn(1, 1, V, H, W, C)
obs[0, 0, 1, 2, 3] = goal[0, 0, 1, 2, 3]  # view 1, patch (2, 3) already at the goal
state = SimpleNamespace(features=obs)

d = (goal[0, 0] - obs[0, 0]).abs().mean(-1).flatten(1)  # [V, P]
for q in (1.0, 4.0):
    pw = core.patch_weights(state, goal, q)
    assert pw.shape == (V, P), pw.shape
    assert torch.allclose(pw.mean(-1), torch.ones(V)), pw.mean(-1)
    assert pw[1, 2 * W + 3] == 0, pw[1, 2 * W + 3]
    assert torch.allclose(pw, d**q / (d**q).mean(-1, keepdim=True))

vw = [0.3, 0.7]
F = torch.randn(6, V, D)
g = goal.flatten(3, 5)[:, 0]
w = torch.tensor(vw)
plain = core.Scorer(goal, vw, "cpu")
s0 = (w / D).sqrt()[None, :, None]
before = {"J": ((F - g).abs().mean(-1) * w).sum(-1), "J2": ((F - g).square().mean(-1) * w).sum(-1),
          "per_view_sims": -(F - g).abs().mean(-1), "residual": ((F - g) * s0).flatten(1)}
ones = core.Scorer(goal, vw, "cpu", torch.ones(V, P))
for f, ref in before.items():
    assert torch.equal(getattr(plain, f)(F), ref), f
    assert torch.allclose(getattr(ones, f)(F), ref, atol=1e-6), f

pw = core.patch_weights(state, goal, 4.0)
s = core.Scorer(goal, vw, "cpu", pw)
wfull = pw.repeat_interleave(C, dim=1)[None]  # [1, V, D]
assert torch.allclose(s.J(F), (((F - g).abs() * wfull).mean(-1) * w).sum(-1), atol=1e-6)
assert torch.allclose(s.J2(F), (((F - g) ** 2 * wfull).mean(-1) * w).sum(-1), atol=1e-5)
assert torch.allclose(s.per_view_sims(F), -((F - g).abs() * wfull).mean(-1), atol=1e-6)
assert torch.allclose((s.residual(F) ** 2).sum(-1), s.J2(F), atol=1e-5)

objective = core.patch_l1(pw, goal)  # cem() calls it with goal [1, 1, V, D] and states [samples, 1, V, D]
assert torch.equal(objective(goal.flatten(3, 5), F[:, None]), s.per_view_sims(F)[:, None])
print("test_patch_weights: all checks passed")
