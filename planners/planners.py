"""Planners that stand in for mpc_utils.cem inside the official policy_client.py: same arguments, same return value
(rewards, means, stds). run_client.py swaps the one named by PLANNER in; the official code stays untouched.

Planners (PLANNER=<name>, see PLANNERS):
    cem      the official CEM, the baseline
    cmaes    CMA-ES
    gd       gradient descent on the central-difference gradient of J; with GD_SIGMA > 0 on the sampled gradient
             of the Gaussian-smoothed J (gd_gradient)
    gn       Gauss-Newton on the l2 residual; with GN_SIGMA > 0 its Jacobian comes from
             Gaussian smoothing ("smoothed GN", gn_solve)
    mppi     MPPI: samples around the current plan, weighted by exp(-J / temperature)

To add one, write a function with cem()'s signature, planner(world_model, wm_state, goal_features, **kw), that
returns (rewards, means, stds) as cem() does, and add it to PLANNERS. `_problem` gives what a planner needs:
`problem.features(X)` rolls plans X [N, R, 3] (the translation of each of R steps) through the predictor, and
`problem.score.J(F)` is the cost cem() minimizes: the view-weighted mean l1 distance between the last predicted
features and the goal features (lower is better).
What every planner shares: `initial_x` (the start, from the client's previous plan), `project` (back inside the box
below), `_result` (the plan -> cem()'s return value), `TRACE` (append (rollouts so far, J) after each iteration; it
goes into the log), `_fp32` (run the planner under `with _fp32():`, see PLAN_FP32).

The world model only sees translation inside a box: with the franka_omron embodiment the preprocessor divides each
world-model step's action by 0.05 m and clips to [-1, 1] (embodiment_preprocessing.py). So J is flat in any
coordinate beyond +-0.05 * action_repeat, and its derivative there is zero. The planners therefore search that box
per step (projected), intersected with cem()'s maxnorm ball. Embodiments that pass metres through unclipped
(franka_omron_state_delta, used for ObstacleReach and ObjectPush) set the box with PLAN_BOX instead.

Environment variables:
    PLANNER           the entry of PLANNERS to use (default cem; read by run_client.py)
    CMA_SAMPLES, CMA_ITERS, CMA_SIGMA
                      CMA-ES (_cmaes)
    GD_LR, GD_ITERS, GD_EPS
                      gradient descent (_gradient_descent)
    GD_SIGMA, GD_SAMPLES, GD_SIGMA_DECAY
                      its gradient from Gaussian smoothing (off at GD_SIGMA=0)
    GN_ITERS, GN_EPS, GN_LOSS (l2 | irls), GN_STARTS
                      Gauss-Newton (_gauss_newton, gn_solve)
    GN_SIGMA, GN_SAMPLES, GN_SIGMA_DECAY
                      its Jacobian from Gaussian smoothing (off at GN_SIGMA=0)
    GN_STEP           clip (default): the unconstrained step, then projected; qp: the step minimized over the box
                      (box_qp)
    MPPI_SAMPLES, MPPI_ITERS, MPPI_SIGMA, MPPI_DECAY, MPPI_TEMP
                      MPPI (_mppi)
    PLAN_BOX          the per-coordinate box (default 0.05 * action_repeat; run_task.sh sets 0.3 for obstacle, push)
    PLAN_CHUNK        batch size of the rollouts made here (default 32)
    PLAN_FP32         1 (default): the planners run in fp32, the fp16 KV cache cast up; 0: under the caller's fp16
                      autocast, as cem()
    PLAN_LOG          one JSON line per planning call (set by run_task.sh)
    PLAN_SEED_OFFSET  k (default 0): a different random draw on the same setup

Every planning call of a known setup seed first seeds Python's, numpy's and torch's generators from (seed, step,
PLAN_SEED_OFFSET) (make_planner), so the random samples depend on the call alone, not on what the process ran
before.
"""

import itertools
import json
import os
import random
import time

import numpy as np
import torch

from app.robo_jepa.embodiment_preprocessing import _ROBOCASA_OSC_POS_MAX as BOX  # 0.05, see the docstring
from app.robo_jepa.mpc import mpc_utils

_cem = mpc_utils.cem  # the original, taken before run_client.py swaps the module attribute

ROLLOUTS = 0  # predictor rollouts spent by the planners in the current call
TRACE = []  # (rollouts so far, J) after each iteration of the current call


def _env(name, default):
    return type(default)(os.environ.get(name, default))


# ── scoring ────────────────────────────────────────────────────────────────────────────────────────────


def rollout_features(wm_state, actions, step_func, device, use_cache, repeat=1, count=True, every=False):
    """actions [N, R, 7] -> features of the last predicted step, [N, V, D] in fp32. Each action is applied as
    `repeat` world-model steps of action / repeat, as cem() does with action_repeat. every=True: the features of
    every plan step instead, concatenated along the last axis, [N, V, R*D] (make_planner's per-step log)."""
    global ROLLOUTS
    chunk = _env("PLAN_CHUNK", 32)
    outs = []
    for i in range(0, len(actions), chunk):
        a = actions[i : i + chunk]
        history = wm_state.repeat(len(a)).to(device)  # repeat() already casts the features to fp32
        if history.cache is not None and not torch.is_autocast_enabled("cuda"):
            # the KV cache was filled under fp16 autocast; in an fp32 region its fp16 keys would meet fp32 queries
            c = history.cache
            c.keys, c.values, c.dtype = [k.float() for k in c.keys], [v.float() for v in c.values], torch.float32
        steps = []
        for h in range(a.shape[1]):
            for _ in range(repeat):
                state, history = step_func(
                    a[:, h : h + 1] / repeat, history, no_grad=True, device=device, use_cache=use_cache, batch=100
                )
            steps.append(state.flatten(3, 5)[:, 0].float())
        outs.append(torch.cat(steps, -1) if every else steps[-1])
        del history
    if count:
        ROLLOUTS += len(actions)
    return torch.cat(outs)


class Scorer:
    """J (l1) for one planning problem, as cem() scores its samples, and the scaled residual of the l2 cost."""

    def __init__(self, goal_features, view_weights, device):
        self.goal = goal_features.flatten(3, 5)[:, 0].float().to(device)  # [1, V, D]
        V, D = self.goal.shape[1:]
        w = torch.full((V,), 1.0 / V) if view_weights is None else torch.tensor(view_weights, dtype=torch.float32)
        self.w = w.to(device)
        self.s = (self.w / D).sqrt()[None, :, None]  # residual scale, so that ||r||^2 = sum_v w_v mean (f - g)^2

    def J(self, F):  # [N]
        return ((F - self.goal).abs().mean(-1) * self.w).sum(-1)

    def per_view_sims(self, F):  # [N, V], what cem() returns as rewards (higher is better)
        return -(F - self.goal).abs().mean(-1)

    def residual(self, F):  # [N, V*D]; ||r||^2 = the l2 cost
        return ((F - self.goal) * self.s).flatten(1)


# ── action vector <-> planner actions ──────────────────────────────────────────────────────────────────


def to_actions(X):
    """translation [N, R, 3] -> planner actions [N, R, 7] (rotation and gripper zero, as in translation_only)."""
    return torch.cat([X, torch.zeros(*X.shape[:2], 4, device=X.device)], dim=-1)


def project(X, box, maxnorm):
    """onto what the world model can see: the box [-box, box] per coordinate, intersected with cem()'s ball."""
    X = X.clamp(-box, box)
    n = X.norm(dim=-1, keepdim=True)
    return torch.where(n < maxnorm, X, X / n * maxnorm)


def initial_x(prev_actions, R, box, device):
    x = torch.zeros(R, 3, device=device)
    if prev_actions is not None and len(prev_actions):
        k = min(len(prev_actions), R)
        x[:k] = prev_actions[:k, :3].to(device)
    return x.clamp(-box, box)


def finite_difference_features(problem, x, eps):
    """features at c + eps e_j and c - eps e_j for every coordinate j: two [n, V, D] tensors. The centre c is x
    pulled inside the box by eps, so that no difference straddles the clipping kink at the box edge."""
    n = x.numel()
    c = x.clamp(-problem.box + eps, problem.box - eps).flatten()
    E = torch.eye(n, device=x.device) * eps
    X = torch.cat([c + E, c - E]).view(2 * n, *x.shape)
    F = problem.features(X)
    return F[:n], F[n:]


class Problem:
    """one planning call: start state, goal, and how to roll actions out."""

    def __init__(self, wm_state, goal_features, view_weights, step_func, device, use_cache, maxnorm, repeat):
        self.wm_state, self.step_func, self.device, self.use_cache = wm_state, step_func, device, use_cache
        self.maxnorm, self.repeat = maxnorm, repeat
        # what the model sees of a planner action, per coordinate. PLAN_BOX overrides it for embodiments that do not
        # clip (franka_omron_state_delta, ObstacleReach: translation passes to the model in metres, so the only bound
        # left is cem()'s maxnorm ball, which project() applies too)
        self.box = _env("PLAN_BOX", BOX * repeat)
        self.score = Scorer(goal_features, view_weights, device)

    def features(self, X, count=True, every=False):  # X [N, R, 3]
        return rollout_features(self.wm_state, to_actions(X), self.step_func, self.device, self.use_cache,
                                self.repeat, count, every)


def _result(problem, x, F=None):
    """the (rewards, means, stds) triple policy_client expects, for the plan x."""
    if F is None:
        F = problem.features(x[None], count=False)
    sims = problem.score.per_view_sims(F)[0].cpu()
    plan = to_actions(x[None])[0].cpu()
    return [sims], [plan], [torch.zeros_like(plan)]


# ── Gauss-Newton ───────────────────────────────────────────────────────────────────────────────────────


def box_qp(H, g, lo, hi):
    """min 1/2 d'Hd + g'd subject to lo <= d <= hi, H positive definite. For a few coordinates every active set is
    tried (each coordinate free, at lo or at hi; 27 for one Reach step) and the best feasible solution kept: the
    KKT point is one of them. Projecting the unconstrained step instead can turn it away from descent."""
    dev = g.device
    H, g, lo, hi = H.double().cpu(), g.double().cpu(), lo.double().cpu(), hi.double().cpu()
    n = len(g)
    if n > 6:
        return torch.linalg.solve(H, -g).clamp(lo, hi).float().to(dev)
    best, best_q = torch.zeros(n, dtype=torch.float64), 0.0  # d = 0 is feasible: x is inside the box
    for pattern in itertools.product((0, 1, 2), repeat=n):
        p = torch.tensor(pattern)
        free = p == 0
        d = torch.where(p == 1, lo, hi)
        if free.any():
            d[free] = torch.linalg.solve(H[free][:, free], -(g[free] + H[free][:, ~free] @ d[~free]))
        if (d < lo - 1e-12).any() or (d > hi + 1e-12).any():
            continue
        q = (0.5 * d @ H @ d + g @ d).item()
        if q < best_q:
            best, best_q = d, q
    return best.float().to(dev)


def smoothed_jacobian(problem, x, r, sigma, samples):
    """dr/dx of the Gaussian-smoothed residual, [n, m]: the least-squares linear fit of r over x + sigma eps_i,
    eps_i ~ N(0, I), i = 1..samples (the linearization of the trajectory bundle method).
    The points are not projected: beyond the box the model sees them clipped, and that flat region is part of what
    the smoothing averages over."""
    n = x.numel()
    D = torch.randn(samples, n, device=x.device) * sigma
    F = problem.features((x.flatten()[None] + D).view(samples, *x.shape))
    dR = problem.score.residual(F) - r[None]  # [samples, m]
    with torch.autocast("cuda", enabled=False):
        return torch.linalg.pinv(D.double()).float() @ dR.float()  # [n, samples] @ [samples, m]


def gn_solve(problem, x, iters, eps, loss="l2"):
    """Gauss-Newton from x. Each iteration: a central-difference Jacobian (2n rollouts), then five step sizes (the
    damping values `lams`) tried in one batch (5 rollouts); keep the best if it lowers the cost, else stop.

    loss="l2" minimizes ||r||^2 (Gauss-Newton proper); loss="irls" reweights by 1/|r| each iteration, i.e.
    Gauss-Newton on the l1 objective J itself (iteratively reweighted least squares).
    GN_SIGMA > 0: the Jacobian of the Gaussian-smoothed residual instead (smoothed_jacobian, GN_SAMPLES rollouts),
    sigma multiplied by GN_SIGMA_DECAY after every iteration; an iteration whose best step does not lower the cost
    keeps x and goes on at the smaller sigma (down to 1e-3) instead of stopping."""
    score = problem.score
    F = problem.features(x[None])
    r = score.residual(F)[0]
    best_J = score.J(F)[0].item()
    TRACE.append((ROLLOUTS, best_J))
    lams = torch.tensor([1e-6, 1e-3, 1e-2, 1e-1, 1.0], device=x.device)  # > 0: a coordinate can be flat
    sigma, samples, decay = _env("GN_SIGMA", 0.0), _env("GN_SAMPLES", 32), _env("GN_SIGMA_DECAY", 0.7)
    for _ in range(iters):
        if sigma > 0:
            Jac = smoothed_jacobian(problem, x, r, sigma, samples)
            sigma *= decay
        else:
            Fp, Fm = finite_difference_features(problem, x, eps)
            Jac = (score.residual(Fp) - score.residual(Fm)) / (2 * eps)  # [n, m], row j = dr/dx_j
        with torch.autocast("cuda", enabled=False):  # sums over 10^6 residuals: never in fp16
            Jac, r32 = Jac.float(), r.float()
            if loss == "irls":
                c = score.s.expand_as(F).flatten() / r32.abs().clamp_min(1e-6)  # J = sum s_i |r_i| ~ sum c_i r_i^2 / 2
                A, g = (Jac * c) @ Jac.T, Jac @ (c * r32)
            else:
                A, g = Jac @ Jac.T, Jac @ r32
            mu = A.diagonal().mean().clamp_min(1e-12)
            n = A.shape[0]
            I = torch.eye(n, device=x.device)
            if _env("GN_STEP", "clip") == "qp":  # the damped model minimized over the box itself
                lo, hi = -problem.box - x.flatten(), problem.box - x.flatten()
                steps = torch.stack([box_qp(A + lam * mu * I, g, lo, hi) for lam in lams])
            else:  # the unconstrained step, projected onto the box below
                steps = torch.stack([torch.linalg.solve(A + lam * mu * I, -g) for lam in lams])
        cand = project(x[None] + steps.view(-1, *x.shape), problem.box, problem.maxnorm)
        Fc = problem.features(cand)
        cost = score.J(Fc) if loss == "irls" else (score.residual(Fc) ** 2).sum(-1)
        now = score.J(F)[0] if loss == "irls" else (r**2).sum()
        k = int(cost.argmin())
        if cost[k] >= now:
            if sigma >= 1e-3:  # smoothed: a step of the coarse model may miss; stay, retry at the smaller sigma
                continue
            break
        x, F = cand[k], Fc[k : k + 1]
        r = score.residual(F)[0]
        best_J = score.J(F)[0].item()
        TRACE.append((ROLLOUTS, best_J))
    return x, F


def _problem(world_model, wm_state, goal_features, kw):
    if not kw.get("translation_only", True) or kw.get("use_gripper", False):
        raise NotImplementedError("the planners here search translation only (the client's --translation_only)")
    step_func = kw.get("step_func") or world_model.step
    return Problem(wm_state, goal_features, kw.get("view_weights"), step_func, kw.get("device", "cuda"),
                   kw.get("use_cache", True), kw.get("maxnorm", 0.05), kw.get("action_repeat", 1))


def _horizon(kw):
    return min(kw.get("rollout", 3), kw.get("total_steps", 100) - kw.get("global_step", 0))


def _fp32():
    return torch.autocast("cuda", enabled=not _env("PLAN_FP32", 1))


def gauss_newton(world_model, wm_state, goal_features, **kw):
    with _fp32():
        return _gauss_newton(world_model, wm_state, goal_features, **kw)


def _gauss_newton(world_model, wm_state, goal_features, **kw):
    problem = _problem(world_model, wm_state, goal_features, kw)
    R = _horizon(kw)
    x0 = initial_x(kw.get("prev_actions"), R, problem.box, problem.device)
    starts = [x0]
    n_extra = _env("GN_STARTS", 0)  # extra starts: random directions at half the step bound
    if n_extra:
        d = torch.randn(n_extra, R, 3, device=x0.device)
        starts += list(project(d / d.norm(dim=-1, keepdim=True) * problem.maxnorm / 2, problem.box, problem.maxnorm))
    best = None
    for x in starts:
        x, F = gn_solve(problem, x, _env("GN_ITERS", 10), _env("GN_EPS", 0.01), _env("GN_LOSS", "l2"))
        J = problem.score.J(F)[0].item()
        if best is None or J < best[0]:
            best = (J, x, F)
    return _result(problem, best[1], best[2])


# ── MPPI: every sample weighted by exp(-J / temperature) ───────────────────────────────────────────


def mppi(world_model, wm_state, goal_features, **kw):
    with _fp32():
        return _mppi(world_model, wm_state, goal_features, **kw)


def _mppi(world_model, wm_state, goal_features, **kw):
    """From the previous action, MPPI_ITERS iterations of: MPPI_SAMPLES perturbations
    eps_i ~ N(0, sigma^2 I), weights softmax(-(J_i - J_min) / tau), a <- a + sum_i w_i eps_i, projected onto the
    box; sigma multiplied by MPPI_DECAY after each. tau = MPPI_TEMP times the std of the batch's J, so that one
    setting works whatever the scale of J. The samples are not projected: beyond the box the model sees them
    clipped."""
    problem = _problem(world_model, wm_state, goal_features, kw)
    score = problem.score
    x = initial_x(kw.get("prev_actions"), _horizon(kw), problem.box, problem.device)
    M, K = _env("MPPI_SAMPLES", 32), _env("MPPI_ITERS", 10)
    sigma, decay, temp = _env("MPPI_SIGMA", 0.2), _env("MPPI_DECAY", 0.7), _env("MPPI_TEMP", 0.1)
    for _ in range(K):
        E = torch.randn(M, *x.shape, device=x.device) * sigma
        Js = score.J(problem.features(x[None] + E))
        w = torch.softmax(-(Js - Js.min()) / (temp * Js.std().clamp_min(1e-12)), 0)
        x = project((x + (w[:, None, None] * E).sum(0))[None], problem.box, problem.maxnorm)[0]
        sigma *= decay
        TRACE.append((ROLLOUTS, Js.min().item()))
    return _result(problem, x)


# ── gradient descent on a finite-difference or smoothed gradient ───────────────────────────────────────


def gd_gradient(problem, x, eps, sigma=0.0, samples=32):
    """(J(x), g) for gradient_descent, g shaped as x. sigma = 0: J at x from one rollout, g by central differences
    at eps. sigma > 0: the sampled gradient of the Gaussian-smoothed J, 1/(M sigma) sum_i (J(x + sigma eps_i) - J(x))
    eps_i with eps_i ~ N(0, I), i = 1..M = samples, J at x and at the M points in one batch."""
    score = problem.score
    if sigma > 0:
        E = torch.randn(samples, *x.shape, device=x.device)
        Js = score.J(problem.features(torch.cat([x[None], x[None] + sigma * E])))
        return Js[0].item(), ((Js[1:] - Js[0])[:, None, None] * E).mean(0) / sigma
    Fp, Fm = finite_difference_features(problem, x, eps)
    return score.J(problem.features(x[None]))[0].item(), ((score.J(Fp) - score.J(Fm)) / (2 * eps)).view_as(x)


def gradient_descent(world_model, wm_state, goal_features, **kw):
    with _fp32():
        return _gradient_descent(world_model, wm_state, goal_features, **kw)


def _gradient_descent(world_model, wm_state, goal_features, **kw):
    """From the previous action, GD_ITERS iterations of: the gradient g of J at x, then one step x - lr g with
    lr = GD_LR, projected onto the box. The gradient (gd_gradient): by central differences at GD_EPS (2n rollouts,
    + 1 for J(x)); or, with GD_SIGMA > 0, the sampled gradient of the Gaussian-smoothed J (GD_SAMPLES + 1 rollouts),
    sigma starting at GD_SIGMA and multiplied by GD_SIGMA_DECAY after every gradient.
    Returns the best point seen (its J is known: the next gradient's J(x))."""
    problem = _problem(world_model, wm_state, goal_features, kw)
    score = problem.score
    x = initial_x(kw.get("prev_actions"), _horizon(kw), problem.box, problem.device)
    lr, K, eps = _env("GD_LR", 0.3), _env("GD_ITERS", 10), _env("GD_EPS", 0.01)
    sigma, samples, decay = _env("GD_SIGMA", 0.0), _env("GD_SAMPLES", 32), _env("GD_SIGMA_DECAY", 0.7)
    best_J, best_x = float("inf"), x
    for _ in range(K):
        J0, g = gd_gradient(problem, x, eps, sigma, samples)
        sigma *= decay
        if J0 < best_J:
            best_J, best_x = J0, x
        TRACE.append((ROLLOUTS, best_J))
        x = project((x - lr * g)[None], problem.box, problem.maxnorm)[0]
    J = score.J(problem.features(x[None]))[0].item()  # the last step, not yet scored
    if J < best_J:
        best_J, best_x = J, x
    TRACE.append((ROLLOUTS, best_J))
    return _result(problem, best_x)


# ── CMA-ES (Hansen's tutorial, (mu/mu_w, lambda) with rank-one + rank-mu updates and step-size control) ──


def cmaes(world_model, wm_state, goal_features, **kw):
    with _fp32():
        return _cmaes(world_model, wm_state, goal_features, **kw)


def _cmaes(world_model, wm_state, goal_features, **kw):
    """From the previous action, CMA_ITERS generations of CMA_SAMPLES (lambda) samples of N(m, sigma^2 C), sigma
    starting at CMA_SIGMA; the standard default weights and learning rates for dimension n (Hansen 2016, "The CMA
    evolution strategy: a tutorial", table 1), in float64 on the planner's device. Samples are projected onto the
    box before they are scored (the mean update uses the projected points). Returns the best point seen."""
    problem = _problem(world_model, wm_state, goal_features, kw)
    score = problem.score
    x0 = initial_x(kw.get("prev_actions"), _horizon(kw), problem.box, problem.device)
    shape, n, dev = x0.shape, x0.numel(), x0.device
    lam, K, sigma = _env("CMA_SAMPLES", 32), _env("CMA_ITERS", 10), _env("CMA_SIGMA", 0.1)
    mu = lam // 2
    w = torch.log(torch.tensor(mu + 0.5, dtype=torch.float64)) - torch.log(torch.arange(1, mu + 1, dtype=torch.float64))
    w = (w / w.sum()).to(dev)
    mueff = 1 / (w**2).sum().item()
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, (((mueff - 1) / (n + 1)) ** 0.5) - 1) + cs
    chiN = n**0.5 * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = x0.flatten().double()
    C, pc, ps = torch.eye(n, dtype=torch.float64, device=dev), torch.zeros(n, dtype=torch.float64, device=dev), \
        torch.zeros(n, dtype=torch.float64, device=dev)
    best_J, best_x = float("inf"), x0
    for g in range(1, K + 1):
        eigval, B = torch.linalg.eigh(C)
        D = eigval.clamp_min(1e-20).sqrt()
        Z = torch.randn(lam, n, dtype=torch.float64, device=dev)
        Y = (Z * D) @ B.T  # ~ N(0, C)
        X = project((m + sigma * Y).float().view(lam, *shape), problem.box, problem.maxnorm)
        Js = score.J(problem.features(X))
        order = torch.argsort(Js)
        if Js[order[0]].item() < best_J:
            best_J, best_x = Js[order[0]].item(), X[order[0]]
        Xs = X.view(lam, n).double()[order[:mu]]
        m_old, m = m, (w[:, None] * Xs).sum(0)
        y_w = (m - m_old) / sigma
        Cinvsqrt = B @ torch.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + (cs * (2 - cs) * mueff) ** 0.5 * (Cinvsqrt @ y_w)
        hsig = float(ps.norm() / (1 - (1 - cs) ** (2 * g)) ** 0.5 / chiN < 1.4 + 2 / (n + 1))
        pc = (1 - cc) * pc + hsig * (cc * (2 - cc) * mueff) ** 0.5 * y_w
        Yk = (Xs - m_old) / sigma
        C = ((1 - c1 - cmu) * C + c1 * (torch.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (w[:, None, None] * Yk[:, :, None] * Yk[:, None, :]).sum(0))
        C = (C + C.T) / 2
        sigma *= float(torch.exp(torch.tensor((cs / damps) * (ps.norm().item() / chiN - 1))))
        TRACE.append((ROLLOUTS, best_J))
    return _result(problem, best_x)


PLANNERS = {"cem": _cem, "cmaes": cmaes, "gd": gradient_descent, "gn": gauss_newton, "mppi": mppi}


# ── the wrapper run_client.py installs as mpc_utils.cem ───────────────────────────────────────────────


def make_planner(name):
    """PLANNERS[name], with one JSON line per planning call appended to PLAN_LOG: setup seed, step, the call's random
    seed, wall-clock time, predictor rollouts, the GPU memory allocated when the call starts and its peak during the
    call (PyTorch tensors only, torch.cuda.max_memory_allocated; the difference is what the planner itself needs),
    J of the executed plan (J_exec), the model's J after each of its steps (J_steps), the executed action, J after
    each iteration (trace: (rollouts so far, J), from TRACE; for CEM the mean J of the elites per iteration), and for
    CEM that mean in its last iteration (J_elite).

    The client runs its task files in sorted(os.listdir()) order (policy_client.py), not in the order the seeds
    were listed: ts10.json before ts3.json. TASK_DIR (run_task.sh) recovers each call's seed from that order."""
    plan = PLANNERS[name]
    calls, episode = [0], [-1]
    task_dir = os.environ.get("TASK_DIR")
    seeds = [int(f[2:-5]) for f in sorted(os.listdir(task_dir)) if f.endswith(".json")] if task_dir else None

    def planner(world_model, wm_state, goal_features, **kw):
        global ROLLOUTS
        step = kw.get("global_step", 0)  # 0 at the first call of every episode
        episode[0] += step == 0
        seed = seeds[episode[0]] if seeds and episode[0] < len(seeds) else None  # bookkeeping must never raise
        rng_seed = None if seed is None else 1000 * seed + step + 1_000_000 * _env("PLAN_SEED_OFFSET", 0)
        if rng_seed is not None:  # cem() samples from the global generators (np.random, torch.randn)
            random.seed(rng_seed)
            np.random.seed(rng_seed)
            torch.manual_seed(rng_seed)  # CUDA generators too
        ROLLOUTS, TRACE[:] = 0, []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem_start = torch.cuda.memory_allocated()
        t = time.time()
        rewards, means, stds = plan(world_model, wm_state, goal_features, **kw)
        torch.cuda.synchronize()
        seconds = time.time() - t
        mem_peak = torch.cuda.max_memory_allocated()
        if name == "cem":
            rollouts = kw["cem_steps"] * kw["samples"] * kw.get("num_batches", 1) * kw.get("world_size", 1)
        else:
            rollouts = ROLLOUTS
        problem = _problem(world_model, wm_state, goal_features, kw)
        x = means[-1][: _horizon(kw), :3].to(problem.device)
        # J after each step of the executed plan, from one rollout (not counted); J_exec is the last one
        Fs = problem.features(x[None], count=False, every=True)  # [1, V, R*D]
        D = problem.score.goal.shape[-1]
        J_steps = [problem.score.J(Fs[..., h * D : (h + 1) * D]).item() for h in range(Fs.shape[-1] // D)]
        rec = dict(planner=name, call=calls[0], seed=seed, rng_seed=rng_seed, global_step=step,
                   seconds=round(seconds, 3), rollouts=rollouts, gpu_mem_start_gb=round(mem_start / 1e9, 3),
                   gpu_mem_peak_gb=round(mem_peak / 1e9, 3), J_exec=J_steps[-1], J_steps=J_steps,
                   action=x.flatten().tolist(), trace=list(TRACE))
        if name == "cem":
            # cem() returns, per iteration, the per-view reward averaged over its elites (higher is better): the trace
            # the other planners log, (rollouts so far, J)
            w = problem.score.w.cpu()
            rec["J_elite"] = -(rewards[-1].float() * w).sum().item()
            per_iter = kw["samples"] * kw.get("num_batches", 1) * kw.get("world_size", 1)
            rec["trace"] = [(per_iter * (i + 1), -(r.float().cpu() * w).sum().item()) for i, r in enumerate(rewards)]
        log = os.environ.get("PLAN_LOG")
        if log:
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        calls[0] += 1
        return rewards, means, stds

    return planner
