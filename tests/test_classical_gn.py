"""CPU unit tests for classical Gauss-Newton comparators, Ray-GN MAP prior, and PLAN_PATCH_POW parity.

Run with:
    pytest tests/test_classical_gn.py tests/test_planners.py -v
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from planners import classical_gn, core, gauss_newton, ray_gn


# ── Helpers & synthetic world-model harnesses ──────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _isolate_core_state():
    saved_env = dict(os.environ)
    for k in list(os.environ.keys()):
        if k.startswith("PLAN_") or k in ("PLANNER", "EMBODIMENT", "TASK_DIR"):
            os.environ.pop(k, None)
    core.ROLLOUTS = 0
    core.BACKWARDS = 0
    core.TRACE[:] = []
    core.EXTRA.clear()
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        core.ROLLOUTS = 0
        core.BACKWARDS = 0
        core.TRACE[:] = []
        core.EXTRA.clear()


@contextlib.contextmanager
def env_override(**updates):
    old = {}
    for k, v in updates.items():
        old[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    try:
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class _RecordingProblem:
    """Minimal Problem wrapping an arbitrary batch feature map F(X [N, R, 3]) -> [N, V, D].

    Counts both total rollouts (`rollout_count` + `core.ROLLOUTS`) and distinct sequential
    batch calls (`batch_calls`) so parallel vs. sequential line-search calls are verified directly.
    """

    def __init__(
        self,
        feature_fn,
        goal_features: torch.Tensor,
        domain: core.ActionDomain,
        R: int = 1,
        view_weights=None,
        patch_w: torch.Tensor | None = None,
        wm_state=None,
    ):
        self._feature_fn = feature_fn
        self.device = torch.device("cpu")
        self.domain = domain
        self.R = R
        self.box = domain.radius
        self.maxnorm = domain.radius
        self.wm_state = wm_state
        self.kw = {}
        self.score = core.Scorer(goal_features, view_weights, self.device, patch_w=patch_w)
        self.rollout_count = 0
        self.batch_calls = 0
        self.batch_sizes: list[int] = []

    def features(self, X: torch.Tensor, count: bool = True, every: bool = False) -> torch.Tensor:
        if every:
            raise NotImplementedError("every=True not used in synthetic problem")
        F = self._feature_fn(X)
        if count:
            self.rollout_count += int(X.shape[0])
            self.batch_calls += 1
            self.batch_sizes.append(int(X.shape[0]))
            core.ROLLOUTS += int(X.shape[0])
        return F


def _linear_feature_map(A: torch.Tensor):
    """A: [V, D, 3*R] -> maps X [N, R, 3] to F [N, V, D]."""
    def fn(X: torch.Tensor) -> torch.Tensor:
        u = X.reshape(X.shape[0], -1).float()
        return torch.einsum("vdk,nk->nvd", A, u)
    return fn


def _to_goal_6d(F_one: torch.Tensor, H: int = 1, W: int | None = None, C: int = 1) -> torch.Tensor:
    """Convert [1, V, D] features to [1, 1, V, H, W, C] expected by core.Scorer."""
    N, V, D = F_one.shape
    assert N == 1
    if W is None:
        W = D // (H * C)
    assert H * W * C == D
    return F_one.reshape(1, 1, V, H, W, C)


# ── 1. Exact KKT optimality of gn_tr constrained subproblem solver ─────────────────────────────────────


@pytest.mark.parametrize("kind", ["box", "ball"])
@pytest.mark.parametrize("R", [1, 5])
@pytest.mark.parametrize("regime", ["well_cond", "ill_cond", "rank_deficient", "zero_hessian"])
def test_tr_subproblem_exact_kkt_optimality(kind: str, R: int, regime: str):
    """solve_trust_region_qp satisfies exact primal feasibility and KKT optimality to < 1e-7 across all regimes."""
    regime_idx = {"well_cond": 0, "ill_cond": 1, "rank_deficient": 2, "zero_hessian": 3}[regime]
    rng = np.random.default_rng(100 + 17 * R + (0 if kind == "box" else 1) + 7 * regime_idx)
    n = 3 * R
    radius = 0.10 if kind == "box" else 0.30
    domain = core.ActionDomain(kind=kind, radius=radius, maxnorm=radius)

    # Construct orthogonal eigenbasis for exact control of conditioning / rank
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    if regime == "well_cond":
        eigs = np.geomspace(1.0, 20.0, n)
    elif regime == "ill_cond":
        eigs = np.geomspace(1e-2, 1e4, n)  # kappa = 1e6
    elif regime == "rank_deficient":
        eigs = np.zeros(n, dtype=np.float64)
        eigs[n // 2 :] = np.geomspace(0.5, 50.0, n - n // 2)
    else:
        eigs = np.zeros(n, dtype=np.float64)
    H = (Q * eigs[None, :]) @ Q.T
    H = 0.5 * (H + H.T)

    # Test all 4 active-set scenarios:
    #   (interior, TR-only, domain-only, both-TR-and-domain-simultaneously-active)
    scenarios = [
        # (u_scale, g_scale, delta)
        (0.1 * radius, 0.02, 0.8 * radius),    # interior / mild
        (0.1 * radius, 25.0, 0.25 * radius),   # TR boundary binds strictly inside C
        (0.92 * radius, 8.0, 1.5 * radius),    # domain C binds strictly inside TR ball
        (0.85 * radius, 40.0, 0.45 * radius),  # BOTH domain C and TR ball bind simultaneously
    ]

    for s_idx, (u_scale, g_scale, delta) in enumerate(scenarios):
        u_raw = rng.standard_normal(n)
        u_raw = u_raw / max(np.linalg.norm(u_raw), 1e-12) * u_scale
        u = domain.project_numpy(u_raw)
        g = rng.standard_normal(n) * g_scale
        if s_idx >= 2:
            # Bias -g outward along u so domain C actively binds
            g = g - g_scale * (u / max(np.linalg.norm(u), 1e-12))

        p_star, p_unc_norm, hit_boundary = classical_gn.solve_trust_region_qp(
            H, g, u, delta, domain, max_iters=300, tol=1e-11
        )

        # 1. Exact primal feasibility in both B(0, delta) and C - u
        p_norm = float(np.linalg.norm(p_star))
        assert p_norm <= delta + 1e-10, f"{kind}/{R}/{regime}/s{s_idx}: ||p||={p_norm} > delta={delta}"
        assert domain.contains_numpy(u + p_star, tol=1e-10), f"{kind}/{R}/{regime}/s{s_idx}: u+p outside C"
        assert math.isfinite(p_unc_norm)
        assert hit_boundary == (p_norm >= 0.99 * delta)

        # 2. Predicted reduction must be non-negative (p=0 is feasible with q(0)=0)
        q_star = float(0.5 * np.dot(p_star, H @ p_star) + np.dot(g, p_star))
        assert q_star <= 1e-12, f"Non-decreasing TR step: q(p*)={q_star}"

        # 3. Exact projected-gradient KKT fixed-point condition: ||p* - Pi_K(p* - gamma (H p* + g))|| < 1e-7
        grad = H @ p_star + g
        L = float(np.max(eigs)) if np.max(eigs) > 1e-12 else 1.0
        gamma = 1.0 / max(L, 1.0)
        p_pg = classical_gn.project_tr_domain(p_star - gamma * grad, u, delta, domain)
        kkt_res = float(np.linalg.norm(p_pg - p_star))
        assert kkt_res < 1e-7, f"{kind}/{R}/{regime}/s{s_idx}: KKT residual={kkt_res:.3e}"

        # 4. Direct variational inequality against random feasible points q in K:
        #    grad(p*)^T (q - p*) >= 0  and  q_val(q) >= q_val(p*)
        for _ in range(60):
            z = rng.standard_normal(n) * (2.0 * radius)
            q_feas = classical_gn.project_tr_domain(z, u, delta, domain)
            vi = float(np.dot(grad, q_feas - p_star))
            q_feas_val = float(0.5 * np.dot(q_feas, H @ q_feas) + np.dot(g, q_feas))
            scale = max(1.0, abs(q_star), float(np.linalg.norm(grad)) * delta)
            assert vi >= -1e-6 * scale, f"{kind}/{R}/{regime}/s{s_idx}: VI violation={vi:.3e}"
            assert q_feas_val >= q_star - 1e-8 * scale


# ── 2. MAP prior exact gradient & Hessian consistency + closed-form MAP minimizer ──────────────────────


def test_ray_gn_map_prior_exact_fd_gradient_and_hessian():
    """Verify exact gradient and Hessian of regularized objective (0.5 * reg_u ||u||^2 + 0.5 * reg_smooth ||Du||^2)
    against (H_gn + R_mat, g_gn + R_mat @ u) to machine precision, and verify exact MAP minimizer recovery."""
    torch.manual_seed(17)
    R, V, P, C = 5, 2, 4, 4
    D = P * C
    n = 3 * R
    A = torch.randn(V, D, n, dtype=torch.float32) * 0.4
    u_ref = torch.randn(R, 3, dtype=torch.float32) * 0.08
    goal_1vd = _linear_feature_map(A)(u_ref.unsqueeze(0))
    goal_6d = _to_goal_6d(goal_1vd, H=1, W=P, C=C)
    vw = torch.tensor([0.35, 0.65], dtype=torch.float32)
    pw_vp = torch.tensor([[0.2, 1.8, 0.5, 1.5], [2.2, 0.1, 1.3, 0.4]], dtype=torch.float32)
    pw_vp = pw_vp / pw_vp.mean(dim=-1, keepdim=True)
    scorer = core.Scorer(goal_6d, vw.tolist(), torch.device("cpu"), patch_w=pw_vp)

    reg_u = 2.4
    reg_smooth = 0.85
    R_mat = ray_gn.build_action_reg_matrix(R, reg_u=reg_u, reg_smooth=reg_smooth)
    u0 = torch.randn(R, 3, dtype=torch.float32) * 0.06
    u0_flat = u0.numpy().astype(np.float64).reshape(n)
    domain = core.ActionDomain(kind="ball", radius=1.0, maxnorm=1.0)

    # 2a. Linear L2 objective with patch weights + MAP prior: exact gradient & Hessian vs autograd/FD
    X_st, denoms = ray_gn.build_fd_stencil(u0, domain, fd_step=0.02, fd_mode="central")
    F_base = _linear_feature_map(A)(u0.unsqueeze(0))
    F_st = _linear_feature_map(A)(X_st)
    H_lat, g_lat = ray_gn.accumulate_normal_equations(
        F_base, F_st, denoms, scorer.goal, scorer.w, loss="l2", fd_mode="central", patch_w=scorer.pw,
    )
    H_in = H_lat + R_mat
    g_in = g_lat + (R_mat @ u0_flat)

    def eval_reg_l2(u_vec: torch.Tensor) -> torch.Tensor:
        X = u_vec.reshape(1, R, 3)
        F = torch.einsum("vdk,nk->nvd", A.double(), u_vec.reshape(1, n))
        diff = F - scorer.goal.double()
        j2_half = (0.5 * (diff.square() * scorer.pw.double()).mean(-1) * scorer.w.double()).sum()
        pen = 0.5 * reg_u * (X.square().sum()) + 0.5 * reg_smooth * ((X[:, 1:] - X[:, :-1]).square().sum())
        return j2_half + pen

    u_d = torch.tensor(u0_flat, dtype=torch.float64, requires_grad=True)
    val = eval_reg_l2(u_d)
    g_auto = torch.autograd.grad(val, u_d, create_graph=True)[0]
    H_auto = torch.stack([torch.autograd.grad(g_auto[i], u_d, retain_graph=True)[0] for i in range(n)], dim=0)

    # Also verify via pure central finite differences of eval_reg_l2 (independent of autograd)
    eps = 1e-5
    g_fd = np.zeros(n, dtype=np.float64)
    for i in range(n):
        e = np.zeros(n, dtype=np.float64)
        e[i] = eps
        fp = float(eval_reg_l2(torch.tensor(u0_flat + e)).item())
        fm = float(eval_reg_l2(torch.tensor(u0_flat - e)).item())
        g_fd[i] = (fp - fm) / (2.0 * eps)

    assert np.allclose(g_in, g_auto.detach().numpy(), atol=1e-5, rtol=1e-5)
    assert np.allclose(g_in, g_fd, atol=1e-5, rtol=1e-5)
    assert np.allclose(H_in, H_auto.detach().numpy(), atol=1e-5, rtol=1e-5)

    # 2b. Cosine ShapedObjective(cost_mode="norm", pw=scorer.pw, reg_u, reg_smooth): exact gradient match vs autograd
    u_big = (u0 + 0.25 * torch.ones_like(u0)).detach()
    u_big_flat = u_big.numpy().astype(np.float64).reshape(n)
    obj_norm = ray_gn.ShapedObjective(
        scorer.goal, scorer.w, embed_dim=C, cost_mode="norm", reg_u=reg_u, reg_smooth=reg_smooth, pw=scorer.pw,
    )
    X_st_n, denoms_n = ray_gn.build_fd_stencil(u_big, domain, fd_step=1e-3, fd_mode="central")
    F_phi_base = obj_norm.phi(_linear_feature_map(A)(u_big.unsqueeze(0)))
    F_phi_st = obj_norm.phi(_linear_feature_map(A)(X_st_n))
    _H_phi, g_phi = ray_gn.accumulate_normal_equations(
        F_phi_base, F_phi_st, denoms_n, obj_norm.goal_phi, obj_norm.view_weights,
        loss="l2", fd_mode="central", patch_w=obj_norm.pw,
    )
    g_norm_in = g_phi + (R_mat @ u_big_flat)

    def eval_norm_auto(u_vec: torch.Tensor) -> torch.Tensor:
        X = u_vec.reshape(1, R, 3)
        F = torch.einsum("vdk,nk->nvd", A.double(), u_vec.reshape(1, n))
        toks = F.reshape(1, V, P, C)
        F_hat = (toks * (math.sqrt(float(C)) / toks.norm(dim=-1, keepdim=True).clamp_min(1e-6))).reshape(1, V, D)
        diff = F_hat - obj_norm.goal_phi.double()
        j_lat = (0.5 * (diff.square() * obj_norm.pw.double()).mean(-1) * obj_norm.view_weights.double()).sum()
        pen = 0.5 * reg_u * X.square().sum() + 0.5 * reg_smooth * (X[:, 1:] - X[:, :-1]).square().sum()
        return j_lat + pen

    u_dn = torch.tensor(u_big_flat, dtype=torch.float64, requires_grad=True)
    g_norm_auto = torch.autograd.grad(eval_norm_auto(u_dn), u_dn)[0].detach().numpy()
    assert np.allclose(g_norm_in, g_norm_auto, atol=5e-4, rtol=5e-4)

    # 2c. Smoothed L1 IRLS with patch_w + MAP prior: exact gradient match with smoothed L1 + 0.5 u^T R u
    delta_frac, delta_floor = 0.1, 1e-8
    H_l1, g_l1 = ray_gn.accumulate_normal_equations(
        F_base, F_st, denoms, scorer.goal, scorer.w,
        loss="l1", fd_mode="central", delta_frac=delta_frac, delta_floor=delta_floor, patch_w=scorer.pw,
    )
    r_all = (F_base[0].float() - scorer.goal[0].float())
    med = float(r_all[scorer.pw[0] > 0].abs().median().item())
    delta = max(delta_frac * med, delta_floor)

    def eval_reg_smooth_l1(u_vec: torch.Tensor) -> torch.Tensor:
        X = u_vec.reshape(1, R, 3)
        F = torch.einsum("vdk,nk->nvd", A.double(), u_vec.reshape(1, n))
        r = F - scorer.goal.double()
        sm = (torch.sqrt(r * r + delta * delta) * scorer.pw.double()).mean(-1)
        j_lat = (sm * scorer.w.double()).sum()
        pen = 0.5 * reg_u * (X.square().sum()) + 0.5 * reg_smooth * ((X[:, 1:] - X[:, :-1]).square().sum())
        return j_lat + pen

    u_d2 = torch.tensor(u0_flat, dtype=torch.float64, requires_grad=True)
    g_l1_auto = torch.autograd.grad(eval_reg_smooth_l1(u_d2), u_d2)[0].detach().numpy()
    assert np.allclose(g_l1 + R_mat @ u0_flat, g_l1_auto, atol=1e-5, rtol=1e-5)

    # 2d. Closed-form MAP minimizer recovery test (a factor-of-2 bug would miss u_exact by > 0.05!)
    # Solve min_u 0.5 * ||A u - g||_{w,pw}^2 + 0.5 * u^T R_mat u using ShapedObjective(cost_mode="native")
    # via gn_tr(loss="l2"), gn_ls_backtrack(loss="l2"), and ray_gn with cosine/L2 objective.
    # For linear F = A u, exact minimizer satisfies (H_lat + R_mat) u* = b, where b = H_lat u_ref.
    u_exact = np.linalg.solve(H_lat + R_mat, H_lat @ u_ref.numpy().astype(np.float64).reshape(n))
    obj_reg = ray_gn.ShapedObjective(
        scorer.goal, scorer.w, embed_dim=C, cost_mode="native", reg_u=reg_u, reg_smooth=reg_smooth, pw=scorer.pw,
    )
    prob_bt = _RecordingProblem(_linear_feature_map(A), goal_6d, domain, R=R, view_weights=vw.tolist(), patch_w=pw_vp)
    res_bt = classical_gn.gn_ls_backtrack_optimize(
        prob_bt, R, domain,
        classical_gn.GNBacktrackConfig(loss="l2", fd_step=0.02, max_iters=6, step_tol_m=1e-6),
        obj=obj_reg,
    )
    prob_tr = _RecordingProblem(_linear_feature_map(A), goal_6d, domain, R=R, view_weights=vw.tolist(), patch_w=pw_vp)
    res_tr = classical_gn.gn_tr_optimize(
        prob_tr, R, domain,
        classical_gn.GNTRConfig(loss="l2", fd_step=0.02, max_iters=6, delta_0=0.5, step_tol_m=1e-6),
        obj=obj_reg,
    )
    assert float(np.linalg.norm(res_bt.best_X.numpy().reshape(n) - u_exact)) < 1e-4
    assert float(np.linalg.norm(res_tr.best_X.numpy().reshape(n) - u_exact)) < 1e-4

    # 2e. End-to-end ray_gn.gn_fd_optimize with ShapedObjective(cost_mode="norm", reg_u, reg_smooth, pw)
    #     on a smooth affine feature map F(u) = F_0 + A u (nonzero F_0 so token norm is smooth at u=0):
    #     must converge to exact stationary point ||grad(J_norm + 0.5 u^T R u)|| < 1e-3
    F_offset = torch.randn(1, V, D, dtype=torch.float32) * 1.5
    def affine_map(X: torch.Tensor) -> torch.Tensor:
        return F_offset + _linear_feature_map(A)(X)

    goal_aff_6d = _to_goal_6d(affine_map(u_ref.unsqueeze(0)), H=1, W=P, C=C)
    scorer_aff = core.Scorer(goal_aff_6d, vw.tolist(), torch.device("cpu"), patch_w=pw_vp)
    obj_norm_aff = ray_gn.ShapedObjective(
        scorer_aff.goal, scorer_aff.w, embed_dim=C, cost_mode="norm", reg_u=reg_u, reg_smooth=reg_smooth, pw=scorer_aff.pw,
    )
    prob_ray_map = _RecordingProblem(affine_map, goal_aff_6d, domain, R=R, view_weights=vw.tolist(), patch_w=pw_vp)
    res_ray_map = ray_gn.gn_fd_optimize(
        prob_ray_map, R, domain,
        ray_gn.GNConfig(fd_step=0.002, max_iters=14, max_rollouts=800, step_tol_m=1e-6),
        obj=obj_norm_aff,
    )

    def eval_norm_aff_auto(u_vec: torch.Tensor) -> torch.Tensor:
        X = u_vec.reshape(1, R, 3)
        F = F_offset.double() + torch.einsum("vdk,nk->nvd", A.double(), u_vec.reshape(1, n))
        toks = F.reshape(1, V, P, C)
        F_hat = (toks * (math.sqrt(float(C)) / toks.norm(dim=-1, keepdim=True).clamp_min(1e-6))).reshape(1, V, D)
        diff = F_hat - obj_norm_aff.goal_phi.double()
        j_lat = (0.5 * (diff.square() * obj_norm_aff.pw.double()).mean(-1) * obj_norm_aff.view_weights.double()).sum()
        pen = 0.5 * reg_u * X.square().sum() + 0.5 * reg_smooth * (X[:, 1:] - X[:, :-1]).square().sum()
        return j_lat + pen

    u_sol_d = torch.tensor(res_ray_map.best_X.numpy().astype(np.float64).reshape(n), requires_grad=True)
    g_sol = torch.autograd.grad(eval_norm_aff_auto(u_sol_d), u_sol_d)[0].detach().numpy()
    assert float(np.linalg.norm(g_sol)) < 1e-3, f"ray_gn MAP stationary residual too large: {np.linalg.norm(g_sol):.3e}"


# ── 3. PLAN_PATCH_POW=4 parity between core.Scorer, gauss_newton, ray_gn, and classical_gn ─────────────


def test_patch_weights_pow4_parity_ray_gn_and_classical_gn():
    """With PLAN_PATCH_POW=4 patch weights, Ray-GN and all 3 classical GN solvers minimize the exact
    same change-weighted objective as core.Scorer / gn_smooth_patch, ignoring static background distractors."""
    torch.manual_seed(31)
    V, H_p, W_p, C = 2, 2, 4, 4
    P = H_p * W_p  # 8 patches: 0..5 background (unchanged), 6..7 foreground (changed)
    D = P * C      # 32 dims
    R = 1
    vw = [0.5, 0.5]

    # Build block-structured linear feature map:
    #   - Background patches 0..5 respond to u with target u_bg = (-0.04, 0.04, -0.04)
    #   - Foreground patches 6..7 respond to u with target u_fg = (+0.035, -0.025, +0.020)
    # At episode start o_0 = F(u_bg), background patches match goal_bg = F_bg(u_bg) identically
    # while foreground patches differ strongly from goal_fg = F_fg(u_fg)!
    # Therefore core.patch_weights(o_0, goal, q=4) assigns weight 0 to background patches 0..5
    # and high weight (mean 1 per view) exclusively to foreground patches 6..7!
    u_bg = torch.tensor([[-0.04, 0.04, -0.04]], dtype=torch.float32)
    u_fg = torch.tensor([[0.035, -0.025, 0.020]], dtype=torch.float32)

    A = torch.zeros(V, D, 3, dtype=torch.float32)
    for v in range(V):
        # Background patches 0..5 (24 dims): invertible map
        Q_bg, _ = torch.linalg.qr(torch.randn(6 * C, 3))
        A[v, : 6 * C, :] = 2.0 * Q_bg
        # Foreground patches 6..7 (8 dims): invertible map
        Q_fg, _ = torch.linalg.qr(torch.randn(2 * C, 3))
        A[v, 6 * C :, :] = 2.0 * Q_fg

    f_map = _linear_feature_map(A)
    F_obs = f_map(u_bg.unsqueeze(1))   # [1, V, D]
    F_goal = f_map(u_fg.unsqueeze(1))  # [1, V, D]
    # Make background patches of goal equal to observation (static background!)
    F_goal[:, :, : 6 * C] = F_obs[:, :, : 6 * C]

    obs_6d = _to_goal_6d(F_obs, H=H_p, W=W_p, C=C)
    goal_6d = _to_goal_6d(F_goal, H=H_p, W=W_p, C=C)
    wm_state = SimpleNamespace(features=obs_6d)

    pw_vp = core.patch_weights(wm_state, goal_6d, q=4.0)  # [V, P]
    assert torch.allclose(pw_vp.mean(dim=-1), torch.ones(V), atol=1e-6)
    assert float(pw_vp[:, :6].abs().max().item()) == 0.0
    assert float(pw_vp[:, 6:].min().item()) > 1.0

    # 3a. Exact parity between core.Scorer and ray_gn.ShapedObjective(cost_mode="native", pw=scorer.pw)
    scorer = core.Scorer(goal_6d, vw, torch.device("cpu"), patch_w=pw_vp)
    obj_native = ray_gn.ShapedObjective(scorer.goal, scorer.w, embed_dim=C, cost_mode="native", pw=scorer.pw)
    F_rand = torch.randn(5, V, D)
    assert torch.allclose(obj_native.latent_cost(obj_native.phi(F_rand)), scorer.J(F_rand), atol=1e-6)
    assert torch.allclose(obj_native.per_view_sims(obj_native.phi(F_rand)), scorer.per_view_sims(F_rand), atol=1e-6)

    # 3b. Exact parity of normal equations (H_GN, g) with core.Scorer.residual (used by gauss_newton.py)
    domain = core.ActionDomain(kind="box", radius=0.05, maxnorm=0.30)
    u0 = torch.zeros(1, 3)
    X_st, denoms = ray_gn.build_fd_stencil(u0, domain, fd_step=0.01, fd_mode="central")
    F_base = f_map(u0.unsqueeze(0))
    F_st = f_map(X_st)
    H_ray, g_ray = ray_gn.accumulate_normal_equations(
        F_base, F_st, denoms, scorer.goal, scorer.w, loss="l2", fd_mode="central", patch_w=scorer.pw,
    )
    # Reference from core.Scorer.residual (exact formula used by gn_smooth_patch / gauss_newton.py)
    r_ref = scorer.residual(F_base)[0].double()
    J_ref = (scorer.residual(F_st[1::2]).double() - scorer.residual(F_st[0::2]).double()) / denoms.double()[:, None]
    H_ref = (J_ref @ J_ref.T).numpy()
    g_ref = (J_ref @ r_ref).numpy()
    assert np.allclose(H_ray, H_ref, atol=1e-5, rtol=1e-5)
    assert np.allclose(g_ray, g_ref, atol=1e-5, rtol=1e-5)

    # 3c. End-to-end: with patch_w, all 4 planners recover u_fg; without patch_w, background pulls them away
    prob_no_pw = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=vw, patch_w=None)
    res_no_pw = ray_gn.gn_fd_optimize(
        prob_no_pw, 1, domain, ray_gn.GNConfig(loss="l1", fd_step=0.01, max_iters=6, step_tol_m=1e-5),
    )
    err_no_pw = float((res_no_pw.best_X[0] - u_fg[0]).norm().item())
    assert err_no_pw > 0.04, f"Expected unweighted planner to be pulled to background, got err={err_no_pw}"

    for solver_name in ("ray_gn", "gn_ls_backtrack", "gn_ls_seq", "gn_tr"):
        prob_pw = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=vw, patch_w=pw_vp)
        if solver_name == "ray_gn":
            res = ray_gn.gn_fd_optimize(
                prob_pw, 1, domain, ray_gn.GNConfig(loss="l1", fd_step=0.01, max_iters=6, step_tol_m=1e-5),
            )
        elif solver_name == "gn_ls_backtrack":
            res = classical_gn.gn_ls_backtrack_optimize(
                prob_pw, 1, domain, classical_gn.GNBacktrackConfig(loss="l1", fd_step=0.01, max_iters=6, step_tol_m=1e-5),
            )
        elif solver_name == "gn_ls_seq":
            res = classical_gn.gn_ls_seq_optimize(
                prob_pw, 1, domain, classical_gn.GNSeqLSConfig(loss="l1", fd_step=0.01, max_iters=6, step_tol_m=1e-5),
            )
        else:
            res = classical_gn.gn_tr_optimize(
                prob_pw, 1, domain, classical_gn.GNTRConfig(loss="l1", fd_step=0.01, max_iters=6, delta_0=0.05, step_tol_m=1e-5),
            )
        err_fg = float((res.best_X[0] - u_fg[0]).norm().item())
        assert err_fg < 1e-3, f"{solver_name} with PLAN_PATCH_POW=4 missed u_fg: err={err_fg:.6f}"
        assert res.best_J < 1e-3


# ── 4. Linear / quadratic synthetic world model: all 4 solvers converge to < 1e-4 ──────────────────────


@pytest.mark.parametrize("loss_mode", ["l1", "l2"])
@pytest.mark.parametrize("horizon_case", ["H1_central_box", "H5_forward_ball"])
def test_linear_quadratic_convergence_all_four_solvers(loss_mode: str, horizon_case: str):
    """All 4 solvers (gn_ls_backtrack, gn_ls_seq, gn_tr, ray_gn) converge to < 1e-4 on linear models."""
    torch.manual_seed(42 if horizon_case == "H1_central_box" else 73)
    if horizon_case == "H1_central_box":
        R, V, D = 1, 2, 24
        fd_mode, fd_step, max_iters = "central", 0.02, 8
        domain = core.ActionDomain(kind="box", radius=0.10, maxnorm=0.10)
        u_star = torch.tensor([[0.062, -0.048, 0.035]], dtype=torch.float32)
        delta_0 = 0.05
    else:
        R, V, D = 5, 2, 48
        fd_mode, fd_step, max_iters = "forward", 0.03, 10
        domain = core.ActionDomain(kind="ball", radius=0.30, maxnorm=0.30)
        u_star = torch.tensor(
            [
                [0.10, -0.08, 0.06],
                [-0.07, 0.11, -0.05],
                [0.09, 0.06, -0.09],
                [-0.08, -0.07, 0.10],
                [0.06, -0.09, 0.04],
            ],
            dtype=torch.float32,
        )
        delta_0 = 0.15

    # Well-conditioned orthonormal feature basis with mild anisotropy
    n = 3 * R
    mats = []
    for _ in range(V):
        Q, _ = torch.linalg.qr(torch.randn(D, n), mode="reduced")
        mats.append(Q * torch.linspace(0.6, 2.0, n)[None, :])
    A = torch.stack(mats, dim=0)
    f_map = _linear_feature_map(A)
    goal_6d = _to_goal_6d(f_map(u_star.unsqueeze(0)), H=1, W=D, C=1)
    vw = [0.5, 0.5]

    for name in ("ray_gn", "gn_ls_backtrack", "gn_ls_seq", "gn_tr"):
        core.ROLLOUTS = 0
        prob = _RecordingProblem(f_map, goal_6d, domain, R=R, view_weights=vw)
        if name == "ray_gn":
            res = ray_gn.gn_fd_optimize(
                prob, R, domain,
                ray_gn.GNConfig(
                    loss=loss_mode, fd_mode=fd_mode, fd_step=fd_step,
                    max_iters=max_iters, max_rollouts=500, step_tol_m=1e-6,
                ),
            )
        elif name == "gn_ls_backtrack":
            res = classical_gn.gn_ls_backtrack_optimize(
                prob, R, domain,
                classical_gn.GNBacktrackConfig(
                    loss=loss_mode, fd_mode=fd_mode, fd_step=fd_step,
                    max_iters=max_iters, max_rollouts=500, step_tol_m=1e-6,
                ),
            )
        elif name == "gn_ls_seq":
            res = classical_gn.gn_ls_seq_optimize(
                prob, R, domain,
                classical_gn.GNSeqLSConfig(
                    loss=loss_mode, fd_mode=fd_mode, fd_step=fd_step,
                    max_iters=max_iters, max_rollouts=500, step_tol_m=1e-6,
                ),
            )
        else:
            res = classical_gn.gn_tr_optimize(
                prob, R, domain,
                classical_gn.GNTRConfig(
                    loss=loss_mode, fd_mode=fd_mode, fd_step=fd_step,
                    max_iters=max_iters, max_rollouts=500, delta_0=delta_0, step_tol_m=1e-6,
                ),
            )

        err = float((res.best_X - u_star).norm().item())
        assert err < 1e-4, f"{name} ({loss_mode}/{horizon_case}): err={err:.3e}, stop={res.stop_reason}"
        assert res.rollouts_used == prob.rollout_count == core.ROLLOUTS
        assert res.seq_calls == prob.batch_calls
        assert domain.contains_numpy(res.best_X.numpy(), tol=1e-6)
        if name == "gn_tr" and loss_mode == "l2":
            # On an exact linear L2 problem, predicted reduction equals actual reduction -> rho_k == 1.0
            assert all(abs(rho - 1.0) < 1e-3 for rho in res.rho_hist), f"Unexpected rho_hist={res.rho_hist}"


# ── 5. High-curvature bent manifolds: backtracking & TR stall vs. Ray-GN / gn_ls_seq ───────────────────


def test_bent_circular_manifold_backtrack_and_tr_stall_while_seq_matches_ray_with_more_calls():
    """On a constant-curvature circular manifold F(u) = [cos(c u_i)/c, sin(c u_i)/c]:
      - 1x GN contracts by sin(theta)/theta << 1 so ||p_GN|| < Delta_k.
      - gn_ls_backtrack (alpha <= 1) stalls far from u*.
      - gn_tr reports hit_boundary_frac == 0.0 (||p_GN|| never touches Delta_k) and also stalls!
      - gn_ls_seq and ray_gn both extrapolate (alpha > 1) to the same near-optimal solution,
        with gn_ls_seq issuing strictly more sequential predictor forward calls than ray_gn."""
    kappa = 10.0
    # theta* = kappa * u* = [2.60, -2.50, 2.45] rad (~140-150 deg) -> sin(theta*)/theta* ~ 0.20..0.26
    u_star = torch.tensor([[2.60 / kappa, -2.50 / kappa, 2.45 / kappa]], dtype=torch.float32)  # norm ~ 0.436
    # Place inside ball(0.50); with Delta_0 = 0.25, ||p_GN(0)|| ~ 0.10 < Delta_0 = 0.25!
    domain = core.ActionDomain(kind="ball", radius=0.50, maxnorm=0.50)

    def bent_circle_features(X: torch.Tensor) -> torch.Tensor:
        u = X[:, 0, :].float()  # [N, 3]
        th = kappa * u
        feats = torch.cat([torch.cos(th) / kappa, torch.sin(th) / kappa], dim=-1)  # [N, 6]
        return feats.repeat(1, 4).unsqueeze(1)  # [N, 1, 24]

    goal_6d = _to_goal_6d(bent_circle_features(u_star.unsqueeze(0)), H=1, W=24, C=1)

    # Single-iteration & 2-iteration budget highlights the curvature under-stepping gap sharply
    max_iters = 2
    fd_step = 0.02

    p_ray = _RecordingProblem(bent_circle_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_ray = ray_gn.gn_fd_optimize(
        p_ray, 1, domain,
        ray_gn.GNConfig(
            loss="l2", fd_mode="central", fd_step=fd_step, max_iters=max_iters,
            step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0), damping_multipliers=(1.0,),
        ),
    )

    p_seq = _RecordingProblem(bent_circle_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_seq = classical_gn.gn_ls_seq_optimize(
        p_seq, 1, domain,
        classical_gn.GNSeqLSConfig(
            loss="l2", fd_mode="central", fd_step=fd_step, max_iters=max_iters,
            extrap_alphas=(2.0, 4.0, 8.0, 16.0),
        ),
    )

    p_bt = _RecordingProblem(bent_circle_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_bt = classical_gn.gn_ls_backtrack_optimize(
        p_bt, 1, domain,
        classical_gn.GNBacktrackConfig(loss="l2", fd_mode="central", fd_step=fd_step, max_iters=max_iters),
    )

    p_tr = _RecordingProblem(bent_circle_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_tr = classical_gn.gn_tr_optimize(
        p_tr, 1, domain,
        classical_gn.GNTRConfig(
            loss="l2", fd_mode="central", fd_step=fd_step, max_iters=max_iters,
            delta_0=0.25, delta_max=0.50, eta=0.05,
        ),
    )

    err_ray = float((res_ray.best_X - u_star).norm().item())
    err_seq = float((res_seq.best_X - u_star).norm().item())
    err_bt = float((res_bt.best_X - u_star).norm().item())
    err_tr = float((res_tr.best_X - u_star).norm().item())

    # 1. Backtracking takes only alpha <= 1 and stalls at large error / cost
    assert res_bt.alpha_hist and all(a <= 1.0 for a in res_bt.alpha_hist)
    assert err_bt > 0.10
    assert res_bt.best_J > 3.0 * res_ray.best_J

    # 2. Trust-Region NEVER hits its boundary (||p_GN|| < Delta_k) and stalls identically to 1x GN!
    assert len(res_tr.hit_boundary_hist) == max_iters
    assert not any(res_tr.hit_boundary_hist), f"Expected hit_boundary_frac == 0, got {res_tr.hit_boundary_hist}"
    assert all(
        un < dl for un, dl in zip(res_tr.unconstrained_norm_hist, res_tr.delta_hist)
    ), f"Expected ||p_unc|| < Delta_k, got {res_tr.unconstrained_norm_hist} vs {res_tr.delta_hist}"
    assert err_tr > 0.10
    assert res_tr.best_J > 3.0 * res_ray.best_J

    # 3. gn_ls_seq extrapolates (alpha > 1) to the exact same solution as ray_gn, with strictly more sequential calls!
    assert any(a > 1.0 for a in res_ray.alpha_hist)
    assert any(a > 1.0 for a in res_seq.alpha_hist)
    assert float((res_seq.best_X - res_ray.best_X).norm().item()) < 1e-4
    assert err_ray < 0.02 and err_seq < 0.02
    assert res_seq.seq_calls == p_seq.batch_calls
    assert res_ray.seq_calls == p_ray.batch_calls
    assert res_seq.seq_calls > res_ray.seq_calls, (
        f"Expected gn_ls_seq seq_calls ({res_seq.seq_calls}) > ray_gn seq_calls ({res_ray.seq_calls})"
    )


def test_radial_saturation_manifold_default_tr_delta0_never_hits_boundary():
    """On a high-sensitivity saturation manifold under default Delta_0 = 0.05 m (ball 0.30 m, L1 IRLS),
    ||p_GN|| << 0.05 m so gn_tr reports hit_boundary_frac == 0 and stalls with gn_ls_backtrack,
    while ray_gn and gn_ls_seq extrapolate past 1x and gn_ls_seq issues strictly more sequential calls."""
    u_star = torch.tensor([[-0.15, 0.14, -0.08]], dtype=torch.float32)
    domain = core.ActionDomain(kind="ball", radius=0.30, maxnorm=0.30)

    def sat_manifold_features(X: torch.Tensor) -> torch.Tensor:
        u = X[:, 0, :].float()
        sig = 0.4 * u.repeat(1, 4)
        orth = torch.cat(
            [
                1.0 * torch.tanh(40.0 * u),
                1.0 * torch.tanh(40.0 * (u - 0.05)),
                1.0 * torch.tanh(40.0 * (u + 0.05)),
                1.0 * torch.tanh(40.0 * (u - 0.10)),
            ],
            dim=-1,
        )
        return torch.cat([sig, orth], dim=-1).unsqueeze(1)  # [N, 1, 24]

    goal_6d = _to_goal_6d(sat_manifold_features(u_star.unsqueeze(0)), H=1, W=24, C=1)

    p_ray = _RecordingProblem(sat_manifold_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_ray = ray_gn.gn_fd_optimize(
        p_ray, 1, domain,
        ray_gn.GNConfig(loss="l1", fd_step=0.02, max_iters=4, step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0)),
    )
    p_seq = _RecordingProblem(sat_manifold_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_seq = classical_gn.gn_ls_seq_optimize(
        p_seq, 1, domain,
        classical_gn.GNSeqLSConfig(loss="l1", fd_step=0.02, max_iters=4),
    )
    p_bt = _RecordingProblem(sat_manifold_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_bt = classical_gn.gn_ls_backtrack_optimize(
        p_bt, 1, domain,
        classical_gn.GNBacktrackConfig(loss="l1", fd_step=0.02, max_iters=4),
    )
    p_tr = _RecordingProblem(sat_manifold_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_tr = classical_gn.gn_tr_optimize(
        p_tr, 1, domain,
        classical_gn.GNTRConfig(loss="l1", fd_step=0.02, max_iters=4, delta_0=0.05, eta=0.05),
    )

    # Even with default Delta_0 = 0.05 m, high local Jacobian sensitivity shrinks ||p_GN|| < 0.05 m!
    assert len(res_tr.hit_boundary_hist) > 0
    assert not any(res_tr.hit_boundary_hist), f"Expected TR never to touch Delta_0=0.05, got {res_tr.hit_boundary_hist}"
    assert res_bt.alpha_hist and all(a <= 1.0 for a in res_bt.alpha_hist)
    assert res_ray.best_J < 0.5 * res_bt.best_J
    assert res_ray.best_J < 0.5 * res_tr.best_J
    assert res_seq.best_J < 0.5 * res_bt.best_J
    assert res_seq.best_J < 0.5 * res_tr.best_J
    assert any(a > 1.0 for a in res_seq.alpha_hist)
    assert res_seq.seq_calls > res_ray.seq_calls


def test_overshoot_triggers_armijo_backtracking_seq_backtrack_and_tr_shrink():
    """When alpha = 1.0 overshoots a steep barrier, gn_ls_backtrack backtracks (alpha < 1),
    gn_ls_seq backtracks / increases damping, and gn_tr rejects, shrinks Delta_k without
    re-linearizing, and then accepts a strictly improving step."""
    # Zero barrier for |u_i| <= 0.04, steep cubic wall past |u_i| > 0.04:
    # At u=0 (with fd_step=0.01), the wall is completely invisible so 1x GN jumps straight to 0.14
    # (deep inside the barrier!), forcing backtracking / TR shrink back inside ~0.04.
    domain = core.ActionDomain(kind="ball", radius=0.30, maxnorm=0.30)

    def wall_features(X: torch.Tensor) -> torch.Tensor:
        u = X[:, 0, :].float()  # [N, 3]
        excess = torch.clamp(u.abs() - 0.04, min=0.0)
        wall = 2000.0 * (excess ** 3) * torch.sign(u + 1e-6)
        feats = torch.cat([u, wall], dim=-1)  # [N, 6]
        return feats.repeat(1, 4).unsqueeze(1)  # [N, 1, 24]

    goal_raw = wall_features(torch.tensor([[[0.14, -0.14, 0.14]]], dtype=torch.float32))
    goal_raw[:, :, 3::6] = 0.0  # wall channels target 0
    goal_raw[:, :, 4::6] = 0.0
    goal_raw[:, :, 5::6] = 0.0
    goal_6d = _to_goal_6d(goal_raw, H=1, W=24, C=1)

    p_bt = _RecordingProblem(wall_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_bt = classical_gn.gn_ls_backtrack_optimize(
        p_bt, 1, domain, classical_gn.GNBacktrackConfig(loss="l1", fd_step=0.01, max_iters=4),
    )
    assert res_bt.accepted >= 1
    assert res_bt.best_J < res_bt.J_warm
    assert any(a < 1.0 for a in res_bt.alpha_hist), f"Expected backtracking alpha < 1, got {res_bt.alpha_hist}"

    p_seq = _RecordingProblem(wall_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_seq = classical_gn.gn_ls_seq_optimize(
        p_seq, 1, domain, classical_gn.GNSeqLSConfig(loss="l1", fd_step=0.01, max_iters=4),
    )
    assert res_seq.accepted >= 1
    assert res_seq.best_J < res_seq.J_warm
    assert any(a < 1.0 for a in res_seq.alpha_hist), f"Expected seq backtracking alpha < 1, got {res_seq.alpha_hist}"

    p_tr = _RecordingProblem(wall_features, goal_6d, domain, R=1, view_weights=[1.0])
    res_tr = classical_gn.gn_tr_optimize(
        p_tr, 1, domain, classical_gn.GNTRConfig(loss="l1", fd_step=0.01, max_iters=4, delta_0=0.25, eta=0.05),
    )
    assert res_tr.accepted >= 1
    assert res_tr.best_J < res_tr.J_warm
    # First trial at Delta_0=0.25 overshoots wall -> rejected (rho < 0.25), Delta shrinks, reusing same Jacobian!
    assert res_tr.ls_evals > res_tr.accepted, "Expected at least one rejected TR step before shrinking Delta"
    assert res_tr.delta_hist[1] < res_tr.delta_hist[0], f"Expected Delta shrink, got {res_tr.delta_hist}"
    assert res_tr.gn_iters <= 4 and res_tr.seq_calls == p_tr.batch_calls


# ── 6. Planner entrypoints, JSON-safe EXTRA telemetry, env vars, and script-mode import ───────────────


def test_planner_entrypoints_extra_logging_and_script_mode_import():
    """Verify plan_gn_ls_backtrack, plan_gn_ls_seq, plan_gn_tr entrypoints (both (problem, x0) and
    (problem, cfg=...) signatures), strict JSON EXTRA telemetry, and script-mode import compatibility."""
    torch.manual_seed(5)
    V, D, R = 2, 16, 1
    Q0, _ = torch.linalg.qr(torch.randn(D, 3), mode="reduced")
    Q1, _ = torch.linalg.qr(torch.randn(D, 3), mode="reduced")
    A = torch.stack([Q0, Q1], dim=0)
    f_map = _linear_feature_map(A)
    u_star = torch.tensor([[0.032, -0.026, 0.018]], dtype=torch.float32)
    goal_6d = _to_goal_6d(f_map(u_star.unsqueeze(0)), H=1, W=D, C=1)
    domain = core.ActionDomain(kind="box", radius=0.05, maxnorm=0.30)

    # Check both (problem, x0) calling convention (used by planners.py) and (problem, cfg=...) convention
    for fn, req_keys, custom_cfg in (
        (
            classical_gn.plan_gn_ls_backtrack,
            ("ls_evals", "seq_calls", "alpha_hist", "step_norm_hist", "stop_reason"),
            classical_gn.GNBacktrackConfig(max_iters=4, fd_step=0.01),
        ),
        (
            classical_gn.plan_gn_ls_seq,
            ("ls_evals", "seq_calls", "alpha_hist", "step_norm_hist", "stop_reason"),
            classical_gn.GNSeqLSConfig(max_iters=4, fd_step=0.01),
        ),
        (
            classical_gn.plan_gn_tr,
            (
                "ls_evals", "seq_calls", "hit_boundary_hist", "hit_boundary_frac",
                "unconstrained_norm_hist", "delta_hist", "rho_hist", "step_norm_hist", "stop_reason",
            ),
            classical_gn.GNTRConfig(max_iters=4, fd_step=0.01, delta_0=0.04, eta=0.05),
        ),
    ):
        # 1. planners.py convention: fn(problem, x0) with env vars
        with env_override(PLAN_TR_DELTA0="0.04", PLAN_TR_ETA="0.05", PLAN_GN_ITERS="4", PLAN_FD_STEP="0.01"):
            core.ROLLOUTS = 0
            core.EXTRA.clear()
            prob = _RecordingProblem(f_map, goal_6d, domain, R=R, view_weights=[0.5, 0.5])
            x, sims = fn(prob, torch.zeros(R, 3))
            assert tuple(x.shape) == (R, 3)
            assert tuple(sims.shape) == (V,)
            assert float((x - u_star).norm().item()) < 2e-3
            for key in req_keys:
                assert key in core.EXTRA, f"{fn.__name__} missing EXTRA key {key!r}"
            # Strict JSON serialization (forbids NaN / Infinity in plan_log.jsonl)
            json.dumps(core.EXTRA, allow_nan=False)

        # 2. Direct cfg convention: fn(problem, cfg=custom_cfg)
        core.ROLLOUTS = 0
        core.EXTRA.clear()
        prob2 = _RecordingProblem(f_map, goal_6d, domain, R=R, view_weights=[0.5, 0.5])
        x2, sims2 = fn(prob2, cfg=custom_cfg)
        assert tuple(x2.shape) == (R, 3)
        assert float((x2 - u_star).norm().item()) < 2e-3

    # Script-mode import compatibility (planners/ directly on sys.path, as run_client.py runs)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    planners_dir = os.path.join(repo_root, "planners")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {planners_dir!r})\n"
        "import classical_gn\n"
        "for fn in ('plan_gn_ls_backtrack', 'plan_gn_ls_seq', 'plan_gn_tr'):\n"
        "    assert callable(getattr(classical_gn, fn)), fn\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout
