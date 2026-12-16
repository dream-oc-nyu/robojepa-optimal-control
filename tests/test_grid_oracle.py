"""CPU unit tests for planners/grid_oracle.py and Ray-GN curvature geometry telemetry.

Run with:
    pytest tests/test_grid_oracle.py tests/test_classical_gn.py tests/test_planners.py -v
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from planners import core, grid_oracle, ray_gn


# ── Helpers & synthetic harnesses ──────────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _isolate_state():
    saved_env = dict(os.environ)
    for k in list(os.environ.keys()):
        if k.startswith(("PLAN_", "GRID_")) or k in ("PLANNER", "EMBODIMENT", "TASK_DIR"):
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
    """Minimal Problem wrapping F(X [N, R, 3]) -> [N, V, D], recording rollouts and evaluated points."""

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
        self.evaluated_X: list[torch.Tensor] = []

    def features(self, X: torch.Tensor, count: bool = True, every: bool = False) -> torch.Tensor:
        if every:
            raise NotImplementedError("every=True not used in synthetic problem")
        F = self._feature_fn(X)
        if count:
            self.rollout_count += int(X.shape[0])
            self.batch_calls += 1
            self.evaluated_X.append(X.detach().float().cpu())
            core.ROLLOUTS += int(X.shape[0])
        return F


def _to_goal_6d(F_one: torch.Tensor, H: int = 1, W: int | None = None, C: int = 1) -> torch.Tensor:
    N, V, D = F_one.shape
    assert N == 1
    if W is None:
        W = D // (H * C)
    assert H * W * C == D
    return F_one.reshape(1, 1, V, H, W, C)


def _bimodal_feature_map(u_global: torch.Tensor, u_local: torch.Tensor, r: float, V: int = 2, D: int = 16):
    """Non-convex 3D bimodal objective with two disjoint compactly supported wells separated by a J=1 ridge.

    - Global well around `u_global` (radius 0.55 * r): J(u_global) = 0.0.
    - False local well around `u_local` (radius 0.40 * r, containing u=0): J(u_local) = 0.35.
    - Disjoint support ensures zero tail gradient leakage from u_global into the basin of u_local,
      so local gradient/GN methods starting from u=0 stay strictly trapped at u_local.
    """
    rad_g = 0.55 * r
    rad_l = 0.40 * r

    def fn(X: torch.Tensor) -> torch.Tensor:
        u = X[:, 0, :].float()  # [N, 3]
        dg = ((u - u_global[None, :]) ** 2).sum(dim=-1).sqrt()
        dl = ((u - u_local[None, :]) ** 2).sum(dim=-1).sqrt()
        tg = (dg / rad_g).clamp(0.0, 1.0)
        tl = (dl / rad_l).clamp(0.0, 1.0)
        # C^1 smooth compactly supported bumps: 3t^2 - 2t^3 vanishes in value & derivative at t=0 and t=1
        v_g = (3.0 * tg * tg - 2.0 * tg * tg * tg)
        v_l = 0.35 + 0.65 * (3.0 * tl * tl - 2.0 * tl * tl * tl)
        s = torch.minimum(v_g, v_l)  # [N] in [0, 1]
        return s[:, None, None].expand(u.shape[0], V, D).clone()

    return fn


# ── 1. Zoomed 3D grid oracle on non-convex bimodal objectives (box & ball) ─────────────────────────────


@pytest.mark.parametrize(
    ("kind", "radius", "levels", "max_rollouts", "err_bound_m"),
    [
        ("box", 0.10, 3, 375, 0.0125),
        ("ball", 0.10, 3, 375, 0.0125),
        ("ball", 0.30, 3, 375, 0.0375),
        ("ball", 0.30, 5, 625, 0.0125),
    ],
)
def test_grid_oracle_finds_global_min_of_bimodal_3d_objective(
    kind: str, radius: float, levels: int, max_rollouts: int, err_bound_m: float
):
    """On a bimodal 3D landscape where Ray-GN from u=0 is trapped in a false local minimum,
    plan_grid_oracle finds the off-grid global minimum within the theoretical grid spacing bound."""
    domain = core.ActionDomain(kind=kind, radius=radius, maxnorm=radius)
    # Deliberately off-grid global target (norm = 0.984 * radius, strictly inside both box and ball)
    # and disjoint local trap along +x (distance 1.15 * r > 0.55*r + 0.40*r = 0.95*r)
    u_global = torch.tensor([-0.68, 0.56, -0.44], dtype=torch.float32) * radius
    u_local = torch.tensor([0.22, 0.00, 0.00], dtype=torch.float32) * radius
    f_map = _bimodal_feature_map(u_global, u_local, radius, V=2, D=16)
    goal_6d = _to_goal_6d(torch.zeros(1, 2, 16, dtype=torch.float32), H=1, W=16, C=1)

    # First confirm Ray-GN starting from 0 gets genuinely trapped in the false local minimum
    core.ROLLOUTS = 0
    core.EXTRA.clear()
    prob_gn = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=[0.5, 0.5])
    x_gn, _ = ray_gn.plan_gn_fd(prob_gn, torch.zeros(1, 3))
    err_gn = float((x_gn[0] - u_global).norm().item())
    J_gn = float(prob_gn.score.J(prob_gn.features(x_gn[None], count=False)).item())
    assert err_gn > 0.8 * radius, f"Expected local Ray-GN to be trapped, got err={err_gn:.4f}"
    assert J_gn > 0.30, f"Expected trapped local minimum J >= 0.35, got {J_gn:.4f}"

    # Now run zoomed exhaustive grid oracle
    core.ROLLOUTS = 0
    core.TRACE[:] = []
    core.EXTRA.clear()
    prob_grid = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=[0.5, 0.5])
    env_kw = {} if levels == 3 else {"GRID_LEVELS": str(levels)}
    with env_override(**env_kw):
        x_oracle, sims_oracle = grid_oracle.plan_grid_oracle(prob_grid, torch.zeros(1, 3))

    assert tuple(x_oracle.shape) == (1, 3)
    assert tuple(sims_oracle.shape) == (2,)
    assert prob_grid.rollout_count == core.ROLLOUTS <= max_rollouts
    if kind == "box":
        assert core.ROLLOUTS == levels * 125
    assert prob_grid.batch_calls == levels

    # Every single evaluated grid point must stay strictly feasible in domain
    all_X = torch.cat(prob_grid.evaluated_X, dim=0)
    assert domain.contains_numpy(all_X.numpy(), tol=1e-6)
    assert domain.contains_numpy(x_oracle.numpy(), tol=1e-6)

    # Global optimum accuracy & objective dominance over trapped GN
    err_oracle = float((x_oracle[0] - u_global).norm().item())
    J_oracle = float(prob_grid.score.J(prob_grid.features(x_oracle[None], count=False)).item())
    assert err_oracle < err_bound_m, (
        f"{kind}({radius}) L={levels}: err={err_oracle:.5f} m >= {err_bound_m} m "
        f"(x={x_oracle[0].tolist()}, u_global={u_global.tolist()})"
    )
    # Even at the worst-case off-grid midpoint (err ~ sqrt(3)/2 * spacing), oracle strongly beats trapped GN
    assert J_oracle < 0.30 * J_gn

    # Verify required core.EXTRA telemetry & strict JSON serializability
    for key in ("grid_levels", "grid_n", "grid_final_spacing_m", "grid_best_J", "grid_best_norm_m", "seq_calls"):
        assert key in core.EXTRA, f"Missing core.EXTRA key {key!r}"
    assert core.EXTRA["grid_levels"] == levels
    assert core.EXTRA["grid_n"] == 5
    assert core.EXTRA["seq_calls"] == levels
    assert core.EXTRA["grid_best_J"] == pytest.approx(J_oracle, abs=1e-6)
    assert core.EXTRA["grid_best_norm_m"] == pytest.approx(float(x_oracle.norm().item()), abs=1e-6)
    nominal_spacing = (2.0 * (radius / (2.0 ** (levels - 1)))) / 4.0
    assert core.EXTRA["grid_final_spacing_m"] <= nominal_spacing + 1e-7
    assert len(core.TRACE) == levels
    json.dumps(core.EXTRA, allow_nan=False)


def test_grid_oracle_box_corner_zoom_clamping_no_duplicates():
    """Zooming into a box corner clamps [center - half_l, center + half_l] to [-r, r] per axis
    so all 125 points per level stay unique and inside the box without wasting duplicate boundary rollouts."""
    domain = core.ActionDomain(kind="box", radius=0.10, maxnorm=0.10)
    u_corner = torch.tensor([0.10, -0.10, 0.10], dtype=torch.float32)

    def f_map(X: torch.Tensor) -> torch.Tensor:
        d = (X[:, 0, :].float() - u_corner[None, :]).abs()  # [N, 3]
        return d[:, None, :].repeat(1, 2, 4)  # [N, 2, 12]

    goal_6d = _to_goal_6d(torch.zeros(1, 2, 12, dtype=torch.float32), H=1, W=12, C=1)
    prob = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=[0.5, 0.5])
    x, _ = grid_oracle.plan_grid_oracle(prob, torch.zeros(1, 3))

    assert core.ROLLOUTS == 375
    assert float((x[0] - u_corner).norm().item()) < 1e-6
    assert core.EXTRA["grid_best_J"] < 1e-6
    # Verify every level's 125 candidates are strictly pairwise distinct (>= 1e-3 m apart)
    for lvl_idx, X_lvl in enumerate(prob.evaluated_X):
        assert X_lvl.shape == (125, 1, 3)
        assert domain.contains_numpy(X_lvl.numpy(), tol=1e-6)
        dists = torch.cdist(X_lvl[:, 0, :], X_lvl[:, 0, :])
        dists.fill_diagonal_(math.inf)
        assert float(dists.min().item()) > 1e-3, f"Duplicate candidate at level {lvl_idx}"


# ── 2. PLAN_PATCH_POW=4 and view_weights respect via problem.score.J ───────────────────────────────────


def test_grid_oracle_respects_patch_pow4_and_view_weights():
    """plan_grid_oracle minimizes problem.score.J directly, automatically respecting PLAN_PATCH_POW=4
    patch weights and per-view weights."""
    torch.manual_seed(19)
    V, H_p, W_p, C = 2, 2, 4, 4
    P = H_p * W_p  # 8 patches: 0..5 static background, 6..7 foreground changed
    D = P * C      # 32 dims
    domain = core.ActionDomain(kind="box", radius=0.10, maxnorm=0.10)

    u_bg = torch.tensor([-0.075, 0.070, -0.065], dtype=torch.float32)
    u_fg = torch.tensor([0.062, -0.054, 0.048], dtype=torch.float32)

    A = torch.zeros(V, D, 3, dtype=torch.float32)
    for v in range(V):
        Q_bg, _ = torch.linalg.qr(torch.randn(6 * C, 3))
        A[v, : 6 * C, :] = 2.0 * Q_bg
        Q_fg, _ = torch.linalg.qr(torch.randn(2 * C, 3))
        A[v, 6 * C :, :] = 2.0 * Q_fg

    def f_map(X: torch.Tensor) -> torch.Tensor:
        return torch.einsum("vdk,nk->nvd", A, X[:, 0, :].float())

    F_obs = f_map(u_bg.view(1, 1, 3))
    F_goal = f_map(u_fg.view(1, 1, 3))
    # Static background patches match observation identically in the goal
    F_goal[:, :, : 6 * C] = F_obs[:, :, : 6 * C]

    obs_6d = _to_goal_6d(F_obs, H=H_p, W=W_p, C=C)
    goal_6d = _to_goal_6d(F_goal, H=H_p, W=W_p, C=C)
    wm_state = SimpleNamespace(features=obs_6d)

    pw_vp = core.patch_weights(wm_state, goal_6d, q=4.0)
    assert torch.allclose(pw_vp.mean(dim=-1), torch.ones(V), atol=1e-6)
    assert float(pw_vp[:, :6].abs().max().item()) == 0.0
    assert float(pw_vp[:, 6:].min().item()) > 0.0

    # Without patch weights, 6 background patches dominate and pull oracle away from u_fg
    prob_no_pw = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=[0.5, 0.5], patch_w=None)
    x_no_pw, _ = grid_oracle.plan_grid_oracle(prob_no_pw, torch.zeros(1, 3))
    assert float((x_no_pw[0] - u_fg).norm().item()) > 0.08

    # With PLAN_PATCH_POW=4 patch weights, oracle recovers u_fg to < 1.25 cm
    core.ROLLOUTS = 0
    core.EXTRA.clear()
    prob_pw = _RecordingProblem(f_map, goal_6d, domain, R=1, view_weights=[0.5, 0.5], patch_w=pw_vp)
    x_pw, sims_pw = grid_oracle.plan_grid_oracle(prob_pw, torch.zeros(1, 3))
    err_fg = float((x_pw[0] - u_fg).norm().item())
    assert err_fg < 0.0125, f"PLAN_PATCH_POW=4 grid oracle missed u_fg: err={err_fg:.5f} m"
    J_check = float(prob_pw.score.J(prob_pw.features(x_pw[None], count=False)).item())
    assert core.EXTRA["grid_best_J"] == pytest.approx(J_check, abs=1e-6)
    assert sims_pw.shape == (V,)

    # Per-view weight respect: view 0 targets u_v0, view 1 targets u_v1
    u_v0 = torch.tensor([0.072, 0.036, -0.052], dtype=torch.float32)
    u_v1 = torch.tensor([-0.068, -0.044, 0.058], dtype=torch.float32)

    def f_views(X: torch.Tensor) -> torch.Tensor:
        u = X[:, 0, :].float()
        f0 = (u - u_v0[None, :]).abs().repeat(1, 4)
        f1 = (u - u_v1[None, :]).abs().repeat(1, 4)
        return torch.stack([f0, f1], dim=1)  # [N, 2, 12]

    g_zero = _to_goal_6d(torch.zeros(1, 2, 12), H=1, W=12, C=1)
    x_v0, _ = grid_oracle.plan_grid_oracle(_RecordingProblem(f_views, g_zero, domain, R=1, view_weights=[1.0, 0.0]), torch.zeros(1, 3))
    x_v1, _ = grid_oracle.plan_grid_oracle(_RecordingProblem(f_views, g_zero, domain, R=1, view_weights=[0.0, 1.0]), torch.zeros(1, 3))
    assert float((x_v0[0] - u_v0).norm().item()) < 0.0125
    assert float((x_v1[0] - u_v1).norm().item()) < 0.0125


# ── 3. Horizon guard (R != 1), config validation, and script-mode import ──────────────────────────────


def test_grid_oracle_guards_and_script_mode_import():
    """plan_grid_oracle raises ValueError cleanly on R=5 (consuming 0 rollouts) and invalid env vars,
    and imports cleanly in script mode (planners/ on sys.path)."""
    domain = core.ActionDomain(kind="ball", radius=0.30, maxnorm=0.30)
    goal_6d = _to_goal_6d(torch.zeros(1, 2, 12), H=1, W=12, C=1)

    def dummy_f(X: torch.Tensor) -> torch.Tensor:
        return torch.zeros(X.shape[0], 2, 12, dtype=torch.float32)

    prob_r5 = _RecordingProblem(dummy_f, goal_6d, domain, R=5, view_weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="R=5"):
        grid_oracle.plan_grid_oracle(prob_r5, torch.zeros(5, 3))
    assert prob_r5.rollout_count == 0
    assert core.ROLLOUTS == 0

    prob_r1 = _RecordingProblem(dummy_f, goal_6d, domain, R=1, view_weights=[0.5, 0.5])
    with env_override(GRID_N="1"):
        with pytest.raises(ValueError, match="GRID_N"):
            grid_oracle.plan_grid_oracle(prob_r1, torch.zeros(1, 3))
    with env_override(GRID_LEVELS="0"):
        with pytest.raises(ValueError, match="GRID_LEVELS"):
            grid_oracle.plan_grid_oracle(prob_r1, torch.zeros(1, 3))

    # Script-mode import compatibility (planners/ directly on sys.path, as run_client.py runs)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    planners_dir = os.path.join(repo_root, "planners")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {planners_dir!r})\n"
        "import grid_oracle\n"
        "assert callable(grid_oracle.plan_grid_oracle)\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


# ── 4. Ray-GN curvature geometry telemetry ─────────────────────────────────────────────────────────────


def test_ray_gn_curvature_telemetry_linear_curved_projected_and_zero_iters():
    """Verify raw_step_norms, exec_step_norms, eff_extrap_ratio, and alpha_ge4_frac on GNResult and
    core.EXTRA across linear (ratio=1), bent manifold (alpha>=4), boundary-projected (ratio<alpha),
    and zero-iteration cases."""
    # (a) Unconstrained exact linear L2 model: 1 step with alpha=1 -> raw == exec == ||u*||, ratio == 1.0
    torch.manual_seed(7)
    V, D = 2, 24
    Q0, _ = torch.linalg.qr(torch.randn(D, 3), mode="reduced")
    Q1, _ = torch.linalg.qr(torch.randn(D, 3), mode="reduced")
    A = torch.stack([Q0, Q1], dim=0)

    def f_lin(X: torch.Tensor) -> torch.Tensor:
        return torch.einsum("vdk,nk->nvd", A, X[:, 0, :].float())

    u_star = torch.tensor([[0.032, -0.024, 0.018]], dtype=torch.float32)
    u_star_norm = float(u_star.norm().item())
    goal_lin = _to_goal_6d(f_lin(u_star.unsqueeze(0)), H=1, W=D, C=1)
    dom_lin = core.ActionDomain(kind="box", radius=0.10, maxnorm=0.10)

    with env_override(PLAN_LOSS="l2", PLAN_FD_STEP="0.01", PLAN_GN_ITERS="4", PLAN_GN_LAMBDA_REL="1e-6"):
        core.ROLLOUTS = 0
        core.EXTRA.clear()
        prob_lin = _RecordingProblem(f_lin, goal_lin, dom_lin, R=1, view_weights=[0.5, 0.5])
        x_lin, _ = ray_gn.plan_gn_fd(prob_lin, torch.zeros(1, 3))

    assert float((x_lin - u_star).norm().item()) < 1e-4
    assert len(core.EXTRA["raw_step_norms"]) == core.EXTRA["accepted"] >= 1
    assert len(core.EXTRA["exec_step_norms"]) == core.EXTRA["accepted"]
    assert core.EXTRA["raw_step_norms"][0] == pytest.approx(u_star_norm, rel=1e-3)
    assert core.EXTRA["exec_step_norms"][0] == pytest.approx(u_star_norm, rel=1e-3)
    assert core.EXTRA["eff_extrap_ratio"] == pytest.approx(1.0, abs=1e-2)
    assert core.EXTRA["alpha_ge4_frac"] == 0.0
    json.dumps(core.EXTRA, allow_nan=False)

    # (b) High-curvature bent circular manifold: Ray-GN extrapolates with alpha >= 4
    kappa = 10.0
    u_bent = torch.tensor([[2.60 / kappa, -2.50 / kappa, 2.45 / kappa]], dtype=torch.float32)
    dom_bent = core.ActionDomain(kind="ball", radius=0.50, maxnorm=0.50)

    def f_bent(X: torch.Tensor) -> torch.Tensor:
        th = kappa * X[:, 0, :].float()
        feats = torch.cat([torch.cos(th) / kappa, torch.sin(th) / kappa], dim=-1)
        return feats.repeat(1, 4).unsqueeze(1)  # [N, 1, 24]

    goal_bent = _to_goal_6d(f_bent(u_bent.unsqueeze(0)), H=1, W=24, C=1)
    prob_bent_direct = _RecordingProblem(f_bent, goal_bent, dom_bent, R=1, view_weights=[1.0])
    res_bent = ray_gn.gn_fd_optimize(
        prob_bent_direct, 1, dom_bent,
        ray_gn.GNConfig(loss="l2", fd_step=0.02, max_iters=3, step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0)),
    )
    assert res_bent.accepted >= 1
    assert len(res_bent.raw_step_norms) == len(res_bent.exec_step_norms) == len(res_bent.alpha_hist) == res_bent.accepted
    assert any(a >= 4.0 for a in res_bent.alpha_hist), f"Expected alpha >= 4 on bent circle, got {res_bent.alpha_hist}"
    expected_ratios = [
        e / max(r, 1e-9) for a, r, e in zip(res_bent.alpha_hist, res_bent.raw_step_norms, res_bent.exec_step_norms) if a > 0.0
    ]
    expected_eff = sum(expected_ratios) / len(expected_ratios)
    expected_ge4 = sum(1 for a in res_bent.alpha_hist if a >= 4.0) / len(res_bent.alpha_hist)
    assert res_bent.eff_extrap_ratio == pytest.approx(expected_eff, rel=1e-9)
    assert res_bent.eff_extrap_ratio == pytest.approx(2.0, abs=1e-3)
    assert res_bent.alpha_ge4_frac == pytest.approx(expected_ge4, rel=1e-9)
    assert res_bent.alpha_ge4_frac == pytest.approx(1.0 / 3.0, abs=1e-9)

    # Verify plan_gn_fd logs identical telemetry into core.EXTRA
    with env_override(PLAN_LOSS="l2", PLAN_FD_STEP="0.02", PLAN_GN_ITERS="3"):
        core.ROLLOUTS = 0
        core.EXTRA.clear()
        prob_bent_plan = _RecordingProblem(f_bent, goal_bent, dom_bent, R=1, view_weights=[1.0])
        ray_gn.plan_gn_fd(prob_bent_plan, torch.zeros(1, 3))
    assert core.EXTRA["raw_step_norms"] == pytest.approx(res_bent.raw_step_norms, abs=1e-9)
    assert core.EXTRA["exec_step_norms"] == pytest.approx(res_bent.exec_step_norms, abs=1e-9)
    assert core.EXTRA["eff_extrap_ratio"] == pytest.approx(res_bent.eff_extrap_ratio, abs=1e-9)
    assert core.EXTRA["alpha_ge4_frac"] == pytest.approx(res_bent.alpha_ge4_frac, abs=1e-9)
    json.dumps(core.EXTRA, allow_nan=False)

    # (c) Boundary-projected ray extrapolation: alpha*d_base clips at box(0.05) face so exec_norm < alpha * raw_norm
    dom_clip = core.ActionDomain(kind="box", radius=0.05, maxnorm=0.05)

    def f_sat_clip(X: torch.Tensor) -> torch.Tensor:
        u = X[:, 0, :].float()
        # High sensitivity near 0 shrinks 1x GN step to ~0.01 m, while goal is at the 0.05 m face!
        return torch.cat([torch.tanh(100.0 * u), 0.2 * u], dim=-1).repeat(1, 4).unsqueeze(1)

    u_face = torch.tensor([[0.05, 0.0, 0.0]], dtype=torch.float32)
    goal_clip = _to_goal_6d(f_sat_clip(u_face.unsqueeze(0)), H=1, W=24, C=1)
    prob_clip = _RecordingProblem(f_sat_clip, goal_clip, dom_clip, R=1, view_weights=[1.0])
    res_clip = ray_gn.gn_fd_optimize(
        prob_clip, 1, dom_clip,
        ray_gn.GNConfig(
            loss="l2", fd_step=0.002, max_iters=1,
            step_alphas=(1.0, 4.0, 8.0, 16.0), damping_multipliers=(1.0,),
        ),
    )
    assert res_clip.accepted == 1
    assert res_clip.alpha_hist[0] >= 4.0
    assert res_clip.exec_step_norms[0] == pytest.approx(0.05, abs=1e-4)
    # Projection clipped alpha * d_base onto box face -> realized ratio is strictly smaller than nominal alpha
    assert res_clip.exec_step_norms[0] < res_clip.alpha_hist[0] * res_clip.raw_step_norms[0] - 1e-4
    assert res_clip.eff_extrap_ratio == pytest.approx(
        res_clip.exec_step_norms[0] / res_clip.raw_step_norms[0], rel=1e-9
    )
    assert res_clip.eff_extrap_ratio < res_clip.alpha_hist[0]
    assert res_clip.alpha_ge4_frac == 1.0

    # (d) Zero iterations edge case: empty lists, 0.0 finite scalars, strict JSON-safe
    with env_override(PLAN_GN_ITERS="0"):
        core.ROLLOUTS = 0
        core.EXTRA.clear()
        prob_zero = _RecordingProblem(f_lin, goal_lin, dom_lin, R=1, view_weights=[0.5, 0.5])
        ray_gn.plan_gn_fd(prob_zero, torch.zeros(1, 3))
    assert core.EXTRA["raw_step_norms"] == []
    assert core.EXTRA["exec_step_norms"] == []
    assert core.EXTRA["eff_extrap_ratio"] == 0.0
    assert core.EXTRA["alpha_ge4_frac"] == 0.0
    json.dumps(core.EXTRA, allow_nan=False)
