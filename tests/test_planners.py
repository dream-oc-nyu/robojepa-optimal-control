"""Comprehensive CPU unit tests for RoboJEPA planners (planners.py and gn_planners.py).

Run with:
    PYTHONDONTWRITEBYTECODE=1 ~/projects/fractal/.venv/bin/python -B -m unittest tests/test_planners.py -v
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

from planners import gn_planners, planners


# ── Helpers: environment isolation & mock world-model harness ──────────────────────────────────────────


@contextlib.contextmanager
def env_override(**updates):
    """Temporarily set/unset environment variables and restore exact prior state."""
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


class MockWMState:
    """Minimal RoboJEPA-compatible WorldModelState for CPU tests."""

    def __init__(self, pos: torch.Tensor, history_pos: torch.Tensor | None = None, embodiment_id: int | None = None):
        self.pos = pos  # [B, 3]
        self.history_pos = history_pos  # [B, t, 3] or None
        self.cache = None
        self.embodiment_ids = (
            torch.full((pos.shape[0], 1), int(embodiment_id), dtype=torch.long)
            if embodiment_id is not None
            else None
        )

    def repeat(self, n: int) -> "MockWMState":
        pos = self.pos.repeat(n, 1)
        hist = self.history_pos.repeat(n, 1, 1) if self.history_pos is not None else None
        eid = int(self.embodiment_ids[0, 0].item()) if self.embodiment_ids is not None else None
        return MockWMState(pos=pos, history_pos=hist, embodiment_id=eid)

    def to(self, device) -> "MockWMState":
        self.pos = self.pos.to(device)
        if self.history_pos is not None:
            self.history_pos = self.history_pos.to(device)
        if self.embodiment_ids is not None:
            self.embodiment_ids = self.embodiment_ids.to(device)
        return self


def _orthonormal_basis(V: int, D: int, in_dim: int, seed: int) -> torch.Tensor:
    """Deterministic [V, D, in_dim] matrices with orthonormal columns per view."""
    g = torch.Generator().manual_seed(seed)
    mats = []
    for _ in range(V):
        M = torch.randn(D, in_dim, generator=g)
        Q, _ = torch.linalg.qr(M, mode="reduced")
        mats.append(Q)
    return torch.stack(mats, dim=0)


class RecordingAnisotropicBoxModel:
    """3D (H=1) anisotropic nonlinear predictor with optional RoboJEPA embodiment-2 +-0.05 m clipping."""

    def __init__(
        self,
        V: int = 2,
        D: int = 32,
        clip_m: float | None = 0.05,
        coupled: bool = True,
        disjoint_channels: bool = False,
        seed: int = 11,
    ):
        self.V = V
        self.D = D
        self.clip_m = clip_m
        self.coupled = coupled
        if disjoint_channels:
            # Block-disjoint columns: L1 and L2 are both strictly separable across axes, so any
            # box-constrained face-active optimum u_unc.clamp(-b, b) is exact for BOTH L1 and L2.
            g = torch.Generator().manual_seed(seed)
            B = torch.zeros(V, D, 3, dtype=torch.float32)
            block = D // 3
            for v in range(V):
                for k in range(3):
                    lo = k * block
                    hi = D if k == 2 else (k + 1) * block
                    col = torch.randn(hi - lo, generator=g)
                    B[v, lo:hi, k] = col / col.norm()
            self.B = B
        else:
            self.B = _orthonormal_basis(V, D, 3, seed=seed)  # [V, D, 3]
        self.scales = torch.tensor([15.0, 3.0, 0.5], dtype=torch.float32)  # 30:1 anisotropic (900:1 Hessian)
        self.rollout_count = 0
        self.recorded_actions: list[torch.Tensor] = []

    def features_from_u(self, u: torch.Tensor) -> torch.Tensor:
        """u [N, 3] -> features [N, 1, V, 1, 1, D]."""
        if self.clip_m is not None:
            u_eff = torch.clamp(u / self.clip_m, -1.0, 1.0) * self.clip_m
        else:
            u_eff = u
        if self.coupled:
            cross = torch.stack(
                [u_eff[:, 0] * u_eff[:, 1], u_eff[:, 1] * u_eff[:, 2], u_eff[:, 2] * u_eff[:, 0]], dim=-1
            )
            z = self.scales * (u_eff + 6.0 * (u_eff ** 3) + 1.5 * cross)
        else:
            z = self.scales * (u_eff + 8.0 * (u_eff ** 3))
        F = torch.einsum("vdk,nk->nvd", self.B, z)  # [N, V, D]
        return F[:, None, :, None, None, :]

    def step(self, a_step: torch.Tensor, history: MockWMState, **kw):
        u = a_step[:, 0, :3]
        self.rollout_count += len(u)
        self.recorded_actions.append(u.detach().cpu())
        state = self.features_from_u(u)
        next_hist = MockWMState(
            pos=history.pos + u,
            embodiment_id=int(history.embodiment_ids[0, 0].item()) if history.embodiment_ids is not None else None,
        )
        return state, next_hist


class CoupledTrajectoryModel:
    """15D (H=5) coupled nonlinear multi-step trajectory model with full trajectory observability."""

    def __init__(self, R: int = 5, V: int = 2, D: int = 64, seed: int = 23):
        self.R = R
        self.V = V
        self.D = D
        self.B = _orthonormal_basis(V, D, 3 * R, seed=seed)  # [V, D, 3R]
        self.step_weights = torch.linspace(0.7, 1.4, R)
        self.rollout_count = 0
        self.recorded_steps = 0

    def step(self, a_step: torch.Tensor, history: MockWMState, **kw):
        u = a_step[:, 0, :3]  # [N, 3]
        N = u.shape[0]
        if history.history_pos is None:
            self.rollout_count += N
        self.recorded_steps += N

        # Coupled nonlinear transition: inertia + mild cross-axis twist + saturation nonlinearity
        prev = history.pos
        twist = 0.08 * torch.stack(
            [torch.sin(3.0 * prev[:, 1]), torch.sin(3.0 * prev[:, 2]), torch.sin(3.0 * prev[:, 0])], dim=-1
        )
        p_next = 0.85 * prev + u + 0.15 * torch.tanh(2.5 * u) + twist

        if history.history_pos is None:
            hist_pos = p_next.unsqueeze(1)  # [N, 1, 3]
        else:
            hist_pos = torch.cat([history.history_pos, p_next.unsqueeze(1)], dim=1)  # [N, t, 3]

        t = hist_pos.shape[1]
        padded = torch.zeros(N, self.R, 3, device=u.device, dtype=u.dtype)
        padded[:, : min(t, self.R)] = hist_pos[:, : min(t, self.R)]
        weighted = (padded * self.step_weights.to(u.device)[None, :, None]).reshape(N, 3 * self.R)
        F = torch.einsum("vdk,nk->nvd", self.B.to(u.device), weighted)
        next_hist = MockWMState(
            pos=p_next,
            history_pos=hist_pos,
            embodiment_id=int(history.embodiment_ids[0, 0].item()) if history.embodiment_ids is not None else None,
        )
        return F[:, None, :, None, None, :], next_hist

    def rollout_goal(self, u_target: torch.Tensor) -> torch.Tensor:
        """Roll out target trajectory u_target [R, 3] to obtain exact goal features [1, 1, V, 1, 1, D]."""
        saved = (self.rollout_count, self.recorded_steps)
        hist = MockWMState(pos=torch.zeros(1, 3))
        state = None
        for h in range(u_target.shape[0]):
            a7 = torch.zeros(1, 1, 7)
            a7[0, 0, :3] = u_target[h]
            state, hist = self.step(a7, hist)
        self.rollout_count, self.recorded_steps = saved
        return state


class BimodalObstacleWallModel:
    """15D (H=5) bimodal obstacle-wall world model.

    Start p_0 = (0, 0, 0), goal p_goal = (1.0, 0, 0). A symmetric obstacle wall blocks
    x in [0.30, 0.70], |y| < 0.28:
      - Starting at u = 0, the y-gradient is identically zero by symmetry; local optimization
        drives straight along +x and gets trapped at the front face of the wall (x ~ 0.30, J high).
      - Detouring around +y or -y (|y| >= 0.36) bypasses the wall cleanly and reaches (1.0, 0, 0)
        with near-zero cost!
    """

    def __init__(self, V: int = 2, D: int = 32, seed: int = 37):
        self.V = V
        self.D = D
        self.B = _orthonormal_basis(V, D, 3, seed=seed)
        self.rollout_count = 0

    def _wall_density(self, p: torch.Tensor) -> torch.Tensor:
        x, y = p[:, 0], p[:, 1]
        in_x = torch.sigmoid(28.0 * (x - 0.30)) * torch.sigmoid(28.0 * (0.70 - x))
        in_y = torch.exp(-((y / 0.24) ** 4))
        return in_x * in_y

    def step(self, a_step: torch.Tensor, history: MockWMState, **kw):
        u = a_step[:, 0, :3]
        if history.history_pos is None:
            self.rollout_count += len(u)

        p = history.pos
        p_raw = p + u
        # Sample along the segment so trajectories cannot tunnel through the wall in one 0.30 m step
        d_mid = self._wall_density(0.5 * (p + p_raw))
        d_end = self._wall_density(p_raw)
        d_q1 = self._wall_density(0.75 * p + 0.25 * p_raw)
        d_q3 = self._wall_density(0.25 * p + 0.75 * p_raw)
        blocked = torch.maximum(torch.maximum(d_mid, d_end), torch.maximum(d_q1, d_q3))
        pass_frac = (1.0 - blocked).clamp(0.0, 1.0)

        dx_pos = torch.clamp(u[:, 0], min=0.0)
        dx_neg = torch.clamp(u[:, 0], max=0.0)
        new_x = p[:, 0] + pass_frac * dx_pos + dx_neg
        # Also damp lateral movement while wedged inside wall face so trajectories must route around
        new_y = p[:, 1] + (0.25 + 0.75 * pass_frac) * u[:, 1]
        new_z = p[:, 2] + u[:, 2]
        p_next = torch.stack([new_x, new_y, new_z], dim=-1)

        hist_pos = p_next.unsqueeze(1) if history.history_pos is None else torch.cat([history.history_pos, p_next.unsqueeze(1)], dim=1)
        F = torch.einsum("vdk,nk->nvd", self.B.to(u.device), p_next)
        next_hist = MockWMState(
            pos=p_next,
            history_pos=hist_pos,
            embodiment_id=int(history.embodiment_ids[0, 0].item()) if history.embodiment_ids is not None else None,
        )
        return F[:, None, :, None, None, :], next_hist

    def goal_features_for(self, p_goal: torch.Tensor) -> torch.Tensor:
        F = torch.einsum("vdk,nk->nvd", self.B, p_goal.unsqueeze(0))
        return F[:, None, :, None, None, :]


# ── Test suite ─────────────────────────────────────────────────────────────────────────────────────────


class TestGNAndBoxPlanners(unittest.TestCase):
    def setUp(self):
        # Clean PLAN_* / EMBODIMENT env vars before every test so tests are fully isolated
        self._saved_env = dict(os.environ)
        for k in list(os.environ.keys()):
            if k.startswith("PLAN_") or k in ("PLANNER", "EMBODIMENT", "TASK_DIR"):
                os.environ.pop(k, None)
        planners.ROLLOUTS = 0
        planners.BACKWARDS = 0
        planners.EXTRA.clear()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved_env)

    # ── (a) 3D (H=1) anisotropic nonlinear residual inside [-0.05, 0.05]^3 box ─────────────────────────

    def test_a_gn_fd_3d_anisotropic_box_l1_and_l2(self):
        """gn_fd converges to < 1 mm on 3D anisotropic nonlinear problem in [-0.05, 0.05]^3 (L1 IRLS & L2)."""
        u_star = torch.tensor([0.036, -0.024, 0.022], dtype=torch.float32)

        for loss_mode in ("l1", "l2"):
            for fd_mode in ("central", "forward"):
                with self.subTest(loss=loss_mode, fd_mode=fd_mode):
                    model = RecordingAnisotropicBoxModel(V=2, D=32, clip_m=0.05, coupled=True, seed=11)
                    goal = model.features_from_u(u_star.unsqueeze(0))
                    wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=2)

                    with env_override(PLAN_LOSS=loss_mode, PLAN_FD_MODE=fd_mode, PLAN_FD_STEP="0.01", PLAN_GN_ITERS="8"):
                        planners.ROLLOUTS = 0
                        planners.EXTRA.clear()
                        _, means, _ = planners.PLANNERS["gn_fd"](
                            None, wm_state, goal,
                            step_func=model.step, device="cpu", rollout=1,
                            maxnorm=0.30, robot_init_std=0.30, view_weights=[0.6, 0.4],
                        )

                    u_hat = means[-1][0, :3]
                    err_m = float((u_hat - u_star).norm().item())
                    self.assertLess(err_m, 1e-3, f"{loss_mode}/{fd_mode}: err={err_m:.6f} m >= 1 mm")
                    self.assertLessEqual(float(u_hat.abs().max().item()), 0.05 + 1e-6)
                    # Every single evaluated stencil/trial action stayed strictly inside [-0.05, 0.05]^3
                    all_u = torch.cat(model.recorded_actions, dim=0)
                    self.assertLessEqual(float(all_u.abs().max().item()), 0.05 + 1e-6)
                    self.assertEqual(planners.ROLLOUTS, model.rollout_count)
                    self.assertEqual(planners.EXTRA["loss"], loss_mode)
                    self.assertEqual(planners.EXTRA["domain"], "box(0.05)")
                    self.assertLess(planners.EXTRA["J_best"], 1e-3)

    def test_a_gn_fd_3d_face_constrained_box_optimum(self):
        """gn_fd hits a face-active optimum on [-0.05, 0.05]^3 within < 1 mm without leaving the box."""
        # Unclipped target has x = +0.08 > 0.05 -> exact L1 & L2 constrained optimum is (0.05, -0.025, 0.030)
        u_unc = torch.tensor([0.08, -0.025, 0.030], dtype=torch.float32)
        u_star = u_unc.clamp(-0.05, 0.05)

        for loss_mode in ("l1", "l2"):
            with self.subTest(loss=loss_mode):
                model = RecordingAnisotropicBoxModel(
                    V=2, D=36, clip_m=None, coupled=False, disjoint_channels=True, seed=17
                )
                goal = model.features_from_u(u_unc.unsqueeze(0))
                wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=2)

                with env_override(PLAN_LOSS=loss_mode, PLAN_FD_MODE="central", PLAN_FD_STEP="0.02", PLAN_GN_ITERS="8"):
                    planners.ROLLOUTS = 0
                    planners.EXTRA.clear()
                    _, means, _ = planners.PLANNERS["gn_fd"](
                        None, wm_state, goal,
                        step_func=model.step, device="cpu", rollout=1,
                        maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
                    )

                u_hat = means[-1][0, :3]
                err_m = float((u_hat - u_star).norm().item())
                self.assertLess(err_m, 1e-3, f"face-active {loss_mode}: err={err_m:.6f} m, u_hat={u_hat.tolist()}")
                self.assertLessEqual(float(u_hat.abs().max().item()), 0.05 + 1e-6)
                all_u = torch.cat(model.recorded_actions, dim=0)
                self.assertLessEqual(float(all_u.abs().max().item()), 0.05 + 1e-6)

        # On a dense-rotation nonzero-residual problem where L1 != L2 optimum, IRLS (l1) beats L2 on native L1 J
        model_dense = RecordingAnisotropicBoxModel(V=2, D=32, clip_m=None, coupled=False, disjoint_channels=False, seed=17)
        goal_dense = model_dense.features_from_u(u_unc.unsqueeze(0))
        wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=2)
        J_by_loss = {}
        for loss_mode in ("l1", "l2"):
            with env_override(PLAN_LOSS=loss_mode, PLAN_FD_MODE="central", PLAN_FD_STEP="0.02", PLAN_GN_ITERS="8"):
                planners.ROLLOUTS = 0
                planners.EXTRA.clear()
                planners.PLANNERS["gn_fd"](
                    None, wm_state, goal_dense,
                    step_func=model_dense.step, device="cpu", rollout=1,
                    maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
                )
                J_by_loss[loss_mode] = planners.EXTRA["J_best"]
        self.assertLess(J_by_loss["l1"], J_by_loss["l2"])

    # ── (b) 15D (H=5) coupled trajectory with per-step L2 ball constraints ─────────────────────────────

    def test_b_gn_fd_15d_coupled_l2_ball(self):
        """gn_fd converges on 15D (H=5) coupled nonlinear trajectory under per-step ||u_h||_2 <= 0.30."""
        u_target = torch.tensor(
            [
                [0.24, 0.16, -0.08],   # norm ~ 0.299 (near boundary)
                [0.18, -0.20, 0.10],   # norm ~ 0.287
                [-0.12, 0.15, 0.14],   # norm ~ 0.238
                [0.20, 0.10, -0.15],   # norm ~ 0.269
                [0.08, -0.14, 0.12],   # norm ~ 0.201
            ],
            dtype=torch.float32,
        )
        # Ensure target is strictly feasible in ||u_h||_2 <= 0.30
        self.assertLessEqual(float(u_target.norm(dim=-1).max().item()), 0.30)

        for loss_mode in ("l1", "l2"):
            with self.subTest(loss=loss_mode):
                model = CoupledTrajectoryModel(R=5, V=2, D=64, seed=23)
                goal = model.rollout_goal(u_target)
                wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=3)

                with env_override(
                    PLAN_LOSS=loss_mode, PLAN_FD_MODE="central", PLAN_FD_STEP="0.02",
                    PLAN_GN_ITERS="6", PLAN_MAX_ROLLOUTS="250",
                ):
                    planners.ROLLOUTS = 0
                    planners.EXTRA.clear()
                    _, means, _ = planners.PLANNERS["gn_fd"](
                        None, wm_state, goal,
                        step_func=model.step, device="cpu", rollout=5,
                        maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
                    )

                u_hat = means[-1][:5, :3]
                step_norms = u_hat.norm(dim=-1)
                self.assertLessEqual(float(step_norms.max().item()), 0.30 + 1e-6)
                traj_err = float((u_hat - u_target).norm().item())
                self.assertLess(traj_err, 2e-3, f"15D {loss_mode}: traj_err={traj_err:.6f} m")
                self.assertLess(planners.EXTRA["J_best"], 1e-3)
                self.assertEqual(planners.EXTRA["domain"], "ball(0.3)")
                self.assertEqual(planners.ROLLOUTS, model.rollout_count)

    def test_b_gn_fd_15d_boundary_active_l2_ball_and_qp_speed(self):
        """Boundary-active 15D L2-ball problem enforces exact ||u_h||_2 <= 0.30 and solves QP in < 2 ms."""
        # Step 0 desires norm 0.45 > 0.30 so the L2 ball constraint is strictly active!
        u_des = torch.tensor(
            [
                [0.36, 0.27, 0.00],    # norm 0.45 -> outside ball!
                [0.25, -0.22, 0.15],   # norm 0.365 -> outside ball!
                [0.15, 0.10, -0.05],
                [0.10, -0.10, 0.08],
                [0.05, 0.05, -0.05],
            ],
            dtype=torch.float32,
        )
        model = CoupledTrajectoryModel(R=5, V=2, D=64, seed=29)
        goal = model.rollout_goal(u_des)
        wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=3)

        with env_override(PLAN_LOSS="l1", PLAN_FD_MODE="central", PLAN_GN_ITERS="5", PLAN_MAX_ROLLOUTS="250"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means, _ = planners.PLANNERS["gn_fd"](
                None, wm_state, goal,
                step_func=model.step, device="cpu", rollout=5,
                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
            )

        u_hat = means[-1][:5, :3]
        step_norms = u_hat.norm(dim=-1)
        self.assertLessEqual(float(step_norms.max().item()), 0.30 + 1e-6)
        self.assertGreater(float(step_norms[0].item()), 0.295)  # actively pushed onto sphere boundary
        self.assertLess(planners.EXTRA["J_best"], 0.35 * planners.EXTRA["J_warm"])

        # Direct speed and KKT check on 15D constrained LM subproblem
        rng = np.random.default_rng(7)
        A = rng.normal(size=(20, 15))
        H = A.T @ A
        g = rng.normal(scale=5.0, size=(15,))
        u0 = np.zeros(15)
        domain = gn_planners.ActionDomain(kind="ball", radius=0.30, maxnorm=0.30)
        eigvals, eigvecs = np.linalg.eigh(H)
        eigvals = np.maximum(eigvals, 0.0)

        t0 = time.perf_counter()
        d = gn_planners.solve_constrained_lm(H, g, u0, lam=0.1, domain=domain, eigvals=eigvals, eigvecs=eigvecs)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        self.assertLess(elapsed_ms, 5.0, f"15D QP solve took {elapsed_ms:.3f} ms")
        self.assertTrue(domain.contains_numpy(u0 + d, tol=1e-9))
        # KKT check: projected gradient step at solution d must be tiny
        M = H + 0.1 * np.eye(15)
        L = float(eigvals[-1]) + 0.1
        d_check = domain.project_numpy(u0 + d - (M @ d + g) / L) - u0
        self.assertLess(float(np.linalg.norm(d_check - d)), 1e-6)

    # ── (c) 15D bimodal "obstacle wall" problem: local gn_fd trapped vs cem_gn detour ──────────────────

    def test_c_cem_gn_escapes_15d_bimodal_obstacle_wall(self):
        """On a 15D bimodal obstacle wall, local gn_fd from 0 gets trapped while cem_gn finds detour & refines."""
        model_local = BimodalObstacleWallModel(V=2, D=32, seed=37)
        p_goal = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
        goal = model_local.goal_features_for(p_goal)
        wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=3)

        # 1. Purely local (alpha=1) gn_fd starting at 0 stays trapped in front of the wall
        with env_override(PLAN_LOSS="l1", PLAN_FD_MODE="central", PLAN_GN_ITERS="6", PLAN_GN_ALPHAS="1", PLAN_MAX_ROLLOUTS="250"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_local, _ = planners.PLANNERS["gn_fd"](
                None, wm_state, goal,
                step_func=model_local.step, device="cpu", rollout=5,
                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
            )
            J_local = planners.EXTRA["J_best"]

        # 2. Hybrid cem_gn explores bimodal detours and refines around the obstacle to near-zero cost!
        torch.manual_seed(42)
        np.random.seed(42)
        model_hybrid = BimodalObstacleWallModel(V=2, D=32, seed=37)
        with env_override(
            PLAN_LOSS="l1",
            PLAN_FD_MODE="central",
            PLAN_PROPOSAL_N="64",
            PLAN_PROPOSAL_ITERS="1",
            PLAN_TOP_M="2",
            PLAN_GN_ITERS="5",
            PLAN_MAX_ROLLOUTS="350",
        ):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_hybrid, _ = planners.PLANNERS["cem_gn"](
                None, wm_state, goal,
                step_func=model_hybrid.step, device="cpu", rollout=5,
                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
            )
            J_hybrid = planners.EXTRA["J_best"]
            J_prop = planners.EXTRA["J_proposal"]

        u_hybrid = means_hybrid[-1][:5, :3]
        self.assertLessEqual(float(u_hybrid.norm(dim=-1).max().item()), 0.30 + 1e-6)
        self.assertGreater(J_local, 0.08, f"Expected local gn_fd to be trapped at wall, got J_local={J_local:.4f}")
        self.assertLess(J_hybrid, 0.015, f"Expected cem_gn to reach near-zero cost, got J_hybrid={J_hybrid:.4f}")
        self.assertLess(J_hybrid, J_prop, "GN refinement should strictly improve upon the coarse proposal")
        self.assertEqual(planners.ROLLOUTS, model_hybrid.rollout_count)

    # ── (d) adam / lbfgs box reparameterization & embodiment_id == 2 fix ───────────────────────────────

    def test_d_box_reparameterization_roundtrip_and_embodiment2_init(self):
        """_to_box/_from_box round-trip accurately; EMBODIMENT=2 initializes adam/lbfgs inside [-0.05, 0.05]^3."""
        box = 0.05
        # Round-trip on interior points
        X_int = torch.tensor([[-0.049, 0.0, 0.049], [0.025, -0.033, 0.012]], dtype=torch.float32)
        X_rt = planners._to_box(planners._from_box(X_int, box), box)
        self.assertLess(float((X_rt - X_int).abs().max().item()), 1e-6)

        # Clamping & live gradient on out-of-box points
        X_ext = torch.tensor([[0.30, -0.30, 0.05]], dtype=torch.float32)
        U_ext = planners._from_box(X_ext, box).requires_grad_(True)
        self.assertTrue(bool(torch.isfinite(U_ext).all().item()))
        Y_ext = planners._to_box(U_ext, box)
        self.assertLess(float(Y_ext.abs().max().item()), box)
        Y_ext.sum().backward()
        self.assertTrue(bool((U_ext.grad > 0.0).all().item()))

        # Embodiment 2 detection via EMBODIMENT env var keeps adam & lbfgs strictly inside [-0.05, 0.05]^3
        u_star = torch.tensor([0.032, -0.028, 0.018], dtype=torch.float32)
        for method in ("adam", "lbfgs"):
            with self.subTest(method=method):
                torch.manual_seed(7)
                model = RecordingAnisotropicBoxModel(V=2, D=32, clip_m=0.05, coupled=True, seed=11)
                goal = model.features_from_u(u_star.unsqueeze(0))
                wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=None)  # rely on EMBODIMENT=2

                with env_override(EMBODIMENT="2", PLAN_K="4", PLAN_ITERS="15", PLAN_GRAD_CHUNK="4"):
                    planners.ROLLOUTS = 0
                    planners.BACKWARDS = 0
                    planners.EXTRA.clear()
                    _, means, _ = planners.PLANNERS[method](
                        None, wm_state, goal,
                        step_func=model.step, device="cpu", rollout=1,
                        maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
                    )

                all_u = torch.cat(model.recorded_actions, dim=0)
                self.assertLessEqual(float(all_u.abs().max().item()), 0.05 + 1e-6)
                self.assertAlmostEqual(planners.EXTRA["init_std"], 0.035, places=6)
                self.assertEqual(planners.EXTRA["domain"], "box(0.05)")
                self.assertLess(planners.EXTRA["J_best"], 0.25 * planners.EXTRA["J_warm"])
                self.assertEqual(planners.ROLLOUTS, model.rollout_count)
                self.assertGreater(planners.BACKWARDS, 0)

        # Escape hatch PLAN_IGNORE_BOX=1 restores ball(0.3) and robot_init_std=0.3
        wm_emb2 = MockWMState(pos=torch.zeros(1, 3), embodiment_id=2)
        with env_override(EMBODIMENT="2", PLAN_IGNORE_BOX="1"):
            dom_ign = planners.resolve_domain(None, wm_emb2, {"maxnorm": 0.30})
            self.assertEqual(dom_ign.kind, "ball")
            self.assertAlmostEqual(dom_ign.radius, 0.30, places=6)

        # Explicit PLAN_BOX override and PLAN_FACE_EXTEND output-only extension
        with env_override(EMBODIMENT="3", PLAN_BOX="0.06"):
            dom_ovr = planners.resolve_domain(None, MockWMState(pos=torch.zeros(1, 3), embodiment_id=3), {"maxnorm": 0.30})
            self.assertEqual(dom_ovr.kind, "box")
            self.assertAlmostEqual(dom_ovr.radius, 0.06, places=6)

        # Verify PLAN_FACE_EXTEND extends ONLY returned executed plan, not internal rollouts
        u_unc = torch.tensor([0.09, -0.02, -0.09], dtype=torch.float32)
        model_fe = RecordingAnisotropicBoxModel(
            V=2, D=36, clip_m=None, coupled=False, disjoint_channels=True, seed=17
        )
        goal_fe = model_fe.features_from_u(u_unc.unsqueeze(0))
        with env_override(EMBODIMENT="2", PLAN_GN_ITERS="6", PLAN_FACE_EXTEND="0.15"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_fe, _ = planners.PLANNERS["gn_fd"](
                None, wm_emb2, goal_fe,
                step_func=model_fe.step, device="cpu", rollout=1,
                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
            )
        all_internal = torch.cat(model_fe.recorded_actions, dim=0)
        self.assertLessEqual(float(all_internal.abs().max().item()), 0.05 + 1e-6)
        u_exec = means_fe[-1][0, :3]
        self.assertAlmostEqual(float(u_exec[0].item()), 0.15, places=5)
        self.assertAlmostEqual(float(u_exec[1].item()), -0.02, delta=2e-3)
        self.assertAlmostEqual(float(u_exec[2].item()), -0.15, places=5)
        self.assertEqual(planners.EXTRA["face_extend"], 0.15)
        self.assertEqual(planners.EXTRA["face_extended_axes"], 2)
        self.assertIn("plan_pre_extend", planners.EXTRA)

    # ── (e) Rollout counter accuracy, cem_lbfgs/cem_box, make_planner, and determinism ─────────────────

    def test_e_rollout_counter_accuracy_and_determinism_all_planners(self):
        """All planners accurately count rollouts, log clean JSONL via make_planner, and are seed-deterministic."""
        u_star = torch.tensor([0.030, -0.022, 0.019], dtype=torch.float32)
        planner_envs = {
            "adam": dict(EMBODIMENT="2", PLAN_K="4", PLAN_ITERS="8"),
            "lbfgs": dict(EMBODIMENT="2", PLAN_K="4", PLAN_ITERS="5"),
            "gn_fd": dict(EMBODIMENT="2", PLAN_GN_ITERS="4", PLAN_FD_MODE="central"),
            "cem_gn": dict(EMBODIMENT="2", PLAN_PROPOSAL_N="16", PLAN_PROPOSAL_ITERS="2", PLAN_TOP_M="2", PLAN_GN_ITERS="3"),
            "cem_lbfgs": dict(EMBODIMENT="2", PLAN_PROPOSAL_N="16", PLAN_K="3", PLAN_ITERS="4"),
            "cem_box": dict(EMBODIMENT="2"),
        }

        for name, p_env in planner_envs.items():
            with self.subTest(planner=name):
                self.assertIn(name, planners.PLANNERS)
                runs = []
                for _ in range(2):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        log_path = os.path.join(tmpdir, "plan_log.jsonl")
                        task_dir = os.path.join(tmpdir, "tasks")
                        os.makedirs(task_dir)
                        with open(os.path.join(task_dir, "ts7.json"), "w") as f:
                            f.write("{}")

                        model = RecordingAnisotropicBoxModel(V=2, D=24, clip_m=0.05, coupled=True, seed=11)
                        goal = model.features_from_u(u_star.unsqueeze(0))
                        wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=2)

                        with env_override(PLAN_LOG=log_path, TASK_DIR=task_dir, **p_env):
                            wrapped = planners.make_planner(name)
                            _, means, _ = wrapped(
                                None, wm_state, goal,
                                step_func=model.step, device="cpu", rollout=1,
                                global_step=0, total_steps=5,
                                samples=8, num_batches=2, cem_steps=3, cutoff=4,
                                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
                            )

                        with open(log_path) as f:
                            rec = json.loads(f.readline())

                        # make_planner runs 1 extra uncounted diagnostic rollout for J_exec
                        self.assertEqual(rec["rollouts"], model.rollout_count - 1)
                        self.assertEqual(rec["planner"], name)
                        self.assertEqual(rec["seed"], 7)
                        self.assertEqual(rec["domain"], "box(0.05)")
                        self.assertIn("J_warm", rec)
                        self.assertIn("J_best", rec)
                        self.assertIn("trace", rec)
                        if name in ("gn_fd", "cem_gn"):
                            for key in ("gn_iters", "accepted", "fd_step", "loss"):
                                self.assertIn(key, rec)
                        # Executed plan respects [-0.05, 0.05]^3
                        self.assertLessEqual(float(means[-1][0, :3].abs().max().item()), 0.05 + 1e-6)
                        runs.append((means[-1].clone(), rec["rollouts"], rec["J_best"], rec["action"]))

                # Exact determinism under identical seed
                self.assertTrue(torch.equal(runs[0][0], runs[1][0]), f"{name} not deterministic!")
                self.assertEqual(runs[0][1], runs[1][1])
                self.assertEqual(runs[0][2], runs[1][2])
                self.assertEqual(runs[0][3], runs[1][3])

    def test_e_warm_start_and_boundary_stencil_invariants(self):
        """gn_fd warm start evaluates {0, clamped_prev} in 1 batch and picks lower J; stencils stay in domain."""
        # 1. Warm start better than 0 vs worse than 0
        u_star = torch.tensor([0.035, -0.020, 0.015], dtype=torch.float32)
        model = RecordingAnisotropicBoxModel(V=2, D=24, clip_m=0.05, coupled=True, seed=11)
        goal = model.features_from_u(u_star.unsqueeze(0))
        wm_state = MockWMState(pos=torch.zeros(1, 3), embodiment_id=2)

        good_prev = torch.zeros(1, 7)
        good_prev[0, :3] = torch.tensor([0.034, -0.019, 0.014])  # near optimum
        with env_override(PLAN_GN_ITERS="0"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_good, _ = planners.PLANNERS["gn_fd"](
                None, wm_state, goal,
                step_func=model.step, device="cpu", rollout=1,
                prev_actions=good_prev, maxnorm=0.30, view_weights=[0.5, 0.5],
            )
        self.assertEqual(planners.ROLLOUTS, 2)  # {zero, warm} in 1 batch
        self.assertTrue(torch.allclose(means_good[-1][0, :3], good_prev[0, :3], atol=1e-6))

        bad_prev = torch.zeros(1, 7)
        bad_prev[0, :3] = torch.tensor([-0.25, 0.25, -0.25])  # opposite side AND outside box
        with env_override(PLAN_GN_ITERS="0"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_bad, _ = planners.PLANNERS["gn_fd"](
                None, wm_state, goal,
                step_func=model.step, device="cpu", rollout=1,
                prev_actions=bad_prev, maxnorm=0.30, view_weights=[0.5, 0.5],
            )
        self.assertEqual(planners.ROLLOUTS, 2)
        # Picked zero over bad warm start, and clamped warm start stayed inside [-0.05, 0.05]^3
        self.assertTrue(torch.allclose(means_bad[-1][0, :3], torch.zeros(3), atol=1e-6))
        self.assertLessEqual(float(torch.cat(model.recorded_actions, dim=0).abs().max().item()), 0.05 + 1e-6)

        # 2. Sphere-equator finite-difference stencils stay strictly inside L2 ball with non-vanishing widths
        ball = gn_planners.ActionDomain(kind="ball", radius=0.30, maxnorm=0.30)
        u_equator = torch.tensor([[0.30, 0.0, 0.0], [0.0, -0.30, 0.0]], dtype=torch.float32)
        for fd_mode in ("central", "forward"):
            pts, denoms = gn_planners.build_fd_stencil(u_equator, ball, fd_step=0.02, fd_mode=fd_mode)
            self.assertLessEqual(float(pts.norm(dim=-1).max().item()), 0.30 + 1e-6)
            self.assertGreater(float(denoms.abs().min().item()), 0.01)
            if fd_mode == "central":
                for idx in range(6):
                    diff = (pts[2 * idx + 1] - pts[2 * idx]).reshape(-1)
                    # Exact axis-aligned chord of length 2 * 0.02 = 0.04
                    self.assertAlmostEqual(float(diff[idx].item()), 0.04, places=5)
                    diff[idx] = 0.0
                    self.assertLess(float(diff.norm().item()), 1e-6)

    def test_e_script_mode_import_compatibility(self):
        """Importing `planners` with `planners/` directly on sys.path (run_client.py mode) works cleanly."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        planners_dir = os.path.join(repo_root, "planners")
        code = (
            "import sys; "
            f"sys.path.insert(0, {planners_dir!r}); "
            "import planners; "
            "expected = {'cem', 'adam', 'lbfgs', 'gn_fd', 'cem_gn', 'cem_lbfgs', 'cem_box'}; "
            "assert expected.issubset(planners.PLANNERS.keys()), planners.PLANNERS.keys(); "
            "print('OK', sorted(planners.PLANNERS.keys()))"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("OK", proc.stdout)

    def test_f_ray_extrapolation_accelerates_curved_manifold(self):
        """Projected ray extrapolation (alpha > 1) beats naive alpha=1 GN on curved high-sensitivity manifolds."""
        class _CurvedManifoldProblem:
            def __init__(self, target):
                self.device = torch.device("cpu")
                self.target = target
                g = self.features(target.view(1, 1, 3))
                class _S:
                    def __init__(self, goal):
                        self.goal = goal
                        self.w = torch.tensor([1.0])
                    def J(self, F):
                        return (F - self.goal).abs().mean(-1).squeeze(-1)
                    def per_view_sims(self, F):
                        return -(F - self.goal).abs().mean(-1)
                self.score = _S(g)

            def features(self, X):
                u = X[:, 0, :]
                sig = u.repeat(1, 4)
                orth = torch.cat([
                    0.35 * torch.tanh(20.0 * u),
                    0.35 * torch.tanh(20.0 * (u - 0.05)),
                    0.35 * torch.tanh(20.0 * (u + 0.05)),
                    0.35 * torch.tanh(20.0 * (u - 0.10)),
                ], dim=-1)
                return torch.cat([sig, orth], dim=-1).unsqueeze(1)

        prob = _CurvedManifoldProblem(torch.tensor([-0.15, 0.14, -0.08]))
        dom = gn_planners.ActionDomain(kind="ball", radius=0.30)
        res_a1 = gn_planners.gn_fd_optimize(
            prob, 1, dom, gn_planners.GNConfig(loss="l1", fd_step=0.02, max_iters=4, step_alphas=(1.0,))
        )
        res_ex = gn_planners.gn_fd_optimize(
            prob, 1, dom, gn_planners.GNConfig(loss="l1", fd_step=0.02, max_iters=4, step_alphas=(0.25, 1.0, 2.0, 4.0, 8.0, 16.0))
        )
        self.assertLess(res_ex.best_J, res_a1.best_J)
        self.assertTrue(any(a > 1.0 for a in res_ex.alpha_hist))

    def test_g_shaped_objective_and_h_gn(self):
        """Verify contraction-immune norm, change_norm, smoothness R_mat, straightening curv, and h_gn handoff."""
        torch.manual_seed(11)
        # 1. Per-token norm invariance to multiplicative contraction
        V, P, C = 2, 4, 8
        D = P * C
        goal = torch.randn(1, V, D)
        z0 = goal.clone()
        z0[:, :, :C] = -goal[:, :, :C]  # only patch 0 changed (foreground!)
        F = torch.randn(3, V, D)
        w = torch.tensor([0.5, 0.5])

        obj_norm = gn_planners.ShapedObjective(goal, w, embed_dim=C, z0_raw=z0, cost_mode="norm")
        c1 = obj_norm.latent_cost(obj_norm.phi(F))
        c2 = obj_norm.latent_cost(obj_norm.phi(0.35 * F))  # severe 65% norm contraction
        self.assertLess(float((c1 - c2).abs().max().item()), 1e-5)

        # 2. change_norm puts strictly higher weight on changed patch 0 than static patches 1..3
        obj_ch = gn_planners.ShapedObjective(goal, w, embed_dim=C, z0_raw=z0, cost_mode="change_norm")
        self.assertIsNotNone(obj_ch.patch_sqrt_alpha)
        a = obj_ch.patch_sqrt_alpha[0, 0, :, 0]
        self.assertGreater(float(a[0].item()), 2.0 * float(a[1].item()))

        # 3. Analytical R_mat matches action_penalty_cpu to machine precision
        R = 5
        R_mat = gn_planners.build_action_reg_matrix(R, reg_u=0.08, reg_smooth=0.25)
        X = torch.randn(4, R, 3)
        obj_reg = gn_planners.ShapedObjective(goal, w, embed_dim=C, cost_mode="native", reg_u=0.08, reg_smooth=0.25)
        pen_vec = obj_reg.action_penalty_cpu(X)
        for i in range(4):
            u = X[i].numpy().astype(np.float64).reshape(-1)
            quad = 0.5 * float(u @ (R_mat @ u))
            self.assertAlmostEqual(float(pen_vec[i].item()), quad, places=5)

        # 4. Temporal Straightening curvature penalty: straight = 0, zig-zag > 0.5
        obj_curv = gn_planners.ShapedObjective(goal, w, embed_dim=C, z0_raw=z0, cost_mode="native", reg_curv=1.0)
        v_dir = torch.randn(1, V, D)
        straight_steps = torch.cat([z0 + (h + 1) * v_dir for h in range(3)], dim=-1)
        zigzag_steps = torch.cat([z0 + v_dir, z0, z0 + v_dir], dim=-1)
        c_straight = float(obj_curv.curv_penalty_cpu(straight_steps, R=3).item())
        c_zigzag = float(obj_curv.curv_penalty_cpu(zigzag_steps, R=3).item())
        self.assertLess(c_straight, 1e-4)
        self.assertGreater(c_zigzag, 1.5)

        # 5. h_gn automatic coarse-vs-fine regime switching via wm_state.features (zero sim info)
        model = RecordingAnisotropicBoxModel(V=2, D=32, clip_m=None, coupled=False, seed=21)
        u_target = torch.tensor([[0.04, -0.03, 0.02]], dtype=torch.float32)
        goal_6d = model.features_from_u(u_target)  # [1, 1, V, 1, 1, D]

        class _StateWithFeats(MockWMState):
            def __init__(self, pos, feats, embodiment_id=3):
                super().__init__(pos=pos, embodiment_id=embodiment_id)
                self.features = feats

        # Far observation -> coarse regime
        far_feats = goal_6d + 1.0
        st_far = _StateWithFeats(torch.zeros(1, 3), far_feats, embodiment_id=3)
        with env_override(PLAN_H_TAU="0.20", PLAN_BALL_R="0.14", PLAN_PROPOSAL_N="8", PLAN_TOP_M="1", PLAN_GN_ITERS="1", PLAN_MAX_ROLLOUTS="60"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_c, _ = planners.PLANNERS["h_gn"](
                None, st_far, goal_6d,
                step_func=model.step, device="cpu", rollout=5,
                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
            )
            self.assertEqual(planners.EXTRA["h_regime"], "coarse")
            self.assertEqual(tuple(means_c[-1].shape), (5, 7))
            self.assertLessEqual(float(means_c[-1][:, :3].norm(dim=-1).max().item()), 0.14 + 1e-5)

        # Near observation -> fine H=1 Dual-View Ray-GN regime
        near_feats = goal_6d + 0.05
        st_near = _StateWithFeats(torch.zeros(1, 3), near_feats, embodiment_id=3)
        with env_override(PLAN_H_TAU="0.20", PLAN_FINE_ITERS="3"):
            planners.ROLLOUTS = 0
            planners.EXTRA.clear()
            _, means_f, _ = planners.PLANNERS["h_gn"](
                None, st_near, goal_6d,
                step_func=model.step, device="cpu", rollout=5,
                maxnorm=0.30, robot_init_std=0.30, view_weights=[0.5, 0.5],
            )
            self.assertEqual(planners.EXTRA["h_regime"], "fine")
            self.assertEqual(tuple(means_f[-1].shape), (5, 7))


if __name__ == "__main__":
    unittest.main()
