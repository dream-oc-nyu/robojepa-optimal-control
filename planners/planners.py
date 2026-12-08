"""Planners that stand in for mpc_utils.cem inside the official policy_client.py: same arguments, same return value
(rewards, means, stds). run_client.py swaps the one named by PLANNER in (make_planner); the official code stays
untouched.

Planners (PLANNER=<name>, see PLANNERS), one file per family:
    cem         the official CEM, the baseline (mpc_utils.cem, unchanged)
    mppi        MPPI: samples around the current plan, weighted by exp(-J / temperature)       sampling.py
    cmaes       CMA-ES                                                                           sampling.py
    gn          Gauss-Newton on the l2 residual; with GN_SIGMA > 0 its Jacobian comes from
                Gaussian smoothing ("smoothed GN")                                               gauss_newton.py
    gd          gradient descent on the central-difference gradient of J; with GD_SIGMA > 0 on
                the sampled gradient of the Gaussian-smoothed J                                  gauss_newton.py
    adam        gradient-based shooting: Adam on the plan, by backpropagation through the
                predictor                                                                        shooting.py
    lbfgs       the same with L-BFGS                                                             shooting.py
    gn_fd       finite-difference damped Gauss-Newton with a batched sweep of step lengths
                along the step ("Ray-GN")                                                        ray_gn.py
    cem_gn, cem_lbfgs
                a sampled proposal, then refined by gn_fd or L-BFGS                              ray_gn.py
    cem_box     CEM inside the action domain                                                     ray_gn.py
    h_gn        coarse-to-fine switch between a sampled proposal and Gauss-Newton                ray_gn.py
    grid        the oracle of the one-step tasks: J on a grid over the whole search set, the
                best point kept (the model's best action up to the grid's resolution)            grid.py

Every planner but cem is a function plan(problem, x0) -> (x, sims) (core.py says what each is), and they share one
entry, solve(): it builds the problem of the call with its action domain, takes the client's previous plan as x0,
runs the planner in the precision PLAN_FP32 sets, and packs the plan x into cem()'s return value. To add a planner,
write such a function and add it to PLANNERS.

Environment variables shared by all planners but cem:
    PLANNER           the entry of PLANNERS to use (default cem; read by run_client.py)
    PLAN_BOX          b > 0: the planners search each coordinate of a step in [-b, b] metres. 0: the ball of radius
                      PLAN_BALL_R (default the client's maxnorm). Unset: the box the model sees, 0.05 *
                      action_repeat, on the clipped embodiment (EMBODIMENT=2: Reach, ObjectReach); the ball on the
                      unclipped one (EMBODIMENT=3: ObstacleReach, ObjectPush). See core.action_domain
    PLAN_FP32         1 (default): the rollouts run in fp32, the fp16 KV cache cast up; 0: under the client's fp16
                      autocast, as cem()
    PLAN_CHUNK        batch size of the rollouts (default 32)
    PLAN_FACE_EXTEND  > 0: on a box, coordinates of the returned plan within 2 mm of +-b are moved to +-PLAN_FACE_EXTEND
                      (default 0, off)
    PLAN_LOG          one JSON line per planning call (set by run_task.sh)
    PLAN_SEED_OFFSET  k (default 0): a different random draw on the same setup
    PLAN_BUDGET       n > 0: at most n equivalent forward passes (rollouts + 2 x backward passes) per planning call;
                      at the cap the planner stops and the best plan scored so far is executed (budget_stop in
                      PLAN_LOG). 0 (default): no cap. Not for cem (its preset fixes its rollouts). See core.Problem
    PLAN_PATCH_POW    q > 0: patch weighting, for cem too. The cost weights each patch by how much it must change
                      from the episode's first observation to the goal, to the power q (core.patch_weights; the
                      presets use 4). 0 (default): off. Not for the ray_gn.py planners, which build their own cost
    EMBODIMENT        embodiment id (exported by run_task.sh)
Execution feedback, every planner including cem (Feedback):
    PLAN_RHO          1: log rho, realized over predicted decrease of J for each executed step (2 rollouts per call);
                      0 (default): off. PLAN_TR=1 turns it on
    PLAN_RHO_VIEW_W   the view weights of rho, e.g. "1,0" (default: side camera only on ObstacleReach and ObjectPush,
                      the cost's weights elsewhere)
    PLAN_RHO_MIN_DJ   rho is undefined (null) when the predicted decrease is at most this (default 1e-5)
    PLAN_TR           1: a trust radius from rho cuts each call's search set (default 0: actions unchanged)
    PLAN_TR_R0        initial radius per episode, m (default 0.05)
    PLAN_TR_MIN       smallest radius, m (default 0.005); the largest is the search set's own radius
    PLAN_TR_ETA1, PLAN_TR_ETA2   shrink below ETA1 (default 0.25), grow above ETA2 (default 0.75) if the step was at
                      the boundary (>= 0.9 radius)
    PLAN_TR_SHRINK, PLAN_TR_GROW  factors (default 0.5, 2)
    PLAN_TR_STD       1 (default): cem's robot_init_std scaled by radius / maxnorm
Per planner:
    MPPI_SAMPLES, MPPI_ITERS, MPPI_SIGMA, MPPI_DECAY, MPPI_TEMP           mppi
    CMA_SAMPLES, CMA_ITERS, CMA_SIGMA                                    cmaes
    GN_ITERS, GN_EPS, GN_LOSS (l2 | irls), GN_STARTS                     gn
    GN_SIGMA, GN_SAMPLES, GN_SIGMA_DECAY                                 gn: Jacobian from Gaussian smoothing (off at 0)
    GN_STEP           clip (default): the unconstrained step, then projected; qp: the step minimized over the box
    GD_LR, GD_ITERS, GD_EPS                                              gd
    GD_SIGMA, GD_SAMPLES, GD_SIGMA_DECAY                                 gd: gradient from Gaussian smoothing (off at 0)
    GRID_N, GRID_ZOOMS                                                   grid
    PLAN_K            candidate plans optimized in parallel (default 8 adam/lbfgs, 4 cem_lbfgs)
    PLAN_ITERS        Adam steps (default 20) or L-BFGS iterations (default 10)
    PLAN_LR           step size (default 0.1 Adam, 1.0 L-BFGS)
    PLAN_INIT_STD     std of the perturbations (default min(robot_init_std, 0.7 * b) on a box, else robot_init_std)
    PLAN_GRAD_CHUNK   candidates per forward+backward pass (default 4; lower it on out-of-memory)
    PLAN_LOSS_SCALE   J is multiplied by this before the backward pass (default 4096), so that small fp16 gradients
                      don't underflow; non-finite gradients are zeroed and counted (nonfinite in PLAN_LOG)
    PLAN_LOSS         the cost descended: l2 (default adam/lbfgs/cem_lbfgs) or l1 (default gn_fd/cem_gn, IRLS).
                      Either way all planners pick and report candidates by J (l1), so they stay comparable
    gn_fd, cem_gn, cem_lbfgs, cem_box, h_gn: PLAN_FD_*, PLAN_GN_*, PLAN_PROPOSAL_*, PLAN_TOP_M, PLAN_MAX_ROLLOUTS, ...,
                      see the top of ray_gn.py

Every planning call of a known setup seed first seeds Python's, numpy's and torch's generators from (seed, step,
PLAN_SEED_OFFSET) (make_planner), so the random samples depend on the call alone, not on what the process ran
before.
"""

import json
import os
import random
import time

import numpy as np
import torch

if __package__:
    from . import core, gauss_newton, grid, ray_gn, sampling, shooting
else:
    import core
    import gauss_newton
    import grid
    import ray_gn
    import sampling
    import shooting

try:
    from app.robo_jepa.mpc import mpc_utils

    _cem = mpc_utils.cem  # the original, taken before run_client.py swaps the module attribute
except ImportError:  # allows standalone CPU unit testing without a robo_jepa checkout
    _cem = None

PLANNERS = {
    "mppi": sampling.plan_mppi,
    "cmaes": sampling.plan_cmaes,
    "gn": gauss_newton.plan_gn,
    "gd": gauss_newton.plan_gd,
    "adam": shooting.plan_adam,
    "lbfgs": shooting.plan_lbfgs,
    "gn_fd": ray_gn.plan_gn_fd,
    "cem_gn": ray_gn.plan_cem_gn,
    "cem_lbfgs": ray_gn.plan_cem_lbfgs,
    "cem_box": ray_gn.plan_cem_box,
    "h_gn": ray_gn.plan_h_gn,
    "grid": grid.plan_grid,
}


def solve(name, world_model, wm_state, goal_features, patch_w=None, **kw):
    """One planning call of PLANNERS[name], with cem()'s arguments and return value (rewards, means, stds): one entry
    of each, the plan's per-view similarity, the plan [R, 7] and zeros. sims is computed here by one rollout of the
    plan (not counted) if the planner did not return it. patch_w: the episode's patch weights (None: off)."""
    core.check_call(goal_features, kw)
    if patch_w is not None and PLANNERS[name].__module__ == ray_gn.__name__:
        raise NotImplementedError(f"PLAN_PATCH_POW: {name} builds its own cost, without patch weights")
    problem = core.make_problem(world_model, wm_state, goal_features, kw, patch_w)
    x0 = core.previous_plan(kw.get("prev_actions"), problem.R, problem.device)
    core.BEST[:] = []
    with core.fp32():
        try:
            x, sims = PLANNERS[name](problem, x0)
        except core.BudgetExhausted:  # PLAN_BUDGET reached: the best plan scored so far (the start if none was)
            x = core.BEST[1].to(problem.device) if core.BEST else problem.domain.project_torch(x0)
            sims = None
            core.EXTRA["budget_stop"] = True
        if sims is None:
            sims = problem.score.per_view_sims(problem.features(x[None], count=False))[0]
    x, meta = core.apply_face_extend(x, problem.domain)  # also moves x to the CPU
    core.EXTRA.update(meta)
    plan = core.to_actions(x[None])[0]
    return [sims.cpu()], [plan], [torch.zeros_like(plan)]


# ── feedback from execution: rho and a trust radius across planning calls ─────────────────────────────
#
# After the action of call t-1 is executed, call t compares the realized decrease of J with the one the model
# predicted for that action:
#     dJ_real = J(z_{t-1}) - J(z_t)                   z = the encoded observation (wm_state.features[:, -1])
#     dJ_pred = J(P(z_{t-1}, 0)) - J(P(z_{t-1}, u0))   u0 the executed first step, 0 the zero action
#     rho     = dJ_real / dJ_pred
# dJ_pred is measured against the zero action's prediction, not against J(z_{t-1}): predicted and encoded latents
# differ by an offset that has nothing to do with the action. The two predictions are one batch of 2 rollouts
# (feedback_rollouts in PLAN_LOG, not counted in rollouts).
#
# Which views rho uses: PLAN_RHO_VIEW_W ("1,0": side camera only). Unset: side camera only on the unclipped
# embodiment (3: ObstacleReach, ObjectPush), where the wrist camera's features contract toward any goal as the arm
# moves (the probes' Probe B), which would lower the encoded J too and make rho look good without progress; the cost's
# own view weights elsewhere. Every line also logs both decreases per view (dJ_real_views_prev, dJ_pred_views), so
# rho can be recomputed with other weights afterwards (summarize.py rho).
#
# PLAN_TR=1 turns rho into a trust radius Delta: per episode, Delta starts at PLAN_TR_R0 and after every step
#     rho < ETA1                                -> Delta * SHRINK
#     rho > ETA2 and u0 at the boundary (>= 0.9 Delta, in the domain's norm)  -> Delta * GROW
#     otherwise, or rho undefined                -> Delta
# within [PLAN_TR_MIN, the full radius of the search set]. rho is undefined when dJ_pred <= PLAN_RHO_MIN_DJ: the model
# predicted no progress for u0, so the ratio says nothing about its step-length error (hold, don't shrink).
# Every planner but cem searches its domain (core.action_domain) cut to Delta, the same kind of set (box or ball)
# with a smaller radius (core.TR_RADIUS); cem gets maxnorm = Delta, its std scaled with Delta and its warm start
# projected into the ball.


class Feedback:
    """Per-episode state of the rho measurement and the trust radius."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None  # the previous call: its per-view J of the encoded observation, dJ_pred, |u0| and Delta
        self.radius = None

    @staticmethod
    def rho_weights(problem):
        """the view weights rho is computed with (see above)."""
        raw = os.environ.get("PLAN_RHO_VIEW_W", "").strip()
        if raw:
            w = torch.tensor([float(v) for v in raw.split(",")], dtype=torch.float32)
        elif problem.domain.embodiment_id == 3 and problem.score.w.numel() > 1:
            w = torch.zeros(problem.score.w.numel())
            w[0] = 1.0
        else:
            return problem.score.w.cpu()
        return w / w.sum()

    @staticmethod
    def encoded_views(problem, wm_state):
        """per-view J of the latest encoded observation [V]; None if the state carries no observation features"""
        z = core.extract_obs_features(wm_state, problem.device)  # [1, V, D]
        return None if z is None else -problem.score.per_view_sims(z)[0].cpu()

    @staticmethod
    def predicted_views(problem, u0):
        """per-view J(P(z, 0)) - J(P(z, u0)) [V], one batch of 2 one-step rollouts (not counted in rollouts)."""
        X = torch.stack([torch.zeros_like(u0), u0])[:, None]  # [2, 1, 3]
        J = -problem.score.per_view_sims(problem.features(X, count=False)).cpu()  # [2, V]
        return J[0] - J[1]

    def before(self, J_views, w, full_radius, kind):
        """rho of the previous step and, with PLAN_TR=1, this call's radius. Returns the log fields."""
        rec = dict(J_obs=float((J_views * w).sum()), J_obs_views=J_views.tolist(), rho_view_w=w.tolist())
        rho = None
        if self.prev is not None:
            dJ_real_v = self.prev["J_views"] - J_views
            dJ_real, dJ_pred = float((dJ_real_v * w).sum()), float((self.prev["dJ_pred_v"] * w).sum())
            rec.update(dJ_real_prev=dJ_real, dJ_pred_prev=dJ_pred, dJ_real_views_prev=dJ_real_v.tolist())
            if dJ_pred > core.env("PLAN_RHO_MIN_DJ", 1e-5):
                rho = dJ_real / dJ_pred
        rec["rho"] = rho
        if core.env("PLAN_TR", 0):
            hi = full_radius
            lo = min(core.env("PLAN_TR_MIN", 0.005), hi)
            if self.radius is None:
                self.radius = core.env("PLAN_TR_R0", 0.05)
            elif rho is not None:
                if rho < core.env("PLAN_TR_ETA1", 0.25):
                    self.radius *= core.env("PLAN_TR_SHRINK", 0.5)
                elif rho > core.env("PLAN_TR_ETA2", 0.75) and self.prev["u0_norm"] >= 0.9 * self.prev["radius"]:
                    self.radius *= core.env("PLAN_TR_GROW", 2.0)
            self.radius = min(max(self.radius, lo), hi)
            rec.update(tr_radius=self.radius, tr_kind=kind)
        return rec

    def after(self, J_views, dJ_pred_v, u0, kind, w):
        """remember this call for the next one's rho. Returns the log fields."""
        u0_norm = u0.abs().max().item() if kind == "box" else u0.norm().item()
        self.prev = dict(J_views=J_views, dJ_pred_v=dJ_pred_v, u0_norm=u0_norm, radius=self.radius)
        return dict(dJ_pred=float((dJ_pred_v * w).sum()), dJ_pred_views=dJ_pred_v.tolist(), feedback_rollouts=2)


def _cem_in_radius(kw, radius):
    """cem()'s arguments inside the trust ball: maxnorm, its sampling std scaled with it (PLAN_TR_STD=1, default) and
    its warm start projected into it (a copy: the client keeps its own)."""
    hi = float(kw.get("maxnorm", 0.3))
    kw = dict(kw, maxnorm=radius)
    if core.env("PLAN_TR_STD", 1) and "robot_init_std" in kw:
        kw["robot_init_std"] = float(kw["robot_init_std"]) * radius / hi
    prev = kw.get("prev_actions")
    if prev is not None and len(prev):
        prev = prev.clone()
        n = prev[:, :3].norm(dim=-1, keepdim=True).clamp(min=1e-12)
        prev[:, :3] = prev[:, :3] * (radius / n).clamp(max=1.0)
        kw["prev_actions"] = prev
    return kw


# ── the wrapper run_client.py installs as mpc_utils.cem ───────────────────────────────────────────────


def make_planner(name):
    """The planner `name` with cem()'s signature (cem itself, or solve), with one JSON line per planning call appended
    to PLAN_LOG: setup seed, step, the call's random seed, wall-clock time, predictor rollouts (forward; backwards: how
    many of them were also differentiated), the GPU memory allocated when the call starts and its peak during the
    call (PyTorch tensors only, torch.cuda.max_memory_allocated; the difference is what the planner itself needs),
    J of the executed plan (J_exec), the model's J after each of its steps (J_steps), the executed action, J after
    each iteration (trace: (rollouts so far, J), from TRACE; for CEM the mean J of the elites per iteration), and for
    CEM that mean in its last iteration (J_elite). Planners that fill EXTRA add its entries, which replace that trace
    where they hold one: adam / lbfgs log J of the warm start (J_warm), the best J they found (J_best), evaluations
    of all K candidates (evals), candidates with non-finite gradients (nonfinite) and after every evaluation (trace:
    (rollouts so far, best J so far, seconds so far)); the ray_gn.py planners log theirs (see there). t_start is the
    call's start (Unix time, s): the gaps between calls are the time spent outside planning (env steps, encoding).

    The client runs its task files in sorted(os.listdir()) order (policy_client.py), not in the order the seeds
    were listed: ts10.json before ts3.json. TASK_DIR (run_task.sh) recovers each call's seed from that order."""
    if name != "cem" and name not in PLANNERS:
        raise KeyError(f"PLANNER={name}: one of cem, {', '.join(PLANNERS)}")
    calls, episode = [0], [-1]
    fb = Feedback()
    patch_w = [None]  # PLAN_PATCH_POW > 0: the current episode's patch weights [V, P], from its first call
    task_dir = os.environ.get("TASK_DIR")
    seeds = [int(f[2:-5]) for f in sorted(os.listdir(task_dir)) if f.endswith(".json")] if task_dir else None

    def planner(world_model, wm_state, goal_features, **kw):
        step = kw.get("global_step", 0)  # 0 at the first call of every episode
        episode[0] += step == 0
        seed = seeds[episode[0]] if seeds and episode[0] < len(seeds) else None  # bookkeeping must never raise
        q = core.env("PLAN_PATCH_POW", 0.0)
        if q > 0 and (step == 0 or patch_w[0] is None):
            patch_w[0] = core.patch_weights(wm_state, goal_features, q)  # kept for the whole episode
            log = os.environ.get("PLAN_LOG")
            if log:  # one [V, P] array per setup, for inspection
                try:
                    np.save(os.path.join(os.path.dirname(log), f"patch_w_seed{seed}.npy"), patch_w[0].cpu().numpy())
                except OSError as e:
                    print(f"[planners] could not save the patch weights: {e!r}")
        if patch_w[0] is not None and name == "cem":
            kw = dict(kw, objective=core.patch_l1(patch_w[0], goal_features))
        rng_seed = None if seed is None else 1000 * seed + step + 1_000_000 * core.env("PLAN_SEED_OFFSET", 0)
        if rng_seed is not None:  # cem() samples from the global generators (np.random, torch.randn)
            random.seed(rng_seed)
            np.random.seed(rng_seed)
            torch.manual_seed(rng_seed)  # CUDA generators too
        core.ROLLOUTS, core.BACKWARDS, core.TRACE[:] = 0, 0, []
        core.EXTRA.clear()
        # execution feedback (Feedback): rho of the previous step and, with PLAN_TR=1, this call's search radius
        tr = bool(core.env("PLAN_TR", 0))
        feedback = (core.env("PLAN_RHO", 0) or tr) and not isinstance(goal_features, dict)
        if step == 0:
            fb.reset()
        fb_rec, fb_ctx = {}, None
        if feedback:
            try:
                fp = core.make_problem(world_model, wm_state, goal_features, kw, patch_w[0])  # the full domain
                kind = "ball" if name == "cem" else fp.domain.kind
                full = float(kw.get("maxnorm", 0.3)) if name == "cem" else fp.full_radius
                w = Feedback.rho_weights(fp)
                J_views = Feedback.encoded_views(fp, wm_state)
                if J_views is not None:
                    fb_rec = fb.before(J_views, w, full, kind)
                    fb_ctx = (fp, J_views, kind, w)
            except Exception as e:  # bookkeeping must never end an episode
                print(f"[planners] execution feedback failed: {e!r}")
                fb.reset()
            if tr and fb.radius is not None:
                if name == "cem":
                    kw = _cem_in_radius(kw, fb.radius)
                else:
                    core.TR_RADIUS = fb.radius
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mem_start = torch.cuda.memory_allocated()
        else:
            mem_start = 0
        t = time.time()
        try:
            if name == "cem":
                rewards, means, stds = _cem(world_model, wm_state, goal_features, **kw)
            else:
                rewards, means, stds = solve(name, world_model, wm_state, goal_features, patch_w=patch_w[0], **kw)
        finally:
            core.TR_RADIUS = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_peak = torch.cuda.max_memory_allocated()
        else:
            mem_peak = 0
        seconds = time.time() - t
        if name == "cem":
            rollouts = kw["cem_steps"] * kw["samples"] * kw.get("num_batches", 1) * kw.get("world_size", 1)
        else:
            rollouts = core.ROLLOUTS
        problem = core.make_problem(world_model, wm_state, goal_features, kw, patch_w[0])
        x = means[-1][: problem.R, :3].to(problem.device)
        # J after each step of the executed plan, from one rollout (not counted); J_exec is the last one
        Fs = problem.features(x[None], count=False, every=True)  # [1, V, R*D]
        D = problem.score.goal.shape[-1]
        J_steps = [problem.score.J(Fs[..., h * D : (h + 1) * D]).item() for h in range(Fs.shape[-1] // D)]
        rec = dict(planner=name, call=calls[0], seed=seed, rng_seed=rng_seed, global_step=step,
                   t_start=round(t, 3), seconds=round(seconds, 3), rollouts=rollouts, backwards=core.BACKWARDS,
                   gpu_mem_start_gb=round(mem_start / 1e9, 3), gpu_mem_peak_gb=round(mem_peak / 1e9, 3),
                   J_exec=J_steps[-1], J_steps=J_steps, action=x.flatten().tolist(), trace=list(core.TRACE))
        rec.update(core.EXTRA)  # adam, lbfgs and the ray_gn.py planners keep their own trace there
        if fb_ctx is not None:
            fp, J_views, kind, w = fb_ctx
            try:
                rec.update(fb_rec, **fb.after(J_views, Feedback.predicted_views(fp, x[0]), x[0].cpu(), kind, w))
            except Exception as e:
                print(f"[planners] execution feedback failed: {e!r}")
                fb.reset()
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
