"""Execution feedback for any planner (PLAN_STALL, used by planners.make_planner): notice a command that was not
carried out, and get past what blocked it.

Why. The planners trust the predictor: the arm is told to move, and the next call assumes it did. When it did not
(pinned against something the predictor does not model, or stopped by the env wrapper's joint-limit guard or workspace
bound) the scene is unchanged, so the planner proposes the same command again, for the rest of the episode.

Detection. At call t, how much the observed features changed over the step executed at call t-1 is compared with how
much the model predicted they would:
    move_ratio = mean|z_t - z_{t-1}| / mean|z_pred - z_{t-1}|
(z: the encoder's features of the latest frame, all views; z_pred: the predictor's features after that step). The step
stalled if its command was at least PLAN_STALL_CMD metres long and move_ratio < PLAN_STALL_RATIO. Only what the robot
observes is used, never the env's distances.

Escape (PLAN_STALL=1), a sidestep-and-retry rule. The model predicted progress along the stalled command, so it cannot
say what is in the way; the next commands follow this rule until the planner's own command is carried out again:
  - the planner's command stalled: sidestep. The side v is chosen once per obstacle, as the best under the model's J
    among 8 directions perpendicular to the stalled command, and kept; the k-th sidestep at this obstacle is
    k * PLAN_STALL_STEP long (inside the action domain), so the excursion grows until it clears the obstacle;
  - a sidestep was carried out: the planner's command is executed again (the retry);
  - a sidestep stalled: that side is dropped and another is chosen (not within acos(PLAN_STALL_COS) of a dropped
    one); with no side left, straight back; if that stalls too, the rule gives up for this obstacle;
  - the planner's command is carried out: the obstacle is passed, and the memory of it is cleared.

Environment variables:
    PLAN_STALL        0 (default): off. log: measure and log only, the episode is unchanged. 1: also escape
    PLAN_STALL_RATIO  0.2      PLAN_STALL_CMD  0.02 m      PLAN_STALL_STEP  0.05 m      PLAN_STALL_COS  0.5
"""

import math

import torch

if __package__:
    from . import core
else:
    import core


def observed(wm_state):
    """the latest observed frame's features, [V, D] in fp32 on the CPU."""
    return core.extract_obs_features(wm_state, "cpu")[0]


class Stall:
    """What make_planner remembers between the calls of one episode."""

    def __init__(self):
        self.ratio_min, self.cmd_min = core.env("PLAN_STALL_RATIO", 0.2), core.env("PLAN_STALL_CMD", 0.02)
        self.step, self.cos0 = core.env("PLAN_STALL_STEP", 0.05), core.env("PLAN_STALL_COS", 0.5)
        self.reset()

    def reset(self):
        self.z = self.z_pred = self.a = None  # of the previous call: observed, predicted after its step, its command
        self.kind = "plan"  # what the previous command was: the planner's ("plan") or a sidestep ("side")
        self.u = self.v = None  # at the current obstacle: the stalled direction, the chosen side
        self.k, self.dropped, self.gave_up = 0, [], False

    def remember(self, z, z_pred, a, kind):
        self.z, self.z_pred, self.a, self.kind = z, z_pred.float().cpu(), a.float().cpu(), kind

    def check(self, z):
        """(move_ratio, stalled) of the step executed at the previous call."""
        if self.z is None:
            return None, False
        predicted = (self.z_pred - self.z).abs().mean().item()
        ratio = (z - self.z).abs().mean().item() / predicted if predicted > 1e-8 else None
        long_enough = self.a.norm().item() >= self.cmd_min - 1e-6  # a 2 cm command is 0.019999999 in fp32
        return ratio, ratio is not None and long_enough and ratio < self.ratio_min

    def next_kind(self, stalled):
        """"side" if this call's command is a sidestep, "plan" if it is the planner's; updates the obstacle memory."""
        if not stalled:
            if self.kind == "plan":  # the planner's command was carried out: no obstacle, or past it
                self.u, self.v, self.k, self.dropped, self.gave_up = None, None, 0, [], False
            return "plan"
        if self.kind == "side":  # this side is blocked too
            self.dropped.append(self.v)
            self.v = None
        elif self.u is None:  # a new obstacle
            self.u = self.a / self.a.norm()
        return "plan" if self.gave_up else "side"

    def sides(self):
        """the candidate sides [k, 3]: the 8 unit vectors at 45 degree spacing perpendicular to u that are not near
        a dropped side; if none is left, straight back (-u); if that was dropped too, none."""
        u = self.u
        e1 = torch.linalg.cross(u, torch.eye(3)[u.abs().argmin()])
        e1 = e1 / e1.norm()
        e2 = torch.linalg.cross(u, e1)
        ang = torch.arange(8) * (math.pi / 4)
        ring = torch.cos(ang)[:, None] * e1 + torch.sin(ang)[:, None] * e2
        ring = ring[self._free(ring)]
        if len(ring):
            return ring
        back = -u[None]
        return back[self._free(back)]

    def _free(self, cand):
        if not self.dropped:
            return torch.ones(len(cand), dtype=torch.bool)
        return (cand @ torch.stack(self.dropped).T).max(dim=1).values <= self.cos0

    def sidestep(self, problem, plan):
        """plan [R, 3] (the planner's) -> the sidestep [3] on the CPU, or None when the rule gives up. Choosing a side
        costs one rollout per candidate (counted in core.ROLLOUTS): the candidate as the first step, then the
        planner's later steps. Sidesteps are projected onto the action domain."""
        if self.v is None:
            cand = self.sides()
            if len(cand) == 0:
                self.gave_up = True
                return None
            X = plan[None].repeat(len(cand), 1, 1).to(problem.device)
            X[:, 0] = problem.domain.project_torch(self.step * cand).to(X)
            self.v = cand[problem.score.J(problem.features(X)).argmin().item()]
        self.k += 1
        return problem.domain.project_torch(self.k * self.step * self.v)
