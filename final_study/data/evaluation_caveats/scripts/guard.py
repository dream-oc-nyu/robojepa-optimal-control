"""The env's joint-limit guard, written into the model (PLAN_GUARD=1, used by planners.make_planner).

Why. The RoboCasa env wrapper zeroes the position command while any arm joint is within 0.15 rad of its limit
(robot_env.py, _REACH_JOINT_LIMIT_MARGIN_RAD). In our Obstacle runs this is what stalls are: joint 4 (the elbow) reaches
its lower limit, and from then on no translation is carried out, in any direction, to the end of the episode. The
predictor knows nothing of it, so the planners keep choosing such moves.

What is known without the predictor. Joint 4 alone sets the distance from the shoulder to the wrist centre (arm
geometry), so the guard's zone for joint 4 is a ball: wrist centre within R_ZONE of the shoulder. The env holds the
hand's orientation, so a hand translation dx moves the wrist centre by dx as well (measured on logged episodes: 0.9 cm
median error per step), and the planners' translations are in the arm's frame (measured: no rotation). So whether a
planned step enters the zone can be told before it is executed.

What PLAN_GUARD=1 does, for every planner and cem: a step that would take the wrist centre into the zone (plus
PLAN_GUARD_BUFFER) is replaced by one that goes up to the zone's edge and slides around it (advance()). This is done
  - in every rollout, so the predictor is shown where such a plan really leads and the planner scores it as that;
  - to the returned plan, so the executed step never commands a move into the zone.
A call that starts with the wrist inside the buffer (the last step ended nearer than predicted) is pushed back out to
its edge. A call that starts with a joint already inside the margin (the env carries out no translation then) predicts, and
commands, no motion.

It needs the arm's joint angles at each call: run_client.py reads them from the env's observations (observe()).
Only joint 4 is predicted ahead; the other joints' limits are only reported (guard_margin).

Logged per planning call: guard_clear (m, wrist centre's distance to the zone; negative inside), guard_margin (rad, the
smallest distance of any joint to its limit), guard_cut (the executed step was changed), guard_steps ([rollout starts,
continued steps] seen by the wrapped step function).

Environment variables:
    PLAN_GUARD         0 (default): off. 1: on
    PLAN_GUARD_BUFFER  0.05 m, kept between the wrist centre and the zone. On logged obstacle steps the wrist ended
                       nearer the shoulder than predicted by 2 cm or less in 95% of steps, 4 to 7 cm at worst
"""

import numpy as np
import torch

if __package__:
    from . import core
else:
    import core

MARGIN = 0.15  # rad, the env's _REACH_JOINT_LIMIT_MARGIN_RAD
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])  # the simulator's Panda limits
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),  # Franka Panda, modified DH:
      (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]            # (a, d, alpha) per joint
SHOULDER = np.array([0, 0, 0.333])

JOINTS = None  # the arm joints of the latest observation, set by observe()


def frames(q):
    """joint angles [7] -> the 7 joint frames [7, 4, 4] in the arm's base frame."""
    T, out = np.eye(4), []
    for (a, d, al), th in zip(DH, q[:7]):
        c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -d * sa], [s * sa, c * sa, ca, d * ca], [0, 0, 0, 1]])
        out.append(T)
    return np.array(out)


def wrist(q):
    """the wrist centre (where joints 5 and 6 meet) in the arm's base frame."""
    return frames(q)[4, :3, 3]


def reach(q4):
    """the distance from the shoulder to the wrist centre: a function of joint 4 only."""
    return float(np.linalg.norm(wrist([0, 0, 0, q4, 0, 0, 0]) - SHOULDER))


R_ZONE = reach(LOWER[3] + MARGIN)  # 0.250 m


def observe(result):
    """run_client.py calls this with every answer of the env server: keeps the joints of the observation in it."""
    global JOINTS
    obs = result[0] if isinstance(result, (list, tuple)) and result else result
    if isinstance(obs, dict) and obs.get("joints") is not None:
        JOINTS = np.asarray(obs["joints"], dtype=np.float64).ravel()[:7].copy()


def advance(u, dx, rho):
    """One commanded translation, kept out of the zone. u [N, 3]: wrist centre minus shoulder; dx [N, 3].
    -> (the translation to command instead [N, 3], the new u). A step whose straight path would come within rho of the
    shoulder is followed up to rho (not at all if it starts inside rho); what is left of it loses its component toward
    the shoulder and continues in the tangent plane there, so the wrist slides around the zone. The straight line to
    the new point stays outside rho, or, from a start inside rho, never comes nearer the shoulder. Every other step
    is unchanged. A step that starts inside rho also ends at rho or farther out (the push back)."""
    ud, dd = (u * dx).sum(-1), (dx * dx).sum(-1).clamp_min(1e-18)
    t = (-ud / dd).clamp(0, 1)  # where on the step the wrist is nearest the shoulder
    enter = (ud < 0) & ((u + t[:, None] * dx).norm(dim=-1) < rho)
    c = (u * u).sum(-1) - rho ** 2
    alpha = ((-ud - (ud * ud - dd * c).clamp_min(0).sqrt()) / dd).clamp(0, 1)  # the part of the step up to rho
    alpha = torch.where(c <= 0, torch.zeros_like(alpha), alpha)[:, None]
    edge = u + alpha * dx
    n = edge / edge.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    rest = (1 - alpha) * dx
    slide = alpha * dx + rest - (rest * n).sum(-1, keepdim=True).clamp(max=0) * n
    done = torch.where(enter[:, None], slide, dx)
    # a start inside rho (the last step ended nearer than predicted) is also pushed back out to rho; done has no
    # component toward the shoulder there, so the straight line to the new point only moves away from it
    end = u + done
    r_end = end.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    push = (c < 0)[:, None] & (r_end < rho)
    done = torch.where(push, end * (rho / r_end) - u, done)
    return done, u + done


class Guard:
    """What make_planner keeps for PLAN_GUARD."""

    def __init__(self):
        self.rho = R_ZONE + core.env("PLAN_GUARD_BUFFER", 0.05)
        self.u0, self.frozen0, self.steps = None, False, [0, 0]

    def start(self):
        """At a planning call: the wrist from the observed joints. -> what to log."""
        if JOINTS is None:
            raise RuntimeError("PLAN_GUARD=1 needs the arm's joints: run through planners/run_client.py (the env's "
                               "observations must carry 'joints')")
        q = JOINTS[:7]
        margin = float(np.minimum(q - LOWER, UPPER - q).min())
        self.u0 = torch.tensor(wrist(q) - SHOULDER, dtype=torch.float32)
        self.frozen0 = margin < MARGIN  # the env carries out no translation now
        self.steps = [0, 0]
        return dict(guard_clear=round(float(self.u0.norm()) - R_ZONE, 4), guard_margin=round(margin, 4))

    def wrap(self, step_func):
        """step_func with the guard: the translation of each action is replaced by the one advance() gives. The wrist
        of every rollout is carried on the state objects that the step function returns."""
        def step(action, history, **kw):
            u, n = getattr(history, "_guard", None), action.shape[0]
            if u is None:  # the first step of a rollout
                u = self.u0.to(action.device).expand(n, 3)
                self.steps[0] += 1
            else:
                if len(u) != n:
                    raise RuntimeError(f"PLAN_GUARD: a rollout changed its batch from {len(u)} to {n} between steps")
                self.steps[1] += 1
            if self.frozen0:
                done = torch.zeros_like(action[:, 0, :3])
            else:
                done, u = advance(u, action[:, 0, :3].float(), self.rho)
            action = action.clone()
            action[:, 0, :3] = done.to(action.dtype)
            out, new = step_func(action, history, **kw)
            new._guard = u
            return out, new

        return step

    def cut(self, plan):
        """plan [R, 3] -> (the plan to command instead [R, 3], whether its first step was changed)."""
        plan = plan.float().cpu()
        if self.frozen0:
            return torch.zeros_like(plan), bool(plan[0].norm() > 1e-6)
        u, out = self.u0[None].clone(), []
        for a in plan:
            done, u = advance(u, a[None], self.rho)
            out.append(done[0])
        out = torch.stack(out)
        return out, bool((out[0] - plan[0]).norm() > 1e-6)
