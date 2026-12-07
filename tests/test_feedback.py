"""Execution feedback (planners.Feedback: rho and the trust radius) and summarize.py compute, without the world model
(CPU).

    REPO=<robo_jepa clone> python tests/test_feedback.py

Checks: rho is the realized over the predicted decrease, undefined when the model predicted none; the trust radius
starts at PLAN_TR_R0, halves below ETA1, doubles above ETA2 only when the step reached the boundary, holds otherwise
and stays within [PLAN_TR_MIN, the full radius]; rho's view weights (side camera only on embodiment 3, PLAN_RHO_VIEW_W
overrides); the predicted decrease against the zero action; core.Problem cuts its domain to core.TR_RADIUS and keeps
the full radius; cem's arguments inside the radius; make_planner end to end on a stub (the radius is set during the
call only, the log carries rho); and summarize.py compute's 300M-rollout column.
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "planners"), os.environ["REPO"]]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import core  # noqa: E402
import planners  # noqa: E402
import summarize  # noqa: E402

ENV = ("PLAN_TR", "PLAN_TR_R0", "PLAN_TR_MIN", "PLAN_RHO_VIEW_W", "PLAN_BOX", "PLAN_BALL_R", "PLAN_LOG", "TASK_DIR",
       "PLAN_RHO")
for k in ENV:
    os.environ.pop(k, None)

# ── rho and the trust radius schedule ─────────────────────────────────────────────────────────────────
w = torch.tensor([0.5, 0.5])
fb = planners.Feedback()
r = fb.before(torch.tensor([1.0, 1.0]), w, 0.10, "box")
assert r["rho"] is None and "tr_radius" not in r, r  # first call: nothing to compare, PLAN_TR off
fb.after(torch.tensor([1.0, 1.0]), torch.tensor([0.2, 0.2]), torch.tensor([0.05, 0.0, 0.0]), "box", w)
r = fb.before(torch.tensor([0.9, 0.9]), w, 0.10, "box")  # realized 0.1 of a predicted 0.2
assert abs(r["rho"] - 0.5) < 1e-6 and abs(r["dJ_real_prev"] - 0.1) < 1e-6 and abs(r["dJ_pred_prev"] - 0.2) < 1e-6, r
fb.after(torch.tensor([0.9, 0.9]), torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0, 0.0]), "box", w)
assert fb.before(torch.tensor([0.8, 0.8]), w, 0.10, "box")["rho"] is None  # no predicted decrease: undefined

os.environ.update(PLAN_TR="1", PLAN_TR_R0="0.04", PLAN_TR_MIN="0.01")


def step(fb, J_prev, J_now, dJ_pred, u0, kind="ball", full=0.10):
    fb.after(torch.tensor([J_prev]), torch.tensor([dJ_pred]), torch.tensor(u0), kind, torch.tensor([1.0]))
    return fb.before(torch.tensor([J_now]), torch.tensor([1.0]), full, kind)


fb = planners.Feedback()
assert fb.before(torch.tensor([1.0]), torch.tensor([1.0]), 0.10, "ball")["tr_radius"] == 0.04  # PLAN_TR_R0
radius = lambda r: round(r["tr_radius"], 9)
assert radius(step(fb, 1.0, 0.95, 0.1, [0.04, 0, 0])) == 0.04  # rho 0.5: between ETA1 and ETA2, hold
assert radius(step(fb, 0.95, 0.94, 0.1, [0.04, 0, 0])) == 0.02  # rho 0.1 < ETA1: halve
assert radius(step(fb, 0.94, 0.84, 0.1, [0.02, 0, 0])) == 0.04  # rho 1 and the step at the boundary: double
assert radius(step(fb, 0.84, 0.74, 0.1, [0.01, 0, 0])) == 0.04  # rho 1 but well inside: hold
assert radius(step(fb, 0.74, 0.64, 0.1, [0, 0.04, 0])) == 0.08
assert radius(step(fb, 0.64, 0.54, 0.1, [0, 0, 0.08])) == 0.10  # capped at the full radius
assert radius(step(fb, 0.54, 0.54, 0.0, [0, 0, 0.10])) == 0.10  # rho undefined: hold
for J in (0.6, 0.7, 0.8, 0.9):
    r = step(fb, J - 0.1, J, 0.1, [0.1, 0, 0])  # rho -1: halve, down to PLAN_TR_MIN
assert radius(r) == 0.01, r
fb = planners.Feedback()
fb.before(torch.tensor([1.0]), torch.tensor([1.0]), 0.10, "box")
assert radius(step(fb, 1.0, 0.9, 0.1, [0.038, 0.01, 0.0], kind="box")) == 0.08  # box: |u0|_inf 0.038 >= 0.9 * 0.04
os.environ.pop("PLAN_TR")
print("rho and trust radius schedule: ok")

# ── rho's view weights and the predicted decrease ─────────────────────────────────────────────────────
V, D = 2, 4
goal = torch.zeros(1, 1, V, 1, 1, D)
A = torch.randn(3, V * D)  # linear stub predictor: features = x @ A


def stub_problem(embodiment, kind="ball", radius=0.3, goal=goal):
    score = core.Scorer(goal, [0.5, 0.5], "cpu")
    dom = core.ActionDomain(kind=kind, radius=radius, box=radius if kind == "box" else 0.0, embodiment_id=embodiment)
    feats = lambda X, count=True, every=False: (X[:, -1] @ A + 1.0).view(len(X), V, D)
    return SimpleNamespace(score=score, domain=dom, device="cpu", features=feats, full_radius=radius, R=1)


assert torch.allclose(planners.Feedback.rho_weights(stub_problem(3)), torch.tensor([1.0, 0.0]))
assert torch.allclose(planners.Feedback.rho_weights(stub_problem(2)), torch.tensor([0.5, 0.5]))
os.environ["PLAN_RHO_VIEW_W"] = "3,1"
assert torch.allclose(planners.Feedback.rho_weights(stub_problem(2)), torch.tensor([0.75, 0.25]))
os.environ.pop("PLAN_RHO_VIEW_W")
pr = stub_problem(2)
u0 = torch.tensor([0.02, -0.01, 0.03])
pv = planners.Feedback.predicted_views(pr, u0)
Jv = lambda x: (x @ A + 1.0).view(V, D).abs().mean(-1)
assert torch.allclose(pv, Jv(torch.zeros(3)) - Jv(u0), atol=1e-6), pv
z = SimpleNamespace(features=torch.full((1, 2, V, 1, 1, D), 0.5))
assert torch.allclose(planners.Feedback.encoded_views(pr, z), torch.full((V,), 0.5))
print("rho views and predicted decrease: ok")

# ── the domain cut to the trust radius, and cem inside it ─────────────────────────────────────────────
mk = lambda: core.Problem(None, goal, None, None, "cpu", True, maxnorm=0.3, repeat=2, embodiment=2)
os.environ["PLAN_BOX"] = "0.10"
assert mk().domain.label() == "box(0.1)"
core.TR_RADIUS = 0.03
p = mk()
assert p.domain.label() == "box(0.03)" and p.box == 0.03 and p.full_radius == 0.10, (p.domain, p.box)
os.environ["PLAN_BOX"] = "0"
p = mk()
assert p.domain.label() == "ball(0.03)" and p.box == p.maxnorm == 0.03 and p.full_radius == 0.3
core.TR_RADIUS = 0.5  # larger than the domain: unchanged
assert mk().domain.label() == "ball(0.3)"
core.TR_RADIUS = None
os.environ.pop("PLAN_BOX")
kw = dict(maxnorm=0.3, robot_init_std=0.3, prev_actions=torch.tensor([[0.3, 0.0, 0.0, 0, 0, 0, 0.5]]))
k2 = planners._cem_in_radius(kw, 0.06)
assert k2["maxnorm"] == 0.06 and abs(k2["robot_init_std"] - 0.06) < 1e-9
assert torch.allclose(k2["prev_actions"][0, :3], torch.tensor([0.06, 0.0, 0.0])) and k2["prev_actions"][0, 6] == 0.5
assert kw["maxnorm"] == 0.3 and kw["prev_actions"][0, 0] == 0.3  # the client's own arguments untouched
print("trust-radius domain and cem arguments: ok")

# ── make_planner end to end on a stub ────────────────────────────────────────────────────────────────
goal_far = (torch.full((3,), 0.1) @ A + 1.0).view(1, 1, V, 1, 1, D)  # the stub's features at (0.1, 0.1, 0.1): the
# executed steps (radius, radius, radius) move toward it, so the predicted decrease is positive and rho defined
tmp = tempfile.mkdtemp()
os.environ.update(PLAN_LOG=os.path.join(tmp, "plan_log.jsonl"), PLAN_TR="1", PLAN_TR_R0="0.02")
seen = []


def fake_make_problem(world_model, wm_state, goal_features, kw, patch_w=None):
    p = stub_problem(2, kind="box", radius=0.10, goal=goal_far)
    if core.TR_RADIUS is not None:
        p.domain = core.ActionDomain(kind="box", radius=core.TR_RADIUS, box=core.TR_RADIUS, embodiment_id=2)
    return p


def fake_solve(name, world_model, wm_state, goal_features, patch_w=None, **kw):
    seen.append(core.TR_RADIUS)
    plan = torch.zeros(1, 7)
    plan[0, :3] = core.TR_RADIUS
    return [torch.zeros(V)], [plan], [torch.zeros_like(plan)]


orig = core.make_problem, planners.solve
core.make_problem, planners.solve = fake_make_problem, fake_solve
try:
    planner = planners.make_planner("gn")
    for t, val in enumerate((0.5, 0.4, 0.3)):
        planner(None, SimpleNamespace(features=torch.full((1, 2, V, 1, 1, D), val)), goal, global_step=t)
finally:
    core.make_problem, planners.solve = orig
    for k in ENV:
        os.environ.pop(k, None)
assert core.TR_RADIUS is None and seen[0] == 0.02, seen
log = [json.loads(line) for line in open(os.path.join(tmp, "plan_log.jsonl"))]
assert log[0]["rho"] is None and log[1]["rho"] is not None and log[2]["feedback_rollouts"] == 2, log[1]
assert all("tr_radius" in c and "dJ_pred_views" in c for c in log)
print("make_planner with feedback: ok")

def fake_solve_fixed(*args, **kw):
    seen.append(core.TR_RADIUS)
    return [torch.zeros(V)], [torch.full((1, 7), 0.02)], [torch.zeros(1, 7)]


# off by default: no rho fields, no extra rollouts, the search set untouched; PLAN_RHO=1 alone logs rho, no radius
for env, expect_rho in (({}, False), ({"PLAN_RHO": "1"}, True)):
    log_path = os.path.join(tempfile.mkdtemp(), "plan_log.jsonl")
    os.environ.update(PLAN_LOG=log_path, **env)
    seen.clear()
    core.make_problem, planners.solve = fake_make_problem, fake_solve_fixed
    try:
        planner = planners.make_planner("gn")
        for t, val in enumerate((0.5, 0.4)):
            planner(None, SimpleNamespace(features=torch.full((1, 2, V, 1, 1, D), val)), goal, global_step=t)
    finally:
        core.make_problem, planners.solve = orig
        for k in ENV:
            os.environ.pop(k, None)
    log = [json.loads(line) for line in open(log_path)]
    assert seen == [None, None], seen
    assert all(("rho" in c) == expect_rho and "tr_radius" not in c for c in log), (env, log[-1])
    assert all(c.get("feedback_rollouts", 0) == (2 if expect_rho else 0) for c in log)
print("rho off by default, PLAN_RHO=1 on: ok")

# ── summarize.py compute ─────────────────────────────────────────────────────────────────────────────
root = tempfile.mkdtemp()
for tag, size, rollouts in (("a_300m", "300m", 60), ("a_1b", "1b", 60)):
    d = os.path.join(root, tag)
    os.makedirs(d)
    open(os.path.join(d, "config.txt"), "w").write(f"seeds=0 task=reach\nembodiment=2 size={size} step=300k\n")
    with open(os.path.join(d, "plan_log.jsonl"), "w") as f:
        for t in range(5):
            f.write(json.dumps(dict(seed=0, global_step=t, rollouts=rollouts, seconds=1.0, feedback_rollouts=2)) + "\n")
    np.savez(os.path.join(d, "ep_ts0_0.npz"), env_info_reach_reward=np.array([0.2, 0.5, 0.9]),
             env_info_reach_distance_to_goal=np.array([0.2, 0.1, 0.02]))
os.environ["CSV"] = os.path.join(root, "c.csv")
summarize.compute(root, ["a_300m", "a_1b"])
os.environ.pop("CSV")
rows = open(os.path.join(root, "c.csv")).read().splitlines()
head = rows[0].split(",")
r300, r1b = (dict(zip(head, r.split(","))) for r in rows[1:])
assert float(r300["eq_fwd"]) == 310 and float(r300["compute_300m"]) == 310, r300
assert abs(float(r1b["compute_300m"]) - 310 * 1e9 / 300e6) < 1e-6, r1b
print("summarize compute: ok")
