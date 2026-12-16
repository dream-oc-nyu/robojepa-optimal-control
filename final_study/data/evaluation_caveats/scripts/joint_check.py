"""Were the stalled steps frozen by the env's joint-limit guard? Run from the repo: python joint_check.py <task folder>
The guard zeroes the position command while any arm joint is within 0.15 rad of its limit (Meta's robot_env.py)."""
import collections, importlib.util, os, re, sys
import numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd

MARGIN = 0.15
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])  # Franka Panda, used if the
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])        # simulator's file is not found
src = "standard Panda limits (simulator file not found)"
try:
    root = importlib.util.find_spec("robosuite").submodule_search_locations[0]
    xml = open(os.path.join(root, "models", "assets", "robots", "panda", "robot.xml")).read()
    r = {int(n): tuple(map(float, v.split())) for n, v in
         re.findall(r'<joint[^>]*name="joint(\d)"[^>]*range="([^"]+)"', xml)}
    r.update({int(n): tuple(map(float, v.split())) for v, n in
              re.findall(r'<joint[^>]*range="([^"]+)"[^>]*name="joint(\d)"', xml)})
    if sorted(r) == list(range(1, 8)):
        LO, HI = np.array([r[i][0] for i in range(1, 8)]), np.array([r[i][1] for i in range(1, 8)])
        src = "the simulator's Panda file"
except Exception:
    pass
print(f"joint limits: {src}\n  lower {LO.tolist()}\n  upper {HI.tolist()}")

stats = collections.defaultdict(lambda: dict(st=[], mv=[], which=collections.Counter(), conv=[], skipped=0))
for e in rd.episodes(sys.argv[1]):
    if True:
        cfg, seed = e["cfg"], e["seed"]
        z = np.load(os.path.join(sys.argv[1], e["folder"], f"ep_ts{seed}_0.npz"), allow_pickle=True)
        J, st, s = np.asarray(z["joints"], dtype=float), rd.stalled_steps(e), stats[cfg]
        if J.ndim != 2 or J.shape[1] < 7 or len(J) != len(st) + 2 or not st:  # rows: goal, start, after each step
            s["skipped"] += 1
            continue
        conv = np.asarray(z["env_info_blocking_converged"]).ravel() if "env_info_blocking_converged" in z.files else None
        for t, flag in enumerate(st):
            if flag is None:
                continue
            q = J[1 + t, :7]  # the joints when step t began
            m = np.minimum(q - LO, HI - q)
            (s["st"] if flag else s["mv"]).append(m.min())
            if flag:
                j = int(m.argmin())
                s["which"][f"joint {j + 1} {'lower' if q[j] - LO[j] < HI[j] - q[j] else 'upper'}"] += 1
                if conv is not None and len(conv) == len(st):
                    s["conv"].append(bool(conv[t]))

print("\n| Configuration | Stalled steps | of them inside the guard's margin | Moving steps | of them inside the margin "
      "| Median margin, stalled (rad) | Median margin, moving | Joint nearest its limit on stalled steps |\n|---|---|---|---|---|---|---|---|")
for cfg, s in stats.items():
    a, b = np.array(s["st"]), np.array(s["mv"])
    if not len(a) and not len(b):
        print(f"| `{cfg}` | no usable episode ({s['skipped']} skipped) | | | | | | |")
        continue
    med = lambda x: f"{np.median(x):.3f}" if len(x) else "-"
    top = ", ".join(f"{k} ({v})" for k, v in s["which"].most_common(3))
    print(f"| `{cfg}` | {len(a)} | {int((a < MARGIN).sum())} | {len(b)} | {int((b < MARGIN).sum())} | {med(a)} | {med(b)} | {top} |")
    if s["conv"]:
        print(f"|  | env says the move converged on {sum(s['conv'])} of {len(s['conv'])} stalled steps | | | | | | |")
    if s["skipped"]:
        print(f"|  | {s['skipped']} episodes skipped (joint rows do not line up with steps) | | | | | | |")