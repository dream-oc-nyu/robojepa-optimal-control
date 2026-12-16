"""Where do start and goal sit relative to the joint-4 guard zone, per setup? No GPU. Run from the repo:
    python zone_geometry.py <task folder> <config>        e.g. cem32_300m
Uses the goal's and the start's joints logged in each episode file. Clearance = wrist centre's distance to the zone
(cm; negative = inside, where the env carries out no translation). "Straight path" = the wrist going from start to
goal in a straight line."""
import os, sys
import numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd

LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2), (-0.0825, 0.384, -np.pi / 2)]
SHOULDER = np.array([0, 0, 0.333])


def wrist(q):
    T = np.eye(4)
    for (a, d, al), th in zip(DH, q[:5]):
        c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -d * sa], [s * sa, c * sa, ca, d * ca], [0, 0, 0, 1]])
    return T[:3, 3] - SHOULDER


R = float(np.linalg.norm(wrist([0, 0, 0, LO[3] + 0.15, 0])))
folder, cfg = sys.argv[1:3]
rows = []
for e in rd.episodes(folder):
    if e["cfg"] != cfg:
        continue
    z = np.load(os.path.join(folder, e["folder"], f"ep_ts{e['seed']}_0.npz"), allow_pickle=True)
    J = np.asarray(z["joints"], dtype=float)
    if J.ndim != 2 or J.shape[1] < 7 or len(J) < 3:
        continue
    g, s = wrist(J[0]), wrist(J[1])  # row 0: the goal's joints; row 1: the start's
    t = np.clip(-(s @ (g - s)) / max((g - s) @ (g - s), 1e-12), 0, 1)
    mg = np.minimum(J[0, :7] - LO, HI - J[0, :7])
    inside = sum(np.minimum(q[:7] - LO, HI - q[:7]).min() < 0.15 for q in J[1:-1])
    rows.append((e["seed"], 100 * (np.linalg.norm(s) - R), 100 * (np.linalg.norm(g) - R),
                 100 * (np.linalg.norm(s + t * (g - s)) - R), mg.min(), int(mg.argmin()) + 1, inside, float(e["rew"][-1]),
                 100 * np.linalg.norm(g - s)))
rows.sort()
print(f"{cfg}: {len(rows)} setups; the zone is the wrist centre within {100 * R:.1f} cm of the shoulder\n")
print("| Seed | Start clearance (cm) | Goal clearance (cm) | Straight path, nearest (cm) | Goal's smallest joint margin (rad) "
      "| Start-goal wrist distance (cm) | Steps begun inside the margin | Final reward |\n|" + "---|" * 8)
for r in rows:
    print(f"| {r[0]} | {r[1]:.1f} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.2f} (joint {r[5]}) | {r[8]:.1f} | {r[6]} | {r[7]:.3f} |")
A = np.array([[r[1], r[2], r[3], r[4], r[6], r[7]] for r in rows])
fz = A[:, 4] > 0
for name, m in (("setups that froze", fz), ("setups that did not", ~fz)):
    if m.any():
        print(f"\n{name} ({int(m.sum())}): goal clearance median {np.median(A[m, 1]):.1f} cm; goal within 3 cm of the zone "
              f"{int((A[m, 1] < 3).sum())}, within 8 cm {int((A[m, 1] < 8).sum())}; straight path enters the zone "
              f"{int((A[m, 2] < 0).sum())}, comes within 3 cm {int((A[m, 2] < 3).sum())}; start clearance median "
              f"{np.median(A[m, 0]):.1f} cm; mean final {A[m, 5].mean():.3f}")