"""Per setup, two configurations side by side. "Steps begun inside the margin" counts the steps that started with an
arm joint within 0.15 rad of its limit, which is when the env carries out no translation, whatever was commanded.
Run from the repo:
    python pair_check.py <task folder> <config A> <config B>      e.g. cem32_300m cem32_guard_300m"""
import os, sys
import numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd

LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
folder, A, B = sys.argv[1:4]
eps = {(e["cfg"], e["seed"]): e for e in rd.episodes(folder) if e["cfg"] in (A, B)}


def row(e):
    z = np.load(os.path.join(folder, e["folder"], f"ep_ts{e['seed']}_0.npz"), allow_pickle=True)
    J, st = np.asarray(z["joints"], dtype=float), rd.stalled_steps(e)
    still = [bool(f) for f in st]
    frozen = sum(f and np.minimum(J[1 + t, :7] - LO, HI - J[1 + t, :7]).min() < 0.15 for t, f in enumerate(still)) \
        if len(J) == len(st) + 2 else -1
    inside = [t for t in range(len(st)) if np.minimum(J[1 + t, :7] - LO, HI - J[1 + t, :7]).min() < 0.15] \
        if len(J) == len(st) + 2 else []
    c = e["calls"]
    g = [r for r in c if "guard_clear" in r]
    return dict(final=float(e["rew"][-1]), ncr=float(e["rew"].mean()), dist=100 * float(e["dist"][-1]), still=sum(still),
                frozen=frozen, inside=f"{len(inside)}" + (f" (from {inside[0]})" if inside else ""), cut=sum(bool(r.get("guard_cut")) for r in g) if g else None,
                clear=100 * min(r["guard_clear"] for r in g) if g else None,
                margin=float(np.minimum(J[1:, :7] - LO, HI - J[1:, :7]).min()))


both = sorted(s for (c, s) in eps if c == A and (B, s) in eps)
print(f"A = {A}, B = {B}, {len(both)} shared setups\n")
print("| Seed | Final A | Final B | End dist A (cm) | End dist B (cm) | Steps begun inside the margin A (first) | same, B "
      "| Steps the guard changed (B) | Closest to the zone (B, cm) | Smallest joint margin B (rad) |\n|" + "---|" * 10)
d = []
for s in both:
    a, b = row(eps[A, s]), row(eps[B, s])
    d.append((a["final"], b["final"], a["ncr"], b["ncr"], a["frozen"] > 0))
    f = lambda v, p: "-" if v is None else f"{v:.{p}f}"
    print(f"| {s} | {a['final']:.3f} | {b['final']:.3f} | {a['dist']:.1f} | {b['dist']:.1f} | {a['inside']} | {b['inside']} "
          f"| {f(b['cut'], 0)} | {f(b['clear'], 1)} | {b['margin']:.2f} |")
d = np.array(d, dtype=float)
for name, i in (("final", 0), ("NCR", 2)):
    x = d[:, i + 1] - d[:, i]
    rng = np.random.default_rng(0)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
    print(f"\n{name}: A {d[:, i].mean():.3f}, B {d[:, i + 1].mean():.3f}, diff {x.mean():+.3f} "
          f"(95% {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f}), {len(x)} setups")
    fz = d[:, 4] > 0
    if fz.any() and (~fz).any():
        print(f"  setups frozen in A ({int(fz.sum())}): A {d[fz, i].mean():.3f}, B {d[fz, i + 1].mean():.3f} | "
              f"the other {int((~fz).sum())}: A {d[~fz, i].mean():.3f}, B {d[~fz, i + 1].mean():.3f}")