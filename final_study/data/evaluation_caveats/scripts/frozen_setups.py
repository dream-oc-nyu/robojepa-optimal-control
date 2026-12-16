"""Which setups lost steps to the joint-limit guard? Run from the repo: python frozen_setups.py <task folder>
A step counts if it did not move (run_diagnostics.stalled_steps) and began with an arm joint within 0.15 rad of its limit."""
import collections, os, sys
import numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd

LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])  # the simulator's Panda limits
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
per = collections.defaultdict(dict)  # cfg -> seed -> (frozen steps, steps, first frozen step, final reward)
for e in rd.episodes(sys.argv[1]):
    z = np.load(os.path.join(sys.argv[1], e["folder"], f"ep_ts{e['seed']}_0.npz"), allow_pickle=True)
    J, st = np.asarray(z["joints"], dtype=float), rd.stalled_steps(e)
    if J.ndim != 2 or len(J) != len(st) + 2 or not st:
        continue
    fr = [bool(f) and float(np.minimum(J[1 + t, :7] - LO, HI - J[1 + t, :7]).min()) < 0.15 for t, f in enumerate(st)]
    per[e["cfg"]][e["seed"]] = (sum(fr), len(fr), fr.index(True) if any(fr) else None, float(e["rew"][-1]))
for cfg, d in per.items():
    hit = {s: v for s, v in d.items() if v[0]}
    ok = [v[3] for s, v in d.items() if not v[0]]
    print(f"\n{cfg}: {len(hit)} of {len(d)} setups lost at least one step to the guard; "
          f"{sum(v[0] >= 3 for v in hit.values())} lost 3 or more; {sum(v[0] == v[1] for v in hit.values())} never moved")
    print(f"  mean final reward: {np.mean([v[3] for v in hit.values()]) if hit else float('nan'):.3f} on those, "
          f"{np.mean(ok) if ok else float('nan'):.3f} on the other {len(ok)}")
    print("  seed (frozen steps/steps, first at step): " + ", ".join(f"{s} ({v[0]}/{v[1]}, {v[2]})" for s, v in sorted(hit.items())))
cfgs = list(per)
if len(cfgs) > 1:
    for i, a in enumerate(cfgs):
        for b in cfgs[i + 1:]:
            both = set(per[a]) & set(per[b])
            fa, fb = {s for s in both if per[a][s][0]}, {s for s in both if per[b][s][0]}
            print(f"\n{a} vs {b}: {len(both)} shared setups; frozen in both {len(fa & fb)}, only {a} {len(fa - fb)}, only {b} {len(fb - fa)}")
