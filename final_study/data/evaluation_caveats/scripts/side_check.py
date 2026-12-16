import sys, numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd
A, B = "cem32_300m", "cem32_stall_300m"
eps = {(e["cfg"], e["seed"]): e for e in rd.episodes(sys.argv[1])}
side = moved = retry = retry_ok = no_side = gave_up_eps = 0
for (cfg, seed), e in eps.items():
    if cfg != B: continue
    st, calls = rd.stalled_steps(e), e["calls"]
    if not st: continue
    quit_here = False
    for t, c in enumerate(calls):
        if c.get("stalled") and c.get("kind") == "plan": no_side += 1; quit_here = True
        if c.get("kind") != "side" or st[t] is None: continue
        side += 1
        if not st[t]:
            moved += 1
            if t + 1 < len(calls) and st[t + 1] is not None:
                retry += 1; retry_ok += not st[t + 1]
    gave_up_eps += quit_here
print(f"sidesteps {side}: carried out {moved}, blocked too {side - moved}")
print(f"retries after a carried-out sidestep {retry}: carried out {retry_ok}")
print(f"flagged stalls with no sidestep (rule had given up) {no_side}, in {gave_up_eps} episodes")
both = sorted(s for (c, s) in eps if c == A and (B, s) in eps)
for name, f in (("final", lambda e: e["rew"][-1]), ("NCR", lambda e: e["rew"].mean())):
    a = np.array([f(eps[A, s]) for s in both]); b = np.array([f(eps[B, s]) for s in both]); d = b - a
    rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    print(f"{name}: {len(both)} paired setups, off {a.mean():.3f}, on {b.mean():.3f}, diff {d.mean():+.3f} "
          f"(95% {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f}); better {int((d > .05).sum())}, worse {int((d < -.05).sum())}")
long_ = [s for s in both if rd.longest_run([bool(x) for x in rd.stalled_steps(eps[A, s])]) >= 3]
if long_:
    a = np.array([eps[A, s]["rew"][-1] for s in long_]); b = np.array([eps[B, s]["rew"][-1] for s in long_])
    print(f"final, the {len(long_)} setups where plain cem32 stalled 3+ steps in a row: off {a.mean():.3f}, on {b.mean():.3f}")