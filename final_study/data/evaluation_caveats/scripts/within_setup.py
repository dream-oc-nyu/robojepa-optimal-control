"""Same setup, runs that froze against runs that did not. No GPU. Run from the repo:
    python within_setup.py <task folder> [config ...]      (no configs given = all)
A run "froze" if a step began with an arm joint within 0.15 rad of its limit (the env then carries out no translation).
Comparing runs of the SAME setup removes how hard the setup is from the comparison."""
import collections, os, sys
import numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd

LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
folder, want = sys.argv[1], set(sys.argv[2:])
runs = collections.defaultdict(list)  # seed -> [(config, steps inside, first, final, ncr)]
for e in rd.episodes(folder):
    if want and e["cfg"] not in want:
        continue
    z = np.load(os.path.join(folder, e["folder"], f"ep_ts{e['seed']}_0.npz"), allow_pickle=True)
    J = np.asarray(z["joints"], dtype=float)
    if J.ndim != 2 or J.shape[1] < 7 or len(J) != len(e["dist"]) + 2:
        continue
    inside = [t for t in range(len(e["dist"])) if np.minimum(J[1 + t, :7] - LO, HI - J[1 + t, :7]).min() < 0.15]
    runs[e["seed"]].append((e["cfg"], len(inside), inside[0] if inside else None, float(e["rew"][-1]), float(e["rew"].mean())))
n_runs = sum(len(v) for v in runs.values())
n_frozen = sum(r[1] > 0 for v in runs.values() for r in v)
multi = {s: v for s, v in runs.items() if len(v) > 1}
mixed = {s: v for s, v in multi.items() if any(r[1] > 0 for r in v) and any(r[1] == 0 for r in v)}
print(f"{n_runs} runs of {len(runs)} setups; {n_frozen} runs froze ({100 * n_frozen / max(n_runs, 1):.0f}%)")
print(f"setups run more than once: {len(multi)}; always froze {sum(all(r[1] > 0 for r in v) for v in multi.values())}, "
      f"never froze {sum(all(r[1] == 0 for r in v) for v in multi.values())}, froze in some runs only {len(mixed)}")
print("\n| Seed | Runs | Froze | Final, frozen runs | Final, other runs | Difference | Freeze began at step |\n|" + "---|" * 7)
D, N = [], []
for s, v in sorted(mixed.items()):
    a, b = [r[3] for r in v if r[1] > 0], [r[3] for r in v if r[1] == 0]
    D.append(np.mean(a) - np.mean(b))
    N.append(np.mean([r[4] for r in v if r[1] > 0]) - np.mean([r[4] for r in v if r[1] == 0]))
    print(f"| {s} | {len(v)} | {len(a)} | {np.mean(a):.3f} | {np.mean(b):.3f} | {D[-1]:+.3f} | "
          f"{', '.join(str(r[2]) for r in v if r[1] > 0)} |")
if D:
    D, N, rng = np.array(D), np.array(N), np.random.default_rng(0)
    ci = lambda x: np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)], [2.5, 97.5])
    print(f"\nwithin a setup, freezing changes the final reward by {D.mean():+.3f} on average "
          f"(95% {ci(D)[0]:+.3f} to {ci(D)[1]:+.3f}, {len(D)} setups), and the NCR by {N.mean():+.3f} "
          f"(95% {ci(N)[0]:+.3f} to {ci(N)[1]:+.3f})")