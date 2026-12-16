"""Two runs of the same planner on the same setups: this folder's cem32 run against the team table's CEM row.
Run from a checkout that has planners/run_diagnostics.py:
    python two_runs.py <task folder> <main_table_300m_1202.csv> [config] [task name in the csv] [planner name in the csv]"""
import csv, sys
import numpy as np
sys.path.insert(0, "planners")
import run_diagnostics as rd

folder, table = sys.argv[1:3]
cfg = sys.argv[3] if len(sys.argv) > 3 else "cem32_300m"
task = sys.argv[4] if len(sys.argv) > 4 else "ObstacleReach"
planner = sys.argv[5] if len(sys.argv) > 5 else "CEM, 32 samples"
mine = {e["seed"]: float(e["rew"][-1]) for e in rd.episodes(folder) if e["cfg"] == cfg}
theirs = {int(r["seed"]): float(r["final_reward"]) for r in csv.DictReader(open(table))
          if r["task"] == task and r["planner"] == planner}
both = sorted(set(mine) & set(theirs))
a, b = np.array([mine[s] for s in both]), np.array([theirs[s] for s in both])
d = b - a
rng = np.random.default_rng(0)
bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
print(f"{cfg} in {folder}: {len(mine)} setups; '{planner}' / {task} in the table: {len(theirs)} setups; shared: {len(both)}")
print(f"mean final reward: {a.mean():.3f} (this run) and {b.mean():.3f} (table); paired difference {d.mean():+.3f} "
      f"(95% {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f})")
print(f"setups differing by more than 0.3: {int((np.abs(d) > 0.3).sum())} of {len(both)}; by less than 0.05: {int((np.abs(d) < 0.05).sum())}")
print("largest: " + ", ".join(f"{both[i]}: {a[i]:.2f} vs {b[i]:.2f}" for i in np.argsort(-np.abs(d))[:8]))
