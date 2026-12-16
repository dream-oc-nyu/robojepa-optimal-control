"""Two checks on finished runs, from the files they already wrote (no GPU, needs only numpy):

    python planners/run_diagnostics.py <OUT/<task>> [more task folders ...] [--fig FILE.png]

Every folder below a task folder that holds episode files (ep_ts<seed>_0.npz) and a plan_log.jsonl is read; folders
<name>_s<seed> and <name>_shard<i>of<n> are pooled under <name>.

1. Setups where nothing moved. An episode is flagged when its distance to the goal never changed by more than 1 mm
   (MOVE_EPS) although the planner commanded at least 2 cm per step (CMD_MIN, median over the episode).
   - Reach, ObstacleReach (the distance is the end effector's): the arm did not move. If this holds for every planner
     on a setup, the setup tests no planner: the wrapper is blocking the motion (joint-limit guard or workspace bound).
   - ObjectReach, ObjectPush (the distance is the object's): the object was never moved. This is an outcome, not a
     fault of the setup, and is listed separately.
   The table gives, per setup, in how many of its runs (configurations) this happened.

2. Does the predicted cost track real progress? For each executed step: the drop in the best plan's predicted cost
   from one planning call to the next (J_exec[t-1] - J_exec[t]) against the real decrease in distance over the step
   executed between them (d[t-2] - d[t-1], with d[-1] = d0, the starting distance recovered from r = 1 - d / d0).
   Only pairs of calls with the same planning horizon are used (near the episode's end the horizon shrinks and J_exec
   is not comparable). Episodes with a frozen arm are left out; those with an unmoved object are kept. Per task and
   configuration: the number of steps, the Spearman
   correlation, and the share of steps where the predicted cost fell but the distance did not (false progress).
   This is a proxy: J_exec is the cost predicted for the end of the plan, not a measured cost of the reached state.
   For the tasks scored by the end effector's distance the table also gives the stalled steps: steps over which the
   distance changed by at most 1 mm although the command was at least 2 cm long (share of all steps, and the mean
   over episodes of the longest run of them). Frozen episodes are left out here too.

3. Runs made with PLAN_STALL (log or 1; planners.Stall): how well the planner's own stall signal, which uses only
   the camera features, agrees with the distances. Per configuration: steps with a signal, stalled by distance (as
   above), flagged by the planner, flagged among the stalled (caught), flagged among the others (false alarms), the
   median move_ratio of the stalled and of the other steps (the threshold PLAN_STALL_RATIO should lie between them),
   and the number of sidesteps (PLAN_STALL=1). End-effector tasks only.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

MOVE_EPS = 0.001  # m: a smaller change of the distance over a step counts as no motion
CMD_MIN = 0.02  # m: the median commanded first-step length an episode needs to count as "commanded to move"
# (compared with 1e-6 of slack: a 2 cm command is logged as 0.019999999 in fp32)
PREFIXES = ("env_info_reach_", "env_info_object_push_", "env_info_object_reach_")  # as summarize.py


def episodes(task_dir):
    """One dict per episode under task_dir."""
    for d in sorted(glob.glob(os.path.join(task_dir, "*"))):
        files = sorted(glob.glob(os.path.join(d, "ep_ts*_0.npz")))
        log_path = os.path.join(d, "plan_log.jsonl")
        if not files or not os.path.exists(log_path):
            continue
        log = [json.loads(line) for line in open(log_path) if line.strip()]
        cfg = re.sub(r"(_s\d+|_shard\d+of\d+)$", "", os.path.basename(d))
        for f in files:
            seed = int(re.search(r"ep_ts(\d+)_0\.npz$", f).group(1))
            z = np.load(f, allow_pickle=True)
            k = next((p for p in PREFIXES if p + "reward" in z.files), None)
            if k is None:
                continue
            dist = np.asarray(z[k + "distance_to_goal"], dtype=float).ravel()
            rew = np.asarray(z[k + "reward"], dtype=float).ravel()
            calls = [c for c in log if c.get("seed") == seed]
            starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
            calls = calls[starts[-1]:] if starts else calls  # the last run, the one the episode file holds
            yield dict(cfg=cfg, seed=seed, dist=dist, rew=rew, calls=calls, object=k != PREFIXES[0],
                       folder=os.path.basename(d))


def start_distance(dist, rew):
    """d0 from r = 1 - d / d0 where 0 < r < 1 (median over such steps); None if no step has such a reward."""
    ok = (rew > 1e-6) & (rew < 1 - 1e-6)
    return float(np.median(dist[ok] / (1 - rew[ok]))) if ok.any() else None


def commanded(calls):
    """Median length (m) of the first step of each call's executed plan."""
    n = [float(np.linalg.norm(c["action"][:3])) for c in calls if c.get("action")]
    return float(np.median(n)) if n else float("nan")


def no_motion(ep):
    d = ep["dist"]
    return len(d) >= 2 and float(np.abs(np.diff(d)).max()) <= MOVE_EPS and commanded(ep["calls"]) >= CMD_MIN - 1e-6


def step_pairs(ep):
    """(drop in predicted cost between calls t-1 and t, real decrease over the step between them), same horizon."""
    calls, d = ep["calls"], ep["dist"]
    if len(calls) != len(d) or len(d) < 2:
        return []
    d0 = start_distance(d, ep["rew"])
    out = []
    for t in range(1, len(calls)):
        a, b = calls[t - 1], calls[t]
        if "J_exec" not in a or "J_exec" not in b or len(a.get("action", [])) != len(b.get("action", [])):
            continue
        before = d[t - 2] if t >= 2 else d0
        if before is None:
            continue
        out.append((a["J_exec"] - b["J_exec"], before - d[t - 1]))
    return out


def stalled_steps(ep):
    """per executed step t: True if the distance changed by at most MOVE_EPS although call t commanded at least
    CMD_MIN; None where it cannot be told (no command logged, or the first step without a known start distance)."""
    calls, d = ep["calls"], ep["dist"]
    if len(calls) != len(d):
        return []
    d0 = start_distance(d, ep["rew"])
    out = []
    for t in range(len(d)):
        before = d[t - 1] if t else d0
        a = calls[t].get("action")
        if before is None or not a:
            out.append(None)
        else:
            out.append(bool(abs(d[t] - before) <= MOVE_EPS and np.linalg.norm(a[:3]) >= CMD_MIN - 1e-6))
    return out


def longest_run(flags):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)  # ties are rare in these floats
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def report(task_dir):
    task = os.path.basename(os.path.normpath(task_dir))
    eps = list(episodes(task_dir))
    if not eps:
        print(f"\n## {task}: no run folders with episodes and a planning log")
        return None
    cfgs = sorted({e["cfg"] for e in eps})
    print(f"\n## {task}: {len(eps)} episodes, {len(cfgs)} configurations, "
          f"{len({e['seed'] for e in eps})} setups")

    # 1. no motion
    flagged = {}
    for e in eps:
        e["frozen"] = no_motion(e)
        runs = flagged.setdefault(e["seed"], [0, 0, [], e["object"]])
        runs[1] += 1
        if e["frozen"]:
            runs[0] += 1
            runs[2].append(f"{e['cfg']} ({100 * e['dist'][-1]:.1f} cm, commanded {100 * commanded(e['calls']):.0f} cm)")
    hits = {s: v for s, v in flagged.items() if v[0]}
    what = "object never moved" if eps[0]["object"] else "arm did not move"
    if hits:
        print(f"\n| Setup | Runs where the {what} | Of | In every run | Which |\n|---|---|---|---|---|")
        for s in sorted(hits):
            n, of, which, _ = hits[s]
            print(f"| {s} | {n} | {of} | {'yes' if n == of else 'no'} | {'; '.join(which[:4])}{' ...' if len(which) > 4 else ''} |")
    else:
        print(f"\nNo episode where the {what} while the planner commanded motion.")

    # 2. predicted cost against real progress
    arm = not eps[0]["object"]
    print("\n| Configuration | Episodes | Steps | Spearman (cost drop, real decrease) | False progress "
          "| Stalled steps | Longest stall (mean) |\n|---|---|---|---|---|---|---|")
    pooled, skipped = [], 0
    for cfg in cfgs:
        pairs, n_ep, flags, longest = [], 0, [], []
        for e in eps:
            if e["cfg"] != cfg or (e["frozen"] and not e["object"]):  # a frozen arm tests nothing; an unmoved object does
                continue
            p = step_pairs(e)
            skipped += not p
            n_ep += bool(p)
            pairs += p
            if arm:
                f = [x for x in stalled_steps(e) if x is not None]
                flags += f
                longest.append(longest_run(f))
        if not pairs:
            continue
        dj, dd = np.array(pairs).T
        fell = dj > 0
        false_prog = float((dd[fell] <= MOVE_EPS).mean()) if fell.any() else float("nan")
        rho = spearman(dj, dd)
        stall_txt = f"{100 * np.mean(flags):.0f}% of {len(flags)} | {np.mean(longest):.1f}" if arm and flags else "n/a | n/a"
        print(f"| `{cfg}` | {n_ep} | {len(pairs)} | {'n/a' if np.isnan(rho) else f'{rho:+.2f}'} | "
              f"{'n/a' if np.isnan(false_prog) else f'{100 * false_prog:.0f}% of {int(fell.sum())}'} | {stall_txt} |")
        pooled += pairs
    if skipped:
        print(f"\n{skipped} episodes left out of the second table (no planning log for them, or its calls do not match "
              "the episode's steps).")
    if pooled:
        dj, dd = np.array(pooled).T
        rho = spearman(dj, dd)
        print(f"\nAll configurations pooled: {len(pooled)} steps, Spearman {'n/a' if np.isnan(rho) else f'{rho:+.2f}'}.")

    # 3. the planner's own stall signal against the distances
    rows = []
    for cfg in cfgs if arm else []:
        truth, flag, ratio, sides = [], [], [], 0
        for e in eps:
            if e["cfg"] != cfg or not any("move_ratio" in c for c in e["calls"]):
                continue
            sides += sum(c.get("kind") == "side" for c in e["calls"])
            st = stalled_steps(e)
            for t in range(len(st) - 1):  # call t + 1 reports on the step executed at call t
                c = e["calls"][t + 1]
                if st[t] is None or c.get("move_ratio") is None:
                    continue
                truth.append(st[t])
                flag.append(bool(c.get("stalled")))
                ratio.append(c["move_ratio"])
        if truth:
            truth, flag, ratio = np.array(truth), np.array(flag), np.array(ratio)
            med = lambda m: f"{np.median(ratio[m]):.2f}" if m.any() else "n/a"
            rows.append(f"| `{cfg}` | {len(truth)} | {int(truth.sum())} | {int(flag.sum())} | "
                        f"{int((flag & truth).sum())} of {int(truth.sum())} | {int((flag & ~truth).sum())} of "
                        f"{int((~truth).sum())} | {med(truth)} | {med(~truth)} | {sides} |")
    if rows:
        print("\n| Configuration (PLAN_STALL) | Steps | Stalled by distance | Flagged | Caught | False alarms "
              "| Median move_ratio, stalled | Median move_ratio, others | Sidesteps |\n|---|---|---|---|---|---|---|---|---|")
        print("\n".join(rows))
    return task, pooled


def figure(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = [r for r in results if r and r[1]]
    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8), squeeze=False, constrained_layout=True)
    for ax, (task, pairs) in zip(axes[0], results):
        dj, dd = np.array(pairs).T
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="0.6", lw=0.8)
        ax.scatter(dj, 100 * dd, s=10, alpha=0.5, color="#0072B2", edgecolors="none")
        rho = spearman(dj, dd)
        ax.set_title(f"{task}: {len(pairs)} steps" + ("" if np.isnan(rho) else f", Spearman {rho:+.2f}"), fontsize=10)
        ax.set_xlabel("Drop in predicted cost between planning calls")
        ax.set_ylabel("Real decrease in distance over the step (cm)")
    fig.savefig(path, dpi=200)
    print(f"\nfigure: {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task_dirs", nargs="+", help="OUT/<task> folders")
    ap.add_argument("--fig", help="save a scatter per task (needs matplotlib)")
    a = ap.parse_args()
    for d in a.task_dirs:
        if not os.path.isdir(d):
            sys.exit(f"{d}: not a folder")
    res = [report(d) for d in a.task_dirs]
    if a.fig:
        figure(res, a.fig)
