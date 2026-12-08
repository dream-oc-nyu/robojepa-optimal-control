"""Markdown tables from run folders written by scripts/run_task.sh (OUT/<task>/<tag>/). Needs only numpy.

    python planners/summarize.py closed <OUT/<task>> [tag ...]               one row per run folder
    python planners/summarize.py rho <OUT/<task>> [tag ...]                  execution feedback, one row per folder
    python planners/summarize.py compute <OUT/<task>> [tag ...]              score against compute, across sizes
    python planners/summarize.py oracle <OUT/<task>> <grid tag> [tag ...]    every run against the grid oracle

A tag "a+b" pools run folders a and b into one row (one configuration split over several jobs); a setup both hold
counts once if it is the same episode, and stops the script if not. The score is the
paper's normalized cumulative reward (NCR, the mean of r_t over the episode's steps), or with METRIC=final the final
reward r_T (the paper scores ObstacleReach and ObjectPush this way). r_t = max(0, 1 - d_t / d_0), d the distance to
the goal of the end effector (Reach, ObstacleReach) or of the object (ObjectReach, ObjectPush).

Rollouts count every predictor rollout; backward passes count those of them that were also differentiated (adam,
lbfgs), each costing about two more. A setup run again in the same folder appends to plan_log.jsonl and overwrites
its episode file; only its last run's planning calls are counted. Episode wall time runs from the start of the first
planning call to the end of the last one: planning, env steps and encoding (logs before t_start was added: -).

`compute` puts runs of different predictor sizes on one compute axis. A rollout of a bigger predictor costs more, so
rollouts alone favour the big models. Every run uses the same encoder, images, tokens, horizon and action repeat for a
given task, so a rollout's FLOPs scale with the predictor's parameter count: the column "compute" is the episode's
equivalent forward passes (rollouts + 2 x backward passes + the execution-feedback rollouts) x params / 300M, in
"300M-rollouts". It is comparable within a task, not across tasks (other horizons). The size comes from the run's
config.txt (size=...); the parameter counts are the checkpoints' nominal sizes (PARAMS below; override with
PRED_PARAMS="1b=1.1e9,8b=7.6e9" when you have the exact counts). Planning GPU-seconds are listed too: they include what
FLOPs miss (small batches, backward passes, fp16 or fp32) but depend on the GPU, PLAN_CHUNK and precision, so compare
them only between runs on the same GPU type. With CSV=<path> the rows are also written there, for plotting.

`oracle` compares every run with a grid-oracle run (preset grid, planners/grid.py: the action the model rates best,
up to the grid's resolution), setup by setup on the setups both ran. The oracle's score is the model's ceiling;
"oracle - run" is what a better optimizer could still win (mean +- s.e. of the paired differences). "run > oracle"
counts setups where the run scored higher anyway: there, minimizing J better did not mean getting closer to the goal.
"J step 1 above oracle" compares the first call of each episode, whose start state every run shares: how much higher
the J of the run's first action is than the grid's (positive: the optimizer fell short; clearly negative: the grid is
too coarse, run grid_fine).

`rho` asks whether the execution feedback (planners.Feedback) tracks physical progress. The plan-log line of call t
holds rho, dJ_real_prev and dJ_pred_prev of the step executed at call t-1; that step's physical decrease is
d_{t-2} - d_{t-1} from the episode's distances (d_{-1} = d_0, recovered from r = 1 - d / d_0 when 0 < r < 1). It is
"no progress" when that decrease is at most 1 mm (PROGRESS_EPS, metres). Columns: steps with a defined rho, median
rho, the share of rho < 0, the share of no-progress steps among rho < ETA1 (PLAN_TR_ETA1, default 0.25) and among
rho >= ETA1 (the first should be clearly higher if rho is a usable signal), Spearman correlations of the realized and
of the predicted decrease of J with the physical decrease, and the mean trust radius (PLAN_TR=1 runs). A setup whose
number of distances differs from its number of planning calls cannot be aligned and is left out (counted).
"""

import glob
import json
import os
import sys

import numpy as np


def ms(v, f="{:.3f}"):
    v = np.asarray(v, dtype=float)
    return (f + " +- " + f).format(v.mean(), v.std()) if len(v) > 1 else f.format(v.mean())


def per_seed(root, tag):
    """seed -> score, d_T (cm) and the episode's plan-log lines, for run folder tag ("a+b": folders pooled)."""
    final = os.environ.get("METRIC") == "final"
    out, src = {}, {}  # src: seed -> (folder, reward per step), to check a setup that two pooled folders share
    for d in (os.path.join(root, t) for t in tag.split("+")):
        p = os.path.join(d, "plan_log.jsonl")
        log = [json.loads(line) for line in open(p)] if os.path.exists(p) else []
        for f in sorted(glob.glob(os.path.join(d, "ep_ts*_0.npz"))):
            seed = int(os.path.basename(f)[5:-6])
            z = np.load(f, allow_pickle=True)
            # ObjectPush logs the object's reward and distance under object_push_*, ObjectReach under
            # object_reach_*, the reach tasks the end effector's under reach_*
            k = next((p for p in ("env_info_reach_", "env_info_object_push_", "env_info_object_reach_")
                      if p + "reward" in z.files), "env_info_reach_")
            r = z[k + "reward"]
            # a setup in two pooled folders: kept once if it is the same episode (a deterministic rerun), an error if
            # not, since keeping either copy would decide the score silently
            if seed in src:
                if not np.array_equal(src[seed][1], r):
                    sys.exit(f"setup {seed} is in both {src[seed][0]} and {os.path.basename(d)} with different rewards: "
                             "pool only folders of one configuration, or drop one copy")
                continue
            src[seed] = os.path.basename(d), r
            calls = [c for c in log if c.get("seed") == seed]
            starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
            calls = calls[starts[-1]:] if starts else calls  # the last run, the one the episode file holds
            out[seed] = dict(score=r[-1] if final else r.mean(), dT=100 * z[k + "distance_to_goal"][-1], calls=calls,
                             dist=np.asarray(z[k + "distance_to_goal"], dtype=float), reward=np.asarray(r, dtype=float))
    return out


def closed(root, tags):
    tags = tags or sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    score = "final reward" if os.environ.get("METRIC") == "final" else "NCR"
    print(f"| Run | Seeds | Rollouts / episode | Backward passes / episode | Planning time / episode (s) "
          f"| Episode wall time (s) | J_exec, step 1 | d_T (cm) | {score} |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        runs = per_seed(root, tag)
        if not runs:
            continue
        calls = [r["calls"] for r in runs.values() if r["calls"]]
        roll = [sum(c["rollouts"] for c in ep) for ep in calls]
        back = [sum(c.get("backwards", 0) for c in ep) for ep in calls]
        secs = [sum(c["seconds"] for c in ep) for ep in calls]
        wall = [ep[-1]["t_start"] + ep[-1]["seconds"] - ep[0]["t_start"] for ep in calls
                if all("t_start" in c for c in ep)]
        J1 = [ep[0]["J_exec"] for ep in calls]
        seeds = ",".join(str(s) for s in sorted(runs))
        print(f"| `{tag}` | {seeds} | {ms(roll, '{:,.0f}') if roll else '-'} | {ms(back, '{:,.0f}') if back else '-'} | "
              f"{ms(secs, '{:.0f}') if secs else '-'} | {ms(wall, '{:.0f}') if wall else '-'} | "
              f"{ms(J1, '{:.4f}') if J1 else '-'} | {ms([r['dT'] for r in runs.values()], '{:.2f}')} | "
              f"{ms([r['score'] for r in runs.values()])} |")


PARAMS = {"22m": 22e6, "50m": 50e6, "100m": 100e6, "300m": 300e6, "1b": 1e9, "2b": 2e9, "4b": 4e9, "8b": 8e9}


def run_size(root, tag):
    """the predictor size of run folder tag (its first folder when pooled), from the last size= in its config.txt"""
    p = os.path.join(root, tag.split("+")[0], "config.txt")
    size = None
    if os.path.exists(p):
        for line in open(p):
            for word in line.split():
                if word.startswith("size="):
                    size = word[5:].lower()
    return size


def params_of(size):
    table = dict(PARAMS)
    for item in filter(None, os.environ.get("PRED_PARAMS", "").split(",")):
        k, v = item.split("=")
        table[k.strip().lower()] = float(v)
    return table.get(size)


def compute(root, tags):
    tags = tags or sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    score = "final reward" if os.environ.get("METRIC") == "final" else "NCR"
    print(f"| Run | Size | Setups | Eq. forward / episode | Compute / episode (300M-rollouts) "
          f"| Planning GPU-s / episode | d_T (cm) | {score} (mean +- s.e.) |")
    print("|---|---|---|---|---|---|---|---|")
    rows = []
    for tag in tags:
        runs = per_seed(root, tag)
        calls = [r["calls"] for r in runs.values() if r["calls"]]
        if not calls:
            continue
        size = run_size(root, tag)
        p = params_of(size)
        eq = np.array([sum(c["rollouts"] + 2 * c.get("backwards", 0) + c.get("feedback_rollouts", 0) for c in ep)
                       for ep in calls], dtype=float)
        secs = np.array([sum(c["seconds"] for c in ep) for ep in calls], dtype=float)
        sc = np.array([r["score"] for r in runs.values()], dtype=float)
        se = sc.std(ddof=1) / np.sqrt(len(sc)) if len(sc) > 1 else float("nan")
        comp = eq * p / 300e6 if p else None
        rows.append(dict(tag=tag, size=size or "", params=p or "", setups=len(runs), eq_fwd=eq.mean(),
                         compute_300m=comp.mean() if comp is not None else "", gpu_s=secs.mean(),
                         dT_cm=np.mean([r["dT"] for r in runs.values()]), score=sc.mean(), score_se=se))
        print(f"| `{tag}` | {size or '?'} | {len(runs)} | {eq.mean():,.0f} | "
              f"{f'{comp.mean():,.0f}' if comp is not None else '- (unknown size)'} | {secs.mean():.0f} | "
              f"{rows[-1]['dT_cm']:.2f} | {sc.mean():.3f} +- {se:.3f} |")
    out = os.environ.get("CSV")
    if out and rows:
        with open(out, "w") as f:
            f.write(",".join(rows[0]) + "\n")
            for r in rows:
                f.write(",".join(str(v) for v in r.values()) + "\n")
        print(f"\n{len(rows)} rows written to {out}")


def oracle(root, tags):
    if not tags:
        sys.exit("oracle: name the grid run first: summarize.py oracle <OUT/<task>> <grid tag> [tag ...]")
    ref_tag, tags = tags[0], tags[1:]
    tags = tags or sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "*"))
                          if os.path.isdir(d) and os.path.basename(d) != ref_tag)
    ref = per_seed(root, ref_tag)
    if not ref:
        sys.exit(f"oracle: no episodes in {os.path.join(root, ref_tag)}")
    score = "final reward" if os.environ.get("METRIC") == "final" else "NCR"
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    per_call = lambda runs, seeds: np.mean([c["rollouts"] for s in seeds for c in runs[s]["calls"]] or [np.nan])
    ref_sc = np.array([r["score"] for r in ref.values()])
    print(f"Oracle `{ref_tag}`: {len(ref)} setups, {score} {ref_sc.mean():.3f} +- {se(ref_sc):.3f} (s.e.), "
          f"{per_call(ref, ref):,.0f} rollouts per call\n")
    print(f"| Run | Shared setups | Run {score} | Oracle {score} | Oracle - run (mean +- s.e.) | Run > oracle "
          f"| J step 1 above oracle | Rollouts / call |")
    print("|---|---|---|---|---|---|---|---|")
    for tag in tags:
        runs = per_seed(root, tag)
        shared = sorted(set(runs) & set(ref))
        if not shared:
            continue
        a = np.array([runs[s]["score"] for s in shared])
        b = np.array([ref[s]["score"] for s in shared])
        dJ = np.array([runs[s]["calls"][0]["J_exec"] - ref[s]["calls"][0]["J_exec"] for s in shared
                       if runs[s]["calls"] and ref[s]["calls"]])
        print(f"| `{tag}` | {len(shared)} | {a.mean():.3f} | {b.mean():.3f} | {(b - a).mean():+.3f} +- {se(b - a):.3f} "
              f"| {(a > b).sum()} | {f'{dJ.mean():+.4f}' if len(dJ) else '-'} | {per_call(runs, shared):,.0f} |")


def rank(v):
    """ranks, tied values sharing their mean rank"""
    u, inv = np.unique(v, return_inverse=True)
    first = np.searchsorted(np.sort(v), u)
    count = np.bincount(inv)
    return (first + (count - 1) / 2)[inv]


def spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() and ry.std() else float("nan")


def feedback_steps(run):
    """(rho, dJ_real, dJ_pred, physical decrease in m, radius) per executed step of one setup with an aligned log;
    None if its distances and planning calls don't line up."""
    calls, d, r = run["calls"], run["dist"], run["reward"]
    if not calls or len(d) != len(calls) or "dJ_pred" not in calls[0]:
        return None
    ok = (r[0] > 0) & (r[0] < 1)
    d0 = d[0] / (1 - r[0]) if ok else None
    rows = []
    for t, c in enumerate(calls[1:], start=1):
        before = d[t - 2] if t >= 2 else d0
        if before is None or "dJ_real_prev" not in c:
            continue
        rows.append((c.get("rho"), c["dJ_real_prev"], c["dJ_pred_prev"], before - d[t - 1], c.get("tr_radius")))
    return rows


def rho_table(root, tags):
    tags = tags or sorted(os.path.basename(x) for x in glob.glob(os.path.join(root, "*")) if os.path.isdir(x))
    eta1, eps = float(os.environ.get("PLAN_TR_ETA1", 0.25)), float(os.environ.get("PROGRESS_EPS", 0.001))
    print(f"| Run | Setups (unaligned) | Steps with rho | median rho | rho < 0 | no progress, rho < {eta1} "
          f"| no progress, rho >= {eta1} | Spearman(dJ_real, progress) | Spearman(dJ_pred, progress) | mean radius (cm) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        runs = per_seed(root, tag)
        if not runs:
            continue
        steps, unaligned = [], 0
        for run in runs.values():
            rows = feedback_steps(run)
            if rows is None:
                unaligned += 1
            else:
                steps += rows
        rho = np.array([s[0] for s in steps if s[0] is not None], dtype=float)
        prog_def = np.array([s[3] for s in steps if s[0] is not None], dtype=float)
        low, high = prog_def[rho < eta1], prog_def[rho >= eta1]
        share = lambda v: f"{(v <= eps).mean():.2f} (n={len(v)})" if len(v) else "-"
        radii = [s[4] for s in steps if s[4] is not None]
        rad = f"{100 * np.mean(radii):.1f}" if radii else "-"
        print(f"| `{tag}` | {len(runs)} ({unaligned}) | {len(rho)} | {np.median(rho):.2f} | "
              f"{(rho < 0).mean():.2f} | {share(low)} | {share(high)} | "
              f"{spearman([s[1] for s in steps], [s[3] for s in steps]):.2f} | "
              f"{spearman([s[2] for s in steps], [s[3] for s in steps]):.2f} | "
              f"{rad} |" if len(rho) else
              f"| `{tag}` | {len(runs)} ({unaligned}) | 0 | - | - | - | - | - | - | - |")


if __name__ == "__main__":
    modes = dict(closed=closed, rho=rho_table, compute=compute, oracle=oracle)
    if len(sys.argv) < 3 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    modes[sys.argv[1]](sys.argv[2], sys.argv[3:])
