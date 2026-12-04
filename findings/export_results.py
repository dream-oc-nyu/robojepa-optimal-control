#!/usr/bin/env python3
"""Export verified closed-loop run tables and paired Wilcoxon statistics from local .npz + plan_log.jsonl files.

Usage (from repo root):
    python findings/export_results.py --runs-dir experiments/runs --out-dir findings
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def exact_wilcoxon(diffs: np.ndarray) -> Tuple[float, float]:
    """Exact two-sided Wilcoxon signed-rank test (no scipy dependency required)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    order = np.argsort(np.abs(d))
    abs_d = np.abs(d)[order]
    ranks = np.arange(1, n + 1, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[j + 1] - abs_d[i]) < 1e-12:
            j += 1
        if j > i:
            ranks[i : j + 1] = ranks[i : j + 1].mean()
        i = j + 1
    orig_ranks = np.empty(n)
    orig_ranks[order] = ranks
    w = min(float(orig_ranks[d > 0].sum()), float(orig_ranks[d < 0].sum()))
    r2 = np.rint(2 * orig_ranks).astype(int)
    max_s = int(r2.sum())
    dp = np.zeros(max_s + 1, dtype=np.int64)
    dp[0] = 1
    for rk in r2:
        dp[rk:] += dp[:-rk]
    w2 = int(round(2 * w))
    p = min(1.0, 2.0 * float(dp[: w2 + 1].sum()) / (2**n))
    return w, p


def load_run(folder: Path) -> Dict:
    log_path = folder / "plan_log.jsonl"
    logs = [json.loads(line) for line in open(log_path) if line.strip()] if log_path.exists() else []
    by_seed: Dict[int, List[dict]] = {}
    for row in logs:
        if row.get("seed") is not None:
            by_seed.setdefault(int(row["seed"]), []).append(row)

    episodes: Dict[int, dict] = {}
    for f in sorted(glob.glob(str(folder / "ep_ts*_0.npz"))):
        seed = int(Path(f).name[5:-6])
        z = np.load(f, allow_pickle=True)
        k = next(
            (p for p in ("env_info_reach_", "env_info_object_push_", "env_info_object_reach_") if p + "reward" in z.files),
            "env_info_reach_",
        )
        r = z[k + "reward"].astype(float)
        d_cm = 100.0 * z[k + "distance_to_goal"].astype(float)
        fell = bool(np.any(z[k + "object_fell"])) if (k + "object_fell") in z.files else False
        calls = by_seed.get(seed, [])
        starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
        calls = calls[starts[-1] :] if starts else calls
        rolls = int(sum(c.get("rollouts", 0) for c in calls))
        bwd = int(sum(c.get("backwards", 0) for c in calls))
        plan_s = float(sum(c.get("seconds", 0.0) for c in calls))
        inloop_s = (
            float(calls[-1]["t_start"] + calls[-1]["seconds"] - calls[0]["t_start"])
            if calls and all("t_start" in c for c in calls)
            else plan_s
        )
        episodes[seed] = dict(
            seed=seed,
            final_r=round(float(r[-1]), 6),
            ncr=round(float(r.mean()), 6),
            dT_cm=round(float(d_cm[-1]), 4),
            dmin_cm=round(float(d_cm.min()), 4),
            rollouts=rolls,
            backwards=bwd,
            eq_fwd=rolls + 2 * bwd,
            plan_s=round(plan_s, 3),
            inloop_s=round(inloop_s, 3),
            object_fell=fell,
        )

    seeds = sorted(episodes)
    if not seeds:
        return {}
    finals = np.array([episodes[s]["final_r"] for s in seeds])
    ncrs = np.array([episodes[s]["ncr"] for s in seeds])
    dTs = np.array([episodes[s]["dT_cm"] for s in seeds])
    rolls = np.array([episodes[s]["rollouts"] for s in seeds])
    bwds = np.array([episodes[s]["backwards"] for s in seeds])
    eqs = np.array([episodes[s]["eq_fwd"] for s in seeds])
    plans = np.array([episodes[s]["plan_s"] for s in seeds])
    inloops = np.array([episodes[s]["inloop_s"] for s in seeds])
    return dict(
        task=folder.parent.name,
        tag=folder.name,
        n=len(seeds),
        seeds=seeds,
        final_mean=round(float(finals.mean()), 4),
        final_sd=round(float(finals.std()), 4),
        final_median=round(float(np.median(finals)), 4),
        ncr_mean=round(float(ncrs.mean()), 4),
        ncr_sd=round(float(ncrs.std()), 4),
        ncr_median=round(float(np.median(ncrs)), 4),
        dT_cm_mean=round(float(dTs.mean()), 2),
        dT_cm_sd=round(float(dTs.std()), 2),
        dT_cm_median=round(float(np.median(dTs)), 2),
        rollouts_mean=round(float(rolls.mean()), 1),
        backwards_mean=round(float(bwds.mean()), 1),
        eq_fwd_mean=round(float(eqs.mean()), 1),
        plan_s_mean=round(float(plans.mean()), 1),
        inloop_s_mean=round(float(inloops.mean()), 1),
        dropped_count=int(sum(1 for s in seeds if episodes[s]["object_fell"])),
        episodes=episodes,
    )


def paired_test(run_a: dict, run_b: dict, label: str) -> dict:
    ea, eb = run_a["episodes"], run_b["episodes"]
    seeds = sorted(set(ea) & set(eb))
    out = dict(label=label, a=f"{run_a['task']}/{run_a['tag']}", b=f"{run_b['task']}/{run_b['tag']}", n=len(seeds))
    for key, higher_better in [("final_r", True), ("ncr", True), ("dT_cm", False)]:
        xa = np.array([ea[s][key] for s in seeds])
        xb = np.array([eb[s][key] for s in seeds])
        diff = xa - xb
        w, p = exact_wilcoxon(diff)
        wins = int(np.sum(diff > 0)) if higher_better else int(np.sum(diff < 0))
        out[key] = dict(
            mean_a=round(float(xa.mean()), 4),
            mean_b=round(float(xb.mean()), 4),
            delta=round(float(diff.mean()), 4),
            wins=f"{wins}/{len(seeds)}",
            W=round(w, 1),
            p_value=float(f"{p:.4g}"),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="experiments/runs")
    ap.add_argument("--out-dir", default="findings")
    args = ap.parse_args()

    runs_root = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: List[dict] = []
    index: Dict[str, dict] = {}
    for task_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            rec = load_run(run_dir)
            if rec:
                runs.append(rec)
                index[f"{rec['task']}/{rec['tag']}"] = rec

    pairs = [
        ("ObjectReach rho=0.1: 1B vs 300M", "objreach_paper/1b_t1_gn_r010", "objreach_paper/300m_t1_gn_r010"),
        ("ObjectReach rho=0.3: 1B vs 300M", "objreach_paper/1b_t1_gn_r030", "objreach_paper/300m_t1_gn_r030"),
        ("1B ObjectReach: rho=0.1 vs rho=0.3", "objreach_paper/1b_t1_gn_r010", "objreach_paper/1b_t1_gn_r030"),
        ("300M ObjectReach: rho=0.1 vs rho=0.3", "objreach_paper/300m_t1_gn_r010", "objreach_paper/300m_t1_gn_r030"),
        ("Reach rho=0.1: 1B vs 300M", "reach_paper/1b_t1_gn_r010", "reach_paper/300m_t1_gn_r010"),
        ("Reach rho=0.3: 1B vs 300M", "reach_paper/1b_t1_gn_r030", "reach_paper/300m_t1_gn_r030"),
        ("1B Reach: rho=0.1 vs rho=0.3", "reach_paper/1b_t1_gn_r010", "reach_paper/1b_t1_gn_r030"),
        ("300M Reach: rho=0.1 vs rho=0.3", "reach_paper/300m_t1_gn_r010", "reach_paper/300m_t1_gn_r030"),
    ]
    wilcoxon_results = [
        paired_test(index[a], index[b], lbl) for lbl, a, b in pairs if a in index and b in index
    ]

    # Write flat CSV (without per-episode dicts)
    csv_fields = [
        "task", "tag", "n", "final_mean", "final_sd", "final_median",
        "ncr_mean", "ncr_sd", "ncr_median", "dT_cm_mean", "dT_cm_sd", "dT_cm_median",
        "rollouts_mean", "backwards_mean", "eq_fwd_mean", "plan_s_mean", "inloop_s_mean", "dropped_count",
    ]
    with open(out_dir / "results_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in runs:
            w.writerow({k: r[k] for k in csv_fields})

    # Write complete verifiable JSON
    compact_runs = [{k: v for k, v in r.items() if k != "episodes"} | {"per_seed": r["episodes"]} for r in runs]
    with open(out_dir / "results_summary.json", "w") as f:
        json.dump(dict(total_runs=len(runs), runs=compact_runs, paired_wilcoxon=wilcoxon_results), f, indent=2)

    print(f"Exported {len(runs)} runs + {len(wilcoxon_results)} paired Wilcoxon tests to {out_dir}")


if __name__ == "__main__":
    main()
