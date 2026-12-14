"""Pure-CPU unit & integration tests for the final benchmark suite, analysis pipeline, and H=1 wrist probe.

Run with:
    pytest tests/test_final_suite_and_analysis.py -v
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import analyze_final_results as afr  # noqa: E402
from scripts import probe_h1_wrist as ph1  # noqa: E402
from scripts import run_final_suite as rfs  # noqa: E402


# ── Helpers for Synthetic Run Creation ──────────────────────────────────────────────────────────────────


def _write_synthetic_episode(
    run_dir: Path,
    *,
    task: str,
    size: str,
    scene: int,
    seed: int,
    rewards: list[float],
    dists_m: list[float],
    d0_m: float,
    rollouts_per_step: int,
    backwards_per_step: int,
    plan_s_per_step: float,
    env_gap_s: float,
    seq_calls_per_step: int,
    obj: str | None = None,
    hit_boundary_frac: float = 0.25,
    alphas: list[float] | None = None,
    subdir_layout: bool = False,
    t0_base: float = 1_700_000_000.0,
    also_include_objreach_keys: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    if subdir_layout:
        ep_dir = run_dir / f"s{scene}_{seed}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        npz_path = ep_dir / "ep_0.npz"
        log_path = ep_dir / "plan_log.jsonl"
    else:
        npz_path = run_dir / f"ep_ts{seed}_0.npz"
        log_path = run_dir / "plan_log.jsonl"

    prefix = {
        "reach": "env_info_reach_",
        "obstacle": "env_info_reach_",
        "objreach": "env_info_object_reach_",
        "push": "env_info_object_push_",
    }[task]

    arrays: dict[str, np.ndarray] = {
        "env_rewards": np.asarray(rewards, dtype=np.float64),
        prefix + "reward": np.asarray(rewards, dtype=np.float64),
        prefix + "distance_to_goal": np.asarray(dists_m, dtype=np.float64),
        prefix + "d0": np.asarray([d0_m] * len(rewards), dtype=np.float64),
    }
    if also_include_objreach_keys:
        # Mirrors real RoboCasa ObjectPush .npz files which also contain object_reach_* arrays
        arrays["env_info_object_reach_reward"] = np.asarray([0.0] * len(rewards), dtype=np.float64)
        arrays["env_info_object_reach_distance_to_goal"] = np.asarray([0.99] * len(rewards), dtype=np.float64)
        arrays["env_info_object_reach_d0"] = np.asarray([0.99] * len(rewards), dtype=np.float64)

    np.savez(npz_path, **arrays)

    # Append plan_log.jsonl records with raw t_start / t_end timestamps and inter-step env gaps
    with open(log_path, "a", encoding="utf-8") as fh:
        cur_t = t0_base
        for step_idx in range(len(rewards)):
            rec = {
                "planner": "gn_fd",
                "seed": seed,
                "global_step": step_idx,
                "t_start": round(cur_t, 6),
                "t_end": round(cur_t + plan_s_per_step, 6),
                "seconds": plan_s_per_step,
                "rollouts": rollouts_per_step,
                "backwards": backwards_per_step,
                "seq_calls": seq_calls_per_step,
                "gpu_mem_peak_gb": 6.25,
                "J_exec": 0.25 - 0.02 * step_idx,
                "hit_boundary_frac": hit_boundary_frac,
                "alphas": list(alphas) if alphas is not None else [4.0, 2.0],
            }
            fh.write(json.dumps(rec) + "\n")
            cur_t += plan_s_per_step + env_gap_s

    env_flags = f"--object_reach_object_name {obj}" if obj else "--reach_task"
    with open(run_dir / "config.txt", "a", encoding="utf-8") as fh:
        fh.write(f"seeds={seed} task={task} paper=1 steps={len(rewards)} scene={scene} env_flags={env_flags}\n")
        fh.write(f"embodiment=2 size={size} step=300k rollout=1 cem=4/4 samples=32 x 1 cutoff=8 maxnorm=0.3\n")
        fh.write("PLAN_COMPILE=1\nPLAN_PRECISION=bf16\nVIEW_W=0.5,0.5\n")


# ── 1. Stratified Setup Selection Tests (Real setups/*.txt) ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("task", "expected_kitchens", "expected_objects"),
    [
        ("reach", set(range(10)), set()),
        ("objreach", set(range(9)), {"banana", "can", "mug"}),
        ("obstacle", set(range(10)), set()),
        ("push", set(range(10)), set()),
    ],
)
def test_stratified_setup_selection_covers_all_kitchens_and_objects(
    task: str, expected_kitchens: set[int], expected_objects: set[str]
) -> None:
    selected = rfs.select_setups(task, n_setups=20, selection="stratified")
    assert len(selected) == 20
    assert len({(s["scene"], s["seed"]) for s in selected}) == 20
    assert {s["scene"] for s in selected} == expected_kitchens
    if expected_objects:
        assert {s["object"] for s in selected} == expected_objects
    # Determinism check
    assert selected == rfs.select_setups(task, n_setups=20, selection="stratified")


def test_prefix_vs_stratified_difference_on_reach() -> None:
    prefix = rfs.select_setups("reach", n_setups=20, selection="prefix")
    strat = rfs.select_setups("reach", n_setups=20, selection="stratified")
    assert len(prefix) == 20 and len(strat) == 20
    # Real setups/reach.txt is sorted by scene (8 per kitchen), so prefix(20) covers only scenes 0,1,2
    assert {s["scene"] for s in prefix} == {0, 1, 2}
    assert {s["scene"] for s in strat} == set(range(10))


# ── 2. run_final_suite.py Auto-Batching, Sharding, Uniform Compile & Resumable Skip ─────────────────────


def test_run_final_suite_dry_run_auto_batching_and_uniform_compile(tmp_path: Path, capsys) -> None:
    # Test Wave-0 profile_predictor_batches.py optimal_batches.json schema AND flat schema
    profile_wave0 = {
        "metadata": {"gpu": "A100-80GB"},
        "sizes": {
            "22m": {
                "modes": {
                    "compiled": {"optimal_batch_h1": 256, "optimal_batch_step": 256, "max_non_oom_batch": 256},
                    "eager": {"optimal_batch_h1": 128, "optimal_batch_step": 128, "max_non_oom_batch": 128},
                }
            },
            "300m": {
                "modes": {
                    "compiled": {"optimal_batch_h1": 64, "optimal_batch_step": 64, "max_non_oom_batch": 128},
                }
            },
        },
    }
    prof_path = tmp_path / "optimal_batches.json"
    prof_path.write_text(json.dumps(profile_wave0), encoding="utf-8")
    out_dir = tmp_path / "suite_out"

    args = rfs.parse_args(
        [
            "--wave",
            "custom",
            "--tasks",
            "reach",
            "--sizes",
            "22m,300m",
            "--planners",
            "cem_heavy,cem_official,cem128,gn_smooth,gn_smooth_patch",
            "--n-setups",
            "20",
            "--batch-profile",
            str(prof_path),
            "--compiled",
            "1",
            "--precision",
            "bf16",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    invocations, manifest = rfs.build_execution_plan(args)

    # Verify exact auto-batching per (size, planner)
    by_sp = {(inv["size"], inv["planner_name"]): inv["env"] for inv in invocations}
    assert by_sp[("22m", "cem_heavy")]["SAMPLES"] == "256"
    assert by_sp[("22m", "cem_heavy")]["NUM_BATCHES"] == "1"
    assert by_sp[("22m", "cem_official")]["SAMPLES"] == "256"
    assert by_sp[("22m", "cem_official")]["NUM_BATCHES"] == "4"
    assert by_sp[("22m", "cem128")]["SAMPLES"] == "32"
    assert by_sp[("22m", "cem128")]["NUM_BATCHES"] == "1"
    assert by_sp[("300m", "cem_heavy")]["SAMPLES"] == "64"
    assert by_sp[("300m", "cem_heavy")]["NUM_BATCHES"] == "4"
    assert by_sp[("300m", "cem_official")]["SAMPLES"] == "64"
    assert by_sp[("300m", "cem_official")]["NUM_BATCHES"] == "16"
    assert by_sp[("300m", "gn_smooth")]["PLAN_CHUNK"] == "64"
    assert by_sp[("300m", "gn_smooth_patch")]["PLAN_CHUNK"] == "64"
    assert by_sp[("300m", "gn_smooth_patch")]["PLAN_PATCH_POW"] == "4"

    # Uniform compilation & precision on EVERY planner
    for inv in invocations:
        assert inv["env"]["PLAN_COMPILE"] == "1"
        assert inv["env"]["PLAN_PRECISION"] == "bf16"
        assert inv["env"]["PLAN_FP32"] == "0"
        assert inv["env"]["SAMPLES"] != "16" if inv["env"].get("SAMPLES") else True

    # Verify CLI --dry-run exits 0 and writes selected_setups.json
    rc = rfs.main(
        [
            "--wave",
            "custom",
            "--tasks",
            "reach",
            "--sizes",
            "22m",
            "--planners",
            "cem_heavy,cem_official",
            "--n-setups",
            "20",
            "--batch-profile",
            str(prof_path),
            "--compiled",
            "1",
            "--precision",
            "bf16",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "SAMPLES=256 NUM_BATCHES=1" in stdout
    assert "SAMPLES=256 NUM_BATCHES=4" in stdout
    assert "PLAN_COMPILE=1 PLAN_PRECISION=bf16" in stdout

    sel_json = json.loads((out_dir / "selected_setups.json").read_text(encoding="utf-8"))
    assert sel_json["tasks"]["reach"]["kitchens_covered"] == list(range(10))
    assert sel_json["tasks"]["reach"]["n_selected"] == 20

    # Also verify fp32 maps to PLAN_FP32=1 + PLAN_PRECISION=auto (compatible with run_client.py)
    args_fp32 = rfs.parse_args(
        ["--wave", "custom", "--tasks", "reach", "--sizes", "300m", "--planners", "ray_gn_r010", "--precision", "fp32", "--dry-run"]
    )
    invs_fp32, _ = rfs.build_execution_plan(args_fp32)
    assert invs_fp32[0]["env"]["PLAN_FP32"] == "1"
    assert invs_fp32[0]["env"]["PLAN_PRECISION"] == "auto"


def test_run_final_suite_two_gpu_sharding_and_resumable_skip(tmp_path: Path) -> None:
    out_dir = tmp_path / "sharded_out"
    base = [
        "--wave",
        "custom",
        "--tasks",
        "reach",
        "--sizes",
        "300m",
        "--planners",
        "cem128,gn_plain,ray_gn_r010,gn_smooth",
        "--n-setups",
        "10",
        "--out-dir",
        str(out_dir),
        "--dry-run",
    ]
    inv0, _ = rfs.build_execution_plan(rfs.parse_args(base + ["--shard", "0/2", "--gpu", "0", "--port-base", "7400"]))
    inv1, _ = rfs.build_execution_plan(rfs.parse_args(base + ["--shard", "1/2", "--gpu", "1", "--port-base", "7600"]))

    tags0 = {i["tag"] for i in inv0}
    tags1 = {i["tag"] for i in inv1}
    assert tags0.isdisjoint(tags1)
    assert tags0 | tags1 == {"300m_cem128", "300m_gn_plain", "300m_ray_gn_r010", "300m_gn_smooth"}

    ports0 = {i["port"] for i in inv0}
    ports1 = {i["port"] for i in inv1}
    assert ports0.isdisjoint(ports1)
    assert all(7400 <= p < 7550 for p in ports0)
    assert all(7600 <= p < 7750 for p in ports1)

    # Create one completed setup (scene=0, seed=0) and one incomplete setup (scene=1, seed=2, only 3 steps)
    run_dir = out_dir / "reach_paper" / "300m_ray_gn_r010"
    _write_synthetic_episode(
        run_dir,
        task="reach",
        size="300m",
        scene=0,
        seed=0,
        rewards=[0.5, 0.7, 0.85, 0.92, 0.96],
        dists_m=[0.15, 0.09, 0.045, 0.024, 0.012],
        d0_m=0.30,
        rollouts_per_step=50,
        backwards_per_step=0,
        plan_s_per_step=2.0,
        env_gap_s=1.0,
        seq_calls_per_step=8,
    )
    _write_synthetic_episode(
        run_dir,
        task="reach",
        size="300m",
        scene=1,
        seed=2,
        rewards=[0.5, 0.7, 0.85],  # incomplete: only 3 of 5 steps!
        dists_m=[0.15, 0.09, 0.045],
        d0_m=0.30,
        rollouts_per_step=50,
        backwards_per_step=0,
        plan_s_per_step=2.0,
        env_gap_s=1.0,
        seq_calls_per_step=8,
    )

    invs_resume, _ = rfs.build_execution_plan(
        rfs.parse_args(
            [
                "--wave",
                "custom",
                "--tasks",
                "reach",
                "--sizes",
                "300m",
                "--planners",
                "ray_gn_r010",
                "--n-setups",
                "10",
                "--out-dir",
                str(out_dir),
                "--dry-run",
            ]
        )
    )
    by_scene = {inv["scene"]: inv for inv in invs_resume}
    assert by_scene[0]["skipped_seeds"] == [0]
    assert by_scene[0]["pending_seeds"] == []
    assert by_scene[1]["skipped_seeds"] == []
    assert by_scene[1]["pending_seeds"] == [2]


# ── 3. analyze_final_results.py Statistics, Pairing, Timestamps & Artifacts ─────────────────────────────


def test_wilcoxon_exact_and_holm_bonferroni_math() -> None:
    # Exact analytical Wilcoxon: n=6 strictly positive -> W=0, two-sided p = 2 / 2^6 = 0.03125
    res6 = afr.wilcoxon_signed_rank([2, 4, 6, 8, 10, 12], [1, 2, 3, 4, 5, 6], use_scipy=False)
    assert res6["statistic"] == 0.0
    assert math.isclose(res6["p_value"], 2.0 / 64.0, abs_tol=1e-12)
    assert res6["method"] == "exact_dp"

    # Exact analytical Wilcoxon: n=10 strictly positive -> W=0, two-sided p = 2 / 2^10 = 0.001953125
    res10 = afr.wilcoxon_signed_rank(list(range(1, 11)), [0] * 10, use_scipy=False)
    assert res10["statistic"] == 0.0
    assert math.isclose(res10["p_value"], 2.0 / 1024.0, abs_tol=1e-12)

    # Exact DP with tied magnitudes: all 6 positive -> still only 2 extreme sign assignments out of 64
    res_ties = afr.wilcoxon_signed_rank([1, 1, 2, 2, 3, 3], [0] * 6, use_scipy=False)
    assert res_ties["statistic"] == 0.0
    assert math.isclose(res_ties["p_value"], 2.0 / 64.0, abs_tol=1e-12)

    # All-zero differences -> p = 1.0
    res_zero = afr.wilcoxon_signed_rank([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], use_scipy=False)
    assert res_zero["p_value"] == 1.0
    assert res_zero["n_nonzero"] == 0

    # Holm-Bonferroni step-down with monotonicity clamping and NaN preservation:
    # raw = [0.01, 0.04, 0.03, 0.20, nan] -> m=4
    # sorted: 0.01*4=0.04, 0.03*3=0.09, max(0.09, 0.04*2=0.08)=0.09, max(0.09, 0.20*1=0.20)=0.20
    adj = afr.holm_bonferroni([0.01, 0.04, 0.03, 0.20, float("nan")])
    assert math.isclose(adj[0], 0.04, abs_tol=1e-12)
    assert math.isclose(adj[1], 0.09, abs_tol=1e-12)
    assert math.isclose(adj[2], 0.09, abs_tol=1e-12)
    assert math.isclose(adj[3], 0.20, abs_tol=1e-12)
    assert math.isnan(adj[4])


def test_analyze_final_results_pairing_in_loop_time_and_outputs(tmp_path: Path, capsys) -> None:
    root = tmp_path / "runs"
    reach_dir = root / "reach_paper"
    dir_a = reach_dir / "300m_ray_gn_r010"
    dir_b = reach_dir / "300m_lbfgs32_r010"

    # 6 common setups (scenes 0..5, seeds 0,2,4,6,8,10) where A beats B on every setup,
    # PLUS mismatched setup seed=12 only in A and seed=14 only in B!
    common_pairs = [(0, 0), (1, 2), (2, 4), (3, 6), (4, 8), (5, 10)]
    for idx, (sc, sd) in enumerate(common_pairs):
        # A: 5 steps, plan_s = 2.0/step (total 10.0s), env_gap = 3.0s between steps (4 gaps = 12.0s)
        # => exact raw timestamp In-Loop (s) = 10.0 + 12.0 = 22.0s!
        _write_synthetic_episode(
            dir_a,
            task="reach",
            size="300m",
            scene=sc,
            seed=sd,
            rewards=[0.6, 0.75, 0.85, 0.92, 0.95 + 0.005 * idx],
            dists_m=[0.12, 0.075, 0.045, 0.024, 0.015 - 0.001 * idx],
            d0_m=0.30,
            rollouts_per_step=50,
            backwards_per_step=0,
            plan_s_per_step=2.0,
            env_gap_s=3.0,
            seq_calls_per_step=8,
            hit_boundary_frac=0.4,
            alphas=[4.0, 8.0],
        )
        # B: uses per-setup subdir layout s<scene>_<seed>/ep_0.npz AND has backwards=10/step
        # => eq_fwd = (40 + 2*10)*5 = 300; plan_s = 5*4.0 = 20.0s; in_loop_s = 20.0 + 4*2.5 = 30.0s
        _write_synthetic_episode(
            dir_b,
            task="reach",
            size="300m",
            scene=sc,
            seed=sd,
            rewards=[0.4, 0.5, 0.6, 0.7, 0.75 + 0.002 * idx],
            dists_m=[0.18, 0.15, 0.12, 0.09, 0.075],
            d0_m=0.30,
            rollouts_per_step=40,
            backwards_per_step=10,
            plan_s_per_step=4.0,
            env_gap_s=2.5,
            seq_calls_per_step=12,
            subdir_layout=True,
            hit_boundary_frac=0.2,
            alphas=[1.0],
        )

    # Extra mismatched seeds
    _write_synthetic_episode(
        dir_a, task="reach", size="300m", scene=6, seed=12,
        rewards=[0.1] * 5, dists_m=[0.27] * 5, d0_m=0.30,
        rollouts_per_step=50, backwards_per_step=0, plan_s_per_step=2.0, env_gap_s=3.0, seq_calls_per_step=8,
    )
    _write_synthetic_episode(
        dir_b, task="reach", size="300m", scene=7, seed=14,
        rewards=[0.99] * 5, dists_m=[0.003] * 5, d0_m=0.30,
        rollouts_per_step=40, backwards_per_step=10, plan_s_per_step=4.0, env_gap_s=2.5, seq_calls_per_step=12,
        subdir_layout=True,
    )

    # Also test ObjectPush .npz priority when BOTH object_push_* and object_reach_* keys coexist
    push_dir = root / "push_paper" / "300m_cem128"
    _write_synthetic_episode(
        push_dir, task="push", size="300m", scene=0, seed=300,
        rewards=[0.1] * 17 + [0.42], dists_m=[0.20] * 17 + [0.116], d0_m=0.20,
        rollouts_per_step=128, backwards_per_step=0, plan_s_per_step=1.0, env_gap_s=0.5, seq_calls_per_step=4,
        also_include_objreach_keys=True,
    )

    out_dir = tmp_path / "analysis_out"
    rc = afr.main(["--root", str(root), "--out-dir", str(out_dir), "--n-boot", "500"])
    assert rc == 0

    captured = capsys.readouterr()
    assert "PAIRING_WARNING" in captured.err

    # Verify all 5 files emitted
    for fname in ("summary_tables.md", "summary_metrics.csv", "pairwise_stats.json", "tables_generated.tex", "claim_receipts.json"):
        p = out_dir / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty output file: {fname}"

    # Verify exact In-Loop (s), eq_fwd, seq_calls, and push key priority from summary_metrics.csv
    with open(out_dir / "summary_metrics.csv", "r", encoding="utf-8") as fh:
        rows = {(r["task"], r["tag"]): r for r in csv.DictReader(fh)}

    ra = rows[("reach", "300m_ray_gn_r010")]
    rb = rows[("reach", "300m_lbfgs32_r010")]
    rp = rows[("push", "300m_cem128")]
    assert math.isclose(float(ra["plan_s_mean"]), 10.0, abs_tol=1e-6)
    assert math.isclose(float(ra["in_loop_s_mean"]), 22.0, abs_tol=1e-6)
    assert math.isclose(float(ra["eq_fwd_mean"]), 250.0, abs_tol=1e-6)
    assert math.isclose(float(ra["seq_calls_mean"]), 40.0, abs_tol=1e-6)
    assert math.isclose(float(rb["plan_s_mean"]), 20.0, abs_tol=1e-6)
    assert math.isclose(float(rb["in_loop_s_mean"]), 30.0, abs_tol=1e-6)
    assert math.isclose(float(rb["eq_fwd_mean"]), 300.0, abs_tol=1e-6)  # (40 + 2*10)*5
    assert math.isclose(float(rp["final_reward_mean"]), 0.42, abs_tol=1e-6)  # read object_push_*, NOT object_reach_*

    # Verify pairwise stats restricted strictly to the 6 common seeds, with exact p = 2/64 = 0.03125
    pw = json.loads((out_dir / "pairwise_stats.json").read_text(encoding="utf-8"))
    assert len(pw["pairing_warnings"]) >= 1
    fin_cmp = next(c for c in pw["comparisons"] if c["task"] == "reach" and c["metric"] == "final_reward")
    assert fin_cmp["n_common"] == 6
    assert fin_cmp["pairing_warning"] is not None
    assert math.isclose(fin_cmp["p_raw"], 0.03125, abs_tol=1e-9)
    assert math.isclose(fin_cmp["p_holm"], 0.03125, abs_tol=1e-9)

    # Verify LaTeX booktabs & claim receipts provenance
    tex = (out_dir / "tables_generated.tex").read_text(encoding="utf-8")
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    assert "300m\\_ray\\_gn\\_r010" in tex

    receipts = json.loads((out_dir / "claim_receipts.json").read_text(encoding="utf-8"))
    assert len(receipts["summary_receipts"]) == 3
    assert len(receipts["pairwise_receipts"]) >= 3
    assert all(r["source_dirs"] and r["setup_keys"] for r in receipts["summary_receipts"])


# ── 4. probe_h1_wrist.py Orthonormal Frame, Summary Metrics & Offline --plot-only ───────────────────────


@pytest.mark.parametrize(
    "delta_p",
    [
        [0.0, 0.0, 0.25],
        [-0.30, 0.0, 0.0],
        [0.0, 0.28, 0.0],
        [0.18, -0.22, 0.09],
        [-0.12, -0.19, -0.15],
    ],
)
def test_probe_h1_wrist_orthonormal_frame_and_action_radii(delta_p: list[float]) -> None:
    radii = [0.02, 0.05, 0.10, 0.20, 0.30]
    actions, specs, frame = ph1.build_probe_actions(delta_p, radii=radii)

    Q = np.column_stack([frame["d_goal"], frame["d_orth1"], frame["d_orth2"]])
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(Q)), 1.0, abs_tol=1e-12)

    # d_goal aligned with delta_p
    expected_dir = np.asarray(delta_p, dtype=np.float64) / np.linalg.norm(delta_p)
    np.testing.assert_allclose(frame["d_goal"], expected_dir, atol=1e-12)

    # 1 zero + 6 directions per radius
    assert actions.shape == (1 + 6 * len(radii), 3)
    np.testing.assert_allclose(actions[0], np.zeros(3), atol=1e-12)

    for sp in specs[1:]:
        u = actions[sp["index"]].astype(np.float64)
        r = sp["radius_m"]
        assert math.isclose(float(np.linalg.norm(u)), r, rel_tol=1e-5, abs_tol=1e-6)
        if sp["kind"] == "toward":
            assert math.isclose(float(np.dot(u, frame["d_goal"])), r, rel_tol=1e-5, abs_tol=1e-6)
        elif sp["kind"] == "away":
            assert math.isclose(float(np.dot(u, frame["d_goal"])), -r, rel_tol=1e-5, abs_tol=1e-6)
        else:
            assert abs(float(np.dot(u, frame["d_goal"]))) < 1e-6


def test_probe_h1_wrist_summary_and_plot_only_offline(tmp_path: Path) -> None:
    radii = [0.02, 0.05, 0.10, 0.20]

    def _make_synthetic_probe(task: str, size: str) -> dict:
        setups = []
        # 4 synthetic setups where View 1 contracts on 3/4 away moves (75%), View 0 on 0/4 (0%)
        away_v1_vals = [-0.012, -0.008, -0.004, +0.002]
        away_v0_vals = [+0.010, +0.014, +0.012, +0.016]
        for i in range(4):
            pred = {}
            real = {}
            for r in radii:
                rk = f"{r:.4f}"
                scale = min(r, 0.10) / 0.10
                v0_t = -0.020 * scale
                v0_a = away_v0_vals[i] * scale
                v1_t = -0.015 * scale
                v1_a = away_v1_vals[i] * scale
                dual_t = 0.5 * (v0_t + v1_t)
                dual_a = 0.5 * (v0_a + v1_a)
                pred[rk] = {
                    "radius_m": r,
                    "real_goal": {
                        "dual": {"toward": dual_t, "away": dual_a, "orth_0": 0.0, "orth_1": 0.0, "orth_2": 0.0, "orth_3": 0.0},
                        "view0": {"toward": v0_t, "away": v0_a, "orth_0": 0.002, "orth_1": 0.002, "orth_2": 0.002, "orth_3": 0.002},
                        "view1": {"toward": v1_t, "away": v1_a, "orth_0": -0.003, "orth_1": -0.003, "orth_2": -0.003, "orth_3": -0.003},
                    },
                    "foreign_goal": {
                        "dual": {k: -0.002 * scale for k in ph1.ALL_PROBE_DIRECTIONS},
                        "view0": {k: +0.004 * scale for k in ph1.ALL_PROBE_DIRECTIONS},
                        "view1": {k: -0.008 * scale for k in ph1.ALL_PROBE_DIRECTIONS},
                    },
                }
                real[rk] = {
                    "radius_m": r,
                    "real_goal": {
                        "dual": {"toward": dual_t * 1.1, "away": +0.010 * scale, "orth_0": 0.001},
                        "view0": {"toward": v0_t * 1.1, "away": +0.012 * scale, "orth_0": 0.002},
                        "view1": {"toward": v1_t * 1.1, "away": +0.008 * scale, "orth_0": 0.000},
                    },
                    "foreign_goal": {
                        "dual": {"away": +0.003 * scale},
                        "view0": {"away": +0.005 * scale},
                        "view1": {"away": +0.001 * scale},
                    },
                    "physical": {
                        "toward": {"delta_d_phys_m": -r, "object_fell": False},
                        "away": {"delta_d_phys_m": +r, "object_fell": False},
                        "orth_0": {"delta_d_phys_m": 0.01 * r, "object_fell": False},
                    },
                }
            setups.append({"scene": i, "seed": i * 10, "object": "banana" if task == "objreach" else None, "predicted": pred, "realized": real})
        return {"task": task, "size": size, "radii_m": radii, "setups": setups}

    j1 = tmp_path / "h1_wrist_probe_reach_300m.json"
    j2 = tmp_path / "h1_wrist_probe_objreach_1b.json"
    d1 = _make_synthetic_probe("reach", "300m")
    d2 = _make_synthetic_probe("objreach", "1b")
    j1.write_text(json.dumps(d1), encoding="utf-8")
    j2.write_text(json.dumps(d2), encoding="utf-8")

    # Verify exact analytical summary metrics on d1
    rows = ph1.summarize_h1_wrist_results(d1)
    by_vr = {(r["view"], r["radius_m"]): r for r in rows}
    r10_v1 = by_vr[("view1", 0.10)]
    r10_v0 = by_vr[("view0", 0.10)]
    assert r10_v1["anti_goal_contraction_count"] == 3
    assert math.isclose(r10_v1["anti_goal_contraction_rate"], 0.75, abs_tol=1e-12)
    assert math.isclose(r10_v0["anti_goal_contraction_rate"], 0.0, abs_tol=1e-12)
    assert math.isclose(r10_v0["mean_dJ_pred_away"], 0.013, abs_tol=1e-12)
    assert math.isclose(r10_v0["discriminability_mean"], 0.033, abs_tol=1e-12)
    assert math.isclose(r10_v0["frac_toward_beats_away"], 1.0, abs_tol=1e-12)
    assert math.isclose(r10_v1["foreign_contraction_rate"], 1.0, abs_tol=1e-12)
    assert math.isclose(r10_v0["foreign_contraction_rate"], 0.0, abs_tol=1e-12)

    # End-to-end --plot-only execution
    plot_out = tmp_path / "plot_out"
    loaded = ph1.main(["--plot-only", str(j1), str(j2), "--out-dir", str(plot_out)])
    assert len(loaded) == 2
    for fname in ("h1_wrist_probe.png", "h1_wrist_probe.pdf", "h1_wrist_probe_summary.csv"):
        p = plot_out / fname
        assert p.is_file() and p.stat().st_size > 0
