"""Pure-CPU unit & integration tests for scripts/analyze_effai_telemetry.py.

Covers:
  1. `parse_nvidia_smi_csv`: exact nvidia-smi --format=csv unit stripping, irregular sampling gaps,
     truncated trailing rows, [N/A] fields, active vs idle filtering (util >= 5% OR power >= idle_thresh),
     multi-GPU index=0,1 filtering & aggregation, and exact hand-verified trapezoidal Joules integration.
  2. Exact timestamp-window energy integration against synthetic `plan_log.jsonl` episode call & in-loop
     windows (analytical linear power ramp, sub-second boundaries, rerun deduplication, and fallback to
     `active_mean_power_w * plan_s` when timestamps do not overlap).
  3. Cross-hardware Wave 0 comparison (`build_cross_hardware_table`) and `dynamic=True` vs `dynamic=False`
     comparison (`compare_dynamic_vs_static`) across synthetic RTX 8000 / A100 bf16 / A100 fp16 / A100 static
     `batch_profile.json` fixtures.
  4. EffAI closed-loop Pareto integration (`build_effai_pareto`) & full end-to-end CLI artifact verification
     (.csv, .tex, .json, .md, .png, .pdf).
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_effai_telemetry as aet  # noqa: E402


# ── Helpers for Synthetic Fixtures ──────────────────────────────────────────────────────────────────────


def _fmt_smi_utc(epoch_s: float) -> str:
    dt = datetime.datetime.fromtimestamp(epoch_s, tz=datetime.timezone.utc)
    return dt.strftime("%Y/%m/%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"


def _make_batch_profile(
    *,
    gpu_name: str,
    gpu_total_vram_mb: float,
    precision: str,
    modes: tuple[str, ...] = ("eager", "compiled"),
    compile_dynamic: bool = True,
    sizes_spec: list[tuple[str, float, float, int | None, float, float, float]],
    batches: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 512, 1024),
) -> dict[str, Any]:
    """Build a realistic batch_profile.json matching scripts/profile_predictor_batches.py schema.

    sizes_spec entries:
      (size, base_ms, slope_ms, oom_batch, comp_speedup, vram_base_mb, vram_per_b_mb)
    """
    rows: list[dict[str, Any]] = []
    for sz, base_ms, slope_ms, oom_b, comp_sp, vram_base, vram_per_b in sizes_spec:
        for md in modes:
            scale = 1.0 if md == "eager" else (1.0 / comp_sp)
            for B in batches:
                if oom_b is not None and B >= oom_b:
                    rows.append(
                        {
                            "size": sz,
                            "step": "300k",
                            "mode": md,
                            "precision": precision,
                            "compile_mode": "default" if md == "compiled" else "",
                            "compile_dynamic": compile_dynamic if md == "compiled" else "",
                            "batch_size": B,
                            "context_len": 2,
                            "action_repeat": 2,
                            "embodiment_id": 2,
                            "oom": True,
                            "skipped_after_oom": B > oom_b,
                            "error": "CUDA out of memory" if B == oom_b else f"skipped after OOM at B={oom_b}",
                        }
                    )
                    continue
                med = (base_ms + slope_ms * B) * scale
                h1_med = 2.0 * med + 1.0
                vram_mb = vram_base + vram_per_b * B
                # Static compile pays a fresh recompile warmup per shape; dynamic pays mainly on B=1
                if md == "compiled":
                    warmup_s = 14.0 if (not compile_dynamic) else (15.0 if B == 1 else 0.8)
                else:
                    warmup_s = 0.4
                rows.append(
                    {
                        "size": sz,
                        "step": "300k",
                        "mode": md,
                        "precision": precision,
                        "compile_mode": "default" if md == "compiled" else "",
                        "compile_dynamic": compile_dynamic if md == "compiled" else "",
                        "batch_size": B,
                        "context_len": 2,
                        "action_repeat": 2,
                        "embodiment_id": 2,
                        "oom": False,
                        "skipped_after_oom": False,
                        "median_ms": round(med, 4),
                        "mean_ms": round(med * 1.01, 4),
                        "std_ms": round(med * 0.015, 4),
                        "p90_ms": round(med * 1.03, 4),
                        "ms_per_sample": round(med / B, 5),
                        "samples_per_sec": round(1000.0 * B / med, 2),
                        "h1_median_ms": round(h1_med, 4),
                        "h1_mean_ms": round(h1_med * 1.01, 4),
                        "h1_std_ms": round(h1_med * 0.015, 4),
                        "h1_p90_ms": round(h1_med * 1.03, 4),
                        "h1_ms_per_sample": round(h1_med / B, 5),
                        "h1_samples_per_sec": round(1000.0 * B / h1_med, 2),
                        "peak_vram_mb": round(vram_mb, 2),
                        "peak_vram_step_mb": round(vram_mb * 0.96, 2),
                        "peak_vram_h1_mb": round(vram_mb, 2),
                        "compile_warmup_s": warmup_s,
                        "first_call_ms": round(med * 4.0, 2),
                        "error": None,
                    }
                )
    return {
        "metadata": {
            "gpu_name": gpu_name,
            "gpu_capability": [8, 0] if "A100" in gpu_name else [7, 5],
            "gpu_total_vram_mb": gpu_total_vram_mb,
            "torch_version": "2.6.0+cu124",
            "cuda_version": "12.4",
            "precision_requested": precision,
            "precision_resolved": precision,
            "compile_mode": "default",
            "compile_dynamic": compile_dynamic,
            "context_len": 2,
            "action_repeat": 2,
            "embodiment_id": 2,
        },
        "models": {},
        "parity": {},
        "rows": rows,
    }


# ── 1. GPU Telemetry CSV Parser & Exact Trapezoidal Integration ─────────────────────────────────────────


def test_parse_nvidia_smi_csv_units_gaps_multigpu_and_trapezoid(tmp_path: Path):
    """Verify exact nvidia-smi unit parsing, irregular gaps, multi-GPU filtering, and hand-derived Joules."""
    t0 = 1_760_000_000.0
    header = (
        "timestamp, index, name, utilization.gpu [%], utilization.memory [%], "
        "memory.used [MiB], memory.total [MiB], power.draw [W], clocks.current.sm [MHz], temperature.gpu"
    )
    # GPU 0 timestamps [0, 1, 2, 5, 6] (irregular 3s gap between t=2 and t=5).
    # t=2 has util=2% (<5%) but power=250W (>= idle_thresh=65W) -> must count as ACTIVE via OR filter.
    # GPU 1 stays completely idle at 40W across all timestamps.
    gpu0_samples = [
        (0.0, 0, 0, 400, 50.00, 210, 34),
        (1.0, 80, 40, 16384, 200.00, 1410, 55),
        (2.0, 2, 20, 24576, 250.00, 1410, 61),
        (5.0, 90, 60, 40960, 250.00, 1410, 68),
        (6.0, 0, 0, 400, 50.00, 210, 38),
    ]
    lines = [header]
    for dt_s, u_gpu, u_mem, m_used, p_w, clk, temp in gpu0_samples:
        ts_str = _fmt_smi_utc(t0 + dt_s)
        lines.append(
            f"{ts_str}, 0, NVIDIA A100-SXM4-80GB, {u_gpu} %, {u_mem} %, {m_used} MiB, 81920 MiB, {p_w:.2f} W, {clk} MHz, {temp}"
        )
        lines.append(
            f"{ts_str}, 1, NVIDIA A100-SXM4-80GB, 0 %, 0 %, 400 MiB, 81920 MiB, 40.00 W, 210 MHz, 31"
        )
    # Append a truncated row simulating SIGTERM killing nvidia-smi mid-write
    lines.append(f"{_fmt_smi_utc(t0 + 7.0)}, 0, NVIDIA A100-SXM4-80GB, 50 %")

    csv_path = tmp_path / "gpu_telemetry_12345.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # GPU 0 filtered
    res0 = aet.parse_nvidia_smi_csv(csv_path, gpu_index=0, tz="UTC")
    assert res0["n_gpus"] == 1
    assert res0["gpu_indices"] == [0]
    assert res0["n_malformed_rows"] == 1
    assert res0["n_samples_total"] == 5
    assert res0["n_samples_active"] == 3  # t=1, t=2 (via power >= 65W), t=5
    assert math.isclose(res0["duration_s"], 6.0, abs_tol=1e-6)
    assert math.isclose(res0["active_duration_s"], 5.0, abs_tol=1e-6)
    assert math.isclose(res0["idle_power_w"], 50.0, abs_tol=1e-6)
    assert math.isclose(res0["idle_power_threshold_w"], 65.0, abs_tol=1e-6)
    # Exact trapezoidal total energy: 0.5*(50+200)*1 + 0.5*(200+250)*1 + 0.5*(250+250)*3 + 0.5*(250+50)*1 = 1250.0 J
    assert math.isclose(res0["total_energy_j"], 1250.0, abs_tol=1e-6)
    # Exact node-weight active energy: 1.0*200 + 2.0*250 + 2.0*250 = 1200.0 J
    assert math.isclose(res0["active_energy_j"], 1200.0, abs_tol=1e-6)
    assert math.isclose(res0["active_mean_power_w"], 240.0, abs_tol=1e-6)
    assert math.isclose(res0["active_p95_power_w"], 250.0, abs_tol=1e-6)
    assert math.isclose(res0["peak_power_w"], 250.0, abs_tol=1e-6)
    assert math.isclose(res0["mean_sm_util_pct"], round((80 + 2 + 90) / 3.0, 2), abs_tol=1e-2)
    assert math.isclose(res0["mean_mem_util_pct"], 40.0, abs_tol=1e-6)
    assert math.isclose(res0["peak_vram_mib"], 40960.0, abs_tol=1e-6)
    assert math.isclose(res0["vram_total_mib"], 81920.0, abs_tol=1e-6)
    assert math.isclose(res0["peak_vram_pct"], 50.0, abs_tol=1e-6)
    assert math.isclose(res0["peak_temp_c"], 68.0, abs_tol=1e-6)

    # GPU 1 filtered (100% idle -> zero fabricated active power)
    res1 = aet.parse_nvidia_smi_csv(csv_path, gpu_index=1, tz="UTC")
    assert res1["n_samples_active"] == 0
    assert math.isclose(res1["total_energy_j"], 240.0, abs_tol=1e-6)
    assert math.isclose(res1["active_energy_j"], 0.0, abs_tol=1e-6)
    assert math.isnan(res1["active_mean_power_w"])

    # Combined multi-GPU (index=0 & 1): sums node Joules, preserves single-GPU active mean power
    res_all = aet.parse_nvidia_smi_csv(csv_path, gpu_index=None, tz="UTC")
    assert res_all["n_gpus"] == 2
    assert res_all["gpu_indices"] == [0, 1]
    assert math.isclose(res_all["total_energy_j"], 1490.0, abs_tol=1e-6)
    assert math.isclose(res_all["active_energy_j"], 1200.0, abs_tol=1e-6)
    assert math.isclose(res_all["active_mean_power_w"], 240.0, abs_tol=1e-6)
    assert set(res_all["per_gpu"].keys()) == {0, 1}
    assert math.isclose(res_all["per_gpu"][0]["total_energy_j"], 1250.0, abs_tol=1e-6)
    assert math.isclose(res_all["per_gpu"][1]["total_energy_j"], 240.0, abs_tol=1e-6)


def test_parse_nvidia_smi_handles_na_and_no_cross_file_gap_inflation(tmp_path: Path):
    """[N/A] power rows do not crash parsing, and separate telemetry files in a dir never integrate across their gap."""
    t0 = 1_760_000_000.0
    header = (
        "timestamp, index, name, utilization.gpu [%], utilization.memory [%], "
        "memory.used [MiB], memory.total [MiB], power.draw [W], clocks.current.sm [MHz], temperature.gpu"
    )
    # File 1: 4s at 200W -> 800 J
    f1_lines = [header] + [
        f"{_fmt_smi_utc(t0 + k)}, 0, Quadro RTX 8000, 75 %, 30 %, 10000 MiB, 46080 MiB, {'[N/A]' if k == 2 else '200.00 W'}, 1500 MHz, 60"
        for k in range(5)
    ]
    # File 2: 24 hours later! 3s at 150W -> 450 J
    t1 = t0 + 86400.0
    f2_lines = [header] + [
        f"{_fmt_smi_utc(t1 + k)}, 0, Quadro RTX 8000, 60 %, 25 %, 12000 MiB, 46080 MiB, 150.00 W, 1500 MHz, 63"
        for k in range(4)
    ]
    (tmp_path / "gpu_telemetry_job1.csv").write_text("\n".join(f1_lines) + "\n", encoding="utf-8")
    (tmp_path / "gpu_telemetry_job2.csv").write_text("\n".join(f2_lines) + "\n", encoding="utf-8")

    summary, traces = aet.load_telemetry_directory(tmp_path, label="rtx8000_runs", tz="UTC")
    assert summary["n_files"] == 2
    assert len(traces) == 2
    # Must be 4s + 3s = 7.0s (NOT 86403s!) and 800 J + 450 J = 1250.0 J!
    assert math.isclose(summary["duration_s"], 7.0, abs_tol=1e-6)
    assert math.isclose(summary["total_energy_j"], 1250.0, abs_tol=1e-6)
    assert math.isclose(summary["active_energy_j"], 1250.0, abs_tol=1e-6)
    assert math.isclose(summary["active_mean_power_w"], 1250.0 / 7.0, abs_tol=1e-2)


# ── 2. Exact Timestamp-Window Integration Against Synthetic plan_log.jsonl ──────────────────────────────


def test_exact_timestamp_window_integration_and_non_overlap_fallback(tmp_path: Path):
    """Verify analytical piecewise-linear power integration on overlapping plan_log.jsonl windows + fallback."""
    t0 = 1_760_000_000.0
    header = (
        "timestamp, index, name, utilization.gpu [%], utilization.memory [%], "
        "memory.used [MiB], memory.total [MiB], power.draw [W], clocks.current.sm [MHz], temperature.gpu"
    )
    # Linear power ramp P(t) = 100 + 10*t over t in [0, 20]s (mean over [0,20] is 200 W)
    telem_lines = [header] + [
        f"{_fmt_smi_utc(t0 + k)}, 0, NVIDIA A100-SXM4-80GB, 85 %, 45 %, {8192 + 512 * k} MiB, 81920 MiB, {100.0 + 10.0 * k:.2f} W, 1410 MHz, 64"
        for k in range(21)
    ]
    telem_dir = tmp_path / "telemetry"
    telem_dir.mkdir()
    (telem_dir / "gpu_telemetry_wave2.csv").write_text("\n".join(telem_lines) + "\n", encoding="utf-8")
    t_sum, traces = aet.load_telemetry_directory(telem_dir, label="wave2_a100", tz="UTC")
    labeled_traces = [("wave2_a100", tr) for tr in traces]

    # Run A (ray_gn): overlaps telemetry! Includes a stale pre-rerun call before the final global_step=0.
    run_a_dir = tmp_path / "reach_paper" / "ray_gn"
    run_a_dir.mkdir(parents=True)
    log_a = [
        # Stale earlier attempt for seed=10 (must be ignored in favor of last global_step=0)
        {"planner": "ray_gn", "seed": 10, "global_step": 0, "t_start": t0 + 0.5, "seconds": 1.0, "rollouts": 99},
        # Final evaluated episode for seed=10:
        #   call 0: [2.5, 5.5] -> integral (100+10t) dt = 420.0 J
        #   call 1: [8.0, 12.0] -> integral (100+10t) dt = 800.0 J
        #   total plan_energy = 1220.0 J, in_loop [2.5, 12.0] -> integral = 1638.75 J
        {"planner": "ray_gn", "seed": 10, "global_step": 0, "t_start": t0 + 2.5, "seconds": 3.0, "rollouts": 150},
        {"planner": "ray_gn", "seed": 10, "global_step": 1, "t_start": t0 + 8.0, "seconds": 4.0, "rollouts": 215},
    ]
    (run_a_dir / "plan_log.jsonl").write_text("\n".join(json.dumps(r) for r in log_a) + "\n", encoding="utf-8")

    # Run B (cem_heavy): timestamps 10 hours later (no overlap -> must fall back cleanly to active_mean_power_w * plan_s)
    run_b_dir = tmp_path / "reach_paper" / "cem_heavy"
    run_b_dir.mkdir(parents=True)
    log_b = [
        {"planner": "cem", "seed": 10, "global_step": 0, "t_start": t0 + 36000.0, "seconds": 25.0, "rollouts": 8704},
    ]
    (run_b_dir / "plan_log.jsonl").write_text(json.dumps(log_b[0]) + "\n", encoding="utf-8")

    summary_rows = [
        {
            "task": "reach",
            "size": "300m",
            "tag": "ray_gn",
            "n_episodes": 1,
            "compiled": "1",
            "precision": "bf16",
            "final_reward_mean": 0.92,
            "final_reward_std": 0.04,
            "ncr_mean": 0.78,
            "d_T_cm_mean": 2.4,
            "rollouts_mean": 365.0,
            "eq_fwd_mean": 365.0,
            "plan_s_mean": 7.0,
            "in_loop_s_mean": 9.5,
            "gpu_mem_peak_gb_mean": 4.2,
        },
        {
            "task": "reach",
            "size": "300m",
            "tag": "cem_heavy",
            "n_episodes": 1,
            "compiled": "1",
            "precision": "bf16",
            "final_reward_mean": 0.85,
            "final_reward_std": 0.06,
            "ncr_mean": 0.70,
            "d_T_cm_mean": 4.1,
            "rollouts_mean": 8704.0,
            "eq_fwd_mean": 8704.0,
            "plan_s_mean": 25.0,
            "in_loop_s_mean": 28.0,
            "gpu_mem_peak_gb_mean": 24.5,
        },
    ]

    pareto = aet.build_effai_pareto(
        summary_rows,
        {"wave2_a100": t_sum},
        labeled_traces,
        run_dirs_by_key={
            ("reach", "300m", "ray_gn"): [run_a_dir],
            ("reach", "300m", "cem_heavy"): [run_b_dir],
        },
    )
    by_tag = {r["planner"]: r for r in pareto}

    # Exact window integration for ray_gn
    rg = by_tag["ray_gn"]
    assert rg["energy_method"] == "exact_window_trapezoid"
    assert rg["n_episodes_window_matched"] == 1
    assert math.isclose(rg["window_overlap_frac_mean"], 1.0, abs_tol=1e-6)
    assert math.isclose(rg["energy_j_per_ep"], 1220.0, abs_tol=1e-2)
    assert math.isclose(rg["in_loop_energy_j_per_ep"], 1638.75, abs_tol=1e-2)
    assert math.isclose(rg["power_w_used"], 1220.0 / 7.0, abs_tol=1e-2)
    assert math.isclose(rg["mj_per_rollout"], 1000.0 * 1220.0 / 365.0, abs_tol=1e-2)
    assert math.isclose(rg["reward_per_joule"], 0.92 / 1220.0, abs_tol=1e-6)
    assert math.isclose(rg["reward_per_second"], 0.92 / 7.0, abs_tol=1e-5)
    assert rg["is_pareto_time"] is True
    assert rg["is_pareto_energy"] is True
    assert rg["is_pareto_vram"] is True

    # Non-overlapping fallback for cem_heavy: exact active_mean_power_w (200.0 W) * plan_s (25.0 s) = 5000.0 J
    ch = by_tag["cem_heavy"]
    assert ch["energy_method"] == "active_power_x_plan_s"
    assert ch["n_episodes_window_matched"] == 0
    assert math.isclose(ch["power_w_used"], 200.0, abs_tol=1e-2)
    assert math.isclose(ch["energy_j_per_ep"], 5000.0, abs_tol=1e-1)
    assert math.isclose(ch["mj_per_rollout"], 1000.0 * 5000.0 / 8704.0, abs_tol=1e-2)
    # ray_gn strictly dominates cem_heavy on time, energy, AND VRAM while achieving higher reward!
    assert ch["is_pareto_time"] is False
    assert ch["is_pareto_energy"] is False
    assert ch["is_pareto_vram"] is False


def test_pareto_distinguishes_per_scale_and_cross_scale_task_frontiers():
    """A planner alone at scale 1b is per-scale Pareto optimal, yet dominated on the task-wide frontier."""
    summary_rows = [
        {
            "task": "reach",
            "size": "300m",
            "tag": "ray_gn",
            "n_episodes": 10,
            "final_reward_mean": 0.94,
            "final_reward_std": 0.02,
            "ncr_mean": 0.80,
            "d_T_cm_mean": 2.0,
            "rollouts_mean": 365.0,
            "eq_fwd_mean": 365.0,
            "plan_s_mean": 5.0,
            "in_loop_s_mean": 6.0,
            "gpu_mem_peak_gb_mean": 4.0,
        },
        {
            "task": "reach",
            "size": "1b",
            "tag": "gd_1b_only",
            "n_episodes": 10,
            "final_reward_mean": 0.80,
            "final_reward_std": 0.05,
            "ncr_mean": 0.65,
            "d_T_cm_mean": 5.5,
            "rollouts_mean": 400.0,
            "eq_fwd_mean": 1200.0,
            "plan_s_mean": 18.0,
            "in_loop_s_mean": 20.0,
            "gpu_mem_peak_gb_mean": 18.0,
        },
    ]
    telem = {"wave2_a100": {"active_mean_power_w": 250.0, "peak_vram_mib": 20000.0}}
    pareto = aet.build_effai_pareto(summary_rows, telem)
    by_tag = {r["planner"]: r for r in pareto}

    assert by_tag["ray_gn"]["is_pareto_time"] is True
    assert by_tag["ray_gn"]["is_pareto_time_task"] is True
    # Alone in (reach, 1b) -> True per-scale, False cross-scale because 300m ray_gn is faster, lower-energy, lower-VRAM, and higher-reward!
    assert by_tag["gd_1b_only"]["is_pareto_time"] is True
    assert by_tag["gd_1b_only"]["is_pareto_time_task"] is False
    assert by_tag["gd_1b_only"]["is_pareto_energy_task"] is False
    assert by_tag["gd_1b_only"]["is_pareto_vram_task"] is False


# ── 3. Cross-Hardware Wave 0 Table & Dynamic vs Static Compilation Delta ────────────────────────────────


def _build_four_hw_profiles() -> dict[str, dict[str, Any]]:
    rtx = _make_batch_profile(
        gpu_name="Quadro RTX 8000",
        gpu_total_vram_mb=48601.0,
        precision="fp16",
        modes=("eager", "compiled"),
        compile_dynamic=True,
        sizes_spec=[
            ("22m", 4.0, 0.16, None, 1.30, 800.0, 22.0),
            ("300m", 12.0, 1.00, 512, 1.40, 2400.0, 130.0),
            ("1b", 26.0, 2.80, 128, 1.50, 6200.0, 380.0),
        ],
    )
    a100_bf16_dyn = _make_batch_profile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        gpu_total_vram_mb=85899.3,
        precision="bf16",
        modes=("eager", "compiled"),
        compile_dynamic=True,
        sizes_spec=[
            ("22m", 2.0, 0.06, None, 1.25, 800.0, 22.0),
            ("300m", 6.0, 0.40, 1024, 1.50, 2400.0, 120.0),
            ("1b", 14.0, 1.10, 256, 1.60, 6200.0, 340.0),
            ("2b", 22.0, 2.10, 128, 1.55, 11000.0, 650.0),
        ],
    )
    a100_fp16_dyn = _make_batch_profile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        gpu_total_vram_mb=85899.3,
        precision="fp16",
        modes=("eager", "compiled"),
        compile_dynamic=True,
        sizes_spec=[
            ("22m", 2.0, 0.058, None, 1.25, 800.0, 22.0),
            ("300m", 6.0, 0.39, 1024, 1.50, 2400.0, 120.0),
            ("1b", 14.0, 1.08, 256, 1.60, 6200.0, 340.0),
        ],
    )
    # Compiled-only static profile matching effai_wave0_a100_bf16_static.sbatch:
    #   22m: 1.01x vs dyn -> parity_within_3pct
    #   300m: 1.12x faster than dyn -> static_faster
    #   1b: 0.92x (slower than dyn) -> dynamic_faster
    a100_bf16_stat = _make_batch_profile(
        gpu_name="NVIDIA A100-SXM4-80GB",
        gpu_total_vram_mb=85899.3,
        precision="bf16",
        modes=("compiled",),
        compile_dynamic=False,
        sizes_spec=[
            ("22m", 2.0, 0.06, None, 1.25 * 1.01, 800.0, 22.0),
            ("300m", 6.0, 0.40, 1024, 1.50 * 1.12, 2400.0, 120.0),
            ("1b", 14.0, 1.10, 256, 1.60 * 0.92, 6200.0, 340.0),
        ],
    )
    return {
        "rtx8000_fp16": rtx,
        "a100_bf16_dyn": a100_bf16_dyn,
        "a100_fp16_dyn": a100_fp16_dyn,
        "a100_bf16_stat": a100_bf16_stat,
    }


def test_cross_hardware_table_and_dynamic_vs_static_comparison():
    """Verify Wave 0 cross-hardware metrics, VRAM ratios, and dynamic vs static speedups & verdicts."""
    profiles = _build_four_hw_profiles()
    hw_rows, _ = aet.build_cross_hardware_table(profiles)
    lookup = {(r["profile"], r["size"], r["mode"]): r for r in hw_rows}

    # Check A100 bf16 dyn 300m compiled exact values:
    #   B_max_fit = 512, B_oom = 1024, B_star = 512
    #   eager@B1 = 6.4, comp@B1 = 6.4/1.5 = 4.2667 -> compile_speedup@B1 = 1.5
    #   eager@B8 = 9.2, comp@B8 = 9.2/1.5 = 6.1333 -> compile_speedup@B8 = 1.5
    #   vram@B1 = 2520, vram@B8 = 3360, linear interp at B=6 -> 2400 + 120*6 = 3120.0 MB
    #   vram@B512 (CEM-Official optimal batch) = 2400 + 120*512 = 63840.0 MB
    #   CEM/RayGN VRAM ratio = 63840.0 / 3120.0 = 20.462x
    a300c = lookup[("a100_bf16_dyn", "300m", "compiled")]
    assert a300c["B_max_fit"] == 512
    assert a300c["B_oom"] == 1024
    assert a300c["B_star"] == 512
    assert math.isclose(a300c["step_ms@B1"], (6.0 + 0.40 * 1) / 1.5, rel_tol=1e-4)
    assert math.isclose(a300c["step_ms@B8"], (6.0 + 0.40 * 8) / 1.5, rel_tol=1e-4)
    assert math.isclose(a300c["step_ms@B16"], (6.0 + 0.40 * 16) / 1.5, rel_tol=1e-4)
    assert math.isclose(a300c["step_ms@B_star"], (6.0 + 0.40 * 512) / 1.5, rel_tol=1e-4)
    assert math.isclose(a300c["compile_speedup@B1"], 1.5, rel_tol=1e-3)
    assert math.isclose(a300c["compile_speedup@B8"], 1.5, rel_tol=1e-3)
    assert math.isclose(a300c["compile_speedup@B_star"], 1.5, rel_tol=1e-3)
    assert math.isclose(a300c["vram_mb@B8"], 3360.0, abs_tol=1e-2)
    assert math.isclose(a300c["vram_mb@B_star"], 63840.0, abs_tol=1e-2)
    assert a300c["ray_gn_vram_interpolated"] is True
    assert math.isclose(a300c["ray_gn_peak_vram_mb"], 3120.0, abs_tol=1e-2)
    assert math.isclose(a300c["cem_to_raygn_vram_ratio"], 63840.0 / 3120.0, rel_tol=1e-3)
    # Exact h1_ms_per_rollout@B8 = (2 * step_ms@B8 + 1.0) / 8
    expected_h1_b8 = (2.0 * ((6.0 + 3.2) / 1.5) + 1.0) / 8.0
    assert math.isclose(a300c["h1_ms_per_rollout@B8"], expected_h1_b8, rel_tol=1e-4)
    assert a300c["proj_cem_official_s"] < a300c["proj_cem_official_b16_s"]

    # Compiled-only static profile has no own-profile eager baseline -> compile_speedup is None (honest!)
    s300c = lookup[("a100_bf16_stat", "300m", "compiled")]
    assert s300c["compile_speedup@B8"] is None
    assert s300c["compile_dynamic"] is False

    # Direct dynamic=True vs dynamic=False comparison
    ds = aet.compare_dynamic_vs_static(profiles, hw_rows)
    assert len(ds["pairs"]) == 1
    pair = ds["pairs"][0]
    assert pair["dynamic_profile"] == "a100_bf16_dyn"
    assert pair["static_profile"] == "a100_bf16_stat"
    assert pair["gpu_exact_match"] is True

    by_sz = {row["size"]: row for row in pair["per_size"]}
    assert set(by_sz.keys()) == {"22m", "300m", "1b"}
    assert math.isclose(by_sz["22m"]["speedup_stat_vs_dyn@max_common_B"], 1.01, rel_tol=1e-3)
    assert by_sz["22m"]["verdict"] == "parity_within_3pct"

    assert math.isclose(by_sz["300m"]["speedup_stat_vs_dyn@max_common_B"], 1.12, rel_tol=1e-3)
    assert by_sz["300m"]["verdict"] == "static_faster"
    # Static recompiles every shape (8 shapes * 14s = 112s) vs dynamic (15 + 7*0.8 = 20.6s)
    assert by_sz["300m"]["total_warmup_stat_s"] > by_sz["300m"]["total_warmup_dyn_s"]

    assert math.isclose(by_sz["1b"]["speedup_stat_vs_dyn@max_common_B"], 0.92, rel_tol=1e-3)
    assert by_sz["1b"]["verdict"] == "dynamic_faster"


# ── 4. End-to-End CLI Test Generating All Artifacts ─────────────────────────────────────────────────────


def test_cli_end_to_end_generates_all_artifacts(tmp_path: Path):
    """Run scripts/analyze_effai_telemetry.py via CLI and verify CSV, TeX, JSON, MD, PNG, and PDF outputs."""
    profiles = _build_four_hw_profiles()
    prof_args: list[str] = []
    for lbl, pdata in profiles.items():
        pdir = tmp_path / "profiles" / lbl
        pdir.mkdir(parents=True)
        pfile = pdir / "batch_profile.json"
        pfile.write_text(json.dumps(pdata), encoding="utf-8")
        prof_args.append(f"{lbl}={pfile}")

    # Telemetry directory with overlapping window for one run
    t0 = 1_760_000_000.0
    header = (
        "timestamp, index, name, utilization.gpu [%], utilization.memory [%], "
        "memory.used [MiB], memory.total [MiB], power.draw [W], clocks.current.sm [MHz], temperature.gpu"
    )
    telem_dir = tmp_path / "telem_wave2"
    telem_dir.mkdir()
    telem_lines = [header] + [
        f"{_fmt_smi_utc(t0 + k)}, 0, NVIDIA A100-SXM4-80GB, 88 %, 52 %, 18432 MiB, 81920 MiB, 280.00 W, 1410 MHz, 66"
        for k in range(30)
    ]
    (telem_dir / "gpu_telemetry_9999.csv").write_text("\n".join(telem_lines) + "\n", encoding="utf-8")

    # Synthetic suite summary CSV + sibling claim_receipts.json + plan_log.jsonl
    run_ray = tmp_path / "suite" / "reach_paper" / "ray_gn"
    run_cem = tmp_path / "suite" / "reach_paper" / "cem_official"
    run_ray.mkdir(parents=True)
    run_cem.mkdir(parents=True)
    (run_ray / "plan_log.jsonl").write_text(
        json.dumps({"planner": "ray_gn", "seed": 1, "global_step": 0, "t_start": t0 + 2.0, "seconds": 5.0, "rollouts": 365})
        + "\n",
        encoding="utf-8",
    )
    (run_cem / "plan_log.jsonl").write_text(
        json.dumps({"planner": "cem", "seed": 1, "global_step": 0, "t_start": t0 + 10.0, "seconds": 15.0, "rollouts": 56320})
        + "\n",
        encoding="utf-8",
    )

    analysis_dir = tmp_path / "suite" / "analysis"
    analysis_dir.mkdir(parents=True)
    summary_csv = analysis_dir / "summary_metrics.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as fh:
        cols = [
            "task",
            "size",
            "tag",
            "n_episodes",
            "setup_keys_sha16",
            "compiled",
            "precision",
            "final_reward_mean",
            "final_reward_std",
            "final_reward_median",
            "final_reward_ci_lo",
            "final_reward_ci_hi",
            "ncr_mean",
            "ncr_std",
            "ncr_median",
            "d_T_cm_mean",
            "d_T_cm_std",
            "d_T_cm_median",
            "d_0_cm_mean",
            "rollouts_mean",
            "backwards_mean",
            "eq_fwd_mean",
            "plan_s_mean",
            "in_loop_s_mean",
            "seq_calls_mean",
            "gpu_mem_peak_gb_mean",
            "hit_boundary_frac_mean",
            "alpha_count",
            "alpha_median",
            "alpha_frac_ge_4",
        ]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow(
            {
                "task": "reach",
                "size": "300m",
                "tag": "ray_gn",
                "n_episodes": 20,
                "setup_keys_sha16": "abcdef0123456789",
                "compiled": "1",
                "precision": "bf16",
                "final_reward_mean": 0.935,
                "final_reward_std": 0.04,
                "final_reward_median": 0.94,
                "final_reward_ci_lo": 0.91,
                "final_reward_ci_hi": 0.96,
                "ncr_mean": 0.81,
                "ncr_std": 0.05,
                "ncr_median": 0.82,
                "d_T_cm_mean": 2.1,
                "d_T_cm_std": 0.7,
                "d_T_cm_median": 2.0,
                "d_0_cm_mean": 30.0,
                "rollouts_mean": 365,
                "backwards_mean": 0,
                "eq_fwd_mean": 365,
                "plan_s_mean": 5.0,
                "in_loop_s_mean": 6.2,
                "seq_calls_mean": 65,
                "gpu_mem_peak_gb_mean": 3.8,
                "hit_boundary_frac_mean": 0.1,
                "alpha_count": 100,
                "alpha_median": 2.0,
                "alpha_frac_ge_4": 0.25,
            }
        )
        w.writerow(
            {
                "task": "reach",
                "size": "300m",
                "tag": "cem_official",
                "n_episodes": 20,
                "setup_keys_sha16": "abcdef0123456789",
                "compiled": "1",
                "precision": "bf16",
                "final_reward_mean": 0.890,
                "final_reward_std": 0.05,
                "final_reward_median": 0.90,
                "final_reward_ci_lo": 0.86,
                "final_reward_ci_hi": 0.92,
                "ncr_mean": 0.74,
                "ncr_std": 0.06,
                "ncr_median": 0.75,
                "d_T_cm_mean": 3.4,
                "d_T_cm_std": 1.1,
                "d_T_cm_median": 3.2,
                "d_0_cm_mean": 30.0,
                "rollouts_mean": 56320,
                "backwards_mean": 0,
                "eq_fwd_mean": 56320,
                "plan_s_mean": 15.0,
                "in_loop_s_mean": 16.5,
                "seq_calls_mean": 110,
                "gpu_mem_peak_gb_mean": 58.2,
                "hit_boundary_frac_mean": 0.05,
                "alpha_count": 0,
                "alpha_median": "",
                "alpha_frac_ge_4": "",
            }
        )

    receipts = {
        "summary_receipts": [
            {"task": "reach", "size": "300m", "tag": "ray_gn", "source_dirs": [str(run_ray)]},
            {"task": "reach", "size": "300m", "tag": "cem_official", "source_dirs": [str(run_cem)]},
        ]
    }
    (analysis_dir / "claim_receipts.json").write_text(json.dumps(receipts), encoding="utf-8")

    out_dir = tmp_path / "effai_out"
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "analyze_effai_telemetry.py"),
        "--profiles",
        *prof_args,
        "--telemetry-dirs",
        f"wave2_a100={telem_dir}",
        "--suite-summary",
        str(summary_csv),
        "--telemetry-tz",
        "UTC",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[analyze_effai_telemetry]" in proc.stdout

    # Verify every required output file exists and conforms to contract
    hw_csv = out_dir / "effai_hardware_table.csv"
    pareto_csv = out_dir / "effai_pareto_table.csv"
    tex_file = out_dir / "effai_hardware_table.tex"
    json_file = out_dir / "effai_telemetry_summary.json"
    md_file = out_dir / "effai_report_snippet.md"
    sat_png = out_dir / "fig_effai_hardware_saturation.png"
    sat_pdf = out_dir / "fig_effai_hardware_saturation.pdf"
    par_png = out_dir / "fig_effai_pareto_energy_vram.png"
    par_pdf = out_dir / "fig_effai_pareto_energy_vram.pdf"

    for fp in (hw_csv, pareto_csv, tex_file, json_file, md_file, sat_png, sat_pdf, par_png, par_pdf):
        assert fp.is_file(), f"Missing expected artifact: {fp}"

    # CSV schema check
    with open(hw_csv, "r", encoding="utf-8", newline="") as fh:
        hw_reader = list(csv.DictReader(fh))
    assert len(hw_reader) == 23  # rtx(3*2) + a100_bf16_dyn(4*2) + a100_fp16_dyn(3*2) + a100_bf16_stat(3*1) = 23

    # Strict JSON check (zero NaN/Inf tokens)
    raw_json = json_file.read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["hardware_profiles"]["labels"] == ["rtx8000_fp16", "a100_bf16_dyn", "a100_fp16_dyn", "a100_bf16_stat"]
    assert len(parsed["dynamic_vs_static"]["pairs"]) == 1
    assert len(parsed["pareto"]) == 2
    by_p = {r["planner"]: r for r in parsed["pareto"]}
    assert by_p["ray_gn"]["energy_method"] == "exact_window_trapezoid"
    assert math.isclose(by_p["ray_gn"]["energy_j_per_ep"], 280.0 * 5.0, abs_tol=1e-2)
    assert math.isclose(by_p["cem_official"]["energy_j_per_ep"], 280.0 * 15.0, abs_tol=1e-2)

    # IEEEtran booktabs LaTeX check
    tex_txt = tex_file.read_text(encoding="utf-8")
    assert "\\toprule" in tex_txt and "\\midrule" in tex_txt and "\\bottomrule" in tex_txt
    assert "\\label{tab:effai_hardware_saturation}" in tex_txt
    assert "\\label{tab:effai_dyn_vs_stat_0}" in tex_txt
    assert "\\label{tab:effai_pareto_energy}" in tex_txt

    # Markdown cleanliness check (no malformed "---x" tokens)
    md_txt = md_file.read_text(encoding="utf-8")
    assert "---x" not in md_txt
    assert "a100_bf16_stat" in md_txt and "exact_window_trapezoid" in md_txt

    # Figures binary header & non-trivial size checks
    for png in (sat_png, par_png):
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert png.stat().st_size > 20_000
    for pdf in (sat_pdf, par_pdf):
        assert pdf.read_bytes()[:5] == b"%PDF-"
        assert pdf.stat().st_size > 8_000
