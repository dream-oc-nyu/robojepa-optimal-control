"""End-to-end verification tests for viz/render_reel.py, viz/build_dashboard.py, and planners/probe_geometry.py."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDER_REEL = REPO_ROOT / "viz" / "render_reel.py"
BUILD_DASHBOARD = REPO_ROOT / "viz" / "build_dashboard.py"
PROBE_GEOMETRY = REPO_ROOT / "planners" / "probe_geometry.py"


def _make_synthetic_mp4(path: Path, n_frames: int, width: int = 320, height: int = 240, rgb_base=(40, 120, 220)) -> None:
    """Create a synthetic H.264 MP4 via ffmpeg rawvideo pipe with visible per-frame motion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", "4",
        "-i", "pipe:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in range(n_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (rgb_base[0] + f * 18) % 256
        frame[:, :, 1] = (rgb_base[1] + f * 10) % 256
        frame[:, :, 2] = rgb_base[2]
        # Draw a moving bright square to visually distinguish frames
        cx = int(24 + f * (width - 64) / max(1, n_frames - 1))
        cy = int(height // 2 - 20)
        frame[cy : cy + 40, cx : cx + 40] = (245, 240, 230)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    assert proc.wait() == 0, f"ffmpeg fixture generation failed: {err}"


def _ffprobe_stream(mp4_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
        "-of", "json",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    assert data.get("streams"), f"No streams in {mp4_path}"
    return data["streams"][0]


def _make_synthetic_run_tree(task_dir: Path) -> None:
    """Populate synthetic ObstacleReach runs for 3 planners across seeds 0 and 7."""
    planners_spec = [
        # (tag, n_steps, n_frames, final_d_cm, rollouts_per_step, backwards_per_step, sec_per_step, z_arc, rgb)
        ("cem_base", 5, 6, 16.0, 1024, 0, 12.5, 0.02, (37, 99, 235)),
        ("adam_k8", 5, 4, 19.5, 80, 64, 4.2, 0.01, (220, 88, 66)),   # deliberately fewer video frames (4 vs 6)
        ("gn_arc", 5, 6, 4.8, 120, 96, 5.1, 0.14, (5, 150, 105)),
    ]
    for seed in (0, 7):
        start_xyz = np.array([0.42, -0.18 + 0.02 * seed, 0.90], dtype=np.float64)
        goal_xyz = np.array([0.46, 0.16 + 0.02 * seed, 0.92], dtype=np.float64)
        d0_m = float(np.linalg.norm(goal_xyz - start_xyz))

        for tag, n_steps, n_frames, final_d_cm, rps, bps, sps, z_arc, rgb in planners_spec:
            run_dir = task_dir / tag
            run_dir.mkdir(parents=True, exist_ok=True)
            _make_synthetic_mp4(run_dir / f"ep_ts{seed}_0.mp4", n_frames=n_frames, rgb_base=rgb)

            # Build poses: [goal, start, step_1, ..., step_T] -> shape (T+2, 7)
            fracs = np.linspace(0.0, 1.0 - (final_d_cm / 100.0) / d0_m, n_steps + 1)
            traj_xyz = []
            for k, fr in enumerate(fracs):
                pt = start_xyz + fr * (goal_xyz - start_xyz)
                pt[2] += z_arc * math.sin(math.pi * k / float(n_steps))
                traj_xyz.append(pt)
            traj_xyz = np.stack(traj_xyz, axis=0)
            poses = np.zeros((n_steps + 2, 7), dtype=np.float64)
            poses[0, :3] = goal_xyz
            poses[1:, :3] = traj_xyz
            joints = np.zeros((n_steps + 2, 7), dtype=np.float64)

            dists = np.linalg.norm(traj_xyz[1:] - goal_xyz[None, :], axis=-1)
            rewards = np.clip(1.0 - dists / d0_m, 0.0, 1.0)
            np.savez(
                run_dir / f"ep_ts{seed}_0.npz",
                poses=poses,
                joints=joints,
                env_rewards=rewards,
                env_info_reach_reward=rewards,
                env_info_reach_distance_to_goal=dists,
                env_info_reach_d0=np.full(n_steps, d0_m, dtype=np.float64),
            )

            # Append stale earlier run for seed=0 to verify last-run slicing
            log_path = run_dir / "plan_log.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                if seed == 0:
                    f.write(json.dumps({
                        "planner": tag, "seed": seed, "global_step": 0,
                        "seconds": 999.0, "rollouts": 99999, "backwards": 0,
                        "J_exec": 0.99, "J_steps": [0.99], "action": [0.0, 0.0, 0.0],
                    }) + "\n")
                for step in range(n_steps):
                    step_delta = traj_xyz[step + 1] - traj_xyz[step]
                    # Horizon H=5 lookahead plan
                    H = 5
                    plan_h3 = np.tile(step_delta[None, :], (H, 1))
                    j_val = max(0.05, 0.42 - 0.05 * step - (0.04 if tag == "gn_arc" else 0.0))
                    f.write(json.dumps({
                        "planner": tag,
                        "seed": seed,
                        "global_step": step,
                        "t_start": 1000.0 + step * (sps + 1.0),
                        "seconds": sps,
                        "rollouts": rps,
                        "backwards": bps,
                        "J_exec": round(j_val, 4),
                        "J_steps": [round(j_val + 0.01 * (H - 1 - h), 4) for h in range(H)],
                        "action": plan_h3.flatten().tolist(),
                        "trace": [[rps // 2, j_val + 0.05], [rps, j_val]],
                    }) + "\n")


def test_render_reel_and_build_dashboard_end_to_end(tmp_path: Path) -> None:
    task_dir = tmp_path / "out_obstacle"
    exp_dir = tmp_path / "experiments"
    _make_synthetic_run_tree(task_dir)

    # 1. Run viz/render_reel.py via CLI
    cmd = [
        sys.executable, str(RENDER_REEL),
        "--task-dir", str(task_dir),
        "--tags", "cem_base,adam_k8,gn_arc",
        "--labels", "CEM (1024),Adam (K=8),GN-Arc",
        "--seeds", "0,7",
        "--out-dir", str(exp_dir),
        "--metric", "final",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[render_reel] wrote" in res.stdout

    # Verify Output A (MP4s valid via ffprobe & synchronized to max frame count 6)
    for seed in (0, 7):
        mp4 = exp_dir / "reels" / f"seed_{seed}_compare.mp4"
        assert mp4.exists() and mp4.stat().st_size > 1024
        st = _ffprobe_stream(mp4)
        assert st["codec_name"] == "h264"
        assert st["pix_fmt"] == "yuv420p"
        assert int(st["width"]) % 2 == 0 and int(st["height"]) % 2 == 0
        assert int(st["nb_frames"]) == 6

        # Verify Output B (Filmstrip PNG)
        film = exp_dir / "cards" / f"seed_{seed}_filmstrip.png"
        assert film.exists() and film.stat().st_size > 2048
        with Image.open(film) as im:
            assert im.mode == "RGB"
            assert im.width >= 900 and im.height >= 400

        # Verify Output C (2x2 Trajectory Card PNG + PDF)
        card_png = exp_dir / "cards" / f"seed_{seed}_card.png"
        card_pdf = exp_dir / "cards" / f"seed_{seed}_card.pdf"
        assert card_png.exists() and card_png.stat().st_size > 4096
        with Image.open(card_png) as im:
            assert im.width >= 1000 and im.height >= 700
        assert card_pdf.exists() and card_pdf.read_bytes().startswith(b"%PDF-")

    # Verify Output D (Aggregate Pareto PNG + PDF)
    pareto_png = exp_dir / "cards" / "summary_pareto.png"
    pareto_pdf = exp_dir / "cards" / "summary_pareto.pdf"
    assert pareto_png.exists() and pareto_png.stat().st_size > 4096
    with Image.open(pareto_png) as im:
        assert im.width >= 1000 and im.height >= 400
    assert pareto_pdf.exists() and pareto_pdf.read_bytes().startswith(b"%PDF-")

    # 2. Run viz/build_dashboard.py via CLI on rich multi-status tree.json
    tree = {
        "title": "RoboJEPA Visual Optimal Control Study <H=5>",
        "updated_at": "2026-12-02 16:00 UTC",
        "nodes": [
            {
                "id": "n0_cem",
                "parent": None,
                "stage": "Stage 0",
                "title": "CEM Baseline (1024x15)",
                "status": "baseline",
                "model": "wm-300m",
                "task": "obstacle",
                "hypothesis": "Official CEM sets the compute/quality anchor.",
                "change": "Unmodified official CEM baseline.",
                "metrics": {"final_reward": 0.53, "d_T_cm": 16.0, "rollouts": 5120, "time_s": 62.5},
                "verdict": "Baseline anchor",
                "decision_reason": "Establishes reference score and wall time.",
                "reels": ["reels/seed_0_compare.mp4"],
                "cards": ["cards/seed_0_card.png", "cards/seed_0_filmstrip.png", "cards/summary_pareto.png"],
            },
            {
                "id": "n1_probe",
                "parent": "n0_cem",
                "stage": "Stage 1",
                "title": "Geometry & Autodiff Probe",
                "status": "diagnostic",
                "model": "wm-300m",
                "task": "obstacle",
                "hypothesis": "300M separates detours while 22M contracts indiscriminately.",
                "change": "Run zero-training geometry probes A/B/C.",
                "metrics": {"tiny_fd_cos": 0.999, "detour_margin": 0.032},
                "verdict": "Proceed to GN",
                "decision_reason": "Autodiff matches finite differences; 300M ranks arc_up above straight.",
                "reels": [],
                "cards": ["cards/seed_7_card.png"],
            },
            {
                "id": "n2_adam",
                "parent": "n1_probe",
                "stage": "Stage 2",
                "title": "First-Order Adam (K=8)",
                "status": "parked",
                "model": "wm-300m",
                "task": "obstacle",
                "hypothesis": "Adam converges faster than CEM.",
                "change": "K=8, 20 steps, L2 loss.",
                "metrics": {"final_reward": 0.42, "d_T_cm": 19.5, "rollouts": 400, "time_s": 21.0},
                "verdict": "Park — stalls on obstacle",
                "decision_reason": "Gets trapped behind obstacle; backtrack to second-order curvature.",
                "reels": ["reels/seed_7_compare.mp4"],
                "cards": ["cards/seed_7_filmstrip.png"],
            },
            {
                "id": "n3_gn_arc",
                "parent": "n1_probe",
                "stage": "Stage 2",
                "title": "Damped Gauss-Newton (Arc Init)",
                "status": "promoted",
                "model": "wm-300m",
                "task": "obstacle",
                "hypothesis": "Curvature-aware steps escape flat straight-line saddle.",
                "change": "LM-damped GN + multi-start arc proposals.",
                "metrics": {"final_reward": 0.86, "d_T_cm": 4.8, "rollouts": 600, "time_s": 25.5},
                "verdict": "Promoted — beats CEM 2.4x faster",
                "decision_reason": "Clears obstacle reliably across seeds at 2.4x lower planning time.",
                "reels": ["reels/seed_0_compare.mp4", "reels/seed_7_compare.mp4"],
                "cards": ["cards/seed_0_card.png", "cards/seed_0_card.pdf"],
            },
            {
                "id": "n4_gn_trust",
                "parent": "n3_gn_arc",
                "stage": "Stage 3",
                "title": "Adaptive Trust-Region GN",
                "status": "frontier",
                "model": "wm-300m",
                "task": "obstacle",
                "hypothesis": "Trust-region damping cuts rollouts another 2x.",
                "change": "Adaptive Levenberg-Marquardt lambda schedule.",
                "metrics": {"final_reward": 0.88, "d_T_cm": 4.1, "rollouts": 320, "time_s": 14.2},
                "verdict": "Active frontier",
                "decision_reason": "Pending 10-seed confirmation run.",
                "reels": [],
                "cards": ["cards/summary_pareto.png"],
            },
        ],
    }
    tree_path = exp_dir / "tree.json"
    tree_path.write_text(json.dumps(tree, indent=2), encoding="utf-8")

    subprocess.run(
        [sys.executable, str(BUILD_DASHBOARD), "--tree", str(tree_path), "--out-dir", str(exp_dir)],
        capture_output=True, text=True, check=True,
    )

    md_path = exp_dir / "TREE.md"
    html_path = exp_dir / "dashboard.html"
    assert md_path.exists() and html_path.exists()

    md_text = md_path.read_text(encoding="utf-8")
    assert "```mermaid" in md_text and "flowchart TD" in md_text
    assert "n0_cem" in md_text and "n3_gn_arc" in md_text and "n4_gn_trust" in md_text
    assert "reels/seed_0_compare.mp4" in md_text
    assert "missing on disk" not in md_text  # every attached artifact actually exists!

    html_text = html_path.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>")
    assert "</html>" in html_text
    assert "&lt;H=5&gt;" in html_text  # proper HTML escaping
    assert '<video controls muted loop playsinline preload="metadata" src="./reels/seed_0_compare.mp4">' in html_text
    for nid in ("n0_cem", "n1_probe", "n2_adam", "n3_gn_arc", "n4_gn_trust"):
        assert f'id="card-{nid}"' in html_text
        assert f'data-target="card-{nid}"' in html_text


def test_extract_camera_views_policy_composite() -> None:
    sys.path.insert(0, str(REPO_ROOT / "viz"))
    import render_reel

    # Mimic policy_client.py 2634x1355 composite frame (white 75px header, Goal left, Current right)
    comp = np.zeros((2, 1355, 2634, 3), dtype=np.uint8)
    comp[:, :75, :1280] = 255
    comp[:, 75:1035, 0:640] = (200, 150, 40)    # goal region
    comp[:, 75:1035, 640:1280] = (30, 120, 210) # current region

    curr, goal = render_reel.extract_camera_views(comp, mode="auto")
    assert goal is not None
    assert curr.shape == (2, 960, 640, 3)
    assert goal.shape == (960, 640, 3)
    assert int(goal[10, 10, 0]) == 200
    assert int(curr[0, 10, 10, 2]) == 210


def test_probe_geometry_math_and_offline_plotting(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "planners"))
    import probe_geometry as pg

    # Verify math helpers
    assert abs(pg.cosine_sim(np.array([1.0, 2.0, 0.0]), np.array([2.0, 4.0, 0.0])) - 1.0) < 1e-9
    assert abs(pg.spearman_rank_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-9
    assert abs(pg.spearman_rank_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) + 1.0) < 1e-9

    dirs = pg.fibonacci_sphere_directions(12)
    assert dirs.shape == (12, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-5)

    # Verify scripted ObstacleReach routes integrate start -> goal & bow properly
    start = np.array([0.40, -0.18, 0.90])
    goal = np.array([0.40, 0.18, 0.90])
    routes = pg.build_scripted_routes(start, goal, obstacle_clear_xy_m=0.18, obstacle_clear_z_m=0.20, horizon=5, maxnorm=0.30)
    assert set(routes.keys()) == set(pg.ROUTE_ORDER)
    assert np.allclose(routes["zero"], 0.0)
    for name in ("straight", "arc_left", "arc_right", "arc_up"):
        acts = routes[name]
        assert acts.shape == (5, 3)
        assert np.all(np.linalg.norm(acts, axis=-1) <= 0.30 + 1e-5)
        assert np.allclose(acts.sum(axis=0), goal - start, atol=1e-5)
    # Check detour displacements at midpoint
    mid_left = start + routes["arc_left"][:2].sum(axis=0)
    mid_right = start + routes["arc_right"][:2].sum(axis=0)
    mid_up = start + routes["arc_up"][:2].sum(axis=0)
    assert abs(mid_left[0] - start[0]) > 0.12
    assert np.sign(mid_left[0] - start[0]) == -np.sign(mid_right[0] - start[0])
    assert (mid_up[2] - start[2]) > 0.14

    # Verify offline --plot-only mode with synthetic 22m & 300m probe JSONs
    def _fake_probe_json(size: str, detour_margin: float, foreign_dj: float, tiny_cos: float) -> dict:
        return {
            "size": size,
            "task": "obstacle",
            "seeds": [0],
            "probe_a": [{
                "seed": 0,
                "horizons": {
                    "H1_emb2": {
                        "horizon": 1, "embodiment_id": 2,
                        "cached_vs_uncached": {"abs_J_diff": 1e-6, "max_abs_feat_diff": 1e-5},
                        "autodiff_vs_tiny_fd": {"cos_ad_vs_tiny_fd": tiny_cos},
                        "scale_alignment": [
                            {"scale_m": s, "cos_ad_vs_wm_fd": 0.98 - 2.0 * s, "cos_wm_fd_vs_phys": 0.45 + 3.0 * s,
                             **({"cos_wm_fd_vs_sim_fd": 0.55} if s in (0.02, 0.05) else {})}
                            for s in pg.PROBE_A_SCALES
                        ],
                    },
                    "H5_emb3": {
                        "horizon": 5, "embodiment_id": 3,
                        "cached_vs_uncached": {"abs_J_diff": 2e-6, "max_abs_feat_diff": 2e-5},
                        "autodiff_vs_tiny_fd": {"cos_ad_vs_tiny_fd": tiny_cos - 0.002},
                        "scale_alignment": [
                            {"scale_m": s, "cos_ad_vs_wm_fd": 0.96 - 2.5 * s, "cos_wm_fd_vs_phys": 0.50 + 4.0 * s,
                             **({"cos_wm_fd_vs_sim_fd": 0.62} if s in (0.02, 0.05) else {})}
                            for s in pg.PROBE_A_SCALES
                        ],
                    },
                },
            }],
            "probe_b": [{
                "seed": 0,
                "horizons": [1, 2, 3, 4, 5],
                "radii": [{
                    "radius_m": 0.05, "radius_cm": 5.0,
                    "views": {
                        v: {
                            "mean_dJ_real": [foreign_dj - 0.01 * h for h in range(1, 6)],
                            "mean_dJ_foreign": [foreign_dj * (h / 5.0) for h in range(1, 6)],
                            "goal_specificity": [0.02 * h if detour_margin > 0 else -0.005 * h for h in range(1, 6)],
                        }
                        for v in ("native", "view0", "view1")
                    },
                }],
            }],
            "probe_c": [{
                "seed": 0, "obstacle_class": "CoffeeMachine", "d0_cm": 36.0, "best_phys_route": "arc_up",
                "routes": {
                    "zero": {"d_T_phys_cm": 36.0, "J_realized": {"native": 0.42, "view0": 0.40, "view1": 0.44},
                             "J_term_pred": {"native": 0.43, "view0": 0.41, "view1": 0.45}},
                    "straight": {"d_T_phys_cm": 24.0, "J_realized": {"native": 0.35, "view0": 0.33, "view1": 0.37},
                                 "J_term_pred": {"native": 0.34, "view0": 0.32, "view1": 0.36}},
                    "arc_left": {"d_T_phys_cm": 8.0, "J_realized": {"native": 0.25, "view0": 0.24, "view1": 0.26},
                                 "J_term_pred": {"native": 0.34 - detour_margin * 0.5, "view0": 0.31, "view1": 0.35}},
                    "arc_right": {"d_T_phys_cm": 12.0, "J_realized": {"native": 0.28, "view0": 0.27, "view1": 0.29},
                                  "J_term_pred": {"native": 0.34 - detour_margin * 0.2, "view0": 0.33, "view1": 0.35}},
                    "arc_up": {"d_T_phys_cm": 3.5, "J_realized": {"native": 0.19, "view0": 0.18, "view1": 0.20},
                               "J_term_pred": {"native": 0.34 - detour_margin, "view0": 0.32 - detour_margin, "view1": 0.36 - detour_margin * 0.8}},
                },
                "summary": {
                    v: {
                        "wm_prefers_detour_over_straight": detour_margin > 0,
                        "detour_margin_vs_straight": detour_margin,
                        "spearman_pred_vs_phys": 0.9 if detour_margin > 0 else -0.2,
                    }
                    for v in ("native", "view0", "view1")
                },
            }],
        }

    p22 = tmp_path / "probe_22m.json"
    p300 = tmp_path / "probe_300m.json"
    p22.write_text(json.dumps(_fake_probe_json("22m", detour_margin=-0.015, foreign_dj=-0.03, tiny_cos=0.995)), encoding="utf-8")
    p300.write_text(json.dumps(_fake_probe_json("300m", detour_margin=+0.055, foreign_dj=-0.004, tiny_cos=0.999)), encoding="utf-8")

    probe_out = tmp_path / "probe_cards"
    subprocess.run(
        [sys.executable, str(PROBE_GEOMETRY), "--plot-only", str(p22), str(p300), "--out-dir", str(probe_out)],
        capture_output=True, text=True, check=True,
    )
    for fname in ("probe_card_22m.png", "probe_card_300m.png", "probe_card.png"):
        fp = probe_out / fname
        assert fp.exists() and fp.stat().st_size > 4096
        with Image.open(fp) as im:
            assert im.width >= 1200 and im.height >= 400
