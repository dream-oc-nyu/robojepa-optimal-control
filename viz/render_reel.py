"""Side-by-side episode video & trajectory card builder for RoboJEPA planner studies.

Reads closed-loop run folders written by ``scripts/run_task.sh`` (``<task_dir>/<tag>/``):
  - ``ep_ts<seed>_0.mp4``      episode rollout video
  - ``ep_ts<seed>_0.npz``      poses, joints, env_rewards, env_info_<task>_*
  - ``plan_log.jsonl``         per-step planner calls (seconds, rollouts, backwards, J_exec, action, ...)

Produces four visual artifacts under ``<out_dir>``:
  A. ``reels/seed_<S>_compare.mp4``      synchronized side-by-side comparison video with HUD
  B. ``cards/seed_<S>_filmstrip.png``    t=0 / t=mid / t=final contact sheet across all planners
  C. ``cards/seed_<S>_card.{png,pdf}``   2x2 trajectory & diagnostics card (XY, XZ, d_t, J_exec)
  D. ``cards/summary_pareto.{png,pdf}``  aggregate quality vs time & rollouts (log-x) across seeds

Usage:
    python viz/render_reel.py \\
        --task-dir <OUT/task> \\
        --tags cem,adam,lbfgs \\
        --labels "CEM (1024),Adam,L-BFGS" \\
        --seeds 0,1,2 \\
        --out-dir <out> \\
        [--metric final|ncr]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

# ── Visual Theme (Warm Editorial + Dark Cinema HUD) ─────────────────────────────────────────────────────

PALETTE = [
    "#2563EB",  # Cobalt Blue (e.g. CEM baseline)
    "#DC5842",  # Terracotta Coral (e.g. Adam / L-BFGS)
    "#059669",  # Emerald Teal (e.g. GN / Promoted)
    "#D97706",  # Warm Amber
    "#7C3AED",  # Violet
    "#DB2777",  # Rose
    "#0891B2",  # Cyan
    "#65A30D",  # Olive
]

HUD_BG = (15, 23, 42)         # #0F172A deep slate
HUD_PANEL = (30, 41, 59)      # #1E293B slate card
HUD_BORDER = (51, 65, 85)     # #334155 divider
HUD_TEXT = (248, 250, 252)    # #F8FAFC primary ink
HUD_MUTED = (148, 163, 184)   # #94A3B8 muted label
HUD_TRACK = (51, 65, 85)      # progress bar track
HUD_GOLD = (245, 158, 11)     # goal accent

CARD_BG = "#FAF9F6"
AX_BG = "#FFFFFF"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
INK_DARK = "#0F172A"
INK_MUTED = "#475569"
GOAL_GOLD = "#D97706"

TASK_PREFIXES = (
    "env_info_reach_",
    "env_info_object_push_",
    "env_info_object_reach_",
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    """Resolve a crisp TrueType font across Linux hosts / pods, falling back safely."""
    if mono:
        names = ["DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"] if bold else ["DejaVuSansMono.ttf"]
    elif bold:
        names = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
    else:
        names = ["DejaVuSans.ttf"]

    search_dirs = [
        os.path.join(matplotlib.get_data_path(), "fonts", "ttf"),
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
        "/usr/share/fonts/TTF",
    ]
    for d in search_dirs:
        for name in names:
            candidate = os.path.join(d, name)
            if os.path.exists(candidate):
                try:
                    return ImageFont.truetype(candidate, size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


# ── Episode Data Model & Loading ────────────────────────────────────────────────────────────────────────


@dataclass
class EpisodeData:
    tag: str
    label: str
    seed: int
    color: str
    npz_path: str
    mp4_path: str | None
    task_prefix: str
    n_steps: int
    d0_m: float
    dist_cm: np.ndarray            # length T+1: [d0_cm, d1_cm, ..., dT_cm]
    rewards: np.ndarray            # length T: [r1, ..., rT]
    reward_series: np.ndarray      # length T+1: [0.0, r1, ..., rT]
    ee_traj: np.ndarray            # shape (M, 3), ideally M == T+1 (t=0..T)
    goal_pose: np.ndarray | None   # shape (3,) or None
    obj_traj: np.ndarray | None = None
    obj_goal: np.ndarray | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    cum_rollouts: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=int))
    cum_backwards: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=int))
    cum_seconds: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=float))
    j_exec: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    actions: list[np.ndarray] = field(default_factory=list)  # list of (H_t, 3)

    @property
    def total_rollouts(self) -> int:
        return int(self.cum_rollouts[-1]) if len(self.cum_rollouts) else 0

    @property
    def total_backwards(self) -> int:
        return int(self.cum_backwards[-1]) if len(self.cum_backwards) else 0

    @property
    def total_seconds(self) -> float:
        return float(self.cum_seconds[-1]) if len(self.cum_seconds) else 0.0

    @property
    def final_reward(self) -> float:
        return float(self.rewards[-1]) if len(self.rewards) else 0.0

    @property
    def ncr(self) -> float:
        return float(self.rewards.mean()) if len(self.rewards) else 0.0

    @property
    def final_dist_cm(self) -> float:
        return float(self.dist_cm[-1]) if len(self.dist_cm) else float("nan")

    def score(self, metric: str) -> float:
        return self.final_reward if metric == "final" else self.ncr


def _find_seed_files(task_dir: str, tag: str, seed: int) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """Locate ep_ts<seed>_0.npz, ep_ts<seed>_0.mp4, and plan_log calls for tag (supports 'a+b' pooling)."""
    npz_path = None
    mp4_path = None
    calls: list[dict[str, Any]] = []

    for sub in tag.split("+"):
        d = os.path.join(task_dir, sub)
        cand_npz = os.path.join(d, f"ep_ts{seed}_0.npz")
        if os.path.exists(cand_npz):
            npz_path = cand_npz
            cand_mp4 = os.path.join(d, f"ep_ts{seed}_0.mp4")
            if os.path.exists(cand_mp4):
                mp4_path = cand_mp4
            log_path = os.path.join(d, "plan_log.jsonl")
            if os.path.exists(log_path):
                all_lines = []
                with open(log_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        if rec.get("seed") == seed:
                            all_lines.append(rec)
                starts = [i for i, c in enumerate(all_lines) if c.get("global_step") == 0]
                calls = all_lines[starts[-1] :] if starts else all_lines
            break
    return npz_path, mp4_path, calls


def load_episode(task_dir: str, tag: str, label: str, seed: int, color: str) -> EpisodeData | None:
    npz_path, mp4_path, calls = _find_seed_files(task_dir, tag, seed)
    if npz_path is None:
        return None

    z = np.load(npz_path, allow_pickle=True)
    files = set(z.files)
    prefix = next((p for p in TASK_PREFIXES if p + "reward" in files), "env_info_reach_")

    if prefix + "reward" in files:
        rewards = np.asarray(z[prefix + "reward"], dtype=np.float64).reshape(-1)
    elif "env_rewards" in files:
        rewards = np.asarray(z["env_rewards"], dtype=np.float64).reshape(-1)
    else:
        rewards = np.zeros(0, dtype=np.float64)

    n_steps = len(rewards)

    if prefix + "distance_to_goal" in files:
        dist_m = np.asarray(z[prefix + "distance_to_goal"], dtype=np.float64).reshape(-1)
    else:
        dist_m = np.zeros(n_steps, dtype=np.float64)

    # Parse poses: policy_client.py stores [goal_pose, init_pose, step_1_pose, ..., step_T_pose] -> len == T + 2
    goal_pose: np.ndarray | None = None
    if "poses" in files:
        poses = np.asarray(z["poses"], dtype=np.float64)
        if poses.ndim == 2 and poses.shape[1] >= 3:
            if len(poses) == n_steps + 2:
                goal_pose = poses[0, :3].copy()
                ee_traj = poses[1:, :3].copy()
            else:
                ee_traj = poses[:, :3].copy()
        else:
            ee_traj = np.zeros((n_steps + 1, 3), dtype=np.float64)
    else:
        ee_traj = np.zeros((n_steps + 1, 3), dtype=np.float64)

    # Optional object trajectory for ObjectPush
    obj_traj = None
    obj_goal = None
    if all(f"env_info_object_push_obj_{ax}" in files for ax in ("x", "y", "z")):
        ox = np.asarray(z["env_info_object_push_obj_x"], dtype=np.float64)
        oy = np.asarray(z["env_info_object_push_obj_y"], dtype=np.float64)
        oz = np.asarray(z["env_info_object_push_obj_z"], dtype=np.float64)
        obj_traj = np.stack([ox, oy, oz], axis=-1)
        if all(f"env_info_object_push_start_{ax}" in files for ax in ("x", "y", "z")):
            s0 = np.array([
                float(z["env_info_object_push_start_x"][0]),
                float(z["env_info_object_push_start_y"][0]),
                float(z["env_info_object_push_start_z"][0]),
            ])
            obj_traj = np.vstack([s0[None, :], obj_traj])
        if all(f"env_info_object_push_goal_{ax}" in files for ax in ("x", "y", "z")):
            obj_goal = np.array([
                float(z["env_info_object_push_goal_x"][0]),
                float(z["env_info_object_push_goal_y"][0]),
                float(z["env_info_object_push_goal_z"][0]),
            ])

    # Recover initial distance d0 (m)
    if prefix + "d0" in files and len(z[prefix + "d0"]) > 0:
        d0_m = float(z[prefix + "d0"][0])
    elif goal_pose is not None and len(ee_traj) > 0 and prefix == "env_info_reach_":
        d0_m = float(np.linalg.norm(ee_traj[0] - goal_pose))
    elif len(dist_m) > 0 and len(rewards) > 0:
        recovered = None
        for d_val, r_val in zip(dist_m, rewards):
            if 0.01 < r_val < 0.999 and d_val > 0:
                recovered = float(d_val / (1.0 - r_val))
                break
        d0_m = recovered if recovered is not None else float(dist_m[0])
    else:
        d0_m = 0.0

    dist_cm = np.concatenate([[d0_m * 100.0], dist_m * 100.0])
    reward_series = np.concatenate([[0.0], rewards])

    # Parse planning log calls
    cum_rollouts = [0]
    cum_backwards = [0]
    cum_seconds = [0.0]
    j_exec_list: list[float] = []
    actions_list: list[np.ndarray] = []

    for c in calls:
        cum_rollouts.append(cum_rollouts[-1] + int(c.get("rollouts", 0)))
        cum_backwards.append(cum_backwards[-1] + int(c.get("backwards", 0)))
        cum_seconds.append(cum_seconds[-1] + float(c.get("seconds", 0.0)))
        j_exec_list.append(float(c.get("J_exec", float("nan"))))
        act = c.get("action")
        if act is not None:
            arr = np.asarray(act, dtype=np.float64).reshape(-1)
            if len(arr) >= 3 and len(arr) % 3 == 0:
                actions_list.append(arr.reshape(-1, 3))
            else:
                actions_list.append(np.zeros((0, 3), dtype=np.float64))
        else:
            actions_list.append(np.zeros((0, 3), dtype=np.float64))

    return EpisodeData(
        tag=tag,
        label=label,
        seed=seed,
        color=color,
        npz_path=npz_path,
        mp4_path=mp4_path,
        task_prefix=prefix,
        n_steps=n_steps,
        d0_m=d0_m,
        dist_cm=dist_cm,
        rewards=rewards,
        reward_series=reward_series,
        ee_traj=ee_traj,
        goal_pose=goal_pose,
        obj_traj=obj_traj,
        obj_goal=obj_goal,
        calls=calls,
        cum_rollouts=np.asarray(cum_rollouts, dtype=np.int64),
        cum_backwards=np.asarray(cum_backwards, dtype=np.int64),
        cum_seconds=np.asarray(cum_seconds, dtype=np.float64),
        j_exec=np.asarray(j_exec_list, dtype=np.float64),
        actions=actions_list,
    )


def discover_seeds(task_dir: str, tags: list[str]) -> list[int]:
    seeds: set[int] = set()
    for tag in tags:
        for sub in tag.split("+"):
            for f in glob.glob(os.path.join(task_dir, sub, "ep_ts*_0.npz")):
                base = os.path.basename(f)
                try:
                    seeds.add(int(base[5:-6]))
                except ValueError:
                    continue
    return sorted(seeds)


# ── FFmpeg Video Decoding / Encoding (Zero OpenCV / MoviePy Dependencies) ───────────────────────────────


def probe_video(mp4_path: str) -> tuple[int, int, float]:
    """Return (width, height, fps) using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json",
        mp4_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {mp4_path}")
    s = streams[0]
    w, h = int(s["width"]), int(s["height"])
    rate_str = s.get("r_frame_rate", "4/1")
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / max(float(den), 1e-6)
    else:
        fps = float(rate_str)
    return w, h, fps


def decode_video_rgb(mp4_path: str) -> tuple[np.ndarray, float]:
    """Decode an MP4 to a uint8 array of shape (N, H, W, 3) via ffmpeg rawvideo pipe."""
    w, h, fps = probe_video(mp4_path)
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", mp4_path,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(res.stdout, dtype=np.uint8)
    frame_bytes = w * h * 3
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"Decoded 0 frames from {mp4_path}")
    frames = raw[: n_frames * frame_bytes].reshape((n_frames, h, w, 3)).copy()
    return frames, fps


def extract_camera_views(frames: np.ndarray, mode: str = "auto") -> tuple[np.ndarray, np.ndarray | None]:
    """Detect policy_client.py composite dashboard video and extract clean Current + Goal camera stacks.

    policy_client.py places a 75px white header above a (960, 1280) camera grid (left 640px = Goal,
    right 640px = Current, two 480x640 cameras stacked vertically) inside a ~2634x1355 canvas.
    For regular/raw camera videos, returns ``(frames, None)`` unchanged.
    """
    _, h, w, _ = frames.shape
    is_policy_composite = (
        w >= 1800
        and h >= 1200
        and float(frames[0, :20, 800:1200].mean()) > 235.0
    )
    if mode == "crop" or (mode == "auto" and is_policy_composite):
        y0 = 75
        cam_h = 960 if (y0 + 960) <= h else min(480, h - y0)
        if cam_h > 0 and w >= 1280:
            goal_frame = frames[0, y0 : y0 + cam_h, 0:640].copy()
            curr_frames = frames[:, y0 : y0 + cam_h, 640:1280].copy()
            return curr_frames, goal_frame
    return frames, None


def encode_video_rgb(frames: list[np.ndarray], out_mp4: str, fps: float = 4.0) -> None:
    """Encode RGB uint8 frames to H.264 yuv420p MP4 with faststart via ffmpeg pipe."""
    if not frames:
        raise ValueError("Cannot encode an empty frame sequence")
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    h, w, c = frames[0].shape
    assert c == 3, f"Expected RGB frames, got {frames[0].shape}"
    # Ensure even dimensions for yuv420p
    pad_h = h % 2
    pad_w = w % 2
    out_h, out_w = h + pad_h, w + pad_w

    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{fps:.3f}",
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            if pad_h or pad_w:
                padded = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                padded[:h, :w] = fr
                proc.stdin.write(padded.tobytes())
            else:
                proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg encoding failed (code {ret}): {stderr}")
    except Exception:
        proc.kill()
        raise


# ── Output A: Synchronized Side-by-Side Comparison MP4 ──────────────────────────────────────────────────


def _placeholder_frames(n_frames: int, width: int = 320, height: int = 240, label: str = "No MP4") -> np.ndarray:
    img = Image.new("RGB", (width, height), HUD_PANEL)
    draw = ImageDraw.Draw(img)
    font = _load_font(16, bold=True)
    draw.text((20, height // 2 - 10), label, fill=HUD_MUTED, font=font)
    arr = np.asarray(img, dtype=np.uint8)
    return np.repeat(arr[None, ...], max(1, n_frames), axis=0)


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _frame_to_step_index(frame_idx: int, n_frames: int, n_steps: int) -> int:
    """Map video frame index onto episode step t in [0, n_steps]."""
    if n_steps <= 0:
        return 0
    if n_frames == n_steps + 1:
        return min(frame_idx, n_steps)
    if n_frames == n_steps:
        return min(frame_idx + 1, n_steps)
    if n_frames <= 1:
        return n_steps
    frac = min(frame_idx, n_frames - 1) / float(n_frames - 1)
    return int(round(frac * n_steps))


def render_comparison_video(
    episodes: list[EpisodeData],
    decoded_videos: list[np.ndarray],
    goal_frame: np.ndarray | None,
    out_mp4: str,
    metric: str = "final",
    fps: float = 4.0,
    panel_width: int = 380,
) -> None:
    """Compose synchronized side-by-side MP4 with dark-slate telemetry HUD."""
    n_planners = len(episodes)
    max_frames = max(len(v) for v in decoded_videos)
    max_steps = max((ep.n_steps for ep in episodes), default=1)

    # Uniform viewport size based on first video's aspect ratio
    src_h, src_w = decoded_videos[0].shape[1], decoded_videos[0].shape[2]
    vp_w = panel_width
    vp_h = max(160, int(round(vp_w * (src_h / float(src_w)))))
    vp_h += vp_h % 2

    top_bar_h = 46
    header_h = 56
    footer_h = 114
    pad = 12
    gap = 10

    include_goal = goal_frame is not None
    n_cols = n_planners + (1 if include_goal else 0)
    canvas_w = pad * 2 + n_cols * vp_w + (n_cols - 1) * gap
    canvas_h = top_bar_h + pad + header_h + vp_h + footer_h + pad
    canvas_w += canvas_w % 2
    canvas_h += canvas_h % 2

    # Fonts
    f_title = _load_font(17, bold=True)
    f_sub = _load_font(13, bold=False)
    f_label = _load_font(15, bold=True)
    f_badge = _load_font(11, bold=True)
    f_metric = _load_font(13, bold=True)
    f_mono = _load_font(12, mono=True)
    f_small = _load_font(11, mono=True)

    # Identify best planner by target metric for badge highlighting
    scores = [ep.score(metric) for ep in episodes]
    best_idx = int(np.argmax(scores)) if scores else -1

    # Pre-resize goal panel if present
    goal_pil = None
    if goal_frame is not None:
        goal_pil = Image.fromarray(goal_frame).resize((vp_w, vp_h), Image.Resampling.LANCZOS)

    # Pre-resize planner frames
    resized_videos: list[list[Image.Image]] = []
    for vid in decoded_videos:
        resized_videos.append([
            Image.fromarray(fr).resize((vp_w, vp_h), Image.Resampling.LANCZOS)
            for fr in vid
        ])

    seed = episodes[0].seed
    metric_label = "Final Reward" if metric == "final" else "NCR"
    composed: list[np.ndarray] = []

    for f_idx in range(max_frames):
        canvas = Image.new("RGB", (canvas_w, canvas_h), HUD_BG)
        draw = ImageDraw.Draw(canvas)

        # Global top bar
        draw.rectangle([0, 0, canvas_w, top_bar_h], fill=(11, 17, 32))
        draw.line([(0, top_bar_h - 1), (canvas_w, top_bar_h - 1)], fill=HUD_BORDER, width=1)
        draw.text(
            (pad + 4, 12),
            f"Seed {seed}   |   Side-by-Side Planner Comparison   ({metric_label})",
            fill=HUD_TEXT,
            font=f_title,
        )
        global_t = _frame_to_step_index(f_idx, max_frames, max_steps)
        step_pill = f"Step {global_t:02d} / {max_steps:02d}"
        bbox = draw.textbbox((0, 0), step_pill, font=f_metric)
        pill_w = (bbox[2] - bbox[0]) + 22
        px0 = canvas_w - pad - pill_w
        _draw_rounded_rect(draw, (px0, 9, px0 + pill_w, 37), radius=8, fill=HUD_PANEL, outline=HUD_BORDER)
        draw.text((px0 + 11, 15), step_pill, fill=HUD_TEXT, font=f_metric)

        col_idx = 0
        y0 = top_bar_h + pad

        # Optional Goal reference column (extracted from policy_client composite)
        if include_goal and goal_pil is not None:
            x0 = pad + col_idx * (vp_w + gap)
            _draw_rounded_rect(
                draw,
                (x0, y0, x0 + vp_w, y0 + header_h + vp_h + footer_h),
                radius=8,
                fill=HUD_PANEL,
                outline=HUD_GOLD,
                width=2,
            )
            draw.rectangle([x0 + 1, y0 + 1, x0 + vp_w - 1, y0 + 5], fill=HUD_GOLD)
            draw.text((x0 + 12, y0 + 12), "GOAL TARGET", fill=HUD_GOLD, font=f_label)
            draw.text((x0 + 12, y0 + 33), "Reference state (shared)", fill=HUD_MUTED, font=f_sub)
            canvas.paste(goal_pil, (x0, y0 + header_h))
            fy = y0 + header_h + vp_h + 12
            d0_cm = episodes[0].d0_m * 100.0
            draw.text((x0 + 12, fy), f"Initial separation d_0: {d0_cm:.1f} cm", fill=HUD_TEXT, font=f_metric)
            draw.text((x0 + 12, fy + 26), "All planners start from identical", fill=HUD_MUTED, font=f_small)
            draw.text((x0 + 12, fy + 44), "init state and pursue this target.", fill=HUD_MUTED, font=f_small)
            col_idx += 1

        # Planner panels
        for p_idx, ep in enumerate(episodes):
            x0 = pad + col_idx * (vp_w + gap)
            col_idx += 1
            accent = _hex_to_rgb(ep.color)
            vid_frames = resized_videos[p_idx]
            holding = f_idx >= len(vid_frames)
            actual_f = min(f_idx, len(vid_frames) - 1)
            step_t = _frame_to_step_index(actual_f, len(vid_frames), ep.n_steps)

            # Card container
            border_col = accent if p_idx == best_idx and step_t == ep.n_steps else HUD_BORDER
            _draw_rounded_rect(
                draw,
                (x0, y0, x0 + vp_w, y0 + header_h + vp_h + footer_h),
                radius=8,
                fill=HUD_PANEL,
                outline=border_col,
                width=2 if p_idx == best_idx else 1,
            )
            # Colored top accent strip
            draw.rectangle([x0 + 2, y0 + 1, x0 + vp_w - 2, y0 + 6], fill=accent)

            # Header: label + step + badge
            draw.text((x0 + 12, y0 + 12), ep.label, fill=HUD_TEXT, font=f_label)
            step_str = f"Step {step_t}/{ep.n_steps}" + (" (HOLD)" if holding else "")
            sb = draw.textbbox((0, 0), step_str, font=f_small)
            draw.text((x0 + vp_w - 12 - (sb[2] - sb[0]), y0 + 15), step_str, fill=HUD_MUTED, font=f_small)

            # Sub-badge pill (tag + BEST indicator if winner)
            badge_txt = f"{ep.tag}  ·  BEST" if p_idx == best_idx else ep.tag
            bb = draw.textbbox((0, 0), badge_txt, font=f_badge)
            bw = min(vp_w - 24, (bb[2] - bb[0]) + 14)
            _draw_rounded_rect(draw, (x0 + 12, y0 + 34, x0 + 12 + bw, y0 + 50), radius=4, fill=accent)
            draw.text((x0 + 19, y0 + 35), badge_txt, fill=(255, 255, 255), font=f_badge)

            # Video viewport
            canvas.paste(vid_frames[actual_f], (x0, y0 + header_h))

            # Footer HUD
            fy = y0 + header_h + vp_h + 10
            d0_cm = ep.dist_cm[0]
            dt_cm = ep.dist_cm[min(step_t, len(ep.dist_cm) - 1)]
            rew_t = float(ep.reward_series[min(step_t, len(ep.reward_series) - 1)])
            pct = max(0.0, min(100.0, rew_t * 100.0))

            # Row 1: Distance + Reward %
            dist_txt = f"d: {d0_cm:.1f} -> {dt_cm:.1f} cm"
            pct_txt = f"{pct:5.1f}%"
            draw.text((x0 + 12, fy), dist_txt, fill=HUD_TEXT, font=f_metric)
            pb = draw.textbbox((0, 0), pct_txt, font=f_metric)
            draw.text((x0 + vp_w - 12 - (pb[2] - pb[0]), fy), pct_txt, fill=accent, font=f_metric)

            # Row 2: Progress bar
            bar_y0 = fy + 22
            bar_y1 = bar_y0 + 11
            bar_x0 = x0 + 12
            bar_x1 = x0 + vp_w - 12
            _draw_rounded_rect(draw, (bar_x0, bar_y0, bar_x1, bar_y1), radius=5, fill=HUD_TRACK)
            fill_w = int(round((bar_x1 - bar_x0) * max(0.0, min(1.0, rew_t))))
            if fill_w >= 4:
                _draw_rounded_rect(draw, (bar_x0, bar_y0, bar_x0 + fill_w, bar_y1), radius=5, fill=accent)

            # Row 3: Rollouts & Planning Time
            c_idx = min(step_t, len(ep.cum_rollouts) - 1)
            r_so_far = int(ep.cum_rollouts[c_idx])
            b_so_far = int(ep.cum_backwards[c_idx])
            t_so_far = float(ep.cum_seconds[c_idx])
            row3 = f"Rollouts: {r_so_far:,}   |   Time: {t_so_far:.1f}s"
            draw.text((x0 + 12, fy + 44), row3, fill=HUD_TEXT, font=f_mono)

            # Row 4: Model predicted cost J_exec & backwards
            if step_t >= 1 and (step_t - 1) < len(ep.j_exec) and np.isfinite(ep.j_exec[step_t - 1]):
                j_txt = f"J_exec: {ep.j_exec[step_t - 1]:.4f}"
            else:
                j_txt = "J_exec: —"
            if b_so_far > 0:
                j_txt += f"   |   Bwd: {b_so_far:,}"
            else:
                j_txt += f"   |   {metric_label[:3].upper()}: {ep.score(metric):.3f}"
            draw.text((x0 + 12, fy + 66), j_txt, fill=HUD_MUTED, font=f_mono)

        composed.append(np.asarray(canvas, dtype=np.uint8))

    encode_video_rgb(composed, out_mp4, fps=fps)


# ── Output B: Filmstrip Key-Frame Contact Sheet ─────────────────────────────────────────────────────────


def render_filmstrip(
    episodes: list[EpisodeData],
    decoded_videos: list[np.ndarray],
    goal_frame: np.ndarray | None,
    out_png: str,
    metric: str = "final",
    tile_width: int = 340,
) -> None:
    """Render a crisp t=0, t=mid, t=final key-frame contact sheet across all planners."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    src_h, src_w = decoded_videos[0].shape[1], decoded_videos[0].shape[2]
    tw = tile_width
    th = max(140, int(round(tw * (src_h / float(src_w)))))

    sidebar_w = 240
    pad = 16
    gap = 12
    title_h = 54
    col_hdr_h = 30
    row_pad = 10

    include_goal = goal_frame is not None
    col_titles = (["Goal Target"] if include_goal else []) + ["t = 0 (Start)", "t = mid", "t = final"]
    n_img_cols = len(col_titles)

    canvas_w = pad * 2 + sidebar_w + gap + n_img_cols * tw + (n_img_cols - 1) * gap
    row_h = th + row_pad * 2
    canvas_h = title_h + col_hdr_h + len(episodes) * row_h + max(0, len(episodes) - 1) * gap + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_col = _load_font(14, bold=True)
    f_name = _load_font(16, bold=True)
    f_stat = _load_font(13, bold=False)
    f_mono = _load_font(12, mono=True)
    f_pill = _load_font(12, bold=True)

    seed = episodes[0].seed
    metric_name = "Final Reward" if metric == "final" else "NCR"
    scores = [ep.score(metric) for ep in episodes]
    best_idx = int(np.argmax(scores)) if scores else -1

    # Header bar
    draw.rectangle([0, 0, canvas_w, title_h], fill=HUD_BG)
    draw.text(
        (pad, 15),
        f"Seed {seed} — Key-Frame Filmstrip (Start / Mid / Final)  ·  Scored by {metric_name}",
        fill=HUD_TEXT,
        font=f_title,
    )

    # Column titles
    y_hdr = title_h + 6
    draw.text((pad + 10, y_hdr), "Planner & Outcome", fill=(71, 85, 105), font=f_col)
    for c_i, c_title in enumerate(col_titles):
        cx = pad + sidebar_w + gap + c_i * (tw + gap)
        draw.text((cx + 4, y_hdr), c_title, fill=(15, 23, 42), font=f_col)

    goal_pil = (
        Image.fromarray(goal_frame).resize((tw, th), Image.Resampling.LANCZOS)
        if goal_frame is not None
        else None
    )

    for r_i, (ep, vid) in enumerate(zip(episodes, decoded_videos)):
        ry = title_h + col_hdr_h + r_i * (row_h + gap)
        accent = _hex_to_rgb(ep.color)

        # Row background card
        _draw_rounded_rect(
            draw,
            (pad, ry, canvas_w - pad, ry + row_h),
            radius=10,
            fill=(255, 255, 255),
            outline=accent if r_i == best_idx else (203, 213, 225),
            width=2 if r_i == best_idx else 1,
        )
        # Left colored accent strip
        draw.rectangle([pad + 1, ry + 8, pad + 7, ry + row_h - 8], fill=accent)

        # Sidebar metadata
        sx = pad + 18
        sy = ry + 14
        draw.text((sx, sy), ep.label, fill=(15, 23, 42), font=f_name)
        tag_str = f"{ep.tag}" + ("  ★ BEST" if r_i == best_idx else "")
        draw.text((sx, sy + 24), tag_str, fill=accent, font=f_pill)
        draw.text((sx, sy + 50), f"d: {ep.dist_cm[0]:.1f} -> {ep.final_dist_cm:.1f} cm", fill=(15, 23, 42), font=f_stat)
        draw.text((sx, sy + 72), f"{metric_name}: {ep.score(metric):.3f}", fill=(15, 23, 42), font=f_stat)
        draw.text((sx, sy + 94), f"Rollouts: {ep.total_rollouts:,}", fill=(71, 85, 105), font=f_mono)
        draw.text((sx, sy + 114), f"Time: {ep.total_seconds:.1f}s", fill=(71, 85, 105), font=f_mono)
        if len(ep.j_exec):
            draw.text((sx, sy + 134), f"J_T: {ep.j_exec[-1]:.4f}", fill=(71, 85, 105), font=f_mono)

        # Frame indices: t=0, t=mid, t=final
        nf = len(vid)
        f_idxs = [0, nf // 2, nf - 1]
        col_offset = 0

        if include_goal and goal_pil is not None:
            gx = pad + sidebar_w + gap
            gy = ry + row_pad
            canvas.paste(goal_pil, (gx, gy))
            draw.rectangle([gx, gy, gx + tw, gy + th], outline=HUD_GOLD, width=2)
            _draw_rounded_rect(draw, (gx + 8, gy + 8, gx + 102, gy + 30), radius=5, fill=(15, 23, 42))
            draw.text((gx + 14, gy + 11), "GOAL TARGET", fill=HUD_GOLD, font=f_pill)
            col_offset = 1

        for k_i, fi in enumerate(f_idxs):
            tx = pad + sidebar_w + gap + (col_offset + k_i) * (tw + gap)
            ty = ry + row_pad
            tile = Image.fromarray(vid[fi]).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(tile, (tx, ty))
            draw.rectangle([tx, ty, tx + tw, ty + th], outline=(203, 213, 225), width=1)

            step_t = _frame_to_step_index(fi, nf, ep.n_steps)
            dt_cm = ep.dist_cm[min(step_t, len(ep.dist_cm) - 1)]
            rt = ep.reward_series[min(step_t, len(ep.reward_series) - 1)]
            pill = f"t={step_t}/{ep.n_steps} · {dt_cm:.1f}cm · {100.0 * rt:.0f}%"
            pb = draw.textbbox((0, 0), pill, font=f_pill)
            pw = (pb[2] - pb[0]) + 16
            _draw_rounded_rect(draw, (tx + 8, ty + 8, tx + 8 + pw, ty + 30), radius=5, fill=(15, 23, 42))
            draw.text((tx + 16, ty + 11), pill, fill=(248, 250, 252), font=f_pill)

    canvas.save(out_png, dpi=(200, 200))


# ── Output C: Annotated Trajectory & Diagnostics Card (2x2 Matplotlib) ──────────────────────────────────


def _estimate_base_to_world_yaw(ep: EpisodeData) -> float:
    """Estimate planar Z-yaw aligning base-frame planned actions with world-frame poses.

    RoboCasa's mobile base sits flat on the kitchen floor (pure Z rotation), so executed
    ``d_world[:2]`` matches ``R_z(theta) @ action_base[:2]``. Falls back to 0 when
    motion is negligible or unaligned.
    """
    if len(ep.ee_traj) < 2 or not ep.actions:
        return 0.0
    dot_sum = 0.0
    cross_sum = 0.0
    valid = 0
    n_pairs = min(len(ep.ee_traj) - 1, len(ep.actions))
    for t in range(n_pairs):
        if len(ep.actions[t]) == 0:
            continue
        a_xy = ep.actions[t][0, :2]
        d_xy = ep.ee_traj[t + 1, :2] - ep.ee_traj[t, :2]
        if np.linalg.norm(a_xy) < 5e-3 or np.linalg.norm(d_xy) < 5e-3:
            continue
        dot_sum += float(a_xy[0] * d_xy[0] + a_xy[1] * d_xy[1])
        cross_sum += float(a_xy[0] * d_xy[1] - a_xy[1] * d_xy[0])
        valid += 1
    if valid == 0 or math.hypot(dot_sum, cross_sum) < 1e-6:
        return 0.0
    theta = math.atan2(cross_sum, dot_sum)
    # Check consistency
    c, s = math.cos(theta), math.sin(theta)
    cos_vals = []
    for t in range(n_pairs):
        if len(ep.actions[t]) == 0:
            continue
        a_xy = ep.actions[t][0, :2]
        d_xy = ep.ee_traj[t + 1, :2] - ep.ee_traj[t, :2]
        na, nd = float(np.linalg.norm(a_xy)), float(np.linalg.norm(d_xy))
        if na < 5e-3 or nd < 5e-3:
            continue
        rot_a = np.array([c * a_xy[0] - s * a_xy[1], s * a_xy[0] + c * a_xy[1]])
        cos_vals.append(float(np.dot(rot_a, d_xy) / (na * nd)))
    if cos_vals and float(np.mean(cos_vals)) > 0.65:
        return theta
    return 0.0


def _rotate_actions_to_world(actions_h3: np.ndarray, yaw: float) -> np.ndarray:
    if abs(yaw) < 1e-6 or len(actions_h3) == 0:
        return actions_h3
    c, s = math.cos(yaw), math.sin(yaw)
    out = actions_h3.copy()
    out[:, 0] = c * actions_h3[:, 0] - s * actions_h3[:, 1]
    out[:, 1] = s * actions_h3[:, 0] + c * actions_h3[:, 1]
    return out


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(AX_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors=INK_MUTED, labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)


def _stagger_y_positions(values: list[float], min_gap: float) -> list[float]:
    """Spread right-edge annotation y-coordinates cleanly so text labels never overlap."""
    if len(values) <= 1 or min_gap <= 0:
        return list(values)
    order = np.argsort(values)
    placed = [float(values[i]) for i in order]
    for i in range(1, len(placed)):
        if placed[i] - placed[i - 1] < min_gap:
            placed[i] = placed[i - 1] + min_gap
    out = [0.0] * len(values)
    for rank, orig_idx in enumerate(order):
        out[orig_idx] = placed[rank]
    return out


def render_trajectory_card(
    episodes: list[EpisodeData],
    out_png: str,
    out_pdf: str | None = None,
    metric: str = "final",
) -> None:
    """Render publication-grade 2x2 trajectory & diagnostics figure (XY, XZ, d_t, J_exec)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": SPINE_COLOR,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), facecolor=CARD_BG)
    ax_xy, ax_xz = axes[0, 0], axes[0, 1]
    ax_dist, ax_j = axes[1, 0], axes[1, 1]
    for ax in (ax_xy, ax_xz, ax_dist, ax_j):
        _style_axis(ax)

    seed = episodes[0].seed
    d0_cm = episodes[0].dist_cm[0]
    metric_label = "Final Reward" if metric == "final" else "NCR"

    # Estimate yaw once across episodes that moved meaningfully
    yaws = [_estimate_base_to_world_yaw(ep) for ep in episodes]
    nonzero_yaws = [y for y in yaws if abs(y) > 1e-6]
    shared_yaw = float(np.median(nonzero_yaws)) if nonzero_yaws else 0.0

    # Shared start / goal markers
    start_pt = episodes[0].ee_traj[0] if len(episodes[0].ee_traj) > 0 else None
    goal_pt = next((ep.goal_pose for ep in episodes if ep.goal_pose is not None), None)

    dist_end_points: list[tuple[int, float, float, str]] = []
    j_end_points: list[tuple[int, float, float, str]] = []

    for idx, ep in enumerate(episodes):
        traj = ep.ee_traj
        yaw = yaws[idx] if abs(yaws[idx]) > 1e-6 else shared_yaw

        if len(traj) > 0:
            # Top-Left: XY path
            ax_xy.plot(traj[:, 0], traj[:, 1], color=ep.color, lw=2.4, alpha=0.92, zorder=3)
            ax_xy.scatter(traj[1:-1, 0], traj[1:-1, 1], color=ep.color, s=22, alpha=0.65, zorder=3)
            ax_xy.scatter(
                traj[-1, 0], traj[-1, 1],
                marker="*", s=210, color=ep.color, edgecolor="#FFFFFF", linewidth=0.9, zorder=5,
            )

            # Top-Right: XZ path
            ax_xz.plot(traj[:, 0], traj[:, 2], color=ep.color, lw=2.4, alpha=0.92, zorder=3)
            ax_xz.scatter(traj[1:-1, 0], traj[1:-1, 2], color=ep.color, s=22, alpha=0.65, zorder=3)
            ax_xz.scatter(
                traj[-1, 0], traj[-1, 2],
                marker="*", s=210, color=ep.color, edgecolor="#FFFFFF", linewidth=0.9, zorder=5,
            )

            # Planned lookahead arrows at key steps: 0, T//3, 2T//3
            if ep.actions:
                T = len(ep.actions)
                key_steps = sorted({0, T // 3, (2 * T) // 3})
                for ks in key_steps:
                    if ks >= len(ep.actions) or ks >= len(traj):
                        continue
                    act_h3 = _rotate_actions_to_world(ep.actions[ks], yaw)
                    if len(act_h3) == 0:
                        continue
                    origin = traj[ks]
                    pts = np.vstack([origin[None, :], origin[None, :] + np.cumsum(act_h3, axis=0)])
                    # XY lookahead
                    ax_xy.plot(pts[:, 0], pts[:, 1], color=ep.color, ls=":", lw=1.4, alpha=0.55, zorder=2)
                    ax_xy.annotate(
                        "",
                        xy=(pts[-1, 0], pts[-1, 1]),
                        xytext=(pts[-2, 0], pts[-2, 1]),
                        arrowprops=dict(arrowstyle="-|>", color=ep.color, alpha=0.55, lw=1.4, mutation_scale=11),
                        zorder=2,
                    )
                    # XZ lookahead
                    ax_xz.plot(pts[:, 0], pts[:, 2], color=ep.color, ls=":", lw=1.4, alpha=0.55, zorder=2)
                    ax_xz.annotate(
                        "",
                        xy=(pts[-1, 0], pts[-1, 2]),
                        xytext=(pts[-2, 0], pts[-2, 2]),
                        arrowprops=dict(arrowstyle="-|>", color=ep.color, alpha=0.55, lw=1.4, mutation_scale=11),
                        zorder=2,
                    )

        # Bottom-Left: Physical distance to goal (cm) vs step
        steps_d = np.arange(len(ep.dist_cm))
        ax_dist.plot(steps_d, ep.dist_cm, color=ep.color, lw=2.4, marker="o", markersize=4.5, zorder=3)
        dist_end_points.append((idx, float(steps_d[-1]), float(ep.dist_cm[-1]), f"{ep.dist_cm[-1]:.1f} cm"))

        # Bottom-Right: Predicted model cost J_exec vs step
        if len(ep.j_exec) > 0:
            steps_j = np.arange(1, len(ep.j_exec) + 1)
            ax_j.plot(steps_j, ep.j_exec, color=ep.color, lw=2.4, marker="s", markersize=4.2, zorder=3)
            j_end_points.append((idx, float(steps_j[-1]), float(ep.j_exec[-1]), f"{ep.j_exec[-1]:.4f}"))

    # Overlay Start & Goal markers on XY / XZ
    if start_pt is not None:
        ax_xy.scatter(start_pt[0], start_pt[1], s=110, facecolor="#FFFFFF", edgecolor=INK_DARK, lw=2.0, zorder=6)
        ax_xz.scatter(start_pt[0], start_pt[2], s=110, facecolor="#FFFFFF", edgecolor=INK_DARK, lw=2.0, zorder=6)
    if goal_pt is not None:
        ax_xy.scatter(goal_pt[0], goal_pt[1], marker="X", s=160, color=GOAL_GOLD, edgecolor=INK_DARK, lw=1.0, zorder=6)
        ax_xz.scatter(goal_pt[0], goal_pt[2], marker="X", s=160, color=GOAL_GOLD, edgecolor=INK_DARK, lw=1.0, zorder=6)

    # Axis titles, labels, and aspect
    ax_xy.set_title("Top-Down End-Effector Path (X–Y)", color=INK_DARK, pad=8)
    ax_xy.set_xlabel("X position (m)", color=INK_DARK)
    ax_xy.set_ylabel("Y position (m)", color=INK_DARK)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.margins(0.15)

    ax_xz.set_title("Side Profile Path (X–Z, Vertical Arc)", color=INK_DARK, pad=8)
    ax_xz.set_xlabel("X position (m)", color=INK_DARK)
    ax_xz.set_ylabel("Z height (m)", color=INK_DARK)
    ax_xz.set_aspect("equal", adjustable="datalim")
    ax_xz.margins(0.15)

    ax_dist.axhline(d0_cm, color=INK_MUTED, ls="--", lw=1.0, alpha=0.55)
    ax_dist.set_title("Physical Distance to Goal vs Step", color=INK_DARK, pad=8)
    ax_dist.set_xlabel("Environment Step t", color=INK_DARK)
    ax_dist.set_ylabel("Distance to Goal (cm)", color=INK_DARK)
    max_x_d = max((p[1] for p in dist_end_points), default=1.0)
    ax_dist.set_xlim(-0.2, max_x_d * 1.24 + 0.5)
    ax_dist.set_ylim(bottom=0.0)
    y_span_d = max(ax_dist.get_ylim()[1] - ax_dist.get_ylim()[0], 1.0)
    staggered_d = _stagger_y_positions([p[2] for p in dist_end_points], min_gap=0.065 * y_span_d)
    for (idx, x_end, _y_raw, txt), y_ann in zip(dist_end_points, staggered_d):
        ax_dist.text(
            x_end + max(0.12, max_x_d * 0.03),
            y_ann,
            txt,
            color=episodes[idx].color,
            fontsize=9.5,
            fontweight="bold",
            va="center",
        )

    ax_j.set_title("Predicted World-Model Cost $J_{\\mathrm{exec}}$ vs Step", color=INK_DARK, pad=8)
    ax_j.set_xlabel("Planning Step t", color=INK_DARK)
    ax_j.set_ylabel("Latent $L_1$ Cost $J_{\\mathrm{exec}}$ (lower = closer)", color=INK_DARK)
    if j_end_points:
        max_x_j = max(p[1] for p in j_end_points)
        ax_j.set_xlim(0.7, max_x_j * 1.24 + 0.5)
        y_span_j = max(ax_j.get_ylim()[1] - ax_j.get_ylim()[0], 1e-4)
        staggered_j = _stagger_y_positions([p[2] for p in j_end_points], min_gap=0.07 * y_span_j)
        for (idx, x_end, _y_raw, txt), y_ann in zip(j_end_points, staggered_j):
            ax_j.text(
                x_end + max(0.12, max_x_j * 0.03),
                y_ann,
                txt,
                color=episodes[idx].color,
                fontsize=9.5,
                fontweight="bold",
                va="center",
            )
    else:
        ax_j.text(
            0.5, 0.5, "No plan_log.jsonl entries",
            transform=ax_j.transAxes, ha="center", va="center", color=INK_MUTED,
        )

    # Unified figure legend outside plot area
    legend_handles = [
        Line2D(
            [0], [0], color=ep.color, lw=2.6,
            label=f"{ep.label}  ({metric_label[:3].upper()}={ep.score(metric):.3f}, d_T={ep.final_dist_cm:.1f}cm, {ep.total_seconds:.1f}s)",
        )
        for ep in episodes
    ]
    legend_handles.extend([
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=INK_DARK,
               markersize=7.5, markeredgewidth=1.8, label="Start"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=INK_MUTED, markeredgecolor="#FFFFFF",
               markersize=11, label="Final EE"),
        Line2D([0], [0], color=INK_MUTED, ls=":", lw=1.6, label="Planned lookahead"),
    ])
    if goal_pt is not None:
        legend_handles.append(
            Line2D([0], [0], marker="X", color="none", markerfacecolor=GOAL_GOLD,
                   markeredgecolor=INK_DARK, markersize=8.5, label="Goal")
        )

    fig.suptitle(
        f"Seed {seed} — Closed-Loop Trajectory & World-Model Diagnostics  (d₀ = {d0_cm:.1f} cm)",
        fontsize=14.5,
        fontweight="bold",
        color=INK_DARK,
        y=0.975,
    )
    ncol = min(len(legend_handles), 3 if len(episodes) <= 3 else 4)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=ncol,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
        fontsize=9.5,
    )

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.855])
    fig.savefig(out_png, dpi=220, facecolor=CARD_BG)
    if out_pdf:
        fig.savefig(out_pdf, facecolor=CARD_BG)
    plt.close(fig)


# ── Output D: Aggregate Compute-vs-Quality Pareto Chart ─────────────────────────────────────────────────


def _pareto_indices(xs: list[float], ys: list[float]) -> list[int]:
    """Return indices (sorted by x) on the non-dominated frontier (lower x, higher y)."""
    order = sorted(range(len(xs)), key=lambda i: (xs[i], -ys[i]))
    front: list[int] = []
    best_y = -math.inf
    for i in order:
        if ys[i] > best_y:
            front.append(i)
            best_y = ys[i]
    return front


def render_summary_pareto(
    all_episodes: dict[str, list[EpisodeData]],
    tags: list[str],
    labels: list[str],
    colors: list[str],
    out_png: str,
    out_pdf: str | None = None,
    metric: str = "final",
) -> None:
    """Plot quality (Final Reward / NCR) vs planning time (log-x) and rollouts (log-x)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    })

    fig, (ax_time, ax_roll) = plt.subplots(1, 2, figsize=(12.8, 5.4), sharey=True, facecolor=CARD_BG)
    for ax in (ax_time, ax_roll):
        _style_axis(ax)

    metric_label = "Final Reward" if metric == "final" else "Normalized Cumulative Reward (NCR)"
    time_means, roll_means, score_means, active_meta = [], [], [], []

    for tag, label, color in zip(tags, labels, colors):
        eps = all_episodes.get(tag, [])
        if not eps:
            continue
        scores = np.array([e.score(metric) for e in eps], dtype=float)
        times = np.array([max(e.total_seconds, 1e-3) for e in eps], dtype=float)
        rolls = np.array([max(e.total_rollouts, 1) for e in eps], dtype=float)
        bwd_mean = float(np.mean([e.total_backwards for e in eps]))

        # Per-seed scatter dots
        ax_time.scatter(times, scores, color=color, s=36, alpha=0.42, edgecolor="none", zorder=2)
        ax_roll.scatter(rolls, scores, color=color, s=36, alpha=0.42, edgecolor="none", zorder=2)

        t_mu, r_mu, s_mu = float(times.mean()), float(rolls.mean()), float(scores.mean())
        s_sd = float(scores.std()) if len(scores) > 1 else 0.0
        marker = "D" if bwd_mean > 0 else "o"

        # Mean markers + error bars
        for ax, x_mu in ((ax_time, t_mu), (ax_roll, r_mu)):
            if len(scores) > 1:
                ax.errorbar(
                    x_mu, s_mu, yerr=s_sd, fmt="none",
                    ecolor=color, elinewidth=1.6, capsize=3.5, alpha=0.8, zorder=3,
                )
            ax.scatter(
                x_mu, s_mu, color=color, marker=marker, s=140,
                edgecolor="#FFFFFF", linewidth=1.4, zorder=4,
            )

        time_means.append(t_mu)
        roll_means.append(r_mu)
        score_means.append(s_mu)
        active_meta.append((label, color, bwd_mean, len(eps)))

    # Empirical Pareto frontier overlays
    for ax, xs in ((ax_time, time_means), (ax_roll, roll_means)):
        if len(xs) >= 2:
            f_idx = _pareto_indices(xs, score_means)
            if len(f_idx) >= 2:
                ax.plot(
                    [xs[i] for i in f_idx],
                    [score_means[i] for i in f_idx],
                    color=INK_DARK, ls="--", lw=1.2, alpha=0.45, zorder=1, label="Pareto frontier",
                )

    # Collision-free callout placement on both panels (data-normalized space + leader arrows)
    ax_time.set_xscale("log")
    ax_roll.set_xscale("log")
    for ax in (ax_time, ax_roll):
        ax.margins(x=0.32, y=0.22)
    fig.canvas.draw()

    for ax, xs, fmt_x in (
        (ax_time, time_means, lambda v: f"{v:.1f}s"),
        (ax_roll, roll_means, lambda v: f"{v:,.0f}"),
    ):
        if not xs:
            continue
        x0_lim, x1_lim = ax.get_xlim()
        y0_lim, y1_lim = ax.get_ylim()
        lx0, lx1 = math.log10(max(x0_lim, 1e-6)), math.log10(max(x1_lim, 1e-6))
        lx_span = max(lx1 - lx0, 1e-6)
        y_span = max(y1_lim - y0_lim, 1e-6)

        placed_boxes: list[tuple[float, float, float, float]] = []
        # Reserve tiny keep-out zones around the data points themselves
        pts_norm = [
            ((math.log10(max(x, 1e-6)) - lx0) / lx_span, (y - y0_lim) / y_span)
            for x, y in zip(xs, score_means)
        ]

        # Order from highest y to lowest y, left to right for deterministic clean packing
        order = sorted(range(len(xs)), key=lambda idx: (-score_means[idx], xs[idx]))
        # Candidate offsets (dx_pt, dy_pt, ha, va)
        candidates = [
            (12, 16, "left", "bottom"),
            (-12, 16, "right", "bottom"),
            (12, -18, "left", "top"),
            (-12, -18, "right", "top"),
            (14, 38, "left", "bottom"),
            (-14, 38, "right", "bottom"),
            (14, -42, "left", "top"),
            (-14, -42, "right", "top"),
            (22, 62, "left", "bottom"),
            (-22, 62, "right", "bottom"),
            (22, -66, "left", "top"),
            (-22, -66, "right", "top"),
            (0, 26, "center", "bottom"),
            (0, -30, "center", "top"),
        ]
        # Approximate axes size in points (~380pt wide x ~270pt tall)
        ax_w_pt, ax_h_pt = 380.0, 260.0

        for i in order:
            x_mu, s_mu = xs[i], score_means[i]
            label, color, bwd_mean, _n = active_meta[i]
            bwd_tag = " [grad]" if bwd_mean > 0 else ""
            txt = f"{label}{bwd_tag}\n{s_mu:.3f} · {fmt_x(x_mu)}"
            max_line = max(len(line) for line in txt.splitlines())
            bw = (max_line * 5.2 + 14.0) / ax_w_pt
            bh = 29.0 / ax_h_pt
            px, py = pts_norm[i]

            best_cand = candidates[0]
            best_cost = math.inf
            best_rect = (0.0, 0.0, 0.0, 0.0)
            for dx, dy, ha, va in candidates:
                cx = px + dx / ax_w_pt
                cy = py + dy / ax_h_pt
                rx0 = cx if ha == "left" else (cx - bw if ha == "right" else cx - 0.5 * bw)
                rx1 = rx0 + bw
                ry0 = cy if va == "bottom" else cy - bh
                ry1 = ry0 + bh

                cost = 0.002 * math.hypot(dx, dy)
                # Penalize clipping outside axes bounds
                if rx0 < 0.01:
                    cost += 20.0 * (0.01 - rx0)
                if rx1 > 0.99:
                    cost += 20.0 * (rx1 - 0.99)
                if ry0 < 0.02:
                    cost += 20.0 * (0.02 - ry0)
                if ry1 > 0.98:
                    cost += 20.0 * (ry1 - 0.98)
                # Penalize overlap with already placed boxes
                for bx0, by0, bx1, by1 in placed_boxes:
                    ox = max(0.0, min(rx1, bx1) - max(rx0, bx0) + 0.012)
                    oy = max(0.0, min(ry1, by1) - max(ry0, by0) + 0.015)
                    if ox > 0.0 and oy > 0.0:
                        cost += 50.0 * ox * oy + 2.0
                # Penalize covering data markers
                for qx, qy in pts_norm:
                    if (rx0 - 0.025) <= qx <= (rx1 + 0.025) and (ry0 - 0.03) <= qy <= (ry1 + 0.03):
                        cost += 3.0
                if cost < best_cost:
                    best_cost = cost
                    best_cand = (dx, dy, ha, va)
                    best_rect = (rx0, ry0, rx1, ry1)

            placed_boxes.append(best_rect)
            dx, dy, ha, va = best_cand
            ax.annotate(
                txt,
                xy=(x_mu, s_mu),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.4,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=color, alpha=0.94, lw=0.9),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.65, shrinkA=2, shrinkB=5),
                zorder=5,
            )

    ax_time.set_title("Quality vs Total Planning Time / Episode", color=INK_DARK, pad=8)
    ax_roll.set_title("Quality vs Total Predictor Rollouts / Episode", color=INK_DARK, pad=8)
    ax_time.set_xlabel("Planning Time per Episode (s, log scale)", color=INK_DARK)
    ax_roll.set_xlabel("Predictor Rollouts per Episode (log scale)", color=INK_DARK)
    ax_time.set_ylabel(metric_label, color=INK_DARK)

    n_seeds_list = sorted({m[3] for m in active_meta})
    seed_str = f"{n_seeds_list[0]} seeds" if len(n_seeds_list) == 1 else f"{min(n_seeds_list)}–{max(n_seeds_list)} seeds"
    fig.suptitle(
        f"Compute-vs-Quality Pareto Summary  ({seed_str} · faint dots = seeds, solid = mean ± std, ◆ = differentiable)",
        fontsize=12.5,
        fontweight="bold",
        color=INK_DARK,
        y=0.97,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig.savefig(out_png, dpi=220, facecolor=CARD_BG)
    if out_pdf:
        fig.savefig(out_pdf, facecolor=CARD_BG)
    plt.close(fig)


# ── CLI Entry Point ─────────────────────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render side-by-side comparison reels and trajectory cards.")
    p.add_argument("--task-dir", required=True, help="Directory holding per-tag run folders (e.g. OUT/obstacle)")
    p.add_argument("--tags", required=True, help="Comma-separated run tags (supports pooled tags like a+b)")
    p.add_argument("--labels", default=None, help="Comma-separated human labels matching --tags")
    p.add_argument("--seeds", default=None, help="Comma-separated integer seeds (default: auto-discover)")
    p.add_argument("--out-dir", required=True, help="Output directory for reels/ and cards/")
    p.add_argument("--metric", choices=("final", "ncr"), default="final", help="Headline score metric")
    p.add_argument("--fps", type=float, default=4.0, help="Output comparison video FPS (default: 4)")
    p.add_argument("--panel-width", type=int, default=380, help="Width in px of each video panel")
    p.add_argument("--video-mode", choices=("auto", "crop", "full"), default="auto",
                   help="Auto-crop policy_client composite cameras vs keep full frame")
    p.add_argument("--skip-video", action="store_true", help="Only render PNG/PDF cards, skip MP4 encoding")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    if args.labels:
        labels = [l.strip() for l in args.labels.split(",")]
        if len(labels) != len(tags):
            raise SystemExit(f"--labels count ({len(labels)}) must match --tags count ({len(tags)})")
    else:
        labels = list(tags)
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(tags))]

    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = discover_seeds(args.task_dir, tags)
    if not seeds:
        raise SystemExit(f"No episode seeds found in {args.task_dir} for tags={tags}")

    reels_dir = os.path.join(args.out_dir, "reels")
    cards_dir = os.path.join(args.out_dir, "cards")
    os.makedirs(reels_dir, exist_ok=True)
    os.makedirs(cards_dir, exist_ok=True)

    all_episodes: dict[str, list[EpisodeData]] = {t: [] for t in tags}
    outputs: dict[str, list[str]] = {"reels": [], "filmstrips": [], "cards": [], "summary": []}

    for seed in seeds:
        seed_eps: list[EpisodeData] = []
        for tag, label, color in zip(tags, labels, colors):
            ep = load_episode(args.task_dir, tag, label, seed, color)
            if ep is not None:
                seed_eps.append(ep)
                all_episodes[tag].append(ep)

        if not seed_eps:
            print(f"[render_reel] seed {seed}: no episodes found, skipping", file=sys.stderr)
            continue

        # Decode videos for this seed
        decoded: list[np.ndarray] = []
        shared_goal_frame: np.ndarray | None = None
        for ep in seed_eps:
            if ep.mp4_path and os.path.exists(ep.mp4_path):
                raw_frames, _ = decode_video_rgb(ep.mp4_path)
                curr_frames, goal_fr = extract_camera_views(raw_frames, mode=args.video_mode)
                if shared_goal_frame is None and goal_fr is not None:
                    shared_goal_frame = goal_fr
                decoded.append(curr_frames)
            else:
                decoded.append(_placeholder_frames(max(1, ep.n_steps + 1), label=f"{ep.label}: no mp4"))

        # Output A: Comparison MP4
        if not args.skip_video:
            out_mp4 = os.path.join(reels_dir, f"seed_{seed}_compare.mp4")
            render_comparison_video(
                seed_eps, decoded, shared_goal_frame, out_mp4,
                metric=args.metric, fps=args.fps, panel_width=args.panel_width,
            )
            outputs["reels"].append(out_mp4)
            print(f"[render_reel] wrote {out_mp4}")

        # Output B: Filmstrip contact sheet
        out_film = os.path.join(cards_dir, f"seed_{seed}_filmstrip.png")
        render_filmstrip(seed_eps, decoded, shared_goal_frame, out_film, metric=args.metric)
        outputs["filmstrips"].append(out_film)
        print(f"[render_reel] wrote {out_film}")

        # Output C: 2x2 Trajectory & Diagnostics card (PNG + PDF)
        out_card_png = os.path.join(cards_dir, f"seed_{seed}_card.png")
        out_card_pdf = os.path.join(cards_dir, f"seed_{seed}_card.pdf")
        render_trajectory_card(seed_eps, out_card_png, out_pdf=out_card_pdf, metric=args.metric)
        outputs["cards"].extend([out_card_png, out_card_pdf])
        print(f"[render_reel] wrote {out_card_png} (+ .pdf)")

    # Output D: Aggregate Pareto chart
    out_pareto_png = os.path.join(cards_dir, "summary_pareto.png")
    out_pareto_pdf = os.path.join(cards_dir, "summary_pareto.pdf")
    render_summary_pareto(
        all_episodes, tags, labels, colors,
        out_pareto_png, out_pdf=out_pareto_pdf, metric=args.metric,
    )
    outputs["summary"].extend([out_pareto_png, out_pareto_pdf])
    print(f"[render_reel] wrote {out_pareto_png} (+ .pdf)")
    return outputs


if __name__ == "__main__":
    main()
