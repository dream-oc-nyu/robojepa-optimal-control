#!/usr/bin/env python3
"""Generate publication-grade IEEE figures (figures4papers style) for Preliminary Report 2.

Figure 1: Frozen RoboJEPA DNN Architecture + Ray-GN Mechanism (real RoboCasa frames, trapezoids, token bars).
Figure 2: H=1 Scaling & Pareto + H=5 Obstacle Avoidance (real measured .npz / plan_log.jsonl data).
Figure 3: In-loop latency attribution + 4-scale wrist-drift scaling (real measured probe + plan_log data).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np
from PIL import Image

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_soft": "#D6E6F5",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#2E7D32",
    "green_bar": "#7CC47F",
    "red_1": "#F6CFCB",
    "red_2": "#E49A95",
    "red_text": "#A63635",
    "red_strong": "#B64342",
    "peach": "#FCE4D6",
    "lavender": "#E9DDF2",
    "neutral": "#CFCECE",
    "gray_dark": "#333333",
    "gray_mid": "#6E6E6E",
    "teal": "#2B8A96",
    "violet": "#7A3E78",
    "gold": "#B57B00",
    "gold_fill": "#E0A800",
}

IEEE_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.labelweight": "bold",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.35,
    "xtick.major.width": 1.15,
    "ytick.major.width": 1.15,
    "xtick.labelsize": 8.9,
    "ytick.labelsize": 8.9,
    "legend.frameon": False,
    "legend.fontsize": 8.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]
OUT_DIR = BASE / "figures"
FRAMES_DIR = BASE / "frames"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def apply_style() -> None:
    plt.rcParams.update(IEEE_RCPARAMS)


def load_run_stats(task_dir: Path, tag: str) -> dict:
    folder = task_dir / tag
    log_path = folder / "plan_log.jsonl"
    logs = [json.loads(line) for line in open(log_path) if line.strip()] if log_path.exists() else []
    by_seed = {}
    for row in logs:
        by_seed.setdefault(row["seed"], []).append(row)

    ep_rows = []
    for f in sorted(glob.glob(str(folder / "ep_ts*_0.npz"))):
        seed = int(Path(f).name[5:-6])
        z = np.load(f, allow_pickle=True)
        k = next(
            (p for p in ("env_info_reach_", "env_info_object_push_", "env_info_object_reach_") if p + "reward" in z.files),
            "env_info_reach_",
        )
        r = z[k + "reward"].astype(float)
        d_cm = 100.0 * z[k + "distance_to_goal"].astype(float)
        d0_cm = float(100.0 * z[k + "d0"][0]) if (k + "d0") in z.files else float(d_cm[0])
        calls = by_seed.get(seed, [])
        starts = [i for i, c in enumerate(calls) if c.get("global_step") == 0]
        calls = calls[starts[-1]:] if starts else calls
        rolls = sum(c["rollouts"] for c in calls)
        bwd = sum(c.get("backwards", 0) for c in calls)
        plan_s = sum(c["seconds"] for c in calls)
        wall_s = (calls[-1]["t_start"] + calls[-1]["seconds"] - calls[0]["t_start"]) if calls and all("t_start" in c for c in calls) else plan_s
        ep_rows.append(
            dict(
                seed=seed,
                final_r=float(r[-1]),
                ncr=float(r.mean()),
                d0_cm=d0_cm,
                d_T=float(d_cm[-1]),
                d_curve=d_cm,
                rollouts=rolls,
                backwards=bwd,
                eq_fwd=rolls + 2 * bwd,
                plan_s=plan_s,
                wall_s=wall_s,
                env_s=max(wall_s - plan_s, 0.0),
            )
        )
    return dict(
        tag=tag,
        episodes=ep_rows,
        n=len(ep_rows),
        final_mean=float(np.mean([e["final_r"] for e in ep_rows])),
        ncr_mean=float(np.mean([e["ncr"] for e in ep_rows])),
        dT_mean=float(np.mean([e["d_T"] for e in ep_rows])),
        rolls_mean=float(np.mean([e["rollouts"] for e in ep_rows])),
        plan_s_mean=float(np.mean([e["plan_s"] for e in ep_rows])),
        env_s_mean=float(np.mean([e["env_s"] for e in ep_rows])),
        wall_s_mean=float(np.mean([e["wall_s"] for e in ep_rows])),
    )


def save_fig(fig: plt.Figure, basename: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{basename}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def _draw_trapezoid(ax, x, y, w, h, taper=0.14, fill="#D6E6F5", edge="#0F4D92", zorder=3):
    """Draw a wide-to-narrow figures4papers encoder/predictor trapezoid."""
    pts = [
        (x, y),
        (x + w, y + h * taper),
        (x + w, y + h * (1.0 - taper)),
        (x, y + h),
    ]
    poly = Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=zorder)
    ax.add_patch(poly)
    return poly


def _draw_token_bar(ax, x, y, w, h, colors, zorder=4):
    """Draw a segmented color-coded latent feature / token bar."""
    n = len(colors)
    seg_h = h / n
    for i, c in enumerate(colors):
        rect = patches.Rectangle((x, y + i * seg_h), w, seg_h, facecolor=c, edgecolor="black", linewidth=0.65, zorder=zorder)
        ax.add_patch(rect)


def _draw_frozen_badge(ax, x, y, text="Frozen", zorder=6):
    ax.text(x, y, f"* {text}", fontsize=7.0, fontweight="bold", color="#0F4D92",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#E8F3FC", ec="#3775BA", lw=0.85), zorder=zorder)


# ── FIGURE 1: Showcase DNN Architecture + Intuitive Ray-GN Loop (figures4papers style) ─────────────────
def make_fig1() -> None:
    apply_style()
    fig = plt.figure(figsize=(12.2, 3.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.08)

    # ── Panel (a): Frozen RoboJEPA World-Model Architecture & Intervention Points ──
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.04, 10.0)
    ax.set_ylim(0.0, 5.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Outer soft container card for Panel (a)
    card_a = FancyBboxPatch((0.00, 0.08), 9.92, 5.00, boxstyle="round,pad=0.05,rounding_size=0.18",
                            facecolor="#FAFBFD", edgecolor="#C5D3E3", linewidth=1.2, zorder=1)
    ax.add_patch(card_a)
    ax.text(5.0, 5.25, "(a) Frozen RoboJEPA World Model and Planner Interventions",
            fontsize=10.0, fontweight="bold", color="#1A2B40", ha="center", va="center")

    # Legend pill at top-right inside Panel (a)
    ax.text(9.72, 4.82, "* Frozen weights (no retraining)  |  Test-time interventions: action ball, Ray-GN, View-0 cost",
            fontsize=6.35, color=PALETTE["gray_dark"], ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.17", fc="white", ec="#C5D3E3", lw=0.8), zorder=6)

    # 1. Real RGB camera frames (Goal top, Current Obs bottom)
    img_goal_s = np.asarray(Image.open(FRAMES_DIR / "goal_side.png"))
    img_obs_s = np.asarray(Image.open(FRAMES_DIR / "obs_side.png"))
    img_obs_w = np.asarray(Image.open(FRAMES_DIR / "obs_wrist.png"))

    # Goal image (top-left)
    ax.imshow(img_goal_s, extent=[0.38, 1.76, 3.35, 4.40], aspect="auto", zorder=3)
    ax.add_patch(patches.Rectangle((0.38, 3.35), 1.38, 1.05, fill=False, edgecolor=PALETTE["gold"], lw=1.6, zorder=4))
    ax.text(1.07, 4.55, "Goal image $o_{\\mathrm{goal}}$", fontsize=7.5, fontweight="bold", color="#7A5600", ha="center", zorder=6)

    # Current obs: Side (View 0) + Wrist (View 1) stacked cleanly inside card border
    ax.imshow(img_obs_s, extent=[0.38, 1.76, 1.65, 2.65], aspect="auto", zorder=3)
    ax.add_patch(patches.Rectangle((0.38, 1.65), 1.38, 1.00, fill=False, edgecolor=PALETTE["blue_main"], lw=1.4, zorder=4))
    ax.text(1.07, 2.78, "Obs $o_t$ (View 0: side)", fontsize=7.0, fontweight="bold", color=PALETTE["blue_main"], ha="center", zorder=6)

    ax.imshow(img_obs_w, extent=[0.38, 1.76, 0.42, 1.38], aspect="auto", zorder=3)
    ax.add_patch(patches.Rectangle((0.38, 0.42), 1.38, 0.96, fill=False, edgecolor=PALETTE["red_strong"], lw=1.3, zorder=4))
    ax.text(1.07, 0.25, "View 1: wrist ($H=5$ drift)", fontsize=6.5, fontweight="bold", color=PALETTE["red_strong"], ha="center", zorder=6)

    # 2. Frozen ViT-G Encoders (trapezoids!)
    # Top encoder for Goal
    _draw_trapezoid(ax, 2.15, 3.38, 1.15, 1.00, taper=0.18, fill=PALETTE["blue_soft"], edge=PALETTE["blue_main"], zorder=3)
    ax.text(2.70, 3.92, "ViT-G\n$\\mathcal{E}$", fontsize=8.4, fontweight="bold", color=PALETTE["blue_main"], ha="center", va="center", zorder=6)
    _draw_frozen_badge(ax, 2.72, 3.16, "Frozen", zorder=6)

    # Bottom encoder for Obs
    _draw_trapezoid(ax, 2.15, 1.02, 1.15, 1.30, taper=0.18, fill=PALETTE["blue_soft"], edge=PALETTE["blue_main"], zorder=3)
    ax.text(2.70, 1.72, "ViT-G\n$\\mathcal{E}$", fontsize=8.4, fontweight="bold", color=PALETTE["blue_main"], ha="center", va="center", zorder=6)
    _draw_frozen_badge(ax, 2.72, 0.80, "Frozen", zorder=6)

    # Arrows: images -> encoders
    ax.annotate("", xy=(2.14, 3.88), xytext=(1.78, 3.88), arrowprops=dict(arrowstyle="-|>", color=PALETTE["gray_dark"], lw=1.3), zorder=4)
    ax.annotate("", xy=(2.14, 1.92), xytext=(1.78, 2.12), arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.3), zorder=4)
    ax.annotate("", xy=(2.14, 1.38), xytext=(1.78, 0.95), arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=1.2, ls="--"), zorder=4)

    # 3. Segmented Latent Token Bars: z_goal (top) and z_0 (bottom)
    goal_cols = ["#FFE699", "#FFD966", "#F4B183", "#E0A800", "#F8CBAD", "#D99B00"]
    obs_cols = ["#9DC3E6", "#5B9BD5", "#2E75B6", "#F4B183", "#E9A6A1", "#D97B76"]
    _draw_token_bar(ax, 3.56, 3.45, 0.26, 0.86, goal_cols, zorder=4)
    ax.text(3.69, 4.46, "$z_{\\mathrm{goal}}$", fontsize=8.6, fontweight="bold", color="#7A5600", ha="center", zorder=6)

    _draw_token_bar(ax, 3.56, 1.18, 0.26, 1.00, obs_cols, zorder=4)
    ax.text(3.69, 2.34, "$z_0$", fontsize=8.6, fontweight="bold", color=PALETTE["blue_main"], ha="center", zorder=6)
    ax.text(3.69, 0.98, "V0 + V1\ntokens", fontsize=6.4, color=PALETTE["gray_mid"], ha="center", va="top", zorder=6)

    # Arrows: encoders -> tokens
    ax.annotate("", xy=(3.54, 3.88), xytext=(3.32, 3.88), arrowprops=dict(arrowstyle="-|>", color=PALETTE["gray_dark"], lw=1.3), zorder=4)
    ax.annotate("", xy=(3.54, 1.68), xytext=(3.32, 1.68), arrowprops=dict(arrowstyle="-|>", color=PALETTE["gray_dark"], lw=1.3), zorder=4)

    # 4. Frozen Action-Conditioned Predictor P (generous width 2.66 so all text sits comfortably inside!)
    pred_card = FancyBboxPatch((4.10, 0.92), 2.66, 1.98, boxstyle="round,pad=0.04,rounding_size=0.14",
                               facecolor=PALETTE["lavender"], edgecolor=PALETTE["violet"], linewidth=1.6, zorder=3)
    ax.add_patch(pred_card)
    ax.text(5.43, 2.68, "World-Model Predictor $\\mathcal{P}$", fontsize=7.0, fontweight="bold", color=PALETTE["violet"], ha="center", zorder=6)
    ax.text(5.43, 2.38, "Scale: 22M → 100M → 300M → 1B", fontsize=5.7, color=PALETTE["gray_dark"], ha="center", zorder=6)
    for ly, ltxt in [(1.94, "Action-Cond. Transformer"), (1.50, "Rollout $H$ steps ($H=1$ or $5$)")]:
        pill = FancyBboxPatch((4.26, ly - 0.14), 2.34, 0.30, boxstyle="round,pad=0.02,rounding_size=0.08",
                              facecolor="white", edgecolor=PALETTE["violet"], linewidth=0.95, zorder=4)
        ax.add_patch(pill)
        ax.text(5.43, ly + 0.01, ltxt, fontsize=6.0, fontweight="bold", color=PALETTE["gray_dark"], ha="center", va="center", zorder=6)
    _draw_frozen_badge(ax, 5.43, 1.12, "Frozen", zorder=6)

    # Arrow z_0 -> Predictor P
    ax.annotate("", xy=(4.08, 1.68), xytext=(3.84, 1.68), arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.4), zorder=4)

    # 5. Action input + Intervention #1 (Identifiable Action Ball rho=0.10m)
    act_box = FancyBboxPatch((4.10, 0.18), 2.66, 0.50, boxstyle="round,pad=0.03,rounding_size=0.09",
                             facecolor=PALETTE["green_1"], edgecolor=PALETTE["green_3"], linewidth=1.25, zorder=4)
    ax.add_patch(act_box)
    ax.text(5.43, 0.43, "Candidate Moves $U \\in \\mathcal{C}^H$\nClipped $\\pm 10$ cm/axis $\\Rightarrow \\rho=0.1$ m",
            fontsize=5.85, fontweight="bold", color=PALETTE["green_3"], ha="center", va="center", zorder=6)
    ax.annotate("", xy=(5.43, 0.90), xytext=(5.43, 0.70), arrowprops=dict(arrowstyle="-|>", color=PALETTE["green_3"], lw=1.4), zorder=5)

    # 6. Predicted Future Tokens F(U)
    pred_cols = ["#A8D5BA", "#7CC47F", "#42949E", "#70A1D7", "#3775BA", "#0F4D92"]
    _draw_token_bar(ax, 7.12, 1.38, 0.26, 1.00, pred_cols, zorder=4)
    ax.text(7.38, 2.54, "$F(U)=z_H$", fontsize=7.8, fontweight="bold", color=PALETTE["teal"], ha="center", zorder=6)
    ax.text(7.25, 1.20, "Predicted\nfuture", fontsize=6.4, color=PALETTE["gray_mid"], ha="center", va="top", zorder=6)
    ax.annotate("", xy=(7.10, 1.88), xytext=(6.78, 1.88), arrowprops=dict(arrowstyle="-|>", color=PALETTE["violet"], lw=1.4), zorder=4)

    # 7. L1 Latent Cost Node (top-right)
    cost_box = FancyBboxPatch((7.78, 3.12), 1.98, 0.92, boxstyle="round,pad=0.04,rounding_size=0.14",
                              facecolor="#FFF5F4", edgecolor=PALETTE["red_strong"], linewidth=1.4, zorder=4)
    ax.add_patch(cost_box)
    ax.text(8.77, 3.69, "Latent Cost $J(U)$", fontsize=7.8, fontweight="bold", color=PALETTE["red_strong"], ha="center", zorder=6)
    ax.text(8.77, 3.35, "$\\|F(U) - z_{\\mathrm{goal}}\\|_1$\n(View 0 only on $H=5$)", fontsize=6.5, color=PALETTE["gray_dark"], ha="center", va="center", zorder=6)

    # Route z_goal -> Cost horizontally along top
    ax.annotate("", xy=(7.76, 3.88), xytext=(3.84, 3.88),
                arrowprops=dict(arrowstyle="-|>", color="#B57B00", lw=1.4, ls="--"), zorder=4)
    ax.text(5.78, 4.02, "Held-out target features $z_{\\mathrm{goal}}$ (scoring only)", fontsize=6.7, color="#7A5600", ha="center", style="italic", zorder=6)

    # Route F(U) -> Cost
    ax.annotate("", xy=(8.77, 3.10), xytext=(7.40, 1.98),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["teal"], lw=1.4, connectionstyle="arc3,rad=0.18"), zorder=4)

    # 8. Planner feedback box (bottom-right, generous width 1.98)
    plan_box = FancyBboxPatch((7.78, 0.22), 1.98, 1.15, boxstyle="round,pad=0.04,rounding_size=0.12",
                              facecolor="#EEF4FB", edgecolor=PALETTE["blue_main"], linewidth=1.5, zorder=4)
    ax.add_patch(plan_box)
    ax.text(8.77, 1.12, "Action Optimizer", fontsize=7.7, fontweight="bold", color=PALETTE["blue_main"], ha="center", zorder=6)
    ax.text(8.77, 0.63, "CEM: 15k–56k rollouts\nvs.\nRay-GN: ~260–300 fwd\n(0 backprop)",
            fontsize=6.4, color=PALETTE["gray_dark"], ha="center", va="center", zorder=6)

    # Feedback arrow Cost -> Optimizer -> Candidate Moves U
    ax.annotate("", xy=(8.77, 1.40), xytext=(8.77, 3.10),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=1.35, ls=":"), zorder=4)
    ax.annotate("", xy=(6.78, 0.43), xytext=(7.76, 0.43),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.5), zorder=5)
    ax.text(7.27, 0.56, "next $U$", fontsize=6.7, fontweight="bold", color=PALETTE["blue_main"], ha="center", zorder=6)

    # ── Panel (b): Intuitive Visual Motivation of Ray-GN on a Curved Latent Manifold ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(-0.08, 1.14)
    ax2.set_ylim(-0.22, 1.18)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)

    card_b = FancyBboxPatch((-0.06, -0.19), 1.18, 1.27, boxstyle="round,pad=0.02,rounding_size=0.04",
                            facecolor="#FAFBFD", edgecolor="#C5D3E3", linewidth=1.2, zorder=1)
    ax2.add_patch(card_b)
    ax2.text(0.53, 1.13, "(b) Curved-Manifold Shrinkage & Ray-GN Extrapolation",
             fontsize=9.6, fontweight="bold", color="#1A2B40", ha="center", va="center")

    # Curved manifold dome
    theta = np.linspace(np.deg2rad(158), np.deg2rad(16), 220)
    cx, cy, R = 0.55, 0.25, 0.47
    mx = cx + R * np.cos(theta)
    my = cy + R * np.sin(theta)
    nx_u, ny_u = np.cos(theta), np.sin(theta)
    ax2.fill(np.concatenate([mx + 0.024 * nx_u, (mx - 0.024 * nx_u)[::-1]]),
             np.concatenate([my + 0.024 * ny_u, (my - 0.024 * ny_u)[::-1]]),
             color=PALETTE["blue_secondary"], alpha=0.14, zorder=2)
    ax2.plot(mx, my, color=PALETTE["blue_main"], lw=2.4, zorder=3)

    i0, ig = 26, 192
    x0, y0 = mx[i0], my[i0]
    xg, yg = mx[ig], my[ig]
    tx, ty = mx[i0 + 2] - mx[i0 - 2], my[i0 + 2] - my[i0 - 2]
    tn = np.hypot(tx, ty)
    ux, uy = tx / tn, ty / tn

    # Step 1: +/- 2cm FD probe cleanly to left, zero overlap with green arc!
    ax2.plot(x0 + np.linspace(-0.08, 0.34, 40) * ux, y0 + np.linspace(-0.08, 0.34, 40) * uy,
             "--", color=PALETTE["gray_mid"], lw=1.4, zorder=2)
    ax2.annotate("1. $\\pm 2$ cm probes\n→ local Jacobian $J_k$", xy=(x0 + 0.015, y0 + 0.045), xytext=(-0.04, 0.77),
                 fontsize=6.7, fontweight="bold", color=PALETTE["blue_main"], ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.0), zorder=6)

    # Residual chord
    ax2.annotate("", xy=(xg, yg), xytext=(x0, y0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=1.3, ls=":", shrinkA=5, shrinkB=6), zorder=4)

    # Step 2: Plain GN (1x) short step
    px, py = x0 + 0.125 * ux, y0 + 0.125 * uy
    ax2.annotate("", xy=(px, py), xytext=(x0, y0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=2.3, shrinkA=3, shrinkB=2), zorder=6)
    ax2.scatter([px], [py], s=40, color=PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=7)
    ax2.annotate("2. Plain GN ($1\\times$): right direction,\nbut curvature shrinks step → 24.8 cm stall",
                 xy=(px, py), xytext=(0.54, 0.27), fontsize=7.0, color=PALETTE["red_strong"], fontweight="bold",
                 ha="center", va="top",
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=1.05, connectionstyle="arc3,rad=-0.16"), zorder=6)

    # Step 3: Batched Ray sweep (2x, 4x, 8x, 16x)
    ray_idxs = [64, 108, 152, 188]
    ray_labels = [("$2\\times$", (0.04, -0.065)), ("$4\\times$", (0.0, -0.07)),
                  ("$8\\times$", (-0.03, -0.065)), ("$16\\times$", (0.08, 0.02))]
    for idx, (lbl, (dx, dy)) in zip(ray_idxs, ray_labels):
        ax2.scatter([mx[idx]], [my[idx]], s=42, color=PALETTE["green_3"], edgecolor="black", lw=0.8, zorder=7)
        ax2.text(mx[idx] + dx, my[idx] + dy, lbl, fontsize=7.5, color=PALETTE["green_3"], fontweight="bold", ha="center", va="center", zorder=7)

    arc_t = np.linspace(theta[i0 + 36], theta[185], 80)
    ax2.plot(cx + (R + 0.08) * np.cos(arc_t), cy + (R + 0.08) * np.sin(arc_t), color=PALETTE["green_3"], lw=1.8, zorder=5)
    ax2.annotate("", xy=(cx + (R + 0.08) * np.cos(arc_t[-1]), cy + (R + 0.08) * np.sin(arc_t[-1])),
                 xytext=(cx + (R + 0.08) * np.cos(arc_t[-4]), cy + (R + 0.08) * np.sin(arc_t[-4])),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["green_3"], lw=1.8), zorder=5)

    ax2.text(0.56, 1.03, "3. Sweep ray $0.25\\times \\dots 16\\times$ in 1 batch\n(70–85% of accepted steps pick $\\geq 4\\times$)",
             fontsize=7.0, color=PALETTE["green_3"], fontweight="bold", ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["green_1"], ec=PALETTE["green_3"], lw=0.9), zorder=6)

    # Start & goal markers
    ax2.scatter([x0], [y0], s=70, color=PALETTE["blue_main"], edgecolor="black", lw=1.0, zorder=8)
    ax2.text(x0 - 0.04, y0, "$F(U_k)$", fontsize=7.9, fontweight="bold", color=PALETTE["blue_main"], ha="right", va="center", zorder=8)
    ax2.scatter([xg], [yg], s=115, marker="*", color=PALETTE["gold_fill"], edgecolor="black", lw=0.85, zorder=9)
    ax2.text(xg + 0.02, yg - 0.085, "$z_{\\mathrm{goal}}$", fontsize=8.1, fontweight="bold", color="#7A5600", ha="center", zorder=8)

    # Bottom concise takeaway strip inside Panel (b) — comfortably padded inside borders!
    strip = FancyBboxPatch((-0.02, -0.15), 1.10, 0.25, boxstyle="round,pad=0.02,rounding_size=0.03",
                           facecolor="#EEF4FB", edgecolor=PALETTE["blue_secondary"], linewidth=1.0, zorder=4)
    ax2.add_patch(strip)
    ax2.text(0.53, -0.025,
             "Scaling 300M → 1B: sharper $H=1$ valley (0.673 → 0.741, $p=0.028$)\n"
             "& −32% wrist drift, yet $H=5$ detours need longer-horizon training.",
             fontsize=6.35, fontweight="bold", color=PALETTE["blue_main"], ha="center", va="center", zorder=6)

    save_fig(fig, "fig1_ieee_geometry")


# ── FIGURE 2 (Double-column, 1x3): 20-Setup ObjectReach + Same-GPU Reach Pareto + H=5 Obstacle Trace ───
def make_fig2() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 2.98), gridspec_kw={"width_ratios": [1.14, 1.08, 1.04]})

    reach_dir = REPO / "experiments/runs/reach_paper"
    obj_dir = REPO / "experiments/runs/objreach_paper"
    obs_dir = REPO / "experiments/runs/obstacle_paper"

    # (a) ObjectReach (n=20): Table-1 baselines (†) vs our Ray-GN (300M & 1B)
    ax = axes[0]
    cats = ["300M ($n=20$)", "1B ($n=20$)"]
    x = np.arange(len(cats))
    bar_spec = [
        ("CEM-off. (0.3, 56k)$^\\dagger$", [0.230, 0.396], PALETTE["neutral"], "//"),
        ("L-BFGS (0.1, 5.9k)$^\\dagger$", [0.301, 0.545], PALETTE["red_2"], ""),
        ("CEM-3 (0.1, 15.4k)$^\\dagger$", [0.432, 0.677], PALETTE["green_bar"], ""),
        ("Ray-GN (0.1, ~260)", [
            load_run_stats(obj_dir, "300m_t1_gn_r010")["final_mean"],
            load_run_stats(obj_dir, "1b_t1_gn_r010")["final_mean"],
        ], PALETTE["blue_main"], ""),
    ]
    w = 0.19
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (lbl, vals, col, hatch), off in zip(bar_spec, offs):
        ax.bar(x + off, vals, width=w * 0.92, color=col, edgecolor="black", lw=0.9, hatch=hatch, label=lbl, zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.018, f"{v:.3f}", fontsize=7.2, fontweight="bold" if "Ray-GN" in lbl else "normal",
                    ha="center", va="bottom", color=PALETTE["blue_main"] if "Ray-GN" in lbl else PALETTE["gray_dark"])

    ax.annotate("1B vs 300M: $p=0.028$ ($d_T$: $p=0.011$)",
                xy=(1 + 1.5 * w, 0.825), xytext=(0.62, 0.945),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.0),
                fontsize=6.9, fontweight="bold", color=PALETTE["blue_main"], ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="#EEF4FB", ec=PALETTE["blue_secondary"]))

    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("ObjectReach Final $r_T$ ($\\uparrow$)")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.65, handlelength=1.2, fontsize=6.65)
    ax.set_title("(a) $H=1$ ObjectReach (58×–218× fewer rollouts)", pad=6)

    # (b) Same-GPU controlled H=1 Reach Pareto (explicit data-coord label placement: zero overlaps!)
    ax = axes[1]
    pts_b = [
        ("Ray-GN L1 (22M)", "22m_gn_l1_unboxed", PALETTE["teal"], "^", (4.5, 0.955), "left"),
        ("CEM-Heavy (22M)", "22m_cem_heavy", PALETTE["gray_mid"], "s", (880, 0.932), "right"),
        ("Ray-GN L1 (300M)", "300m_gn_l1_unboxed", PALETTE["blue_main"], "^", (4.5, 1.026), "left"),
        ("Ray-GN L2 (300M)", "300m_gn_l2_unboxed", PALETTE["teal"], "v", (46, 1.026), "left"),
        ("CEM-Heavy (300M)", "300m_cem_heavy", PALETTE["red_strong"], "s", (880, 1.012), "right"),
        ("Adam (300M, K=4)", "300m_adam_unboxed", PALETTE["gold"], "D", (62, 0.994), "left"),
        ("CEM-128 (300M)", "300m_cem_128_raw", PALETTE["red_text"], "o", (78, 0.887), "left"),
        ("Ray-GN L2 (1B)", "1b_gn_l2_unboxed", PALETTE["blue_secondary"], "v", (4.5, 0.928), "left"),
        ("Ray-GN L1 (1B)", "1b_gn_l1_unboxed", PALETTE["violet"], "^", (92, 0.916), "left"),
        ("CEM-128 (1B)", "1b_cem_128_raw", PALETTE["red_strong"], "o", (140, 0.844), "left"),
    ]
    for lbl, tag, col, mk, (tx, ty), ha in pts_b:
        st = load_run_stats(reach_dir, tag)
        face = PALETTE["red_2"] if lbl == "CEM-128 (300M)" else (PALETTE["gold_fill"] if "Adam" in lbl else col)
        ax.scatter(st["plan_s_mean"], st["final_mean"], s=54, marker=mk, color=face, edgecolor="black", lw=0.85, zorder=5)
        ax.annotate(lbl, (st["plan_s_mean"], st["final_mean"]), xytext=(tx, ty), textcoords="data",
                    fontsize=6.4, fontweight="bold" if "Ray-GN" in lbl else "normal", color=col, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.8))

    ax.set_xscale("log")
    ax.set_xlim(4.0, 950)
    ax.set_ylim(0.79, 1.048)
    ax.set_xlabel("Planning Time / Ep (s, RTX 8000 fp16)")
    ax.set_ylabel("Reach Final $r_T$ ($n=4$)")
    ax.grid(True, which="major", linestyle="--", alpha=0.32, zorder=0)
    ax.text(0.03, 0.04, "Off-chart: Plain GN ($1\\times$): $r_T=0.146$ (23s)",
            transform=ax.transAxes, fontsize=6.7, color=PALETTE["gray_dark"], style="italic",
            bbox=dict(boxstyle="round,pad=0.20", fc="#F7F7F7", ec=PALETTE["neutral"]))
    ax.set_title("(b) $H=1$ Reach Pareto (Same-GPU)", pad=6)

    # (c) H=5 ObstacleReach Seed 1 trace
    ax = axes[2]
    traj_runs = [
        ("CEM-128 Dual (0.493 mean)", "300m_cem_128", PALETTE["red_strong"], "--", "o"),
        ("CEM-128 View 0 (0.556)", "300m_cem_128_v0", PALETTE["green_3"], ":", "s"),
        ("Ray-GN 15D (0.519)", "300m_gn_fd", PALETTE["teal"], "-.", "^"),
        ("CEM$\\to$GN View 0 (0.585)", "300m_cem_gn_v0", PALETTE["blue_main"], "-", "D"),
    ]
    for lbl, tag, col, ls, mk in traj_runs:
        st = load_run_stats(obs_dir, tag)
        ep1 = [e for e in st["episodes"] if e["seed"] == 1][0]
        d_full = np.concatenate([[ep1["d0_cm"]], ep1["d_curve"]])
        steps = np.arange(len(d_full))
        ax.plot(steps, d_full, ls=ls, lw=2.2 if "0.585" in lbl else 1.8, color=col,
                marker=mk, ms=4.0, markevery=[0, 6, 12, 18], markeredgecolor="black", markeredgewidth=0.65,
                label=lbl, zorder=5 if "0.585" in lbl else 3)

    ax.axhspan(30.5, 38.5, xmin=0.35, xmax=1.0, color=PALETTE["red_1"], alpha=0.35, zorder=1)
    ax.annotate("CEM stalls at StandMixer", xy=(14.0, 36.2), xytext=(11.0, 58.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=1.1),
                fontsize=7.2, color=PALETTE["red_strong"], fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["red_2"], alpha=0.95), zorder=7)
    ax.annotate("13.3 cm ($r_T=0.730$)", xy=(18, 13.3), xytext=(12.6, 14.5),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue_main"], lw=1.15),
                fontsize=7.2, fontweight="bold", color=PALETTE["blue_main"], ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=PALETTE["blue_secondary"], alpha=0.95), zorder=7)

    ax.set_xlabel("Closed-Loop Step $t$ ($H=5$)")
    ax.set_ylabel("Distance to Goal $d_t$ (cm, $\\downarrow$)")
    ax.set_xlim(-0.4, 18.6)
    ax.set_ylim(7, 66)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18])
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="lower left", fontsize=6.75, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.set_title("(c) $H=5$ ObstacleReach (Seed 1, 300M)", pad=6)

    fig.tight_layout(pad=0.9)
    save_fig(fig, "fig2_ieee_results")


# ── FIGURE 3 (Single-column, clean 2-panel or stacked latency + 4-scale wrist drift) ───────────────────
def make_fig3() -> None:
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(5.35, 3.42), gridspec_kw={"height_ratios": [1.0, 1.06], "hspace": 0.44})

    # Top panel: 4-scale wrist-camera drift (Probe B) — directly explains scaling on H=5!
    ax = axes[0]
    sizes = ["22m", "100m", "300m", "1b"]
    s_lbls = ["22M", "100M", "300M", "1B"]
    v0_vals, v1_vals, nat_vals = [], [], []
    for sz in sizes:
        p = REPO / "findings" / "probes" / f"probe_{sz}.json"
        if not p.exists():
            p = REPO / "experiments" / "probe_stage1" / f"probe_{sz}.json"
        d = json.load(open(p))
        pb = d["probe_b"]
        v0_vals.append(float(np.mean([[r for r in x["radii"] if abs(r["radius_m"] - 0.05) < 1e-6][0]["views"]["view0"]["mean_dJ_foreign"][-1] for x in pb])))
        v1_vals.append(float(np.mean([[r for r in x["radii"] if abs(r["radius_m"] - 0.05) < 1e-6][0]["views"]["view1"]["mean_dJ_foreign"][-1] for x in pb])))
        nat_vals.append(float(np.mean([[r for r in x["radii"] if abs(r["radius_m"] - 0.05) < 1e-6][0]["views"]["native"]["mean_dJ_foreign"][-1] for x in pb])))

    sx = np.arange(len(sizes))
    ax.plot(sx, v0_vals, "-o", lw=2.2, ms=5.8, color=PALETTE["blue_main"], markeredgecolor="black", markeredgewidth=0.7, label="View 0 (side, clean)")
    ax.plot(sx, nat_vals, "--s", lw=1.7, ms=5.2, color=PALETTE["gray_mid"], markeredgecolor="black", markeredgewidth=0.65, label="Dual-view")
    ax.plot(sx, v1_vals, "-^", lw=2.2, ms=5.8, color=PALETTE["red_strong"], markeredgecolor="black", markeredgewidth=0.7, label="View 1 (wrist, drift)")
    ax.axhline(0.0, color="black", lw=0.9, ls=":", zorder=2)
    ax.fill_between(sx, v1_vals, 0.0, color=PALETTE["red_1"], alpha=0.38, zorder=1)
    ax.annotate("−32% wrist drift at 1B", xy=(3, v1_vals[-1]), xytext=(1.8, -0.036),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["red_strong"], lw=1.1),
                fontsize=7.3, fontweight="bold", color=PALETTE["red_strong"], ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PALETTE["red_2"], alpha=0.95))
    ax.set_xticks(sx)
    ax.set_xticklabels(s_lbls, fontweight="bold")
    ax.set_ylabel("Foreign-Goal $\\Delta J$ ($H=5$)")
    ax.set_ylim(-0.088, 0.017)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="lower left", fontsize=6.9, ncol=3, columnspacing=0.6, handlelength=1.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor=PALETTE["neutral"])
    ax.set_title("(a) Predictor Scale vs. Wrist-Camera Drift ($H=5, n=2$)", pad=5, fontsize=9.6)

    # Bottom panel: In-loop latency attribution
    ax = axes[1]
    reach_dir = REPO / "experiments/runs/reach_paper"
    obj_dir = REPO / "experiments/runs/objreach_paper"
    rows = [
        ("300M Ray-GN ObjR", obj_dir, "300m_t1_gn_r010", 60.5),
        ("300M Ray-GN Reach", reach_dir, "300m_gn_l1_unboxed", 60.5),
        ("300M CEM-128 Reach", reach_dir, "300m_cem_128_raw", 60.5),
        ("300M Adam Reach (K=4)", reach_dir, "300m_adam_unboxed", 60.5),
        ("1B Ray-GN ObjR", obj_dir, "1b_t1_gn_r010", 118.4),
        ("1B CEM-128 Reach", reach_dir, "1b_cem_128_raw", 118.4),
    ]
    y = np.arange(len(rows))[::-1]
    env_vals, fwd_vals, tax_vals, ann_texts = [], [], [], []
    for lbl, root, tag, base_ms in rows:
        st = load_run_stats(root, tag)
        env_s = st["env_s_mean"]
        ideal_fwd_s = (st["rolls_mean"] * base_ms) / 1000.0
        overhead_s = max(st["plan_s_mean"] - ideal_fwd_s, 0.0)
        env_vals.append(env_s)
        fwd_vals.append(min(ideal_fwd_s, st["plan_s_mean"]))
        tax_vals.append(overhead_s)
        ms_per_roll = 1000.0 * st["plan_s_mean"] / max(st["rolls_mean"], 1.0)
        ann_texts.append(f"{st['wall_s_mean']:.0f}s ({ms_per_roll:.0f} ms/roll)")

    h = 0.58
    ax.barh(y, env_vals, height=h, color=PALETTE["neutral"], edgecolor="black", lw=0.85, label="Env + ViT-G", zorder=3)
    ax.barh(y, fwd_vals, left=env_vals, height=h, color=PALETTE["blue_main"], edgecolor="black", lw=0.85, label="Fwd (CEM rate)", zorder=3)
    left2 = [a + b for a, b in zip(env_vals, fwd_vals)]
    ax.barh(y, tax_vals, left=left2, height=h, color=PALETTE["red_strong"], edgecolor="black", lw=0.85, hatch="//",
            label="Small-batch / bwd tax", zorder=3)

    for yi, tot, txt in zip(y, [a + b + c for a, b, c in zip(env_vals, fwd_vals, tax_vals)], ann_texts):
        ax.text(tot + 2.0, yi, txt, va="center", ha="left", fontsize=7.1, fontweight="bold", color=PALETTE["gray_dark"])

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.set_xlabel("In-Loop Episode Time (s, RTX 8000 fp16)")
    ax.set_xlim(0, 178)
    ax.set_ylim(-0.6, 6.25)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", edgecolor=PALETTE["neutral"])
    ax.set_title("(b) Episode Latency Breakdown ($H=1$)", pad=5, fontsize=9.6)

    save_fig(fig, "fig3_ieee_latency")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated DNN architecture Fig 1 + Fig 2 + Fig 3 in", OUT_DIR)
