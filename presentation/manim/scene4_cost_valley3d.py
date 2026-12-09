"""Act 5A (ThreeDSlide CENTERPIECE) — Wrong Cost Valleys & World-Model Faithfulness.
Replaces the multi-camera slide with a clean, cinematic 3D double-well cost landscape J_pred(U):
1. Beat 1: Faithful 3D cost surface — true obstacle detour forms the deepest Cobalt/Emerald valley;
           Ray-GN descends cleanly to the real goal.
2. Beat 2: Live 3D surface morph into an unfaithful/inverted cost surface (1B H=5) — collision valley
           drops deeper in Rust while detour rises; sharper local planner plunges straight into the wrong minimum
           (r_T = 0.306/0.292 vs noisy CEM 0.430). Cites Laiz & Schneider (2026) cleanly and lightly.
"""

import numpy as np
from manim import *
from manim_slides import ThreeDSlide
from theme import *


class Act4_CostValley3D(ThreeDSlide):
    def construct(self):
        # ── Fixed-in-frame header ──────────────────────────────────────────────
        h = heading("A planner is only as faithful as the latent cost surface", size=29)
        sub = subtitle("Our optimizer finds the deepest valley of the frozen world model — whether or not it matches reality.", h, size=16.5)
        rule = slide_header_rule(2.44)
        self.add_fixed_in_frame_mobjects(h, sub, rule)

        self.set_camera_orientation(phi=61 * DEGREES, theta=-54 * DEGREES, zoom=0.88)

        ax3d = ThreeDAxes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-2.2, 2.2, 1],
            z_range=[0.0, 2.6, 1],
            x_length=6.4,
            y_length=4.3,
            z_length=2.40,
            axis_config={"color": BORDER_STRONG, "stroke_width": 1.0, "include_tip": False},
        ).shift(DOWN * 0.92 + LEFT * 0.65)

        # Double-well 3D predicted cost surface J_pred(u_1, u_2):
        # Left valley (u ~ -1.55, v ~ 0): Straight path into obstacle
        # Right valley (u ~ +1.55, v ~ 0): Obstacle detour around StandMixer
        def cost_faithful(u, v):
            well = 0.13 * (u ** 2 - 2.35) ** 2 + 0.28 * (v ** 2) + 0.72
            tilt = -0.19 * u   # Right detour valley sits LOWER (faithful!)
            return float(np.clip(well + tilt, 0.22, 2.35))

        def cost_inverted(u, v):
            well = 0.13 * (u ** 2 - 2.35) ** 2 + 0.28 * (v ** 2) + 0.72
            tilt = +0.23 * u   # Left collision valley sinks DEEPER (unfaithful!)
            return float(np.clip(well + tilt, 0.22, 2.35))

        # Reference flat action plane beneath the cost landscape
        base_plane = Surface(
            lambda u, v: ax3d.c2p(u, v, 0.0),
            u_range=[-2.45, 2.45], v_range=[-1.65, 1.65], resolution=(10, 8),
            checkerboard_colors=[BG_SURFACE, "#E7E3DA"],
            fill_opacity=0.80, stroke_color=BORDER_STRONG, stroke_width=0.5,
        )

        surf_faithful = Surface(
            lambda u, v: ax3d.c2p(u, v, cost_faithful(u, v)),
            u_range=[-2.40, 2.40], v_range=[-1.60, 1.60], resolution=(24, 16),
            checkerboard_colors=[COBALT_SOFT, "#DCE9FA"],
            fill_opacity=0.82, stroke_color=COBALT_MID, stroke_width=0.65,
        )

        surf_inverted = Surface(
            lambda u, v: ax3d.c2p(u, v, cost_inverted(u, v)),
            u_range=[-2.40, 2.40], v_range=[-1.60, 1.60], resolution=(24, 16),
            checkerboard_colors=[RUST_SOFT, "#F7E1DE"],
            fill_opacity=0.82, stroke_color=RUST_BORDER, stroke_width=0.65,
        )

        # Billboarded 3D valley labels anchored cleanly above the base plane
        lbl_coll = sans("Straight path\n(hits obstacle)", size=15, color=RUST, weight=SEMIBOLD).move_to(ax3d.c2p(-1.65, -2.05, 0.15))
        lbl_det  = sans("Obstacle detour\n(clears obstacle)", size=15, color=EMERALD, weight=SEMIBOLD).move_to(ax3d.c2p(1.65, -2.05, 0.15))
        self.add_fixed_orientation_mobjects(lbl_coll, lbl_det)

        # Beat 1 trajectory: Sharp optimizer smoothly descends down into the faithful detour valley (+1.62)
        t_good = ValueTracker(0.15)
        dot_good = always_redraw(lambda: Dot3D(
            ax3d.c2p(t_good.get_value(), 0.0, cost_faithful(t_good.get_value(), 0.0) + 0.11),
            radius=0.13, color=EMERALD,
        ))
        path_good = ParametricFunction(
            lambda t: ax3d.c2p(t, 0.0, cost_faithful(t, 0.0) + 0.06),
            t_range=[0.15, 1.64], color=EMERALD, stroke_width=4.6,
        )

        # Right-side Beat 1 diagnostic card (fixed-in-frame)
        card_b1 = eq_card(
            VGroup(
                sans("1. Faithful latent cost", size=16, color=COBALT, weight=BOLD),
                eq(r"J_{\text{pred}}(\text{detour}) < J_{\text{pred}}(\text{collision})", size=21, color=EMERALD),
                sans("The deepest latent valley matches\nthe real physical solution.", size=13.5, color=INK_SECONDARY),
                mono("→ Sharper optimization wins", size=12.5, color=EMERALD, weight=SEMIBOLD),
            ).arrange(DOWN, buff=0.11, aligned_edge=LEFT),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT, pad_x=0.24, pad_y=0.16,
        ).to_corner(UR, buff=0.42).shift(DOWN * 1.35)

        b1_foot = eq_card(
            prose_math(
                sans("Every planner minimizes predicted cost", size=14.5, color=INK_PRIMARY, weight=MEDIUM),
                eq(r"J_{\text{pred}}(U) = \|F(U) - z_{\text{goal}}\|", size=22, color=COBALT),
                sans("— it never sees true physics.", size=14.5, color=INK_PRIMARY, weight=MEDIUM),
                buff=0.09,
            ),
            accent=BORDER_STRONG, bg=BG_ELEVATED, border=BORDER_HAIRLINE, pad_x=0.26, pad_y=0.12,
        ).to_corner(DL, buff=0.36)

        # ── BEAT 1 Animation ───────────────────────────────────────────────────
        self.play(Create(base_plane), Create(surf_faithful), run_time=1.15, rate_func=EASE)
        self.add(dot_good)
        self.add_fixed_in_frame_mobjects(card_b1, b1_foot)
        self.play(
            Create(path_good),
            t_good.animate.set_value(1.64),
            FadeIn(card_b1, shift=LEFT * 0.12),
            FadeIn(b1_foot, shift=UP * 0.08),
            run_time=1.15, rate_func=EASE,
        )
        dot_good.clear_updaters()
        self.move_camera(phi=58 * DEGREES, theta=-44 * DEGREES, run_time=0.95, rate_func=SMOOTH)
        self.wait(0.12)
        self.next_slide()

        # ── BEAT 2: Live 3D Morph Into Inverted/Unfaithful Valley (1B H=5) ────
        # FadeOut Beat 1 HUD FIRST while fixed-in-frame, THEN remove_fixed_in_frame_mobjects!
        self.play(
            FadeOut(card_b1), FadeOut(b1_foot),
            FadeOut(dot_good), FadeOut(path_good),
            run_time=0.40, rate_func=EASE,
        )
        self.remove_fixed_in_frame_mobjects(card_b1, b1_foot)

        # Smooth 3D surface morph: faithful Cobalt bowl flips into inverted Rust bowl!
        self.play(
            Transform(surf_faithful, surf_inverted),
            run_time=1.20, rate_func=SMOOTH,
        )

        # Now animate BOTH planners on the inverted 3D surface:
        # Sharp local optimizer plunges into the deeper WRONG collision valley (-1.66)
        # Noisy CEM spills over into the detour valley (+1.52)
        t_gn = ValueTracker(-0.12)
        ball_gn = always_redraw(lambda: Dot3D(
            ax3d.c2p(t_gn.get_value(), 0.0, cost_inverted(t_gn.get_value(), 0.0) + 0.12),
            radius=0.14, color=RUST,
        ))
        path_gn = ParametricFunction(
            lambda t: ax3d.c2p(-t, 0.0, cost_inverted(-t, 0.0) + 0.06),
            t_range=[0.12, 1.66], color=RUST, stroke_width=4.8,
        )

        t_cem = ValueTracker(0.18)
        ball_cem = always_redraw(lambda: Dot3D(
            ax3d.c2p(t_cem.get_value(), 0.25, cost_inverted(t_cem.get_value(), 0.25) + 0.12),
            radius=0.12, color=COBALT,
        ))
        path_cem = ParametricFunction(
            lambda t: ax3d.c2p(t, 0.25, cost_inverted(t, 0.25) + 0.06),
            t_range=[0.18, 1.54], color=COBALT, stroke_width=3.6,
        )

        card_b2 = eq_card(
            VGroup(
                sans("2. Unfaithful valley (1B, H = 5)", size=16, color=RUST, weight=BOLD),
                eq(r"J_{\text{pred}}(\text{collision}) < J_{\text{pred}}(\text{detour})", size=21, color=RUST),
                prose_math(sans("Sharp local (Ray-GN):", size=13.5, color=RUST, weight=SEMIBOLD), eq(r"r_T = 0.306 / 0.292", size=20, color=RUST), buff=0.08),
                prose_math(sans("Noisy CEM:", size=13.5, color=COBALT, weight=SEMIBOLD), eq(r"r_T = 0.430", size=20, color=COBALT), buff=0.08),
                sans("A sharper planner exploits a wrong\ncost valley harder than noisy search.", size=13, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.10, aligned_edge=LEFT),
            accent=RUST, bg=RUST_SOFT, border=RUST, pad_x=0.24, pad_y=0.16,
        ).to_corner(UR, buff=0.42).shift(DOWN * 1.25)

        cite_foot = eq_card(
            VGroup(
                sans("Planner performance is bounded by how faithfully the latent manifold encodes cost-to-goal.", size=14.5, color=INK_PRIMARY, weight=SEMIBOLD),
                sans("Laiz & Schneider (2026), \"Understanding the Limits of Latent World Models\": task reward ≠ faithful dynamics  ·  ObjectPush: 0.000–0.111", size=12.2, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.07, aligned_edge=LEFT),
            accent=RUST_BORDER, bg=BG_ELEVATED, border=BORDER_STRONG, pad_x=0.26, pad_y=0.12,
        ).to_corner(DL, buff=0.32)
        if cite_foot.width > 12.6:
            cite_foot.scale_to_fit_width(12.6)

        self.add(ball_gn, ball_cem)
        self.add_fixed_in_frame_mobjects(card_b2, cite_foot)
        self.play(
            Create(path_gn), Create(path_cem),
            t_gn.animate.set_value(-1.66),
            t_cem.animate.set_value(1.54),
            FadeIn(card_b2, shift=LEFT * 0.12),
            FadeIn(cite_foot, shift=UP * 0.08),
            run_time=1.15, rate_func=EASE,
        )
        ball_gn.clear_updaters()
        ball_cem.clear_updaters()
        self.move_camera(phi=62 * DEGREES, theta=-58 * DEGREES, run_time=0.95, rate_func=SMOOTH)
        self.wait(0.15)
        self.next_slide()
