"""Appendix A1 (ThreeDSlide) — True 3D Cost-Bowl Clipping Plateau (±10 cm / ρ = 0.10 m).
Kept strictly in Q&A Appendix A1 (not a main 5-minute slide).
100% real MathTex + strict FadeOut-before-remove_fixed_in_frame_mobjects ordering.
"""

import numpy as np
from manim import *
from manim_slides import ThreeDSlide
from theme import *


class AppA1_Clipping3D(ThreeDSlide):
    def construct(self):
        h = heading("Appendix A1 · Clipped action shelf (±10 cm saturation boundary)", size=28)
        sub = prose_math(
            sans("Outside", size=16.5, color=INK_SECONDARY),
            eq(r"\pm 10\text{ cm}", size=22, color=RUST),
            sans("per axis, RoboJEPA clips inputs before", size=16.5, color=INK_SECONDARY),
            eq(r"\mathcal{P}:", size=23, color=COBALT),
            sans("predicted cost turns flat", size=16.5, color=INK_SECONDARY),
            eq(r"(\partial J / \partial u = 0).", size=22, color=RUST),
            buff=0.08,
        ).next_to(h, DOWN, buff=0.12, aligned_edge=LEFT)
        rule = slide_header_rule(2.44)
        self.add_fixed_in_frame_mobjects(h, sub, rule)

        self.set_camera_orientation(phi=62 * DEGREES, theta=-48 * DEGREES, zoom=0.86)

        ax3d = ThreeDAxes(
            x_range=[-3.2, 3.2, 1],   # 1 unit = 10 cm  ->  [-30cm, +30cm]
            y_range=[-3.2, 3.2, 1],
            z_range=[0.0, 2.6, 1],
            x_length=6.0,
            y_length=6.0,
            z_length=2.6,
            axis_config={"color": BORDER_STRONG, "stroke_width": 1.0, "include_tip": False},
        ).shift(DOWN * 0.65 + LEFT * 0.45)

        gx, gy = 0.65, 0.45

        def clipped_cost(u, v):
            cu = np.clip(u, -1.0, 1.0)
            cv = np.clip(v, -1.0, 1.0)
            return 0.42 * ((cu - gx) ** 2 + (cv - gy) ** 2) + 0.35

        valley_surf = Surface(
            lambda u, v: ax3d.c2p(u, v, clipped_cost(u, v)),
            u_range=[-1.0, 1.0],
            v_range=[-1.0, 1.0],
            resolution=(16, 16),
            checkerboard_colors=[COBALT_SOFT, "#CFE2FA"],
            fill_opacity=0.88,
            stroke_color=COBALT,
            stroke_width=0.75,
        )

        shelf_surf = Surface(
            lambda u, v: ax3d.c2p(u, v, clipped_cost(u, v)),
            u_range=[-2.8, 2.8],
            v_range=[-2.8, 2.8],
            resolution=(24, 24),
            checkerboard_colors=[RUST_SOFT, "#F7E2DF"],
            fill_opacity=0.52,
            stroke_color=RUST_BORDER,
            stroke_width=0.55,
        )

        ring_wide = ParametricFunction(
            lambda t: ax3d.c2p(2.7 * np.cos(t), 2.7 * np.sin(t), 0.02),
            t_range=[0, TAU], color=RUST, stroke_width=2.4,
        )
        ring_ball = ParametricFunction(
            lambda t: ax3d.c2p(1.0 * np.cos(t), 1.0 * np.sin(t), 0.05),
            t_range=[0, TAU], color=COBALT, stroke_width=3.6,
        )

        wide_coords = [(-2.2, 1.6), (2.3, 1.4), (2.1, -1.8), (-1.9, -2.0), (0.3, 2.4), (-2.4, -0.3)]
        wide_dots = VGroup(*[Dot3D(ax3d.c2p(u, v, clipped_cost(u, v) + 0.06), radius=0.09, color=RUST) for u, v in wide_coords])

        ball_coords = [(0.55, 0.35), (0.75, 0.50), (0.40, 0.55), (0.62, 0.25), (0.70, 0.42), (0.50, 0.48)]
        ball_dots = VGroup(*[Dot3D(ax3d.c2p(u, v, clipped_cost(u, v) + 0.06), radius=0.09, color=EMERALD) for u, v in ball_coords])

        stat_wide = eq_card(
            VGroup(
                prose_math(sans("Wide action ball", size=15.5, color=RUST, weight=BOLD), eq(r"\rho = 0.30\text{ m}:", size=22, color=RUST), sans("blind shelf overshoot", size=15.5, color=RUST, weight=BOLD), buff=0.08),
                prose_math(sans("39–66% of steps exceed", size=13.5, color=INK_SECONDARY), eq(r"10\text{ cm}", size=20, color=INK_PRIMARY), sans("· 1B stalls", size=13.5, color=INK_SECONDARY), eq(r"(p = 0.77)", size=20, color=RUST), buff=0.08),
            ).arrange(DOWN, buff=0.08, aligned_edge=LEFT),
            accent=RUST, bg=RUST_SOFT, border=RUST, pad_x=0.26, pad_y=0.14,
        ).to_corner(DL, buff=0.38)

        stat_ball = eq_card(
            VGroup(
                prose_math(sans("Identifiable ball", size=15.5, color=COBALT, weight=BOLD), eq(r"\rho = 0.10\text{ m}:", size=22, color=COBALT), sans("zero-compute fix", size=15.5, color=COBALT, weight=BOLD), buff=0.08),
                prose_math(
                    sans("CEM-3:", size=13.5, color=INK_SECONDARY),
                    eq(r"0.495 \to 0.677\;(p=0.025)", size=20, color=COBALT),
                    sans("· Ray-GN 1B:", size=13.5, color=INK_SECONDARY),
                    eq(r"0.673 \to 0.741\;(p=0.028)", size=20, color=EMERALD),
                    buff=0.08,
                ),
            ).arrange(DOWN, buff=0.08, aligned_edge=LEFT),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT, pad_x=0.26, pad_y=0.14,
        ).to_corner(DL, buff=0.38)

        self.play(Create(shelf_surf), Create(valley_surf), Create(ring_wide), run_time=1.25, rate_func=EASE)
        self.add_fixed_in_frame_mobjects(stat_wide)
        self.play(
            LaggedStart(*[FadeIn(d) for d in wide_dots], lag_ratio=0.08),
            FadeIn(stat_wide, shift=UP * 0.08),
            run_time=0.85, rate_func=EASE,
        )
        self.move_camera(phi=56 * DEGREES, theta=-30 * DEGREES, run_time=1.0, rate_func=SMOOTH)
        self.next_slide()

        # FadeOut stat_wide FIRST while fixed-in-frame, THEN remove_fixed_in_frame_mobjects!
        self.play(FadeOut(stat_wide), run_time=0.28)
        self.remove_fixed_in_frame_mobjects(stat_wide)
        self.add_fixed_in_frame_mobjects(stat_ball)
        self.play(
            Transform(ring_wide, ring_ball),
            Transform(wide_dots, ball_dots),
            shelf_surf.animate.set_opacity(0.20),
            FadeIn(stat_ball, shift=UP * 0.08),
            run_time=1.15, rate_func=SMOOTH,
        )
        self.move_camera(phi=64 * DEGREES, theta=-58 * DEGREES, run_time=1.0, rate_func=SMOOTH)
        self.next_slide()
