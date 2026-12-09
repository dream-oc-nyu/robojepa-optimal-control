"""Act 2D (ThreeDSlide — Slide 10) — Ray Forecasting Payoff on the 3D Latent Manifold!
Cuts right back to the curved 3D manifold, marks the candidate ray steps symbolically along the
action-plane axis (α_1 .. α_5, α*) so viewers immediately see the discrete parallel selections,
and highlights the chosen α* landing cleanly on z_goal (24.8 cm -> 0.38 cm, 65x drop).
"""

import numpy as np
from manim import *
from manim_slides import ThreeDSlide
from theme import *


class Act2d_RayPayoff3D(ThreeDSlide):
    def construct(self):
        h = heading("Ray forecasting on the 3D manifold: one sweep leaps across", size=29)
        sub = subtitle("Six step lengths evaluated in one parallel forward pass glide over the curve onto the goal.", h, size=16.8)
        rule = slide_header_rule(2.44)
        self.add_fixed_in_frame_mobjects(h, sub, rule)

        self.set_camera_orientation(phi=60 * DEGREES, theta=-40 * DEGREES, zoom=0.88)

        axes3d = ThreeDAxes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-2.4, 2.4, 1],
            z_range=[-1.4, 2.4, 1],
            x_length=6.6,
            y_length=4.8,
            z_length=3.6,
            axis_config={"color": BORDER_STRONG, "stroke_width": 1.0, "include_tip": False},
        ).shift(DOWN * 0.35 + LEFT * 0.45)

        def manifold_pt(u, v):
            return axes3d.c2p(u, v, 1.65 - 0.24 * (u ** 2) - 0.14 * (v ** 2))

        def action_pt(u, v):
            return axes3d.c2p(u, v, -1.15)

        action_plane = Surface(
            lambda u, v: action_pt(u, v),
            u_range=[-2.6, 2.6], v_range=[-1.8, 1.8], resolution=(10, 8),
            checkerboard_colors=[BG_SURFACE, "#E7E3DA"],
            fill_opacity=0.88, stroke_color=BORDER_STRONG, stroke_width=0.6,
        )

        manifold_surf = Surface(
            lambda u, v: manifold_pt(u, v),
            u_range=[-2.6, 2.6], v_range=[-1.8, 1.8], resolution=(22, 16),
            checkerboard_colors=[COBALT_SOFT, "#DCE9FA"],
            fill_opacity=0.78, stroke_color=COBALT_MID, stroke_width=0.65,
        )

        u0, v0 = -2.25, 0.0
        ug, vg = 2.15, 0.0
        a0, m0, mg = action_pt(u0, v0), manifold_pt(u0, v0), manifold_pt(ug, vg)

        dot_a0 = Dot3D(a0, radius=0.09, color=COBALT)
        dot_m0 = Dot3D(m0, radius=0.11, color=COBALT)
        dot_mg = Dot3D(mg, radius=0.14, color=OCHRE_FILL)
        lift_0 = DashedLine(a0, m0, color=COBALT_MID, stroke_width=1.8)
        chord_r = DashedLine(m0, mg, color=INK_MUTED, stroke_width=1.6)

        # Dimmed ghost of the stalled 1x tangent step for direct visual contrast
        dz_du = -0.48 * u0
        def tangent_pt(du, dv):
            u, v = u0 + du, v0 + dv
            z = (1.65 - 0.24 * (u0 ** 2) - 0.14 * (v0 ** 2)) + dz_du * du
            return axes3d.c2p(u, v, z)

        tangent_plane = Surface(
            lambda du, dv: tangent_pt(du, dv),
            u_range=[-0.45, 2.35], v_range=[-1.15, 1.15], resolution=(8, 6),
            checkerboard_colors=[COBALT_SOFT, COBALT_BORDER],
            fill_opacity=0.10, stroke_color=COBALT, stroke_width=0.5,
        )
        t_vec = tangent_pt(1.0, 0.0) - m0
        t_hat = t_vec / np.linalg.norm(t_vec)
        p_gn1 = m0 + t_hat * float(np.dot(mg - m0, t_hat))
        gn1_arrow = Arrow3D(start=m0, end=p_gn1, color=RUST_BORDER, thickness=0.025, height=0.18, base_radius=0.06)

        # Evenly readable candidate ray points along the Action Plane axis + symbolic hints (α_1 .. α_5, α*)
        ray_us = [-1.82, -1.12, -0.35, 0.48, 1.32, 2.08]
        ray_syms = [r"\alpha_1", r"\alpha_2", r"\alpha_3", r"\alpha_4", r"\alpha_5", r"\alpha^\star"]

        action_ray = Line(action_pt(u0, 0), action_pt(ug, 0), color=EMERALD, stroke_width=3.6)
        action_ticks = VGroup(*[
            Line(action_pt(u, -0.14), action_pt(u, 0.14), color=EMERALD if i >= 3 else COBALT_MID, stroke_width=2.0)
            for i, u in enumerate(ray_us)
        ])
        action_ray_dots = VGroup(*[
            Dot3D(action_pt(u, 0), radius=0.095 if i == 5 else 0.072, color=EMERALD if i >= 3 else COBALT)
            for i, u in enumerate(ray_us)
        ])

        # Symbolic step hints anchored right along the action-plane ray axis (billboarded to always stay crisp!)
        axis_hints = VGroup()
        for i, (u, tex) in enumerate(zip(ray_us, ray_syms)):
            is_best = (i == 5)
            lbl = eq(
                tex,
                size=26 if is_best else 21,
                color=EMERALD if is_best else (EMERALD_MID if i >= 3 else COBALT),
            )
            v_off = -0.70 if is_best else -0.48
            lbl.move_to(action_pt(u, v_off) + OUT * 0.04)
            axis_hints.add(lbl)

        # Compact symbolic ray-axis caption in front of the action-plane ticks
        ray_axis_lbl = eq(r"U_k + \alpha_i\, d_k", size=21, color=INK_SECONDARY).move_to(action_pt(0.10, -1.12) + OUT * 0.04)

        # Selection ring highlighting the chosen α* on the action plane!
        best_ring = ParametricFunction(
            lambda t: action_pt(ray_us[-1] + 0.24 * np.cos(t), 0.24 * np.sin(t)) + OUT * 0.03,
            t_range=[0, TAU], color=EMERALD, stroke_width=3.2,
        )

        ray_lifts = VGroup(*[
            DashedLine(
                action_pt(u, 0), manifold_pt(u, 0),
                color=EMERALD if i == 5 else EMERALD_MID,
                stroke_width=2.6 if i == 5 else 1.6,
            )
            for i, u in enumerate(ray_us)
        ])
        manifold_ray_dots = VGroup(*[
            Dot3D(manifold_pt(u, 0), radius=0.11 if i == 5 else (0.09 if i >= 3 else 0.072), color=EMERALD if i >= 3 else COBALT)
            for i, u in enumerate(ray_us)
        ])
        geodesic = ParametricFunction(
            lambda t: manifold_pt(t, 0) + OUT * 0.05,
            t_range=[u0, ug], color=EMERALD, stroke_width=5.2,
        )

        # Fixed-in-frame before/after real RoboCasa robot photos
        plain_card = framed_image(
            "reach_plain_gn_s0_final.png", height=1.80,
            border_color=RUST, caption="Plain Gauss–Newton (1×)",
            metric_tex=r"d_T = 24.8\text{ cm}", metric_color=RUST,
        ).to_corner(UR, buff=0.45).shift(DOWN * 1.15)

        ray_card = framed_image(
            "reach_ray_gn_s0_final.png", height=1.80,
            border_color=EMERALD, caption="Ray-GN (278 rollouts)",
            metric_tex=r"d_T = 0.38\text{ cm}", metric_color=EMERALD,
        ).next_to(plain_card, DOWN, buff=0.20)

        ray_eq = eq(
            r"U_{\text{try}}(\alpha_i) = \Pi_{\mathcal{C}}(U_k + \alpha_i\, d_k), \quad \alpha_i \in \{0.25,\, 1,\, 2,\, 4,\, 8,\, 16\}",
            size=25.5, color=INK_PRIMARY,
        )
        eq_grp = eq_card(ray_eq, accent=EMERALD, bg=EMERALD_SOFT, border=EMERALD, pad_x=0.30, pad_y=0.14).to_corner(DL, buff=0.36)

        stat_line = prose_math(
            sans("70–85% of steps pick", size=14.5, color=EMERALD, weight=SEMIBOLD),
            eq(r"\alpha^\star \ge 4", size=22, color=EMERALD),
            sans("|", size=16, color=BORDER_STRONG, weight=BOLD),
            eq(r"24.8 \to 0.38\text{ cm}\;(65\times\text{ drop})", size=22, color=EMERALD),
            buff=0.12,
        ).next_to(eq_grp, UP, buff=0.10, aligned_edge=LEFT)

        # Register billboarded 3D symbolic axis hints so they remain crisp while the camera orbits!
        self.add_fixed_orientation_mobjects(*axis_hints, ray_axis_lbl)
        # Keep them invisible until the ray sweep introduces them cleanly
        for m in [*axis_hints, ray_axis_lbl]:
            m.set_opacity(0)

        self.add(action_plane, manifold_surf, tangent_plane, dot_a0, lift_0, dot_m0, dot_mg, chord_r, gn1_arrow)
        self.add_fixed_in_frame_mobjects(plain_card)

        self.play(
            Create(action_ray),
            LaggedStart(*[Create(tk) for tk in action_ticks], lag_ratio=0.06),
            LaggedStart(*[FadeIn(d) for d in action_ray_dots], lag_ratio=0.06),
            LaggedStart(*[lbl.animate.set_opacity(1.0) for lbl in axis_hints], lag_ratio=0.07),
            ray_axis_lbl.animate.set_opacity(0.90),
            LaggedStart(*[Create(l) for l in ray_lifts], lag_ratio=0.07),
            Create(geodesic),
            LaggedStart(*[FadeIn(d) for d in manifold_ray_dots], lag_ratio=0.08),
            run_time=1.40, rate_func=EASE,
        )
        self.add_fixed_in_frame_mobjects(ray_card, eq_grp, stat_line)
        self.play(
            Create(best_ring),
            FadeIn(ray_card, shift=LEFT * 0.14),
            FadeIn(eq_grp, shift=UP * 0.08),
            FadeIn(stat_line, shift=UP * 0.06),
            run_time=0.75, rate_func=EASE,
        )
        self.move_camera(phi=62 * DEGREES, theta=-52 * DEGREES, run_time=1.05, rate_func=SMOOTH)
        self.wait(0.15)
        self.next_slide()
