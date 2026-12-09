"""Act 2B (ThreeDSlide) — The Problem With the Gradient: Curved Latent Geometry Shrinks 1x Steps.
Pure geometric intuition (zero Armijo/Card-5 jargon):
Shows the curved 3D manifold M over the Action Plane -> tangent projection foreshortens Plain GN 1x -> 24.8 cm stall.
"""

import numpy as np
from manim import *
from manim_slides import ThreeDSlide
from theme import *


class Act2b_GradientProblem3D(ThreeDSlide):
    def construct(self):
        h = heading("The problem with the gradient: curvature shrinks 1× steps", size=29)
        sub = subtitle("A linear gradient step assumes a flat space — on a curved latent manifold, 1× stops way too short.", h, size=16.8)
        rule = slide_header_rule(2.44)
        self.add_fixed_in_frame_mobjects(h, sub, rule)

        self.set_camera_orientation(phi=63 * DEGREES, theta=-52 * DEGREES, zoom=0.88)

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
        lift_0 = DashedLine(a0, m0, color=COBALT_MID, stroke_width=2.0)
        chord_r = DashedLine(m0, mg, color=INK_MUTED, stroke_width=2.0)

        dz_du = -0.48 * u0
        def tangent_pt(du, dv):
            u, v = u0 + du, v0 + dv
            z = (1.65 - 0.24 * (u0 ** 2) - 0.14 * (v0 ** 2)) + dz_du * du
            return axes3d.c2p(u, v, z)

        tangent_plane = Surface(
            lambda du, dv: tangent_pt(du, dv),
            u_range=[-0.45, 2.35], v_range=[-1.15, 1.15], resolution=(8, 6),
            checkerboard_colors=[COBALT_SOFT, COBALT_BORDER],
            fill_opacity=0.22, stroke_color=COBALT, stroke_width=0.9,
        )

        t_vec = tangent_pt(1.0, 0.0) - m0
        t_hat = t_vec / np.linalg.norm(t_vec)
        p_gn1 = m0 + t_hat * float(np.dot(mg - m0, t_hat))

        perp_drop = DashedLine(mg, p_gn1, color=RUST, stroke_width=2.2)
        gn1_arrow = Arrow3D(start=m0, end=p_gn1, color=RUST, thickness=0.032, height=0.22, base_radius=0.08)
        gn1_dot = Dot3D(p_gn1, radius=0.10, color=RUST)

        plain_card = framed_image(
            "reach_plain_gn_s0_final.png", height=1.88,
            border_color=RUST, caption="Plain Gauss–Newton (1×)",
            metric_tex=r"d_T = 24.8\text{ cm}", metric_color=RUST,
        ).to_corner(UR, buff=0.45).shift(DOWN * 1.25)

        stall_card = eq_card(
            VGroup(
                prose_math(
                    sans("Plain step", size=16.5, color=RUST, weight=SEMIBOLD),
                    eq(r"U_{k+1} = U_k + 1\cdot d_k", size=25, color=RUST),
                    sans("stalls short", size=16.5, color=RUST, weight=SEMIBOLD),
                    buff=0.10,
                ),
                sans("Right direction, wrong length — curvature foreshortens linear steps to millimeters.", size=13.8, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.10, aligned_edge=LEFT),
            accent=RUST, bg=RUST_SOFT, border=RUST_BORDER, pad_x=0.30, pad_y=0.14,
        ).to_corner(DL, buff=0.38)

        self.play(Create(action_plane), Create(manifold_surf), run_time=1.15, rate_func=EASE)
        self.play(
            FadeIn(dot_a0), Create(lift_0), FadeIn(dot_m0), FadeIn(dot_mg), Create(chord_r),
            Create(tangent_plane),
            run_time=0.85, rate_func=EASE,
        )
        self.add_fixed_in_frame_mobjects(plain_card, stall_card)
        self.play(
            Create(perp_drop), FadeIn(gn1_arrow), FadeIn(gn1_dot),
            FadeIn(plain_card, shift=LEFT * 0.14),
            FadeIn(stall_card, shift=UP * 0.08),
            run_time=0.95, rate_func=EASE,
        )
        self.move_camera(phi=59 * DEGREES, theta=-38 * DEGREES, run_time=1.1, rate_func=SMOOTH)
        self.next_slide()
