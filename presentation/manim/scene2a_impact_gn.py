"""Act 2A (2D Clean Intuition) — Estimating the Gradient (±2 cm Nudges) & Gauss-Newton Direction.
Pure physical intuition, zero forced class-card references, 100% real MathTex:
1. Beat 1: Nudge each action axis by ±2 cm in one parallel forward pass -> observe predicted shift -> sensitivity J_F.
2. Beat 2: Combine J_F + target residual r_k -> solve directly for the Gauss-Newton steering direction d_k.
"""

import numpy as np
from manim import *
from manim_slides import Slide
from theme import *


class Act2a_ImpactAndGN(Slide):
    def construct(self):
        # ── BEAT 1: Measuring the Gradient Without Backprop ───────────────────
        h = heading("Measuring the gradient without backpropagation", size=30)
        sub = subtitle("Nudge each action axis by ±2 cm in one parallel forward pass and watch the predicted state shift.", h, size=17)
        rule = slide_header_rule(2.44)

        l_box = RoundedRectangle(
            width=5.1, height=3.85, corner_radius=0.12,
            fill_color=BG_ELEVATED, fill_opacity=1.0,
            stroke_color=BORDER_HAIRLINE, stroke_width=1.4,
        ).move_to(LEFT * 3.75 + UP * 0.12)
        l_title = prose_math(
            sans("Action space", size=16.5, color=INK_PRIMARY, weight=SEMIBOLD),
            eq(r"U", size=24, color=COBALT),
            buff=0.10,
        ).next_to(l_box.get_top(), DOWN, buff=0.18)

        u_origin = l_box.get_center() + DOWN * 0.18
        u_ax_x = Line(u_origin + LEFT * 1.65, u_origin + RIGHT * 1.65, color=BORDER_STRONG, stroke_width=1.2)
        u_ax_y = Line(u_origin + DOWN * 1.15, u_origin + UP * 1.15, color=BORDER_STRONG, stroke_width=1.2)
        uk_dot = Dot(u_origin, radius=0.10, color=INK_PRIMARY)
        uk_lbl = eq(r"U_k", size=24, color=INK_PRIMARY).next_to(uk_dot, DL, buff=0.10)

        px_p, px_m = u_origin + RIGHT * 1.15, u_origin + LEFT * 1.15
        py_p, py_m = u_origin + UP * 0.90, u_origin + DOWN * 0.90

        arr_xp = Arrow(u_origin, px_p, buff=0.10, color=COBALT, stroke_width=3.0, max_tip_length_to_length_ratio=0.22)
        arr_xm = Arrow(u_origin, px_m, buff=0.10, color=COBALT, stroke_width=3.0, max_tip_length_to_length_ratio=0.22)
        arr_yp = Arrow(u_origin, py_p, buff=0.10, color=EMERALD, stroke_width=3.0, max_tip_length_to_length_ratio=0.22)
        arr_ym = Arrow(u_origin, py_m, buff=0.10, color=EMERALD, stroke_width=3.0, max_tip_length_to_length_ratio=0.22)

        d_xp, d_xm = Dot(px_p, radius=0.085, color=COBALT), Dot(px_m, radius=0.085, color=COBALT)
        d_yp, d_ym = Dot(py_p, radius=0.085, color=EMERALD), Dot(py_m, radius=0.085, color=EMERALD)

        lbl_xp = eq(r"+\varepsilon e_1", size=22, color=COBALT).next_to(d_xp, RIGHT, buff=0.08)
        lbl_xm = eq(r"-\varepsilon e_1", size=22, color=COBALT).next_to(d_xm, LEFT, buff=0.08)
        lbl_yp = eq(r"+\varepsilon e_2", size=22, color=EMERALD).next_to(d_yp, UP, buff=0.08)
        lbl_ym = eq(r"-\varepsilon e_2", size=22, color=EMERALD).next_to(d_ym, DOWN, buff=0.08)

        mid_arr = Arrow(l_box.get_right() + RIGHT * 0.14, RIGHT * 1.05 + UP * 0.12,
                        buff=0.0, color=COBALT, stroke_width=3.0, max_tip_length_to_length_ratio=0.18)
        mid_top = eq(r"\mathcal{P}\text{ (frozen)}", size=24, color=COBALT).next_to(mid_arr, UP, buff=0.14)
        mid_bot = mono("1 batch · 0 backprop", size=12.5, color=INK_SECONDARY, weight=MEDIUM).next_to(mid_arr, DOWN, buff=0.14)

        r_box = RoundedRectangle(
            width=5.35, height=3.85, corner_radius=0.12,
            fill_color=BG_ELEVATED, fill_opacity=1.0,
            stroke_color=BORDER_HAIRLINE, stroke_width=1.4,
        ).move_to(RIGHT * 3.85 + UP * 0.12)
        r_title = prose_math(
            sans("Predicted state space", size=16.5, color=INK_PRIMARY, weight=SEMIBOLD),
            eq(r"F(U)", size=24, color=COBALT),
            buff=0.10,
        ).next_to(r_box.get_top(), DOWN, buff=0.18)

        f_origin = r_box.get_center() + LEFT * 0.45 + DOWN * 0.25
        fk_dot = Dot(f_origin, radius=0.10, color=INK_PRIMARY)
        fk_lbl = eq(r"F(U_k)", size=22, color=INK_PRIMARY).next_to(fk_dot, UL, buff=0.14).shift(LEFT * 0.14 + DOWN * 0.04)

        fx_p = f_origin + np.array([1.25, 0.45, 0.0])
        fx_m = f_origin + np.array([-1.10, -0.40, 0.0])
        fy_p = f_origin + np.array([-0.38, 1.00, 0.0])
        fy_m = f_origin + np.array([0.35, -0.90, 0.0])

        dfx_p, dfx_m = Dot(fx_p, radius=0.085, color=COBALT), Dot(fx_m, radius=0.085, color=COBALT)
        dfy_p, dfy_m = Dot(fy_p, radius=0.085, color=EMERALD), Dot(fy_m, radius=0.085, color=EMERALD)

        chord_1 = Arrow(fx_m, fx_p, buff=0.08, color=COBALT, stroke_width=3.2, max_tip_length_to_length_ratio=0.11)
        chord_2 = Arrow(fy_m, fy_p, buff=0.08, color=EMERALD, stroke_width=3.2, max_tip_length_to_length_ratio=0.12)
        lbl_j1 = eq(r"J_F[:,1]", size=23, color=COBALT).next_to(dfx_p, UP, buff=0.10)
        lbl_j2 = eq(r"J_F[:,2]", size=23, color=EMERALD).next_to(dfy_p, LEFT, buff=0.12)

        zg_pt = r_box.get_center() + RIGHT * 1.95 + UP * 0.85
        zg_star = goal_star(0.18).move_to(zg_pt)
        zg_lbl = eq(r"z_{\text{goal}}", size=23, color=OCHRE).next_to(zg_star, DOWN, buff=0.12)

        fd_eq = eq(
            r"J_F[:, i] \approx \frac{F(U_k + \varepsilon e_i) - F(U_k - \varepsilon e_i)}{2\varepsilon} \qquad (\varepsilon = 2\text{ cm},\;\; 0\text{ backprop})",
            size=30, color=INK_PRIMARY,
        )
        fd_note = sans("One batched forward pass measures how every action nudge moves the predicted world.", size=14.5, color=INK_SECONDARY)
        fd_card = eq_card(
            VGroup(fd_eq, fd_note).arrange(DOWN, buff=0.12),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT_BORDER, pad_x=0.40, pad_y=0.18,
        ).to_edge(DOWN, buff=0.34)

        self.play(FadeIn(h), FadeIn(sub), Create(rule), run_time=0.5, rate_func=EASE)
        self.play(
            FadeIn(l_box), FadeIn(l_title), Create(u_ax_x), Create(u_ax_y), FadeIn(uk_dot), FadeIn(uk_lbl),
            FadeIn(r_box), FadeIn(r_title), FadeIn(fk_dot), FadeIn(fk_lbl),
            FadeIn(zg_star), FadeIn(zg_lbl),
            run_time=0.75, rate_func=EASE,
        )
        self.play(
            GrowArrow(arr_xp), GrowArrow(arr_xm), FadeIn(d_xp), FadeIn(d_xm), FadeIn(lbl_xp), FadeIn(lbl_xm),
            GrowArrow(arr_yp), GrowArrow(arr_ym), FadeIn(d_yp), FadeIn(d_ym), FadeIn(lbl_yp), FadeIn(lbl_ym),
            run_time=0.85, rate_func=EASE,
        )
        self.play(
            GrowArrow(mid_arr), FadeIn(mid_top), FadeIn(mid_bot),
            FadeIn(dfx_p), FadeIn(dfx_m), FadeIn(dfy_p), FadeIn(dfy_m),
            GrowArrow(chord_1), GrowArrow(chord_2), FadeIn(lbl_j1), FadeIn(lbl_j2),
            run_time=0.95, rate_func=EASE,
        )
        self.play(FadeIn(fd_card, shift=UP * 0.10), run_time=0.6, rate_func=EASE)
        self.next_slide()

        # ── BEAT 2: Turn Local Sensitivity J_F Into Steering Direction d_k ────
        sub2 = prose_math(
            sans("Combine local sensitivity", size=17, color=INK_SECONDARY),
            eq(r"J_F", size=23, color=COBALT),
            sans("and target gap", size=17, color=INK_SECONDARY),
            eq(r"r_k", size=23, color=OCHRE),
            sans("to solve directly for the steering direction", size=17, color=INK_SECONDARY),
            eq(r"d_k.", size=23, color=EMERALD),
            buff=0.09,
        ).next_to(h, DOWN, buff=0.13, aligned_edge=LEFT)

        res_arr = DashedLine(f_origin, zg_pt, color=OCHRE, stroke_width=2.6)
        res_lbl = eq(r"r_k = F(U_k) - z_{\text{goal}}", size=22, color=OCHRE).move_to(r_box.get_center() + RIGHT * 1.10 + DOWN * 0.92)

        dk_end = u_origin + np.array([1.35, 0.72, 0.0])
        dk_arr = Arrow(u_origin, dk_end, buff=0.08, color=EMERALD, stroke_width=4.2, max_tip_length_to_length_ratio=0.18)
        dk_lbl = eq(r"d_k", size=28, color=EMERALD).next_to(dk_end, UR, buff=0.06)

        gn_eq = eq(
            r"d_k = \arg\min_{d} \tfrac{1}{2}\big\|W_k^{1/2}(J_F d + r_k)\big\|_2^2 + \tfrac{\lambda_k}{2}\|d\|_2^2",
            size=31, color=INK_PRIMARY,
        )
        gn_note = sans("Damped Gauss–Newton solves for the best local action step directly — no trial-and-error swarm.", size=14.5, color=INK_SECONDARY)
        gn_card = eq_card(
            VGroup(gn_eq, gn_note).arrange(DOWN, buff=0.12),
            accent=EMERALD, bg=EMERALD_SOFT, border=EMERALD, pad_x=0.40, pad_y=0.18,
        ).to_edge(DOWN, buff=0.34)

        perturb_dim = VGroup(arr_xp, arr_xm, arr_yp, arr_ym, d_xp, d_xm, d_yp, d_ym, lbl_xp, lbl_xm, lbl_yp, lbl_ym)
        self.play(
            FadeOut(sub), FadeIn(sub2),
            dim(perturb_dim, 0.22),
            Create(res_arr), FadeIn(res_lbl),
            GrowArrow(dk_arr), FadeIn(dk_lbl),
            FadeOut(fd_card), FadeIn(gn_card, shift=UP * 0.10),
            run_time=0.95, rate_func=EASE,
        )
        self.next_slide()
