"""Act 4 — Reward-vs-Rollouts Pareto Frontiers & Frozen Scaling (22M -> 300M -> 1B).
2 clean high-impact beats, BOTH plotting Reward r_T (higher is better) + explicit Pareto frontier curves,
zero calibration detour on main slides (clean pointer to Appendix A1):
1. Beat 1: Controlled Same-GPU H=1 Reach Pareto (RTX 8000, 300M) with Reward r_T y-axis + Pareto curve + 22M/300M/1B strip.
2. Beat 2: Unified 20-seed ObjectReach Pareto (Reward r_T vs rollouts) with explicit Pareto frontier (Ray-GN 1B + Smoothed GN+Patch 300M),
           real 1B robot frame, compact 300M -> 1B scaling box, and quiet Appendix A1 marker.
"""

import math
import numpy as np
from manim import *
from manim_slides import Slide
from theme import *


class Act3_SingleStepScaling(Slide):
    def construct(self):
        # ── BEAT 1: Same-GPU Reach Pareto Frontier (Reward r_T, higher better) ─
        h = heading("Same GPU, 300M frozen model: Pareto-optimal in 28× fewer rollouts", size=28)
        sub = prose_math(
            sans("Reward", size=17, color=INK_SECONDARY),
            eq(r"r_T = \max\!\left(0,\, 1 - d_T/d_0\right)", size=23, color=COBALT),
            sans("(higher is better) vs. rollouts on single-step Reach — RTX 8000.", size=17, color=INK_SECONDARY),
            buff=0.09,
        ).next_to(h, DOWN, buff=0.12, aligned_edge=LEFT)
        rule = slide_header_rule(2.44)

        # Log-x (10^2 .. 10^4.15) vs linear-y Reward r_T (0.0 .. 1.08, higher is better!)
        ax = Axes(
            x_range=[2.0, 4.15, 0.5],
            y_range=[0.0, 1.08, 0.2],
            x_length=7.35,
            y_length=4.42,
            axis_config={"color": INK_SECONDARY, "stroke_width": 1.6, "include_tip": False},
        ).move_to(LEFT * 1.95 + DOWN * 0.64)

        grid = VGroup()
        for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            if yv > 0:
                grid.add(DashedLine(ax.c2p(2.0, yv), ax.c2p(4.15, yv), color=BORDER_HAIRLINE, stroke_width=0.9))
            grid.add(mono(f"{yv:.1f}", size=12.5, color=INK_MUTED).next_to(ax.c2p(2.0, yv), LEFT, buff=0.12))

        for xv, xtex in [(2.0, r"10^2"), (2.477, r"300"), (3.0, r"10^3"), (3.477, r"3\text{k}"), (4.0, r"10^4")]:
            grid.add(DashedLine(ax.c2p(xv, 0.0), ax.c2p(xv, 1.08), color=BORDER_HAIRLINE, stroke_width=0.85))
            grid.add(eq(xtex, size=20, color=INK_MUTED).next_to(ax.c2p(xv, 0.0), DOWN, buff=0.14))

        xlbl = sans("Planner rollouts / episode (log scale)", size=14.5, color=INK_SECONDARY).next_to(ax.x_axis, DOWN, buff=0.46)
        ylbl = prose_math(
            sans("Mean reward", size=14.5, color=INK_SECONDARY),
            eq(r"r_T", size=22, color=COBALT),
            sans("(higher better)", size=14.5, color=INK_SECONDARY),
            buff=0.08,
        ).rotate(PI / 2).next_to(ax, LEFT, buff=0.58)

        # Audited 300M same-GPU Reach (n=4, RTX 8000): (rollouts/eq_fwd, r_T)
        pt_plain = ax.c2p(math.log10(215), 0.1460)
        pt_lcem  = ax.c2p(math.log10(640), 0.8900)
        pt_adam  = ax.c2p(math.log10(740), 0.9577)
        pt_hcem  = ax.c2p(math.log10(8704), 0.9797)
        pt_ray   = ax.c2p(math.log10(278), 0.9865)

        # Explicit Pareto frontier (top-left non-dominated boundary: vertical drop from Ray-GN + horizontal dominance across rollouts!)
        pareto_pts = [
            ax.c2p(math.log10(215), 0.1460),
            ax.c2p(math.log10(278), 0.9865),
            ax.c2p(4.08, 0.9865),
        ]
        pareto_line = VMobject(color=EMERALD, stroke_width=2.6, stroke_opacity=0.78).set_points_as_corners(pareto_pts)
        pareto_dash = DashedVMobject(pareto_line, num_dashes=34)
        pareto_tag = mono("Pareto frontier", size=12, color=EMERALD, weight=BOLD).move_to(ax.c2p(3.55, 1.035))

        # Dominated-region gentle hint badge tucked cleanly in open bottom-right corner
        better_badge = eq_card(
            prose_math(eq(r"\nwarrow", size=21, color=EMERALD), sans("Better (higher reward, fewer rollouts)", size=11.8, color=EMERALD, weight=SEMIBOLD), buff=0.07),
            accent=EMERALD, bg=EMERALD_SOFT, border=EMERALD, pad_x=0.14, pad_y=0.07,
        ).move_to(ax.c2p(3.64, 0.11))

        d_plain = Dot(pt_plain, radius=0.105, color=RUST)
        l_plain = VGroup(
            sans("Plain GN (1×)", size=14.0, color=RUST, weight=SEMIBOLD),
            mono("0.146 · 215 roll · 23 s", size=11.5, color=RUST),
        ).arrange(DOWN, buff=0.03, aligned_edge=LEFT).next_to(d_plain, RIGHT, buff=0.15).shift(UP * 0.18)

        d_lcem = Dot(pt_lcem, radius=0.09, color=INK_SECONDARY)
        l_lcem = VGroup(
            sans("Light CEM", size=13.8, color=INK_SECONDARY, weight=SEMIBOLD),
            mono("0.890 · 640 roll · 39 s", size=11.5, color=INK_MUTED),
        ).arrange(DOWN, buff=0.03, aligned_edge=LEFT).move_to(ax.c2p(math.log10(1600), 0.64))
        arr_lcem = Line(d_lcem.get_bottom() + DR * 0.03, l_lcem.get_top() + LEFT * 0.72, color=BORDER_STRONG, stroke_width=1.2)

        d_adam = Dot(pt_adam, radius=0.09, color=INK_SECONDARY)
        l_adam = VGroup(
            sans("Backprop Adam", size=13.8, color=INK_SECONDARY, weight=SEMIBOLD),
            mono("0.958 · 84 s (5.3× bwd)", size=11.5, color=INK_MUTED),
        ).arrange(DOWN, buff=0.03, aligned_edge=LEFT).move_to(ax.c2p(math.log10(1900), 0.83))
        arr_adam = Line(d_adam.get_right() + DOWN * 0.02, l_adam.get_left() + LEFT * 0.04, color=BORDER_STRONG, stroke_width=1.2)

        d_hcem = Dot(pt_hcem, radius=0.105, color=RUST)
        l_hcem = VGroup(
            sans("Heavy CEM", size=14.0, color=RUST, weight=SEMIBOLD),
            mono("0.980 · 8,704 roll · 527 s", size=11.5, color=RUST),
        ).arrange(DOWN, buff=0.03, aligned_edge=RIGHT).move_to(ax.c2p(math.log10(6600), 0.56))
        arr_hcem = Arrow(l_hcem.get_top() + RIGHT * 0.70, d_hcem.get_bottom() + DOWN * 0.05, buff=0.05, color=RUST, stroke_width=1.6, max_tip_length_to_length_ratio=0.14)

        # Ray-GN hero marker sitting right on the top-left Pareto knee!
        ray_halo = Circle(radius=0.22, color=COBALT, fill_color=COBALT_SOFT, fill_opacity=0.88, stroke_width=1.9).move_to(pt_ray)
        d_ray = Dot(pt_ray, radius=0.11, color=COBALT)
        l_ray = eq_card(
            VGroup(
                sans("Ray-GN (ours · 0 backprop)", size=14.0, color=COBALT, weight=BOLD),
                prose_math(
                    eq(r"r_T = 0.987", size=20.5, color=EMERALD),
                    mono("· 278 roll · 22 s", size=11.5, color=COBALT, weight=SEMIBOLD),
                    buff=0.08,
                ),
            ).arrange(DOWN, buff=0.04, aligned_edge=LEFT),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT, pad_x=0.18, pad_y=0.10,
        ).move_to(ax.c2p(math.log10(1320), 0.39))
        arr_ray = Arrow(l_ray.get_top() + LEFT * 1.15, pt_ray + DOWN * 0.22 + RIGHT * 0.08, buff=0.04, color=COBALT, stroke_width=2.2, max_tip_length_to_length_ratio=0.08)

        lift_arr = CurvedArrow(pt_plain + LEFT * 0.08 + UP * 0.14, pt_ray + LEFT * 0.12 + DOWN * 0.22, angle=-0.16, color=EMERALD, stroke_width=2.6)
        lift_lbl = eq(r"6.8\times", size=21, color=EMERALD).move_to(ax.c2p(2.20, 0.58))

        # Right column: Same-GPU frozen scale strip (showing Reward r_T, zero calibration detour!)
        r_panel = RoundedRectangle(
            width=4.05, height=4.45, corner_radius=0.12,
            fill_color=BG_ELEVATED, fill_opacity=1.0,
            stroke_color=BORDER_HAIRLINE, stroke_width=1.4,
        ).move_to(RIGHT * 4.45 + DOWN * 0.64)
        r_hdr = sans("Ray-GN across frozen scales", size=16.5, color=INK_PRIMARY, weight=SEMIBOLD).next_to(r_panel.get_top(), DOWN, buff=0.22)
        r_sub = mono("Same RTX 8000 · H = 1 Reach", size=11.8, color=INK_MUTED).next_to(r_hdr, DOWN, buff=0.06)

        def scale_row(tag, rew_tex, time_str, accent, bg):
            box = RoundedRectangle(width=3.55, height=0.92, corner_radius=0.09, fill_color=bg, fill_opacity=1.0, stroke_color=accent, stroke_width=1.4)
            left_t = mono(tag, size=18, color=accent, weight=BOLD).align_to(box, LEFT).shift(RIGHT * 0.18).set_y(box.get_y())
            right_v = VGroup(
                eq(rew_tex, size=24, color=INK_PRIMARY),
                mono(time_str, size=11.5, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.04, aligned_edge=RIGHT).align_to(box, RIGHT).shift(LEFT * 0.18).set_y(box.get_y())
            return VGroup(box, left_t, right_v)

        row_22  = scale_row("22M",  r"r_T = 0.980", "304 roll · 6 s",  COBALT, COBALT_SOFT)
        row_300 = scale_row("300M", r"r_T = 0.987", "278 roll · 22 s", EMERALD, EMERALD_SOFT)
        row_1b  = scale_row("1B",   r"r_T = 0.921", "332 roll · 52 s", COBALT_MID, BG_SURFACE)
        scale_rows = VGroup(row_22, row_300, row_1b).arrange(DOWN, buff=0.18).next_to(r_sub, DOWN, buff=0.20)
        r_foot = mono("22–24× faster than Heavy CEM", size=12, color=EMERALD, weight=SEMIBOLD).next_to(scale_rows, DOWN, buff=0.18)

        self.play(FadeIn(h), FadeIn(sub), Create(rule), run_time=0.5, rate_func=EASE)
        self.play(Create(grid), Create(ax), FadeIn(xlbl), FadeIn(ylbl), FadeIn(better_badge), run_time=0.75, rate_func=EASE)
        self.play(
            FadeIn(d_plain), FadeIn(l_plain),
            FadeIn(d_lcem), FadeIn(l_lcem), Create(arr_lcem),
            FadeIn(d_adam), FadeIn(l_adam), Create(arr_adam),
            FadeIn(d_hcem), FadeIn(l_hcem), GrowArrow(arr_hcem),
            run_time=0.95, rate_func=EASE,
        )
        self.play(
            Create(pareto_dash), FadeIn(pareto_tag),
            Create(lift_arr), FadeIn(lift_lbl),
            FadeIn(ray_halo, scale=0.6), FadeIn(d_ray), FadeIn(l_ray), GrowArrow(arr_ray),
            run_time=1.0, rate_func=EASE,
        )
        self.play(
            FadeIn(r_panel), FadeIn(r_hdr), FadeIn(r_sub),
            LaggedStart(*[FadeIn(r, shift=LEFT * 0.12) for r in scale_rows], lag_ratio=0.15),
            FadeIn(r_foot),
            run_time=0.85, rate_func=EASE,
        )
        self.wait(0.15)
        self.next_slide()

        # ── BEAT 2: 20-Seed ObjectReach Pareto Frontier + 300M -> 1B Scaling ──
        beat1_all = VGroup(
            ax, grid, xlbl, ylbl, better_badge, pareto_dash, pareto_tag,
            d_plain, l_plain, d_lcem, l_lcem, arr_lcem, d_adam, l_adam, arr_adam,
            d_hcem, l_hcem, arr_hcem, lift_arr, lift_lbl,
            ray_halo, d_ray, l_ray, arr_ray,
            r_panel, r_hdr, r_sub, scale_rows, r_foot,
        )
        h2 = heading("20-seed ObjectReach: Gauss–Newton owns the Pareto frontier", size=29)
        sub2 = prose_math(
            sans("Mean reward", size=17, color=INK_SECONDARY),
            eq(r"r_T", size=23, color=COBALT),
            sans("across 20 object-reach seeds (0/20 dropped); scaling", size=17, color=INK_SECONDARY),
            eq(r"\text{300M} \to \text{1B}", size=22, color=EMERALD),
            sans("lifts Ray-GN significantly.", size=17, color=INK_SECONDARY),
            buff=0.09,
        ).next_to(h2, DOWN, buff=0.12, aligned_edge=LEFT)

        self.play(
            FadeOut(beat1_all),
            FadeOut(h), FadeOut(sub),
            FadeIn(h2), FadeIn(sub2),
            run_time=0.55, rate_func=EASE,
        )

        ax2 = Axes(
            x_range=[2.25, 4.90, 0.5],
            y_range=[0.15, 0.92, 0.10],
            x_length=7.35,
            y_length=4.45,
            axis_config={"color": INK_SECONDARY, "stroke_width": 1.6, "include_tip": False},
        ).move_to(LEFT * 1.95 + DOWN * 0.64)

        grid2 = VGroup()
        for yv in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            grid2.add(DashedLine(ax2.c2p(2.25, yv), ax2.c2p(4.90, yv), color=BORDER_HAIRLINE, stroke_width=0.9))
            grid2.add(mono(f"{yv:.1f}", size=12, color=INK_MUTED).next_to(ax2.c2p(2.25, yv), LEFT, buff=0.12))
        for xv, xtex in [(2.477, r"300"), (3.0, r"10^3"), (3.477, r"3\text{k}"), (4.0, r"10^4"), (4.75, r"56\text{k}")]:
            grid2.add(DashedLine(ax2.c2p(xv, 0.15), ax2.c2p(xv, 0.92), color=BORDER_HAIRLINE, stroke_width=0.85))
            grid2.add(eq(xtex, size=20, color=INK_MUTED).next_to(ax2.c2p(xv, 0.15), DOWN, buff=0.14))

        xlbl2 = sans("Rollouts / episode (log scale)  ·  † matched 20 seeds  ·  action domain details → Appendix A1", size=13.0, color=INK_SECONDARY).next_to(ax2.x_axis, DOWN, buff=0.46)
        ylbl2 = prose_math(
            sans("Mean reward", size=14.5, color=INK_SECONDARY),
            eq(r"r_T", size=23, color=COBALT),
            sans("(higher better)", size=14.5, color=INK_SECONDARY),
            buff=0.08,
        ).rotate(PI / 2).next_to(ax2, LEFT, buff=0.58)

        # Explicit Pareto frontier across all ObjectReach planners (Ray-GN 1B -> Smoothed GN+Patch 300M -> right edge!)
        p_r300  = ax2.c2p(math.log10(265), 0.673)
        p_r1b   = ax2.c2p(math.log10(258), 0.741)
        p_sp300 = ax2.c2p(math.log10(1855), 0.8165)
        p_sp1b  = ax2.c2p(math.log10(1855), 0.7120)

        pf2_line = VMobject(color=EMERALD, stroke_width=2.6, stroke_opacity=0.82).set_points_as_corners([
            p_r1b,
            p_sp300,
            ax2.c2p(4.84, 0.8165),
        ])
        pf2_dash = DashedVMobject(pf2_line, num_dashes=34)
        pf2_lbl = mono("Pareto frontier", size=11.5, color=EMERALD, weight=BOLD).move_to(ax2.c2p(4.48, 0.77))

        def scale_series(roll_300, r300, roll_1b, r1b, color_300, color_1b, name, lbl_dir, lbl_shift=ORIGIN):
            p0 = ax2.c2p(math.log10(roll_300), r300)
            p1 = ax2.c2p(math.log10(roll_1b), r1b)
            d0 = Dot(p0, radius=0.09, color=color_300, fill_opacity=0.85)
            d1 = Dot(p1, radius=0.115, color=color_1b)
            arr = Arrow(p0, p1, buff=0.10, color=color_1b, stroke_width=2.5, max_tip_length_to_length_ratio=0.18)
            txt = VGroup(
                sans(name, size=13.5, color=color_1b, weight=SEMIBOLD),
                mono(f"{r300:.3f} → {r1b:.3f}", size=11.5, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.02, aligned_edge=LEFT if lbl_dir[0] >= 0 else RIGHT).next_to(d1, lbl_dir, buff=0.14).shift(lbl_shift)
            return VGroup(d0, d1, arr, txt)

        s_ocem  = scale_series(56320, 0.230, 56320, 0.396, RUST_BORDER, RUST, "Official CEM†", LEFT, UP * 0.06)
        s_lbfgs = scale_series(5900,  0.301, 5900,  0.545, BORDER_STRONG, INK_SECONDARY, "Multi-Start L-BFGS†", LEFT, UP * 0.05)
        s_cem3  = scale_series(15360, 0.432, 15360, 0.677, BORDER_STRONG, INK_SECONDARY, "3-Iter CEM†", LEFT, UP * 0.06)

        # Teammate Smoothed GN + Patch on the Pareto frontier!
        d_sp300 = Dot(p_sp300, radius=0.10, color=COBALT)
        d_sp1b  = Dot(p_sp1b,  radius=0.105, color=EMERALD)
        arr_sp  = Arrow(p_sp300, p_sp1b, buff=0.09, color=INK_SECONDARY, stroke_width=2.5, max_tip_length_to_length_ratio=0.22)
        lbl_sp  = VGroup(
            sans("Smoothed GN + Patch (team · 1,855 roll)", size=13.0, color=INK_PRIMARY, weight=SEMIBOLD),
            mono("300M 0.817 → 1B 0.712  (0/20 zeros)", size=11.2, color=INK_SECONDARY),
        ).arrange(DOWN, buff=0.02, aligned_edge=LEFT).next_to(d_sp300, RIGHT, buff=0.16).shift(UP * 0.30)
        s_smooth_patch = VGroup(d_sp300, d_sp1b, arr_sp, lbl_sp)

        # Ray-GN hero series at top-left Pareto knee!
        d_r300 = Dot(p_r300, radius=0.10, color=COBALT)
        d_r1b_halo = Circle(radius=0.21, color=EMERALD, fill_color=EMERALD_SOFT, fill_opacity=0.85, stroke_width=1.8).move_to(p_r1b)
        d_r1b  = Dot(p_r1b, radius=0.115, color=EMERALD)
        arr_r  = Arrow(p_r300, p_r1b, buff=0.09, color=EMERALD, stroke_width=3.6, max_tip_length_to_length_ratio=0.28)
        lbl_r300 = mono("300M: 0.673 (265 roll)", size=11.5, color=COBALT, weight=SEMIBOLD).align_to(ax2.c2p(2.33, 0.60), LEFT).set_y(ax2.c2p(2.33, 0.60)[1])
        lbl_r1b = VGroup(
            sans("Ray-GN 1B (ours · 258 roll)", size=14.0, color=EMERALD, weight=BOLD),
            mono("0.741 mean · 0.935 med", size=11.5, color=EMERALD, weight=SEMIBOLD),
        ).arrange(DOWN, buff=0.03, aligned_edge=LEFT).align_to(ax2.c2p(2.33, 0.875), LEFT).set_y(ax2.c2p(2.33, 0.875)[1])

        leg = eq_card(
            prose_math(
                Dot(radius=0.06, color=COBALT),
                mono("300M", size=11.8, color=COBALT, weight=SEMIBOLD),
                eq(r"\longrightarrow", size=20, color=INK_SECONDARY),
                Dot(radius=0.07, color=EMERALD),
                mono("1B frozen", size=11.8, color=EMERALD, weight=SEMIBOLD),
                buff=0.08,
            ),
            accent=BORDER_STRONG, bg=BG_ELEVATED, border=BORDER_HAIRLINE, pad_x=0.16, pad_y=0.08,
        ).move_to(ax2.c2p(2.90, 0.23))

        # Right column: Real 1B Ray-GN frame stacked cleanly above compact 300M -> 1B scaling win card (NO calibration wall!)
        obj_card = framed_image(
            "objreach_1b_raygn_991_final.png", height=2.12,
            border_color=EMERALD, caption="1B Ray-GN · ObjectReach (seed 991)",
            metric_tex=r"r_T = 0.967", metric_color=EMERALD,
        )
        win_card = eq_card(
            VGroup(
                sans("Ray-GN scaling (300M → 1B)", size=14.5, color=EMERALD, weight=BOLD),
                prose_math(eq(r"r_T:\; 0.673 \to 0.741", size=22, color=INK_PRIMARY), mono("(+0.068)", size=12, color=EMERALD, weight=SEMIBOLD), buff=0.08),
                prose_math(mono("14/20 wins", size=12.5, color=INK_SECONDARY), eq(r"(p = 0.028)", size=19.5, color=EMERALD), mono("· med 0.935", size=12, color=EMERALD, weight=SEMIBOLD), buff=0.07),
                mono("Action-ball calibration → Appendix A1", size=11.2, color=COBALT, weight=MEDIUM),
            ).arrange(DOWN, buff=0.08, aligned_edge=LEFT),
            accent=EMERALD, bg=EMERALD_SOFT, border=EMERALD, pad_x=0.20, pad_y=0.14,
        )
        if win_card.width > 4.25:
            win_card.scale_to_fit_width(4.25)
        right_col = Group(obj_card, win_card).arrange(DOWN, buff=0.22).move_to(RIGHT * 4.45 + DOWN * 0.60)

        self.play(Create(grid2), Create(ax2), FadeIn(xlbl2), FadeIn(ylbl2), FadeIn(leg), run_time=0.75, rate_func=EASE)
        self.play(
            FadeIn(s_ocem), FadeIn(s_lbfgs), FadeIn(s_cem3), FadeIn(s_smooth_patch),
            run_time=0.90, rate_func=EASE,
        )
        self.play(
            Create(pf2_dash), FadeIn(pf2_lbl),
            FadeIn(d_r300), FadeIn(lbl_r300),
            GrowArrow(arr_r),
            FadeIn(d_r1b_halo, scale=0.6), FadeIn(d_r1b), FadeIn(lbl_r1b),
            FadeIn(right_col, shift=LEFT * 0.14),
            run_time=1.05, rate_func=EASE,
        )
        self.wait(0.15)
        self.next_slide()
