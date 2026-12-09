"""Act 2C (2D Embodied Flashback) — How Do We Fix Tiny Steps? Confidence / World-Model Faithfulness -> Ray Forecasting!
Flashes right back to the Act 1 robot arm & obstacle stage:
1. Beat 1: Contrast low confidence (tiny cautious verified steps around the obstacle) vs high world-model fidelity (one confident leap).
2. Beat 2: Ray Forecasting — instead of guessing how far to commit, test 0.25x..16x along the gradient ray in one parallel batch!
"""

import numpy as np
from manim import *
from manim_slides import Slide
from theme import *


class Act2c_ConfidenceFlashback(Slide):
    def construct(self):
        # ── BEAT 1: Flashback to Arm & Obstacle — Commit According to Faithfulness ─
        h = heading("Flashback: how far should we commit along that direction?", size=29)
        sub = subtitle("We don't always creep one tiny step at a time — commitment should match world-model fidelity.", h, size=16.8)
        rule = slide_header_rule(2.44)

        def build_mini_stage(box_center, border_col, bg_col, title_txt, tag_txt, tag_col):
            box = RoundedRectangle(
                width=6.05, height=3.80, corner_radius=0.12,
                fill_color=bg_col, fill_opacity=1.0,
                stroke_color=border_col, stroke_width=1.8,
            ).move_to(box_center)

            title = sans(title_txt, size=17, color=tag_col, weight=BOLD).next_to(box.get_top(), DOWN, buff=0.20)
            tag = sans(tag_txt, size=13.5, color=INK_SECONDARY).next_to(box.get_bottom(), UP, buff=0.18)

            # Mini embodied arm + obstacle + goal matching Act 1
            by = box_center[1] - 1.05
            cx = box_center[0]
            base_p  = np.array([cx - 2.35, by, 0.0])
            elbow_p = np.array([cx - 1.78, by + 0.48, 0.0])
            hand_p  = np.array([cx - 1.25, by + 0.22, 0.0])
            goal_p  = np.array([cx + 2.05, by + 0.38, 0.0])

            floor = Line(np.array([cx - 2.65, by - 0.06, 0.0]), np.array([cx + 2.60, by - 0.06, 0.0]),
                         color=BORDER_STRONG, stroke_width=1.5)
            l1 = Line(base_p, elbow_p, color=INK_PRIMARY, stroke_width=4.2)
            l2 = Line(elbow_p, hand_p, color=INK_PRIMARY, stroke_width=3.6)
            j0 = Dot(base_p, radius=0.07, color=INK_SECONDARY)
            j1 = Dot(elbow_p, radius=0.065, color=INK_SECONDARY)
            hd = Dot(hand_p, radius=0.09, color=COBALT, stroke_color=BG_ELEVATED, stroke_width=1.6)

            obs = RoundedRectangle(
                width=0.86, height=0.98, corner_radius=0.08,
                fill_color=BG_ELEVATED, fill_opacity=1.0,
                stroke_color=INK_SECONDARY, stroke_width=1.8,
            ).move_to(np.array([cx + 0.35, by + 0.44, 0.0]))
            obs_lbl = sans("Obstacle", size=11.5, color=INK_SECONDARY, weight=MEDIUM).move_to(obs)

            gs = goal_star(0.15).move_to(goal_p)
            grp = VGroup(box, title, tag, floor, l1, l2, j0, j1, hd, obs, obs_lbl, gs)
            return grp, hand_p, goal_p

        # Left panel: Low confidence / tight curve -> tiny steps + verify
        left_grp, lh, lg = build_mini_stage(
            LEFT * 3.30 + UP * 0.20, COBALT_BORDER, BG_ELEVATED,
            "Uncertain / tight bend → tiny steps & verify",
            "Lower model confidence: take cautious steps (0.25×–1×) and re-check",
            COBALT,
        )
        # Right panel: Faithful model / clear path -> one confident leap
        right_grp, rh, rg = build_mini_stage(
            RIGHT * 3.30 + UP * 0.20, EMERALD, EMERALD_SOFT,
            "Faithful prediction → leap in one shot",
            "High world-model fidelity: commit cleanly across the curve (4×–16×)",
            EMERALD,
        )

        # Left trajectory: 5 tiny cautious verified hops (with check dots!)
        left_arc_guide = CubicBezier(lh, lh + RIGHT * 0.90 + UP * 1.80, lg + LEFT * 0.90 + UP * 1.65, lg)
        cautious_segs = VGroup()
        cautious_dots = VGroup()
        ts = [0.0, 0.14, 0.28, 0.42, 0.56]
        for a, b in zip(ts[:-1], ts[1:]):
            pa = left_arc_guide.point_from_proportion(a)
            pb = left_arc_guide.point_from_proportion(b)
            cautious_segs.add(Arrow(pa, pb, buff=0.06, color=COBALT, stroke_width=3.2, max_tip_length_to_length_ratio=0.35))
            cautious_dots.add(Dot(pb, radius=0.065, color=COBALT, stroke_color=BG_ELEVATED, stroke_width=1.4))
        left_pill = eq(r"\alpha \in \{0.25,\; 1\}", size=23, color=COBALT).move_to(LEFT * 3.30 + UP * 1.25)

        # Right trajectory: One bold sweeping Emerald leap straight over the obstacle to Goal!
        right_leap = CubicBezier(rh, rh + RIGHT * 0.90 + UP * 1.85, rg + LEFT * 0.90 + UP * 1.70, rg,
                                 color=EMERALD, stroke_width=4.6)
        leap_dots = VGroup()
        leap_lbls = VGroup()
        for frac, txt, d_vec in [(0.34, "4×", UL), (0.63, "8×", UR), (0.86, "16×", UR)]:
            pt = right_leap.point_from_proportion(frac)
            leap_dots.add(Dot(pt, radius=0.08, color=EMERALD, stroke_color=BG_ELEVATED, stroke_width=1.6))
            leap_lbls.add(mono(txt, size=12.5, color=EMERALD, weight=BOLD).next_to(pt, d_vec, buff=0.10))
        right_pill = eq(r"\alpha \in \{4,\; 8,\; 16\}", size=23, color=EMERALD).move_to(RIGHT * 3.30 + UP * 1.25)

        self.play(FadeIn(h), FadeIn(sub), Create(rule), run_time=0.5, rate_func=EASE)
        self.play(FadeIn(left_grp, shift=RIGHT * 0.10), FadeIn(right_grp, shift=LEFT * 0.10), run_time=0.75, rate_func=EASE)
        self.play(
            LaggedStart(*[GrowArrow(s) for s in cautious_segs], lag_ratio=0.22),
            LaggedStart(*[FadeIn(d, scale=0.5) for d in cautious_dots], lag_ratio=0.22),
            FadeIn(left_pill),
            run_time=1.05, rate_func=EASE,
        )
        self.play(
            Create(right_leap),
            LaggedStart(*[FadeIn(d, scale=0.6) for d in leap_dots], lag_ratio=0.18),
            LaggedStart(*[FadeIn(l) for l in leap_lbls], lag_ratio=0.18),
            FadeIn(right_pill),
            run_time=1.05, rate_func=EASE,
        )
        self.next_slide()

        # ── BEAT 2: Why Ray Forecasting Solves Both Automatically ─────────────
        ray_title = sans("Ray forecasting (Ray-GN): test every commitment length simultaneously", size=16.5, color=COBALT, weight=BOLD)
        ray_eq = eq(
            r"U_{\text{try}}(\alpha) = \Pi_{\mathcal{C}}(U_k + \alpha\, d_k), \qquad \alpha \in \{0.25,\; 1,\; 2,\; 4,\; 8,\; 16\} \qquad (\text{1 parallel batch})",
            size=26, color=INK_PRIMARY,
        )
        ray_sub = sans("Score all 6 forecasts through the frozen world model and pick the lowest-cost step — leap when faithful, creep when not.", size=13.8, color=INK_SECONDARY)
        ray_card = eq_card(
            VGroup(ray_title, ray_eq, ray_sub).arrange(DOWN, buff=0.10),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT, pad_x=0.34, pad_y=0.16,
        ).to_edge(DOWN, buff=0.26)
        if ray_card.width > 13.1:
            ray_card.scale_to_fit_width(13.1)

        self.play(FadeIn(ray_card, shift=UP * 0.14), run_time=0.75, rate_func=EASE)
        self.next_slide()
