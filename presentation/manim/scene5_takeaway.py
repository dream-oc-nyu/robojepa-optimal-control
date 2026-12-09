"""Act 5B — Concluding Synthesis: Geometry-Aware Planning vs. World-Model Faithfulness (22M -> 1B Frozen).
Clean 3-pillar conclusion matching the streamlined v4 talk (no multi-camera detour, no LoRA):
1. Optimizer Geometry (Ray-GN)
2. Reward-vs-Rollout Pareto Frontier (Ray-GN + teammate Smoothed GN+Patch)
3. World-Model Faithfulness Ceiling (Laiz & Schneider, 2026)
"""

from manim import *
from manim_slides import Slide
from theme import *


class Act5_FrozenTakeaway(Slide):
    def construct(self):
        h = heading("What frozen world models teach us about optimal control", size=30)
        sub = subtitle("Solve planning geometry cheaply — and expose where world-model faithfulness actually ends.", h, size=16.8)
        rule = slide_header_rule(2.44)

        def regime_card(badge_txt, title_txt, body_lines, metric_tex, accent, bg, border):
            box = RoundedRectangle(
                width=4.10, height=3.60, corner_radius=0.12,
                fill_color=bg, fill_opacity=1.0,
                stroke_color=border, stroke_width=1.8,
            )
            badge = mono(badge_txt, size=11.5, color=accent, weight=BOLD)
            badge_bg = RoundedRectangle(
                width=badge.width + 0.30, height=0.34, corner_radius=0.06,
                fill_color=accent, fill_opacity=0.14, stroke_width=0,
            )
            badge.move_to(badge_bg)
            badge_grp = VGroup(badge_bg, badge)

            title = sans(title_txt, size=18.5, color=INK_PRIMARY, weight=BOLD)
            body = VGroup(*[sans(line, size=14.0, color=INK_SECONDARY) for line in body_lines]).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            sep = Line(LEFT * 1.75, RIGHT * 1.75, color=border, stroke_width=1.0)
            met = eq(metric_tex, size=23, color=accent)
            if met.width > 3.65:
                met.scale_to_fit_width(3.65)

            content = VGroup(badge_grp, title, body, sep, met).arrange(DOWN, buff=0.17, aligned_edge=LEFT)
            content.move_to(box.get_center())
            return VGroup(box, content)

        c1 = regime_card(
            "1 · OPTIMIZER GEOMETRY",
            "Ray-forecasted GN",
            [
                "Forward-only ±2 cm Jacobian +",
                "batched ray sweep leaps over",
                "curved latent manifolds with",
                "zero backprop and ~260 rollouts.",
            ],
            r"r_T = 0.987\;\;\cdot\;\;60\text{–}218\times\text{ fewer roll.}",
            EMERALD, EMERALD_SOFT, EMERALD,
        )

        c2 = regime_card(
            "2 · PARETO FRONTIER",
            "Frozen 22M → 1B scaling",
            [
                "Gauss–Newton owns the reward",
                "Pareto frontier: Ray-GN leads",
                "at 1B (258 rollouts); teammate",
                "patch weighting cuts 0-stalls.",
            ],
            r"0.673 \to 0.741\;(p=0.028)\;\;\cdot\;\;0.817\text{ (300M)}",
            COBALT, COBALT_SOFT, COBALT,
        )

        c3 = regime_card(
            "3 · FAITHFULNESS LIMIT",
            "Cost-valley ceiling",
            [
                "A sharper planner only exploits",
                "the latent cost surface it sees.",
                "When valleys invert or contact",
                "breaks, fidelity is the ceiling.",
            ],
            r"\text{1B }H{=}5:\;0.292\text{ vs }0.430\;\cdot\;\text{Laiz (2026)}",
            RUST, RUST_SOFT, RUST_BORDER,
        )

        cards = VGroup(c1, c2, c3).arrange(RIGHT, buff=0.28).move_to(UP * 0.25)

        bookend_eq = eq(
            r"z_{t+1} = \mathcal{P}_{\text{frozen}}(z_t, u_t), \qquad U_{k+1} = \Pi_{\mathcal{C}}\!\left(U_k + \alpha^\star d_k\right) \quad \Longrightarrow \quad \text{geometry-aware MPC, } 0\text{ backprop}",
            size=24.5, color=INK_PRIMARY,
        )
        bookend_card = eq_card(
            bookend_eq, accent=COBALT, bg=BG_ELEVATED, border=COBALT_BORDER, pad_x=0.32, pad_y=0.18,
        ).move_to(DOWN * 2.28)
        if bookend_card.width > 13.1:
            bookend_card.scale_to_fit_width(13.1)

        qa_hint = mono(
            "Q&A Ready · Press [A] for Appendix:  A1 Action Shelf (3D)  ·  A2 Full Table  ·  A3 Latency & FD  ·  A4 Multi-Cam & Probes  ·  A5 Evidence",
            size=12.2, color=INK_MUTED, weight=MEDIUM,
        ).to_edge(DOWN, buff=0.26)

        self.play(FadeIn(h), FadeIn(sub), Create(rule), run_time=0.5, rate_func=EASE)
        self.play(
            LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in cards], lag_ratio=0.18),
            run_time=1.05, rate_func=EASE,
        )
        self.play(FadeIn(bookend_card, shift=UP * 0.10), FadeIn(qa_hint), run_time=0.75, rate_func=EASE)
        self.wait(0.15)
        self.next_slide()
