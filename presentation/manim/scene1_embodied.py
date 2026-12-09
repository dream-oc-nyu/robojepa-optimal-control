"""Act 1 — Real Robot Start & Goal -> Random Trial-and-Error (CEM) -> Geometry-Aware Gradient Intuition.
Follows the natural spoken arc:
1. Beat 1: Show real RoboCasa start & goal images + clean matching arm/obstacle/goal abstraction.
2. Beat 2: Option 1 — randomly keep trying (chaotic blind trajectories, 56,320 CEM rollouts/ep).
3. Beat 3 (+ Beat 4 loop): Option 2 — be aware of geometry, arc around obstacle, introduce the gradient (~260 rollouts).
"""

import numpy as np
from manim import *
from manim_slides import Slide
from theme import *


class Act1_EmbodiedToMPC(Slide):
    def construct(self):
        # ── BEAT 1: Real Robot Start & Goal + Clean Embodied Stage ────────────
        h1 = heading("How does a robot reach a goal from pixels alone?", size=32)
        s1 = subtitle("Here is where the arm starts, and here is the goal — with a frozen world model in between.", h1, size=17.5)
        rule1 = slide_header_rule(2.44)

        # Top row: Real RoboCasa start & goal images connected via frozen predictor P
        obs_card = framed_image(
            "obs_side.png", height=1.72, border_color=COBALT,
            caption="Current robot arm", metric_tex=r"z_0 = \mathcal{E}(o_0)", metric_color=COBALT,
        )
        goal_card = framed_image(
            "goal_side.png", height=1.72, border_color=OCHRE,
            caption="Goal state", metric_tex=r"z_{\text{goal}} = \mathcal{E}(o_{\text{goal}})", metric_color=OCHRE,
        )

        mid_box = eq_card(
            VGroup(
                sans("Frozen World Model", size=15.5, color=COBALT, weight=SEMIBOLD),
                eq(r"z_{t+1} = \mathcal{P}(z_t, u_t)", size=25, color=INK_PRIMARY),
                mono("22M → 1B frozen · 0 retraining", size=11.5, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.08),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT_BORDER, pad_x=0.26, pad_y=0.14,
        )

        top_y = 1.02
        obs_card.move_to(LEFT * 4.35 + UP * top_y)
        mid_box.move_to(UP * top_y)
        goal_card.move_to(RIGHT * 4.35 + UP * top_y)

        arr_l = Arrow(obs_card.get_right() + RIGHT * 0.06, mid_box.get_left() + LEFT * 0.06,
                      buff=0.0, color=COBALT, stroke_width=2.4, max_tip_length_to_length_ratio=0.18)
        arr_r = Arrow(mid_box.get_right() + RIGHT * 0.06, goal_card.get_left() + LEFT * 0.06,
                      buff=0.0, color=OCHRE, stroke_width=2.4, max_tip_length_to_length_ratio=0.18)
        q_lbl = sans("How do we get there?", size=14.5, color=INK_SECONDARY, weight=SEMIBOLD).next_to(mid_box, UP, buff=0.14)

        # Bottom row: Clean matching embodied arm + obstacle + goal stage
        def make_arm_stage(center_x: float, base_y: float, scale: float = 1.0):
            base_pt  = np.array([center_x - 3.6 * scale, base_y, 0.0])
            elbow_pt = np.array([center_x - 2.75 * scale, base_y + 0.68 * scale, 0.0])
            hand_pt  = np.array([center_x - 1.95 * scale, base_y + 0.34 * scale, 0.0])
            goal_pt  = np.array([center_x + 2.85 * scale, base_y + 0.52 * scale, 0.0])

            table = Line(
                np.array([center_x - 4.4 * scale, base_y - 0.08 * scale, 0.0]),
                np.array([center_x + 4.1 * scale, base_y - 0.08 * scale, 0.0]),
                color=BORDER_STRONG, stroke_width=1.8,
            )
            l1 = Line(base_pt, elbow_pt, color=INK_PRIMARY, stroke_width=5.2 * scale)
            l2 = Line(elbow_pt, hand_pt, color=INK_PRIMARY, stroke_width=4.4 * scale)
            j0 = Dot(base_pt, radius=0.095 * scale, color=INK_SECONDARY)
            j1 = Dot(elbow_pt, radius=0.085 * scale, color=INK_SECONDARY)
            hand_dot = Dot(hand_pt, radius=0.115 * scale, color=COBALT, stroke_color=BG_ELEVATED, stroke_width=1.8)
            start_lbl = sans("Start", size=14.5 * scale, color=COBALT, weight=SEMIBOLD).next_to(hand_dot, DOWN, buff=0.16 * scale)

            obs = RoundedRectangle(
                width=1.18 * scale, height=1.35 * scale, corner_radius=0.09,
                fill_color=BG_SURFACE, fill_opacity=1.0,
                stroke_color=INK_SECONDARY, stroke_width=2.0,
            ).move_to(np.array([center_x + 0.45 * scale, base_y + 0.60 * scale, 0.0]))
            obs_lbl = sans("Obstacle", size=13.5 * scale, color=INK_SECONDARY, weight=MEDIUM).move_to(obs)

            g_star = goal_star(0.19 * scale).move_to(goal_pt)
            g_lbl = sans("Goal", size=14.5 * scale, color=OCHRE, weight=SEMIBOLD).next_to(g_star, DOWN, buff=0.16 * scale)

            grp = VGroup(table, l1, l2, j0, j1, hand_dot, start_lbl, obs, obs_lbl, g_star, g_lbl)
            return grp, hand_pt, goal_pt, obs

        stage1, hand1, goal1, obs1 = make_arm_stage(center_x=0.15, base_y=-2.65, scale=0.92)
        straight_q = DashedLine(hand1 + RIGHT * 0.14, goal1 + LEFT * 0.22, color=INK_MUTED, stroke_width=1.8)

        credit = sans(
            "Geometry-Aware Action Optimization on Frozen RoboJEPA   ·   Ashesh Kaji, Siddharth Nilol, Mingyuan Yan, Jetasri Gupta, Yazan Matarweh   |   ROB-GY 6323",
            size=12.5, color=INK_MUTED,
        ).to_edge(DOWN, buff=0.22)

        self.play(FadeIn(h1), FadeIn(s1), Create(rule1), run_time=0.55, rate_func=EASE)
        self.play(
            FadeIn(obs_card, shift=RIGHT * 0.12),
            FadeIn(mid_box, scale=0.96),
            FadeIn(goal_card, shift=LEFT * 0.12),
            GrowArrow(arr_l), GrowArrow(arr_r), FadeIn(q_lbl),
            run_time=0.85, rate_func=EASE,
        )
        self.play(
            FadeIn(stage1, shift=UP * 0.10), Create(straight_q), FadeIn(credit),
            run_time=0.80, rate_func=EASE,
        )
        self.wait(0.18)
        self.next_slide()

        # ── BEAT 2: Option 1 — Randomly Keep Trying (Blind CEM Swarm) ─────────
        beat1_top = Group(obs_card, mid_box, goal_card, arr_l, arr_r, q_lbl, straight_q, credit, stage1)
        h2 = heading("Option 1: keep trying random actions until something works", size=29.5)
        s2 = subtitle("Standard world-model planners (CEM) spray tens of thousands of blind guesses.", h2, size=17)

        self.play(
            FadeOut(beat1_top),
            FadeOut(h1), FadeOut(s1),
            FadeIn(h2), FadeIn(s2),
            run_time=0.5, rate_func=EASE,
        )

        # Left-center embodied arena for the animated random attempts vs geometry-aware arc
        stage2, hand2, goal2, obs2 = make_arm_stage(center_x=-2.20, base_y=-2.05, scale=0.98)

        # Generate 34 chaotic blind trial arcs spraying out of the arm (hitting obstacle & missing wildly!)
        rng = np.random.default_rng(42)
        blind_arcs = VGroup()
        blind_dots = VGroup()
        for i in range(34):
            c1 = hand2 + np.array([rng.uniform(0.5, 2.8), rng.uniform(-0.7, 2.6), 0.0])
            end_x = rng.uniform(hand2[0] + 0.8, goal2[0] + 0.5)
            end_y = rng.uniform(hand2[1] - 0.3, hand2[1] + 2.4)
            # Clip trajectories that slam into the obstacle box!
            obs_l, obs_r = obs2.get_left()[0], obs2.get_right()[0]
            obs_t = obs2.get_top()[1]
            if end_x > obs_l and end_y < obs_t and c1[1] < obs_t + 0.35:
                end_x = obs_l - 0.04
                end_y = rng.uniform(obs2.get_bottom()[1] + 0.12, obs_t - 0.12)
            end_p = np.array([end_x, end_y, 0.0])
            c2 = (c1 + end_p) / 2 + np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.7), 0.0])
            arc = CubicBezier(hand2, c1, c2, end_p, color=RUST, stroke_width=1.7, stroke_opacity=float(rng.uniform(0.32, 0.72)))
            dot = Dot(end_p, radius=0.042, color=RUST, fill_opacity=0.65)
            blind_arcs.add(arc)
            blind_dots.add(dot)

        roll_val = ValueTracker(0)
        cem_counter = always_redraw(lambda: mono(
            f"{int(roll_val.get_value()):,} random rollouts / episode",
            size=18.5, color=RUST, weight=SEMIBOLD,
        ).move_to(np.array([-2.20, 1.72, 0.0])))

        # Right side: Scale-true rollout bars
        r_x = 3.95
        bar_w = 4.45
        bar_title = sans("Rollouts simulated per episode", size=17.5, color=INK_PRIMARY, weight=SEMIBOLD).move_to(np.array([r_x, 1.45, 0.0]))

        cem_bar = RoundedRectangle(width=bar_w, height=0.56, corner_radius=0.07, fill_color=RUST, fill_opacity=0.90, stroke_width=0).move_to(np.array([r_x, 0.65, 0.0]))
        cem_blbl = mono("Official CEM   56,320  (1×)", size=13.8, color=BG_ELEVATED, weight=SEMIBOLD).move_to(cem_bar)

        h_bar = RoundedRectangle(width=bar_w * (8704 / 56320), height=0.50, corner_radius=0.06, fill_color=RUST_BORDER, fill_opacity=1.0, stroke_color=RUST, stroke_width=1.4).align_to(cem_bar, LEFT).set_y(-0.20)
        h_blbl = mono("Heavy CEM   8,704  (527 s)", size=13.5, color=RUST, weight=MEDIUM).next_to(h_bar, RIGHT, buff=0.14)

        self.add(cem_counter)
        self.play(FadeIn(stage2), run_time=0.4, rate_func=EASE)
        self.play(
            LaggedStart(*[Create(a) for a in blind_arcs], lag_ratio=0.025),
            LaggedStart(*[FadeIn(d, scale=0.4) for d in blind_dots], lag_ratio=0.025),
            roll_val.animate.set_value(56320),
            FadeIn(bar_title),
            GrowFromEdge(cem_bar, LEFT), FadeIn(cem_blbl),
            GrowFromEdge(h_bar, LEFT), FadeIn(h_blbl),
            run_time=1.45, rate_func=EASE,
        )
        cem_counter.clear_updaters()
        self.wait(0.18)
        self.next_slide()

        # ── BEAT 3: Option 2 — Be Aware of Geometry, Introduce the Gradient ──
        h3 = heading("Option 2: follow the geometry using the world model's gradient", size=29)
        s3 = subtitle("Instead of guessing blindly, measure how each action nudge shifts the predicted state.", h3, size=17)

        # Graceful informed Cobalt trajectory arcing over the obstacle to the Goal
        good_arc = CubicBezier(
            hand2,
            hand2 + RIGHT * 1.25 + UP * 2.55,
            goal2 + LEFT * 1.35 + UP * 2.35,
            goal2,
            color=COBALT, stroke_width=4.4,
        )
        # Small glowing local tangent arrows along the geometry-aware arc!
        tan_arrows = VGroup()
        for t_val in [0.16, 0.42, 0.68]:
            p_a = good_arc.point_from_proportion(t_val)
            p_b = good_arc.point_from_proportion(min(0.95, t_val + 0.09))
            d_vec = p_b - p_a
            d_vec = d_vec / (np.linalg.norm(d_vec) + 1e-6) * 0.55
            tan_arrows.add(Arrow(p_a, p_a + d_vec, buff=0.0, color=EMERALD, stroke_width=3.2, max_tip_length_to_length_ratio=0.35))

        arc_badge = eq_card(
            sans("Geometry-aware trajectory: steer around obstacle", size=14.5, color=COBALT, weight=SEMIBOLD),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT_BORDER, pad_x=0.22, pad_y=0.10,
        ).move_to(np.array([-2.20, 1.72, 0.0]))

        # Tiny Cobalt bar on right + gradient teaser card
        ray_bar = RoundedRectangle(width=max(0.08, bar_w * (260 / 56320)), height=0.50, corner_radius=0.04, fill_color=COBALT, fill_opacity=1.0, stroke_width=0).align_to(cem_bar, LEFT).set_y(-1.05)
        ray_blbl = mono("Ours: Ray-GN  ~260 (218× fewer)", size=13.5, color=COBALT, weight=SEMIBOLD).next_to(ray_bar, RIGHT, buff=0.14)

        grad_card = eq_card(
            VGroup(
                sans("Core idea: use the local gradient", size=15, color=INK_PRIMARY, weight=SEMIBOLD),
                eq(r"J_F = \frac{\partial F}{\partial U}", size=28, color=COBALT),
                sans("How does nudging U move the world?", size=13.5, color=INK_SECONDARY),
            ).arrange(DOWN, buff=0.10),
            accent=COBALT, bg=COBALT_SOFT, border=COBALT, pad_x=0.28, pad_y=0.16,
        ).move_to(np.array([r_x, -2.55, 0.0]))

        self.play(
            FadeOut(h2), FadeOut(s2),
            FadeIn(h3), FadeIn(s3),
            blind_arcs.animate.set_stroke(opacity=0.10),
            blind_dots.animate.set_opacity(0.10),
            FadeOut(cem_counter),
            run_time=0.6, rate_func=EASE,
        )
        self.play(
            Create(good_arc),
            LaggedStart(*[GrowArrow(a) for a in tan_arrows], lag_ratio=0.18),
            FadeIn(arc_badge, shift=DOWN * 0.06),
            GrowFromEdge(ray_bar, LEFT), FadeIn(ray_blbl),
            FadeIn(grad_card, shift=UP * 0.10),
            run_time=1.1, rate_func=EASE,
        )

        # Gentle live pulse while explaining the transition to gradient mechanics
        self.next_slide(loop=True)
        self.play(
            Indicate(tan_arrows, color=EMERALD, scale_factor=1.10),
            Indicate(ray_bar, color=EMERALD, scale_factor=1.15),
            run_time=2.2,
        )
        self.next_slide()
