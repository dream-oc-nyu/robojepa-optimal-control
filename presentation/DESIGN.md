---
version: alpha
name: RoboJEPA Keynote
description: Editorial warm-paper scientific keynote system for live geometry-aware world-model planning presentations.
colors:
  primary: "#18181B"
  secondary: "#52525B"
  muted: "#71717A"
  canvas: "#FAF9F6"
  surface: "#F2EFE9"
  surface-elevated: "#FFFFFF"
  border: "#DFDBD2"
  failure: "#B43427"
  failure-soft: "#FBF0EE"
  cobalt: "#164B9A"
  cobalt-soft: "#EDF3FB"
  emerald: "#176B45"
  emerald-soft: "#EBF6F0"
  goal: "#9A6300"
  goal-soft: "#FDF6E6"
typography:
  display:
    fontFamily: IBM Plex Sans
    fontSize: 3.0rem
    fontWeight: 600
    lineHeight: 1.08
    letterSpacing: "-0.03em"
  slide-title:
    fontFamily: IBM Plex Sans
    fontSize: 1.95rem
    fontWeight: 600
    lineHeight: 1.15
    letterSpacing: "-0.025em"
  body:
    fontFamily: IBM Plex Sans
    fontSize: 1.05rem
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "-0.005em"
  metric:
    fontFamily: JetBrains Mono
    fontSize: 0.95rem
    fontWeight: 500
    lineHeight: 1.25
    letterSpacing: "-0.01em"
  caption:
    fontFamily: IBM Plex Sans
    fontSize: 0.875rem
    fontWeight: 500
    lineHeight: 1.35
    letterSpacing: "0em"
rounded:
  sm: 6px
  md: 10px
  lg: 14px
spacing:
  sm: 8px
  md: 16px
  lg: 28px
  xl: 48px
components:
  slide-stage:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.primary}"
    padding: 48px
  panel-elevated:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.secondary}"
    rounded: "{rounded.md}"
    padding: 16px
  hairline-divider:
    backgroundColor: "{colors.border}"
    height: 1px
  caption-muted:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.muted}"
    padding: 4px
  drawer-trigger:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.primary}"
    rounded: "{rounded.sm}"
    padding: 8px
  drawer-trigger-hover:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.canvas}"
  callout-failure:
    backgroundColor: "{colors.failure-soft}"
    textColor: "{colors.failure}"
    rounded: "{rounded.sm}"
    padding: 12px
  callout-cobalt:
    backgroundColor: "{colors.cobalt-soft}"
    textColor: "{colors.cobalt}"
    rounded: "{rounded.sm}"
    padding: 12px
  callout-emerald:
    backgroundColor: "{colors.emerald-soft}"
    textColor: "{colors.emerald}"
    rounded: "{rounded.sm}"
    padding: 12px
  callout-goal:
    backgroundColor: "{colors.goal-soft}"
    textColor: "{colors.goal}"
    rounded: "{rounded.sm}"
    padding: 12px
---

## Overview

RoboJEPA Keynote pairs publication-grade editorial restraint with live Manim-style geometric animation. Every slide sits on a warm paper canvas (`#FAF9F6`) with deep charcoal ink (`#18181B`), reserving chromatic energy strictly for two semantic roles: geometric failure versus geometry-aware intervention.

## Colors

- **Canvas (`#FAF9F6`) and Surface (`#F2EFE9`):** Warm architectural paper that prevents projector glare and matches the publication aesthetic of Figure 1.
- **Primary (`#18181B`), Secondary (`#52525B`), Muted (`#71717A`):** High-contrast neutral hierarchy meeting WCAG AA/AAA against canvas.
- **Failure (`#B43427`, Muted Rust):** Strictly reserved for geometric pathologies: CEM brute-force sampling clouds, Plain GN `1x` stalling, wrist-camera drift, clipped dead-zones, and StandMixer jams.
- **Intervention (`#164B9A` Deep Cobalt, `#176B45` Forest Emerald):** Deep Cobalt represents the frozen world model manifold and primary `Ray-GN` intervention; Forest Emerald marks accepted ray sweeps and obstacle-clearing trajectories.
- **Goal (`#9A6300`, Warm Ochre):** Reserved strictly for the target latent star `z_goal`.

## Typography

- **IBM Plex Sans** carries all titles, diagram labels, and sparse takeaway lines with tight display tracking (`-0.025em` to `-0.03em`) and sentence-case labels.
- **JetBrains Mono** carries quantitative metrics, rollout counts, p-values, and timing readouts with `tabular-nums`.
- **KaTeX** renders only the two core equations: the MPC feature-matching objective and the projected Ray-GN update.

## Layout

- Fixed 16:9 presentation stage with generous outer margins (`48px` horizontal, `36px` top, `54px` bottom reserve above the hairline control bar).
- Target at least 35% clean canvas whitespace on every main slide and roughly 15 to 22 body words outside chart axes and metric readouts.
- Secondary tables, clipping derivations, and claim-to-evidence provenance live in the Q&A Appendix Drawer (`A` key) and Presenter Notes (`N` key).

## Elevation & Depth

- Flat editorial layering with crisp `1px` hairlines (`#DFDBD2`) and subtle canvas-to-surface tint contrast instead of heavy drop shadows or nested card boxes.
- Visual focus is directed through opacity layering: inactive geometric beats dim to `0.24` opacity while the active beat holds `1.0`.

## Shapes

- Disciplined geometry: `6px` small radius for controls and media frames, `10px` radius for primary stage panels, `1.5px` to `2.5px` vector strokes.

## Components

- **Interactive Stage Canvas:** High-DPI (`devicePixelRatio`) 60fps Canvas choreography driven by `easeOutCubic` transitions and click-to-advance sub-steps (`Space` / `ArrowRight`), with subtle looping ambient motion while speaking.
- **Minimal Footer Chrome:** Single hairline progress track, slide indicator, beat dots, `Notes (N)` toggle, and `Appendix (A)` drawer trigger.
- **Q&A Appendix Drawer:** Slide-over panel (`A` key) exposing six backup slides (`A1` Clipping Ball, `A2` Full Table I & Wilcoxon, `A3` Latency Breakdown, `A4` Geometry Probes A/B/C, `A5` Negative Controls, `A6` Evidence Receipt).

## Do's and Don'ts

- **Do** show geometric intuition before revealing algebra.
- **Do** pair geometric diagrams with real RoboCasa robot camera frames and episode clips.
- **Do** dim completed beats to guide eye flow across multi-step animations.
- **Don't** use pure black backgrounds, neon cyan/yellow defaults, bouncy animations, pre-heading eyebrow kickers, or decorative badges.
- **Don't** put full tables or dense takeaway banners onto the 5-minute main slides.
