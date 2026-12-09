"""Single-source-of-truth design tokens for the ROB-GY 6323 RoboJEPA Manim-Slides keynote.
Mirrors DESIGN.md exactly and enforces real LaTeX MathTex for ALL mathematical symbols.
"""

from pathlib import Path
from manim import *

# ── Paths ──────────────────────────────────────────────────────────────────────
MANIM_DIR = Path(__file__).resolve().parent
PRES_DIR = MANIM_DIR.parent
MEDIA_DIR = PRES_DIR / "assets" / "media"

# ── Editorial Warm Paper Palette (mirrors DESIGN.md) ───────────────────────────
BG_CANVAS       = "#FAF9F6"
BG_SURFACE      = "#F2EFE9"
BG_ELEVATED     = "#FFFFFF"
BORDER_HAIRLINE = "#DFDBD2"
BORDER_STRONG   = "#C9C3B6"

INK_PRIMARY     = "#18181B"
INK_SECONDARY   = "#52525B"
INK_MUTED       = "#71717A"

RUST            = "#B43427"   # Geometric failures, drift, stalls, CEM flood
RUST_SOFT       = "#FBF0EE"
RUST_BORDER     = "#E5B2AC"

COBALT          = "#164B9A"   # Frozen world model, Jacobian, primary Ray-GN
COBALT_MID      = "#3B74C4"
COBALT_SOFT     = "#EDF3FB"
COBALT_BORDER   = "#B8CEEC"

EMERALD         = "#176B45"   # Batched ray sweep, cleared obstacle, scaling wins
EMERALD_MID     = "#2D8A5E"
EMERALD_SOFT    = "#EBF6F0"

OCHRE           = "#9A6300"   # Goal target z_goal strictly
OCHRE_FILL      = "#E3A71C"
OCHRE_SOFT      = "#FDF6E6"

# ── Typography ─────────────────────────────────────────────────────────────────
FONT_SANS = "IBM Plex Sans"
FONT_MONO = "JetBrains Mono"

# ── Motion Discipline (Emil Kowalski purposeful ease-out) ──────────────────────
EASE = rate_functions.ease_out_cubic
SMOOTH = rate_functions.smooth

config.background_color = BG_CANVAS

# Clean LaTeX template configured for dark charcoal ink on warm paper
TEX_TEMPLATE = TexTemplate()
TEX_TEMPLATE.add_to_preamble(r"\usepackage{amsmath,amssymb}")


def heading(text: str, size: float = 32, color: str = INK_PRIMARY) -> Text:
    t = Text(text, font=FONT_SANS, weight=SEMIBOLD, font_size=size, color=color)
    t.to_corner(UL, buff=0.46)
    return t


def subtitle(text: str, anchor: Mobject, size: float = 18.5, color: str = INK_SECONDARY) -> Text:
    t = Text(text, font=FONT_SANS, font_size=size, color=color)
    t.next_to(anchor, DOWN, buff=0.13, aligned_edge=LEFT)
    return t


def sans(text: str, size: float = 19, color: str = INK_PRIMARY, weight=NORMAL) -> Text:
    return Text(text, font=FONT_SANS, font_size=size, color=color, weight=weight)


def mono(text: str, size: float = 18, color: str = INK_PRIMARY, weight=MEDIUM) -> Text:
    return Text(text, font=FONT_MONO, font_size=size, color=color, weight=weight)


def eq(tex_str: str, size: float = 34, color: str = INK_PRIMARY) -> MathTex:
    """Real LaTeX math rendered cleanly on warm paper."""
    return MathTex(tex_str, tex_template=TEX_TEMPLATE, font_size=size, color=color)


def mtex(*tex_parts: str, size: float = 34, color: str = INK_PRIMARY) -> MathTex:
    """Multi-part MathTex for TransformMatchingTex and per-token highlighting."""
    return MathTex(*tex_parts, tex_template=TEX_TEMPLATE, font_size=size, color=color)


def prose_math(*items, buff: float = 0.12) -> VGroup:
    """Arrange mixed prose Text and LaTeX MathTex cleanly on a shared visual center."""
    return VGroup(*items).arrange(RIGHT, buff=buff, aligned_edge=ORIGIN)


def goal_star(radius: float = 0.17) -> Star:
    return Star(
        n=5,
        outer_radius=radius,
        inner_radius=radius * 0.46,
        fill_color=OCHRE_FILL,
        fill_opacity=1.0,
        stroke_color=OCHRE,
        stroke_width=2.0,
    )


def framed_image(filename: str, height: float = 2.0, border_color: str = BORDER_STRONG,
                 caption: str | None = None, metric_tex: str | None = None,
                 metric_text: str | None = None, metric_color: str = INK_PRIMARY) -> Group:
    """Real RoboCasa image cleanly framed with stacked 2-line caption (zero horizontal overlap)."""
    img = ImageMobject(str(MEDIA_DIR / filename))
    img.height = height
    border = SurroundingRectangle(img, buff=0.0, color=border_color, stroke_width=2.0, corner_radius=0.08)
    parts = [img, border]
    has_second = (metric_tex is not None) or (metric_text is not None)
    if caption is not None:
        bar_h = 0.56 if has_second else 0.36
        bar = Rectangle(
            width=img.width,
            height=bar_h,
            fill_color=BG_ELEVATED,
            fill_opacity=1.0,
            stroke_color=border_color,
            stroke_width=1.8,
        )
        bar.next_to(img, DOWN, buff=0.0)
        cap_txt = sans(caption, size=13.5, color=INK_PRIMARY, weight=SEMIBOLD)
        if has_second:
            m_mob = eq(metric_tex, size=22, color=metric_color) if metric_tex else mono(metric_text, size=12.5, color=metric_color, weight=SEMIBOLD)
            lbl_grp = VGroup(cap_txt, m_mob).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
            if lbl_grp.width > img.width - 0.20:
                lbl_grp.scale_to_fit_width(img.width - 0.20)
            lbl_grp.align_to(bar, LEFT).shift(RIGHT * 0.12).set_y(bar.get_y())
            parts.extend([bar, lbl_grp])
        else:
            cap_txt.align_to(bar, LEFT).shift(RIGHT * 0.12).set_y(bar.get_y())
            parts.extend([bar, cap_txt])
    return Group(*parts)


def eq_card(content: Mobject, accent: str = COBALT, bg: str = COBALT_SOFT,
            border: str | None = None, pad_x: float = 0.34, pad_y: float = 0.18) -> VGroup:
    """Clean flat editorial card around any MathTex or VGroup."""
    box = RoundedRectangle(
        width=content.width + pad_x * 2,
        height=content.height + pad_y * 2,
        corner_radius=0.10,
        fill_color=bg,
        fill_opacity=0.97,
        stroke_color=border or accent,
        stroke_width=1.6,
    )
    content.move_to(box.get_center())
    return VGroup(box, content)


def slide_header_rule(y: float = 2.44) -> Line:
    return Line(LEFT * 6.55, RIGHT * 6.55, color=BORDER_HAIRLINE, stroke_width=1.2).set_y(y)


def dim(mobj: Mobject, opacity: float = 0.24):
    return mobj.animate.set_opacity(opacity)
