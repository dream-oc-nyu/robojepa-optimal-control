"""Experiment search-tree tracker: builds ``TREE.md`` and ``dashboard.html`` from ``tree.json``.

Reads an experiment search-tree JSON file:
    {
      "title": "...",
      "updated_at": "...",
      "nodes": [
        {
          "id": "n0_cem",
          "parent": null,
          "stage": "Stage 0",
          "title": "CEM Baseline",
          "status": "baseline|promoted|frontier|parked|diagnostic",
          "model": "wm-300m",
          "task": "obstacle",
          "hypothesis": "...",
          "change": "...",
          "metrics": {"final_reward": 0.42, "d_T_cm": 18.2, "time_s": 145.0},
          "verdict": "...",
          "decision_reason": "...",
          "reels": ["reels/seed_0_compare.mp4"],
          "cards": ["cards/seed_0_card.png", "cards/seed_0_filmstrip.png"]
        }
      ]
    }

Generates:
  - ``<out_dir>/TREE.md``         ASCII + Mermaid search tree, metrics table, and provenance log
  - ``<out_dir>/dashboard.html``  self-contained interactive HTML gallery with visual tree map,
                                  embedded comparison videos, and lightbox high-res cards

Usage:
    python viz/build_dashboard.py --tree experiments/tree.json --out-dir experiments
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

# ── Status Styling Palette ──────────────────────────────────────────────────────────────────────────────

STATUS_ORDER = ("baseline", "promoted", "frontier", "diagnostic", "parked")

STATUS_STYLE: dict[str, dict[str, str]] = {
    "baseline": {
        "label": "Baseline",
        "accent": "#2563EB",
        "bg": "#EFF6FF",
        "border": "#93C5FD",
        "text": "#1D4ED8",
        "mermaid_fill": "#DBEAFE",
        "mermaid_stroke": "#2563EB",
    },
    "promoted": {
        "label": "Promoted",
        "accent": "#059669",
        "bg": "#ECFDF5",
        "border": "#6EE7B7",
        "text": "#047857",
        "mermaid_fill": "#D1FAE5",
        "mermaid_stroke": "#059669",
    },
    "frontier": {
        "label": "Frontier",
        "accent": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FCD34D",
        "text": "#B45309",
        "mermaid_fill": "#FEF3C7",
        "mermaid_stroke": "#D97706",
    },
    "diagnostic": {
        "label": "Diagnostic",
        "accent": "#7C3AED",
        "bg": "#F5F3FF",
        "border": "#C4B5FD",
        "text": "#6D28D9",
        "mermaid_fill": "#EDE9FE",
        "mermaid_stroke": "#7C3AED",
    },
    "parked": {
        "label": "Parked",
        "accent": "#64748B",
        "bg": "#F1F5F9",
        "border": "#CBD5E1",
        "text": "#475569",
        "mermaid_fill": "#F1F5F9",
        "mermaid_stroke": "#64748B",
    },
}


def _status_cfg(status: str) -> dict[str, str]:
    key = (status or "parked").strip().lower()
    return STATUS_STYLE.get(key, STATUS_STYLE["parked"])


def _fmt_metric_value(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        if abs(val) >= 10:
            return f"{val:.2f}"
        if abs(val) >= 1:
            return f"{val:.3f}"
        return f"{val:.4f}" if abs(val) < 0.01 and val != 0 else f"{val:.3f}"
    return str(val)


def _compact_metrics_str(metrics: dict[str, Any], limit: int = 3) -> str:
    if not metrics:
        return ""
    items = list(metrics.items())[:limit]
    return " · ".join(f"{k}={_fmt_metric_value(v)}" for k, v in items)


def _normalize_rel_url(path: str) -> str:
    """Keep local links cleanly relative (e.g. './reels/foo.mp4') without breaking http(s)."""
    p = path.strip()
    if p.startswith(("http://", "https://", "file://", "/", "./", "../")):
        return p
    return f"./{p}"


def _mermaid_id(node_id: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", str(node_id))
    if not clean or clean[0].isdigit():
        clean = f"n_{clean}"
    return clean


def _mermaid_escape(text: str) -> str:
    # Escape quotes and strip angle brackets/newlines so Mermaid stays strictly valid
    return text.replace('"', "'").replace("<", "(").replace(">", ")").replace("\n", " ").strip()


# ── Tree Graph & Layered Layout ─────────────────────────────────────────────────────────────────────────


def _build_hierarchy(nodes: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, list[str]]]:
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for n in nodes:
        nid = str(n["id"])
        by_id[nid] = n
        order.append(nid)

    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []
    for nid in order:
        parent = by_id[nid].get("parent")
        if parent is not None and str(parent) in by_id and str(parent) != nid:
            children[str(parent)].append(nid)
        else:
            roots.append(nid)
    return by_id, roots, children


def _compute_tree_layout(
    nodes: list[dict[str, Any]],
    node_w: int = 248,
    node_h: int = 128,
    gap_x: int = 34,
    gap_y: int = 62,
    pad: int = 28,
) -> tuple[dict[str, tuple[int, int]], list[tuple[str, str]], int, int]:
    """Compute crisp non-overlapping hierarchical coordinates for the visual search tree."""
    by_id, roots, children = _build_hierarchy(nodes)
    if not nodes:
        return {}, [], pad * 2, pad * 2

    visited: set[str] = set()
    depths: dict[str, int] = {}
    subtree_leaf_w: dict[str, int] = {}

    def measure(nid: str, depth: int) -> int:
        if nid in visited:
            return 1
        visited.add(nid)
        depths[nid] = depth
        ch = [c for c in children.get(nid, []) if c not in visited]
        if not ch:
            subtree_leaf_w[nid] = 1
            return 1
        total = sum(measure(c, depth + 1) for c in ch)
        subtree_leaf_w[nid] = max(1, total)
        return subtree_leaf_w[nid]

    # Ensure every node (including disconnected cycles if any) gets measured
    for r in roots:
        measure(r, 0)
    for n in nodes:
        nid = str(n["id"])
        if nid not in visited:
            roots.append(nid)
            measure(nid, 0)

    positions: dict[str, tuple[int, int]] = {}
    placed: set[str] = set()
    edges: list[tuple[str, str]] = []

    def place(nid: str, x_slot_start: float) -> None:
        if nid in placed:
            return
        placed.add(nid)
        span = subtree_leaf_w.get(nid, 1)
        center_slot = x_slot_start + (span - 1) / 2.0
        x = int(round(pad + center_slot * (node_w + gap_x)))
        y = int(round(pad + depths[nid] * (node_h + gap_y)))
        positions[nid] = (x, y)

        cursor = x_slot_start
        for c in children.get(nid, []):
            if c not in placed:
                edges.append((nid, c))
                place(c, cursor)
                cursor += subtree_leaf_w.get(c, 1)

    root_cursor = 0.0
    for r in roots:
        if r not in placed:
            place(r, root_cursor)
            root_cursor += subtree_leaf_w.get(r, 1)

    max_x = max((x + node_w for x, _ in positions.values()), default=node_w) + pad
    max_y = max((y + node_h for _, y in positions.values()), default=node_h) + pad
    return positions, edges, max_x, max_y


# ── TREE.md Generator ───────────────────────────────────────────────────────────────────────────────────


def build_tree_markdown(tree_data: dict[str, Any], out_dir: str) -> str:
    title = tree_data.get("title", "Experiment Search Tree")
    updated_at = tree_data.get("updated_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    nodes: list[dict[str, Any]] = tree_data.get("nodes", [])
    by_id, roots, children = _build_hierarchy(nodes)

    counts = defaultdict(int)
    for n in nodes:
        counts[(n.get("status") or "parked").lower()] += 1

    lines: list[str] = [
        f"# {title}",
        "",
        f"> Updated: `{updated_at}` · Total nodes: **{len(nodes)}** "
        + " · ".join(f"{s}: **{counts[s]}**" for s in STATUS_ORDER if counts[s] > 0),
        "",
        "## Search Tree (ASCII)",
        "",
        "```text",
    ]

    visited_ascii: set[str] = set()

    def walk_ascii(nid: str, prefix: str = "", is_last: bool = True, is_root: bool = False) -> None:
        if nid in visited_ascii:
            return
        visited_ascii.add(nid)
        n = by_id[nid]
        status = (n.get("status") or "parked").upper()
        stage = n.get("stage", "")
        stage_s = f"{stage} | " if stage else ""
        metrics_s = _compact_metrics_str(n.get("metrics") or {}, limit=3)
        m_part = f"  [{metrics_s}]" if metrics_s else ""
        verdict = n.get("verdict", "")
        v_part = f"  -> {verdict}" if verdict else ""
        connector = "" if is_root else ("└── " if is_last else "├── ")
        lines.append(f"{prefix}{connector}[{status}] {nid}: {stage_s}{n.get('title', nid)}{m_part}{v_part}")

        ch = [c for c in children.get(nid, []) if c not in visited_ascii]
        next_prefix = prefix + ("" if is_root else ("    " if is_last else "│   "))
        for idx, c in enumerate(ch):
            walk_ascii(c, next_prefix, is_last=(idx == len(ch) - 1), is_root=False)

    for r_idx, r in enumerate(roots):
        walk_ascii(r, prefix="", is_last=(r_idx == len(roots) - 1), is_root=True)
    for n in nodes:
        nid = str(n["id"])
        if nid not in visited_ascii:
            walk_ascii(nid, prefix="", is_last=True, is_root=True)
    lines.append("```")
    lines.append("")

    # Mermaid flowchart
    lines.append("## Search Tree (Mermaid)")
    lines.append("")
    lines.append("```mermaid")
    lines.append("flowchart TD")
    for status, cfg in STATUS_STYLE.items():
        lines.append(
            f"    classDef st_{status} fill:{cfg['mermaid_fill']},stroke:{cfg['mermaid_stroke']},stroke-width:2px,color:#0F172A"
        )
    for n in nodes:
        nid = str(n["id"])
        mid = _mermaid_id(nid)
        status = (n.get("status") or "parked").lower()
        st_cls = status if status in STATUS_STYLE else "parked"
        short_m = _compact_metrics_str(n.get("metrics") or {}, limit=2)
        verdict = n.get("verdict", "")
        label_parts = [f"{nid}: {n.get('title', nid)}"]
        if short_m:
            label_parts.append(short_m)
        if verdict:
            label_parts.append(f"Verdict: {verdict}")
        label = _mermaid_escape(" | ".join(label_parts))
        lines.append(f'    {mid}["{label}"]:::st_{st_cls}')
    for n in nodes:
        nid = str(n["id"])
        parent = n.get("parent")
        if parent is not None and str(parent) in by_id and str(parent) != nid:
            lines.append(f"    {_mermaid_id(str(parent))} --> {_mermaid_id(nid)}")
    lines.append("```")
    lines.append("")

    # Metrics & Decisions Table
    metric_keys: list[str] = []
    for n in nodes:
        for k in (n.get("metrics") or {}).keys():
            if k not in metric_keys:
                metric_keys.append(k)

    lines.append("## Node Comparison Table")
    lines.append("")
    hdr = ["ID", "Parent", "Stage", "Status", "Model / Task", "Change"] + metric_keys + ["Verdict"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "|".join(["---"] * len(hdr)) + "|")
    for n in nodes:
        nid = str(n["id"])
        parent = str(n["parent"]) if n.get("parent") is not None else "—"
        stage = str(n.get("stage") or "—")
        status = str(n.get("status") or "parked")
        mt = " / ".join(x for x in (n.get("model"), n.get("task")) if x) or "—"
        change = str(n.get("change") or "—").replace("|", "\\|").replace("\n", " ")
        verdict = str(n.get("verdict") or "—").replace("|", "\\|").replace("\n", " ")
        m = n.get("metrics") or {}
        row = [f"`{nid}`", f"`{parent}`" if parent != "—" else "—", stage, f"**{status}**", mt, change]
        row.extend(_fmt_metric_value(m.get(k)) for k in metric_keys)
        row.append(verdict)
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Claim-to-Evidence Provenance Section
    lines.append("## Decision Rationale & Claim-to-Evidence Provenance")
    lines.append("")
    for n in nodes:
        nid = str(n["id"])
        status = (n.get("status") or "parked").lower()
        lines.append(f"### `{nid}` — {n.get('title', nid)} (`{status}`)")
        lines.append("")
        if n.get("hypothesis"):
            lines.append(f"- **Hypothesis:** {n['hypothesis']}")
        if n.get("change"):
            lines.append(f"- **Change:** {n['change']}")
        if n.get("verdict") or n.get("decision_reason"):
            v = n.get("verdict", "")
            r = n.get("decision_reason", "")
            combined = f"**{v}** — {r}" if (v and r) else (v or r)
            lines.append(f"- **Decision:** {combined}")
        reels = n.get("reels") or []
        cards = n.get("cards") or []
        if reels or cards:
            ev_parts = []
            for rel in list(reels) + list(cards):
                disk_path = os.path.join(out_dir, rel)
                exists_tag = "" if os.path.exists(disk_path) else " *(missing on disk)*"
                ev_parts.append(f"[`{rel}`]({_normalize_rel_url(rel)}){exists_tag}")
            lines.append(f"- **Evidence artifacts:** " + ", ".join(ev_parts))
        else:
            lines.append("- **Evidence artifacts:** none attached")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ── dashboard.html Generator ────────────────────────────────────────────────────────────────────────────


def build_dashboard_html(tree_data: dict[str, Any], out_dir: str) -> str:
    title = str(tree_data.get("title", "RoboJEPA Experiment Search Dashboard"))
    updated_at = str(tree_data.get("updated_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    nodes: list[dict[str, Any]] = tree_data.get("nodes", [])
    by_id, _, _ = _build_hierarchy(nodes)

    node_w, node_h = 252, 134
    positions, edges, canvas_w, canvas_h = _compute_tree_layout(nodes, node_w=node_w, node_h=node_h)

    counts = defaultdict(int)
    tasks_set: set[str] = set()
    models_set: set[str] = set()
    for n in nodes:
        st = (n.get("status") or "parked").lower()
        counts[st] += 1
        if n.get("task"):
            tasks_set.add(str(n["task"]))
        if n.get("model"):
            models_set.add(str(n["model"]))

    # Build SVG connector paths
    svg_paths: list[str] = []
    for p_id, c_id in edges:
        px, py = positions[p_id]
        cx, cy = positions[c_id]
        x1, y1 = px + node_w / 2.0, py + node_h
        x2, y2 = cx + node_w / 2.0, cy
        mid_y = (y1 + y2) / 2.0
        st_col = _status_cfg(str(by_id[c_id].get("status", "parked")))["accent"]
        d_attr = f"M {x1:.1f} {y1:.1f} C {x1:.1f} {mid_y:.1f}, {x2:.1f} {mid_y:.1f}, {x2:.1f} {y2 - 5:.1f}"
        svg_paths.append(
            f'<path d="{d_attr}" fill="none" stroke="{st_col}" stroke-width="2.2" '
            f'stroke-opacity="0.72" marker-end="url(#arrow)" />'
        )

    # Build positioned tree nodes
    tree_node_divs: list[str] = []
    for n in nodes:
        nid = str(n["id"])
        if nid not in positions:
            continue
        x, y = positions[nid]
        st = (n.get("status") or "parked").lower()
        cfg = _status_cfg(st)
        stage_txt = html.escape(str(n.get("stage") or ""))
        title_txt = html.escape(str(n.get("title") or nid))
        verdict_txt = html.escape(str(n.get("verdict") or "Pending"))
        metrics = n.get("metrics") or {}
        m_chips = "".join(
            f'<span class="tn-metric"><b>{html.escape(str(k))}</b> {_fmt_metric_value(v)}</span>'
            for k, v in list(metrics.items())[:2]
        )
        tree_node_divs.append(
            f"""
            <button type="button" class="tree-node" data-target="card-{html.escape(nid)}"
                    style="left:{x}px; top:{y}px; width:{node_w}px; height:{node_h}px; border-color:{cfg['border']}; --accent:{cfg['accent']};">
              <div class="tn-accent" style="background:{cfg['accent']};"></div>
              <div class="tn-top">
                <span class="tn-stage">{stage_txt or html.escape(nid)}</span>
                <span class="status-pill" style="background:{cfg['bg']}; color:{cfg['text']}; border-color:{cfg['border']};">{cfg['label']}</span>
              </div>
              <div class="tn-title" title="{title_txt}">{title_txt}</div>
              <div class="tn-metrics">{m_chips}</div>
              <div class="tn-verdict" title="{verdict_txt}">{verdict_txt}</div>
            </button>
            """
        )

    # Build detailed Node Cards
    node_cards_html: list[str] = []
    for n in nodes:
        nid = str(n["id"])
        st = (n.get("status") or "parked").lower()
        cfg = _status_cfg(st)
        parent = n.get("parent")
        parent_html = (
            f'<a class="lineage-link" href="#card-{html.escape(str(parent))}">← {html.escape(str(parent))}</a>'
            if parent is not None
            else '<span class="lineage-root">ROOT</span>'
        )
        stage = html.escape(str(n.get("stage") or "—"))
        model = html.escape(str(n.get("model") or "—"))
        task = html.escape(str(n.get("task") or "—"))
        ntitle = html.escape(str(n.get("title") or nid))
        hyp = html.escape(str(n.get("hypothesis") or "—"))
        chg = html.escape(str(n.get("change") or "—"))
        verdict = html.escape(str(n.get("verdict") or "—"))
        reason = html.escape(str(n.get("decision_reason") or "—"))

        metrics = n.get("metrics") or {}
        metric_tiles = "".join(
            f'<div class="metric-tile"><span class="m-key">{html.escape(str(k))}</span>'
            f'<span class="m-val">{html.escape(_fmt_metric_value(v))}</span></div>'
            for k, v in metrics.items()
        )
        if not metric_tiles:
            metric_tiles = '<div class="metric-tile"><span class="m-key">metrics</span><span class="m-val">—</span></div>'

        # Reels (embedded HTML5 videos)
        reels = n.get("reels") or []
        reels_html_parts: list[str] = []
        for rel in reels:
            rel_str = str(rel)
            rel_url = html.escape(_normalize_rel_url(rel_str))
            fname = html.escape(os.path.basename(rel_str))
            missing_badge = "" if os.path.exists(os.path.join(out_dir, rel_str)) else ' <span class="missing-tag">not yet on disk</span>'
            reels_html_parts.append(
                f"""
                <div class="reel-box">
                  <div class="reel-hdr">
                    <span>{fname}{missing_badge}</span>
                    <a href="{rel_url}" target="_blank" rel="noopener">open mp4 ↗</a>
                  </div>
                  <video controls muted loop playsinline preload="metadata" src="{rel_url}"></video>
                </div>
                """
            )
        reels_section = (
            f'<div class="media-block"><div class="media-title">Side-by-Side Rollout Reels</div>'
            f'<div class="reel-grid">{"".join(reels_html_parts)}</div></div>'
            if reels_html_parts
            else ""
        )

        # Cards (clickable high-res PNGs + PDF download pills)
        cards = n.get("cards") or []
        img_cards: list[str] = []
        doc_cards: list[str] = []
        for cpath in cards:
            c_str = str(cpath)
            c_url = html.escape(_normalize_rel_url(c_str))
            cname = html.escape(os.path.basename(c_str))
            lower = c_str.lower()
            if lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".svg")):
                img_cards.append(
                    f"""
                    <figure class="card-thumb" data-lightbox-src="{c_url}" data-lightbox-caption="{ntitle} — {cname}">
                      <img src="{c_url}" alt="{cname}" loading="lazy" />
                      <figcaption>{cname}</figcaption>
                    </figure>
                    """
                )
            else:
                doc_cards.append(
                    f'<a class="doc-pill" href="{c_url}" target="_blank" rel="noopener">📄 {cname}</a>'
                )

        cards_section = ""
        if img_cards or doc_cards:
            docs_bar = f'<div class="doc-pills">{"".join(doc_cards)}</div>' if doc_cards else ""
            imgs_grid = f'<div class="thumb-grid">{"".join(img_cards)}</div>' if img_cards else ""
            cards_section = (
                f'<div class="media-block"><div class="media-title">Diagnostic Cards &amp; Filmstrips (click to zoom)</div>'
                f"{imgs_grid}{docs_bar}</div>"
            )

        search_blob = html.escape(
            " ".join(str(x) for x in (nid, stage, st, model, task, n.get("title"), n.get("hypothesis"), n.get("change"), n.get("verdict"), n.get("decision_reason")) if x).lower()
        )

        node_cards_html.append(
            f"""
            <article class="node-card" id="card-{html.escape(nid)}"
                     data-status="{html.escape(st)}"
                     data-task="{html.escape(str(n.get('task') or ''))}"
                     data-model="{html.escape(str(n.get('model') or ''))}"
                     data-search="{search_blob}">
              <div class="nc-header" style="border-left: 5px solid {cfg['accent']};">
                <div class="nc-hdr-main">
                  <div class="nc-meta-row">
                    <span class="nc-id">{html.escape(nid)}</span>
                    {parent_html}
                    <span class="meta-chip">{stage}</span>
                    <span class="meta-chip">{model}</span>
                    <span class="meta-chip">{task}</span>
                    <span class="status-pill" style="background:{cfg['bg']}; color:{cfg['text']}; border-color:{cfg['border']};">{cfg['label']}</span>
                  </div>
                  <h3 class="nc-title">{ntitle}</h3>
                </div>
                <div class="nc-hdr-right">
                  <span class="verdict-chip" style="background:{cfg['bg']}; color:{cfg['text']}; border-color:{cfg['border']};">{verdict}</span>
                  <button type="button" class="toggle-btn" aria-expanded="true">Collapse</button>
                </div>
              </div>

              <div class="nc-body">
                <div class="metrics-strip">{metric_tiles}</div>

                <div class="callout-grid">
                  <div class="callout">
                    <div class="callout-kicker">What we hypothesized &amp; changed</div>
                    <p><strong>Hypothesis:</strong> {hyp}</p>
                    <p><strong>Change:</strong> {chg}</p>
                  </div>
                  <div class="callout">
                    <div class="callout-kicker">Why we promoted / parked / backtracked</div>
                    <p><strong>Verdict:</strong> {verdict}</p>
                    <p>{reason}</p>
                  </div>
                </div>

                {reels_section}
                {cards_section}
              </div>
            </article>
            """
        )

    # Filter pills
    status_pills = [f'<button type="button" class="filter-pill active" data-filter-status="all">All ({len(nodes)})</button>']
    for st in STATUS_ORDER:
        if counts[st] > 0:
            cfg = STATUS_STYLE[st]
            status_pills.append(
                f'<button type="button" class="filter-pill" data-filter-status="{st}" '
                f'style="--pill-accent:{cfg["accent"]};">{cfg["label"]} ({counts[st]})</button>'
            )

    task_opts = '<option value="all">All tasks</option>' + "".join(
        f'<option value="{html.escape(t)}">{html.escape(t)}</option>' for t in sorted(tasks_set)
    )
    model_opts = '<option value="all">All models</option>' + "".join(
        f'<option value="{html.escape(m)}">{html.escape(m)}</option>' for m in sorted(models_set)
    )

    kpi_items = "".join(
        f'<div class="kpi-pill" style="border-color:{STATUS_STYLE[s]["border"]}; background:{STATUS_STYLE[s]["bg"]}; color:{STATUS_STYLE[s]["text"]};">'
        f'<strong>{counts[s]}</strong> {STATUS_STYLE[s]["label"]}</div>'
        for s in STATUS_ORDER
        if counts[s] > 0
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #F6F7F9;
      --surface: #FFFFFF;
      --surface-alt: #F8FAFC;
      --ink: #0F172A;
      --ink-muted: #475569;
      --border: #E2E8F0;
      --shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
      --radius: 12px;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "DejaVu Sans Mono", monospace;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }}
    a {{ color: #2563EB; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    .topbar {{
      background: #0F172A;
      color: #F8FAFC;
      padding: 20px 28px;
      border-bottom: 1px solid #1E293B;
    }}
    .topbar-inner {{
      max-width: 1440px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }}
    .topbar h1 {{
      margin: 0;
      font-size: 1.38rem;
      letter-spacing: -0.015em;
    }}
    .topbar-sub {{
      font-size: 0.85rem;
      color: #94A3B8;
      margin-top: 3px;
    }}
    .kpi-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .kpi-pill {{
      padding: 4px 11px;
      border-radius: 999px;
      border: 1px solid transparent;
      font-size: 0.8rem;
      font-weight: 600;
    }}

    .container {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 22px 24px 60px;
    }}
    .section-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      margin-bottom: 22px;
      overflow: hidden;
    }}
    .section-hdr {{
      padding: 14px 20px;
      border-bottom: 1px solid var(--border);
      background: var(--surface-alt);
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }}
    .section-hdr h2 {{
      margin: 0;
      font-size: 1.02rem;
      font-weight: 700;
    }}
    .section-hint {{
      font-size: 0.82rem;
      color: var(--ink-muted);
    }}

    /* Interactive Tree Map */
    .tree-scroll {{
      overflow-x: auto;
      padding: 8px;
      background:
        radial-gradient(circle at 1px 1px, #E2E8F0 1px, transparent 0);
      background-size: 22px 22px;
    }}
    .tree-stage {{
      position: relative;
      margin: 0 auto;
    }}
    .tree-svg {{
      position: absolute;
      inset: 0;
      pointer-events: none;
    }}
    .tree-node {{
      position: absolute;
      text-align: left;
      background: var(--surface);
      border: 1.5px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px 9px;
      cursor: pointer;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
      transition: transform 0.14s ease, box-shadow 0.14s ease;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      overflow: hidden;
      font-family: inherit;
    }}
    .tree-node:hover {{
      transform: translateY(-2px);
      box-shadow: 0 8px 18px rgba(15, 23, 42, 0.11);
    }}
    .tn-accent {{
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 4px;
    }}
    .tn-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      margin-top: 2px;
    }}
    .tn-stage {{
      font-family: var(--font-mono);
      font-size: 0.7rem;
      color: var(--ink-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .tn-title {{
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--ink);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      margin-top: 2px;
    }}
    .tn-metrics {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      margin-top: 4px;
    }}
    .tn-metric {{
      font-family: var(--font-mono);
      font-size: 0.68rem;
      background: #F1F5F9;
      color: #334155;
      padding: 1px 6px;
      border-radius: 4px;
    }}
    .tn-verdict {{
      font-size: 0.72rem;
      color: var(--ink-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      border-top: 1px solid #F1F5F9;
      padding-top: 4px;
      margin-top: 4px;
    }}

    /* Filter Bar */
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px 16px;
      margin-bottom: 18px;
      box-shadow: var(--shadow);
    }}
    .pill-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .filter-pill {{
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--ink-muted);
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .filter-pill.active {{
      background: #0F172A;
      color: #FFFFFF;
      border-color: #0F172A;
    }}
    .filter-controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .filter-controls select, .filter-controls input {{
      padding: 6px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.84rem;
      background: var(--surface);
      color: var(--ink);
    }}
    .btn-ghost {{
      padding: 6px 10px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--ink);
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .btn-ghost:hover {{ background: #E2E8F0; }}

    /* Status pill */
    .status-pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid transparent;
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      white-space: nowrap;
    }}

    /* Detailed Node Cards */
    .cards-stack {{
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .node-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
      transition: box-shadow 0.2s ease;
    }}
    .node-card.highlight {{
      box-shadow: 0 0 0 3px #3B82F6, 0 8px 24px rgba(37, 99, 235, 0.16);
    }}
    .node-card.hidden {{ display: none; }}
    .nc-header {{
      padding: 15px 18px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      cursor: pointer;
    }}
    .nc-meta-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      margin-bottom: 4px;
    }}
    .nc-id {{
      font-family: var(--font-mono);
      font-weight: 700;
      font-size: 0.82rem;
      color: var(--ink);
    }}
    .lineage-link, .lineage-root {{
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: var(--ink-muted);
    }}
    .meta-chip {{
      font-size: 0.74rem;
      padding: 2px 8px;
      border-radius: 6px;
      background: #E2E8F0;
      color: #334155;
      font-weight: 600;
    }}
    .nc-title {{
      margin: 0;
      font-size: 1.1rem;
      font-weight: 700;
    }}
    .nc-hdr-right {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .verdict-chip {{
      padding: 4px 11px;
      border-radius: 8px;
      border: 1px solid transparent;
      font-size: 0.8rem;
      font-weight: 700;
    }}
    .toggle-btn {{
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink-muted);
      padding: 5px 10px;
      border-radius: 8px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .nc-body {{
      padding: 18px;
    }}
    .node-card.collapsed .nc-body {{ display: none; }}

    .metrics-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 16px;
    }}
    .metric-tile {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 13px;
      min-width: 112px;
    }}
    .m-key {{
      display: block;
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-muted);
      font-weight: 600;
    }}
    .m-val {{
      display: block;
      font-family: var(--font-mono);
      font-size: 1rem;
      font-weight: 700;
      color: var(--ink);
      margin-top: 1px;
    }}

    .callout-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }}
    .callout {{
      background: #FAFBFD;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 15px;
    }}
    .callout-kicker {{
      font-size: 0.73rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
      margin-bottom: 6px;
    }}
    .callout p {{
      margin: 4px 0;
      font-size: 0.9rem;
    }}

    /* Media: Videos & Cards */
    .media-block {{
      margin-top: 16px;
    }}
    .media-title {{
      font-size: 0.82rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-muted);
      margin-bottom: 8px;
    }}
    .reel-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
    }}
    .reel-box {{
      background: #0B1120;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid #1E293B;
    }}
    .reel-hdr {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 7px 12px;
      background: #111827;
      color: #E2E8F0;
      font-family: var(--font-mono);
      font-size: 0.76rem;
    }}
    .reel-hdr a {{ color: #60A5FA; }}
    .missing-tag {{
      background: #7F1D1D;
      color: #FECACA;
      padding: 1px 6px;
      border-radius: 4px;
      font-size: 0.68rem;
      margin-left: 6px;
    }}
    .reel-box video {{
      width: 100%;
      display: block;
      background: #000;
    }}

    .thumb-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 12px;
    }}
    .card-thumb {{
      margin: 0;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      cursor: zoom-in;
      transition: transform 0.14s ease, box-shadow 0.14s ease;
    }}
    .card-thumb:hover {{
      transform: translateY(-2px);
      box-shadow: 0 6px 16px rgba(15, 23, 42, 0.09);
    }}
    .card-thumb img {{
      width: 100%;
      height: auto;
      display: block;
      background: #FFF;
    }}
    .card-thumb figcaption {{
      padding: 7px 10px;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: var(--ink-muted);
      border-top: 1px solid var(--border);
    }}
    .doc-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }}
    .doc-pill {{
      display: inline-block;
      padding: 5px 11px;
      border-radius: 8px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      font-family: var(--font-mono);
      font-size: 0.78rem;
      color: var(--ink);
    }}

    /* Lightbox Modal */
    .lightbox {{
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.9);
      display: none;
      align-items: center;
      justify-content: center;
      flex-direction: column;
      padding: 24px;
      z-index: 1000;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 94vw;
      max-height: 84vh;
      border-radius: 8px;
      background: #FFF;
      box-shadow: 0 20px 50px rgba(0,0,0,0.5);
    }}
    .lightbox-cap {{
      color: #E2E8F0;
      margin-top: 12px;
      font-family: var(--font-mono);
      font-size: 0.85rem;
    }}
    .lightbox-close {{
      position: fixed;
      top: 18px;
      right: 24px;
      background: #1E293B;
      color: #F8FAFC;
      border: 1px solid #475569;
      border-radius: 8px;
      padding: 6px 14px;
      font-size: 0.9rem;
      cursor: pointer;
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div>
        <h1>{html.escape(title)}</h1>
        <div class="topbar-sub">Updated {html.escape(updated_at)} · {len(nodes)} tracked experiment nodes · Click any tree node or figure to inspect</div>
      </div>
      <div class="kpi-row">{kpi_items}</div>
    </div>
  </header>

  <main class="container">
    <section class="section-card">
      <div class="section-hdr">
        <h2>Visual Search Tree</h2>
        <span class="section-hint">Parent → child branching lineage · click a node to jump to its card</span>
      </div>
      <div class="tree-scroll">
        <div class="tree-stage" style="width:{canvas_w}px; height:{canvas_h}px;">
          <svg class="tree-svg" width="{canvas_w}" height="{canvas_h}" viewBox="0 0 {canvas_w} {canvas_h}">
            <defs>
              <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
              </marker>
            </defs>
            {"".join(svg_paths)}
          </svg>
          {"".join(tree_node_divs)}
        </div>
      </div>
    </section>

    <section class="filter-bar">
      <div class="pill-group">{"".join(status_pills)}</div>
      <div class="filter-controls">
        <select id="filter-task" aria-label="Filter by task">{task_opts}</select>
        <select id="filter-model" aria-label="Filter by model">{model_opts}</select>
        <input id="filter-search" type="search" placeholder="Search nodes, changes, verdicts…" />
        <button type="button" class="btn-ghost" id="btn-expand-all">Expand All</button>
        <button type="button" class="btn-ghost" id="btn-collapse-all">Collapse All</button>
      </div>
    </section>

    <section class="cards-stack" id="cards-stack">
      {"".join(node_cards_html)}
    </section>
  </main>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
    <button type="button" class="lightbox-close" id="lightbox-close">Close (Esc)</button>
    <img id="lightbox-img" src="" alt="" />
    <div class="lightbox-cap" id="lightbox-cap"></div>
  </div>

  <script>
    (function() {{
      let activeStatus = "all";
      const taskSel = document.getElementById("filter-task");
      const modelSel = document.getElementById("filter-model");
      const searchInput = document.getElementById("filter-search");
      const cards = Array.from(document.querySelectorAll(".node-card"));

      function applyFilters() {{
        const taskVal = taskSel.value;
        const modelVal = modelSel.value;
        const q = (searchInput.value || "").trim().toLowerCase();
        cards.forEach(card => {{
          const okSt = activeStatus === "all" || card.dataset.status === activeStatus;
          const okTask = taskVal === "all" || card.dataset.task === taskVal;
          const okModel = modelVal === "all" || card.dataset.model === modelVal;
          const okQ = !q || (card.dataset.search || "").includes(q);
          card.classList.toggle("hidden", !(okSt && okTask && okModel && okQ));
        }});
      }}

      document.querySelectorAll(".filter-pill").forEach(btn => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll(".filter-pill").forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          activeStatus = btn.dataset.filterStatus;
          applyFilters();
        }});
      }});
      taskSel.addEventListener("change", applyFilters);
      modelSel.addEventListener("change", applyFilters);
      searchInput.addEventListener("input", applyFilters);

      function setCardCollapsed(card, collapsed) {{
        card.classList.toggle("collapsed", collapsed);
        const btn = card.querySelector(".toggle-btn");
        if (btn) {{
          btn.textContent = collapsed ? "Expand" : "Collapse";
          btn.setAttribute("aria-expanded", String(!collapsed));
        }}
      }}

      cards.forEach(card => {{
        const hdr = card.querySelector(".nc-header");
        hdr.addEventListener("click", (e) => {{
          if (e.target.closest("a")) return;
          setCardCollapsed(card, !card.classList.contains("collapsed"));
        }});
      }});

      document.getElementById("btn-expand-all").addEventListener("click", () => {{
        cards.forEach(c => setCardCollapsed(c, false));
      }});
      document.getElementById("btn-collapse-all").addEventListener("click", () => {{
        cards.forEach(c => setCardCollapsed(c, true));
      }});

      document.querySelectorAll(".tree-node").forEach(btn => {{
        btn.addEventListener("click", () => {{
          const target = document.getElementById(btn.dataset.target);
          if (!target) return;
          target.classList.remove("hidden");
          setCardCollapsed(target, false);
          target.scrollIntoView({{ behavior: "smooth", block: "start" }});
          target.classList.add("highlight");
          setTimeout(() => target.classList.remove("highlight"), 1400);
        }});
      }});

      // Lightbox
      const lb = document.getElementById("lightbox");
      const lbImg = document.getElementById("lightbox-img");
      const lbCap = document.getElementById("lightbox-cap");
      function closeLb() {{ lb.classList.remove("open"); lbImg.src = ""; }}
      document.querySelectorAll(".card-thumb").forEach(fig => {{
        fig.addEventListener("click", () => {{
          lbImg.src = fig.dataset.lightboxSrc;
          lbCap.textContent = fig.dataset.lightboxCaption || "";
          lb.classList.add("open");
        }});
      }});
      document.getElementById("lightbox-close").addEventListener("click", closeLb);
      lb.addEventListener("click", (e) => {{ if (e.target === lb) closeLb(); }});
      document.addEventListener("keydown", (e) => {{ if (e.key === "Escape") closeLb(); }});
    }})();
  </script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build TREE.md and dashboard.html from tree.json")
    p.add_argument("--tree", required=True, help="Path to tree.json")
    p.add_argument("--out-dir", required=True, help="Output directory for TREE.md and dashboard.html")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> tuple[str, str]:
    args = parse_args(argv)
    with open(args.tree, "r", encoding="utf-8") as f:
        tree_data = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    md_path = os.path.join(args.out_dir, "TREE.md")
    html_path = os.path.join(args.out_dir, "dashboard.html")

    md_text = build_tree_markdown(tree_data, args.out_dir)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    html_text = build_dashboard_html(tree_data, args.out_dir)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)

    print(f"[build_dashboard] wrote {md_path}")
    print(f"[build_dashboard] wrote {html_path}")
    return md_path, html_path


if __name__ == "__main__":
    main()
