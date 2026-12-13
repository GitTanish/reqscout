# app.py
import html
import json
import math
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

import streamlit as st
from langgraph.types import Command

# Must be the first Streamlit command called (before st.secrets access below).
st.set_page_config(
    page_title="ReqScout — Talent Market Observatory",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _bridge_streamlit_secrets() -> None:
    """
    Sync Streamlit Community Cloud secrets into os.environ BEFORE importing src.*.
    Locally (when no .streamlit/secrets.toml exists), this fails silently and .env is used.
    """
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and key not in os.environ:
                os.environ[key] = str(value)
    except Exception:
        pass


_bridge_streamlit_secrets()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.graph import build_graph  # noqa: E402

# --- Studio CSS (Adapted from K-STATE Lab Observatory) ---
STUDIO_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Inter:wght@400;500;600&display=swap');
:root {
  --bg: #f6f7f9;
  --bg-elev: #ffffff;
  --bg-recess: #f1f3f5;
  --ink: #111827;
  --ink-secondary: #1f2937;
  --mute: #525866;
  --faint: #8b92a1;
  --line: #e2e5ea;
  --line-strong: #c8cdd6;
  --blue-ink: #1a4480;
  --blue-ink-dim: rgba(26, 68, 128, 0.08);
  --amber-ink: #9a3412;
  --amber-ink-dim: rgba(154, 52, 18, 0.085);
  --red-ink: #b91c1c;
  --red-ink-dim: rgba(185, 28, 28, 0.085);
  --serif: 'Newsreader', Georgia, serif;
  --sans: 'Inter', system-ui, -apple-system, sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
}

/* Override Streamlit default chrome */
.stApp { background-color: var(--bg); color: var(--ink); font-family: var(--sans); }
header[data-testid="stHeader"] { background: transparent; height: 2.6rem; }
[data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1560px; }

/* Top Observatory Bar */
.rs-topbar {
  display: flex; align-items: center; justify-content: space-between; gap: 14px;
  padding: 12px 18px; margin-bottom: 14px;
  background: var(--bg-elev); border: 1px solid var(--line-strong); border-radius: 4px;
}
.rs-brand { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.rs-brand h1 {
  margin: 0; font: 600 18px/1 var(--sans); letter-spacing: -0.02em; color: var(--ink);
}
.rs-sep { width: 1px; height: 13px; background: var(--line-strong); display: inline-block; }
.rs-sub { font: 500 12px var(--sans); color: var(--mute); }
.rs-tag {
  font: 600 10px var(--mono); color: var(--blue-ink); text-transform: uppercase;
  padding: 2px 6px; border-radius: 3px;
  border: 1px solid rgba(26, 68, 128, 0.32); background: var(--blue-ink-dim);
}
.rs-status {
  display: inline-flex; align-items: center; gap: 7px;
  font: 500 11px var(--mono); color: var(--mute);
  padding: 5px 10px; border-radius: 4px; border: 1px solid var(--line); background: var(--bg);
}
.rs-led { width: 7px; height: 7px; border-radius: 50%; background: var(--blue-ink); display: inline-block; }
.rs-led.paused { background: var(--amber-ink); }
.rs-led.err { background: var(--red-ink); }

/* Panels & Headers */
.rs-panel {
  background: var(--bg-elev); border: 1px solid var(--line-strong); border-radius: 4px;
  overflow: hidden; margin-bottom: 14px;
}
.rs-panel-head {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  padding: 9px 14px; background: var(--bg-recess); border-bottom: 1px solid var(--line);
}
.rs-panel-title { font: 600 12.5px var(--sans); color: var(--ink); }
.rs-panel-sub { font: 400 11px var(--mono); color: var(--mute); margin-left: 8px; }

/* Verdict / State Pill */
.rs-pill {
  display: inline-flex; align-items: center; gap: 6px;
  font: 600 10px var(--mono); letter-spacing: 0.08em; text-transform: uppercase;
  padding: 3px 8px; border-radius: 3px; border: 1px solid var(--line-strong);
  color: var(--mute); background: var(--bg-elev);
}
.rs-pill::before { content: ''; width: 5px; height: 5px; border-radius: 50%; background: currentColor; }
.rs-pill.running, .rs-pill.complete { color: var(--blue-ink); border-color: var(--blue-ink); background: var(--blue-ink-dim); }
.rs-pill.paused { color: var(--amber-ink); border-color: var(--amber-ink); background: var(--amber-ink-dim); }
.rs-pill.error, .rs-pill.zero { color: var(--red-ink); border-color: var(--red-ink); background: var(--red-ink-dim); }

/* Telemetry Ribbon */
.rs-ribbon {
  display: grid; grid-template-columns: 105px minmax(160px, 1.4fr) repeat(3, 95px);
  border-bottom: 1px solid var(--line); background: var(--bg);
}
.rs-tcell {
  padding: 8px 12px; border-right: 1px solid var(--line);
  display: flex; flex-direction: column; gap: 1px; min-width: 0;
}
.rs-tcell:last-child { border-right: 0; }
.rs-tlabel { font: 500 10px var(--mono); color: var(--mute); text-transform: lowercase; }
.rs-tval {
  font: 600 14px var(--mono); color: var(--blue-ink); font-variant-numeric: tabular-nums;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.rs-tval.chrono { font-size: 16px; }
.rs-tval.paused { color: var(--amber-ink); }

/* Graph Grid Canvas */
.rs-stage-body {
  background-color: #ffffff;
  background-image:
    linear-gradient(to right, rgba(17, 24, 39, 0.045) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(17, 24, 39, 0.045) 1px, transparent 1px),
    linear-gradient(to right, rgba(26, 68, 128, 0.025) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(26, 68, 128, 0.025) 1px, transparent 1px);
  background-size: 112px 112px, 112px 112px, 22.4px 22.4px, 22.4px 22.4px;
  padding: 6px 4px;
}
.rs-stage-foot {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 8px 14px; border-top: 1px solid var(--line); background: var(--bg);
  font: 400 10.5px var(--mono); color: var(--mute); flex-wrap: wrap;
}
.rs-legend { display: flex; align-items: center; gap: 12px; }
.rs-legend span { display: inline-flex; align-items: center; gap: 5px; }
.rs-legend i { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

/* SVG Sketch Graph Classes */
.rs-svg { display: block; width: 100%; height: auto; }
.rs-zone {
  fill: rgba(25, 25, 24, 0.015); stroke: rgba(25, 25, 24, 0.34);
  stroke-width: 1.2; stroke-dasharray: 6 4 2 4; rx: 3; filter: url(#pencil-sketch);
}
.rs-zone.hitl { fill: rgba(154, 52, 18, 0.03); stroke: rgba(154, 52, 18, 0.5); }
.rs-zone.fail { fill: rgba(185, 28, 28, 0.03); stroke: rgba(185, 28, 28, 0.52); stroke-dasharray: 5 3; }
.rs-zlabel {
  font: 600 8.5px 'JetBrains Mono', monospace; letter-spacing: 0.14em;
  text-transform: uppercase; fill: #525866;
}
.rs-zlabel.hitl { fill: #9a3412; }
.rs-zlabel.fail { fill: #b91c1c; }
.rs-axis { stroke: rgba(25, 25, 24, 0.14); stroke-width: 1; stroke-dasharray: 8 6; }

.rs-edge {
  fill: none; stroke: rgba(25, 25, 24, 0.38); stroke-width: 1.4;
  stroke-linecap: round; filter: url(#pencil-sketch);
}
.rs-edge.branch { stroke-dasharray: 5 4; stroke: rgba(25, 25, 24, 0.32); }
.rs-edge.fail { stroke-dasharray: 4 4; stroke: rgba(185, 28, 28, 0.45); }
.rs-edge.lit {
  stroke: #1a4480; stroke-width: 2.35; stroke-dasharray: none; filter: url(#ink-bleed);
}
.rs-edge.lit-hitl {
  stroke: #9a3412; stroke-width: 2.35; stroke-dasharray: none; filter: url(#ink-bleed);
}
.rs-edge.lit-fail {
  stroke: #b91c1c; stroke-width: 2.35; stroke-dasharray: none; filter: url(#ink-bleed);
}

.rs-core { fill: #ffffff; stroke: #111827; stroke-width: 1.6; filter: url(#pencil-sketch); }
.rs-ring { fill: none; stroke: rgba(17, 24, 39, 0.22); stroke-width: 1; stroke-dasharray: 4 3; }
.rs-dot { fill: #111827; }
.rs-lbg { fill: rgba(255, 255, 255, 0.96); stroke: rgba(17, 24, 39, 0.28); stroke-width: 1; rx: 2; }
.rs-lbl { font: 500 9.5px 'JetBrains Mono', monospace; fill: #111827; }

.rs-node.visited .rs-core { stroke: #1a4480; fill: rgba(26, 68, 128, 0.11); }
.rs-node.visited .rs-ring { stroke: rgba(26, 68, 128, 0.55); stroke-dasharray: none; }
.rs-node.visited .rs-dot { fill: #1a4480; }
.rs-node.visited .rs-lbg { stroke: #1a4480; }
.rs-node.visited .rs-lbl { fill: #1a4480; font-weight: 600; }

.rs-node.hitl .rs-core { stroke: #9a3412; }
.rs-node.hitl.visited .rs-core, .rs-node.paused .rs-core { stroke: #9a3412; fill: rgba(154, 52, 18, 0.14); }
.rs-node.paused .rs-dot, .rs-node.hitl.visited .rs-dot { fill: #9a3412; }
.rs-node.paused .rs-lbl, .rs-node.hitl.visited .rs-lbl { fill: #9a3412; font-weight: 600; }
.rs-node.paused .rs-lbg { stroke: #9a3412; }

.rs-node.fail .rs-core { stroke: #b91c1c; }
.rs-node.fail .rs-lbl { fill: #b91c1c; }
.rs-node.fail.visited .rs-core { fill: rgba(185, 28, 28, 0.14); stroke: #b91c1c; }
.rs-node.fail.visited .rs-dot { fill: #b91c1c; }

.rs-node.terminal .rs-core { fill: #111827; stroke: #111827; }
.rs-node.terminal .rs-lbl { font-weight: 600; letter-spacing: 0.08em; font-size: 9px; }

.rs-halo {
  fill: none; stroke: #1a4480; stroke-width: 1.8; stroke-dasharray: 6 3;
  transform-box: fill-box; transform-origin: center;
  animation: rsHalo 1.5s ease-out infinite;
}
.rs-node.paused .rs-halo { stroke: #9a3412; }
@keyframes rsHalo {
  0% { opacity: 0.9; transform: scale(0.82); }
  100% { opacity: 0; transform: scale(1.75); }
}

/* Event Stream Table */
.rs-log-list {
  max-height: 360px; overflow-y: auto; padding: 4px 0;
  font: 400 10.5px/1.5 var(--mono); background: var(--bg-elev);
}
.rs-log-row {
  display: grid; grid-template-columns: 46px 66px 1fr; gap: 8px; align-items: baseline;
  padding: 4px 12px; border-bottom: 1px dashed rgba(25, 25, 24, 0.09);
}
.rs-log-time { color: var(--mute); font-size: 9.5px; font-variant-numeric: tabular-nums; }
.rs-log-tag {
  font-weight: 600; text-transform: uppercase; font-size: 8.5px; letter-spacing: 0.07em;
  padding: 1px 5px; border-radius: 3px; text-align: center; width: fit-content;
}
.rs-log-tag.node { color: var(--blue-ink); border: 1px solid rgba(26, 68, 128, 0.35); background: var(--blue-ink-dim); }
.rs-log-tag.hitl { color: var(--amber-ink); border: 1px solid rgba(154, 52, 18, 0.4); background: var(--amber-ink-dim); }
.rs-log-tag.sys { color: var(--mute); background: rgba(25, 25, 24, 0.05); }
.rs-log-tag.err { color: var(--red-ink); border: 1px solid var(--red-ink); background: var(--red-ink-dim); }

/* Editorial Brief & Metrics */
.rs-metrics-bar {
  display: grid; grid-template-columns: repeat(4, 1fr);
  border: 1px solid var(--line); border-radius: 4px; background: var(--bg); margin-bottom: 14px;
}
.rs-mcell { padding: 10px 14px; border-right: 1px solid var(--line); }
.rs-mcell:last-child { border-right: 0; }
.rs-mcell dt { font: 500 10px var(--mono); color: var(--mute); margin-bottom: 2px; }
.rs-mcell dd { margin: 0; font: 600 14px var(--mono); color: var(--blue-ink); }
.rs-mcell dd.warn { color: var(--amber-ink); }
.rs-mcell dd.err { color: var(--red-ink); }

.rs-brief-prose {
  font-family: var(--serif); font-size: 16.5px; line-height: 1.65; color: var(--ink-secondary);
  background: var(--bg-elev); padding: 18px 22px; border: 1px solid var(--line); border-radius: 4px;
}
.rs-hitl-box {
  padding: 14px 18px; border-radius: 4px; margin-bottom: 12px;
  border: 1.5px solid var(--amber-ink); background: rgba(154, 52, 18, 0.045);
}
.rs-hitl-title {
  font: 600 11px var(--mono); letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--amber-ink); margin-bottom: 6px;
}

/* Skill Bars */
.rs-skill-row {
  display: grid; grid-template-columns: 140px 1fr 76px; gap: 10px; align-items: center;
  padding: 4px 0; font: 500 11.5px var(--mono);
}
.rs-bar-track { height: 8px; background: var(--bg-recess); border-radius: 2px; overflow: hidden; }
.rs-bar-fill { height: 100%; background: var(--blue-ink); border-radius: 2px; }

/* Tighten Streamlit form buttons to match studio feel */
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
  border-radius: 4px; font-family: var(--mono); font-size: 12px; font-weight: 500;
}
/* Force widget colors: native widgets can resolve to dark-theme values (black
   buttons/input with unreadable text) that clash with the light studio surface.
   Primary form-submit (Run Scout) intentionally untouched. */
div.stButton > button, div.stDownloadButton > button {
  background: var(--bg-elev); color: var(--ink); border: 1px solid var(--line-strong);
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  border-color: var(--blue-ink); color: var(--blue-ink);
}
.stTextInput input, .stTextArea textarea {
  background: var(--bg-elev); color: var(--ink); border: 1px solid var(--line-strong);
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--faint); }
.stCheckbox label p, .stCheckbox label span { color: var(--ink); }
</style>
"""


# --- 15-Node ReqScout Topology Coordinates ---
GRAPH_NODES: Dict[str, Dict[str, Any]] = {
    "start":                 {"x": 34,   "y": 210, "r": 6,  "label": "START",           "terminal": True},
    "intake_check":          {"x": 116,  "y": 210, "r": 13, "label": "intake_check"},
    "clarify_user":          {"x": 166,  "y": 90,  "r": 13, "label": "clarify_user",    "cls": "hitl"},
    "plan_search":           {"x": 236,  "y": 210, "r": 13, "label": "plan_search"},
    "approve_plan":          {"x": 292,  "y": 90,  "r": 13, "label": "approve_plan",    "cls": "hitl"},
    "search_agent":          {"x": 374,  "y": 210, "r": 13, "label": "search_agent"},
    "tools":                 {"x": 454,  "y": 100, "r": 13, "label": "tools (API)"},
    "sanitize_dedupe_grade": {"x": 522,  "y": 210, "r": 13, "label": "sanitize_dedupe"},
    "broaden_search":        {"x": 448,  "y": 332, "r": 13, "label": "broaden_search"},
    "zero_results_brief":    {"x": 664,  "y": 368, "r": 13, "label": "zero_results",    "cls": "fail"},
    "compute_market_stats":  {"x": 652,  "y": 210, "r": 13, "label": "market_stats"},
    "extract_skills_batch":  {"x": 740,  "y": 100, "r": 13, "label": "extract_skills"},
    "merge_skills":          {"x": 782,  "y": 210, "r": 13, "label": "merge_skills"},
    "generate_brief":        {"x": 896,  "y": 210, "r": 13, "label": "generate_brief"},
    "verify_brief":          {"x": 946,  "y": 100, "r": 13, "label": "verify_brief"},
    "render_outputs":        {"x": 1014, "y": 210, "r": 13, "label": "render_outputs"},
    "end":                   {"x": 1088, "y": 210, "r": 6,  "label": "END",             "terminal": True},
}

GRAPH_EDGES: List[Tuple[str, str]] = [
    ("start", "intake_check"),
    ("intake_check", "clarify_user"),
    ("intake_check", "plan_search"),
    ("clarify_user", "plan_search"),
    ("plan_search", "approve_plan"),
    ("plan_search", "search_agent"),
    ("approve_plan", "search_agent"),
    ("search_agent", "tools"),
    ("tools", "search_agent"),
    ("search_agent", "sanitize_dedupe_grade"),
    ("tools", "sanitize_dedupe_grade"),
    ("sanitize_dedupe_grade", "broaden_search"),
    ("broaden_search", "search_agent"),
    ("sanitize_dedupe_grade", "zero_results_brief"),
    ("sanitize_dedupe_grade", "compute_market_stats"),
    ("compute_market_stats", "extract_skills_batch"),
    ("extract_skills_batch", "merge_skills"),
    ("compute_market_stats", "merge_skills"),
    ("merge_skills", "generate_brief"),
    ("generate_brief", "verify_brief"),
    ("verify_brief", "generate_brief"),
    ("verify_brief", "render_outputs"),
    ("zero_results_brief", "render_outputs"),
    ("render_outputs", "end"),
]

CUSTOM_EDGE_PATHS: Dict[Tuple[str, str], str] = {
    # Separate bidirectional tool & verification loops so arrows don't overlap
    ("search_agent", "tools"): "M 382 197 C 392 146, 412 118, 439 105",
    ("tools", "search_agent"): "M 450 116 C 440 162, 420 190, 389 203",
    ("generate_brief", "verify_brief"): "M 902 195 C 906 150, 916 122, 932 108",
    ("verify_brief", "generate_brief"): "M 946 116 C 942 158, 930 185, 910 199",
    ("zero_results_brief", "render_outputs"): "M 680 368 C 845 368, 1005 352, 1014 228",
}


def _edge_path(a_id: str, b_id: str, idx: int) -> str:
    if (a_id, b_id) in CUSTOM_EDGE_PATHS:
        return CUSTOM_EDGE_PATHS[(a_id, b_id)]
    a, b = GRAPH_NODES[a_id], GRAPH_NODES[b_id]
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    pad_a, pad_b = a["r"] + 3, b["r"] + 6

    # Slight organic waviness on horizontal spine edges (matches K-STATE aesthetic)
    if dy == 0 and dx > 0:
        x1, x2, y = a["x"] + pad_a, b["x"] - pad_b, a["y"]
        span = x2 - x1
        sign = 1 if idx % 2 == 0 else -1
        j1 = 1.2 * sign
        return (
            f"M {x1:.1f} {y} Q {x1 + span * 0.3:.1f} {y + j1:.1f}, "
            f"{x1 + span * 0.55:.1f} {y:.1f} T {x2:.1f} {y:.1f}"
        )

    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    x1, y1 = a["x"] + ux * pad_a, a["y"] + uy * pad_a
    x2, y2 = b["x"] - ux * pad_b, b["y"] - uy * pad_b
    cx1, cy1 = x1 + (x2 - x1) * 0.45, y1
    cx2, cy2 = x2 - (x2 - x1) * 0.45, y2
    return f"M {x1:.1f} {y1:.1f} C {cx1:.1f} {cy1:.1f}, {cx2:.1f} {cy2:.1f}, {x2:.1f} {y2:.1f}"


def render_graph_svg(
    visited_nodes: Set[str],
    visited_edges: Set[Tuple[str, str]],
    current_node: Optional[str],
    paused_node: Optional[str],
    node_counts: Dict[str, int],
) -> str:
    """Builds the live SVG observatory string (no blank lines so Streamlit markdown parses cleanly)."""
    edge_parts: List[str] = []
    for idx, (a, b) in enumerate(GRAPH_EDGES):
        d = _edge_path(a, b, idx)
        is_fail = (a == "zero_results_brief" or b == "zero_results_brief")
        is_hitl = (a in ("clarify_user", "approve_plan") or b in ("clarify_user", "approve_plan"))
        is_branch = GRAPH_NODES[a]["y"] != GRAPH_NODES[b]["y"]
        is_lit = (a, b) in visited_edges

        # Inline stroke/width mirror the CSS classes so edges can never
        # fall back to default black fills if a stylesheet fails to load.
        if is_lit:
            cls = "rs-edge lit-fail" if is_fail else ("rs-edge lit-hitl" if is_hitl else "rs-edge lit")
            marker = "url(#arr-red)" if is_fail else ("url(#arr-amber)" if is_hitl else "url(#arr-blue)")
            stroke = "#b91c1c" if is_fail else ("#9a3412" if is_hitl else "#1a4480")
            width, dash = "2.35", ""
        else:
            cls = f"rs-edge {'branch' if is_branch else ''} {'fail' if is_fail else ''}".strip()
            marker = "url(#arr-fail)" if is_fail else "url(#arr-pencil)"
            stroke = "rgba(185,28,28,0.45)" if is_fail else ("rgba(25,25,24,0.34)" if is_branch else "rgba(25,25,24,0.44)")
            width = "1.4"
            dash = ' stroke-dasharray="5 4"' if (is_branch or is_fail) else ""

        edge_parts.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"{dash} class="{cls}" marker-end="{marker}"/>')

    node_parts: List[str] = []
    for nid, cfg in GRAPH_NODES.items():
        classes = ["rs-node"]
        if cfg.get("terminal"):
            classes.append("terminal")
        if cfg.get("cls"):
            classes.append(cfg["cls"])
        if nid in visited_nodes:
            classes.append("visited")
        if nid == paused_node:
            classes.append("paused")
        elif nid == current_node:
            classes.append("current")

        r = cfg["r"]
        lbl = html.escape(cfg["label"])
        pill_w = max(64, int(len(lbl) * 6.8 + 16))
        is_active = (nid == current_node or nid == paused_node)
        kind = cfg.get("cls", "")

        # Inline colors mirror the CSS classes (black-fill insurance, see edges).
        if cfg.get("terminal"):
            core_fill = core_stroke = dot_fill = lbl_fill = lbg_stroke = "#111827"
            ring_stroke = "none"
        elif nid == paused_node or (kind == "hitl" and nid in visited_nodes):
            core_fill, core_stroke, dot_fill, lbl_fill, lbg_stroke, ring_stroke = (
                "rgba(154,52,18,0.14)", "#9a3412", "#9a3412", "#9a3412", "#9a3412", "rgba(154,52,18,0.55)")
        elif kind == "hitl":
            core_fill, core_stroke, dot_fill, lbl_fill, lbg_stroke, ring_stroke = (
                "#ffffff", "#9a3412", "#9a3412", "#9a3412", "rgba(154,52,18,0.45)", "rgba(154,52,18,0.32)")
        elif kind == "fail" and nid in visited_nodes:
            core_fill, core_stroke, dot_fill, lbl_fill, lbg_stroke, ring_stroke = (
                "rgba(185,28,28,0.14)", "#b91c1c", "#b91c1c", "#b91c1c", "#b91c1c", "rgba(185,28,28,0.55)")
        elif kind == "fail":
            core_fill, core_stroke, dot_fill, lbl_fill, lbg_stroke, ring_stroke = (
                "#ffffff", "#b91c1c", "#b91c1c", "#b91c1c", "rgba(185,28,28,0.45)", "rgba(185,28,28,0.32)")
        elif nid in visited_nodes:
            core_fill, core_stroke, dot_fill, lbl_fill, lbg_stroke, ring_stroke = (
                "rgba(26,68,128,0.11)", "#1a4480", "#1a4480", "#1a4480", "#1a4480", "rgba(26,68,128,0.55)")
        else:
            core_fill, core_stroke, dot_fill, lbl_fill, lbg_stroke, ring_stroke = (
                "#ffffff", "#111827", "#111827", "#111827", "rgba(17,24,39,0.28)", "rgba(17,24,39,0.22)")

        elems = []
        if is_active:
            halo_color = "#9a3412" if nid == paused_node else "#1a4480"
            elems.append(f'<circle r="{r + 8}" fill="none" stroke="{halo_color}" stroke-width="1.8" stroke-dasharray="6 3" class="rs-halo"/>')
        if not cfg.get("terminal"):
            ring_dash = "" if nid in visited_nodes else ' stroke-dasharray="4 3"'
            elems.append(f'<circle r="{r + 3.5}" fill="none" stroke="{ring_stroke}" stroke-width="1"{ring_dash} class="rs-ring"/>')
        elems.append(f'<circle r="{r}" fill="{core_fill}" stroke="{core_stroke}" stroke-width="1.6" class="rs-core"/>')
        if not cfg.get("terminal"):
            dot_r = 4.2 if is_active else 3.0
            elems.append(f'<circle r="{dot_r}" fill="{dot_fill}" class="rs-dot"/>')

        # Place labels above upper-row nodes and below main/lower-row nodes to keep edges clear
        label_y = -(r + 12) if cfg["y"] < 150 else (r + 20)
        if not cfg.get("terminal"):
            elems.append(f'<rect x="{-pill_w / 2:.1f}" y="{label_y - 14}" width="{pill_w}" height="19" rx="2" fill="rgba(255,255,255,0.96)" stroke="{lbg_stroke}" stroke-width="1" class="rs-lbg"/>')
        elems.append(f'<text y="{label_y}" fill="{lbl_fill}" font-family="JetBrains Mono,monospace" font-size="11" class="rs-lbl" text-anchor="middle">{lbl}</text>')

        # Show xN badge when a loop or parallel Send() node runs > 1 time
        cnt = node_counts.get(nid, 0)
        if cnt > 1:
            elems.append(
                f'<g transform="translate({r + 2},{-r - 2})">'
                f'<circle r="8.5" fill="#b91c1c" stroke="#ffffff" stroke-width="1.4"/>'
                f'<text y="3" text-anchor="middle" fill="#ffffff" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">x{cnt}</text>'
                f'</g>'
            )

        node_parts.append(
            f'<g class="{" ".join(classes)}" transform="translate({cfg["x"]},{cfg["y"]})">{"".join(elems)}</g>'
        )

    return (
        '<div class="rs-stage-body">'
        '<svg class="rs-svg" viewBox="0 0 1120 426" role="img" aria-label="ReqScout LangGraph state topology">'
        '<defs>'
        '<filter id="pencil-sketch" filterUnits="userSpaceOnUse" x="-100" y="-100" width="1320" height="620">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.045" numOctaves="3" seed="11" result="noise"/>'
        '<feDisplacementMap in="SourceGraphic" in2="noise" scale="1.4" xChannelSelector="R" yChannelSelector="G"/>'
        '</filter>'
        '<filter id="ink-bleed" filterUnits="userSpaceOnUse" x="-100" y="-100" width="1320" height="620">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.06" numOctaves="2" seed="5" result="noise"/>'
        '<feDisplacementMap in="SourceGraphic" in2="noise" scale="1.2" xChannelSelector="R" yChannelSelector="G"/>'
        '</filter>'
        '<marker id="arr-pencil" viewBox="0 0 12 12" refX="8.5" refY="6" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 1.5 2.2 L 9.5 6 L 1.8 9.8" fill="none" stroke="rgba(25,25,24,0.52)" stroke-width="1.5" stroke-linecap="round"/></marker>'
        '<marker id="arr-fail" viewBox="0 0 12 12" refX="8.5" refY="6" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 1.5 2.2 L 9.5 6 L 1.8 9.8" fill="none" stroke="rgba(25,25,24,0.65)" stroke-width="1.5" stroke-linecap="round"/></marker>'
        '<marker id="arr-blue" viewBox="0 0 12 12" refX="8.5" refY="6" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 1.5 2 L 9.8 6 L 1.8 10" fill="none" stroke="#1a4480" stroke-width="1.75" stroke-linecap="round"/></marker>'
        '<marker id="arr-amber" viewBox="0 0 12 12" refX="8.5" refY="6" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 1.5 2 L 9.8 6 L 1.8 10" fill="none" stroke="#9a3412" stroke-width="1.75" stroke-linecap="round"/></marker>'
        '<marker id="arr-red" viewBox="0 0 12 12" refX="8.5" refY="6" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 1.5 2 L 9.8 6 L 1.8 10" fill="none" stroke="#b91c1c" stroke-width="1.75" stroke-linecap="round"/></marker>'
        '</defs>'
        '<g aria-hidden="true">'
        '<line x1="20" y1="210" x2="1100" y2="210" stroke="rgba(25,25,24,0.14)" stroke-width="1" stroke-dasharray="8 6" class="rs-axis"/>'
        '<rect x="116" y="34" width="228" height="94" rx="3" fill="rgba(154,52,18,0.03)" stroke="rgba(154,52,18,0.5)" stroke-width="1.2" stroke-dasharray="6 4 2 4" class="rs-zone hitl"/>'
        '<text x="126" y="49" fill="#9a3412" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600" letter-spacing="1.1" class="rs-zlabel hitl">HITL Checkpoints (interrupt)</text>'
        '<rect x="348" y="42" width="218" height="322" rx="3" fill="rgba(25,25,24,0.015)" stroke="rgba(25,25,24,0.34)" stroke-width="1.2" stroke-dasharray="6 4 2 4" class="rs-zone"/>'
        '<text x="358" y="57" fill="#525866" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600" letter-spacing="1.1" class="rs-zlabel">Bounded Retrieval Loop</text>'
        '<rect x="684" y="42" width="318" height="92" rx="3" fill="rgba(25,25,24,0.015)" stroke="rgba(25,25,24,0.34)" stroke-width="1.2" stroke-dasharray="6 4 2 4" class="rs-zone"/>'
        '<text x="694" y="57" fill="#525866" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600" letter-spacing="1.1" class="rs-zlabel">Parallel Map-Reduce &amp; Verify</text>'
        '<rect x="590" y="324" width="150" height="82" rx="3" fill="rgba(185,28,28,0.03)" stroke="rgba(185,28,28,0.52)" stroke-width="1.2" stroke-dasharray="5 3" class="rs-zone fail"/>'
        '<text x="600" y="339" fill="#b91c1c" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600" letter-spacing="1.1" class="rs-zlabel fail">Zero-Results Fallback</text>'
        '</g>'
        f'<g>{"".join(edge_parts)}</g>'
        f'<g>{"".join(node_parts)}</g>'
        '</svg></div>'
    )


def render_ribbon_html(elapsed: float, active_stage: str, postings: int, tool_calls: int, retries: int, paused: bool) -> str:
    stage_cls = "rs-tval paused" if paused else "rs-tval"
    return (
        '<div class="rs-ribbon">'
        f'<div class="rs-tcell"><span class="rs-tlabel">elapsed</span><span class="rs-tval chrono">{elapsed:.2f}s</span></div>'
        f'<div class="rs-tcell"><span class="rs-tlabel">active stage</span><span class="{stage_cls}">{html.escape(active_stage)}</span></div>'
        f'<div class="rs-tcell"><span class="rs-tlabel">postings</span><span class="rs-tval">{postings}</span></div>'
        f'<div class="rs-tcell"><span class="rs-tlabel">tool calls</span><span class="rs-tval">{tool_calls}</span></div>'
        f'<div class="rs-tcell"><span class="rs-tlabel">retries</span><span class="rs-tval">{retries}</span></div>'
        '</div>'
    )


def render_topbar_html(status: str, thread_id: Optional[str]) -> str:
    led_cls = "rs-led paused" if status == "paused" else ("rs-led err" if status == "error" else "rs-led")
    return (
        '<div class="rs-topbar">'
        '<div class="rs-brand">'
        '<h1>ReqScout</h1>'
        '<span class="rs-sep"></span>'
        '<span class="rs-sub">Talent Market Observatory</span>'
        '<span class="rs-tag">LangGraph HITL</span>'
        '</div>'
        f'<div class="rs-status"><span class="{led_cls}"></span><span>thread: {html.escape(thread_id or "ready")}</span></div>'
        '</div>'
    )


def render_panel_head_html(status: str) -> str:
    return (
        '<div class="rs-panel" style="margin-bottom:0;border-bottom-left-radius:0;border-bottom-right-radius:0;">'
        '<div class="rs-panel-head">'
        '<div><span class="rs-panel-title">Observatory</span><span class="rs-panel-sub">live trace of src/graph.py</span></div>'
        f'<span class="rs-pill {html.escape(status)}">{html.escape(status)}</span>'
        '</div></div>'
    )


def render_event_log_html(events: List[Dict[str, str]]) -> str:
    if not events:
        return '<div class="rs-log-list"><div style="padding:18px;text-align:center;color:#8b92a1;">No events yet.</div></div>'
    rows = []
    for ev in reversed(events[-40:]):
        rows.append(
            f'<div class="rs-log-row">'
            f'<span class="rs-log-time">+{ev["t"]}</span>'
            f'<span class="rs-log-tag {ev["kind"]}">{html.escape(ev["tag"])}</span>'
            f'<span>{html.escape(ev["msg"])}</span>'
            f'</div>'
        )
    return f'<div class="rs-log-list">{"".join(rows)}</div>'


@st.cache_resource
def get_compiled_graph():
    """Keep MemorySaver checkpointer alive across Streamlit script reruns."""
    return build_graph()


def get_pending_interrupt(graph, config) -> Optional[Dict[str, Any]]:
    snapshot = graph.get_state(config)
    for task in getattr(snapshot, "tasks", []) or []:
        interrupts = getattr(task, "interrupts", []) or []
        if interrupts:
            return interrupts[0].value
    return None


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "thread_id": None,
        "query_text": "",
        "status": "idle",  # idle | running | paused | complete | error
        "elapsed": 0.0,
        "active_stage": "awaiting requisition",
        "visited_nodes": set(),
        "visited_edges": set(),
        "last_node": "start",
        "paused_node": None,
        "node_counts": {},
        "postings_count": 0,
        "tool_calls": 0,
        "retries": 0,
        "events": [],
        "pending_interrupt": None,
        "final_state": None,
        "error_msg": None,
        "history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _fmt_currency(amount: Optional[float], currency: str) -> str:
    if amount is None:
        return "N/A"
    sym = {"USD": "$", "INR": "₹", "GBP": "£", "EUR": "€"}.get(currency, f"{currency} ")
    return f"{sym}{int(round(amount)):,}"


def run_graph_stream(
    payload: Any,
    ribbon_slot,
    svg_slot,
    log_slot,
    pill_slot,
    topbar_slot,
) -> None:
    """Streams graph node updates live into the observatory SVG, telemetry ribbon, and event log."""
    graph = get_compiled_graph()
    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        # Cap parallel Send() skill workers & ToolNode threads to protect provider RPM
        "max_concurrency": 3,
    }

    t0 = time.perf_counter()
    prior_elapsed = st.session_state.elapsed
    st.session_state.status = "running"
    st.session_state.paused_node = None
    st.session_state.error_msg = None

    def _paint() -> None:
        # Slots stay on .markdown: .html() iframes collapse the width:100% SVG
        # to zero height in this Streamlit version (verified by screenshot).
        pill_slot.markdown(render_panel_head_html(st.session_state.status), unsafe_allow_html=True)
        topbar_slot.markdown(
            render_topbar_html(st.session_state.status, st.session_state.thread_id),
            unsafe_allow_html=True,
        )
        ribbon_slot.markdown(
            render_ribbon_html(
                elapsed=st.session_state.elapsed,
                active_stage=st.session_state.active_stage,
                postings=st.session_state.postings_count,
                tool_calls=st.session_state.tool_calls,
                retries=st.session_state.retries,
                paused=(st.session_state.status == "paused"),
            ),
            unsafe_allow_html=True,
        )
        svg_slot.markdown(
            render_graph_svg(
                visited_nodes=st.session_state.visited_nodes,
                visited_edges=st.session_state.visited_edges,
                current_node=st.session_state.last_node if st.session_state.status == "running" else None,
                paused_node=st.session_state.paused_node,
                node_counts=st.session_state.node_counts,
            ),
            unsafe_allow_html=True,
        )
        log_slot.markdown(render_event_log_html(st.session_state.events), unsafe_allow_html=True)

    _paint()

    try:
        for chunk in graph.stream(payload, config=config, stream_mode="updates"):
            st.session_state.elapsed = prior_elapsed + (time.perf_counter() - t0)

            for node_name, update in chunk.items():
                if node_name == "__interrupt__":
                    st.session_state.events.append({
                        "t": f"{st.session_state.elapsed:.2f}",
                        "kind": "hitl",
                        "tag": "pause",
                        "msg": "Checkpointed via interrupt() — awaiting human input",
                    })
                    continue

                # Record node transition & loop counts
                prev = st.session_state.last_node
                if prev in GRAPH_NODES and node_name in GRAPH_NODES:
                    st.session_state.visited_edges.add((prev, node_name))
                st.session_state.visited_nodes.add(node_name)
                st.session_state.node_counts[node_name] = st.session_state.node_counts.get(node_name, 0) + 1
                st.session_state.last_node = node_name
                st.session_state.active_stage = node_name

                # Pull live counters from node state diffs
                if isinstance(update, dict):
                    if "deduped_postings" in update and isinstance(update["deduped_postings"], list):
                        st.session_state.postings_count = len(update["deduped_postings"])
                    if "tool_call_count" in update:
                        st.session_state.tool_calls = int(update["tool_call_count"])
                    if "retry_count" in update:
                        st.session_state.retries = int(update["retry_count"])

                st.session_state.events.append({
                    "t": f"{st.session_state.elapsed:.2f}",
                    "kind": "node",
                    "tag": "stage",
                    "msg": node_name,
                })
                _paint()

        # Check whether the graph paused on an interrupt() or finished
        interrupt_payload = get_pending_interrupt(graph, config)
        st.session_state.pending_interrupt = interrupt_payload

        if interrupt_payload is not None:
            itype = interrupt_payload.get("type")
            pnode = "clarify_user" if itype == "clarification_needed" else "approve_plan"
            st.session_state.status = "paused"
            st.session_state.paused_node = pnode
            st.session_state.visited_nodes.add(pnode)
            st.session_state.visited_edges.add((st.session_state.last_node, pnode))
            st.session_state.last_node = pnode
            st.session_state.active_stage = f"paused: {pnode}"
        else:
            st.session_state.visited_edges.add((st.session_state.last_node, "end"))
            st.session_state.visited_nodes.add("end")
            st.session_state.last_node = "end"
            st.session_state.status = "complete"
            st.session_state.active_stage = "complete"
            final_vals = graph.get_state(config).values
            st.session_state.final_state = final_vals

            brief = final_vals.get("brief_json") or {}
            st.session_state.events.append({
                "t": f"{st.session_state.elapsed:.2f}",
                "kind": "sys",
                "tag": "done",
                "msg": f"{brief.get('hiring_outlook', 'Complete')} · {st.session_state.postings_count} postings",
            })

            # Save snapshot to session run history for one-click replay/inspection
            st.session_state.history.insert(0, {
                "query": st.session_state.query_text,
                "outlook": brief.get("hiring_outlook", "—"),
                "postings": st.session_state.postings_count,
                "elapsed": round(st.session_state.elapsed, 2),
                "visited_nodes": set(st.session_state.visited_nodes),
                "visited_edges": set(st.session_state.visited_edges),
                "node_counts": dict(st.session_state.node_counts),
                "final_state": final_vals,
                "events": list(st.session_state.events),
            })
            st.session_state.history = st.session_state.history[:10]

        _paint()

    except Exception as exc:
        st.session_state.status = "error"
        st.session_state.active_stage = "failed"
        st.session_state.error_msg = f"{type(exc).__name__}: {exc}"
        st.session_state.events.append({
            "t": f"{st.session_state.elapsed:.2f}",
            "kind": "err",
            "tag": "error",
            "msg": st.session_state.error_msg,
        })
        _paint()


# --- Page Render ---
st.html(STUDIO_CSS)
init_session_state()

# Topbar (repainted via slot during runs so thread/status stay live)
topbar_slot = st.empty()
topbar_slot.markdown(
    render_topbar_html(st.session_state.status, st.session_state.thread_id),
    unsafe_allow_html=True,
)

# Query Bar + Quick Demo Presets
p_col1, p_col2, p_col3, p_col4 = st.columns([1.4, 1.4, 1.8, 3.4])
if p_col1.button("Clear: Data Analyst, Bangalore", use_container_width=True):
    st.session_state.query_input = "Data Analyst, Bangalore"
if p_col2.button("Ambiguous: Engineer, Texas", use_container_width=True):
    st.session_state.query_input = "Engineer, Texas"
approve_plan = p_col3.checkbox("HITL #2: Approve Search Plan", value=False)

with st.form("scout_form", clear_on_submit=False):
    q_col, btn_col = st.columns([6, 1.2])
    raw_query = q_col.text_input(
        "Hiring Requisition",
        key="query_input",
        placeholder="Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas')...",
        label_visibility="collapsed",
    )
    run_clicked = btn_col.form_submit_button("Run Scout", type="primary", use_container_width=True)

# Main 2-Column Console (Observatory + Brief on Left | Stream + History on Right)
left_col, right_col = st.columns([2.6, 1.0], gap="medium")

with left_col:
    pill_slot = st.empty()
    pill_slot.markdown(render_panel_head_html(st.session_state.status), unsafe_allow_html=True)
    ribbon_slot = st.empty()
    svg_slot = st.empty()
    st.markdown(
        '<div class="rs-stage-foot" style="border:1px solid var(--line-strong);border-top:0;border-radius:0 0 4px 4px;margin-bottom:14px;">'
        '<span>&gt; 15-node StateGraph · checkpointer-backed HITL · parallel Send() map-reduce</span>'
        '<div class="rs-legend">'
        '<span><i style="background:#1a4480"></i>visited</span>'
        '<span><i style="background:#9a3412"></i>hitl pause</span>'
        '<span><i style="background:#b91c1c"></i>zero-results</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )

with right_col:
    st.markdown(
        '<div class="rs-panel" style="margin-bottom:0;border-bottom-left-radius:0;border-bottom-right-radius:0;">'
        '<div class="rs-panel-head">'
        '<div><span class="rs-panel-title">Execution Stream</span><span class="rs-panel-sub">graph.stream(updates)</span></div>'
        f'<span class="rs-panel-sub">{len(st.session_state.events)} events</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    log_slot = st.empty()

    # Session Run History
    st.markdown(
        '<div class="rs-panel" style="margin-top:14px;margin-bottom:6px;">'
        '<div class="rs-panel-head">'
        '<div><span class="rs-panel-title">Session History</span><span class="rs-panel-sub">click to inspect</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.history:
        st.caption("Completed runs appear here for instant replay.")
    else:
        for idx, item in enumerate(st.session_state.history):
            label = f"{item['query']}  ·  {item['postings']} jobs  ·  {item['elapsed']}s"
            if st.button(label, key=f"hist_{idx}", use_container_width=True):
                st.session_state.query_text = item["query"]
                st.session_state.status = "complete"
                st.session_state.elapsed = item["elapsed"]
                st.session_state.active_stage = "replayed"
                st.session_state.visited_nodes = set(item["visited_nodes"])
                st.session_state.visited_edges = set(item["visited_edges"])
                st.session_state.node_counts = dict(item["node_counts"])
                st.session_state.postings_count = item["postings"]
                st.session_state.final_state = item["final_state"]
                st.session_state.events = list(item["events"])
                st.session_state.pending_interrupt = None
                st.rerun()

# Render current snapshot before handling new run / resume triggers
pill_slot.markdown(render_panel_head_html(st.session_state.status), unsafe_allow_html=True)
ribbon_slot.markdown(
    render_ribbon_html(
        elapsed=st.session_state.elapsed,
        active_stage=st.session_state.active_stage,
        postings=st.session_state.postings_count,
        tool_calls=st.session_state.tool_calls,
        retries=st.session_state.retries,
        paused=(st.session_state.status == "paused"),
    ),
    unsafe_allow_html=True,
)
svg_slot.markdown(
    render_graph_svg(
        visited_nodes=st.session_state.visited_nodes,
        visited_edges=st.session_state.visited_edges,
        current_node=None,
        paused_node=st.session_state.paused_node,
        node_counts=st.session_state.node_counts,
    ),
    unsafe_allow_html=True,
)
log_slot.markdown(render_event_log_html(st.session_state.events), unsafe_allow_html=True)

# Trigger a brand-new run
if run_clicked and raw_query.strip():
    st.session_state.thread_id = f"reqscout-{uuid.uuid4().hex[:8]}"
    st.session_state.query_text = raw_query.strip()
    st.session_state.elapsed = 0.0
    st.session_state.active_stage = "start"
    st.session_state.visited_nodes = {"start"}
    st.session_state.visited_edges = set()
    st.session_state.last_node = "start"
    st.session_state.paused_node = None
    st.session_state.node_counts = {}
    st.session_state.postings_count = 0
    st.session_state.tool_calls = 0
    st.session_state.retries = 0
    st.session_state.events = [{"t": "0.00", "kind": "sys", "tag": "start", "msg": f"Query: {raw_query.strip()}"}]
    st.session_state.pending_interrupt = None
    st.session_state.final_state = None

    run_graph_stream(
        payload={
            "raw_query": raw_query.strip(),
            "require_plan_approval": approve_plan,
            "assumptions": [],
            "batch_skill_counts": [],
            "search_messages": [],
        },
        ribbon_slot=ribbon_slot,
        svg_slot=svg_slot,
        log_slot=log_slot,
        pill_slot=pill_slot,
        topbar_slot=topbar_slot,
    )
    st.rerun()

# Left-column Error, HITL Pause Panel, and Final Market Brief
with left_col:
    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)

    pending = st.session_state.pending_interrupt
    if pending:
        itype = pending.get("type", "input")
        st.markdown(
            f'<div class="rs-hitl-box">'
            f'<div class="rs-hitl-title">Paused at Checkpointer · {html.escape(itype)}</div>'
            f'<div>{html.escape(pending.get("message", "Input required to resume."))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if itype == "clarification_needed":
            for i, q in enumerate(pending.get("questions", []), 1):
                st.markdown(f"**{i}.** {q}")
            with st.form("hitl_clarify_form"):
                ans = st.text_area(
                    "Your Answers",
                    placeholder="e.g., Software Engineer (mid-level), hybrid, Austin, TX",
                    height=85,
                )
                if st.form_submit_button("Resume Graph (Command.resume)", type="primary"):
                    st.session_state.events.append({
                        "t": f"{st.session_state.elapsed:.2f}",
                        "kind": "hitl",
                        "tag": "resume",
                        "msg": f"Answers submitted: {ans.strip()[:80]}",
                    })
                    run_graph_stream(Command(resume=ans.strip()), ribbon_slot, svg_slot, log_slot, pill_slot, topbar_slot)
                    st.rerun()

        elif itype == "plan_approval":
            st.code(json.dumps(pending.get("search_plan", {}), indent=2), language="json")
            with st.form("hitl_plan_form"):
                feedback = st.text_area(
                    "Optional edits (leave blank to approve, or enter natural-language feedback / JSON)",
                    height=80,
                )
                c1, c2 = st.columns(2)
                ok_btn = c1.form_submit_button("Approve As-Is", type="primary", use_container_width=True)
                ed_btn = c2.form_submit_button("Apply Edits & Resume", use_container_width=True)
                if ok_btn or ed_btn:
                    reply = "approve" if ok_btn else (feedback.strip() or "approve")
                    st.session_state.events.append({
                        "t": f"{st.session_state.elapsed:.2f}",
                        "kind": "hitl",
                        "tag": "resume",
                        "msg": f"Plan decision: {reply[:60]}",
                    })
                    run_graph_stream(Command(resume=reply), ribbon_slot, svg_slot, log_slot, pill_slot, topbar_slot)
                    st.rerun()

    final_state = st.session_state.final_state
    if final_state and final_state.get("brief_json"):
        brief = final_state["brief_json"]
        notes = brief.get("run_notes", {})
        stats = final_state.get("market_stats") or {}
        comp = stats.get("compensation") or {}
        verify_errs = final_state.get("verify_errors") or []

        median_str = _fmt_currency(comp.get("median"), comp.get("currency", "USD"))
        ver_label = "PASS (0 drift)" if not verify_errs else f"{len(verify_errs)} warnings"
        ver_cls = "" if not verify_errs else "warn"

        st.markdown(
            '<dl class="rs-metrics-bar">'
            f'<div class="rs-mcell"><dt>postings analyzed</dt><dd>{notes.get("postings_analyzed", 0)}</dd></div>'
            f'<div class="rs-mcell"><dt>disclosed median</dt><dd>{html.escape(median_str)}</dd></div>'
            f'<div class="rs-mcell"><dt>hiring outlook</dt><dd>{html.escape(str(brief.get("hiring_outlook", "—")))}</dd></div>'
            f'<div class="rs-mcell"><dt>outside-judge verifier</dt><dd class="{ver_cls}">{html.escape(ver_label)}</dd></div>'
            '</dl>',
            unsafe_allow_html=True,
        )

        tab_brief, tab_audit, tab_json = st.tabs(["Market Brief", "Stats & Skills Audit", "Structured JSON"])

        with tab_brief:
            # Render as Markdown (not raw HTML) so headings/bullets format correctly
            # and any HTML in LLM-generated text is sanitized by Streamlit.
            with st.container(border=True):
                st.markdown(final_state.get("brief_markdown", "") or "_No brief generated._")
            st.download_button(
                "Download brief.md",
                data=final_state.get("brief_markdown", ""),
                file_name="brief.md",
                mime="text/markdown",
            )

        with tab_audit:
            if not verify_errs:
                st.success("Outside-judge verification passed: all numeric claims match deterministic Python stats.")
            else:
                st.warning("Residual verification warnings:\n- " + "\n- ".join(verify_errs))

            merged_skills = final_state.get("merged_skills") or []
            if merged_skills:
                st.markdown("**Extracted Skills (Map-Reduce Frequency)**")
                max_cnt = max((s.get("postings_count", 1) for s in merged_skills[:12]), default=1)
                bars = []
                for s in merged_skills[:12]:
                    pct_w = min(100, int((s.get("postings_count", 0) / max_cnt) * 100))
                    bars.append(
                        f'<div class="rs-skill-row">'
                        f'<span>{html.escape(s["skill"])}</span>'
                        f'<div class="rs-bar-track"><div class="rs-bar-fill" style="width:{pct_w}%"></div></div>'
                        f'<span style="text-align:right;color:#525866;">{s["postings_count"]} ({s["share_pct"]}%)</span>'
                        f'</div>'
                    )
                st.markdown("".join(bars), unsafe_allow_html=True)

            if stats:
                st.markdown("**Deterministic `market_stats` (Python)**")
                st.json(stats)

        with tab_json:
            json_str = json.dumps(brief, indent=2)
            st.json(brief)
            st.download_button(
                "Download brief.json",
                data=json_str,
                file_name="brief.json",
                mime="application/json",
            )

