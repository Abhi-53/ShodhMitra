"""Shared look and feel: colourful CSS (works in light and dark themes) and small components."""
from __future__ import annotations

from html import escape

import streamlit as st

GRADIENT = "linear-gradient(120deg,#4F46E5 0%,#7C3AED 35%,#DB2777 70%,#F97316 100%)"

AGENT_COLOURS = {
    "planning": "#3B82F6", "search": "#10B981", "ranking": "#F59E0B", "screening": "#A855F7", "reader": "#06B6D4",
    "analysis": "#8B5CF6", "comparison": "#EC4899", "gaps": "#EF4444", "feasibility": "#14B8A6",
    "validation": "#22C55E", "solution": "#F97316",
}
VERDICT = {
    "evidence": ("#16A34A", ""),
    "theoretical": ("#D97706", ""),
    "not_feasible": ("#DC2626", ""),
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Poppins', sans-serif !important; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 1.6rem; max-width: 1350px; }}

/* hero banner */
.sm-hero {{ background: {GRADIENT}; border-radius: 22px; padding: 26px 30px; color: #fff;
  box-shadow: 0 12px 34px rgba(124,58,237,.28); margin-bottom: 18px; position: relative; overflow: hidden; }}
.sm-hero:after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
  border-radius: 50%; background: rgba(255,255,255,.12); }}
.sm-hero h1 {{ color: #fff !important; margin: 0 0 4px 0; font-size: 2.0rem; }}
.sm-hero p {{ color: rgba(255,255,255,.92); margin: 0; font-size: 1.02rem; }}

/* KPI tiles */
.sm-kpi {{ border-radius: 18px; padding: 16px 18px; color: #fff; min-height: 96px;
  box-shadow: 0 8px 20px rgba(0,0,0,.12); transition: transform .18s ease, box-shadow .18s ease; }}
.sm-kpi:hover {{ transform: translateY(-3px); box-shadow: 0 14px 28px rgba(0,0,0,.18); }}
.sm-kpi .v {{ font-family: 'Poppins'; font-size: 2rem; font-weight: 700; line-height: 1.1; }}
.sm-kpi .l {{ font-size: .9rem; opacity: .95; }}

/* cards */
.sm-card {{ border-radius: 16px; padding: 14px 16px; margin: 6px 0 10px 0;
  border: 1px solid rgba(148,163,184,.35); border-left: 6px solid var(--c, #7C3AED);
  background: color-mix(in srgb, var(--c, #7C3AED) 7%, transparent);
  transition: transform .15s ease, box-shadow .15s ease; }}
.sm-card:hover {{ transform: translateY(-2px); box-shadow: 0 10px 24px rgba(0,0,0,.10); }}
.sm-card h4 {{ margin: 0 0 6px 0; font-size: 1.02rem; }}
.sm-muted {{ opacity: .75; font-size: .88rem; }}

/* badges */
.sm-badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .76rem; font-weight: 600;
  margin: 0 6px 4px 0; color: #fff; background: var(--b, #6366F1); }}

/* verdict banner */
.sm-verdict {{ border-radius: 16px; padding: 14px 18px; margin: 8px 0; color: #fff; font-weight: 600;
  background: var(--v); box-shadow: 0 8px 20px color-mix(in srgb, var(--v) 35%, transparent); }}
.sm-disclaimer {{ border-radius: 12px; padding: 10px 14px; margin: 8px 0; font-size: .86rem;
  border: 1px dashed rgba(148,163,184,.8); background: rgba(148,163,184,.10); }}

/* score bar */
.sm-bar {{ height: 8px; border-radius: 99px; background: rgba(148,163,184,.25); overflow: hidden; margin: 4px 0 8px 0; }}
.sm-bar > div {{ height: 100%; border-radius: 99px; background: {GRADIENT}; }}

/* quote */
.sm-quote {{ border-left: 3px solid #A78BFA; padding: 6px 10px; margin: 6px 0; font-style: italic;
  background: rgba(167,139,250,.10); border-radius: 0 10px 10px 0; font-size: .92rem; }}

/* pipeline tracker */
.sm-steps {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 14px 0; }}
.sm-step {{ padding: 6px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600;
  border: 2px solid var(--c); color: var(--c); background: color-mix(in srgb, var(--c) 8%, transparent); }}
.sm-step.done {{ background: var(--c); color: #fff; }}
.sm-step.now {{ box-shadow: 0 0 0 4px color-mix(in srgb, var(--c) 30%, transparent); animation: pulse 1.6s infinite; }}
@keyframes pulse {{ 0% {{ box-shadow: 0 0 0 0 color-mix(in srgb, var(--c) 45%, transparent); }}
  70% {{ box-shadow: 0 0 0 10px transparent; }} 100% {{ box-shadow: 0 0 0 0 transparent; }} }}

/* buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius: 999px !important; font-weight: 600 !important; transition: all .18s ease !important; }}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
  transform: translateY(-2px); box-shadow: 0 8px 18px rgba(124,58,237,.30); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background: {GRADIENT} !important; border: 0 !important; color: #fff !important; }}

/* sidebar */
section[data-testid="stSidebar"] .sm-logo {{ font-family: 'Poppins'; font-weight: 700; font-size: 1.45rem;
  background: {GRADIENT}; -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
div[data-testid="stExpander"] details {{ border-radius: 14px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='sm-hero'><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>", unsafe_allow_html=True)


def kpi(col, value, label: str, colour_a: str, colour_b: str) -> None:
    col.markdown(
        f"<div class='sm-kpi' style='background:linear-gradient(135deg,{colour_a},{colour_b})'>"
        f"<div class='v'>{escape(str(value))}</div><div class='l'>{escape(label)}</div></div>",
        unsafe_allow_html=True,
    )


def badge(text: str, colour: str = "#6366F1") -> str:
    return f"<span class='sm-badge' style='--b:{colour}'>{escape(text)}</span>"


def card(title: str, body_html: str = "", colour: str = "#7C3AED") -> None:
    st.markdown(f"<div class='sm-card' style='--c:{colour}'><h4>{escape(title)}</h4>{body_html}</div>",
                unsafe_allow_html=True)


def score_bar(value: float) -> str:
    v = max(0, min(100, float(value or 0)))
    return f"<div class='sm-bar'><div style='width:{v:.0f}%'></div></div>"


def quote(text: str, source: str = "") -> None:
    src = f"<br><span class='sm-muted' style='font-style:normal'>{source}</span>" if source else ""
    st.markdown(f"<div class='sm-quote'>“{escape(text)}”{src}</div>", unsafe_allow_html=True)


def verdict_banner(v: dict) -> None:
    colour, dot = VERDICT.get(v.get("verdict"), ("#6366F1", ""))
    extra = f" · confidence {v.get('confidence')}" if v.get("confidence") else ""
    st.markdown(
        f"<div class='sm-verdict' style='--v:{colour}'>{dot} {escape(str(v.get('label', '')))} "
        f"· score {v.get('score', 0)}/100{extra}</div>", unsafe_allow_html=True)


def disclaimer(text: str) -> None:
    st.markdown(f"<div class='sm-disclaimer'><b>Important:</b> {escape(text)}</div>", unsafe_allow_html=True)


def pipeline(stage: str) -> None:
    from graph.workflow import ORDER
    stage_map = {"new": -1, "planned": 0, "searched": 1, "ranked": 2, "screened": 3, "read": 4, "analysed": 5,
                 "compared": 6, "gaps": 7, "feasibility": 8, "validated": 9, "solution": 10}
    done_upto = stage_map.get(stage, -1)
    names = ORDER + ["solution"]
    chips = []
    for i, n in enumerate(names):
        cls = "done" if i <= done_upto else ("now" if i == done_upto + 1 else "")
        mark = "✓ " if i <= done_upto else ""
        chips.append(f"<span class='sm-step {cls}' style='--c:{AGENT_COLOURS[n]}'>{mark}{n.title()}</span>")
    st.markdown("<div class='sm-steps'>" + "".join(chips) + "</div>", unsafe_allow_html=True)


def link(url: str, text: str = "Open") -> str:
    return f"<a href='{escape(url)}' target='_blank'>{escape(text)} </a>" if url else ""
