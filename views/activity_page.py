"""Agent activity log: what each agent did and when."""
from __future__ import annotations

import streamlit as st

from core import db
from views import state, ui

COLOURS = {"Planning": "#3B82F6", "Search": "#10B981", "Ranking": "#F59E0B", "Reader": "#06B6D4", "Analysis": "#8B5CF6",
           "Comparison": "#EC4899", "Gap": "#EF4444", "Feasibility": "#14B8A6", "Validation": "#22C55E", "Solution": "#F97316"}


def render() -> None:
    p = state.require_project()
    if not p:
        return
    ui.hero("Agent activity", "A transparent log of every step the agents took.")
    rows = db.query("SELECT * FROM activity WHERE project_id=? ORDER BY id DESC", (p["id"],))
    if not rows:
        st.caption("No activity yet.")
    for a in rows:
        colour = next((c for k, c in COLOURS.items() if a["agent"].startswith(k)), "#64748B")
        ui.card(a["agent"], f"<div>{a['message']}</div><div class='sm-muted'>{a['created_at'].replace('T', ' ')}</div>", colour)
