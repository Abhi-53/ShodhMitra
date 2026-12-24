"""Insights: colourful charts about the literature found."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.gap_agent import all_gaps
from core import db
from views import state, ui

PALETTE = ["#6366F1", "#EC4899", "#10B981", "#F59E0B", "#06B6D4", "#8B5CF6", "#EF4444", "#14B8A6"]


def _style(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Inter"), legend_title_text="")
    return fig


def render() -> None:
    p = state.require_project()
    if not p:
        return
    pid = p["id"]
    ui.hero("Insights", "How the literature on your topic looks at a glance.")
    papers = db.papers(pid)
    if not papers:
        st.info("Charts appear after the search.")
        return
    df = pd.DataFrame(papers)
    df["first_source"] = df["source"].str.split(",").str[0]
    c1, c2 = st.columns(2)
    years = df.dropna(subset=["year"]).groupby("year").size().reset_index(name="papers")
    c1.plotly_chart(_style(px.bar(years, x="year", y="papers", title="Papers per year",
                                  color_discrete_sequence=["#7C3AED"])), width="stretch")
    src = df.groupby("first_source").size().reset_index(name="papers")
    c2.plotly_chart(_style(px.pie(src, names="first_source", values="papers", hole=.55, title="Where papers came from",
                                  color_discrete_sequence=PALETTE)), width="stretch")
    c3, c4 = st.columns(2)
    venues = df[df["venue"].astype(bool)].groupby("venue").size().nlargest(8).reset_index(name="papers")
    if not venues.empty:
        c3.plotly_chart(_style(px.bar(venues, x="papers", y="venue", orientation="h", title="Top venues",
                                      color="venue", color_discrete_sequence=PALETTE).update_layout(showlegend=False)),
                        width="stretch")
    c4.plotly_chart(_style(px.scatter(df, x="year", y="score", size=df["citations"].clip(lower=1) ** 0.5, color="first_source",
                                      hover_name="title", title="Ranking score vs year (bubble = citations)",
                                      color_discrete_sequence=PALETTE)), width="stretch")
    gaps = all_gaps(pid)
    if gaps:
        gdf = pd.DataFrame([{"gap": g["title"][:40], "score": g["feasibility"].get("score", 0),
                             "verdict": g["feasibility"].get("label", "pending")} for g in gaps])
        st.plotly_chart(_style(px.bar(gdf, x="score", y="gap", color="verdict", orientation="h", range_x=[0, 100],
                                      title="Feasibility score per gap",
                                      color_discrete_map={"Evidence-backed": "#16A34A", "Theoretically possible": "#D97706",
                                                          "Not feasible right now": "#DC2626"})), width="stretch")
