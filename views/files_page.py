"""Generated files: every file the agents produced, ready to download."""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from agents import comparison_agent, mentor_agent
from core import db
from views import state, ui

ICONS = {"gap_summary": "", "report": ""}


def render() -> None:
    p = state.require_project()
    if not p:
        return
    pid = p["id"]
    ui.hero("Generated files", "Gap summaries, reports, comparison tables and chat exports in one place.")
    files = db.query("SELECT * FROM files WHERE project_id=? ORDER BY id DESC", (pid,))
    if not files:
        st.caption("No documents yet. Export a gap summary or a report from Gaps & solutions.")
    for f in files:
        c1, c2 = st.columns([4, 1])
        icon = ICONS.get(f["kind"], "")
        c1.markdown(f"{icon} **{f['label']}**  <span class='sm-muted'>{f['created_at'].replace('T', ' ')}</span>",
                    unsafe_allow_html=True)
        if os.path.exists(f["path"]):
            with open(f["path"], "rb") as fh:
                c2.download_button("Download", fh.read(), file_name=os.path.basename(f["path"]),
                                   key=f"f{f['id']}", width="stretch")
        else:
            c2.caption("file missing")
    st.markdown("### Data exports")
    cmp = comparison_agent.get(pid)
    if cmp.get("rows"):
        df = pd.DataFrame(cmp["rows"]).drop(columns=["paper_id"])
        st.download_button("Comparison matrix (CSV)", df.to_csv(index=False).encode(), "comparison.csv")
    papers = db.papers(pid)
    if papers:
        df = pd.DataFrame(papers)[["title", "authors", "year", "venue", "doi", "url", "citations", "source", "score", "selected", "read_status"]]
        st.download_button("All papers (CSV)", df.to_csv(index=False).encode(), "papers.csv")
    for c in mentor_agent.chats(pid):
        if mentor_agent.messages(c["id"]):
            st.download_button(f"Chat: {c['title']} (Markdown)", mentor_agent.export_chat(c["id"]),
                               file_name=f"chat_{c['id']}.md", key=f"c{c['id']}")
