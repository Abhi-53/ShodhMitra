"""Uploads: drag-and-drop PDFs at any time; they are read and indexed immediately."""
from __future__ import annotations

import streamlit as st

from agents import reader_agent
from core import db
from views import state, ui


def render() -> None:
    p = state.require_project()
    if not p:
        return
    pid = p["id"]
    ui.hero("Uploads", "Share any papers you have. ShodhMitra reads them and uses them in analysis, gaps and chat.")
    files = st.file_uploader("Drop PDF papers here", type=["pdf"], accept_multiple_files=True)
    if files and st.button("Add and read these papers", type="primary"):
        bar = st.progress(0.0)
        for i, f in enumerate(files, start=1):
            try:
                paper_id = reader_agent.save_upload(pid, f.name, f.getvalue())
                reader_agent.read_paper(pid, db.query_one("SELECT * FROM papers WHERE id=?", (paper_id,)))
            except ValueError as exc:
                st.error(str(exc))
            bar.progress(i / len(files))
        st.success("Done. Re-run the analysis from the Dashboard so the new papers are included in the gaps.")
    st.markdown("### Your uploaded papers")
    ups = db.papers(pid, "uploaded=1")
    if not ups:
        st.caption("Nothing uploaded yet.")
    for u in ups:
        status = {"full": "read in full", "abstract": "abstract only", "failed": "could not read"}.get(u["read_status"], "⏳ waiting")
        ui.card(u["title"][:120], f"<span class='sm-muted'>{status} · {u['pages']} pages</span>", "#8B5CF6")
