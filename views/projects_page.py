"""My projects: open or delete past research projects."""
from __future__ import annotations

import streamlit as st

from core import db, vectorstore
from views import ui


def render() -> None:
    ui.hero("My projects", "All your research, saved to your account.")
    rows = db.query("SELECT * FROM projects WHERE user_id=? ORDER BY updated_at DESC", (st.session_state["user"]["id"],))
    if not rows:
        st.caption("No projects yet.")
    for r in rows:
        n = db.query_one("SELECT COUNT(*) AS n FROM papers WHERE project_id=?", (r["id"],))["n"]
        g = db.query_one("SELECT COUNT(*) AS n FROM gaps WHERE project_id=?", (r["id"],))["n"]
        with st.container(border=True):
            c1, c2, c3 = st.columns([4, 1, 1])
            c1.markdown(f"**{r['topic']}**<br><span class='sm-muted'>{n} papers · {g} gaps · stage: {r['stage']} · "
                        f"updated {r['updated_at'].replace('T', ' ')}</span>", unsafe_allow_html=True)
            if c2.button("Open", key=f"open{r['id']}", type="primary", width="stretch"):
                st.session_state["project_id"] = r["id"]
                st.session_state.pop("chat_id", None)
                st.switch_page(st.session_state["pages"]["dashboard"])
            if c3.button("Delete", key=f"del{r['id']}", width="stretch"):
                st.session_state["confirm_delete"] = r["id"]
            if st.session_state.get("confirm_delete") == r["id"]:
                st.warning("Delete this project and all its papers, chats and files?")
                if st.button("Yes, delete", key=f"yes{r['id']}"):
                    pid = r["id"]
                    for t in ("papers", "analyses", "gaps", "files", "activity", "reading_list", "comparisons"):
                        db.execute(f"DELETE FROM {t} WHERE project_id=?", (pid,))
                    for c in db.query("SELECT id FROM chats WHERE project_id=?", (pid,)):
                        db.execute("DELETE FROM messages WHERE chat_id=?", (c["id"],))
                    db.execute("DELETE FROM chats WHERE project_id=?", (pid,))
                    db.execute("DELETE FROM projects WHERE id=?", (pid,))
                    try:
                        vectorstore._get()[0].delete_collection(f"project_{pid}")
                    except Exception:
                        pass
                    if st.session_state.get("project_id") == pid:
                        st.session_state.pop("project_id")
                    st.session_state.pop("confirm_delete", None)
                    st.rerun()
