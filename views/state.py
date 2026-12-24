"""Session helpers shared by all pages."""
from __future__ import annotations

import streamlit as st

from core import db, llm
from graph import workflow
from views import ui


def user() -> dict | None:
    return st.session_state.get("user")


def project() -> dict | None:
    pid = st.session_state.get("project_id")
    if not pid:
        return None
    p = db.get_project(pid)
    if not p or not user() or p["user_id"] != user()["id"]:
        return None
    return p


def require_project() -> dict | None:
    p = project()
    if not p:
        ui.hero("No project open", "Start new research from the Dashboard or open one from My projects.")
        if st.button("Start new research", type="primary"):
            st.switch_page(st.session_state["pages"]["dashboard"])
        return None
    return p


def run_agents(project_id: int, start: str, stop: str, title: str) -> bool:
    """Run part of the LangGraph pipeline with a live status box. Returns True on success."""
    if not llm.is_configured():
        st.error("No AI key found. Add GOOGLE_API_KEY to the .env file (see README), or set MOCK_LLM=1 for demo mode.")
        return False
    with st.status(title, expanded=True) as box:
        def progress(msg: str) -> None:
            box.write("" + msg)
        try:
            results = workflow.run(project_id, start, stop, progress=progress)
        except llm.LLMUnavailable as exc:
            box.update(label="Stopped: AI limit reached or key problem", state="error")
            st.error(str(exc) + "  Finished steps are saved; try again in a minute.")
            return False
        except Exception as exc:  # show the error instead of crashing the dashboard
            box.update(label="Something went wrong", state="error")
            st.exception(exc)
            return False
        box.update(label=title.replace("Running", "Finished"), state="complete", expanded=False)
    st.session_state["last_results"] = results
    return True
