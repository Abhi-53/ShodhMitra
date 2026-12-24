"""ShodhMitra: AI research assistant that finds, validates and explains research gaps.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="ShodhMitra", layout="wide", initial_sidebar_state="expanded")

from core import auth, config, db, llm  # noqa: E402
from views import (activity_page, chat_page, dashboard_page, experiments_page, files_page, gaps_page, insights_page,  # noqa: E402
                   papers_page, projects_page, settings_page, ui, uploads_page)

ui.inject_css()


def login_screen() -> None:
    ui.hero("ShodhMitra ", "From a research topic to a validated, feasible research gap, with proof from real papers.")
    left, mid, right = st.columns([1, 1.3, 1])
    with mid:
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        with tab_in:
            with st.form("login"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", type="primary", width="stretch"):
                    user = auth.login(u, p)
                    if user:
                        st.session_state["user"] = user
                        st.rerun()
                    st.error("Wrong username or password.")
        with tab_up:
            with st.form("register"):
                u = st.text_input("Choose a username")
                p = st.text_input("Choose a password (6+ characters)", type="password")
                p2 = st.text_input("Repeat password", type="password")
                if st.form_submit_button("Create account", type="primary", width="stretch"):
                    if p != p2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = auth.register(u, p)
                        (st.success if ok else st.error)(msg)
    st.markdown(
        "<div style='text-align:center;margin-top:24px' class='sm-muted'>"
        "Searches OpenAlex · Semantic Scholar · arXiv · PubMed · every claim checked against the paper text"
        "</div>", unsafe_allow_html=True)


def sidebar(pages: dict) -> None:
    with st.sidebar:
        st.markdown("<div class='sm-logo'>ShodhMitra</div>", unsafe_allow_html=True)
        st.caption(f"Signed in as **{st.session_state['user']['username']}**")
        if st.button("New research", type="primary", width="stretch"):
            st.session_state.pop("project_id", None)
            st.switch_page(pages["dashboard"])
        projects = db.query("SELECT id, topic FROM projects WHERE user_id=? ORDER BY updated_at DESC",
                            (st.session_state["user"]["id"],))
        if projects:
            ids = [p["id"] for p in projects]
            current = st.session_state.get("project_id")
            idx = ids.index(current) if current in ids else None
            choice = st.selectbox("Open project", ids, index=idx, placeholder="Choose a project",
                                  format_func=lambda i: next(p["topic"] for p in projects if p["id"] == i)[:40])
            if choice and choice != current:
                st.session_state["project_id"] = choice
                st.session_state.pop("chat_id", None)
                st.rerun()
        st.divider()
        use = llm.usage_today()
        if config.MOCK_LLM:
            st.warning("Demo mode: answers are simulated (MOCK_LLM=1).")
        elif not llm.available_providers():
            st.error("No AI key set. See Settings.")
        st.caption(f"AI usage today: **{use['calls']}** calls · ~{use['tokens'] // 1000}K tokens")
        st.caption("Light / dark: menu ⋮ (top right) → Settings → Theme")
        if st.button("Sign out", width="stretch"):
            st.session_state.clear()
            st.rerun()


def main() -> None:
    if not st.session_state.get("user"):
        login_screen()
        return
    pages = {
        "dashboard": st.Page(dashboard_page.render, title="Dashboard", url_path="dashboard", default=True),
        "papers": st.Page(papers_page.render, title="Papers", url_path="papers"),
        "gaps": st.Page(gaps_page.render, title="Gaps & solutions", url_path="gaps"),
        "chat": st.Page(chat_page.render, title="Mentor chat", url_path="chat"),
        "experiments": st.Page(experiments_page.render, title="Experiments", url_path="experiments"),
        "uploads": st.Page(uploads_page.render, title="Uploads", url_path="uploads"),
        "files": st.Page(files_page.render, title="Generated files", url_path="files"),
        "insights": st.Page(insights_page.render, title="Insights", url_path="insights"),
        "activity": st.Page(activity_page.render, title="Agent activity", url_path="activity"),
        "projects": st.Page(projects_page.render, title="My projects", url_path="projects"),
        "settings": st.Page(settings_page.render, title="Settings & help", url_path="settings"),
    }
    st.session_state["pages"] = pages
    nav = st.navigation({
        "Workspace": [pages["dashboard"], pages["papers"], pages["gaps"], pages["experiments"], pages["chat"]],
        "Files": [pages["uploads"], pages["files"]],
        "More": [pages["insights"], pages["activity"], pages["projects"], pages["settings"]],
    })
    sidebar(pages)
    nav.run()


main()
