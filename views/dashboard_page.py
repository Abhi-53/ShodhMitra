"""Dashboard: new research form, next-step action centre, KPIs and live overview blocks."""
from __future__ import annotations

from datetime import date

import streamlit as st

from agents import mentor_agent, planning_agent
from agents.gap_agent import all_gaps
from core import db, llm
from views import state, ui


def new_project_form() -> None:
    ui.hero("Start new research ", "Tell ShodhMitra your topic. Its agents search, read, compare and find gaps you can actually work on.")
    with st.form("new_project"):
        topic = st.text_input("Research topic *", placeholder="e.g. Fake news detection in low-resource languages")
        objectives = st.text_area("Objectives (optional)", placeholder="What do you want to find out?", height=80)
        c1, c2, c3 = st.columns(3)
        domain = c1.selectbox("Domain", ["Computer science / AI", "Medicine & health", "Engineering", "Agriculture",
                                         "Social sciences", "Physics & chemistry", "Other"])
        this_year = date.today().year
        years = c2.slider("Publication years", 2000, this_year, (this_year - 6, this_year))
        deep = c3.select_slider("Papers to read in depth", options=[5, 10, 15, 20, 30, 50, 75, 100], value=20,
                                help="More papers = better coverage but more AI usage and time. "
                                     "50-100 papers suits a full systematic review; expect the run to take "
                                     "much longer on the free AI tier.")
        st.caption("Above 30 papers the run can take 20-60 minutes on the free AI tier because of rate limits.")
        go = st.form_submit_button("Plan my research", type="primary", width="stretch")
    if go:
        if len(topic.strip()) < 4:
            st.error("Please enter a research topic.")
            return
        pid = db.execute(
            """INSERT INTO projects (user_id, topic, objectives, domain, year_from, year_to, deep_papers, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (st.session_state["user"]["id"], topic.strip(), objectives.strip(), domain, years[0], years[1], deep, db.now(), db.now()),
        )
        st.session_state["project_id"] = pid
        if state.run_agents(pid, "planning", "planning", "Running the planning agent…"):
            st.rerun()


def plan_review(p: dict) -> None:
    plan = p["plan"]
    st.subheader("Step 1 · Review your research plan")
    st.caption("Edit anything, then run the search. You can also ask the planner to redo it with feedback.")
    with st.form("plan_edit"):
        qs = st.text_area("Research questions (one per line)", "\n".join(plan.get("research_questions", [])), height=120)
        queries = st.text_area("Search queries (one per line, max 3)", "\n".join(plan.get("queries", [])), height=90)
        i1, i2 = st.columns(2)
        inc = i1.text_area("Inclusion criteria (one per line)", "\n".join(plan.get("inclusion_criteria", [])), height=130,
                           help="Used by the screening agent. Be precise about the task and data type.")
        exc = i2.text_area("Exclusion criteria (one per line)", "\n".join(plan.get("exclusion_criteria", [])), height=130,
                           help="e.g. 'Papers on a different task such as video deepfakes or medical imaging'.")
        c1, c2 = st.columns(2)
        approve = c1.form_submit_button("Approve & search papers", type="primary", width="stretch")
        save = c2.form_submit_button("Save edits only", width="stretch")
    if approve or save:
        plan["research_questions"] = [q.strip() for q in qs.splitlines() if q.strip()]
        plan["queries"] = [q.strip() for q in queries.splitlines() if q.strip()][:3] or [p["topic"]]
        plan["inclusion_criteria"] = [q.strip() for q in inc.splitlines() if q.strip()]
        plan["exclusion_criteria"] = [q.strip() for q in exc.splitlines() if q.strip()]
        planning_agent.save_edits(p["id"], plan)
        if approve and state.run_agents(p["id"], "search", "screening", "Running search, ranking and screening agents…"):
            st.rerun()
    with st.expander("Not happy? Redo the plan with feedback"):
        fb = st.text_input("What should change?", key="plan_fb")
        if st.button("Redo plan") and fb:
            with st.spinner("Re-planning…"):
                try:
                    planning_agent.run(p["id"], feedback=fb)
                except llm.LLMUnavailable as exc:
                    st.error(str(exc))
            st.rerun()


def action_centre(p: dict) -> None:
    stage = p["stage"]
    pid = p["id"]
    if stage == "planned":
        plan_review(p)
    elif stage in ("searched", "ranked", "screened") and not db.papers(pid):
        last = db.query_one("SELECT message FROM activity WHERE project_id=? AND agent='Search agent' ORDER BY id DESC", (pid,))
        st.error("No papers were found. " + (last["message"] if last else "") +
                 " Check your internet connection, or try broader search queries.")
        c1, c2 = st.columns(2)
        if c1.button("Retry search", type="primary", width="stretch"):
            if state.run_agents(pid, "search", "screening", "Running search, ranking and screening agents…"):
                st.rerun()
        if c2.button("Edit the plan", width="stretch"):
            db.set_stage(pid, "planned")
            st.rerun()
    elif stage in ("searched", "ranked"):
        st.warning("Screening has not run for this project yet.")
        if st.button("Screen papers", type="primary"):
            if state.run_agents(pid, "screening", "screening", "Running the screening agent…"):
                st.rerun()
    elif stage == "screened":
        need = db.papers(pid, "needs_upload=1")
        sel = db.papers(pid, "selected=1")
        st.subheader("Step 2 · Check your papers")
        pr = db.prisma(pid)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Records found", pr.get("unique_records", len(db.papers(pid))))
        c2.metric("Excluded in screening", pr.get("excluded_total", 0))
        c3.metric("Selected for deep reading", len(sel))
        c4.metric("Paywalled, need your PDF", len(need))
        if pr.get("excluded_by_reason"):
            st.caption("Exclusions: " + ", ".join(f"{k} {v}" for k, v in sorted(pr["excluded_by_reason"].items()))
                       + " (E1 off-topic, E2 outside years, E3 no abstract, E4 below screening pool, "
                         "E5 failed the written criteria). See the Excluded tab on the Papers page.")
        if need:
            st.info("Some of the best papers are behind a paywall. ShodhMitra never pays for or bypasses access. "
                    "If you can get them (library, author's page, a friend), upload them on the Papers page. "
                    "Otherwise they are read by abstract only.")
        last = db.query_one("SELECT message FROM activity WHERE project_id=? AND agent='Search agent' ORDER BY id DESC", (pid,))
        if last:
            st.caption("" + last["message"])
        st.caption("Do you have other papers you want ShodhMitra to read? Add them on the Uploads page anytime.")
        b1, b2 = st.columns(2)
        if b1.button("Read, analyse & find gaps", type="primary", width="stretch"):
            if state.run_agents(pid, "reader", "validation", "Running reader, analysis, comparison, gap, feasibility and validation agents…"):
                st.rerun()
        if b2.button("Review papers first", width="stretch"):
            st.switch_page(st.session_state["pages"]["papers"])
    elif stage in ("read", "analysed", "compared", "gaps", "feasibility"):
        nxt = {"read": "analysis", "analysed": "comparison", "compared": "gaps", "gaps": "feasibility", "feasibility": "validation"}[stage]
        st.warning("The last run stopped part-way (usually an AI limit). Your finished steps are saved.")
        if st.button(f"Continue from {nxt}", type="primary"):
            if state.run_agents(pid, nxt, "validation", "Continuing the pipeline…"):
                st.rerun()
    elif stage == "validated":
        st.subheader("Step 3 · Choose the gap you want to pursue")
        st.caption("Each gap has proof from the papers and a feasibility verdict. The recommended one is marked.")
        if st.button("Open gaps & solutions", type="primary"):
            st.switch_page(st.session_state["pages"]["gaps"])
    elif stage == "solution":
        can_run = True
        st.subheader("Step 4 · Solve the gap with a real experiment")
        st.caption("Get the solution methodology with equations, a dataset from the top-ranked paper and a ready Google Colab "
                   "notebook (free GPU); upload its results and the app writes the experimental paper.")
        c1, c2, c3 = st.columns(3)
        if can_run and c1.button("Open experiments", type="primary", width="stretch"):
            st.switch_page(st.session_state["pages"]["experiments"])
        if c2.button("Open mentor chat", type="primary" if not can_run else "secondary", width="stretch"):
            st.switch_page(st.session_state["pages"]["chat"])
        if c3.button("Download files", width="stretch"):
            st.switch_page(st.session_state["pages"]["files"])


def overview(p: dict) -> None:
    pid = p["id"]
    papers = db.papers(pid)
    full = [x for x in papers if x["read_status"] == "full"]
    gaps = all_gaps(pid)
    files = db.query("SELECT * FROM files WHERE project_id=? ORDER BY id DESC", (pid,))
    k = st.columns(4)
    ui.kpi(k[0], len(papers), "Papers found", "#3B82F6", "#6366F1")
    ui.kpi(k[1], len(full), "Read in full", "#10B981", "#06B6D4")
    ui.kpi(k[2], len(gaps), "Verified gaps", "#F59E0B", "#EF4444")
    ui.kpi(k[3], len(files), "Files generated", "#EC4899", "#8B5CF6")
    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Top papers")
            if not papers:
                st.caption("Papers appear here after the search.")
            for x in papers[:5]:
                tags = ui.badge("Open access", "#10B981") if x["is_open_access"] or x["pdf_path"] else ui.badge("Paywalled", "#EF4444")
                tags += ui.badge(f"{x['score']:.0f}/100", "#6366F1") + ui.badge(x["source"].split(",")[0], "#0EA5E9")
                st.markdown(f"**{x['title']}** ({x['year'] or 'n.d.'})<br>{tags}", unsafe_allow_html=True)
            if papers and st.button("See all papers →", key="dash_papers"):
                st.switch_page(st.session_state["pages"]["papers"])
        with st.container(border=True):
            st.markdown("#### Recent chats")
            chats = mentor_agent.chats(pid)[:4]
            if not chats:
                st.caption("Your mentor chats will be listed here by title.")
            for c in chats:
                if st.button(f"{c['title']}", key=f"dchat{c['id']}", width="stretch"):
                    st.session_state["chat_id"] = c["id"]
                    st.switch_page(st.session_state["pages"]["chat"])
    with right:
        with st.container(border=True):
            st.markdown("#### Gaps & verdicts")
            if not gaps:
                st.caption("Gaps appear after analysis.")
            for g in gaps[:5]:
                f = g["feasibility"]
                colour, dot = ui.VERDICT.get(f.get("verdict"), ("#6366F1", ""))
                star = " " if g["recommended"] else ""
                st.markdown(f"{dot} **{g['title']}**{star}<br>{ui.badge(f.get('label', 'pending'), colour)}"
                            f"{ui.badge(str(f.get('score', '-')) + '/100', '#6366F1')}", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("#### Generated files")
            if not files:
                st.caption("Gap summaries and reports appear here.")
            for f in files[:4]:
                st.markdown(f"{f['label']}")
        with st.container(border=True):
            st.markdown("#### Latest agent activity")
            for a in db.query("SELECT * FROM activity WHERE project_id=? ORDER BY id DESC LIMIT 4", (pid,)):
                st.markdown(f"<span class='sm-muted'>{a['created_at'][11:16]}</span> **{a['agent']}**: {a['message']}",
                            unsafe_allow_html=True)


def render() -> None:
    p = state.project()
    if not p:
        new_project_form()
        return
    ui.hero(p["topic"], f"{p['domain']} · {p['year_from']}–{p['year_to']} · {p['deep_papers']} papers in depth")
    ui.pipeline(p["stage"])
    with st.container(border=True):
        action_centre(p)
    st.write("")
    overview(db.get_project(p["id"]))
