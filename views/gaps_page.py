"""Gaps & solutions: verdict cards, proofs, feasibility checklist, solution advisor,
gap summary export and the optional full report."""
from __future__ import annotations

import streamlit as st

from agents import gap_summary_agent, report_agent, solution_agent
from agents.gap_agent import all_gaps
from core import config, db, llm
from views import state, ui


def feasibility_block(f: dict) -> None:
    if not f:
        st.caption("Feasibility not scored yet.")
        return
    ui.verdict_banner(f)
    parts = f.get("parts", {})
    names = {"data_available": ("Data available", 30), "method_proven": ("Method proven elsewhere", 30),
             "compute": ("Practical compute", 20), "no_conflict": ("No conflicting evidence", 20)}
    cols = st.columns(4)
    for col, (k, (label, mx)) in zip(cols, names.items()):
        col.markdown(f"<span class='sm-muted'>{label}</span><br><b>{parts.get(k, 0)}/{mx}</b>"
                     + ui.score_bar(100 * parts.get(k, 0) / mx), unsafe_allow_html=True)
    st.caption(f"Nature: **{f.get('nature', 'n/a')}**. " + " ".join(f.get("reasons", [])[:3]))
    if f.get("datasets"):
        st.markdown("**Datasets found:** " + " · ".join(ui.link(d["url"], d["name"]) for d in f["datasets"][:6]),
                    unsafe_allow_html=True)


def solution_block(sol: dict) -> None:
    v = sol.get("verdict")
    if not v:
        return
    st.markdown("### Solution advice")
    ui.verdict_banner(v)
    ui.disclaimer(sol.get("disclaimer", config.DISCLAIMER))
    if sol.get("summary"):
        st.markdown(sol["summary"])
    if sol.get("kind") == "plan":
        st.markdown("**Step-by-step plan** (each step backed by a paper)")
        for i, s in enumerate(sol.get("steps", []), start=1):
            st.markdown(f"**{i}. {s.get('step')}** — {s.get('why', '')}")
            ui.quote(s["quote"], f"{s['paper_title']} · {'page ' + str(s['page']) if s.get('page') else 'abstract'} · {s.get('link', '')}")
        c1, c2 = st.columns(2)
        c1.markdown(f"**Method:** {sol.get('suggested_method', '-')}\n\n**Dataset:** {sol.get('suggested_dataset', '-')}")
        c2.markdown(f"**How to evaluate:** {sol.get('evaluation', '-')}")
        if sol.get("must_prove_first"):
            st.markdown("**Must be proven first:**\n" + "\n".join(f"- {x}" for x in sol["must_prove_first"]))
        if sol.get("risks"):
            st.markdown("**Risks:**\n" + "\n".join(f"- {x}" for x in sol["risks"]))
    else:
        st.markdown("**Why it is blocked** (from the papers)")
        for b in sol.get("blockers", []):
            st.markdown(f"- {b.get('blocker')}")
            ui.quote(b["quote"], f"{b['paper_title']} · {'page ' + str(b['page']) if b.get('page') else 'abstract'}")
        st.markdown("**Roadmap to find a solution**\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(sol.get("roadmap", []), 1)))
        if sol.get("search_terms"):
            st.markdown("**Keep searching with:** " + ", ".join(f"`{t}`" for t in sol["search_terms"]))
        if sol.get("communities"):
            st.markdown("**Who works on this:** " + "; ".join(sol["communities"]))
    if sol.get("unproven_ideas"):
        st.markdown("**Ideas, not yet proven** (AI suggestions without paper support)")
        for x in sol["unproven_ideas"]:
            st.markdown(f"- _{x}_")


def render() -> None:
    p = state.require_project()
    if not p:
        return
    pid = p["id"]
    ui.hero("Gaps & solutions", "Every gap is backed by verified quotes. Pick one to get solution advice.")
    gaps = all_gaps(pid)
    if not gaps:
        st.info("No gaps yet. Run the analysis from the Dashboard.")
        return
    for g in gaps:
        f, val = g["feasibility"], g["validation"]
        chosen = p.get("chosen_gap_id") == g["id"]
        colour = ui.VERDICT.get(f.get("verdict"), ("#7C3AED", ""))[0]
        title = ("RECOMMENDED · " if g["recommended"] else "") + ("CHOSEN · " if chosen else "") + g["title"]
        with st.container(border=True):
            ui.card(title, f"<div>{g['description']}</div><div style='margin-top:6px'>"
                    + ui.badge(g["gap_type"], "#0EA5E9")
                    + ui.badge(f"{val.get('strength', 'n/a')} · {val.get('papers', 0)} papers", "#22C55E" if val.get("strength") == "supported" else "#F59E0B")
                    + "</div>", colour)
            if g["solution"].get("direction"):
                st.markdown(f"**Direction:** {g['solution']['direction']}")
            if g["solution"].get("justification"):
                st.caption("Why this is a real gap: " + g["solution"]["justification"])
            priors = g["solution"].get("prior_attempts") or []
            if priors:
                with st.expander(f"What existing methods already do ({len(priors)})"):
                    titles = {x["id"]: x["title"] for x in db.papers(pid)}
                    for x in priors:
                        st.markdown(f"**{titles.get(x['paper_id'], 'paper')[:90]}**: {x.get('what_they_did', '')} "
                                    f"*Still unsolved:* {x['what_remains']}")
            if g["solution"].get("novelty"):
                st.markdown(f"**Novelty:** {g['solution']['novelty']}")
            feasibility_block(f)
            with st.expander(f"Proof from the papers ({len(g['evidence'])} quotes)"):
                for e in g["evidence"]:
                    ui.quote(e["quote"], f"{e['paper_title']} · {'page ' + str(e['page']) if e.get('page') else 'abstract'} · "
                             + ui.link(e.get("link", ""), "link"))
            c1, c2, c3 = st.columns(3)
            label = "Re-run solution advice" if g["solution"].get("verdict") else "Choose this gap & get solution"
            if c1.button(label, key=f"sol{g['id']}", type="primary", width="stretch"):
                with st.spinner("The solution advisor is reading the evidence…"):
                    try:
                        solution_agent.run(pid, g["id"])
                        st.rerun()
                    except llm.LLMUnavailable as exc:
                        st.error(str(exc))
            fmt = c2.selectbox("Format", ["PDF", "DOCX"], key=f"fmt{g['id']}", label_visibility="collapsed")
            if c3.button("Export gap summary", key=f"sum{g['id']}", width="stretch"):
                path = gap_summary_agent.run(pid, g["id"], fmt.lower())
                with open(path, "rb") as fh:
                    st.download_button("Download gap summary", fh.read(), file_name=path.split("/")[-1].split("\\")[-1],
                                       key=f"dls{g['id']}")
            if g["solution"].get("verdict"):
                solution_block(g["solution"])
    st.divider()
    st.markdown("### Systematic review paper (IEEE conference format)")
    st.caption("This writes a literature review with a proposed evaluation protocol. For an experimental paper with "
               "measured results, run the study on the Experiments page and write the paper there.")
    if "experiments" in st.session_state.get("pages", {}) and st.button("Go to Experiments"):
        st.switch_page(st.session_state["pages"]["experiments"])
    with st.form("ieee_report"):
        title = st.text_input("Paper title (leave empty to let ShodhMitra suggest one)")
        authors_txt = st.text_area(
            "Authors, one per line: Name | Department | Organization | City, Country | Email",
            placeholder="Asha Rao | Dept. of CSE | ABC University | Dehradun, India | asha@example.com", height=110)
        c1, c2 = st.columns(2)
        pages = c1.number_input("How many pages do you need?", min_value=2, max_value=15, value=6, step=1)
        fmt = c2.radio("Format", ["PDF", "DOCX"], horizontal=True)
        go = st.form_submit_button("Generate report", type="primary", width="stretch")
    if go:
        with st.spinner(f"Writing a {pages}-page IEEE paper…"):
            try:
                path = report_agent.run(pid, fmt.lower(), int(pages), title.strip(), report_agent.parse_authors(authors_txt))
            except llm.LLMUnavailable as exc:
                st.error(str(exc))
                return
        label = db.query_one("SELECT label FROM files WHERE project_id=? AND kind='report' ORDER BY id DESC", (pid,))["label"]
        st.success(f"Done: {label}. If it is shorter than requested, there was not enough verified material; add more papers.")
        if fmt == "DOCX":
            st.caption("Page count is measured on the PDF layout; Word may paginate slightly differently.")
        with open(path, "rb") as fh:
            st.download_button("Download report", fh.read(), file_name=path.replace("\\", "/").split("/")[-1])
