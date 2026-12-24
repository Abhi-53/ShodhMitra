"""Papers: ranked lists in tabs, paper cards with quote-verified analysis, uploads for
paywalled papers, and the cross-paper comparison matrix."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from agents import comparison_agent, reader_agent, screening_agent
from agents.analysis_agent import FIELDS
from core import db
from views import state, ui


def paper_card(p: dict, pid: int, analyses: dict, key: str) -> None:
    open_ = p["is_open_access"] or p["pdf_path"]
    tags = ui.badge("Open access", "#10B981") if open_ else ui.badge("Paywalled", "#EF4444")
    if p["uploaded"]:
        tags += ui.badge("Your upload", "#8B5CF6")
    read = {"full": ("Read in full", "#06B6D4"), "abstract": ("Abstract only", "#F59E0B"),
            "failed": ("Could not read", "#64748B")}.get(p["read_status"])
    if read:
        tags += ui.badge(*read)
    if p.get("screen_status") == "excluded":
        tags += ui.badge("Excluded", "#64748B")
    elif p.get("screen_status") == "included":
        tags += ui.badge("Included", "#16A34A")
    tags += ui.badge(p["source"], "#0EA5E9")
    label = f"{p['score']:.0f} · {p['title'][:110]} ({p['year'] or 'n.d.'})"
    with st.expander(label):
        st.markdown(tags, unsafe_allow_html=True)
        st.markdown(f"<span class='sm-muted'>{p['authors'] or 'Unknown authors'} · {p['venue'] or ''} · "
                    f"{p['citations']} citations</span> {ui.link(p['url'], 'Paper link')}", unsafe_allow_html=True)
        parts = db.loads(p["score_parts"], {})
        if parts:
            st.markdown("Ranking score " + ui.score_bar(p["score"]) +
                        "<span class='sm-muted'>" + " · ".join(f"{k} {v * 100:.0f}" for k, v in parts.items()) + "</span>",
                        unsafe_allow_html=True)
        if p.get("screen_reason"):
            st.caption("Screening decision: " + p["screen_reason"])
        sel = st.checkbox("Read this paper in depth", value=bool(p["selected"]), key=f"sel{key}{p['id']}")
        if sel != bool(p["selected"]):
            db.execute("UPDATE papers SET selected=? WHERE id=?", (int(sel), p["id"]))
            if sel and p.get("screen_status") != "included":
                screening_agent.set_included(p["id"], True, "Included manually by the user (overrides screening).")
            st.rerun()
        card = analyses.get(p["id"])
        if card:
            st.markdown("**Analysis card** (quotes checked against the paper)")
            for f in FIELDS:
                item = card.get(f, {})
                if not item or item.get("summary") in (None, "", "not stated"):
                    continue
                ok = "(verified)" if item.get("verified") else "(unverified)"
                st.markdown(f"**{f.replace('_', ' ').title()}** {ok}: {item['summary']}")
                if item.get("quote"):
                    ui.quote(item["quote"], f"page {item['page']}" if item.get("page") else "abstract")
        elif p["abstract"]:
            st.markdown("**Abstract**")
            st.write(p["abstract"][:1500])
        if p["pdf_path"]:
            try:
                with open(p["pdf_path"], "rb") as fh:
                    st.download_button("Open PDF", fh.read(), file_name=f"paper_{p['id']}.pdf",
                                       mime="application/pdf", key=f"dl{key}{p['id']}")
            except OSError:
                pass
        elif not p["is_open_access"]:
            st.info("This paper is paywalled. If you can get the PDF legally (library, author page), upload it here.")
            up = st.file_uploader("Upload PDF for this paper", type=["pdf"], key=f"up{key}{p['id']}")
            if up is not None and st.button("Save upload", key=f"save{key}{p['id']}"):
                try:
                    reader_agent.save_upload(pid, up.name, up.getvalue(), paper_id=p["id"])
                    with st.spinner("Reading the PDF…"):
                        reader_agent.read_paper(pid, db.query_one("SELECT * FROM papers WHERE id=?", (p["id"],)))
                    st.success("Uploaded and read. Re-run the analysis from the Dashboard to include it.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def render() -> None:
    p = state.require_project()
    if not p:
        return
    pid = p["id"]
    ui.hero("Papers", "Ranked by relevance, citations, recency and venue. Click any paper to read its card.")
    all_p = db.papers(pid)
    if not all_p:
        st.info("No papers yet. Approve your plan on the Dashboard to start the search.")
        return
    analyses = {r["paper_id"]: db.loads(r["data_json"], {}) for r in db.query("SELECT * FROM analyses WHERE project_id=?", (pid,))}
    q = st.text_input("Filter by words in the title", key="paper_filter")
    if q:
        all_p = [x for x in all_p if q.lower() in x["title"].lower()]
    tabs = st.tabs([
        f"Selected ({sum(x['selected'] for x in all_p)})",
        f"Open access ({sum(1 for x in all_p if x['is_open_access'] or x['pdf_path'])})",
        f"Needs upload ({sum(x['needs_upload'] for x in all_p)})",
        f"All ({len(all_p)})",
        f"Excluded ({sum(1 for x in all_p if x.get('screen_status') == 'excluded')})",
        "Comparison matrix",
    ])
    groups = [
        [x for x in all_p if x["selected"]],
        [x for x in all_p if x["is_open_access"] or x["pdf_path"]],
        [x for x in all_p if x["needs_upload"]],
        all_p,
        [x for x in all_p if x.get("screen_status") == "excluded"],
    ]
    for i, (tab, items) in enumerate(zip(tabs[:5], groups)):
        with tab:
            if not items:
                st.caption("Nothing here.")
            if i == 4 and items:
                st.caption("Papers removed by the screening agent, with the reason. Tick 'Read this paper in depth' to override.")
            for x in items[:100]:
                paper_card(x, pid, analyses, key=f"t{i}")
    with tabs[5]:
        cmp = comparison_agent.get(pid)
        if not cmp.get("rows"):
            st.caption("The comparison appears after the analysis step.")
        else:
            df = pd.DataFrame(cmp["rows"]).drop(columns=["paper_id"])
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("Download CSV", df.to_csv(index=False).encode(), "comparison.csv", "text/csv")
            pat = cmp.get("patterns", {})
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Agreements**")
                for a in pat.get("agreements", []) or []:
                    st.markdown(f"- {a}")
            with c2:
                st.markdown("**Conflicts**")
                for a in pat.get("conflicts", []) or ["None found"]:
                    st.markdown(f"- {a}")
            if pat.get("trend"):
                st.info(pat["trend"])
            tax = pat.get("taxonomy") or []
            if tax:
                st.markdown("**Taxonomy of approaches**")
                titles = {x["id"]: x["title"] for x in db.papers(pid)}
                for t in tax:
                    names = ", ".join(titles.get(i, f"paper {i}")[:60] for i in t.get("paper_ids", []))
                    st.markdown(f"- **{t.get('category', '')}**: {t.get('description', '')} _({names})_")
