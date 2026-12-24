"""Mentor chat: chat history (auto-titled), grounded answers with citations,
suggested question chips and a reading list helper."""
from __future__ import annotations

import streamlit as st

from agents import mentor_agent, reading_agent
from core import evidence, llm
from views import state, ui


def show_message(m: dict) -> None:
    with st.chat_message("user" if m["role"] == "user" else "assistant"):
        st.markdown(m["content"])
        meta = m.get("meta") or {}
        if m["role"] != "assistant":
            return
        if meta.get("not_covered"):
            st.warning("Your papers do not clearly answer this. Treat the answer with care, or search for more papers.")
        if meta.get("citations"):
            with st.expander(f"Sources ({len(meta['citations'])})"):
                for c in meta["citations"]:
                    ui.quote(c["quote"], f"{c['paper_title']} · {'page ' + str(c['page']) if c.get('page') else 'abstract'} · "
                             + ui.link(c.get("link", ""), "link"))
        for idea in meta.get("unproven_ideas", []):
            st.markdown(f"_Idea, not yet proven:_ {idea}")


def render() -> None:
    p = state.require_project()
    if not p:
        return
    pid = p["id"]
    ui.hero("Research mentor", "Ask anything about your gap. Answers come only from your papers, with paper, page and link.")
    hist, main, side = st.columns([1, 2.4, 1.3])
    with hist:
        st.markdown("#### Chat history")
        if st.button("New chat", type="primary", width="stretch"):
            st.session_state["chat_id"] = mentor_agent.new_chat(pid)
            st.rerun()
        chats = mentor_agent.chats(pid)
        for c in chats:
            active = st.session_state.get("chat_id") == c["id"]
            if st.button(("" if active else "") + c["title"], key=f"chat{c['id']}", width="stretch"):
                st.session_state["chat_id"] = c["id"]
                st.rerun()
    chat_id = st.session_state.get("chat_id")
    if chat_id not in [c["id"] for c in chats]:
        chat_id = chats[0]["id"] if chats else mentor_agent.new_chat(pid)
        st.session_state["chat_id"] = chat_id
    msgs = mentor_agent.messages(chat_id)
    with main:
        title = next((c["title"] for c in mentor_agent.chats(pid) if c["id"] == chat_id), "New chat")
        st.markdown(f"#### {title}")
        box = st.container(height=520, border=True)
        with box:
            if not msgs:
                st.caption("Start with one of these questions, or type your own below.")
            for m in msgs:
                show_message(m)
        chips = mentor_agent.STARTERS if not msgs else (msgs[-1].get("meta", {}).get("follow_up") or mentor_agent.STARTERS[:3])
        picked = st.pills("Suggested questions", chips, key=f"pills{chat_id}{len(msgs)}", label_visibility="collapsed")
        question = st.chat_input("Ask your research mentor…") or picked
        if question:
            with box:
                show_message({"role": "user", "content": question})
                with st.spinner("Reading your papers…"):
                    try:
                        mentor_agent.ask(pid, chat_id, question)
                    except llm.LLMUnavailable as exc:
                        st.error(str(exc))
                        return
            st.rerun()
        if msgs:
            st.download_button("Export this chat (Markdown)", mentor_agent.export_chat(chat_id),
                               file_name=f"chat_{chat_id}.md", key=f"exp{chat_id}")
    with side:
        st.markdown("#### What should I read?")
        q = st.text_input("Topic or question", value=msgs[-2]["content"] if len(msgs) >= 2 else "", key=f"rq{chat_id}")
        if st.button("Find papers", width="stretch") and q:
            st.session_state["reading"] = reading_agent.recommend(pid, q)
        rec = st.session_state.get("reading")
        if rec:
            for i, r in enumerate(rec["in_project"]):
                ui.card(r["title"][:90], f"{ui.badge(str(r['relevance']) + '% match', '#8B5CF6')}{ui.badge('pages ' + r['pages'], '#0EA5E9')}"
                        f"<div class='sm-muted'>{r['why'][:160]}…</div>{ui.link(r['url'], 'Open')}", "#8B5CF6")
                if st.button("Save to reading list", key=f"save{i}{r['title'][:20]}"):
                    reading_agent.save(pid, r["title"], r["url"], r["why"][:200], r["pages"])
                    st.toast("Saved to reading list")
            if rec["external"]:
                st.markdown("**More papers outside your project (OpenAlex):**")
                for r in rec["external"]:
                    st.markdown(f"- {ui.link(r['url'], r['title'][:80])} ({r['year']})", unsafe_allow_html=True)
        saved = reading_agent.saved(pid)
        if saved:
            st.markdown(f"**Reading list ({len(saved)})**")
            for r in saved:
                st.markdown(f"- {ui.link(r['url'], r['title'][:70])} · pages {r['pages']}", unsafe_allow_html=True)
        _ = evidence  # keeps import for type clarity
