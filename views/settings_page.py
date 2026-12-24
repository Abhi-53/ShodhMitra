"""Settings & help: API key status, connection test, usage and how ShodhMitra works."""
from __future__ import annotations

import streamlit as st

from core import config, llm
from sources import ieee
from views import ui


def render() -> None:
    ui.hero("Settings & help", "Keys, usage and how ShodhMitra stays honest.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Gemini key", "set" if config.GOOGLE_API_KEY else "missing")
    c2.metric("Groq key (backup)", "set" if config.GROQ_API_KEY else "— optional")
    c3.metric("IEEE Xplore key", "set" if ieee.enabled() else "— optional")
    st.caption(f"Models: {config.GEMINI_MODEL} → {config.GEMINI_LITE_MODEL} → Groq {config.GROQ_MODEL}. "
               f"Rate limit: {config.LLM_RPM} AI calls per minute. Keys live in the .env file next to app.py.")
    if st.button("Test AI connection", type="primary"):
        try:
            with st.spinner("Asking the model to say hello…"):
                out = llm.complete("Reply with one short friendly sentence.", "Say hello to a researcher.", use_cache=False)
            st.success(f"Working: {out[:200]}")
        except llm.LLMUnavailable as exc:
            st.error(str(exc))
    if st.button("Test paper sources"):
        from sources import arxiv_client, huggingface, openalex, pubmed, semantic_scholar
        checks = {"OpenAlex": lambda: openalex.search("machine learning", limit=1),
                  "Semantic Scholar": lambda: semantic_scholar.search("machine learning", limit=1),
                  "arXiv": lambda: arxiv_client.search("machine learning", limit=1),
                  "PubMed": lambda: pubmed.search("machine learning", limit=1),
                  "Hugging Face datasets": lambda: huggingface.search_datasets("sentiment", limit=1)}
        if ieee.enabled():
            checks["IEEE Xplore"] = lambda: ieee.search("machine learning", limit=1)
        for name, fn in checks.items():
            try:
                with st.spinner(f"Checking {name}\u2026"):
                    n = len(fn())
                st.success(f"{name}: reachable ({n} result)")
            except Exception as exc:
                st.error(f"{name}: not reachable ({str(exc)[:120]})")
    use = llm.usage_today()
    st.markdown("### AI usage today")
    if use["by_provider"]:
        for name, r in use["by_provider"].items():
            st.markdown(f"- **{name}**: {r['calls']} calls, ~{r['tokens']:,} tokens")
    else:
        st.caption("No AI calls yet today.")
    st.markdown("""
### How ShodhMitra works
1. **Planning agent** turns your topic into research questions and queries.
2. **Search agent** queries OpenAlex, Semantic Scholar, arXiv and PubMed (and IEEE Xplore with a key). No AI tokens used.
3. **Ranking agent** scores papers by relevance (local embeddings), citations, recency and venue and flags paywalled ones.
4. **Reader agent** downloads open PDFs, reads your uploads and stores text in ChromaDB with page numbers.
5. **Analysis agent** makes a card per paper; every point needs a quote that is checked word-for-word in the PDF.
6. **Comparison agent** builds the cross-paper matrix.
7. **Gap agent** finds gaps; gaps without verified proof are dropped.
8. **Feasibility agent** searches Hugging Face and OpenAlex for datasets and scores a fixed checklist.
9. **Validation agent** re-checks every quote.
10. **Solution advisor** gives a cited plan, or a roadmap when the gap is not feasible yet, with a clear verdict.
11. **Mentor chat** and **reading list** answer questions only from your papers.

### Honesty rules
- References come only from real paper metadata, never written by the AI.
- Facts without a verifiable quote are marked or removed.
- The AI may say "not stated" or "not covered by your papers" instead of guessing.
- Confidence scores come from a checklist, not a true probability.

### Light and dark theme
Open the menu ⋮ at the top right → **Settings** → **Theme** and pick Light or Dark.
""")
