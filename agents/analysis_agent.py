"""Agent 5 - Paper Analysis.
Builds a card per paper (problem, method, dataset, results, limitations, future work).
Only the most relevant chunks are sent to the LLM, and every field must come with an
exact quote that is verified against the PDF text; unverified fields are marked."""
from __future__ import annotations

from core import db, evidence, llm, vectorstore
from core.config import CHUNKS_PER_PAPER_FOR_ANALYSIS

NAME = "Analysis agent"
FIELDS = ["problem", "method", "dataset", "results", "limitations", "future_work"]

SYSTEM = (
    "You are the Paper Analysis Agent of ShodhMitra. You extract facts from ONE research paper. "
    "Use only the excerpts given. Each field needs a short summary and an exact quote copied "
    "word-for-word from the excerpts (10-40 words). If a field is not in the excerpts, set "
    "summary and quote to \"not stated\"."
)

PROMPT = """Paper: {title} ({year})
Excerpts (with page numbers):
{context}

Return JSON:
{{"problem": {{"summary": "...", "quote": "..."}},
  "method": {{"summary": "...", "quote": "..."}},
  "dataset": {{"summary": "...", "quote": "..."}},
  "results": {{"summary": "...", "quote": "..."}},
  "limitations": {{"summary": "...", "quote": "..."}},
  "future_work": {{"summary": "...", "quote": "..."}},
  "metrics": "main evaluation metrics mentioned, or not stated"}}
"""

QUERY = "problem statement method approach dataset experiments results accuracy limitations future work"


def analyse_paper(project_id: int, paper: dict) -> dict:
    chunks = vectorstore.search(project_id, QUERY, k=CHUNKS_PER_PAPER_FOR_ANALYSIS, paper_id=paper["id"])
    if not chunks:
        return {}
    chunks.sort(key=lambda c: c["page"])
    context = "\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
    data = llm.complete_json(SYSTEM, PROMPT.format(title=paper["title"], year=paper["year"] or "", context=context),
                             prefer_lite=True, default={})
    card = {"metrics": data.get("metrics", "not stated"), "read": paper["read_status"]}
    for f in FIELDS:
        item = data.get(f) or {}
        if isinstance(item, str):
            item = {"summary": item, "quote": ""}
        summary = str(item.get("summary") or "not stated")
        quote = str(item.get("quote") or "")
        ok = evidence.verify_items([{"quote": quote, "paper_id": paper["id"]}])
        card[f] = {
            "summary": summary,
            "quote": quote if ok else "",
            "page": ok[0]["page"] if ok else None,
            "verified": bool(ok),
        }
    return card


def run(project_id: int, progress=None) -> dict:
    todo = db.papers(project_id, "selected=1 AND read_status IN ('full','abstract')")
    done = 0
    for i, paper in enumerate(todo, start=1):
        if progress:
            progress(f"Analysing {i}/{len(todo)}: {paper['title'][:70]}")
        try:
            card = analyse_paper(project_id, paper)
        except llm.LLMUnavailable as exc:
            db.log_activity(project_id, NAME, f"Stopped early: {exc}")
            break
        if not card:
            continue
        db.execute("DELETE FROM analyses WHERE paper_id=?", (paper["id"],))
        db.execute("INSERT INTO analyses (project_id, paper_id, data_json) VALUES (?,?,?)",
                   (project_id, paper["id"], db.dumps(card)))
        done += 1
    db.update_prisma(project_id, analysed=len(cards(project_id)))
    db.set_stage(project_id, "analysed")
    db.log_activity(project_id, NAME, f"Built analysis cards for {done} papers (every quote checked against the paper text).")
    return {"analysed": done}


def cards(project_id: int) -> list[dict]:
    rows = db.query(
        """SELECT a.paper_id, a.data_json, p.title, p.year, p.authors, p.url, p.venue
           FROM analyses a JOIN papers p ON p.id=a.paper_id
           WHERE a.project_id=? AND p.selected=1 AND COALESCE(p.screen_status,'')!='excluded'
           ORDER BY p.score DESC""",
        (project_id,),
    )
    for r in rows:
        r["card"] = db.loads(r.pop("data_json"), {})
    return rows
