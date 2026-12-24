"""Agent 12 - Reading List.
For any question, ranks which papers to read and the pages to look at, using local
embeddings (no LLM). If the project's papers do not cover it, searches OpenAlex live."""
from __future__ import annotations

from core import db, vectorstore
from sources import openalex

NAME = "Reading list agent"


def recommend(project_id: int, question: str, k: int = 5) -> dict:
    chunks = vectorstore.search(project_id, question, k=20)
    by_paper: dict[int, dict] = {}
    for c in chunks:
        e = by_paper.setdefault(c["paper_id"], {"paper_id": c["paper_id"], "best": 0.0, "pages": set(), "snippet": ""})
        if c["similarity"] > e["best"]:
            e["best"], e["snippet"] = c["similarity"], c["text"][:240]
        e["pages"].add(c["page"])
    ranked = sorted(by_paper.values(), key=lambda e: -e["best"])[:k]
    out = []
    for e in ranked:
        p = db.query_one("SELECT title, url, year, read_status FROM papers WHERE id=?", (e["paper_id"],))
        if not p:
            continue
        pages = sorted(e["pages"]) if p["read_status"] == "full" else []
        out.append({"title": p["title"], "url": p["url"], "year": p["year"], "relevance": round(100 * e["best"]),
                    "pages": ", ".join(map(str, pages)) or "abstract", "why": e["snippet"]})
    external = []
    if not out or out[0]["relevance"] < 35:
        try:
            for x in openalex.search(question, limit=5):
                external.append({"title": x["title"], "url": x["url"], "year": x["year"], "open_access": x["is_open_access"]})
        except Exception:
            pass
    return {"in_project": out, "external": external}


def save(project_id: int, title: str, url: str, reason: str, pages: str) -> None:
    if db.query_one("SELECT id FROM reading_list WHERE project_id=? AND title=?", (project_id, title)):
        return
    db.execute("INSERT INTO reading_list (project_id, title, url, reason, pages) VALUES (?,?,?,?,?)",
               (project_id, title, url, reason, pages))


def saved(project_id: int) -> list[dict]:
    return db.query("SELECT * FROM reading_list WHERE project_id=? ORDER BY id", (project_id,))
