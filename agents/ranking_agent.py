"""Agent 3 - Paper Ranking.
Scores every paper on relevance (local embeddings), citations, recency and venue.
Selection of papers happens in the screening agent.
Uses no LLM tokens."""
from __future__ import annotations

import math
from datetime import date

from core import db, vectorstore

NAME = "Ranking agent"

WEIGHTS = {"relevance": 0.55, "citations": 0.20, "recency": 0.15, "venue": 0.10}


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def run(project_id: int) -> dict:
    p = db.get_project(project_id)
    rows = db.papers(project_id)
    if not rows:
        return {"ranked": 0}
    query = p["topic"] + ". " + " ".join(p["plan"].get("research_questions", []))
    vecs = vectorstore.embed([query] + [(r["title"] + ". " + (r["abstract"] or ""))[:2000] for r in rows])
    qv, pvs = vecs[0], vecs[1:]
    max_cit = max((r["citations"] or 0) for r in rows) or 1
    this_year = date.today().year

    for r, v in zip(rows, pvs):
        rel = max(0.0, _cos(qv, v))
        cit = math.log1p(r["citations"] or 0) / math.log1p(max_cit)
        age = this_year - (r["year"] or this_year - 15)
        rec = max(0.0, 1 - age / 15)
        venue = 1.0 if r["venue"] and r["venue"] != "arXiv" else (0.5 if r["venue"] else 0.0)
        parts = {"relevance": rel, "citations": cit, "recency": rec, "venue": venue}
        score = 100 * sum(WEIGHTS[k] * v for k, v in parts.items())
        db.execute("UPDATE papers SET score=?, score_parts=? WHERE id=?",
                   (round(score, 1), db.dumps({k: round(v, 3) for k, v in parts.items()}), r["id"]))

    db.set_stage(project_id, "ranked")
    db.log_activity(project_id, NAME, f"Scored {len(rows)} papers on relevance, citations, recency and venue.")
    return {"ranked": len(rows)}
