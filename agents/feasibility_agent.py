"""Agent 8 - Feasibility.
For each gap: searches Hugging Face and OpenAlex for real datasets (no LLM), then asks the
LLM to judge the remaining checklist items. The score is a transparent checklist, not a
probability:
    data available (0-30, from real dataset search)
  + method proven on a similar problem (0-30)
  + practical compute / resources (0-20)
  + no conflicting evidence (0-20)
"""
from __future__ import annotations

import re

from core import db, llm
from agents.gap_agent import all_gaps
from sources import huggingface, openalex

NAME = "Feasibility agent"

SYSTEM = (
    "You are the Feasibility Agent of ShodhMitra. You judge, conservatively, whether a research gap "
    "can realistically be worked on. Use only the gap evidence and dataset search results given. "
    "Do not be optimistic without evidence."
)

PROMPT = """Gaps to judge (with evidence and datasets found by search):
{gaps}

For each gap return JSON: {{"items": [
  {{"gap_id": 0,
    "method_proven": 0-30 (30 = the proposed direction's method already works on a closely related problem in the evidence),
    "compute": 0-20 (20 = feasible on a student laptop or free cloud GPU),
    "no_conflict": 0-20 (20 = evidence does not contradict the direction),
    "nature": "practical" or "theoretical" (theoretical = only an idea, no way to test yet),
    "reasons": ["short reason per score"]}}
]}}
"""

STOP = {"the", "and", "for", "with", "from", "into", "that", "this", "using", "based", "lack", "limited", "missing",
        "gap", "of", "in", "on", "to", "a", "an", "no", "not"}


def _dataset_query(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]+", text.lower()) if w not in STOP]
    return " ".join(words[:4])


def _find_datasets(q: str) -> list[dict]:
    found = []
    for fn in (huggingface.search_datasets, openalex.search_datasets):
        try:
            found += fn(q, limit=4)
        except Exception:
            continue
    return found


def verdict_for(score: int, nature: str) -> dict:
    """Verdict from the checklist score. A gap judged 'theoretical' (no way to test it yet) is capped
    at 59 so it can never be labelled evidence-backed; the capped value is the score that is shown."""
    if nature == "theoretical" and score >= 40:
        score = min(score, 59)
    if score >= 70:
        return {"verdict": "evidence", "label": "Evidence-backed", "confidence": "High", "score": score}
    if score >= 40:
        level = "Medium" if score >= 55 else "Low"
        return {"verdict": "theoretical", "label": "Theoretically possible", "confidence": level, "score": score}
    return {"verdict": "not_feasible", "label": "Not feasible right now", "confidence": "Low", "score": score}


def run(project_id: int) -> dict:
    gaps = all_gaps(project_id)
    if not gaps:
        return {"judged": 0}
    blocks = []
    datasets: dict[int, list[dict]] = {}
    for g in gaps:
        q = _dataset_query(g["title"] + " " + g["solution"].get("direction", ""))
        datasets[g["id"]] = _find_datasets(q) if q else []
        ev = "; ".join(e["quote"][:200] for e in g["evidence"][:3])
        ds = ", ".join(d["name"] for d in datasets[g["id"]][:5]) or "none found"
        blocks.append(f"gap_id={g['id']} | {g['title']} | {g['description']} | direction: {g['solution'].get('direction', '')}\n"
                      f"  evidence: {ev}\n  datasets found: {ds}")
    data = llm.complete_json(SYSTEM, PROMPT.format(gaps="\n".join(blocks)), default={"items": []})
    judged = {int(i.get("gap_id", 0)): i for i in data.get("items", []) if isinstance(i, dict) and str(i.get("gap_id", "")).isdigit()}

    best_id, best_score = None, -1
    for g in gaps:
        j = judged.get(g["id"], {})
        n_ds = len(datasets[g["id"]])
        data_pts = 30 if n_ds >= 3 else (20 if n_ds == 2 else (10 if n_ds == 1 else 0))
        parts = {
            "data_available": data_pts,
            "method_proven": max(0, min(30, int(j.get("method_proven", 0) or 0))),
            "compute": max(0, min(20, int(j.get("compute", 0) or 0))),
            "no_conflict": max(0, min(20, int(j.get("no_conflict", 0) or 0))),
        }
        score = sum(parts.values())
        nature = j.get("nature", "theoretical")
        feas = {"raw_score": score, "parts": parts, "nature": nature, "reasons": j.get("reasons", []),
                "datasets": datasets[g["id"]][:6], **verdict_for(score, nature)}
        db.execute("UPDATE gaps SET feasibility_json=?, recommended=0 WHERE id=?", (db.dumps(feas), g["id"]))
        if feas["score"] > best_score:
            best_id, best_score = g["id"], feas["score"]
    if best_id:
        db.execute("UPDATE gaps SET recommended=1 WHERE id=?", (best_id,))
    db.set_stage(project_id, "feasibility")
    db.log_activity(project_id, NAME, f"Scored feasibility for {len(gaps)} gaps; best score {best_score}/100.")
    return {"judged": len(gaps), "best_gap": best_id}
