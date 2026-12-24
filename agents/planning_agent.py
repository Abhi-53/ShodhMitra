"""Agent 1 - Research Planning.
Turns the user's topic into research questions, keywords and search queries."""
from __future__ import annotations

from core import db, llm

NAME = "Planning agent"

SYSTEM = (
    "You are the Research Planning Agent of ShodhMitra, an academic research assistant. "
    "You help a researcher scope a literature search. Be specific and practical."
)

PROMPT = """Research topic: {topic}
Objectives (may be empty): {objectives}
Domain: {domain}
Year range: {year_from} to {year_to}
User feedback on a previous plan (may be empty): {feedback}

Produce a JSON object with:
- "research_questions": 3 to 5 focused questions
- "keywords": 6 to 10 key terms
- "queries": 3 short search queries (4-8 words each) for academic search engines
- "scope_note": one sentence describing what is in and out of scope
- "inclusion_criteria": 3 to 5 precise criteria a paper must meet to be included in a systematic review on this topic
- "exclusion_criteria": 3 to 5 precise criteria for excluding papers (e.g. different task, different modality, unrelated application domain)
"""


def run(project_id: int, feedback: str = "") -> dict:
    p = db.get_project(project_id)
    prompt = PROMPT.format(
        topic=p["topic"], objectives=p["objectives"] or "", domain=p["domain"] or "any",
        year_from=p["year_from"] or "any", year_to=p["year_to"] or "any", feedback=feedback,
    )
    plan = llm.complete_json(SYSTEM, prompt, default={})
    queries = [q for q in plan.get("queries", []) if isinstance(q, str) and q.strip()][:3]
    if not queries:
        queries = [p["topic"]]
    plan["queries"] = queries
    plan.setdefault("research_questions", [])
    plan.setdefault("keywords", [])
    plan.setdefault("scope_note", "")
    plan["inclusion_criteria"] = [c for c in plan.get("inclusion_criteria", []) if isinstance(c, str)][:6] or [
        f"Studies that directly address {p['topic']}", "Peer-reviewed articles or preprints with an abstract",
        f"Published between {p['year_from'] or 'any year'} and {p['year_to'] or 'now'}"]
    plan["exclusion_criteria"] = [c for c in plan.get("exclusion_criteria", []) if isinstance(c, str)][:6] or [
        "Studies on a different task or application domain", "Editorials, tutorials and non-research items"]
    db.execute("UPDATE projects SET plan_json=?, updated_at=? WHERE id=?", (db.dumps(plan), db.now(), project_id))
    db.set_stage(project_id, "planned")
    db.log_activity(project_id, NAME, f"Planned {len(plan['research_questions'])} questions and {len(queries)} search queries.")
    return plan


def save_edits(project_id: int, plan: dict) -> None:
    db.execute("UPDATE projects SET plan_json=?, updated_at=? WHERE id=?", (db.dumps(plan), db.now(), project_id))
