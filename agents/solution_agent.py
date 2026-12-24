"""Agent 10 - Solution Advisor.
For the gap the user chose:
* green  (evidence-backed)      -> a step-by-step solution plan, each step cited
* amber  (theoretically possible) -> the plan + what must be proven first
* red    (not feasible right now) -> a roadmap for HOW to find a solution
The verdict comes from the feasibility checklist; the advisor may only lower it."""
from __future__ import annotations

from core import db, evidence, llm, vectorstore
from core.config import DISCLAIMER
from agents.feasibility_agent import verdict_for
from agents.gap_agent import all_gaps

NAME = "Solution advisor"

SYSTEM = (
    "You are the Solution Advisor of ShodhMitra. You help a researcher approach a research gap. "
    "Use only the excerpts given; every step must cite an excerpt with an exact quote. If something "
    "is your own idea not found in the excerpts, put it in 'unproven_ideas'. Never claim results."
)

PROMPT_PLAN = """Research gap: {title}
Description: {description}
Feasibility verdict: {label} (score {score}/100, {nature})
Datasets found: {datasets}

Excerpts from the papers:
{context}

Return JSON:
{{"summary": "2 sentences: the proposed solution approach",
  "steps": [{{"step": "what to do", "why": "reason", "paper_id": 0, "quote": "exact words from an excerpt"}}],
  "suggested_method": "...", "suggested_dataset": "...", "evaluation": "how to measure success",
  "must_prove_first": ["assumptions that are not yet proven"],
  "unproven_ideas": ["your own ideas, clearly not from the papers"],
  "risks": ["..."]}}
Give 4 to 7 steps.
"""

PROMPT_ROADMAP = """Research gap: {title}
Description: {description}
Feasibility verdict: Not feasible right now (score {score}/100). Reasons: {reasons}
Datasets found: {datasets}

Excerpts from the papers:
{context}

The gap cannot be solved directly now. Return JSON with a roadmap for how a researcher could find a solution:
{{"summary": "2 sentences: why it is not feasible now",
  "blockers": [{{"blocker": "...", "paper_id": 0, "quote": "exact words from an excerpt"}}],
  "roadmap": ["ordered steps: what to read, what data to collect, what small experiment to try first"],
  "search_terms": ["queries to keep searching with"],
  "communities": ["kinds of research groups, conferences or journals that work on this (no invented names of people)"],
  "unproven_ideas": ["your own ideas, clearly not from the papers"]}}
"""


def run(project_id: int, gap_id: int) -> dict:
    gap = next((g for g in all_gaps(project_id) if g["id"] == gap_id), None)
    if not gap:
        raise ValueError("Gap not found")
    db.execute("UPDATE projects SET chosen_gap_id=?, updated_at=? WHERE id=?", (gap_id, db.now(), project_id))
    feas = gap["feasibility"] or {"score": 0, "nature": "theoretical", **verdict_for(0, "theoretical")}
    papers = {p["id"]: p for p in db.papers(project_id)}
    chunks = vectorstore.search(project_id, gap["title"] + " " + gap["description"] + " method dataset approach", k=10)
    context = evidence.format_chunks(chunks, papers)
    datasets = ", ".join(f"{d['name']} ({d['source']})" for d in feas.get("datasets", [])) or "none found"
    common = dict(title=gap["title"], description=gap["description"], score=feas.get("score", 0),
                  datasets=datasets, context=context)
    if feas.get("verdict") == "not_feasible":
        data = llm.complete_json(SYSTEM, PROMPT_ROADMAP.format(reasons="; ".join(feas.get("reasons", [])), **common), default={})
        data["blockers"] = evidence.verify_items(data.get("blockers", []))
        data["kind"] = "roadmap"
    else:
        data = llm.complete_json(SYSTEM, PROMPT_PLAN.format(label=feas.get("label"), nature=feas.get("nature"), **common), default={})
        steps = data.get("steps", [])
        verified = evidence.verify_items(steps)
        # steps whose quote could not be verified are kept but moved to unproven ideas
        ok_steps = {s["step"] for s in verified}
        unproven = data.get("unproven_ideas", []) + [s.get("step", "") for s in steps if isinstance(s, dict) and s.get("step") not in ok_steps]
        data["steps"] = verified
        data["unproven_ideas"] = [u for u in unproven if u]
        data["kind"] = "plan"
        if len(verified) < 2 and feas.get("verdict") == "evidence":
            feas = {**feas, **verdict_for(min(feas.get("score", 0), 65), feas.get("nature", "practical"))}
    data["verdict"] = {k: feas.get(k) for k in ("verdict", "label", "confidence", "score", "parts", "nature")}
    data["disclaimer"] = DISCLAIMER
    # keep what the gap agent found (direction, prior attempts, novelty, justification)
    for k in ("direction", "prior_attempts", "novelty", "justification"):
        if gap["solution"].get(k):
            data[k] = gap["solution"][k]
    db.execute("UPDATE gaps SET solution_json=? WHERE id=?", (db.dumps(data), gap_id))
    db.set_stage(project_id, "solution")
    db.log_activity(project_id, NAME, f"Advised on gap '{gap['title'][:60]}': {data['verdict']['label']}.")
    return data
