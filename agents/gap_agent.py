"""Agent 7 - Gap Detection and Direction.
Finds research gaps from limitations, future work, conflicts and missing combinations.
Every gap must be backed by quotes that are verified in the papers; gaps without any
verified evidence are discarded (anti-hallucination)."""
from __future__ import annotations

from core import db, evidence, llm
from agents.analysis_agent import cards
from agents import comparison_agent

NAME = "Gap agent"

SYSTEM = (
    "You are the Gap Detection Agent of ShodhMitra. A research gap is something the papers show is "
    "missing, unsolved, contradictory or explicitly left as future work. Base every gap on the evidence "
    "given. Quotes must be copied exactly from the evidence text."
)

PROMPT = """Topic: {topic}

What each analysed paper does (paper_id | title | method | dataset):
{methods}

Evidence from the analysed papers (limitations, future work, results), each with its paper_id:
{evidence}

Cross-paper patterns:
{patterns}

Return JSON: {{"gaps": [
  {{"title": "short gap name (max 12 words)",
    "description": "2-3 sentences: what is missing and why it matters",
    "type": "one of: untested method | missing data | conflicting results | stated future work | scalability | evaluation gap | other",
    "direction": "one sentence: a research direction that would address it",
    "evidence": [{{"paper_id": 0, "quote": "exact words from the evidence"}}],
    "prior_attempts": [{{"paper_id": 0, "what_they_did": "how this paper already partly addresses the problem",
                        "what_remains": "the specific part it does NOT solve"}}],
    "novelty": "one or two sentences: what a new study would contribute that none of the prior attempts already do",
    "justification": "why this is a real gap and not just an unexplored idea (e.g. stated by N papers, contradictory results)"
  }}
]}}
Give 3 to 6 gaps, most important first. Use at least one quote per gap, from as many different papers as possible.
For prior_attempts, name the closest existing methods from the list above and say precisely what they fail to solve.
"""


def run(project_id: int) -> dict:
    p = db.get_project(project_id)
    lines = []
    for c in cards(project_id):
        card = c["card"]
        for f in ("limitations", "future_work", "results"):
            item = card.get(f) or {}
            if item.get("verified") and item.get("quote"):
                lines.append(f"paper_id={c['paper_id']} [{f}] {item['quote']}")
            elif item.get("summary") and item.get("summary") != "not stated":
                lines.append(f"paper_id={c['paper_id']} [{f}, summary only] {item['summary']}")
    patterns = comparison_agent.get(project_id).get("patterns", {})
    methods = "\n".join(
        f"paper_id={c['paper_id']} | {c['title'][:80]} | {(c['card'].get('method') or {}).get('summary', '')[:160]} | "
        f"{(c['card'].get('dataset') or {}).get('summary', '')[:100]}" for c in cards(project_id))
    valid_ids = {c["paper_id"] for c in cards(project_id)}
    data = llm.complete_json(
        SYSTEM, PROMPT.format(topic=p["topic"], methods=methods or "none", evidence="\n".join(lines) or "none",
                              patterns=db.dumps(patterns)),
        default={"gaps": []},
    )
    db.execute("DELETE FROM gaps WHERE project_id=?", (project_id,))
    kept = 0
    for rank, g in enumerate(data.get("gaps", []), start=1):
        if not isinstance(g, dict) or not g.get("title"):
            continue
        proofs = evidence.verify_items(g.get("evidence", []))
        if not proofs:
            continue  # no verified evidence -> drop
        db.execute(
            """INSERT INTO gaps (project_id, title, description, gap_type, evidence_json, rank, solution_json)
               VALUES (?,?,?,?,?,?,?)""",
            (project_id, g["title"], g.get("description", ""), g.get("type", "other"), db.dumps(proofs), rank,
             db.dumps({"direction": g.get("direction", ""),
                       "prior_attempts": _prior(g.get("prior_attempts"), valid_ids),
                       "novelty": str(g.get("novelty") or ""),
                       "justification": _justify(g, proofs)})),
        )
        kept += 1
    db.set_stage(project_id, "gaps")
    dropped = len(data.get("gaps", [])) - kept
    db.log_activity(project_id, NAME, f"Found {kept} evidence-backed gaps" + (f"; dropped {dropped} without verifiable proof." if dropped else "."))
    return {"gaps": kept, "dropped": dropped}


def _prior(items, valid_ids: set[int]) -> list[dict]:
    out = []
    for it in items if isinstance(items, list) else []:
        try:
            pid = int(it.get("paper_id"))
        except (TypeError, ValueError, AttributeError):
            continue
        if pid in valid_ids and it.get("what_remains"):
            out.append({"paper_id": pid, "what_they_did": str(it.get("what_they_did", "")),
                        "what_remains": str(it["what_remains"])})
    return out[:4]


def _justify(g: dict, proofs: list[dict]) -> str:
    n = len({x["paper_id"] for x in proofs})
    base = f"Supported by verified quotes from {n} independent paper{'s' if n != 1 else ''}."
    extra = str(g.get("justification") or "").strip()
    return (base + " " + extra).strip()


def all_gaps(project_id: int) -> list[dict]:
    rows = db.query("SELECT * FROM gaps WHERE project_id=? ORDER BY recommended DESC, rank", (project_id,))
    for r in rows:
        r["evidence"] = db.loads(r["evidence_json"], [])
        r["feasibility"] = db.loads(r["feasibility_json"], {})
        r["validation"] = db.loads(r["validation_json"], {})
        r["solution"] = db.loads(r["solution_json"], {})
    return rows
