"""Agent 9 - Evidence Validation.
Re-checks every gap's quotes against the paper text (plain string matching, no LLM)
and grades how well each gap is supported."""
from __future__ import annotations

from core import db, grounding
from agents.gap_agent import all_gaps

NAME = "Validation agent"


def run(project_id: int) -> dict:
    grounding.reset_cache()
    summary = {"supported": 0, "weak": 0, "removed": 0}
    for g in all_gaps(project_id):
        good = []
        for e in g["evidence"]:
            check = grounding.verify(e["paper_id"], e["quote"])
            if check["found"]:
                good.append(e)
        papers = {e["paper_id"] for e in good}
        full = [e for e in good if e.get("page")]
        if not good:
            db.execute("DELETE FROM gaps WHERE id=?", (g["id"],))
            summary["removed"] += 1
            continue
        strength = "supported" if len(papers) >= 2 else "weak"
        summary[strength] += 1
        val = {"strength": strength, "papers": len(papers), "quotes": len(good), "from_full_text": len(full)}
        db.execute("UPDATE gaps SET evidence_json=?, validation_json=? WHERE id=?", (db.dumps(good), db.dumps(val), g["id"]))
    db.set_stage(project_id, "validated")
    db.log_activity(project_id, NAME,
                    f"Validated gaps: {summary['supported']} supported by 2+ papers, {summary['weak']} by one paper, {summary['removed']} removed.")
    return summary
