"""Agent 6 - Cross-Paper Comparison.
Builds the papers x attributes matrix straight from the analysis cards (no LLM),
then makes ONE LLM call to describe patterns, agreements and conflicts."""
from __future__ import annotations

from core import db, llm
from agents.analysis_agent import cards

NAME = "Comparison agent"

SYSTEM = (
    "You are the Cross-Paper Comparison Agent of ShodhMitra. You compare research papers using "
    "only the table provided. Refer to papers by their paper_id."
)

PROMPT = """Comparison table (one line per paper):
{table}

Return JSON:
{{"common_methods": ["..."], "common_datasets": ["..."],
  "agreements": ["finding most papers agree on (cite paper_ids)"],
  "conflicts": ["where papers disagree or report different results (cite paper_ids)"],
  "trend": "one sentence on how the field is moving",
  "taxonomy": [{{"category": "family of approaches (e.g. frequency-domain detectors)",
                 "description": "one sentence on what unites these papers and their shared weakness",
                 "paper_ids": [0]}}]}}
Put every paper in exactly one taxonomy category (2 to 6 categories).
"""


def _short(s: str, n: int = 160) -> str:
    s = s or ""
    return s if len(s) <= n else s[: n - 1] + "…"


def run(project_id: int) -> dict:
    rows = []
    for c in cards(project_id):
        card = c["card"]
        rows.append({
            "paper_id": c["paper_id"], "title": c["title"], "year": c["year"],
            "method": _short(card.get("method", {}).get("summary", "")),
            "dataset": _short(card.get("dataset", {}).get("summary", "")),
            "metrics": _short(str(card.get("metrics", ""))),
            "results": _short(card.get("results", {}).get("summary", "")),
            "limitations": _short(card.get("limitations", {}).get("summary", "")),
        })
    patterns = {}
    if len(rows) >= 2:
        table = "\n".join(
            f"paper_id={r['paper_id']} | {r['title'][:70]} ({r['year']}) | method: {r['method']} | dataset: {r['dataset']} | "
            f"results: {r['results']} | limitations: {r['limitations']}" for r in rows
        )
        patterns = llm.complete_json(SYSTEM, PROMPT.format(table=table), default={})
        patterns["taxonomy"] = _clean_taxonomy(patterns.get("taxonomy"), [r["paper_id"] for r in rows])
    data = {"rows": rows, "patterns": patterns}
    db.execute("INSERT OR REPLACE INTO comparisons (project_id, data_json) VALUES (?,?)", (project_id, db.dumps(data)))
    db.set_stage(project_id, "compared")
    db.log_activity(project_id, NAME, f"Compared {len(rows)} papers across method, dataset, metrics, results and limitations.")
    return data


def _clean_taxonomy(tax, ids: list[int]) -> list[dict]:
    """Keep only real paper ids, each paper in one category; unplaced papers go to 'Other approaches'."""
    seen: set[int] = set()
    out = []
    for t in tax if isinstance(tax, list) else []:
        if not isinstance(t, dict) or not t.get("category"):
            continue
        pids = []
        for x in t.get("paper_ids", []) or []:
            try:
                x = int(x)
            except (TypeError, ValueError):
                continue
            if x in ids and x not in seen:
                seen.add(x)
                pids.append(x)
        if pids:
            out.append({"category": str(t["category"]), "description": str(t.get("description", "")), "paper_ids": pids})
    rest = [i for i in ids if i not in seen]
    if rest:
        out.append({"category": "Other approaches", "description": "Papers not placed in a specific family.",
                    "paper_ids": rest})
    return out


def get(project_id: int) -> dict:
    row = db.query_one("SELECT data_json FROM comparisons WHERE project_id=?", (project_id,))
    return db.loads(row["data_json"], {}) if row else {}
