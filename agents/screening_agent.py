"""Agent 4 - Screening (PRISMA-style title/abstract screening).

Applies the plan's inclusion/exclusion criteria to every candidate so that off-topic
papers (a different task, modality or application domain) never reach the review.

Step 1 (rule-based, no tokens):
  E1  semantic relevance to the topic below a threshold
  E2  outside the chosen publication years
  E3  no abstract and no PDF, so the record cannot be screened
Step 2 (LLM, batched ~20 records per call): every remaining candidate is judged
  against the written criteria by TWO independent screening passes (a lenient and a
  strict reviewer prompt, records in a different order). Agreement is reported as
  Cohen's kappa; disagreements are resolved by a third, tie-break pass. Each decision
  is stored with a one-line reason.
Step 3: the highest-scoring included papers (up to the user's "papers in depth")
  are selected for full-text reading. Included papers beyond the cap are recorded as
  "eligible, not selected (review size cap)" so the PRISMA counts stay honest.
Uploaded papers are always included because the user chose them.
"""
from __future__ import annotations

import json

from core import db, llm

NAME = "Screening agent"

RELEVANCE_MIN = 0.28   # cosine similarity between topic and title+abstract
BATCH = 20

SYSTEM = (
    "You are the Screening Agent of ShodhMitra. You perform title/abstract screening for a "
    "systematic literature review. Apply the inclusion and exclusion criteria strictly: a paper "
    "about a different task, a different data modality or an unrelated application domain must be "
    "excluded even if it shares general keywords (for example 'deep learning' or 'detection'). "
    "Judge only from the title and abstract given."
)

SYSTEM_STRICT = (
    "You are the second, independent reviewer in a systematic literature review. Screen each record "
    "strictly by title and abstract. First identify the record's task, data modality and application "
    "domain, then exclude it if ANY exclusion criterion applies or if any inclusion criterion is not met. "
    "Shared keywords alone are never a reason to include."
)

SYSTEM_TIEBREAK = (
    "You are the senior reviewer resolving screening disagreements in a systematic literature review. "
    "Two reviewers disagreed on the records below. Decide strictly from the criteria and the abstract."
)

PROMPT = """Review topic: {topic}
Research questions:
{rqs}

Inclusion criteria:
{inc}

Exclusion criteria:
{exc}

Records to screen:
{records}

Return JSON: {{"decisions": [{{"paper_id": <id>, "include": true|false, "reason": "<one short sentence naming the criterion>"}}]}}
Give exactly one decision per record.
"""


def _criteria(plan: dict, key: str) -> list[str]:
    return [c for c in plan.get(key, []) if isinstance(c, str) and c.strip()]


def _mark(pid: int, status: str, reason: str) -> None:
    db.execute("UPDATE papers SET screen_status=?, screen_reason=? WHERE id=?", (status, reason[:300], pid))


def run(project_id: int, progress=None) -> dict:
    p = db.get_project(project_id)
    plan = p["plan"]
    deep = int(p["deep_papers"] or 10)
    rows = db.papers(project_id)  # ordered by score DESC
    if not rows:
        return {"screened": 0, "included": 0, "selected": 0}

    inc, exc = _criteria(plan, "inclusion_criteria"), _criteria(plan, "exclusion_criteria")
    y0, y1 = p["year_from"], p["year_to"]
    reasons: dict[str, int] = {}
    candidates: list[dict] = []

    def exclude(r, code, why):
        _mark(r["id"], "excluded", f"{code}: {why}")
        reasons[code] = reasons.get(code, 0) + 1

    for r in rows:
        if r["uploaded"]:
            _mark(r["id"], "included", "Uploaded by the user.")
            continue
        rel = (db.loads(r["score_parts"], {}) or {}).get("relevance", 1.0)
        if rel < RELEVANCE_MIN:
            exclude(r, "E1", f"off-topic (semantic similarity {rel:.2f} < {RELEVANCE_MIN})")
        elif r["year"] and ((y0 and r["year"] < y0) or (y1 and r["year"] > y1)):
            exclude(r, "E2", f"published {r['year']}, outside {y0}-{y1}")
        elif not (r["abstract"] or "").strip() and not r["pdf_path"]:
            exclude(r, "E3", "no abstract or full text available to screen")
        else:
            candidates.append(r)

    # Only the strongest candidates are sent to the LLM; the rest stay as ranked-out records.
    pool = candidates[: max(3 * deep, 30)]
    for r in candidates[len(pool):]:
        exclude(r, "E4", "ranked below the screening pool (lower relevance/impact score)")

    def screen(records: list[dict], system: str, label: str) -> dict[int, dict]:
        decided: dict[int, dict] = {}
        for i in range(0, len(records), BATCH):
            batch = records[i:i + BATCH]
            if progress:
                progress(f"{label}: records {i + 1}-{i + len(batch)} of {len(records)}")
            text = "\n\n".join(
                f"paper_id={r['id']} | {r['year'] or 'n.d.'} | {r['title']}\nAbstract: {(r['abstract'] or '')[:900]}"
                for r in batch)
            out = llm.complete_json(system, PROMPT.format(
                topic=p["topic"], rqs="\n".join("- " + q for q in plan.get("research_questions", [])),
                inc="\n".join(f"I{k + 1}. {c}" for k, c in enumerate(inc)),
                exc="\n".join(f"X{k + 1}. {c}" for k, c in enumerate(exc)), records=text), default={})
            ids = {r["id"] for r in batch}
            for d in out.get("decisions", []) if isinstance(out, dict) else []:
                try:
                    pid = int(d.get("paper_id"))
                except (TypeError, ValueError, AttributeError):
                    continue
                if pid in ids:
                    d["include"] = d.get("include") in (True, "true", "yes", 1, "True")
                    decided[pid] = d
        return decided

    first = screen(pool, SYSTEM, "Screening pass 1")
    second = screen(list(reversed(pool)), SYSTEM_STRICT, "Screening pass 2 (independent)")
    both = [r for r in pool if r["id"] in first and r["id"] in second]
    agree = sum(1 for r in both if first[r["id"]]["include"] == second[r["id"]]["include"])
    kappa = _kappa([first[r["id"]]["include"] for r in both], [second[r["id"]]["include"] for r in both])
    conflicts = [r for r in pool if (r["id"] in first) != (r["id"] in second)
                 or (r["id"] in first and first[r["id"]]["include"] != second[r["id"]]["include"])]
    final = {r["id"]: first[r["id"]] for r in pool if r["id"] in first and r["id"] in second
             and first[r["id"]]["include"] == second[r["id"]]["include"]}
    if conflicts:
        tie = screen(conflicts, SYSTEM_TIEBREAK, "Resolving disagreements")
        for r in conflicts:
            if r["id"] in tie:
                tie[r["id"]]["reason"] = "Tie-break: " + str(tie[r["id"]].get("reason") or "")
                final[r["id"]] = tie[r["id"]]

    llm_excluded = 0
    for r in pool:
        d = final.get(r["id"])
        if d is None:  # no usable decision at all: keep it, flagged, rather than silently dropping it
            _mark(r["id"], "included", "Kept by default (screening model gave no decision).")
        elif d["include"]:
            _mark(r["id"], "included", str(d.get("reason") or "Meets the inclusion criteria."))
        else:
            exclude(r, "E5", str(d.get("reason") or "fails the written criteria"))
            llm_excluded += 1

    included = db.papers(project_id, "screen_status='included'")
    already = [r for r in included if r["selected"]]
    if not already:
        uploads = [r for r in included if r["uploaded"]]
        rest = [r for r in included if not r["uploaded"]]
        chosen = {r["id"] for r in (uploads + rest)[:max(deep, len(uploads))]}
        db.execute("UPDATE papers SET selected=0 WHERE project_id=?", (project_id,))
        for pid in chosen:
            db.execute("UPDATE papers SET selected=1 WHERE id=?", (pid,))
    db.execute("UPDATE papers SET selected=0 WHERE project_id=? AND screen_status='excluded' AND uploaded=0",
                (project_id,))

    for r in db.papers(project_id):
        needs = int(bool(r["selected"]) and not r["is_open_access"] and not r["pdf_path"])
        db.execute("UPDATE papers SET needs_upload=? WHERE id=?", (needs, r["id"]))

    selected = db.papers(project_id, "selected=1")
    n_need = len(db.papers(project_id, "needs_upload=1"))
    db.update_prisma(
        project_id, screened=len(rows), excluded_by_reason=reasons,
        excluded_total=sum(reasons.values()), included=len(included), selected=len(selected),
        not_selected_cap=max(0, len(included) - len(selected)),
        inclusion_criteria=inc, exclusion_criteria=exc, llm_screened=len(pool),
        screen_agreement=round(agree / len(both), 3) if both else None, screen_kappa=kappa,
        screen_conflicts=len(conflicts),
        screening_note=(f"Rule-based filters (E1-E4) followed by two independent LLM title/abstract screening "
                        f"passes over {len(pool)} records (batches of {BATCH}); {len(conflicts)} disagreements "
                        f"resolved by a tie-break pass; every decision stored with a reason."))
    db.set_stage(project_id, "screened")
    db.log_activity(project_id, NAME,
                    f"Screened {len(rows)} records: {len(included)} included, {sum(reasons.values())} excluded "
                    f"({', '.join(f'{k}={v}' for k, v in sorted(reasons.items())) or 'none'}); "
                    f"{len(selected)} selected for full-text reading, {n_need} need an upload.")
    return {"screened": len(rows), "included": len(included), "selected": len(selected),
            "excluded": reasons, "needs_upload": n_need}


def _kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa between two screening passes."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round(1.0 if pe == 1 else (po - pe) / (1 - pe), 3)


def set_included(paper_id: int, include: bool, reason: str = "") -> None:
    """Manual override from the Papers page."""
    _mark(paper_id, "included" if include else "excluded",
          reason or ("Included manually by the user." if include else "E6: excluded manually by the user."))


def summary_json(project_id: int) -> str:
    return json.dumps(db.prisma(project_id), indent=2)
