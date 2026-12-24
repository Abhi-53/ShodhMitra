"""Agent 2 - Literature Search.
Searches OpenAlex, Semantic Scholar, arXiv, PubMed (and IEEE Xplore if a key is set),
then merges results and removes duplicates. Uses no LLM tokens."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from datetime import date

from core import db
from core.config import RESULTS_PER_SOURCE
from sources import arxiv_client, ieee, openalex, pubmed, semantic_scholar
from sources.common import norm_title

NAME = "Search agent"

SOURCES = {
    "OpenAlex": openalex.search,
    "Semantic Scholar": semantic_scholar.search,
    "arXiv": arxiv_client.search,
    "PubMed": pubmed.search,
}


def _merge(a: dict, b: dict) -> dict:
    """Keep the richer record when the same paper comes from two sources."""
    for k in ("abstract", "pdf_url", "doi", "venue", "authors", "url"):
        if not a.get(k) and b.get(k):
            a[k] = b[k]
    a["citations"] = max(a.get("citations") or 0, b.get("citations") or 0)
    a["is_open_access"] = a.get("is_open_access") or b.get("is_open_access")
    if b["source"] not in a["source"]:
        a["source"] += ", " + b["source"]
    return a


def run(project_id: int, sources: list[str] | None = None) -> dict:
    p = db.get_project(project_id)
    queries = p["plan"].get("queries") or [p["topic"]]
    active = dict(SOURCES)
    if ieee.enabled():
        active["IEEE Xplore"] = ieee.search
    if sources:
        active = {k: v for k, v in active.items() if k in sources}

    # more candidates when the user wants many papers in depth (up to 50 per source per query)
    per_source = min(50, max(RESULTS_PER_SOURCE, int(p["deep_papers"] or 10)))
    jobs = [(src, fn, q) for q in queries for src, fn in active.items()]
    counts: dict[str, int] = {s: 0 for s in active}
    errors: dict[str, str] = {}

    def call(job):
        src, fn, q = job
        try:
            return src, fn(q, limit=per_source, year_from=p["year_from"], year_to=p["year_to"])
        except Exception as exc:
            errors[src] = str(exc)[:160]
            return src, []

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(call, jobs))

    merged: dict[str, dict] = {}
    for src, items in results:
        counts[src] += len(items)
        for it in items:
            key = it["doi"] or norm_title(it["title"])
            if not key:
                continue
            tkey = norm_title(it["title"])
            existing = merged.get(key) or merged.get(tkey)
            if existing:
                _merge(existing, it)
            else:
                merged[key] = it
                merged.setdefault(tkey, it)

    unique = list({id(v): v for v in merged.values()}.values())
    raw_total = sum(counts.values())
    known = {norm_title(r["title"]) for r in db.papers(project_id)}
    added = 0
    for it in unique:
        if norm_title(it["title"]) in known:
            continue
        db.execute(
            """INSERT INTO papers (project_id, title, authors, year, venue, doi, url, pdf_url, abstract,
               citations, source, is_open_access) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (project_id, it["title"], it["authors"], it["year"], it["venue"], it["doi"], it["url"],
             it["pdf_url"], it["abstract"], it["citations"], it["source"], int(bool(it["is_open_access"]))),
        )
        added += 1
    db.update_prisma(
        project_id, databases=list(active), queries=queries, search_date=date.today().isoformat(),
        years=[p["year_from"], p["year_to"]], identified=counts, identified_total=raw_total,
        duplicates_removed=max(0, raw_total - len(unique)), unique_records=len(db.papers(project_id)),
        unreachable=list(errors))
    db.set_stage(project_id, "searched")
    msg = f"Found {added} new unique papers from {', '.join(f'{k} ({v})' for k, v in counts.items())}."
    if errors:
        msg += " Unreachable: " + ", ".join(errors) + "."
    db.log_activity(project_id, NAME, msg)
    return {"added": added, "counts": counts, "errors": errors}
