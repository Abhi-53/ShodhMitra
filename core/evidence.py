"""Helpers to build grounded context for the LLM and to verify the quotes it returns."""
from __future__ import annotations

from core import db, grounding


def paper_label(p: dict) -> str:
    who = (p.get("authors") or "").split(",")[0].strip()
    who = who.split()[-1] if who else "Unknown"
    return f"{who} et al., {p.get('year') or 'n.d.'}"


def format_chunks(chunks: list[dict], papers_by_id: dict[int, dict]) -> str:
    out = []
    for c in chunks:
        p = papers_by_id.get(c["paper_id"], {})
        out.append(f"[paper_id={c['paper_id']} | page={c['page']} | {p.get('title', '')[:90]}]\n{c['text']}")
    return "\n\n".join(out)


def verify_items(items: list[dict], default_paper_id: int | None = None) -> list[dict]:
    """Each item needs 'quote' and 'paper_id'. Adds verified/page/paper info; keeps only verified ones."""
    verified = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        quote = str(it.get("quote") or "").strip()
        try:
            pid = int(it.get("paper_id") or default_paper_id or 0)
        except (TypeError, ValueError):
            continue
        if not pid or not quote:
            continue
        check = grounding.verify(pid, quote)
        if not check["found"]:
            continue
        p = db.query_one("SELECT id, title, url, doi, year, authors, read_status FROM papers WHERE id=?", (pid,))
        if not p:
            continue
        page = check["page"] if p["read_status"] == "full" else None
        verified.append({**it, "paper_id": pid, "quote": quote, "page": page,
                         "paper_title": p["title"], "link": p["url"] or (f"https://doi.org/{p['doi']}" if p["doi"] else ""),
                         "match": check["score"]})
    return verified


def proof_line(e: dict) -> str:
    page = f"p. {e['page']}" if e.get("page") else "abstract"
    return f"“{e['quote']}” — {e['paper_title']} ({page}) {e.get('link', '')}".strip()
