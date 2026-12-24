"""Anti-hallucination checks: every quote the AI gives must really exist in the paper."""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from core import db


def _norm(s: str) -> str:
    s = s.lower().replace("­", "")
    s = re.sub(r"-\s+", "", s)
    s = re.sub(r"[^a-z0-9%.]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def find_quote(quote: str, pages: list[str], threshold: int = 88) -> dict:
    """Look for a quote in page texts. Returns {found, page, score}."""
    q = _norm(quote)
    if len(q) < 12 or q == "not stated":
        return {"found": False, "page": None, "score": 0}
    best = {"found": False, "page": None, "score": 0}
    for i, page in enumerate(pages, start=1):
        p = _norm(page)
        if q in p:
            return {"found": True, "page": i, "score": 100}
        score = fuzz.partial_ratio(q, p) if len(p) > 0 else 0
        if score > best["score"]:
            best = {"found": score >= threshold, "page": i, "score": int(score)}
    return best


def paper_pages(paper_id: int) -> list[str]:
    """Pages for a paper: full text if read, else the abstract as 'page 0'."""
    from core.pdf import extract_pages

    p = db.query_one("SELECT pdf_path, abstract FROM papers WHERE id=?", (paper_id,))
    if not p:
        return []
    if p["pdf_path"]:
        try:
            return extract_pages(p["pdf_path"])
        except Exception:
            pass
    return [p["abstract"] or ""]


_cache: dict[int, list[str]] = {}


def verify(paper_id: int, quote: str) -> dict:
    if paper_id not in _cache:
        _cache[paper_id] = paper_pages(paper_id)
    return find_quote(quote, _cache[paper_id])


def reset_cache() -> None:
    _cache.clear()
