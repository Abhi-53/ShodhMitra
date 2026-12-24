"""OpenAlex client (free, no key). Covers IEEE, Springer, Elsevier, ACM metadata
and gives open-access PDF links (Unpaywall data)."""
from __future__ import annotations

from sources.common import get, paper

BASE = "https://api.openalex.org"


def _abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    words: dict[int, str] = {}
    for word, positions in inv.items():
        for p in positions:
            words[p] = word
    return " ".join(words[i] for i in sorted(words))


def _to_paper(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {}).get("display_name") or ""
    oa = w.get("open_access") or {}
    best = w.get("best_oa_location") or {}
    authors = ", ".join(
        (a.get("author") or {}).get("display_name", "") for a in (w.get("authorships") or [])[:6]
    )
    return paper(
        title=w.get("title") or w.get("display_name") or "",
        authors=authors,
        year=w.get("publication_year"),
        venue=src,
        doi=w.get("doi") or "",
        url=w.get("doi") or loc.get("landing_page_url") or w.get("id") or "",
        pdf_url=best.get("pdf_url") or "",
        abstract=_abstract(w.get("abstract_inverted_index")),
        citations=w.get("cited_by_count") or 0,
        source="OpenAlex",
        is_open_access=bool(oa.get("is_oa")) and bool(best.get("pdf_url")),
    )


def search(query: str, limit: int = 15, year_from: int | None = None, year_to: int | None = None) -> list[dict]:
    filters = ["type:article|preprint|review"]
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    params = {"search": query, "per-page": min(limit, 50), "filter": ",".join(filters)}
    data = get(f"{BASE}/works", params=params).json()
    return [_to_paper(w) for w in data.get("results", []) if w.get("title")]


def search_datasets(query: str, limit: int = 5) -> list[dict]:
    params = {"search": query, "per-page": limit, "filter": "type:dataset"}
    data = get(f"{BASE}/works", params=params).json()
    out = []
    for w in data.get("results", []):
        loc = w.get("primary_location") or {}
        out.append({
            "name": w.get("display_name") or w.get("title") or "",
            "url": w.get("doi") or loc.get("landing_page_url") or w.get("id") or "",
            "source": "OpenAlex datasets",
            "year": w.get("publication_year"),
        })
    return out
