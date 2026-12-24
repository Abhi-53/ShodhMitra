"""Semantic Scholar Graph API (free; an API key is optional and raises limits)."""
from __future__ import annotations

from core.config import SEMANTIC_SCHOLAR_API_KEY
from sources.common import get, paper

BASE = "https://api.semanticscholar.org/graph/v1"
FIELDS = "title,abstract,year,venue,citationCount,authors,externalIds,url,openAccessPdf,isOpenAccess"


def search(query: str, limit: int = 15, year_from: int | None = None, year_to: int | None = None) -> list[dict]:
    params = {"query": query, "limit": min(limit, 100), "fields": FIELDS}
    if year_from or year_to:
        params["year"] = f"{year_from or ''}-{year_to or ''}"
    headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else None
    data = get(f"{BASE}/paper/search", params=params, headers=headers).json()
    out = []
    for p in data.get("data") or []:
        ext = p.get("externalIds") or {}
        pdf = (p.get("openAccessPdf") or {}).get("url") or ""
        out.append(paper(
            title=p.get("title") or "",
            authors=", ".join(a.get("name", "") for a in (p.get("authors") or [])[:6]),
            year=p.get("year"),
            venue=p.get("venue") or "",
            doi=ext.get("DOI") or "",
            url=p.get("url") or "",
            pdf_url=pdf,
            abstract=p.get("abstract") or "",
            citations=p.get("citationCount") or 0,
            source="Semantic Scholar",
            is_open_access=bool(pdf),
        ))
    return out
