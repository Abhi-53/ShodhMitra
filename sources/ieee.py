"""IEEE Xplore Metadata API. Optional: only used when IEEE_API_KEY is set in .env
(apply at https://developer.ieee.org). Without it, IEEE papers still come through OpenAlex."""
from __future__ import annotations

from core.config import IEEE_API_KEY
from sources.common import get, paper

BASE = "https://ieeexploreapi.ieee.org/api/v1/search/articles"


def enabled() -> bool:
    return bool(IEEE_API_KEY)


def search(query: str, limit: int = 15, year_from: int | None = None, year_to: int | None = None) -> list[dict]:
    if not enabled():
        return []
    params = {"querytext": query, "apikey": IEEE_API_KEY, "max_records": min(limit, 200), "format": "json"}
    if year_from:
        params["start_year"] = year_from
    if year_to:
        params["end_year"] = year_to
    data = get(BASE, params=params).json()
    out = []
    for a in data.get("articles", []):
        authors = ", ".join(x.get("full_name", "") for x in ((a.get("authors") or {}).get("authors") or [])[:6])
        open_access = (a.get("access_type") or "").upper() in ("OPEN_ACCESS", "OPEN ACCESS")
        out.append(paper(
            title=a.get("title") or "",
            authors=authors,
            year=int(a["publication_year"]) if str(a.get("publication_year", "")).isdigit() else None,
            venue=a.get("publication_title") or "IEEE",
            doi=a.get("doi") or "",
            url=a.get("html_url") or "",
            pdf_url=a.get("pdf_url") if open_access else "",
            abstract=a.get("abstract") or "",
            citations=a.get("citing_paper_count") or 0,
            source="IEEE Xplore",
            is_open_access=open_access,
        ))
    return out
