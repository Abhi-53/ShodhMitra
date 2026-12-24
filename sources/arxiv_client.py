"""arXiv API (free, all papers open access)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from sources.common import get, paper

BASE = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", NS):
        title = (e.findtext("a:title", "", NS) or "").strip()
        if not title:
            continue
        abs_url = (e.findtext("a:id", "", NS) or "").strip()
        pdf = ""
        for link in e.findall("a:link", NS):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf = link.get("href", "")
        if not pdf and abs_url:
            pdf = abs_url.replace("/abs/", "/pdf/")
        published = e.findtext("a:published", "", NS) or ""
        out.append(paper(
            title=title,
            authors=", ".join(a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)[:6]),
            year=int(published[:4]) if published[:4].isdigit() else None,
            venue="arXiv",
            doi=e.findtext("arxiv:doi", "", NS) or "",
            url=abs_url,
            pdf_url=pdf.replace("http://", "https://"),
            abstract=e.findtext("a:summary", "", NS) or "",
            source="arXiv",
            is_open_access=True,
        ))
    return out


def search(query: str, limit: int = 15, year_from: int | None = None, year_to: int | None = None) -> list[dict]:
    params = {"search_query": f"all:{query}", "max_results": limit, "sortBy": "relevance"}
    results = parse(get(BASE, params=params).text)
    return [
        p for p in results
        if (not year_from or (p["year"] or 0) >= year_from) and (not year_to or (p["year"] or 9999) <= year_to)
    ]
