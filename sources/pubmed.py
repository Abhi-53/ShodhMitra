"""PubMed via NCBI E-utilities (free). Useful for medical and life-science topics."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from sources.common import get, paper

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for art in root.findall(".//PubmedArticle"):
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract = " ".join("".join(a.itertext()) for a in art.findall(".//AbstractText"))
        journal = art.findtext(".//Journal/Title", "")
        year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
        pmid = art.findtext(".//PMID", "")
        doi, pmc = "", ""
        for aid in art.findall(".//ArticleId"):
            if aid.get("IdType") == "doi":
                doi = aid.text or ""
            if aid.get("IdType") == "pmc":
                pmc = aid.text or ""
        authors = []
        for a in art.findall(".//Author")[:6]:
            name = " ".join(x for x in (a.findtext("ForeName"), a.findtext("LastName")) if x)
            if name:
                authors.append(name)
        out.append(paper(
            title=title,
            authors=", ".join(authors),
            year=int(year) if year and year.isdigit() else None,
            venue=journal,
            doi=doi,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
            pdf_url=f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmc}/pdf/" if pmc else "",
            abstract=abstract,
            source="PubMed",
            is_open_access=bool(pmc),
        ))
    return out


def search(query: str, limit: int = 15, year_from: int | None = None, year_to: int | None = None) -> list[dict]:
    params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": limit, "sort": "relevance"}
    if year_from or year_to:
        params.update({"datetype": "pdat", "mindate": str(year_from or 1900), "maxdate": str(year_to or 3000)})
    ids = get(f"{BASE}/esearch.fcgi", params=params).json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    xml_text = get(f"{BASE}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}).text
    return parse(xml_text)
