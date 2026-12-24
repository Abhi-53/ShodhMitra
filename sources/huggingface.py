"""Hugging Face Hub dataset search (free, no key). Used by the feasibility agent
to check whether real data exists for a research direction."""
from __future__ import annotations

from sources.common import get


def search_datasets(query: str, limit: int = 5) -> list[dict]:
    data = get("https://huggingface.co/api/datasets", params={"search": query, "limit": limit, "sort": "downloads"}).json()
    return [
        {
            "name": d.get("id", ""),
            "url": f"https://huggingface.co/datasets/{d.get('id', '')}",
            "source": "Hugging Face",
            "downloads": d.get("downloads", 0),
        }
        for d in data
    ]
