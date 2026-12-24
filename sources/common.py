"""Shared helpers for paper source clients."""
from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlparse

import requests

from core.config import CONTACT_EMAIL, HTTP_TIMEOUT

UA = "ShodhMitra/1.0 (academic research assistant)" + (f"; mailto:{CONTACT_EMAIL}" if CONTACT_EMAIL else "")
session = requests.Session()
session.headers.update({"User-Agent": UA})


# Minimum seconds between calls to the same host (each API's published etiquette).
MIN_INTERVAL = {"export.arxiv.org": 3.1, "api.semanticscholar.org": 1.1, "eutils.ncbi.nlm.nih.gov": 0.4,
                "api.openalex.org": 0.12, "huggingface.co": 0.2, "ieeexploreapi.ieee.org": 0.5}
_host_locks: dict[str, threading.Lock] = {}
_host_last: dict[str, float] = {}
_locks_guard = threading.Lock()


def _polite_wait(url: str) -> None:
    host = urlparse(url).hostname or ""
    gap = MIN_INTERVAL.get(host, 0)
    if not gap:
        return
    with _locks_guard:
        lock = _host_locks.setdefault(host, threading.Lock())
    with lock:
        wait = _host_last.get(host, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _host_last[host] = time.time()


def get(url: str, params: dict | None = None, headers: dict | None = None, retries: int = 2):
    """GET with small retry on 429/5xx. Returns Response or raises."""
    last = None
    for attempt in range(retries + 1):
        try:
            _polite_wait(url)
            r = session.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            last = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last  # type: ignore[misc]


def paper(**kw) -> dict:
    """Normalised paper record used everywhere in ShodhMitra."""
    base = {
        "title": "", "authors": "", "year": None, "venue": "", "doi": "", "url": "",
        "pdf_url": "", "abstract": "", "citations": 0, "source": "", "is_open_access": False,
    }
    base.update({k: v for k, v in kw.items() if v is not None})
    base["title"] = re.sub(r"\s+", " ", base["title"] or "").strip()
    base["abstract"] = re.sub(r"\s+", " ", base["abstract"] or "").strip()
    doi = (base["doi"] or "").lower().replace("https://doi.org/", "").strip()
    base["doi"] = doi
    if not base["url"] and doi:
        base["url"] = f"https://doi.org/{doi}"
    return base


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())[:120]
