"""PDF text extraction (PyMuPDF) with page numbers, and chunking."""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from core.config import CHUNK_CHARS, CHUNK_OVERLAP


def extract_pages(path: str | Path) -> list[str]:
    """Return a list with the text of each page (index 0 = page 1)."""
    pages = []
    with fitz.open(str(path)) as doc:
        for page in doc:
            pages.append(page.get_text("text") or "")
    return pages


def clean(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"-\n(\w)", r"\1", text)  # join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def chunk_pages(pages: list[str]) -> list[dict]:
    """Split page texts into overlapping chunks, keeping the page number."""
    chunks = []
    for page_no, raw in enumerate(pages, start=1):
        text = clean(raw)
        if len(text) < 40:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + CHUNK_CHARS)
            piece = text[start:end]
            chunks.append({"page": page_no, "text": piece})
            if end == len(text):
                break
            start = end - CHUNK_OVERLAP
    return chunks


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"
