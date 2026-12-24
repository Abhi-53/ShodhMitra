"""Agent 4 - Reader.
Downloads free PDFs (never bypasses paywalls), reads uploads, extracts text with
page numbers and stores chunks in ChromaDB. Papers with no PDF are indexed by abstract."""
from __future__ import annotations

import hashlib
from pathlib import Path

from core import db, pdf, vectorstore
from core.config import PDF_DIR
from sources.common import session

NAME = "Reader agent"
MAX_PDF_BYTES = 25 * 1024 * 1024


def _download(url: str, dest: Path) -> bool:
    try:
        r = session.get(url, timeout=40, stream=True, allow_redirects=True)
        if r.status_code != 200:
            return False
        data = b""
        for block in r.iter_content(65536):
            data += block
            if len(data) > MAX_PDF_BYTES:
                return False
        if not pdf.is_pdf(data):
            return False
        dest.write_bytes(data)
        return True
    except Exception:
        return False


def save_upload(project_id: int, filename: str, data: bytes, paper_id: int | None = None) -> int:
    """Store an uploaded PDF. Attach it to an existing paper or create a new paper row."""
    if not pdf.is_pdf(data):
        raise ValueError(f"{filename} is not a PDF file.")
    digest = hashlib.sha1(data).hexdigest()[:12]
    dest = PDF_DIR / f"p{project_id}_{digest}.pdf"
    dest.write_bytes(data)
    if paper_id:
        db.execute("UPDATE papers SET pdf_path=?, uploaded=1, needs_upload=0, selected=1, read_status='not_read' WHERE id=?",
                   (str(dest), paper_id))
    else:
        title = Path(filename).stem.replace("_", " ").replace("-", " ")
        try:
            first = pdf.clean(pdf.extract_pages(dest)[0])
            lines = [line.strip() for line in first.splitlines() if 15 < len(line.strip()) < 200]
            if lines:
                title = lines[0]
        except Exception:
            pass
        paper_id = db.execute(
            """INSERT INTO papers (project_id, title, source, pdf_path, uploaded, selected, is_open_access, score)
               VALUES (?,?,?,?,1,1,1,?)""",
            (project_id, title, "Your upload", str(dest), 100.0),
        )
    db.log_activity(project_id, NAME, f"Received upload: {filename}")
    return paper_id


def read_paper(project_id: int, paper: dict) -> str:
    path = paper["pdf_path"]
    if not path and paper["pdf_url"]:
        dest = PDF_DIR / f"p{project_id}_paper{paper['id']}.pdf"
        if _download(paper["pdf_url"], dest):
            path = str(dest)
            db.execute("UPDATE papers SET pdf_path=? WHERE id=?", (path, paper["id"]))
    vectorstore.delete_paper(project_id, paper["id"])
    if path:
        try:
            pages = pdf.extract_pages(path)
            chunks = pdf.chunk_pages(pages)
            if chunks:
                vectorstore.add_chunks(project_id, paper["id"], chunks)
                db.execute("UPDATE papers SET read_status='full', pages=? WHERE id=?", (len(pages), paper["id"]))
                return "full"
        except Exception:
            pass
    if paper["abstract"]:
        vectorstore.add_chunks(project_id, paper["id"], [{"page": 1, "text": paper["title"] + ". " + paper["abstract"]}])
        db.execute("UPDATE papers SET read_status='abstract' WHERE id=?", (paper["id"],))
        return "abstract"
    db.execute("UPDATE papers SET read_status='failed' WHERE id=?", (paper["id"],))
    return "failed"


def run(project_id: int, progress=None) -> dict:
    todo = db.papers(project_id, "selected=1")
    stats = {"full": 0, "abstract": 0, "failed": 0}
    for i, paper in enumerate(todo, start=1):
        if progress:
            progress(f"Reading {i}/{len(todo)}: {paper['title'][:70]}")
        if paper["read_status"] in ("full",) and paper["pdf_path"]:
            stats["full"] += 1
            continue
        stats[read_paper(project_id, paper)] += 1
    db.update_prisma(project_id, full_text=stats.get("full", 0), abstract_only=stats.get("abstract", 0),
                     read_failed=stats.get("failed", 0))
    db.set_stage(project_id, "read")
    db.log_activity(project_id, NAME, f"Read {stats['full']} papers in full, {stats['abstract']} by abstract only, {stats['failed']} failed.")
    return stats
