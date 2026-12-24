"""Write documents to DOCX (python-docx) and PDF (ReportLab) from a simple block list.

Blocks: ("title", text) ("h1", text) ("h2", text) ("p", text) ("bullet", text)
        ("quote", text) ("banner", text, colour_hex) ("table", [header, *rows])
"""
from __future__ import annotations

import re
from html import escape
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ACCENT = "#6D28D9"


def format_reference(p: dict, style: str, n: int) -> str:
    authors = [a.strip() for a in (p.get("authors") or "").split(",") if a.strip()]
    year = p.get("year") or "n.d."
    title = (p.get("title") or "").rstrip(".")
    venue = p.get("venue") or ""
    link = f"https://doi.org/{p['doi']}" if p.get("doi") else (p.get("url") or "")
    if style.upper() == "APA":
        def apa(name: str) -> str:
            parts = name.split()
            return f"{parts[-1]}, {' '.join(x[0] + '.' for x in parts[:-1])}" if len(parts) > 1 else name
        who = ", ".join(apa(a) for a in authors[:3]) + (", et al." if len(authors) > 3 else "")
        return f"{who or 'Unknown'} ({year}). {title}. {venue + '. ' if venue else ''}{link}".strip()
    def ieee(name: str) -> str:
        parts = name.split()
        return " ".join(x[0] + "." for x in parts[:-1]) + " " + parts[-1] if len(parts) > 1 else name
    who = ", ".join(ieee(a) for a in authors[:3]) + (" et al." if len(authors) > 3 else "")
    return f"[{n}] {who or 'Unknown'}, “{title},” {venue + ', ' if venue else ''}{year}. {link}".strip()


def _plain(text: str) -> str:
    return re.sub(r"[*_`#]", "", text or "")


def to_docx(blocks: list[tuple], path: Path) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    for b in blocks:
        kind = b[0]
        if kind == "title":
            h = doc.add_heading(_plain(b[1]), level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "h1":
            doc.add_heading(_plain(b[1]), level=1)
        elif kind == "h2":
            doc.add_heading(_plain(b[1]), level=2)
        elif kind == "p":
            doc.add_paragraph(_plain(b[1]))
        elif kind == "bullet":
            doc.add_paragraph(_plain(b[1]), style="List Bullet")
        elif kind == "quote":
            para = doc.add_paragraph(_plain(b[1]))
            para.paragraph_format.left_indent = Pt(18)
            for run in para.runs:
                run.italic = True
        elif kind == "banner":
            para = doc.add_paragraph()
            run = para.add_run(_plain(b[1]))
            run.bold = True
            hexc = (b[2] if len(b) > 2 else ACCENT).lstrip("#")
            run.font.color.rgb = RGBColor.from_string(hexc.upper())
        elif kind == "table":
            rows = b[1]
            if not rows:
                continue
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Light Grid Accent 1"
            for i, row in enumerate(rows):
                for j, cell in enumerate(row):
                    t.cell(i, j).text = _plain(str(cell))
    doc.save(path)
    return path


def to_pdf(blocks: list[tuple], path: Path) -> Path:
    ss = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("t", parent=ss["Title"], textColor=colors.HexColor(ACCENT)),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], textColor=colors.HexColor("#1E3A8A")),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#0F766E")),
        "p": ParagraphStyle("p", parent=ss["BodyText"], leading=14),
        "bullet": ParagraphStyle("b", parent=ss["BodyText"], leftIndent=14, bulletIndent=4, leading=14),
        "quote": ParagraphStyle("q", parent=ss["BodyText"], leftIndent=18, textColor=colors.HexColor("#374151"),
                                fontName="Helvetica-Oblique", leading=13),
        "cell": ParagraphStyle("c", parent=ss["BodyText"], fontSize=8, leading=10),
    }
    story = []
    for b in blocks:
        kind = b[0]
        if kind in ("title", "h1", "h2", "p"):
            story.append(Paragraph(escape(_plain(b[1])), styles[kind]))
        elif kind == "bullet":
            story.append(Paragraph(escape(_plain(b[1])), styles["bullet"], bulletText="•"))
        elif kind == "quote":
            story.append(Paragraph(escape(_plain(b[1])), styles["quote"]))
        elif kind == "banner":
            colour = colors.HexColor(b[2] if len(b) > 2 else ACCENT)
            t = Table([[Paragraph(f"<b>{escape(_plain(b[1]))}</b>", styles["p"])]], colWidths=[17 * cm])
            t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, colour),
                                   ("BACKGROUND", (0, 0), (-1, -1), colors.Color(colour.red, colour.green, colour.blue, alpha=0.12)),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
            story.append(t)
        elif kind == "table":
            rows = b[1]
            if not rows:
                continue
            data = [[Paragraph(escape(_plain(str(c))), styles["cell"]) for c in r] for r in rows]
            t = Table(data, repeatRows=1, colWidths=[17 * cm / len(rows[0])] * len(rows[0]))
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDE9FE")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(t)
        story.append(Spacer(1, 6))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm, title="ShodhMitra").build(story)
    return path


def write(blocks: list[tuple], path_without_ext: Path, fmt: str) -> Path:
    fmt = fmt.lower()
    if fmt == "docx":
        return to_docx(blocks, path_without_ext.with_suffix(".docx"))
    return to_pdf(blocks, path_without_ext.with_suffix(".pdf"))
