"""IEEE conference paper layout (two columns, Times, Roman-numeral small-caps headings)
for PDF (ReportLab) and DOCX (python-docx).

A paper is described as a dict:
  {"title": str, "subtitle": str, "authors": [{"name","affiliation","email"}],
   "abstract": str, "index_terms": [str],
   "body": [ ("section", "Introduction") | ("subsection", "Name") | ("p", text)
             | ("table", caption, [header, *rows]) | ("note", text) | ("figure", png, caption)
             | ("equation", latex) | ("algorithm", title, [lines]) ],
   "references": [str]}
Section numbering (I, II, ...; A, B, ...) and TABLE I, II numbering are automatic.
"""
from __future__ import annotations

import io
import re
from html import escape as _html_escape
import unicodedata

_SPECIAL = {"đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ı": "i", "ø": "o", "Ø": "O"}
_GREEK_WORDS = {"Δ": "Delta", "∆": "Delta"}            # the PDF fonts draw every other Greek letter below
_SYMBOL_OK = set("αβγδεζηθικλμνξπρστυφχψωΣ∑∈≤≥σ")


def _latin(ch: str) -> str:
    """Characters the built-in Times font cannot draw are reduced to their base letter (e.g. ć -> c)."""
    if ch in _SPECIAL:
        return _SPECIAL[ch]
    try:
        ch.encode("cp1252")
        return ch
    except UnicodeEncodeError:
        pass
    if ch in _SYMBOL_OK:
        return ch          # ReportLab draws these from the Symbol font
    if unicodedata.combining(ch):
        return ""          # stray combining accent (e.g. a hat): drop it rather than print a box
    base = unicodedata.normalize("NFKD", ch).encode("cp1252", "ignore").decode("cp1252")
    return base or ch


def escape(text) -> str:
    out = []
    for ch in str(text):
        out.append(_html_escape(_GREEK_WORDS.get(ch) or _latin(ch)))
    return "".join(out)
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, NextPageTemplate, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]

# IEEEtran conference geometry (US Letter), measured from the official template
PAGE_W, PAGE_H = LETTER
M_TOP, M_BOTTOM, M_SIDE = 50, 72, 49
GAP = 14.4
COL_W = (PAGE_W - 2 * M_SIDE - GAP) / 2
TEXT_W = PAGE_W - 2 * M_SIDE

S = {
    "title": ParagraphStyle("title", fontName="Times-Roman", fontSize=24, leading=28, alignment=TA_CENTER, spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName="Times-Roman", fontSize=11, leading=13, alignment=TA_CENTER, spaceAfter=10),
    "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=10, leading=12, alignment=TA_CENTER),
    "abstract": ParagraphStyle("abstract", fontName="Times-Bold", fontSize=9, leading=10.5, alignment=TA_JUSTIFY,
                               firstLineIndent=10, spaceAfter=6),
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=11.5, alignment=TA_JUSTIFY,
                           firstLineIndent=10),
    "h1": ParagraphStyle("h1", fontName="Times-Roman", fontSize=10, leading=12, alignment=TA_CENTER,
                         spaceBefore=8, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="Times-Italic", fontSize=10, leading=12, alignment=TA_LEFT,
                         spaceBefore=5, spaceAfter=2),
    "figcap": ParagraphStyle("figcap", fontName="Times-Roman", fontSize=8, leading=9.5, alignment=TA_JUSTIFY,
                             spaceBefore=2, spaceAfter=4),
    "caption": ParagraphStyle("caption", fontName="Times-Roman", fontSize=8, leading=9.5, alignment=TA_CENTER,
                              spaceBefore=6, spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=7.5, leading=8.6, alignment=TA_LEFT),
    "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=8, leading=9.4, alignment=TA_JUSTIFY,
                          leftIndent=14, firstLineIndent=-14, spaceAfter=2),
    "eqnum": ParagraphStyle("eqnum", fontName="Times-Roman", fontSize=10, leading=12, alignment=2),
    "note": ParagraphStyle("note", fontName="Times-Italic", fontSize=8, leading=9.5, alignment=TA_JUSTIFY, spaceBefore=4,
                           spaceAfter=4),
}


def small_caps(text: str, size: float = 10, small: float = 8) -> str:
    """'Research Gaps' -> R<small>ESEARCH</small> G<small>APS</small> (IEEE heading style).
    Acronyms such as ROC-AUC or DDPM keep full-size capitals."""
    out = []
    for word in text.split():
        letters = [c for c in word if c.isalpha()]
        first = next((i for i, c in enumerate(word) if c.isalpha()), None)
        if first is None or (len(letters) > 1 and all(c.isupper() for c in letters)):
            out.append(escape(word.upper()))
        else:
            out.append(f"{escape(word[:first + 1].upper())}<font size={small}>{escape(word[first + 1:].upper())}</font>")
    return " ".join(out)


def _col_widths(rows: list[list[str]], total: float, font: str = "Times-Roman", size: float = 7.5, pad: float = 5) -> list[float]:
    """Each column gets at least its longest unbreakable word, then the rest of the width goes to the
    columns whose full text is longest, so numbers and model names are never split mid-word."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    n = len(rows[0])
    def w(t): return stringWidth(t, font, size) + pad
    mins = [max(w(tok) for r in rows for tok in (re.split(r"[ ]+", r[i]) if i < len(r) else [""])) for i in range(n)]
    want = [max(w(r[i]) if i < len(r) else 0 for r in rows) for i in range(n)]
    want = [max(a, min(b, total * 0.6)) for a, b in zip(mins, want)]
    if sum(want) <= total:
        return [x * total / sum(want) for x in want]
    if sum(mins) >= total:
        return [x * total / sum(mins) for x in mins]
    room, grow = total - sum(mins), [b - a for a, b in zip(mins, want)]
    return [a + room * g / sum(grow) for a, g in zip(mins, grow)]


def _inline(text: str) -> str:
    """Escape text; keep **bold** and _italic_ from the writer."""
    t = escape(text or "")
    # maths-style subscripts in methodology text: x_i, P_S, eta_{max} -> x<sub>i</sub>
    t = re.sub(r"(?<=[A-Za-z\u0370-\u03ff)])_(?:\{([^}<>]{1,12})\}|([A-Za-z0-9]{1,4})\b)",
               lambda m: f"<sub>{m.group(1) or m.group(2)}</sub>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w])_(.+?)_(?![\w])", r"<i>\1</i>", t)
    return t


# ------------------------------------------------------------------ PDF

def _header_flowables(paper: dict) -> list:
    fl = [Paragraph(escape(paper["title"]), S["title"])]
    if paper.get("subtitle"):
        fl.append(Paragraph(escape(paper["subtitle"]), S["subtitle"]))
    authors = (paper.get("authors") or [])[:6]
    for start in range(0, len(authors), 3):
        cells = []
        for a in authors[start:start + 3]:
            lines = [f"<font size=11>{escape(a.get('name', ''))}</font>"]
            lines += [f"<i>{escape(a[k])}</i>" for k in ("dept", "org") if a.get(k)]
            lines += [escape(a[k]) for k in ("city", "email") if a.get(k)]
            cells.append(Paragraph("<br/>".join(lines), S["author"]))
        t = Table([cells], colWidths=[TEXT_W / len(cells)] * len(cells))
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        fl += [Spacer(1, 6), t]
    fl.append(Spacer(1, 10))
    return fl


def _body_flowables(paper: dict) -> list:
    fl = [Paragraph(f"<i>Abstract</i>—{_inline(paper['abstract'])}", S["abstract"])]
    if paper.get("index_terms"):
        fl.append(Paragraph(f"<i>Index Terms</i>—{escape(', '.join(paper['index_terms']))}", S["abstract"]))
    sec = sub = tab = fig = eqn = alg = 0
    for item in paper["body"]:
        kind = item[0]
        if kind == "figure":  # ("figure", png_path, caption)
            from reportlab.platypus import Image as RLImage
            from reportlab.lib.utils import ImageReader
            iw, ih = ImageReader(item[1]).getSize()
            fig += 1
            fl += [Spacer(1, 4), RLImage(item[1], width=COL_W, height=COL_W * ih / iw),
                   Paragraph(f"Fig. {fig}. {_inline(item[2])}", S["figcap"]), Spacer(1, 4)]
            continue
        if kind == "equation":  # ("equation", latex) -> centred image + right-aligned (n)
            from reportlab.platypus import Image as RLImage
            from core import equations
            eqn += 1
            parts = [item[1]]
            png = equations.render(item[1])
            if png and equations.size_pt(png)[0] > COL_W - 34 and r"\qquad" in item[1]:
                parts = [x.strip(" ,") for x in item[1].split(r"\qquad") if x.strip(" ,")]   # stack long pairs
            imgs = []
            for part in parts:
                f = equations.render(part)
                if f:
                    w, h = equations.size_pt(f)
                    k = min(1.0, (COL_W - 34) / w)
                    imgs.append(RLImage(f, width=w * k, height=h * k))
            if imgs:
                cell = imgs[0] if len(imgs) == 1 else Table([[i] for i in imgs], colWidths=[COL_W - 30],
                                                            style=[("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                                                   ("TOPPADDING", (0, 0), (-1, -1), 1),
                                                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 1)])
                t = Table([[cell, Paragraph(f"({eqn})", S["eqnum"])]], colWidths=[COL_W - 30, 30])
                t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER"),
                                       ("ALIGN", (1, 0), (1, 0), "RIGHT"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                       ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 3),
                                       ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
                fl.append(t)
            continue
        if kind == "algorithm":  # ("algorithm", title, [lines])
            alg += 1
            rows = [[Paragraph(f"<b>Algorithm {alg}:</b> {_inline(item[1])}", S["cell"])]]
            rows += [[Paragraph(f"{i}: {_inline(line)}", S["cell"])] for i, line in enumerate(item[2], 1)]
            t = Table(rows, colWidths=[COL_W])
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                                   ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 1),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
            fl += [Spacer(1, 4), t, Spacer(1, 6)]
            continue
        if kind == "section":
            sub = 0
            fl.append(Paragraph(f"{ROMAN[sec]}. {small_caps(item[1])}", S["h1"]))
            sec += 1
        elif kind == "subsection":
            fl.append(Paragraph(f"{chr(65 + sub)}. {escape(item[1])}", S["h2"]))
            sub += 1
        elif kind == "p":
            fl.append(Paragraph(_inline(item[1]), S["body"]))
        elif kind == "note":
            fl.append(Paragraph(_inline(item[1]), S["note"]))
        elif kind == "table":
            caption, rows = item[1], item[2]
            fl.append(Paragraph(f"T<font size=6.5>ABLE</font> {ROMAN[tab]}<br/>{small_caps(caption, 8, 6.5)}", S["caption"]))
            tab += 1
            rows = [[str(c).replace(" ± ", "\u00a0±\u00a0") for c in r] for r in rows]
            data = [[Paragraph(_inline(c), S["cell"]) for c in r] for r in rows]
            widths = _col_widths(rows, COL_W)
            t = Table(data, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                                   ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                                   ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
            fl += [t, Spacer(1, 6)]
    if paper.get("references"):
        fl.append(Paragraph(small_caps("References"), S["h1"]))
        for r in paper["references"]:
            fl.append(Paragraph(_inline(r), S["ref"]))
    return fl


def _page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.drawCentredString(PAGE_W / 2, M_BOTTOM / 2, str(doc.page))
    canvas.restoreState()


def build_pdf(paper: dict) -> bytes:
    header = _header_flowables(paper)
    header_h = sum(f.wrap(TEXT_W, PAGE_H)[1] + getattr(f, "spaceBefore", 0) + getattr(getattr(f, "style", None), "spaceAfter", 0)
                   for f in header) + 8
    col_h_first = PAGE_H - M_TOP - M_BOTTOM - header_h
    col_h = PAGE_H - M_TOP - M_BOTTOM
    first = PageTemplate("first", frames=[
        Frame(M_SIDE, PAGE_H - M_TOP - header_h, TEXT_W, header_h, id="head", leftPadding=0, rightPadding=0,
              topPadding=0, bottomPadding=0),
        Frame(M_SIDE, M_BOTTOM, COL_W, col_h_first, id="c1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(M_SIDE + COL_W + GAP, M_BOTTOM, COL_W, col_h_first, id="c2", leftPadding=0, rightPadding=0, topPadding=0,
              bottomPadding=0),
    ], onPage=_page_number)
    rest = PageTemplate("rest", frames=[
        Frame(M_SIDE, M_BOTTOM, COL_W, col_h, id="r1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(M_SIDE + COL_W + GAP, M_BOTTOM, COL_W, col_h, id="r2", leftPadding=0, rightPadding=0, topPadding=0,
              bottomPadding=0),
    ], onPage=_page_number)
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=LETTER, title=paper["title"], author="ShodhMitra",
                          leftMargin=M_SIDE, rightMargin=M_SIDE, topMargin=M_TOP, bottomMargin=M_BOTTOM)
    doc.addPageTemplates([first, rest])
    from reportlab.platypus import FrameBreak
    story = header + [FrameBreak(), NextPageTemplate("rest")] + _body_flowables(paper)
    doc.build(story)
    return buf.getvalue()


def count_pages(pdf_bytes: bytes) -> int:
    import pymupdf
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as d:
        return d.page_count


# ------------------------------------------------------------------ DOCX

def build_docx(paper: dict, path: Path) -> Path:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Pt(612), Pt(792)
    sec.top_margin, sec.bottom_margin = Pt(50), Pt(72)
    sec.left_margin = sec.right_margin = Pt(49)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(0)

    def para(text="", size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False, caps=False, indent=True,
             before=0, after=0):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        if indent:
            p.paragraph_format.first_line_indent = Pt(10)
        if text:
            r = p.add_run(text)
            r.font.size, r.bold, r.italic, r.font.small_caps = Pt(size), bold, italic, caps
        return p

    para(paper["title"], 24, WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=4)
    if paper.get("subtitle"):
        para(paper["subtitle"], 11, WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=8)
    authors = (paper.get("authors") or [])[:6]
    for start in range(0, len(authors), 3):
        group = authors[start:start + 3]
        t = doc.add_table(rows=1, cols=len(group))
        for cell, a in zip(t.rows[0].cells, group):
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell.paragraphs[0].add_run(a.get("name", "")).font.size = Pt(11)
            for k in ("dept", "org", "city", "email"):
                if not a.get(k):
                    continue
                p = cell.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(a[k])
                r.font.size, r.italic = Pt(10), k in ("dept", "org")
        para(indent=False, after=6)
    # two-column section
    new = doc.add_section(WD_SECTION.CONTINUOUS)
    cols = new._sectPr.xpath("./w:cols")
    c = cols[0] if cols else OxmlElement("w:cols")
    c.set(qn("w:num"), "2")
    c.set(qn("w:space"), str(int(14.4 * 20)))
    if not cols:
        new._sectPr.append(c)

    p = para(indent=True, before=8, after=6)
    r = p.add_run("Abstract—")
    r.italic, r.bold, r.font.size = True, True, Pt(9)
    r = p.add_run(re.sub(r"[*_]", "", paper["abstract"]))
    r.bold, r.font.size = True, Pt(9)
    if paper.get("index_terms"):
        p = para(indent=True, after=6)
        r = p.add_run("Index Terms—")
        r.italic, r.bold, r.font.size = True, True, Pt(9)
        r = p.add_run(", ".join(paper["index_terms"]))
        r.bold, r.font.size = True, Pt(9)
    secn = sub = tab = fig = eqn = alg = 0
    for item in paper["body"]:
        kind = item[0]
        if kind == "figure":
            from docx.shared import Inches
            fig += 1
            doc.add_picture(item[1], width=Inches(3.3))
            para(f"Fig. {fig}. {item[2]}", 8, indent=False, after=4)
            continue
        if kind == "equation":
            from docx.shared import Inches
            from core import equations
            png = equations.render(item[1])
            eqn += 1
            if png:
                w, _ = equations.size_pt(png)
                parts = [item[1]]
                if w > 200 and r"\qquad" in item[1]:
                    parts = [x.strip(" ,") for x in item[1].split(r"\qquad") if x.strip(" ,")]
                for j, part in enumerate(parts):
                    f = equations.render(part)
                    if not f:
                        continue
                    pw, _ = equations.size_pt(f)
                    p = para(indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3)
                    p.add_run().add_picture(f, width=Inches(min(2.8, pw / 72)))
                    if j == len(parts) - 1:
                        p.add_run(f"   ({eqn})").font.size = Pt(10)
            continue
        if kind == "algorithm":
            alg += 1
            p = para(indent=False, before=4)
            r = p.add_run(f"Algorithm {alg}: "); r.bold, r.font.size = True, Pt(8)
            p.add_run(item[1]).font.size = Pt(8)
            for i, line in enumerate(item[2], 1):
                para(f"{i}: {line}", 8, WD_ALIGN_PARAGRAPH.LEFT, indent=False)
            para(indent=False, after=4)
            continue
        if kind == "section":
            sub = 0
            para(f"{ROMAN[secn]}. {item[1]}", 10, WD_ALIGN_PARAGRAPH.CENTER, caps=True, indent=False, before=8, after=4)
            secn += 1
        elif kind == "subsection":
            para(f"{chr(65 + sub)}. {item[1]}", 10, WD_ALIGN_PARAGRAPH.LEFT, italic=True, indent=False, before=5, after=2)
            sub += 1
        elif kind == "p":
            para(re.sub(r"\*\*|(?<![\w])_|_(?![\w])", "", item[1]))
        elif kind == "note":
            para(item[1], 8, italic=True, indent=False, before=4, after=4)
        elif kind == "table":
            para(f"TABLE {ROMAN[tab]}", 8, WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=6)
            para(item[1], 8, WD_ALIGN_PARAGRAPH.CENTER, caps=True, indent=False, after=3)
            tab += 1
            rows = item[2]
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for i, row in enumerate(rows):
                for j, val in enumerate(row):
                    cell = t.cell(i, j)
                    cell.text = str(val)
                    for pp in cell.paragraphs:
                        for rr in pp.runs:
                            rr.font.size, rr.bold = Pt(7.5), i == 0
    if paper.get("references"):
        para("References", 10, WD_ALIGN_PARAGRAPH.CENTER, caps=True, indent=False, before=8, after=4)
        for ref in paper["references"]:
            p = para(ref, 8, indent=False)
            p.paragraph_format.left_indent = Pt(14)
            p.paragraph_format.first_line_indent = Pt(-14)
    doc.save(path)
    return path
