"""Internal end-to-end evaluation of ShodhMitra (no internet, no API key needed).

Runs the whole pipeline on the topic "AI-generated image detection" with:
  * fake paper APIs that return a realistic corpus, including the off-topic papers a reviewer
    flagged (weed detection, clinical decision support, FakeCatcher video deepfakes) and near-misses,
    duplicates across databases, an out-of-range year and a record without an abstract;
  * fake open-access PDFs and one user upload;
  * a simulated LLM that also makes deliberate mistakes (see sim_llm.py).
Then it checks the results and the generated IEEE report against every reviewer point and
writes a pass/fail checklist. A second run screens and analyses 100 papers in depth.

Usage:  python tests/e2e/run_review.py [output_dir]      (add --quick to skip the 100-paper run)
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["SHODHMITRA_DATA_DIR"] = tempfile.mkdtemp(prefix="shodhmitra_e2e_")
os.environ["MOCK_LLM"] = "1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

import corpus as C  # noqa: E402
import sim_llm  # noqa: E402
from core import auth, db, grounding, ieee_doc, mock_llm  # noqa: E402
from sources import arxiv_client, huggingface, openalex, pubmed, semantic_scholar  # noqa: E402
from sources.common import paper  # noqa: E402

TOPIC = "AI-generated image detection"
YEARS = (2019, 2025)
mock_llm.mock_answer = sim_llm.answer  # route every LLM call through the simulator


# ---------------------------------------------------------------- fixtures
def make_pdf(path: Path, r: dict, extra: list[str] | None = None) -> bytes:
    import textwrap
    c = canvas.Canvas(str(path), pagesize=A4)
    lines = [r["title"], "", "Abstract"] + re.split(r"(?<=\.)\s+", r["abstract"]) + [""] + \
        ["1. Introduction", "Synthetic image detection is an active research area in image forensics."] + \
        ["", "5. Discussion"] + (r.get("body") or []) + (extra or [])
    y = 800
    for line in lines:
        for piece in textwrap.wrap(line, 95) or [""]:
            c.drawString(40, y, piece)
            y -= 16
            if y < 60:
                c.showPage()
                y = 800
    c.showPage()
    c.save()
    return path.read_bytes()


def install_fakes(records: list[dict], scale: bool) -> None:
    by_key = {r["key"]: r for r in records}
    sim_llm.RECORDS.clear()
    sim_llm.RECORDS.update({paper(title=r["title"])["title"]: r for r in records})
    words = lambda t: set(re.findall(r"[a-z]+", t.lower()))

    def make_source(idx: int, name: str):
        def search(q, limit=15, year_from=None, year_to=None):
            qw = words(q)
            ranked = sorted(records, key=lambda r: (-len(qw & words(r["title"] + " " + r["abstract"])),
                                                     hashlib.md5((r["key"] + q + name).encode()).hexdigest()))
            if scale:
                ranked = ranked[idx * 40: idx * 40 + limit] + ranked[:10]
            else:
                ranked = [r for k, r in enumerate(ranked) if (k + idx) % 4 != 0][:limit]  # overlapping subsets
            out = []
            for r in ranked:
                title = r["title"].upper() if (name == "PubMed" and r["key"] == "lasted") else r["title"]  # dup with other case
                out.append(paper(title=title, authors=r["authors"], year=r["year"], venue=r["venue"],
                                 doi=f"10.0000/fixture.{r['key']}" if name != "arXiv" else "",
                                 abstract=r["abstract"], citations=(hash(r["key"]) % 400), source=name,
                                 pdf_url=f"fixture://{r['key']}" if r["oa"] and r.get("body") else "",
                                 is_open_access=bool(r["oa"])))
            return out
        return search

    from agents import reader_agent, search_agent
    fakes = {}
    for i, (mod, name) in enumerate(((openalex, "OpenAlex"), (semantic_scholar, "Semantic Scholar"),
                                     (arxiv_client, "arXiv"), (pubmed, "PubMed"))):
        mod.search = make_source(i, name)
        fakes[name] = mod.search
    search_agent.SOURCES = fakes
    huggingface.search_datasets = lambda q, limit=5: C.DATASETS[:limit]
    openalex.search_datasets = lambda q, limit=5: []

    def fake_download(url: str, dest: Path) -> bool:
        r = by_key.get(url.replace("fixture://", ""))
        if not r:
            return False
        make_pdf(dest, r)
        return True
    reader_agent._download = fake_download


def new_project(deep: int) -> int:
    user = auth.login("evaluator", "secret123") or (auth.register("evaluator", "secret123") and auth.login("evaluator", "secret123"))
    return db.execute("""INSERT INTO projects (user_id, topic, objectives, domain, year_from, year_to, deep_papers, created_at, updated_at)
                         VALUES (?,?,?,?,?,?,?,?,?)""",
                      (user["id"], TOPIC, "Find gaps in detecting AI-generated still images", "Computer science / AI",
                       YEARS[0], YEARS[1], deep, db.now(), db.now()))


# ---------------------------------------------------------------- report capture
CAPTURED: list[dict] = []
_orig_build_pdf = ieee_doc.build_pdf


def _capture(paper_dict):
    CAPTURED.append(paper_dict)
    return _orig_build_pdf(paper_dict)


ieee_doc.build_pdf = _capture


def stamp_copy(src, dst: Path) -> None:
    """Copy a report and mark every page as an internal test output."""
    import pymupdf
    with pymupdf.open(src) as d:
        for pg in d:
            pg.insert_text((54, 30), "INTERNAL TEST RUN - synthetic test abstracts - not for submission or citation",
                           fontsize=8, color=(0.8, 0, 0))
        d.save(str(dst))


def _letter(path) -> bool:
    import pymupdf
    with pymupdf.open(path) as d:
        return round(d[0].rect.width) == 612 and round(d[0].rect.height) == 792


def report_text(paper_dict: dict) -> tuple[str, list[str]]:
    """Body text in reading order, and the list of section names."""
    parts, sections = [paper_dict["title"], paper_dict["abstract"]], []
    for b in paper_dict["body"]:
        if b[0] == "section":
            sections.append(b[1])
        if b[0] == "table":
            parts.append(b[1] + " " + " ".join(" ".join(row) for row in b[2]))
        else:
            parts.append(b[1])
    return " ".join(parts), sections


# ---------------------------------------------------------------- checks
class Checklist:
    def __init__(self):
        self.items: list[tuple[str, str, bool, str]] = []

    def add(self, area: str, name: str, ok: bool, detail: str = "") -> None:
        self.items.append((area, name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + f"[{area}] {name}" + (f"  ({detail})" if detail else ""))

    @property
    def failed(self):
        return [i for i in self.items if not i[2]]


def run_main(out: Path, ck: Checklist) -> int:
    from agents import report_agent, reader_agent, screening_agent, solution_agent
    from agents.analysis_agent import cards
    from agents.gap_agent import all_gaps
    from graph import workflow

    records = C.CORPUS
    install_fakes(records, scale=False)
    pid = new_project(deep=20)
    t0 = time.time()
    workflow.run(pid, "planning", "screening")
    rows = db.papers(pid)
    label = {r["title"].lower(): r for r in records}
    lab = lambda row: label.get(row["title"].lower(), {})
    pr = db.prisma(pid)

    # --- reviewer point 1: irrelevant references
    off = [r for r in rows if lab(r).get("label") == "offtopic"]
    ck.add("Irrelevant references", "All off-topic records found by the search are excluded at screening",
           off and all(r["screen_status"] == "excluded" for r in off),
           f"{len(off)} off-topic records: " + ", ".join(f"{lab(r)['key']}={r['screen_reason'][:2]}" for r in off))
    fc = next((r for r in rows if lab(r).get("key") == "fakecatcher"), None)
    ck.add("Irrelevant references", "FakeCatcher (video deepfakes) excluded even though screening pass 1 wrongly included it",
           fc and fc["screen_status"] == "excluded", fc and fc["screen_reason"])
    ck.add("Irrelevant references", "Every screening decision has a stored reason",
           all(r["screen_reason"] for r in rows), f"{sum(1 for r in rows if r['screen_reason'])}/{len(rows)}")
    old = next((r for r in rows if lab(r).get("key") == "mccloskey"), None)
    ck.add("Irrelevant references", "Out-of-range year removed by rule E2", old and old["screen_reason"].startswith("E2"),
           old and old["screen_reason"])
    noabs = next((r for r in rows if lab(r).get("key") == "noabs"), None)
    ck.add("Irrelevant references", "Record without abstract removed by rule E3", noabs and noabs["screen_reason"].startswith("E3"),
           noabs and noabs["screen_reason"])
    gi = next((r for r in rows if lab(r).get("key") == "genimage"), None)
    ck.add("Irrelevant references", "Record the model skipped in pass 1 is still decided (tie-break)",
           gi and gi["screen_status"] == "included" and gi["screen_reason"].startswith("Tie-break"), gi and gi["screen_reason"])
    ck.add("Methodology", "Two independent screening passes with Cohen's kappa recorded",
           pr.get("screen_kappa") is not None and pr.get("screen_conflicts", 0) >= 3,
           f"kappa={pr.get('screen_kappa')}, agreement={pr.get('screen_agreement')}, conflicts={pr.get('screen_conflicts')}")

    # user uploads one paywalled selected paper
    need = db.papers(pid, "needs_upload=1")
    ck.add("Workflow", "Paywalled selected papers are flagged for upload", len(need) > 0, f"{len(need)} flagged")
    if need:
        r = lab(need[0]) or {"title": need[0]["title"], "abstract": need[0]["abstract"] or ""}
        data = make_pdf(Path(tempfile.mkdtemp()) / "up.pdf", r,
                        ["A limitation is that the detector has not been evaluated on images that were resized or compressed after sharing.",
                         "The detector relies on generator families seen in training and its accuracy drops on unseen generators."])
        reader_agent.save_upload(pid, "upload.pdf", data, paper_id=need[0]["id"])

    workflow.run(pid, "reader", "validation")
    pr = db.prisma(pid)
    rows = db.papers(pid)
    cs = cards(pid)
    gaps = all_gaps(pid)
    rec = next((g for g in gaps if g["recommended"]), gaps[0] if gaps else None)
    if rec:
        solution_agent.run(pid, rec["id"])
        db.execute("UPDATE projects SET chosen_gap_id=? WHERE id=?", (rec["id"], pid))
    sim_llm.EXCLUDED_IDS[:] = [r["id"] for r in rows if lab(r).get("key") == "fakecatcher"]

    # --- reviewer point 2: reproducible methodology (PRISMA numbers add up)
    sel = [r for r in rows if r["selected"]]
    checks = [
        ("identified - duplicates = unique", pr["identified_total"] - pr["duplicates_removed"] == pr["unique_records"]),
        ("unique = records stored", pr["unique_records"] == len(rows)),
        ("excluded + eligible = screened", pr["excluded_total"] + pr["included"] == pr["screened"] == len(rows)),
        ("sum of exclusion reasons = excluded", sum(pr["excluded_by_reason"].values()) == pr["excluded_total"]),
        ("selected + not selected (cap) = eligible", pr["selected"] + pr["not_selected_cap"] == pr["included"]),
        ("full + abstract + failed = selected", pr["full_text"] + pr["abstract_only"] + pr.get("read_failed", 0) == len(sel)),
        ("analysed = cards = selected readable", pr["analysed"] == len(cs) == pr["full_text"] + pr["abstract_only"]),
    ]
    for name, ok in checks:
        ck.add("Methodology", "PRISMA count check: " + name, ok)
    ck.add("Methodology", "No off-topic paper selected or analysed",
           not any(lab(r).get("label") == "offtopic" for r in sel) and
           not any(lab(db.query_one("SELECT * FROM papers WHERE id=?", (c["paper_id"],))).get("label") == "offtopic" for c in cs))

    # --- reviewer point 3/4: gaps justified, prior methods, novelty
    ck.add("Gaps", "Hallucinated gap with an invented quote is dropped",
           gaps and not any("Quantum" in g["title"] for g in gaps), f"{len(gaps)} gaps kept")
    ck.add("Gaps", "Every kept gap has verified evidence", gaps and all(
        g["evidence"] and all(grounding.verify(e["paper_id"], e["quote"])["found"] for e in g["evidence"]) for g in gaps))
    ck.add("Gaps", "Every kept gap names prior methods and what they leave unsolved",
           gaps and all(g["solution"].get("prior_attempts") for g in gaps))
    ck.add("Gaps", "Invalid paper ids in prior attempts are dropped",
           all(x["paper_id"] != 99999 for g in gaps for x in g["solution"].get("prior_attempts", [])))
    ck.add("Gaps", "Every kept gap has a novelty statement and a justification",
           gaps and all(g["solution"].get("novelty") and "independent paper" in g["solution"].get("justification", "") for g in gaps))
    rk = next((c for c in cs if sim_llm.PARAPHRASED and c["title"].startswith(sim_llm.PARAPHRASED[0][:50])), None)
    ck.add("Anti-hallucination", "Paraphrased (non-verbatim) quote from the model is marked unverified",
           rk is not None and not rk["card"]["results"]["verified"] and not rk["card"]["results"]["quote"],
           rk["title"][:50] if rk else "paper not found")

    # --- report
    results = {}
    for pages in (4, 6, 8):
        CAPTURED.clear()
        path = report_agent.run(pid, "pdf", pages, "", report_agent.parse_authors(
            "Evaluation Author | Dept. of CSE | Test University | Delhi, India | eval@example.org"))
        results[pages] = (path, CAPTURED[-1], ieee_doc.count_pages(Path(path).read_bytes()))
    docx = report_agent.run(pid, "docx", 6, "", [])
    for pages, (path, pd, n) in results.items():
        ck.add("Report format", f"{pages}-page request fits (got {n})", n <= pages and n >= max(2, pages - 2))
        ck.add("Report format", f"{pages}-page version is two-column US Letter",
               all(isinstance(b, tuple) for b in pd["body"]) and _letter(path))
    ck.add("Report format", "DOCX version generated", Path(docx).exists())
    path6, paper6, _ = results[8]
    text, sections = report_text(paper6)
    flat = re.sub(r"\s+", " ", text)

    ck.add("Systematic review", "Title and abstract say it is a systematic review",
           "systematic" in paper6["title"].lower() and "systematic" in paper6["abstract"].lower() and "PRISMA" in paper6["abstract"])
    for sec in ("Review Methodology", "Taxonomy of Existing Approaches", "Comparative Analysis", "Identified Research Gaps",
                "Research Agenda and Evaluation Protocol", "Threats to Validity", "Conclusion"):
        ck.add("Systematic review", f"Section present: {sec}", sec in sections)
    ck.add("Systematic review", "Research questions and contributions stated", "RQ1:" in flat and "The contributions of this review are" in flat)

    ck.add("Methodology", "Report states search date, year range and every database",
           pr["search_date"] in flat and f"{YEARS[0]} to {YEARS[1]}" in flat and all(d in flat for d in pr["databases"]))
    ck.add("Methodology", "Report quotes every exact search query", all(f"“{q}”" in flat for q in pr["queries"]))
    plan = db.get_project(pid)["plan"]
    ck.add("Methodology", "Report lists all inclusion and exclusion criteria",
           all(c[1:40].lower() in flat.lower() for c in plan["inclusion_criteria"] + plan["exclusion_criteria"]))
    table = next((b for b in paper6["body"] if b[0] == "table" and "PRISMA" in b[1]), None)
    ck.add("Methodology", "PRISMA table numbers match the stored counts",
           table and table[2][1][1] == str(pr["identified_total"]) and [r for r in table[2] if r[0].startswith("Selected")][0][1] == str(pr["selected"]),
           table and "; ".join(f"{a}={b}" for a, b in table[2][1:]))
    ck.add("Methodology", "Report explains why only some eligible papers were analysed (cap) and reports kappa",
           ("review-size limit" in flat or pr["not_selected_cap"] == 0) and "kappa" in flat)

    names_ok = {n: bool(re.search(rf"{re.escape(n)}[^.]*but ", flat)) for n in C.PRIOR_NAMES}
    ck.add("Novelty", "Report states what LASTED, ImagiNet and Bi-LORA fail to solve", all(names_ok.values()), str(names_ok))
    ck.add("Novelty", "Report has a novelty statement for each gap shown", flat.count("Novelty of addressing this gap") >=
           min(len(gaps), sum(1 for b in paper6["body"] if b[0] == "subsection" and any(b[1] == g["title"] for g in gaps))))

    ck.add("Experimental validation", "Evaluation protocol with datasets, baselines and metrics is proposed",
           "Datasets:" in flat and "Baselines:" in flat and "Metrics:" in flat)
    ck.add("Experimental validation", "Report is honest that no experiment was run",
           "does not itself execute" in flat and "No experimental validation" in flat)

    # citations and references
    by_id = {r["id"]: r for r in rows}
    refs = paper6["references"]
    analysed_titles = {c["title"] for c in cs}
    ck.add("References", "Excluded paper (FakeCatcher) cited by the writer is NOT in the references",
           not any("FakeCatcher" in x for x in refs))
    ck.add("References", "Non-existent paper id [99999] removed from the text", "[99999]" not in flat and "99999" not in flat)
    ck.add("References", "Every reference is an analysed, screened-in paper",
           all(any(t[:50] in x for t in analysed_titles) for x in refs), f"{len(refs)} references")
    ck.add("References", "No off-topic paper in the references",
           not any(any(r["title"][:40] in x for x in refs) for r in rows if lab(r).get("label") == "offtopic"))
    seq = []
    for m in re.finditer(r"\[(\d+)\]", flat):
        n = int(m.group(1))
        if n not in seq:
            seq.append(n)
    ck.add("References", "Citations numbered in order of first appearance and every reference cited",
           seq == list(range(1, len(refs) + 1)), f"first-appearance order {seq[:12]}…")
    quotes = re.findall(r"“([^”]{30,})”", flat)
    ev_quotes = {e["quote"] for g in gaps for e in g["evidence"]}
    ck.add("Anti-hallucination", "Every quotation in the report is a verified quote from a paper",
           all(q in ev_quotes or q in pr["queries"] or q in {g["title"] for g in gaps} for q in quotes), f"{len(quotes)} quotations")

    stamp_copy(results[8][0], out / "sample_report_8_pages.pdf")
    stamp_copy(results[4][0], out / "sample_report_4_pages.pdf")
    ck.add("Workflow", "Main run finished", True, f"{time.time() - t0:.0f}s, {len(rows)} records, {len(cs)} analysed, {len(gaps)} gaps")
    return pid


def run_scale(ck: Checklist, out: Path) -> None:
    from agents import report_agent
    from agents.analysis_agent import cards
    from graph import workflow
    records = C.CORPUS + C.synthetic_relevant(150) + C.offtopic_extra(30)
    install_fakes(records, scale=True)
    pid = new_project(deep=100)
    t0 = time.time()
    workflow.run(pid, "planning", "validation")
    pr = db.prisma(pid)
    rows = db.papers(pid)
    label = {r["title"].lower(): r for r in records}
    sel = [r for r in rows if r["selected"]]
    ck.add("100 papers", "100 papers selected for in-depth reading", len(sel) == 100,
           f"{pr['unique_records']} unique, {pr['excluded_total']} excluded, {pr['included']} eligible")
    ck.add("100 papers", "100 papers analysed", len(cards(pid)) == 100, f"{len(cards(pid))}")
    offr = [r for r in rows if label.get(r["title"].lower(), {}).get("label") == "offtopic"]
    ck.add("100 papers", "Every off-topic record found is excluded", offr and all(r["screen_status"] == "excluded" for r in offr),
           f"{len(offr)} off-topic records")
    ck.add("100 papers", "No off-topic paper among the 100",
           not any(label.get(r["title"].lower(), {}).get("label") == "offtopic" for r in sel))
    ck.add("100 papers", "PRISMA counts add up",
           pr["excluded_total"] + pr["included"] == pr["screened"] == len(rows) and
           pr["selected"] + pr["not_selected_cap"] == pr["included"])
    CAPTURED.clear()
    path = report_agent.run(pid, "pdf", 8, "", [])
    n = ieee_doc.count_pages(Path(path).read_bytes())
    stamp_copy(path, out / "sample_report_100_papers_8_pages.pdf")
    ck.add("100 papers", "8-page report from 100 papers fits the page limit", n <= 8, f"{n} pages, {len(CAPTURED[-1]['references'])} refs")
    ck.add("100 papers", "Run time", True, f"{time.time() - t0:.0f}s with the simulated LLM")


def run_ui(pid: int, ck: Checklist) -> None:
    from streamlit.testing.v1 import AppTest
    uid = db.query_one("SELECT user_id FROM projects WHERE id=?", (pid,))["user_id"]
    tpl = ("import sys; sys.path.insert(0, %r)\nimport importlib, streamlit as st\nfrom views import ui\nui.inject_css()\n"
           "st.session_state.setdefault('pages', {k: k for k in ['dashboard','papers','gaps','chat','files']})\n"
           "importlib.import_module('views.PG').render()\n") % str(ROOT)
    bad = []
    for pg in ["dashboard_page", "papers_page", "gaps_page", "chat_page", "uploads_page", "files_page", "insights_page",
               "activity_page", "projects_page", "settings_page"]:
        at = AppTest.from_string(tpl.replace("PG", pg), default_timeout=90)
        at.session_state["user"] = {"id": uid, "username": "evaluator"}
        at.session_state["project_id"] = pid
        at.run()
        if at.exception:
            bad.append(f"{pg}: {at.exception[0].value[:80]}")
    ck.add("Interface", "All 10 pages open without errors on the test project", not bad, "; ".join(bad))


def write_checklist(ck: Checklist, out: Path) -> None:
    lines = ["# ShodhMitra internal end-to-end evaluation", "",
             f"Topic: {TOPIC} ({YEARS[0]}-{YEARS[1]}). Simulated paper APIs and simulated LLM with injected mistakes; "
             "abstracts in the test corpus are synthetic.", "",
             f"**Result: {len(ck.items) - len(ck.failed)} of {len(ck.items)} checks passed.**", "",
             "| Area | Check | Result | Detail |", "|---|---|---|---|"]
    for area, name, ok, detail in ck.items:
        lines.append(f"| {area} | {name} | {'PASS' if ok else 'FAIL'} | {str(detail).replace('|', '/')[:160]} |")
    (out / "evaluation_checklist.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0] if args else "e2e_output").resolve()
    out.mkdir(parents=True, exist_ok=True)
    ck = Checklist()
    pid = run_main(out, ck)
    if "--no-ui" not in sys.argv:
        run_ui(pid, ck)
    if "--quick" not in sys.argv:
        run_scale(ck, out)
    write_checklist(ck, out)
    print(f"\n{len(ck.items) - len(ck.failed)}/{len(ck.items)} checks passed. Output in {out}")
    return 1 if ck.failed else 0


if __name__ == "__main__":
    sys.exit(main())
