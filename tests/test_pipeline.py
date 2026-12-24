"""End-to-end test of the full agent pipeline with the offline mock LLM and fake sources."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from core import auth, db, grounding
from sources import arxiv_client, openalex, pubmed, semantic_scholar, huggingface
from sources.common import paper

SENTENCES = [
    "We propose a transformer based detector for fake news that combines text and social context features.",
    "Experiments on the LIAR dataset show an accuracy of 74 percent which improves on the previous baseline.",
    "A key limitation of our study is that the model was only evaluated on English language news articles.",
    "Future work should extend the approach to low resource languages and to multimodal posts with images.",
    "The main problem addressed is the rapid spread of misinformation on social media platforms worldwide.",
]


def make_pdf(path: Path, title: str) -> bytes:
    c = canvas.Canvas(str(path), pagesize=A4)
    for page in range(2):
        y = 800
        c.drawString(50, y, title)
        for s in SENTENCES:
            y -= 30
            c.drawString(40, y, s[:95])
            y -= 14
            c.drawString(40, y, s[95:])
        c.showPage()
    c.save()
    return path.read_bytes()


def fake_search(name):
    def fn(q, limit=15, year_from=None, year_to=None):
        return [paper(title=f"{name} study {i} on fake news detection", authors="Asha Rao, Ben Li", year=2020 + i,
                      venue="Journal of AI" if i else "arXiv", doi=f"10.1/{name}{i}", abstract=" ".join(SENTENCES),
                      citations=10 * i, source=name, is_open_access=False) for i in range(3)]
    return fn


def test_full_pipeline(monkeypatch, tmp_path):
    for mod, name in ((openalex, "OpenAlex"), (semantic_scholar, "S2"), (arxiv_client, "arXiv"), (pubmed, "PubMed")):
        monkeypatch.setattr(mod, "search", fake_search(name))
    from agents import search_agent
    monkeypatch.setattr(search_agent, "SOURCES", {"OpenAlex": openalex.search, "S2": semantic_scholar.search,
                                                  "arXiv": arxiv_client.search, "PubMed": pubmed.search})
    monkeypatch.setattr(huggingface, "search_datasets", lambda q, limit=5: [{"name": "liar", "url": "u", "source": "Hugging Face"}])
    monkeypatch.setattr(openalex, "search_datasets", lambda q, limit=5: [])

    ok, _ = auth.register("tester", "secret123")
    assert ok
    user = auth.login("tester", "secret123")
    assert user and auth.login("tester", "wrong") is None

    pid = db.execute("INSERT INTO projects (user_id, topic, deep_papers, created_at, updated_at) VALUES (?,?,?,?,?)",
                     (user["id"], "fake news detection", 4, db.now(), db.now()))
    from graph import workflow
    workflow.run(pid, "planning", "screening")
    assert db.get_project(pid)["stage"] == "screened"
    rows = db.papers(pid)
    assert len(rows) == 12  # 4 sources x 3 unique titles
    assert any(r["needs_upload"] for r in rows)
    assert all(r["screen_status"] in ("included", "excluded") for r in rows)
    assert all(r["screen_reason"] for r in rows)
    pr = db.prisma(pid)
    assert pr["identified_total"] == 36 and pr["duplicates_removed"] == 24 and pr["unique_records"] == 12 and pr["queries"]
    assert pr["included"] + pr["excluded_total"] == 12
    assert len(db.papers(pid, "selected=1")) == 4

    # user uploads a PDF for a paywalled paper
    from agents import reader_agent
    target = db.papers(pid, "needs_upload=1")[0]
    data = make_pdf(tmp_path / "paper.pdf", target["title"])
    reader_agent.save_upload(pid, "paper.pdf", data, paper_id=target["id"])

    workflow.run(pid, "reader", "validation")
    from agents.gap_agent import all_gaps
    gaps = all_gaps(pid)
    assert gaps, "expected at least one verified gap"
    for g in gaps:
        assert g["evidence"] and g["feasibility"].get("label")
        for e in g["evidence"]:
            assert grounding.verify(e["paper_id"], e["quote"])["found"]

    from agents import solution_agent, gap_summary_agent, report_agent, mentor_agent, reading_agent
    sol = solution_agent.run(pid, gaps[0]["id"])
    assert sol["verdict"]["label"] and sol["disclaimer"]

    for fmt in ("pdf", "docx"):
        assert Path(gap_summary_agent.run(pid, gaps[0]["id"], fmt)).exists()
        assert Path(report_agent.run(pid, fmt, 3, "", report_agent.parse_authors("A Rao | CSE | Uni | Delhi, India | a@x.in"))).exists()
    import pymupdf
    pdfs = [f["path"] for f in db.query("SELECT path FROM files WHERE kind='report'") if f["path"].endswith(".pdf")]
    with pymupdf.open(pdfs[-1]) as d:
        assert d.page_count <= 3
        assert d[0].rect.width == 612  # US Letter, IEEE conference
        text = " ".join(pg.get_text() for pg in d).replace("\n", " ")
    assert "Systematic" in text or "systematic" in text
    assert "REVIEW METHODOLOGY" in text.upper() and "THREATS TO VALIDITY" in text.upper()
    # 6-page version carries the PRISMA table, criteria and prior-attempt contrast
    long = report_agent.run(pid, "pdf", 6, "", [])
    with pymupdf.open(long) as d:
        text6 = " ".join(pg.get_text() for pg in d).replace("\n", " ")
    assert "PRISMA" in text6 and "Eligibility" in text6.title()
    assert "fake news detection" in text6.lower()

    chat = mentor_agent.new_chat(pid)
    ans = mentor_agent.ask(pid, chat, "Which dataset should I start with?")
    assert ans["answer"]
    assert db.query_one("SELECT title FROM chats WHERE id=?", (chat,))["title"] != "New chat"
    rec = reading_agent.recommend(pid, "dataset for fake news")
    assert rec["in_project"]
