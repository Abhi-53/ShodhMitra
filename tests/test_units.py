from core import export, llm
from core.grounding import find_quote
from sources import arxiv_client, openalex
from agents.feasibility_agent import verdict_for


def test_find_quote_exact_and_fuzzy():
    pages = ["Intro text.", "Our model reaches 91% accuracy on the test set, which is strong."]
    assert find_quote("reaches 91% accuracy on the test set", pages) == {"found": True, "page": 2, "score": 100}
    assert find_quote("this sentence is not anywhere in the paper at all", pages)["found"] is False


def test_extract_json_tolerates_fences():
    assert llm.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.extract_json('Sure! {"a": [1,2]} hope this helps') == {"a": [1, 2]}


def test_openalex_abstract_rebuild():
    assert openalex._abstract({"hello": [0], "world": [1]}) == "hello world"


def test_arxiv_parse():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1234.5678v1</id>
    <title>A Test Paper</title><summary>Abstract here.</summary><published>2023-01-02T00:00:00Z</published>
    <author><name>Jane Doe</name></author></entry></feed>"""
    p = arxiv_client.parse(xml)[0]
    assert p["title"] == "A Test Paper" and p["year"] == 2023 and p["pdf_url"].endswith("/pdf/1234.5678v1")


def test_verdicts():
    assert verdict_for(80, "practical")["verdict"] == "evidence"
    assert verdict_for(80, "theoretical")["verdict"] == "theoretical"
    assert verdict_for(20, "practical")["verdict"] == "not_feasible"


def test_reference_styles():
    p = {"authors": "Asha Rao, Ben Li", "year": 2021, "title": "Fake news", "venue": "J. AI", "doi": "10.1/x"}
    assert export.format_reference(p, "IEEE", 1).startswith("[1] A. Rao, B. Li")
    assert export.format_reference(p, "APA", 1).startswith("Rao, A., Li, B. (2021)")


def test_ieee_layout_two_columns_and_numbering(tmp_path):
    from core import ieee_doc
    paper = {"title": "A Test Paper", "authors": [{"name": "A B", "dept": "CSE", "org": "U", "city": "X", "email": "e"}],
             "abstract": "Abstract text. " * 20, "index_terms": ["one", "two"],
             "body": [("section", "Introduction"), ("p", "Body text. " * 300), ("subsection", "First"),
                      ("table", "Results", [["a", "b"], ["1", "2"]]), ("section", "Conclusion"), ("p", "End.")],
             "references": ["[1] A. B, “T,” V, 2020."]}
    pdf = ieee_doc.build_pdf(paper)
    import pymupdf
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        text = d[0].get_text()
        xs = {round(b[0]) for b in d[0].get_text("blocks") if b[1] > 250}
    assert "I. I" in text and "Abstract" in text
    assert any(x > 300 for x in xs) and any(x < 100 for x in xs)  # two columns
    from docx import Document
    path = ieee_doc.build_docx(paper, tmp_path / "p.docx")
    xml = Document(path).sections[-1]._sectPr.xml
    assert 'w:num="2"' in xml


def test_parse_authors_and_citation_order():
    from agents.report_agent import Citations, parse_authors
    a = parse_authors("Asha Rao | CSE | ABC Univ | Dehradun, India | a@b.in\n\nBen | | | |")
    assert a[0]["org"] == "ABC Univ" and len(a) == 2
    c = Citations({5: {}, 9: {}})
    assert c.replace_ids("see [9] and [5, 9] and [77]") == "see [1] and [2], [1] and"


def test_screening_excludes_off_topic():
    from agents import screening_agent
    from core import auth, db
    auth.register("screener", "secret123")
    uid = auth.login("screener", "secret123")["id"]
    pid = db.execute("INSERT INTO projects (user_id, topic, deep_papers, year_from, year_to, plan_json, created_at, updated_at) "
                     "VALUES (?,?,?,?,?,?,?,?)",
                     (uid, "ai generated image detection", 2, 2020, 2025,
                      db.dumps({"research_questions": ["How are AI generated images detected?"],
                                "inclusion_criteria": ["Detects AI generated images"],
                                "exclusion_criteria": ["Medical or agricultural applications"]}), db.now(), db.now()))
    rows = [("Detecting AI generated images with frequency cues", 2023, 0.8),
            ("Generated image detection across diffusion models", 2024, 0.7),
            ("Weed detection in crop fields with CNNs", 2022, 0.1),
            ("Clinical decision support with deep learning", 2023, 0.5),
            ("Detecting generated images: an old study", 2012, 0.9)]
    for t, y, rel in rows:
        db.execute("INSERT INTO papers (project_id, title, year, abstract, score, score_parts) VALUES (?,?,?,?,?,?)",
                   (pid, t, y, t + ". Abstract text.", rel * 100, db.dumps({"relevance": rel})))
    out = screening_agent.run(pid)
    by = {r["title"]: r for r in db.papers(pid)}
    assert by["Weed detection in crop fields with CNNs"]["screen_reason"].startswith("E1")
    assert by["Detecting generated images: an old study"]["screen_reason"].startswith("E2")
    assert by["Clinical decision support with deep learning"]["screen_status"] == "excluded"
    assert out["selected"] == 2
    assert all(by[t]["selected"] for t in rows[0][:1])
    pr = db.prisma(pid)
    assert pr["excluded_total"] == 3 and pr["included"] == 2
