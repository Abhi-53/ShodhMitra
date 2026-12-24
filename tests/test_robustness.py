"""Robustness tests: LLM fallback, JSON repair, search de-duplication and failing sources."""
from core import config, db, llm
from sources.common import paper


def test_llm_falls_back_to_next_provider(monkeypatch):
    calls = []

    class Boom:
        def invoke(self, msgs):
            calls.append("gemini")
            raise RuntimeError("404 models/gemini-x is not found")

    class Ok:
        def invoke(self, msgs):
            calls.append("groq")
            return type("R", (), {"content": '{"ok": true}'})()

    monkeypatch.setattr(config, "MOCK_LLM", False)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "k")
    monkeypatch.setattr(config, "GROQ_API_KEY", "k")
    monkeypatch.setattr(llm, "_model", lambda name: Ok() if name == "groq" else Boom())
    monkeypatch.setattr(llm, "_wait_for_slot", lambda: None)
    assert llm.complete_json("sys-fallback-test", "prompt-unique-1") == {"ok": True}
    assert calls[-1] == "groq" and "gemini" in calls


def test_llm_all_fail_gives_clear_error(monkeypatch):
    class Bad:
        def invoke(self, msgs):
            raise RuntimeError("API key not valid. Please pass a valid API key.")

    monkeypatch.setattr(config, "MOCK_LLM", False)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "k")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(llm, "_model", lambda name: Bad())
    monkeypatch.setattr(llm, "_wait_for_slot", lambda: None)
    try:
        llm.complete("sys-x", "prompt-unique-2")
        assert False, "should raise"
    except llm.LLMUnavailable as exc:
        assert "not valid" in str(exc)


def test_search_dedupes_and_survives_failing_source(monkeypatch):
    from agents import search_agent

    def good(q, limit=15, year_from=None, year_to=None):
        return [paper(title="Same Paper Title", doi="10.1/abc", source="A", abstract="x"),
                paper(title="Another paper", source="A")]

    def dup(q, limit=15, year_from=None, year_to=None):
        return [paper(title="Same paper title!", doi="10.1/ABC", source="B", pdf_url="http://x.pdf", is_open_access=True)]

    def broken(q, limit=15, year_from=None, year_to=None):
        raise ConnectionError("offline")

    monkeypatch.setattr(search_agent, "SOURCES", {"A": good, "B": dup, "C": broken})
    uid = db.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?,?,?)", ("dedupe", "x", db.now()))
    pid = db.execute("INSERT INTO projects (user_id, topic, plan_json, created_at, updated_at) VALUES (?,?,?,?,?)",
                     (uid, "t", '{"queries": ["q"]}', db.now(), db.now()))
    out = search_agent.run(pid)
    assert out["added"] == 2 and "C" in out["errors"]
    merged = db.query_one("SELECT * FROM papers WHERE project_id=? AND doi='10.1/abc'", (pid,))
    assert merged["is_open_access"] == 1 and "B" in merged["source"]
