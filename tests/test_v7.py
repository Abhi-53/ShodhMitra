"""Unit tests for the v7 "solve the gap" workflow: dataset picker, code checks, harness, statistics,
methodology equations, PDF rendering and the number guard. All offline."""
import numpy as np
import pytest

from agents import codegen_agent, dataset_agent, methodology_agent, paper_agent, results_agent
from agents.catalog import FAMILIES
from core import equations, ieee_doc
from experiments import harness


def _fake_ranking(monkeypatch, papers):
    """papers: list of (title, dataset text). Rank = list order."""
    cards = [{"paper_id": i + 1, "title": t, "authors": "", "card": {"dataset": {"summary": d, "quote": d}}}
             for i, (t, d) in enumerate(papers)]
    monkeypatch.setattr(dataset_agent.analysis_agent, "cards", lambda pid: cards)
    monkeypatch.setattr(dataset_agent.db, "query_one", lambda *a, **k: {"abstract": ""})
    monkeypatch.setattr(dataset_agent.db, "log_activity", lambda *a, **k: None)


def _offline(url, timeout=15):
    raise OSError("offline")


def test_dataset_walks_down_the_ranking(monkeypatch):
    _fake_ranking(monkeypatch, [("Rank one", "We use electronic health records from MIMIC-III."),
                                ("Rank two", "No data described."),
                                ("Rank three", "Experiments use the Wisconsin Diagnostic Breast Cancer (WDBC) data.")])
    monkeypatch.setattr(dataset_agent, "FETCH", _offline)
    r = dataset_agent.choose(1)
    t = r["trail"]
    assert t[0]["rank"] == 1 and not t[0]["ok"] and "credentialed" in t[0]["reason"]
    assert t[1]["rank"] == 2 and not t[1]["ok"] and "does not name" in t[1]["reason"]
    d = r["dataset"]
    assert d["rank"] == 3 and d["modality"] == "tabular" and d["source"] == {"source": "sklearn", "id": "load_breast_cancer"}


def test_text_dataset_from_catalogue(monkeypatch):
    _fake_ranking(monkeypatch, [("Rank one", "Messages from a Kaggle competition."), ("Rank two", "We use the SMS Spam Collection.")])
    monkeypatch.setattr(dataset_agent, "FETCH", _offline)
    r = dataset_agent.choose(1)
    assert "API key" in r["trail"][0]["reason"]
    assert r["dataset"]["modality"] == "text" and r["dataset"]["text_column"] == "message"


def test_unknown_dataset_found_on_the_hub(monkeypatch):
    _fake_ranking(monkeypatch, [("Rank one", "We evaluate on the ToxicTweets dataset.")])
    info = {"id": "someone/ToxicTweets", "private": False, "gated": False, "tags": ["modality:text"],
            "cardData": {"dataset_info": {"features": [{"name": "tweet", "dtype": "string"},
                                                       {"name": "label", "dtype": {"class_label": {"names": {"0": "ok", "1": "toxic"}}}}],
                                          "download_size": 2_000_000}}}

    def fetch(url, timeout=15):
        if "search=" in url:
            return [{"id": "someone/ToxicTweets"}, {"id": "other/unrelated"}]
        if "openml" in url:
            raise OSError("offline")
        return info
    monkeypatch.setattr(dataset_agent, "FETCH", fetch)
    d = dataset_agent.choose(1)["dataset"]
    assert d["source"] == {"source": "hf", "id": "someone/ToxicTweets"}
    assert d["modality"] == "text" and d["text_column"] == "tweet" and d["target"] == "label"


@pytest.mark.parametrize("patch,word", [({"gated": "auto"}, "gated"), ({"private": True}, "private")])
def test_hub_rejects_gated_and_private(monkeypatch, patch, word):
    monkeypatch.setattr(dataset_agent, "FETCH", lambda url, timeout=15: {"id": "x/y", "private": False, "gated": False, **patch})
    ok, why, _ = dataset_agent.hf_check("x/y")
    assert not ok and word in why


def test_static_check_catches_contract_and_unsafe_code():
    good = codegen_agent.template_code({"family": "tabular", "task": "classification", "methods": ["random_forest"],
                                        "conditions": ["clean"], "dataset": {"source": "sklearn", "id": "load_iris"}})
    assert codegen_agent.static_check(good) == []
    assert any("missing" in p for p in codegen_agent.static_check("SPEC = {}\n"))
    assert any("SyntaxError" in p for p in codegen_agent.static_check("def f(:\n"))
    bad = good + "\nimport subprocess\nsubprocess.run(['rm', '-rf', '/'])\n"
    assert any("unsafe" in p for p in codegen_agent.static_check(bad))
    assert codegen_agent.static_check(good + "\n!pip install x\n")          # rejected (not plain Python)


def test_dry_run_passes_template_and_fails_broken_code():
    spec = {"family": "tabular", "task": "classification", "target": "target", "dataset": {"source": "sklearn", "id": "load_breast_cancer"},
            "methods": ["logistic_regression", "random_forest"], "conditions": ["clean", "feature_noise_0.1"], "split_seed": 1,
            "drop_columns": []}
    st, msg, meta = codegen_agent.dry_run(codegen_agent.template_code(spec))
    assert st == "passed", msg
    assert meta["methods"] == spec["methods"] and meta["conditions"] == spec["conditions"]
    broken = codegen_agent.template_code(spec).replace("def load_data(smoke", "def load_data(smoke, extra")
    assert codegen_agent.check(broken)["ok"] is False


def test_harness_subsample_is_seeded_stratified_and_keeps_test():
    X = np.arange(200).reshape(100, 2)
    y = np.array([0] * 70 + [1] * 30)
    data = {"train": (X, y), "val": (X[:5], y[:5]), "test": (X[:10], y[:10])}
    a, b, c = harness.subsample(data, 0, 0.9), harness.subsample(data, 0, 0.9), harness.subsample(data, 1, 0.9)
    assert np.array_equal(a["train"][0], b["train"][0]) and not np.array_equal(a["train"][0], c["train"][0])
    assert np.bincount(a["train"][1]).tolist() == [63, 27]
    assert a["test"] is data["test"]
    texts = [f"t{i}" for i in range(100)]
    assert len(harness.subsample({"train": (texts, y)}, 2, 0.5)["train"][0]) == 50


def test_harness_metrics():
    m = harness.metrics("classification", [0, 1, 1, 0], [0, 1, 0, 0], [[.9, .1], [.2, .8], [.6, .4], [.7, .3]])
    assert m["accuracy"] == 0.75 and m["roc_auc"] == 1.0
    r = harness.metrics("regression", [1.0, 2.0], [1.0, 4.0])
    assert r["rmse"] == pytest.approx(np.sqrt(2)) and r["mae"] == 1.0


def test_hypothesis_verdicts():
    v = lambda d: results_agent.verdict(d)[0]
    assert v({"a": [0.05, 0.06, 0.04], "b": [0.02, 0.03, 0.025]}) == "supported"
    assert v({"a": [-0.05, -0.06, -0.04], "b": [0.02, 0.03, 0.025]}) == "not supported"
    assert v({"a": [0.05, -0.01, 0.03], "b": [0.02, 0.03, -0.01]}) == "same direction, not significant"
    assert v({"a": [0.01]}) == "inconclusive (single seed)"


def test_aggregate_ci():
    a = results_agent.agg([0.9, 0.92, 0.94])
    assert a["mean"] == pytest.approx(0.92) and a["ci_lo"] < 0.92 < a["ci_hi"] and a["n"] == 3


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_every_library_equation_renders(fam):
    for m in FAMILIES[fam]["methods"]:
        for q in methodology_agent._method_eqs(m, fam):
            assert equations.valid(q["latex"]), q["latex"]
    for q in methodology_agent.COND_MATH.values():
        assert equations.valid(q["latex"]), q["latex"]


def test_number_guard():
    text, dropped = paper_agent.guard("The model reached 95.03 percent. It was fast. It reached 99.99 percent [3].", {"95.03"})
    assert text == "The model reached 95.03 percent. It was fast." and dropped == 1


def test_pdf_with_equations_and_algorithm():
    paper = {"title": "T", "authors": [], "abstract": "A.", "index_terms": ["x"], "references": [],
             "body": [("section", "Method"), ("p", "Text with Δ_k."), ("equation", r"\mathcal{L}=-\sum_i y_i\log p_i"),
                      ("equation", r"\mathrm{AUC}=\frac{1}{n_+n_-}\sum_i\sum_j\mathbf{1}[s_i>s_j]"),
                      ("algorithm", "Procedure", ["step one", "step two"])]}
    pdf = ieee_doc.build_pdf(paper)
    assert pdf[:4] == b"%PDF" and ieee_doc.count_pages(pdf) == 1
