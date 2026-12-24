"""Offline stand-in for the LLM (MOCK_LLM=1). Used for tests and for trying the
interface without an API key. It builds answers ONLY from sentences already in the
prompt, so the grounding checks still work. Clearly labelled as demo mode in the UI."""
from __future__ import annotations

import json
import os
import re

_REF: dict = {}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
    return [s.strip() for s in parts if 60 <= len(s.strip()) <= 260]


def _blocks(prompt: str) -> list[tuple[int, str]]:
    """Return (paper_id, text) pairs found in a prompt."""
    out = []
    for m in re.finditer(r"\[paper_id=(\d+)[^\]]*\]\n(.*?)(?=\n\n\[paper_id=|\Z)", prompt, re.S):
        out.append((int(m.group(1)), m.group(2)))
    for m in re.finditer(r"paper_id=(\d+) \[[a-z_ ,]+\] (.+)", prompt):
        out.append((int(m.group(1)), m.group(2)))
    return out


def mock_answer(system: str, prompt: str) -> str:
    s = system
    if "Research Planning Agent" in s:
        topic = re.search(r"Research topic: (.+)", prompt).group(1).strip()
        return json.dumps({
            "research_questions": [f"What methods are used for {topic}?", f"Which datasets are used for {topic}?",
                                   f"What are the main limitations in {topic} research?"],
            "keywords": topic.lower().split()[:8],
            "queries": [topic, f"{topic} survey", f"{topic} dataset benchmark"],
            "scope_note": f"Peer-reviewed and preprint work on {topic}.",
            "inclusion_criteria": [f"Studies that directly address {topic}", "Empirical results on a stated dataset"],
            "exclusion_criteria": ["Different task or application domain", "Editorials and tutorials"],
        })
    if "Screening Agent" in s or "independent reviewer" in s or "senior reviewer" in s:
        ids = [int(x) for x in re.findall(r"^paper_id=(\d+) \|", prompt, re.M)]
        topic = (re.search(r"Review topic: (.+)", prompt).group(1) if "Review topic:" in prompt else "").lower().split()
        out = []
        for m in re.finditer(r"^paper_id=(\d+) \| [^|]* \| (.+)$", prompt, re.M):
            title = m.group(2).lower()
            hit = any(w in title for w in topic if len(w) > 3)
            out.append({"paper_id": int(m.group(1)), "include": hit,
                        "reason": "Matches the review topic (I1)." if hit else "Different task or domain (X1)."})
        return json.dumps({"decisions": out})
    if "Paper Analysis Agent" in s:
        sents = _sentences(prompt.split("Excerpts (with page numbers):", 1)[-1])
        pick = lambda i: sents[i % len(sents)] if sents else "not stated"
        fields = ["problem", "method", "dataset", "results", "limitations", "future_work"]
        return json.dumps({f: {"summary": pick(i)[:120], "quote": pick(i)} for i, f in enumerate(fields)} | {"metrics": "accuracy"})
    if "Cross-Paper Comparison" in s:
        return json.dumps({"common_methods": ["see table"], "common_datasets": ["see table"],
                           "agreements": ["Papers report comparable approaches."], "conflicts": [],
                           "trend": "Work is moving towards larger datasets and stronger baselines.",
                           "taxonomy": [{"category": "Demo family A", "description": "Demo grouping.",
                                         "paper_ids": [int(x) for x in re.findall(r"paper_id=(\d+)", prompt)][::2]},
                                        {"category": "Demo family B", "description": "Demo grouping.",
                                         "paper_ids": [int(x) for x in re.findall(r"paper_id=(\d+)", prompt)][1::2]}]})
    if "Gap Detection Agent" in s:
        blocks = _blocks(prompt)
        gaps = []
        for i, (pid, text) in enumerate(blocks[:4]):
            sent = (_sentences(text) or [text.strip()])[0]
            gaps.append({"title": f"Open problem {i + 1}: " + " ".join(sent.split()[:6]),
                         "description": "Demo-mode gap built from a sentence in the papers.",
                         "type": "stated future work", "direction": "Extend the method and test it on a public dataset.",
                         "evidence": [{"paper_id": pid, "quote": sent}],
                         "prior_attempts": [{"paper_id": pid, "what_they_did": "Proposed a method for part of the problem.",
                                             "what_remains": "Generalisation to unseen settings is not tested."}],
                         "novelty": "A study that tests the method on unseen settings, which no prior attempt does.",
                         "justification": "Stated as a limitation in the paper."})
        return json.dumps({"gaps": gaps})
    if "Feasibility Agent" in s:
        ids = [int(x) for x in re.findall(r"gap_id=(\d+)", prompt)]
        return json.dumps({"items": [{"gap_id": g, "method_proven": 20 - 5 * i, "compute": 15, "no_conflict": 15,
                                      "nature": "practical" if i % 2 == 0 else "theoretical",
                                      "reasons": ["demo-mode reasoning"]} for i, g in enumerate(ids)]})
    if "Solution Advisor" in s:
        blocks = _blocks(prompt)
        steps = [{"step": f"Step {i + 1}: build on this finding", "why": "supported by the paper",
                  "paper_id": pid, "quote": (_sentences(t) or [t])[0]} for i, (pid, t) in enumerate(blocks[:4])]
        if "Not feasible right now" in prompt:
            return json.dumps({"summary": "Demo mode: not feasible right now.", "blockers": [
                {"blocker": st["step"], "paper_id": st["paper_id"], "quote": st["quote"]} for st in steps[:2]],
                "roadmap": ["Read the key papers", "Collect a small dataset", "Run a pilot experiment"],
                "search_terms": ["survey"], "communities": ["related conferences"], "unproven_ideas": []})
        return json.dumps({"summary": "Demo mode solution plan built from the papers.", "steps": steps,
                           "suggested_method": "see steps", "suggested_dataset": "see datasets found",
                           "evaluation": "standard metrics from the papers", "must_prove_first": ["the method transfers"],
                           "unproven_ideas": ["Combine the two best methods"], "risks": ["small data"]})
    if "IEEE Paper Writer" in s:
        facts = re.findall(r"^(\d+): (.+)$", prompt, re.M)
        n_intro = int(re.search(r'"introduction": \["(\d+) paragraphs', prompt).group(1))
        paras = [f"Demo-mode paragraph {i + 1}. " + " ".join(f"Prior work [{pid}] reports: {txt[:220]}." for pid, txt in facts[i:i + 2])
                 for i in range(n_intro)]
        return json.dumps({"title": "A Review of Open Research Gaps (Demo Mode)",
                           "abstract": "Demo-mode abstract. " + " ".join(t[:120] for _, t in facts[:3]),
                           "index_terms": ["literature review", "research gaps", "demo"],
                           "introduction": paras, "discussion": paras[:2], "conclusion": paras[:1]})
    if "research methodologist" in s:
        return json.dumps({"steps": [{
            "title": "Worst-condition risk",
            "text": "The proposed method should stay reliable under every test condition, not only on average. "
                    "Its risk is therefore measured separately for every condition and the worst condition is reported "
                    "alongside the mean, so that a good average cannot hide a failure under one condition.",
            "equations": [{"latex": r"\mathcal{R}_{worst}(\theta)=\max_{k\in K}\ \mathbb{E}_{(\mathbf{x},y)\sim P_k}\left[\ell(f_{\theta}(\mathbf{x}),y)\right]",
                           "explain": "P_k is the data distribution under test condition k and K the set of test conditions."},
                          {"latex": r"\begin{cases}bad\end{cases}", "explain": "An invalid equation that must be dropped."}]}]})
    if "expert research engineer" in s:
        # demo mode: return the tested reference implementation from the prompt (or the code to repair)
        blocks = re.findall(r"```python\n(.*?)```", prompt, re.S)
        repair = "failed. Fix it" in prompt
        if blocks and not repair:
            _REF["last"] = blocks[-1]
        if os.environ.get("MOCK_BAD_CODE") == "1" and not repair:
            return "```python\nSPEC = {}\nTASK = 'classification'\nMETHODS = ['x']\nCONDITIONS = ['clean']\ndef load_data(smoke):\n    raise RuntimeError('demo bug')\ndef run_method(method, data, seed, smoke):\n    return {}\n```"
        if repair and "demo bug" in prompt and "last" in _REF:
            return "```python\n" + _REF["last"] + "```"
        if blocks:
            return "```python\n" + blocks[-1] + "```"
        return "no code"
    if "experimental-design assistant" in s:
        return "{}"
    if "Research Mentor" in s:
        blocks = _blocks(prompt)
        cites = [{"paper_id": pid, "quote": (_sentences(t) or [t])[0]} for pid, t in blocks[:2]]
        return json.dumps({"answer": "Demo mode answer based on the most relevant excerpts. " +
                           (" ".join(f"[{c['paper_id']}]" for c in cites)), "citations": cites,
                           "unproven_ideas": [], "not_covered": not cites,
                           "follow_up_questions": ["Which dataset should I start with?", "What failed before?", "Which paper first?"]})
    if "title" in s.lower():
        return " ".join(prompt.split()[:5])
    return "Demo mode answer."
