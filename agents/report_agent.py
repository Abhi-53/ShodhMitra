"""Agent 15 - Report (IEEE conference paper, systematic literature review).

Writes the final report as a two-column IEEE conference paper (IEEEtran layout:
title, author block, Abstract, Index Terms, Roman-numeral small-caps sections,
TABLE I.., IEEE references) and fits it to the number of pages the user asks for.
One two-column sheet = one page.

Only the title, abstract, introduction, discussion and conclusion are written by the
LLM (one call), from the verified analysis cards; everything else comes from stored,
verified data. Citations are numbered in order of first appearance, as IEEE requires.
"""
from __future__ import annotations

import re

from core import config, db, export, ieee_doc, llm
from core.config import OUTPUT_DIR
from agents import comparison_agent
from agents.analysis_agent import cards
from agents.gap_agent import all_gaps

NAME = "Report agent"
WORDS_PER_PAGE = 900

SYSTEM = (
    "You are the IEEE Paper Writer of ShodhMitra. You write formal academic prose for an IEEE conference paper "
    "using ONLY the facts provided. Cite papers as [paper_id] using only the ids given. Never invent results, "
    "numbers, datasets or papers. No markdown headings, no bullet lists."
)

PROMPT = """Paper topic: {topic}
Research questions: {questions}

Verified facts from the analysed papers (paper_id: facts):
{facts}

Research gaps found (with feasibility): {gaps}
Chosen gap and advice: {chosen}

This paper is a SYSTEMATIC LITERATURE REVIEW (PRISMA-style). Use these exact review statistics and do not
invent others: {stats}
Do not claim any experiment was run by the authors; this review proposes, but does not run, an evaluation.

Write JSON:
{{"title": "a concise IEEE paper title (max 14 words) that says it is a systematic review",
  "abstract": "150-200 words, one paragraph, no citations: background, review method with the statistics above, main taxonomy and gaps, research agenda",
  "index_terms": ["4 to 6 lower-case key terms"],
  "introduction": ["{intro_n} paragraphs, about {intro_words} words in total: context, problem, why existing surveys or methods leave the question open, motivation for this review; cite [paper_id]. Do not list contributions (they are added separately)"],
  "discussion": ["{disc_n} paragraphs, about {disc_words} words: what the taxonomy and gaps mean, how the gaps relate to each other, which directions are most promising and why"],
  "conclusion": ["{conc_n} paragraph(s), about {conc_words} words"]}}
"""

# Detail levels: more papers, gaps and quotes as the page budget grows.
LEVELS = [
    dict(papers=3, gaps=1, quotes=1, table_rows=0, steps=2, gap_table=False, discussion=False, intro=0.5,
         prisma_table=False, criteria=False, threats=1, priors=1, protocol=False),
    dict(papers=4, gaps=2, quotes=1, table_rows=4, steps=3, gap_table=False, discussion=False, intro=0.6,
         prisma_table=True, criteria=False, threats=2, priors=1, protocol=False),
    dict(papers=5, gaps=2, quotes=1, table_rows=5, steps=3, gap_table=False, discussion=False, intro=0.75,
         prisma_table=True, criteria=True, threats=3, priors=1, protocol=True),
    dict(papers=6, gaps=3, quotes=1, table_rows=6, steps=4, gap_table=True, discussion=False, intro=0.85,
         prisma_table=True, criteria=True, threats=4, priors=2, protocol=True),
    dict(papers=8, study_table=True, gaps=3, quotes=2, table_rows=8, steps=5, gap_table=True, discussion=True, intro=1.0,
         prisma_table=True, criteria=True, threats=5, priors=2, protocol=True),
    dict(papers=10, study_table=True, gaps=4, quotes=2, table_rows=10, steps=6, gap_table=True, discussion=True, intro=1.0,
         prisma_table=True, criteria=True, threats=6, priors=3, protocol=True),
    dict(papers=14, study_table=True, gaps=5, quotes=2, table_rows=12, steps=7, gap_table=True, discussion=True, intro=1.0,
         prisma_table=True, criteria=True, threats=6, priors=3, protocol=True),
    dict(papers=20, study_table=True, gaps=6, quotes=3, table_rows=16, steps=8, gap_table=True, discussion=True, intro=1.0,
         prisma_table=True, criteria=True, threats=6, priors=4, protocol=True),
    dict(papers=30, study_table=True, gaps=6, quotes=3, table_rows=24, steps=8, gap_table=True, discussion=True, intro=1.0,
         prisma_table=True, criteria=True, threats=6, priors=4, protocol=True),
    dict(papers=50, study_table=True, gaps=6, quotes=3, table_rows=30, steps=8, gap_table=True, discussion=True, intro=1.0,
         prisma_table=True, criteria=True, threats=6, priors=4, protocol=True),
]

REVIEW_WORDS = ("review", "survey", "systematic", "meta-analysis")


def parse_authors(text: str) -> list[dict]:
    """One author per line: Name | Department | Organization | City, Country | Email"""
    out = []
    for line in (text or "").splitlines():
        parts = [("" if x.strip() in ("-", "—", "–") else x.strip()) for x in line.split("|")]
        if not parts or not parts[0]:
            continue
        parts += [""] * (5 - len(parts))
        out.append({"name": parts[0], "dept": parts[1], "org": parts[2], "city": parts[3], "email": parts[4]})
    return out[:6]


class Citations:
    """IEEE numbering: [1] is the first paper cited in the text."""

    def __init__(self, papers: dict[int, dict]):
        self.papers, self.order = papers, []

    def __call__(self, pid: int) -> str:
        if pid not in self.papers:
            return ""
        if pid not in self.order:
            self.order.append(pid)
        return f"[{self.order.index(pid) + 1}]"

    def replace_ids(self, text: str) -> str:
        def sub(m):
            ids = [int(x) for x in re.findall(r"\d+", m.group(0))]
            return ", ".join(self(i) for i in ids if i in self.papers)
        text = re.sub(r"\[(?:paper_id\s*=?\s*)?\d+(?:\s*,\s*(?:paper_id\s*=?\s*)?\d+)*\]", sub, text)
        return re.sub(r"\s+([,.])", r"\1", re.sub(r"\s{2,}", " ", text)).strip()

    def references(self) -> list[str]:
        return [export.format_reference(self.papers[pid], "IEEE", i + 1) for i, pid in enumerate(self.order)]


def _clean(s: str) -> str:
    """Strip the final full stop and lower-case the first letter only for an ordinary word
    (keeps names such as LASTED, ImagiNet, Bi-LORA, UnivFD, CLIP intact)."""
    s = (s or "").strip().rstrip(".")
    first = s.split(" ", 1)[0] if s else ""
    if first and first[0].isupper() and (first[1:] == "" or (first[1:].isalpha() and first[1:].islower())):
        return s[0].lower() + s[1:]
    return s


def _stats(project_id: int) -> dict:
    pr = db.prisma(project_id)
    proj = db.get_project(project_id)
    all_p = db.papers(project_id)
    sel = [x for x in all_p if x["selected"]]
    return {
        "databases": pr.get("databases") or sorted({s.strip() for x in all_p for s in (x["source"] or "").split(",") if s.strip()}),
        "queries": pr.get("queries") or [],
        "search_date": pr.get("search_date", ""),
        "years": pr.get("years") or [],
        "identified": pr.get("identified") or {},
        "identified_total": pr.get("identified_total", len(all_p)),
        "duplicates": pr.get("duplicates_removed", 0),
        "unique": pr.get("unique_records", len(all_p)),
        "excluded_by_reason": pr.get("excluded_by_reason") or {},
        "excluded": pr.get("excluded_total", 0),
        "included": pr.get("included", len(sel)),
        "selected": len(sel),
        "cap": pr.get("not_selected_cap", 0),
        "full": sum(1 for x in sel if x["read_status"] == "full"),
        "abstract_only": sum(1 for x in sel if x["read_status"] == "abstract"),
        "failed": sum(1 for x in sel if x["read_status"] == "failed"),
        "analysed": len(cards(project_id)),
        "inclusion": pr.get("inclusion_criteria") or proj["plan"].get("inclusion_criteria", []),
        "exclusion": pr.get("exclusion_criteria") or proj["plan"].get("exclusion_criteria", []),
        "unreachable": pr.get("unreachable") or [],
        "kappa": pr.get("screen_kappa"), "agreement": pr.get("screen_agreement") or 0,
        "conflicts": pr.get("screen_conflicts", 0), "llm_screened": pr.get("llm_screened", 0),
    }


def _stats_line(st: dict) -> str:
    yrs = f"{st['years'][0]}-{st['years'][1]}" if len(st["years"]) == 2 and all(st["years"]) else "all years"
    return (f"{st['identified_total']} records identified in {', '.join(st['databases']) or 'academic databases'} "
            f"({yrs}, searched {st['search_date'] or 'n.d.'}); {st['duplicates']} duplicates removed; {st['unique']} "
            f"records screened; {st['excluded']} excluded; {st['included']} eligible; {st['selected']} selected for "
            f"in-depth analysis ({st['full']} full text, {st['abstract_only']} abstract only); {st['analysed']} analysed.")


def _llm_text(p: dict, cs: list[dict], gaps: list[dict], chosen: dict | None, pages: int) -> dict:
    budget = pages * WORDS_PER_PAGE
    facts = []
    for c in cs[:20]:
        card = c["card"]
        bits = [f"{k}: {card[k]['summary']}" for k in ("problem", "method", "dataset", "results", "limitations")
                if card.get(k, {}).get("summary") not in (None, "", "not stated")]
        facts.append(f"{c['paper_id']}: {c['title']} ({c['year']}). " + "; ".join(bits))
    gap_txt = "; ".join(f"{g['title']} ({g['feasibility'].get('label', 'n/a')})" for g in gaps[:6]) or "none"
    chosen_txt = "none"
    if chosen and chosen["solution"].get("verdict"):
        chosen_txt = f"{chosen['title']}: {chosen['solution']['verdict'].get('label')}. {chosen['solution'].get('summary', '')}"
    prompt = PROMPT.format(
        topic=p["topic"], questions="; ".join(p["plan"].get("research_questions", [])), facts="\n".join(facts),
        gaps=gap_txt, chosen=chosen_txt, stats=_stats_line(_stats(p["id"])),
        intro_n=max(2, min(6, 1 + pages // 2)), intro_words=int(budget * 0.20),
        disc_n=max(1, min(4, pages // 3)), disc_words=int(budget * 0.10),
        conc_n=1 if pages < 6 else 2, conc_words=int(budget * 0.06),
    )
    try:
        data = llm.complete_json(SYSTEM, prompt, default={})
    except llm.LLMUnavailable:
        data = {}

    def as_list(v):
        return [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x.strip()]

    return {
        "title": str(data.get("title") or "").strip(),
        "abstract": str(data.get("abstract") or "").strip(),
        "index_terms": [t for t in data.get("index_terms", []) if isinstance(t, str)][:6],
        "introduction": as_list(data.get("introduction")),
        "discussion": as_list(data.get("discussion")),
        "conclusion": as_list(data.get("conclusion")),
    }


def _paper_sentence(c: dict, cite: "Citations", with_limit: bool) -> str:
    card, ref = c["card"], cite(c["paper_id"])
    who = (c["authors"] or "").split(",")[0].split()
    lead = f"{who[-1]} et al. {ref}" if who else f"The work in {ref}"
    parts = []
    for key, phrase in (("problem", "address {}"), ("method", "propose {}"), ("dataset", "evaluate on {}"),
                        ("results", "and report {}")):
        v = card.get(key, {}).get("summary")
        if v and v != "not stated":
            parts.append(phrase.format(_clean(v)))
    sent = f"{lead} " + (", ".join(parts) if parts else "study this problem") + "."
    lim = card.get("limitations", {}).get("summary")
    if with_limit and lim and lim != "not stated":
        sent += f" A stated limitation is that {_clean(lim)}."
    return sent


def _cut(text: str, n: int) -> str:
    """Shorten at a word boundary; 'not stated' becomes a dash."""
    text = (text or "").strip().rstrip("…")
    if not text or text.lower() == "not stated":
        return "–"
    if len(text) <= n:
        return text
    return text[:n].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _roman(n: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, r in vals:
        while n >= v:
            out, n = out + r, n - v
    return out


def _who(paper: dict) -> str:
    who = (paper.get("authors") or "").split(",")[0].split()
    return f"{who[-1]} et al." if who else "Prior work"


def _review_title(t: str) -> str:
    t = t.strip()
    if t and not any(w in t.lower() for w in REVIEW_WORDS):
        t = t.rstrip(".") + ": A Systematic Literature Review"
    return t


def _solution_methodology(project_id: int, gap: dict, body: list, cite, full: bool = True) -> None:
    """Adds the step-by-step solution methodology with numbered equations (written by the methodology agent
    when the experiment for this gap was planned) as its own section of the review paper."""
    row = db.query_one("SELECT plan_json FROM experiments WHERE project_id=? AND profile='colab' ORDER BY id DESC LIMIT 1",
                       (project_id,))
    plan = db.loads(row["plan_json"], {}) if row else {}
    if not plan.get("methodology") or (plan.get("gap") or {}).get("id") not in (gap.get("id"), None):
        return
    strip = lambda t: re.sub(r"\s*\[k:\w+\]", "", t)
    body.append(("section", "Proposed Solution Methodology"))
    ds = plan["dataset"]
    src = (f"the dataset of the highest-ranked analysed study that can be accessed {cite(ds['paper_id'])}".rstrip()
           if ds.get("paper_id") else "a public dataset chosen by the authors")
    body.append(("p", f"The following steps solve the selected gap. They are carried out on {ds['name']}, {src}, with the "
                      "proposed model compared against baselines under identical conditions."))
    steps = plan["methodology"]["steps"] if full else plan["methodology"]["steps"][:4]
    for st_ in steps:
        body.append(("subsection", st_["title"]))
        body.append(("p", strip(st_["text"])))
        for q in st_.get("equations", []):
            body.append(("equation", q["latex"]))
        if st_.get("equations"):
            from agents.paper_agent import explain
            body.append(("p", explain(st_["equations"], strip)))
    if full and plan["methodology"].get("algorithm"):
        body.append(("algorithm", "Experimental procedure", plan["methodology"]["algorithm"]))


def build_paper(project_id: int, text: dict, lvl: dict, title: str, authors: list[dict]) -> dict:
    p = db.get_project(project_id)
    all_papers = db.papers(project_id)
    cs = cards(project_id)
    # Only analysed (screened-in, selected) papers may ever be cited.
    by_id = {x["id"]: x for x in all_papers if x["id"] in {c["paper_id"] for c in cs}}
    cite = Citations(by_id)
    card_by_id = {c["paper_id"]: c for c in cs}
    gaps = all_gaps(project_id)
    cmp = comparison_agent.get(project_id)
    pat = cmp.get("patterns", {}) or {}
    taxonomy = [t for t in pat.get("taxonomy", []) or [] if t.get("paper_ids")]
    chosen = next((g for g in gaps if g["id"] == p.get("chosen_gap_id")), None)
    st = _stats(project_id)
    rqs = p["plan"].get("research_questions", [])
    body: list[tuple] = []

    # I. Introduction (+ research questions and contributions, written from stored data)
    body.append(("section", "Introduction"))
    intro = text["introduction"]
    keep = max(1, round(len(intro) * lvl["intro"])) if intro else 0
    for para in intro[:keep] or [f"This paper systematically reviews recent literature on {p['topic']} and identifies "
                                 "open research gaps."]:
        body.append(("p", cite.replace_ids(para)))
    if rqs:
        body.append(("p", "This review answers the following research questions: " + "; ".join(
            f"RQ{i}: {q.rstrip('?')}?" for i, q in enumerate(rqs[:5], 1)) + ""))
    contrib = [f"a reproducible, PRISMA-style search and screening of {st['unique']} unique records from "
               f"{len(st['databases']) or 'several'} databases with explicit eligibility criteria"]
    if taxonomy:
        contrib.append(f"a taxonomy that organises the {st['analysed']} analysed studies into {len(taxonomy)} families of approaches")
    if gaps:
        contrib.append(f"{len(gaps)} research gaps, each supported by quotations verified against the source papers and "
                       "contrasted with the closest existing methods to show what they leave unsolved")
    contrib.append("a feasibility assessment and a proposed evaluation protocol that form a research agenda")
    body.append(("p", "The contributions of this review are: " + "; ".join(
        f"({i}) {c}" for i, c in enumerate(contrib, 1)) + "."))

    # II. Review Methodology (PRISMA-style)
    yrs = f"{st['years'][0]} to {st['years'][1]}" if len(st["years"]) == 2 and all(st["years"]) else "all available years"
    body += [("section", "Review Methodology"), ("subsection", "Search Strategy")]
    per_db = ", ".join(f"{k} ({v})" for k, v in st["identified"].items()) or ", ".join(st["databases"])
    qtxt = "; ".join(f"“{q}”" for q in st["queries"]) or f"“{p['topic']}”"
    body.append(("p", f"The search was run on {st['search_date'] or 'the review date'} over {', '.join(st['databases']) or 'academic APIs'}, "
                      f"restricted to publications from {yrs}. The exact queries were: {qtxt}. Each query was issued to every "
                      f"database, returning {st['identified_total']} records ({per_db}). Records were de-duplicated by DOI and by "
                      f"normalised title, removing {st['duplicates']} duplicates and leaving {st['unique']} unique records."
                      + (f" {', '.join(st['unreachable'])} could not be reached during the search." if st["unreachable"] else "")))
    if lvl["criteria"]:
        body.append(("subsection", "Eligibility Criteria"))
        inc = "; ".join(f"(I{i}) {_clean(c)}" for i, c in enumerate(st["inclusion"], 1)) or "(I1) studies that address the topic"
        exc = "; ".join(f"(X{i}) {_clean(c)}" for i, c in enumerate(st["exclusion"], 1)) or "(X1) studies on a different task"
        body.append(("p", f"A study was included if it met all of: {inc}. It was excluded if any of the following held: {exc}. "
                          f"Before applying these criteria, records were removed automatically if their title and abstract had a "
                          f"semantic similarity to the review topic below 0.28 (E1), if they fell outside the year range (E2), "
                          f"or if no abstract or full text was available to screen (E3)."))
    body.append(("subsection", "Study Selection"))
    reasons = st["excluded_by_reason"]
    names = {"E1": "low topical similarity", "E2": "outside the year range", "E3": "no abstract", "E4": "ranked below the screening pool",
             "E5": "failed the written criteria at title/abstract screening", "E6": "excluded manually"}
    rtxt = ", ".join(f"{v} for {names.get(k, k)} ({k})" for k, v in sorted(reasons.items()))
    body.append(("p", f"All {st['unique']} records were screened. {st['excluded']} were excluded" + (f": {rtxt}" if rtxt else "")
                      + f". Title/abstract screening of the remaining {st['llm_screened']} records against the criteria was done in two "
                      f"independent language-model passes (a lenient and a strict reviewer prompt, records in different order)"
                      + (f"; they agreed on {st['agreement'] * 100:.0f}% of records (Cohen's kappa {st['kappa']:.2f}) and "
                         f"{st['conflicts']} disagreements were resolved by a third, tie-break pass" if st.get("kappa") is not None else "")
                      + f". Each decision was stored with a one-line reason so it can be audited. Of the {st['included']} eligible studies, the "
                      f"{st['selected']} with the highest combined score (0.55 relevance, 0.20 citations, 0.15 recency, 0.10 venue) "
                      f"were analysed in depth" + (f"; the remaining {st['cap']} eligible studies were not analysed because of the "
                                                    f"review-size limit set by the reviewer" if st["cap"] else "")
                      + f". Full text was obtained for {st['full']} of them; {st['abstract_only']} paywalled studies were analysed "
                        f"from the abstract only."))
    if lvl["prisma_table"]:
        rows = [["Stage", "Records"], ["Identified in databases", str(st["identified_total"])],
                ["Duplicates removed", str(st["duplicates"])], ["Screened (title/abstract)", str(st["unique"])]]
        rows += [[f"Excluded: {names.get(k, k)}", str(v)] for k, v in sorted(reasons.items())]
        rows += [["Eligible (met criteria)", str(st["included"])], ["Selected for in-depth analysis", str(st["selected"])],
                 ["Full text / abstract only", f"{st['full']} / {st['abstract_only']}"],
                 ["Included in synthesis", str(st["analysed"])]]
        body.append(("table", "PRISMA-Style Study Selection", rows))
    body += [("subsection", "Data Extraction and Verification"),
             ("p", "For each analysed study, the most relevant passages were retrieved from a vector index and a language model "
                   "extracted the problem, method, dataset, metrics, results and limitations, each with a supporting quotation. "
                   "Every quotation was verified against the paper text by fuzzy string matching (threshold 88%); statements whose "
                   "quotation could not be found were marked unverified and not used as evidence.")]
    if lvl["papers"] >= 5:
        body += [("subsection", "Gap Identification and Feasibility Scoring"),
                 ("p", "Candidate gaps were derived from verified limitations, future-work statements and cross-study conflicts, "
                       "and kept only if supported by at least one verified quotation. For each gap, the closest existing methods "
                       "were identified and what they leave unsolved was recorded. Feasibility was scored on a 100-point checklist: "
                       "public datasets found by search (30), method proven on a related problem (30), practical compute (20) and "
                       "absence of conflicting evidence (20).")]

    # III. Taxonomy of existing approaches (replaces a flat related-work list)
    budget = lvl["papers"]
    if taxonomy:
        body.append(("section", "Taxonomy of Existing Approaches"))
        body.append(("p", f"The {st['analysed']} analysed studies fall into {len(taxonomy)} families: "
                          + "; ".join(f"{t['category']} ({len(t['paper_ids'])})" for t in taxonomy) + "."))
        if lvl.get("study_table"):
            fam = {i: t["category"] for t in taxonomy for i in t["paper_ids"]}
            trows = [["Ref.", "Year", "Family", "Text read"]]
            for c in sorted(cs[: lvl["table_rows"]], key=lambda c: (fam.get(c["paper_id"], "~"), -(c["year"] or 0))):
                trows.append([cite(c["paper_id"]), str(c["year"] or "n.d."), fam.get(c["paper_id"], "Other"),
                              "Full text" if c["card"].get("read") == "full" else "Abstract"])
            body.append(("table", "Characteristics of Included Studies", trows))
        used = 0
        for t in taxonomy:
            if used >= budget:
                break
            body.append(("subsection", t["category"]))
            ids = [i for i in t["paper_ids"] if i in card_by_id]
            desc = t.get("description", "")
            if desc:
                refs = sorted((cite(i) for i in ids), key=lambda x: int(x.strip("[]")))
                body.append(("p", cite.replace_ids(re.sub(r"paper_id[= ]?(\d+)", r"[\1]", desc)).rstrip(".")
                             + (" " + ", ".join(refs) + "." if refs else ".")))
            for i in ids:
                if used >= budget:
                    break
                body.append(("p", _paper_sentence(card_by_id[i], cite, lvl["papers"] >= 5)))
                used += 1
    else:
        body.append(("section", "Related Work"))
        for c in cs[:budget]:
            body.append(("p", _paper_sentence(c, cite, lvl["papers"] >= 5)))

    # IV. Comparative Analysis
    rows = cmp.get("rows", [])
    if rows:
        body.append(("section", "Comparative Analysis"))
        if lvl["table_rows"]:
            cmp_table = _roman(sum(1 for b in body if b[0] == "table") + 1)
            body.append(("p", f"Table {cmp_table} compares the reviewed studies by method, dataset and main limitation."))
            trow = [["Ref.", "Method", "Dataset", "Limitation"]]
            for r in rows[: lvl["table_rows"]]:
                trow.append([cite(r["paper_id"]), _cut(r["method"], 90), _cut(r["dataset"], 60), _cut(r["limitations"], 90)])
            body.append(("table", "Comparison of Reviewed Studies", trow))
        agree = "; ".join(pat.get("agreements", []) or [])
        conflict = "; ".join(pat.get("conflicts", []) or [])
        txt = " ".join(x for x in [f"Most studies agree that {_clean(agree)}." if agree else "",
                                   f"However, {_clean(conflict)}." if conflict else "",
                                   pat.get("trend", "")] if x)
        if txt:
            body.append(("p", cite.replace_ids(re.sub(r"paper_id[= ]?(\d+)", r"[\1]", txt))))

    # V. Research gaps: justification, what existing methods do and do not solve, evidence, novelty
    body.append(("section", "Identified Research Gaps"))
    shown = gaps[: lvl["gaps"]]
    if chosen and chosen not in shown:
        shown = [chosen] + shown[:-1]
    for g in shown:
        f, sol = g["feasibility"], g["solution"]
        body.append(("subsection", g["title"]))
        body.append(("p", g["description"] + (" " + sol["justification"] if sol.get("justification") else "")))
        priors = [x for x in sol.get("prior_attempts", []) if x.get("paper_id") in by_id][: lvl["priors"]]
        if priors:
            body.append(("p", "Existing methods address this only partly. " + " ".join(
                f"{_who(by_id[x['paper_id']])} {cite(x['paper_id'])} {(x.get('what_they_did') or 'studies a related problem').strip().rstrip('.')}, "
                f"but {_clean(x['what_remains'])}."
                for x in priors)))
        for e in g["evidence"][: lvl["quotes"]]:
            page = f", p. {e['page']}" if e.get("page") else ""
            body.append(("p", f"As stated in {cite(e['paper_id'])}{page}: “{e['quote']}”"))
        if sol.get("novelty") and lvl["papers"] >= 4:
            body.append(("p", "Novelty of addressing this gap: " + cite.replace_ids(sol["novelty"])))
        if f:
            parts = f.get("parts", {})
            capped = (f" after a cap for theoretical gaps; raw checklist total {f['raw_score']}"
                      if f.get("raw_score") not in (None, f.get("score")) else "")
            body.append(("p", f"Feasibility: {f.get('label')} (score {f.get('score')}/100{capped}; data {parts.get('data_available', 0)}/30, "
                              f"method {parts.get('method_proven', 0)}/30, compute {parts.get('compute', 0)}/20, "
                              f"consistency {parts.get('no_conflict', 0)}/20)."))
    if lvl["gap_table"] and len(gaps) > 1:
        body.append(("table", "Feasibility of Identified Gaps",
                     [["Gap", "Verdict", "Score"]] + [[g["title"][:60], g["feasibility"].get("label", "-"),
                                                        str(g["feasibility"].get("score", "-"))] for g in gaps[:8]]))

    # VI. Research agenda and proposed evaluation protocol
    focus = chosen or (gaps[0] if gaps else None)
    if focus:
        sol = focus["solution"]
        body.append(("section", "Research Agenda and Evaluation Protocol"))
        v = sol.get("verdict") or {}
        if chosen and v:
            body.append(("p", f"The gap “{focus['title']}” was selected for further work. Its verdict is "
                              f"{str(v.get('label', '')).lower()} with a checklist score of {v.get('score')}/100. {sol.get('summary', '')}"))
        else:
            body.append(("p", f"The most promising gap is “{focus['title']}”. {sol.get('direction', '')}"))
        if lvl["protocol"]:
            ds = [d.get("name", "") for d in focus["feasibility"].get("datasets", []) if d.get("name")][:4]
            base = [cite(x["paper_id"]) for x in sol.get("prior_attempts", []) if x.get("paper_id") in by_id][:4]
            mets = sorted({str(card_by_id[i]["card"].get("metrics", "")).strip() for i in
                           [x["paper_id"] for x in sol.get("prior_attempts", [])] + [e["paper_id"] for e in focus["evidence"]]
                           if i in card_by_id and str(card_by_id[i]["card"].get("metrics", "")).strip() not in ("", "not stated")})
            body.append(("p", "To validate a solution, we propose the following protocol, which this review does not itself "
                              "execute. Datasets: " + (", ".join(ds) if ds else "a public benchmark used by the reviewed studies")
                              + ". Baselines: " + (", ".join(base) if base else "the strongest methods in the comparison table")
                              + ". Metrics: " + ("; ".join(mets[:3]) if mets else "the metrics reported by the reviewed studies")
                              + ". The key test is performance on data unseen during training (cross-dataset or cross-generator "
                                "evaluation), so that improvement over the baselines is measured where they are reported to fail."))
        if sol.get("kind") == "plan":
            steps = sol.get("steps", [])[: lvl["steps"]]
            if steps:
                body.append(("p", "The proposed steps are: " + "; ".join(
                    f"({i}) {_clean(s.get('step', ''))} {cite(s['paper_id'])}" for i, s in enumerate(steps, 1)) + "."))
            if sol.get("must_prove_first"):
                body.append(("p", "Before this direction can be relied on, the following must be demonstrated: "
                                  + "; ".join(_clean(x) for x in sol["must_prove_first"][:4]) + "."))
        elif sol.get("roadmap"):
            body.append(("p", "A roadmap towards a solution is: " + "; ".join(
                f"({i}) {_clean(x)}" for i, x in enumerate(sol["roadmap"][: lvl["steps"]], 1)) + "."))
        _solution_methodology(project_id, focus, body, cite, full=bool(lvl["protocol"]))
        if lvl["gaps"] >= 3 and len(gaps) > 1:
            body.append(("p", "Further agenda items, in order of feasibility, are: " + "; ".join(
                [f"{g['title']} ({g['feasibility'].get('label', 'not scored')})" for g in gaps if g is not focus][:4]) + "."))
        body.append(("note", config.DISCLAIMER))

    # VII. Threats to validity (computed from the real counts)
    threats = [
        ("Database coverage", f"only {', '.join(st['databases']) or 'open academic APIs'} were searched; subscription "
                              "databases such as Scopus and Web of Science were not, so relevant studies may be missing."),
        ("Full-text access", f"{st['abstract_only']} of the {st['selected']} analysed studies were paywalled and analysed from the "
                             "abstract only, which can hide limitations stated in the body." if st["abstract_only"] else
                             "all analysed studies were read in full, but only the most relevant passages were extracted."),
        ("Automated extraction", "a language model extracted the data; this was mitigated by verifying every quotation against "
                                 "the source text and discarding unverified evidence."),
        ("Screening reliability", (f"title/abstract screening used two independent language-model passes (agreement "
                                   f"{st['agreement'] * 100:.0f}%, Cohen's kappa {st['kappa']:.2f}) with {st['conflicts']} "
                                   "disagreements resolved by a tie-break pass, but no second human reviewer; every decision and "
                                   "its reason is stored for audit.") if st.get("kappa") is not None else
                                  "screening was assisted by a language model without a second human reviewer; every decision "
                                  "and its reason is stored for audit."),
        ("Selection cap", f"{st['cap']} eligible studies were not analysed because of the review-size limit." if st["cap"]
                          else "all eligible studies within the review-size limit were analysed."),
        ("No experimental validation", "the gaps and the evaluation protocol are derived from the literature; no experiment was "
                                       "run in this review, so feasibility scores are estimates, not results."),
    ]
    body.append(("section", "Threats to Validity"))
    body.append(("p", " ".join(f"{name}: {txt[0].upper() + txt[1:]}" for name, txt in threats[: lvl["threats"]])))

    # VIII. Discussion, IX. Conclusion
    if lvl["discussion"] and text["discussion"]:
        body.append(("section", "Discussion"))
        for para in text["discussion"]:
            body.append(("p", cite.replace_ids(para)))
    body.append(("section", "Conclusion"))
    for para in text["conclusion"] or [f"This systematic review analysed {st['analysed']} studies on {p['topic']} and identified "
                                       "research gaps supported by verified evidence."]:
        body.append(("p", cite.replace_ids(para)))

    abstract = text["abstract"] or f"This paper systematically reviews research on {p['topic']} and identifies open gaps."
    if str(st["analysed"]) not in abstract or "systematic" not in abstract.lower():
        abstract = (f"This systematic literature review follows a PRISMA-style protocol: {_stats_line(st)} "
                    + abstract)
    return {
        "title": title or _review_title(text["title"] or p["topic"].title()),
        "authors": authors,
        "abstract": abstract,
        "index_terms": text["index_terms"] or ["systematic literature review"] + [w.lower() for w in p["plan"].get("keywords", [])[:4]],
        "body": body,
        "references": cite.references(),
    }


def run(project_id: int, fmt: str = "pdf", pages: int = 6, title: str = "", authors: list[dict] | None = None,
        style: str = "IEEE") -> str:
    """Generate the IEEE paper fitted to `pages` pages. Returns the file path. `style` is kept for compatibility."""
    pages = max(2, min(15, int(pages)))
    p = db.get_project(project_id)
    gaps = all_gaps(project_id)
    chosen = next((g for g in gaps if g["id"] == p.get("chosen_gap_id")), None)
    text = _llm_text(p, cards(project_id), gaps, chosen, pages)
    authors = authors or []

    best, best_pages = None, 0
    for lvl in reversed(LEVELS):
        best = build_paper(project_id, text, lvl, title, authors)
        best_pages = ieee_doc.count_pages(ieee_doc.build_pdf(best))
        if best_pages <= pages:
            break
    while best_pages > pages and (len(text["introduction"]) > 1 or text["discussion"]):
        (text["discussion"] or text["introduction"]).pop()
        best = build_paper(project_id, text, LEVELS[0], title, authors)
        best_pages = ieee_doc.count_pages(ieee_doc.build_pdf(best))

    slug = re.sub(r"[^a-z0-9]+", "_", p["topic"].lower())[:30]
    base = OUTPUT_DIR / f"p{project_id}_ieee_paper_{slug}_{pages}p"
    if fmt.lower() == "docx":
        path = ieee_doc.build_docx(best, base.with_suffix(".docx"))
    else:
        path = base.with_suffix(".pdf")
        path.write_bytes(ieee_doc.build_pdf(best))
    note = f"{best_pages} of {pages} pages"
    db.add_file(project_id, "report", f"IEEE paper ({fmt.upper()}, {note})", str(path))
    db.log_activity(project_id, NAME, f"Generated IEEE-format paper as {fmt.upper()}: {note}.")
    return str(path)
