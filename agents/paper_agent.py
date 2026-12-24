"""Agent - Experimental paper writer (IEEE conference format, any topic).
Writes the research paper for the chosen gap from a FINISHED, verified experiment: introduction from the gap
and its evidence, related work from the analysed papers, the solution methodology with numbered equations,
the dataset-selection trail, the setup, measured results (tables and figures), hypothesis tests, discussion,
limitations and conclusion.

Every number comes from the verified results (results_agent, recomputed from the raw predictions) or from the
plan. Results, discussion and conclusion are written by fixed rules from those numbers; an optional AI
paragraph is added only with a real model, and any sentence with a number that is not in the results is
removed (number guard). Without uploaded results, no paper is written."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from core import config, db, export, ieee_doc, llm
from core.config import OUTPUT_DIR
from agents import analysis_agent, colab_agent, results_agent as R
from agents.catalog import FAMILIES, cond_label, cond_short
from experiments.references import REFS

NAME = "Paper writer"
REF_TEXT = {k: t for k, t, _ in REFS}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed categorical order, proposed first
MARKS = ["D", "o", "s", "^", "v", "P"]
NUM = re.compile(r"(?<![\w\[])(\d+(?:\.\d+)?)(?![\w\]])")


def _roman(n: int) -> str:
    out = ""
    for v, r in [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        while n >= v:
            out += r
            n -= v
    return out


class Refs:
    """IEEE numbering in order of first citation. Keys: 'k:<bibkey>' (verified list), 'p:<paper id>' (analysed paper)."""

    def __init__(self, papers: dict[int, dict]):
        self.order: list[str] = []
        self.papers = papers

    def __call__(self, *keys) -> str:
        nums = []
        for k in keys:
            if not k:
                continue
            k = str(k)
            if k.startswith("p:") and int(k[2:]) not in self.papers:
                continue
            if k.startswith("k:") and k[2:] not in REF_TEXT:
                continue
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return ", ".join(f"[{n}]" for n in sorted(set(nums)))

    def inline(self, text: str) -> str:
        """Replace [k:key] markers written in the methodology library."""
        return re.sub(r"\s*\[k:(\w+)\]", lambda m: (" " + self(f"k:{m.group(1)}")) if m.group(1) in REF_TEXT else "", text)

    def references(self) -> list[str]:
        out = []
        for i, k in enumerate(self.order, 1):
            out.append(export.format_reference(self.papers[int(k[2:])], "IEEE", i) if k.startswith("p:") else f"[{i}] {REF_TEXT[k[2:]]}")
        return out


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def explain(eqs: list[dict], fix=lambda t: t) -> str:
    """Symbol explanations as readable sentences after the equations."""
    out = []
    for q in eqs:
        t = fix(q["explain"]).strip().rstrip(".")
        first = t.split(" ", 1)[0]
        symbolic = len(first) <= 3 or "_" in first or not first.isalpha()
        out.append(("Here " + t if symbolic else t[0].upper() + t[1:]) + ".")
    return " ".join(out)


def guard(text: str, allowed: set[str]) -> tuple[str, int]:
    keep, dropped = [], 0
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if all(n in allowed for n in NUM.findall(re.sub(r"\[\d+(?:,\s*\d+)*\]", "", s))):
            keep.append(s)
        else:
            dropped += 1
    return " ".join(keep), dropped


# ------------------------------------------------------------------ figures
def _figures(S: dict, L: dict, out: Path) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "savefig.dpi": 300,
                         "font.family": "DejaVu Sans", "axes.edgecolor": "#666666", "text.color": "#191919"})
    out.mkdir(parents=True, exist_ok=True)
    k, ms_ = S["primary"], S["methods"]
    scale = 100 if k in R.PCT else 1
    files = {}
    A = S["agg"]
    # Fig. 1: clean performance with error bars
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    mu = [scale * A["clean"][m][k]["mean"] for m in ms_]
    sd = [scale * A["clean"][m][k]["sd"] for m in ms_]
    for i in range(len(ms_)):   # dot plot: a truncated axis is honest for points, not for bars
        ax.errorbar(i, mu[i], yerr=sd[i], fmt=MARKS[i], color=COLORS[i], ms=6, lw=1.2, capsize=3, mec="white", mew=1)
    for i, v in enumerate(mu):
        ax.annotate(f"{v:.2f}" if scale == 100 else f"{v:.3f}", (i, v), xytext=(8, 0), textcoords="offset points", va="center", fontsize=6,
                    color="#191919")
    import textwrap
    ax.set_xticks(range(len(ms_)), [textwrap.fill(L.get(m, m), 16) for m in ms_], fontsize=6)
    ax.set_ylabel(R.METRIC_NAME.get(k, k) + R.unit(k))
    lo = min(np.array(mu) - np.array(sd))
    top = max(np.array(mu) + np.array(sd))
    bottom = max(0, lo - 0.6 * (top - lo) - 1) if scale == 100 else max(0, lo - 0.6 * (top - lo))
    ax.set_ylim(bottom, top + 0.18 * (top - bottom))
    ax.set_xlim(-0.5, len(ms_) - 0.5)
    fig.tight_layout(); f = out / "fig_clean.png"; fig.savefig(f); plt.close(fig); files["clean"] = str(f)
    # Fig. 2: primary metric under every condition
    if len(S["conditions"]) > 1:
        cs = S["conditions"]
        fig, ax = plt.subplots(figsize=(3.4, 2.1))
        for i, m in enumerate(ms_):
            y = np.array([scale * A[c][m][k]["mean"] for c in cs])
            e = np.array([scale * A[c][m][k]["sd"] for c in cs])
            ax.plot(range(len(cs)), y, color=COLORS[i], marker=MARKS[i], ms=3.5, lw=1.4, label=L.get(m, m))
            ax.fill_between(range(len(cs)), y - e, y + e, color=COLORS[i], alpha=0.12, lw=0)
        ax.set_xticks(range(len(cs)), [cond_short(c) for c in cs], rotation=30, ha="right", fontsize=5.8)
        ax.set_ylabel(R.METRIC_NAME.get(k, k) + R.unit(k))
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=5.8, handlelength=1.5,
                  columnspacing=1.0)
        fig.tight_layout(); f = out / "fig_conditions.png"; fig.savefig(f); plt.close(fig); files["conditions"] = str(f)
    return files


# ------------------------------------------------------------------ paper
def build(project_id: int, exp_id: int, title: str = "", authors: list[dict] | None = None) -> dict:
    e = colab_agent.get(exp_id)
    S = R.summary(exp_id)
    if not S or e["status"] != "finished":
        raise ValueError("No verified results have been uploaded for this experiment, so there is nothing to report yet.")
    plan = e["plan"]
    p = db.get_project(project_id)
    cs = analysis_agent.cards(project_id)
    papers = {c["paper_id"]: db.query_one("SELECT * FROM papers WHERE id=?", (c["paper_id"],)) for c in cs}
    cite = Refs({k: v for k, v in papers.items() if v})
    L = dict(plan["labels"])
    spec, ds, gap = plan["spec"], plan["dataset"], plan.get("gap") or {}
    fam = FAMILIES[spec["family"]]
    k, task, lower = S["primary"], S["task"], S["lower_is_better"]
    K = R.METRIC_NAME.get(k, k)
    ms_, prop, bases = S["methods"], S["proposed"], S["baselines"]
    A, n_seeds = S["agg"], S["n_seeds"]
    seeds_w = "seed" if n_seeds == 1 else "seeds"
    conds = S["conditions"][1:]
    figs = _figures(S, L, OUTPUT_DIR / f"exp{exp_id}_figures")
    mref = lambda m: f"k:{fam['methods'].get(m, {}).get('ref')}" if fam["methods"].get(m, {}).get("ref") else None
    dref = f"k:{ds['ref']}" if ds.get("ref") in REF_TEXT else None
    body: list[tuple] = []
    tnum: dict = {}
    fnum: dict = {}

    def tab(key, caption, rows):
        tnum[key] = len(tnum) + 1
        body.append(("table", caption, rows))

    def fig(key, path, caption):
        fnum[key] = len(fnum) + 1
        body.append(("figure", path, caption))

    def v(m, c="clean", metric=None):
        return R.ms(metric or k, A[c][m][metric or k])

    def better(a, b):
        return a < b if lower else a > b

    # gap evidence
    grow = db.query_one("SELECT * FROM gaps WHERE id=?", (gap.get("id") or 0,)) if gap.get("id") else None
    ev = db.loads(grow["evidence_json"], []) if grow else []
    ev_ids = [x["paper_id"] for x in ev if x.get("paper_id") in cite.papers][:4]

    # ---------------- I. Introduction
    body.append(("section", "Introduction"))
    body.append(("p", f"Research on {p['topic']} has produced many methods, but the literature still leaves open problems. "
                      f"A systematic review of {len(cs)} analysed studies identified the following gap: “{gap.get('title') or p['topic']}”"
                      + (f" {cite(*[f'p:{i}' for i in ev_ids])}" if ev_ids else "") + ". "
                      + (gap.get("description") or "").strip()))
    body.append(("p", f"This paper tests a solution to that gap experimentally. We cast it as a {task} problem on {ds['name']}"
                      + (f" {cite(dref)}" if dref else "") + f", compare {L[prop]} with {', '.join(L[b] for b in bases)} under identical "
                      f"data, preprocessing and {n_seeds} random {seeds_w}, and measure performance on clean test data"
                      + (" and under conditions that express the gap: " + "; ".join(cond_label(c).lower() for c in conds) if conds else "")
                      + ". The contributions are: (1) a step-by-step solution methodology with its mathematical formulation; "
                        "(2) a controlled comparison in which every metric is recomputed from raw saved predictions; "
                        "(3) paired statistical tests of pre-registered hypotheses; and (4) the complete code and predictions, so "
                        "that every number can be reproduced."))

    # ---------------- II. Related work (from the analysed papers)
    body.append(("section", "Related Work"))
    rel = []
    for c in cs[:8]:
        meth = re.sub(r"\[page \d+\]", "", (c["card"].get("method") or {}).get("summary") or "").strip().rstrip(".")
        if meth and meth.lower() != "not stated":
            rel.append(f"{c['title'].rstrip('.')} {cite('p:' + str(c['paper_id']))} {meth[0].lower() + meth[1:]}.")
    body.append(("p", " ".join(rel[:5]) if rel else f"Prior work on {p['topic']} is summarised in the review that motivated this study."))
    lims = []
    for c in cs[:8]:
        lim = re.sub(r"\[page \d+\]", "", (c["card"].get("limitations") or {}).get("summary") or "").strip().rstrip(".")
        if lim and lim.lower() != "not stated":
            lims.append(f"{lim[0].upper() + lim[1:]} {cite('p:' + str(c['paper_id']))}.")
    if lims:
        body.append(("p", "Reported limitations motivate the present study. " + " ".join(lims[:3])))
    body.append(("p", "The methods compared here are standard and well documented: "
                      + "; ".join(f"{L[m]} {cite(mref(m))}".strip() for m in ms_) + "."))

    # ---------------- III. Methodology
    body.append(("section", "Proposed Solution Methodology"))
    body.append(("subsection", "Dataset Selection"))
    trail = plan.get("dataset_trail") or []
    rej = [t for t in trail if not t["ok"] and t.get("dataset") and t.get("rank") and (not ds.get("rank") or t["rank"] <= ds["rank"])]
    if ds.get("paper_id") and ds["paper_id"] in cite.papers:
        txt = (f"The dataset was taken from the highest-ranked analysed study whose data can be downloaded automatically: "
               f"{ds['name']}, used in the rank-{ds['rank']} study {cite('p:' + str(ds['paper_id']))}.")
    else:
        txt = f"The dataset {ds['name']} was supplied by the authors because none of the datasets named in the ranked studies was openly downloadable."
    if rej:
        txt += " Higher-ranked candidates were rejected: " + "; ".join(f"{t['dataset']} (rank {t['rank']}): {t['reason']}" for t in rej[:4]) + "."
    body.append(("p", txt))
    for st in plan["methodology"]["steps"]:
        body.append(("subsection", st["title"][:1].upper() + st["title"][1:]))
        body.append(("p", cite.inline(st["text"])))
        for q in st.get("equations", []):
            body.append(("equation", q["latex"]))
        if st.get("equations"):
            body.append(("p", explain(st["equations"], cite.inline)))
    if plan["methodology"].get("algorithm"):
        body.append(("algorithm", "Experimental procedure", plan["methodology"]["algorithm"]))

    # ---------------- IV. Experimental setup
    body.append(("section", "Experimental Setup"))
    sz = S["sizes"]
    info = S.get("info") or {}
    cls = S.get("classes") or []
    body.append(("p", f"Table [[T:data]] summarises the data. After removing duplicates, {ds['name']} was split into "
                      f"{sz.get('train')} training, {sz.get('val')} validation and {sz.get('test')} test samples"
                      + (f" over {len(cls)} classes ({', '.join(cls[:6])}{', ...' if len(cls) > 6 else ''})" if cls else "")
                      + ". The automatic check found "
                      + ("no test sample in the training data." if not S["checks"] or all(c["ok"] for c in S["checks"] if c["check"].startswith("No test"))
                         else "some test samples also present in the training data (see Limitations).")))
    rows = [["Property", "Value"], ["Dataset", ds["name"]], ["Task", f"{task}" + (f", {len(cls)} classes" if cls else "")],
            ["Train / val / test", f"{sz.get('train')} / {sz.get('val')} / {sz.get('test')}"]]
    for key in ("n_features", "features", "n_numeric", "n_categorical", "dropped_duplicates", "duplicates_removed"):
        if key in info and isinstance(info[key], (int, float)) and not isinstance(info[key], bool):
            rows.append([key.replace("_", " ").capitalize(), str(info[key])])
    tab("data", "Dataset Summary", rows)
    env = S.get("environment") or {}
    hw = env.get("gpu") or "CPU"
    rows = [["Method", "Role", "Parameters", "Time / run (s)"]]
    for m in ms_:
        eff = S["efficiency"][m]
        rows.append([L[m], "proposed" if m == prop else "baseline", f"{eff['n_params']:,}" if eff.get("n_params") else "n/a",
                     f"{eff['seconds']['mean']:.1f}" if eff["seconds"]["n"] else "n/a"])
    tab("methods", "Methods Compared", rows)
    tools = [cite("k:pedregosa2011")]
    if spec["family"] == "text" and any(fam["methods"].get(m, {}).get("kind") == "transformer" for m in ms_):
        tools.append(cite("k:wolf2020", "k:paszke2019"))
    if spec["family"] == "image":
        tools.append(cite("k:wightman2019timm", "k:paszke2019"))
    body.append(("p", f"Table [[T:methods]] lists the methods. All of them were trained on the same split with seeds "
                      f"{', '.join(map(str, S['seeds']))}; for each seed every method is fitted on the same random "
                      f"{100 * S.get('train_subsample', 1.0):g}% subsample of the training split (the test set is fixed), so differences between methods are paired. The experiment ran on "
                      f"Google Colab ({hw}) in {S['total_minutes']:.1f} minutes using standard libraries {' '.join(t for t in tools if t)}."
                      + (f" To stay within the session budget, {S['budget']['seeds_used']} of {S['budget']['seeds_planned']} planned "
                         "seeds were run for every method." if S.get("budget") else "")
                      + f" The experiment code was {'written by the AI code writer and passed the automatic checks' if plan.get('code_source', '').startswith('ai') else 'the tested reference implementation'};"
                        " metrics were computed by a fixed harness and recomputed by ShodhMitra from the saved predictions."))

    # ---------------- V. Results
    body.append(("section", "Results"))
    body.append(("subsection", "Performance on Clean Test Data"))
    best = S["best_clean"]
    order = sorted(ms_, key=lambda m: A["clean"][m][k]["mean"], reverse=not lower)
    h1 = S["hypotheses"].get("H1")
    body.append(("p", f"Table [[T:clean]]" + (" and Fig. [[F:clean]]" if "clean" in figs else "") + f" report the results on clean test data "
                      f"(mean ± standard deviation over {n_seeds} {seeds_w}). The best {K} was obtained by {L[best]} ({v(best)}"
                      f"{'%' if k in R.PCT else ''}), followed by "
                      + ", ".join(f"{L[m]} ({v(m)}{'%' if k in R.PCT else ''})" for m in order if m != best) + "."
                      + (f" Paired across seeds, the proposed method differed from " + "; from ".join(
                          f"{L[r['baseline']]} by {('+' if r['mean_diff'] >= 0 else '')}{R.fmt(k, r['mean_diff'])}"
                          f"{' points' if k in R.PCT else ''}" + (f" ({_p(r['p'])})" if r["p"] is not None else "")
                          for r in h1["rows"]) + " (a positive value favours the proposed method)." if h1 else "")))
    mets = S["metrics"]
    rows = [["Method"] + [R.METRIC_NAME.get(x, x) for x in mets]]
    for m in ms_:
        rows.append([L[m] + (" *" if m == prop else "")] + [v(m, "clean", x) for x in mets])
    tab("clean", f"Clean Test Results, Mean ± SD over {n_seeds} {seeds_w.capitalize()}"
        + (" (%; R² and errors unscaled)" if task == "regression" else " (%)") + ". * Proposed", rows)
    rows = [["Method", f"{K} 95% CI"]]
    for m in ms_:
        a = A["clean"][m][k]
        rows.append([L[m], f"[{R.fmt(k, a['ci_lo'])}, {R.fmt(k, a['ci_hi'])}]" if a.get("ci_lo") is not None else "n/a (one seed)"])
    if n_seeds > 1:
        tab("ci", f"95% Confidence Intervals of {K}{R.unit(k)}", rows)
    if "clean" in figs:
        fig("clean", figs["clean"], f"{K} on clean test data (mean ± SD over {n_seeds} {seeds_w}).")
    if conds:
        body.append(("subsection", "Performance Under the Gap Conditions"))
        mr = S["most_robust"]
        wc = S["worst_condition"]
        body.append(("p", f"Table [[T:cond]]" + (" and Fig. [[F:conditions]]" if "conditions" in figs else "")
                          + f" show {K} under every condition, and Table [[T:drop]] the change relative to clean data (positive = worse). "
                          + (f"Averaged over all conditions, {L[mr]} was affected least (mean degradation {R.fmt(k, S['mean_drop'][mr]['mean'])}"
                             f"{' points' if k in R.PCT else ''}). " if mr else "")
                          + "The most damaging condition was " + "; ".join(
                              f"{cond_label(wc[m]).lower()} for {L[m]} ({R.fmt(k, S['drop'][m][wc[m]]['mean'])}{' points' if k in R.PCT else ''})"
                              for m in ms_ if m in wc) + "."))
        rows = [["Condition"] + [L[m] for m in ms_]]
        for c in S["conditions"]:
            rows.append([cond_short(c)] + [v(m, c) for m in ms_])
        tab("cond", f"{K}{R.unit(k)} Under Each Condition", rows)
        rows = [["Condition"] + [L[m] for m in ms_]]
        for c in conds:
            rows.append([cond_short(c)] + [R.ms(k, S["drop"][m][c]) for m in ms_])
        rows.append(["Mean"] + [R.ms(k, S["mean_drop"][m]) for m in ms_])
        tab("drop", f"Degradation of {K} Relative to Clean Data", rows)
        if "conditions" in figs:
            fig("conditions", figs["conditions"], f"{K} as the gap conditions are applied (mean ± SD over {n_seeds} {seeds_w}).")
    body.append(("subsection", "Hypothesis Tests"))
    body.append(("p", "Table [[T:hyp]] lists the hypotheses fixed before the experiment and their outcome. A hypothesis is supported "
                      "only if the proposed method is better than every baseline in a paired t-test across seeds at the 0.05 level."))
    rows = [["Hypothesis", "Outcome", "Evidence"]]
    for hid, h in S["hypotheses"].items():
        evd = "; ".join(f"vs {L[r['baseline']]}: {('+' if r['mean_diff'] >= 0 else '')}{R.fmt(k, r['mean_diff'])}"
                        + (f", {_p(r['p'])}" if r["p"] is not None else "") for r in h["rows"])
        rows.append([f"{hid}: {h['text']}", h["verdict"], evd])
    tab("hyp", "Hypotheses and Outcomes", rows)

    # ---------------- VI. Discussion
    body.append(("section", "Discussion"))
    disc = []
    if best == prop:
        disc.append(f"The proposed {L[prop]} achieved the best {K} on clean data, as hypothesised.")
    else:
        disc.append(f"Contrary to the expectation, {L[best]} rather than the proposed {L[prop]} achieved the best {K} on clean data, "
                    "so the gap is not solved simply by choosing the method favoured in the literature.")
    if h1:
        disc.append({"supported": "The advantage was statistically significant against every baseline.",
                     "not supported": "At least one baseline was significantly better, so H1 is rejected.",
                     "same direction, not significant": "The advantage was consistent in direction but within seed-to-seed variation, so more seeds are needed to confirm it."}
                    .get(h1["verdict"], "The paired tests were inconclusive."))
    h2 = S["hypotheses"].get("H2")
    if h2 and conds:
        mr = S["most_robust"]
        disc.append(f"Under the gap conditions, {L[mr]} degraded least, and H2 was {h2['verdict']}. "
                    + ("This indicates that the proposed method addresses the gap better than the baselines under the conditions tested."
                       if h2["verdict"] == "supported" else
                       "The gap therefore remains only partly addressed, and the conditions where every method degrades most point to the next step."))
    body.append(("p", " ".join(disc)))
    if not config.MOCK_LLM and llm.is_configured():
        extra = _llm_discussion(p, gap, S, L, plan)
        if extra:
            body.append(("p", extra))

    # ---------------- VII. Limitations
    body.append(("section", "Limitations"))
    lim = [f"The study uses one dataset ({ds['name']}) and {n_seeds} {seeds_w}; with few seeds the paired tests have low power, "
           "and the ranking may change on other data."]
    if conds:
        lim.append("The gap conditions are controlled, synthetic perturbations; they approximate but do not reproduce real-world shifts.")
    if S["failed"]:
        lim.append("Some runs failed and are excluded: " + "; ".join(f"{L.get(f['method'], f['method'])} seed {f['seed']}" for f in S["failed"]) + ".")
    if S.get("budget"):
        lim.append("Fewer seeds than planned were run to fit the free Colab session.")
    if S["warnings"]:
        lim.append("Automatic checks raised warnings: " + "; ".join(S["warnings"]) + ".")
    lim.append("Hyper-parameters were fixed in advance and not tuned per method.")
    body.append(("p", " ".join(lim)))

    # ---------------- VIII. Conclusion
    body.append(("section", "Conclusion"))
    body.append(("p", f"This paper addressed the gap “{gap.get('title') or p['topic']}” with a controlled experiment on {ds['name']}. "
                      f"{L[best]} reached the best clean-data {K} ({v(best)}{'%' if k in R.PCT else ''})"
                      + (f", {L[S['most_robust']]} was the most robust under the gap conditions" if conds and S["most_robust"] else "")
                      + f", and the hypotheses were: " + "; ".join(f"{hid} {h['verdict']}" for hid, h in S["hypotheses"].items())
                      + ". These conclusions hold for the data and settings described and should be confirmed on further datasets."))
    body.append(("note", f"Reproducibility: the code (hash {S['code_sha1']}), the configuration and the raw per-sample predictions of "
                         f"every run are in the results archive of experiment {exp_id}; every number above is recomputed from them."))

    abstract = (f"{gap.get('title') or p['topic']} is an open problem identified in a systematic review of {len(cs)} studies on "
                f"{p['topic']}. We formulate it as a {task} problem on {ds['name']} and compare {L[prop]} with "
                f"{' and '.join(L[b] for b in bases)} over {n_seeds} {seeds_w}"
                + (f" on clean data and under {len(conds)} gap conditions" if conds else "") + f". {L[best]} achieved the best {K} "
                f"({v(best)}{'%' if k in R.PCT else ''})"
                + (f" and {L[S['most_robust']]} degraded least under the gap conditions" if conds and S["most_robust"] else "")
                + ". " + " ".join(f"Hypothesis {hid} was {h['verdict']}." for hid, h in S["hypotheses"].items())
                + " All numbers are recomputed from released raw predictions.")
    terms = [p["topic"].lower()[:60], ds["name"], L[prop].lower(), "reproducibility", "statistical testing"]

    def _num(txt):
        if not isinstance(txt, str):
            return txt
        txt = re.sub(r"\[\[T:(\w+)\]\]", lambda m: _roman(tnum[m.group(1)]) if m.group(1) in tnum else "?", txt)
        return re.sub(r"\[\[F:(\w+)\]\]", lambda m: str(fnum[m.group(1)]) if m.group(1) in fnum else "?", txt)
    body = [tuple(_num(x) for x in item) if item[0] in ("p", "note") else item for item in body]
    gt = gap.get("title") or p["topic"]
    t = title or (f"{L[prop]} for {gt}: An Experimental Study on {ds['name']}" if len(gt) <= 70 else
                  f"Solving an Open Problem in {p['topic']}: An Experimental Study on {ds['name']}")
    return {"title": t, "authors": authors or [], "abstract": _num(abstract), "index_terms": terms, "body": body,
            "references": cite.references(), "_S": S}


def _llm_discussion(p, gap, S, L, plan) -> str:
    k = S["primary"]
    facts = {"clean": {L[m]: R.ms(k, S["agg"]["clean"][m][k]) for m in S["methods"]},
             "mean_degradation": {L[m]: R.fmt(k, a["mean"]) for m, a in S["mean_drop"].items()},
             "hypotheses": {h: x["verdict"] for h, x in S["hypotheses"].items()}}
    prompt = (f"Topic: {p['topic']}. Gap: {gap.get('title')}. Measured results ({R.METRIC_NAME.get(k, k)}): {facts}. Write ONE paragraph "
              "(100-150 words) interpreting what these results mean for the gap and what should be done next. Use only these "
              "numbers; add no new numbers and no claims about other datasets. No citations, no lists.")
    try:
        text = llm.complete("You are a careful scientific writer. Never invent numbers.", prompt)
    except Exception:
        return ""
    text, _ = guard(text, R.allowed_numbers(S, plan))
    return text


def number_check(paper: dict, S: dict, plan: dict) -> list[str]:
    """Numbers in the results-bearing text that are not in the verified results or the plan."""
    allowed = R.allowed_numbers(S, plan) | {str(i) for i in range(0, 101)}
    bad = []
    texts = [paper["abstract"]] + [x[1] for x in paper["body"] if x[0] == "p"]
    for t in texts:
        for n in NUM.findall(re.sub(r"\[\d+(?:,\s*\d+)*\]", "", t)):
            if n not in allowed and "." in n:
                bad.append(n)
    for x in paper["body"]:
        if x[0] == "table":
            for row in x[2][1:]:
                for cell in row[1:]:
                    for n in NUM.findall(cell.replace(",", "")):
                        if n not in allowed and "." in n:
                            bad.append(n)
    return bad


def run(project_id: int, exp_id: int, fmt: str = "pdf", title: str = "", authors: list[dict] | None = None) -> str:
    paper = build(project_id, exp_id, title, authors)
    paper.pop("_S", None)
    slug = f"p{project_id}_experimental_paper_exp{exp_id}"
    pdf = ieee_doc.build_pdf(paper)
    if fmt.lower() == "docx":
        path = ieee_doc.build_docx(paper, OUTPUT_DIR / f"{slug}.docx")
    else:
        path = OUTPUT_DIR / f"{slug}.pdf"
        path.write_bytes(pdf)
    pages = ieee_doc.count_pages(pdf)
    db.add_file(project_id, "report", f"Experimental IEEE paper ({fmt.upper()}, {pages} pages)", str(path))
    db.log_activity(project_id, NAME, f"Wrote the experimental paper from experiment #{exp_id} ({pages} pages).")
    return str(path)
