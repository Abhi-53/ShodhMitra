"""Experiments: the researcher picks a gap from the findings; ShodhMitra picks an openly downloadable dataset
from the ranked papers, plans the methods and test conditions, writes the methodology with equations and the
experiment code for that gap (checked and dry-run), and builds a Google Colab notebook. The researcher runs it,
uploads the results file, and the paper is written from the verified, measured results."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st

from agents import codegen_agent, colab_agent, paper_agent, report_agent, results_agent as R
from agents.catalog import cond_label
from agents.gap_agent import all_gaps
from core import db
from views import state, ui

SOURCE = {"ai": "written by the AI for this gap", "ai-repaired": "written by the AI and repaired after a failed check",
          "template": "the tested reference implementation (the AI version did not pass the checks)"}


def _methodology(plan: dict) -> None:
    meth = plan.get("methodology") or {}
    n = 0
    for i, s in enumerate(meth.get("steps", []), 1):
        st.markdown(f"**Step {i}. {s['title']}**" + ("  ·  *AI-written, equations checked*" if s.get("ai") else ""))
        st.markdown(re.sub(r"\s*\[k:\w+\]", "", s["text"]))
        for q in s.get("equations", []):
            n += 1
            c1, c2 = st.columns([12, 1])
            c1.latex(q["latex"])
            c2.markdown(f"({n})")
            st.caption(re.sub(r"\s*\[k:\w+\]", "", q["explain"]))
    if meth.get("algorithm"):
        st.markdown("**Algorithm 1. Experimental procedure**")
        st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(meth["algorithm"], 1)))


def _trail_table(trail: list[dict]) -> None:
    if trail:
        st.dataframe(pd.DataFrame([{"Rank": t["rank"], "Paper": t["title"][:70], "Dataset": t.get("dataset") or "-",
                                    "Accessible": "yes" if t["ok"] else "no", "Reason": t["reason"]} for t in trail]),
                     hide_index=True, width="stretch")


def _plan_view(e: dict) -> None:
    plan = e["plan"]
    ds, spec, L = plan["dataset"], plan["spec"], plan["labels"]
    t1, t2, t3, t4 = st.tabs(["Methodology", "Dataset", "Methods and conditions", "Experiment code"])
    with t1:
        _methodology(plan)
    with t2:
        src = spec["dataset"]
        where = {"sklearn": f"scikit-learn `{src.get('id')}`", "openml": f"OpenML dataset {src.get('id')}",
                 "hf": f"[{src.get('id')}](https://huggingface.co/datasets/{src.get('id')})", "csv": f"[CSV file]({src.get('url')})"}.get(src["source"], src["source"])
        st.markdown(f"**Chosen:** {ds['name']} " + (f"from the rank-{ds['rank']} paper" if ds.get("rank") else "(entered by you)")
                    + f", loaded from {where}." + (f" {ds['note']}." if ds.get("note") else ""))
        st.caption(f"{spec['family'].capitalize()} {spec['task']}, target column `{spec['target']}`"
                   + (f", text column `{spec['text_column']}`" if spec.get("text_column") else "")
                   + (f", image column `{spec['image_column']}`" if spec.get("image_column") else "") + ".")
        st.markdown("**How the dataset was chosen** (walking down the paper ranking until one is openly downloadable)")
        _trail_table(plan.get("dataset_trail", []))
    with t3:
        st.markdown(f"**Proposed:** {L[plan['proposed']]}  ·  **Baselines:** {', '.join(L[b] for b in plan['baselines'])}")
        st.caption(plan.get("model_why", ""))
        st.markdown("**Test conditions that measure the gap**")
        st.markdown("\n".join(f"- {cond_label(c)}" for c in spec["conditions"]))
        st.caption(plan.get("conditions_why", ""))
        c = st.columns(4)
        ui.kpi(c[0], len(plan["seeds"]), "Seeds", "#6366F1", "#8B5CF6")
        ui.kpi(c[1], "T4 GPU" if plan.get("gpu") else "CPU", "Colab runtime", "#0EA5E9", "#6366F1")
        ui.kpi(c[2], f"≤ {plan['budget_minutes'] / 60:.1f} h", "Time budget", "#10B981", "#0EA5E9")
        ui.kpi(c[3], R.METRIC_NAME.get(plan["primary"], plan["primary"]), "Primary metric", "#F59E0B", "#EF4444")
        st.markdown("**Hypotheses (fixed before any result exists)**")
        for h in plan["hypotheses"]:
            st.markdown(f"- **{h['id']}**: {h['text']}")
    with t4:
        st.markdown(f"The code is {SOURCE.get(plan.get('code_source'), plan.get('code_source'))}. Version `{plan['code_sha1']}`.")
        st.dataframe(pd.DataFrame([{"Version": c["version"], "Check": c["stage"], "Result": "pass" if c["ok"] else "fail",
                                    "Detail": c["message"][-300:]} for c in plan.get("code_checks", [])]), hide_index=True, width="stretch")
        if plan.get("code_dry") == "skipped":
            st.caption("The dry run could not run on this computer (a package or the dataset download is unavailable here); "
                       "the notebook runs the same 2-minute self-check in Colab before the full experiment.")
        st.code(plan["code"], language="python")
        _fix(e)


def _fix(e: dict) -> None:
    st.markdown("**Fix the code**: paste the error printed by the notebook's self-check (between the ✂ lines).")
    err = st.text_area("Error from Colab", key=f"err{e['id']}", height=140)
    if st.button("Fix the code and check it", key=f"fix{e['id']}") and err.strip():
        with st.spinner("Repairing the code and re-running the checks"):
            res = codegen_agent.repair(e["project_id"], e["plan"]["code"], err)
        if res["ok"]:
            colab_agent.update_code(e["id"], res)
            st.success("Fixed and checked. Download the new notebook below and run that one.")
            st.rerun()
        else:
            st.error("No working fix was found: " + res["checks"][-1]["message"][-300:])


def _colab_steps(e: dict) -> None:
    nb = colab_agent.notebook(e["id"])
    gpu = e["plan"].get("gpu")
    st.subheader("Run it on Google Colab (free)")
    c1, c2 = st.columns([1, 2])
    c1.download_button("Download Colab notebook", Path(nb).read_bytes(), file_name=Path(nb).name,
                       mime="application/x-ipynb+json", type="primary", width="stretch")
    c2.markdown("1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → choose the file.\n"
                + ("2. **Runtime → Change runtime type → T4 GPU → Save**, then **Runtime → Run all**.\n" if gpu else
                   "2. **Runtime → Run all** (these methods need no GPU).\n")
                + "3. If the self-check fails, paste its error under **Experiment code → Fix the code**.\n"
                  "4. When it finishes, `shodhmitra_results.zip` downloads; upload it below.")


def _upload(e: dict) -> None:
    st.subheader("Upload the results")
    f = st.file_uploader("shodhmitra_results.zip from Colab", type=["zip"], key=f"res{e['id']}")
    if f and st.button("Check and import results", type="primary"):
        with st.spinner("Checking the file and recomputing every metric from the raw predictions"):
            try:
                R.import_zip(e["id"], f.getvalue())
            except R.ResultsError as ex:
                st.error(str(ex))
                return
        st.success("Results verified.")
        st.rerun()


def _results(p: dict, e: dict, S: dict) -> None:
    L, k = e["plan"]["labels"], S["primary"]
    K = R.METRIC_NAME.get(k, k)
    A = S["agg"]
    st.subheader("Measured results")
    c = st.columns(4)
    ui.kpi(c[0], R.fmt(k, A["clean"][S["proposed"]][k]["mean"]) + ("%" if k in R.PCT else ""), f"{L[S['proposed']]} {K}", "#6366F1", "#8B5CF6")
    ui.kpi(c[1], L[S["best_clean"]], f"Best {K} (clean)", "#0EA5E9", "#6366F1")
    ui.kpi(c[2], L[S["most_robust"]] if S.get("most_robust") else "-", "Most robust", "#10B981", "#0EA5E9")
    ui.kpi(c[3], S["n_seeds"], "Seeds", "#F59E0B", "#EF4444")
    st.markdown(f"**{K}{R.unit(k)} per condition, mean ± SD over seeds**")
    st.dataframe(pd.DataFrame([{"Condition": cond_label(cn), **{L[m]: R.ms(k, A[cn][m][k]) for m in S["methods"]}}
                               for cn in S["conditions"]]), hide_index=True, width="stretch")
    st.markdown("**Hypotheses**")
    for hid, h in S["hypotheses"].items():
        st.markdown(f"- **{hid}** ({h['verdict']}): {h['text']}")
    with st.expander("Checks on the uploaded results"):
        st.dataframe(pd.DataFrame([{"Check": x["check"], "Result": "pass" if x["ok"] else "warning", "Detail": x["detail"]}
                                   for x in S["checks"]]), hide_index=True, width="stretch")
    st.subheader("Write the research paper")
    with st.form(f"paper{e['id']}"):
        title = st.text_input("Title (leave empty for a suggested title)")
        authors = st.text_area("Authors, one per line: Name | Department | Organization | City, Country | Email")
        fmt = st.radio("Format", ["PDF", "DOCX"], horizontal=True)
        go = st.form_submit_button("Write paper from the measured results", type="primary")
    if go:
        with st.spinner("Writing the paper"):
            path = paper_agent.run(p["id"], e["id"], fmt.lower(), title, report_agent.parse_authors(authors))
        st.download_button(f"Download {fmt}", Path(path).read_bytes(), file_name=Path(path).name, type="primary")


def render() -> None:
    p = state.require_project()
    if not p:
        return
    ui.hero("Experiments", "Solve a gap you choose: dataset from the ranked papers, methodology with equations, "
                           "experiment code written and checked for that gap, a free Colab run, and a paper from the measured results.")
    if not db.query_one("SELECT 1 FROM analyses WHERE project_id=?", (p["id"],)):
        st.info("Run the literature pipeline first (Dashboard): the experiment is planned from the analysed papers.")
        return
    gaps = all_gaps(p["id"])
    e = colab_agent.latest(p["id"])
    key = f"ds_override{p['id']}"
    with st.expander("Plan a new experiment" if e else "Plan the experiment", expanded=not e):
        opts = [g["id"] for g in gaps] or [None]
        default = opts.index(p.get("chosen_gap_id")) if p.get("chosen_gap_id") in opts else 0
        gid = st.selectbox("Gap to solve (from the findings)", opts, index=default,
                           format_func=lambda i: next((g["title"] for g in gaps if g["id"] == i), p["topic"]))
        g = next((x for x in gaps if x["id"] == gid), None)
        if g and g.get("description"):
            st.caption(g["description"])
        ov = st.session_state.get(key, "")
        if ov:
            st.caption(f"Dataset entered by you: {ov}")
        if st.button("Plan experiment and write the code", type="primary"):
            with st.spinner("Choosing the dataset, methods and conditions, writing the methodology and the code, and test-running "
                            "the code (up to a few minutes)"):
                try:
                    colab_agent.save_plan(p["id"], gid, ov or None)
                except colab_agent.NoDataset as ex:
                    st.session_state[f"nodata{p['id']}"] = (str(ex), ex.trail)
                    st.rerun()
                except ValueError as ex:
                    st.error(str(ex))
                    return
            st.session_state.pop(f"nodata{p['id']}", None)
            st.rerun()
        nd = st.session_state.get(f"nodata{p['id']}")
        if nd:
            st.warning(nd[0])
            _trail_table(nd[1])
        v = st.text_input("Use a different public dataset (optional): Hugging Face id (owner/name), OpenML name, or CSV link (add | target column)",
                          placeholder="e.g. stanfordnlp/imdb", key=f"dsin{p['id']}")
        if st.button("Use this dataset") and v.strip():
            st.session_state[key] = v.strip()
            st.rerun()
    if not e:
        return
    st.subheader(f"Experiment #{e['id']}: {e['plan']['gap'].get('title') or p['topic']}")
    _plan_view(e)
    S = R.summary(e["id"]) if e["status"] == "finished" else None
    if S:
        _results(p, e, S)
        with st.expander("Upload a new results file"):
            _upload(e)
        return
    _colab_steps(e)
    _upload(e)
