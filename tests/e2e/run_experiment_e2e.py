"""End-to-end test of the v7 "solve the gap" workflow on two NON-IMAGE topics (no API key, no GPU).

For each topic (medical tabular: breast cancer diagnosis; text: SMS spam detection):
  1. literature pipeline on a synthetic corpus (fake paper APIs, offline demo LLM);
  2. dataset choice by walking down the ranking (Hub/OpenML lookups disabled: only catalogue datasets with
     an exact public source can be chosen, private ones such as MIMIC-III or Kaggle are skipped with a reason);
  3. task, methods and conditions from the papers; methodology with equations; experiment code written by the
     code writer (in demo mode it returns the reference implementation), checked statically and dry-run here;
  4. the generated Colab notebook is EXECUTED here with a Jupyter kernel on the real public dataset;
  5. the results zip is uploaded and verified (tampered copies must be rejected), the paper is written
     (PDF + DOCX), and every number is checked against values recomputed from the raw predictions.
Plus: a deliberately broken AI code version must be caught by the dry run and repaired.

usage: python tests/e2e/run_experiment_e2e.py <out_dir> [medical] [spam]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_review as RR  # noqa: E402  (temporary data dir, MOCK_LLM, fake paper sources)
import sim_llm  # noqa: E402
import topics  # noqa: E402
from core import auth, db, mock_llm  # noqa: E402

mock_llm.mock_answer = sim_llm.mock_answer      # generic demo LLM, not the image-topic simulator
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/e2e_v7").resolve()
OUT.mkdir(parents=True, exist_ok=True)
CHECKS: list[tuple[str, str, bool, str]] = []
TOPIC = ""


def ck(name, ok, detail=""):
    CHECKS.append((TOPIC, name, bool(ok), str(detail)))
    print(("PASS " if ok else "FAIL ") + f"[{TOPIC}] {name}" + (f" ({detail})" if detail else ""), flush=True)
    return ok


def make_pdf(path: Path, r: dict, extra=None) -> bytes:
    import textwrap
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4)
    y = 800
    for line in [r["title"], "", "Abstract"] + re.split(r"(?<=\.)\s+", r["abstract"]) + ["", "5. Discussion"] + (r.get("body") or []):
        for piece in textwrap.wrap(line, 95) or [""]:
            c.drawString(40, y, piece)
            y -= 16
    c.showPage()
    c.save()
    return path.read_bytes()


RR.make_pdf = make_pdf


def new_project(t: dict) -> int:
    user = auth.login("evaluator", "secret123") or (auth.register("evaluator", "secret123") and auth.login("evaluator", "secret123"))
    return db.execute("""INSERT INTO projects (user_id, topic, objectives, domain, year_from, year_to, deep_papers, created_at, updated_at)
                         VALUES (?,?,?,?,?,?,?,?,?)""", (user["id"], t["topic"], t["objectives"], "Computer science / AI", 2015, 2025,
                                                        10, db.now(), db.now()))


def offline(url, timeout=15):
    raise OSError("offline test: Hugging Face and OpenML lookups are disabled")


def run_topic(key: str, t: dict) -> None:
    global TOPIC
    TOPIC = key
    from agents import codegen_agent, colab_agent, dataset_agent, paper_agent, report_agent, results_agent
    from agents.analysis_agent import cards
    from agents.gap_agent import all_gaps
    from core import equations
    from graph import workflow
    out = OUT / key
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    RR.install_fakes(t["corpus"], scale=False)
    pid = new_project(t)
    workflow.run(pid, "planning", "screening")
    workflow.run(pid, "reader", "validation")
    gaps = all_gaps(pid)
    ck("Literature pipeline produced gaps", bool(gaps), f"{len(gaps)} gaps; {len(cards(pid))} analysed papers")
    gap = gaps[-1] if len(gaps) > 1 else gaps[0]          # the researcher picks a gap (not necessarily the first)
    db.execute("UPDATE projects SET chosen_gap_id=? WHERE id=?", (gap["id"], pid))

    dataset_agent.FETCH = offline
    pick = dataset_agent.choose(pid)
    trail, ds = pick["trail"], pick["dataset"]
    json.dump(trail, open(out / "dataset_trail.json", "w"), indent=1)
    ck("Dataset search starts at the rank-1 paper", trail and trail[0]["rank"] == 1)
    ck("Every dataset check has a reason", all(x.get("reason") for x in trail), f"{len(trail)} checks")
    ck("An accessible public dataset was chosen", ds is not None, ds and f"{ds['name']} from the rank-{ds['rank']} paper")
    skipped = [x for x in trail if x.get("dataset") and not x["ok"]]
    if skipped:
        ck("Private / inaccessible datasets were skipped with the reason", True, "; ".join(f"{x['dataset']} (rank {x['rank']}): {x['reason']}" for x in skipped[:3]))

    # deliberately broken AI code: the dry run must catch it and the repair must fix it
    os.environ["MOCK_BAD_CODE"] = "1"
    t0 = time.time()
    eid = colab_agent.save_plan(pid, gap["id"])
    os.environ.pop("MOCK_BAD_CODE")
    plan = colab_agent.get(eid)["plan"]
    checks = plan["code_checks"]
    ck("Broken AI code was caught by the dry run", any(not c["ok"] and "demo bug" in c["message"] for c in checks),
       " -> ".join(f"{c['version']}: {'ok' if c['ok'] else 'failed'}" for c in checks))
    ck("The code was repaired automatically and passed the dry run", plan["code_source"] == "ai-repaired" and plan["code_dry"] == "passed",
       f"source {plan['code_source']}, dry run {plan['code_dry']} ({time.time() - t0:.0f} s)")
    ck("Plan: task, proposed method, baselines and conditions", plan["proposed"] and len(plan["baselines"]) == 2 and len(plan["spec"]["conditions"]) >= 3,
       f"{plan['spec']['family']} {plan['spec']['task']}; proposed {plan['labels'][plan['proposed']]}; "
       f"baselines {[plan['labels'][b] for b in plan['baselines']]}; conditions {plan['spec']['conditions']}")
    steps = plan["methodology"]["steps"]
    neq = sum(len(s["equations"]) for s in steps)
    ck("Methodology has solution steps with equations", len(steps) >= 7 and neq >= 10, f"{len(steps)} steps, {neq} equations")
    ck("Every methodology equation renders", all(equations.valid(q["latex"]) for s in steps for q in s["equations"]))
    ck("An invalid AI equation was dropped", not any("cases" in q["latex"] for s in steps for q in s["equations"]))
    ck("No image-specific wording in a non-image plan", not re.search(r"real.vs.fake|AI-generated image|generator", json.dumps(plan["methodology"]), re.I))
    (out / "experiment.py").write_text(plan["code"])

    # "Fix the code" with an error pasted from Colab
    fix = codegen_agent.repair(pid, plan["code"].replace("def load_data", "def load_data_broken"), "RuntimeError: demo bug in Colab")
    ck("'Fix the code' returns checked, working code", fix["ok"] and fix.get("dry") == "passed", fix["checks"][-1]["message"][:80])

    nbp = Path(colab_agent.notebook(eid))
    nb = json.loads(nbp.read_text())
    ck("Notebook is valid and asks for a GPU only when needed", (nb["metadata"].get("accelerator") == "GPU") == bool(plan["gpu"]),
       f"{nbp.name}; GPU needed: {plan['gpu']}")
    shutil.copy(nbp, out / nbp.name)

    import nbformat
    from nbclient import NotebookClient
    ovf = out / "test_overrides.json"
    ovf.write_text(json.dumps(dict(output_dir=str(out / "colab_run"))))
    os.environ.update(SHODHMITRA_NOTEBOOK_TEST="1", SHODHMITRA_TEST_OVERRIDES=str(ovf))
    nbo = nbformat.read(str(nbp), as_version=4)
    t1 = time.time()
    NotebookClient(nbo, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(out)}}).execute()
    nbformat.write(nbo, str(out / "executed_notebook.ipynb"))
    zipf = out / "shodhmitra_results.zip"
    outs = "".join(o.get("text", "") for c in nbo.cells for o in c.get("outputs", []))
    ck("Notebook self-check passed", "SELF-CHECK PASSED" in outs)
    ck("Notebook ran end to end and produced the results zip", zipf.exists(), f"{(time.time() - t1) / 60:.1f} min on this CPU")

    # tampered uploads must be rejected
    def tampered(name, fn):
        p = out / name
        with zipfile.ZipFile(zipf) as zi, zipfile.ZipFile(p, "w") as zo:
            for it in zi.infolist():
                zo.writestr(it, fn(it.filename, zi.read(it.filename)))
        return p.read_bytes()

    def other_plan(n, d):
        if n.endswith("results/run.json"):
            j = json.loads(d)
            j["plan_id"] = "someother"
            return json.dumps(j).encode()
        return d

    def edited_metric(n, d):
        if n.endswith("done.json") and "seed0" in n:
            j = json.loads(d)
            for c in j["metrics"].values():
                for m in c:
                    c[m] = round(c[m] + 0.05, 6)
            return json.dumps(j).encode()
        return d
    for name, fn, what in (("other_plan.zip", other_plan, "results from another plan"), ("edited.zip", edited_metric, "edited metrics")):
        try:
            results_agent.import_zip(eid, tampered(name, fn))
            ck(f"Upload with {what} is rejected", False)
        except results_agent.ResultsError as e:
            ck(f"Upload with {what} is rejected", True, str(e)[:110])
    S = results_agent.import_zip(eid, zipf.read_bytes())
    for c in S["checks"]:
        ck("Upload check: " + c["check"], c["ok"], c["detail"][:100])

    # paper
    authors = report_agent.parse_authors("ShodhMitra Test Run | Offline end-to-end test | - | - | -")
    pdf = paper_agent.run(pid, eid, "pdf", "", authors)
    docx = paper_agent.run(pid, eid, "docx", "", authors)
    shutil.copy(pdf, out / f"experimental_paper_{key}.pdf")
    shutil.copy(docx, out / f"experimental_paper_{key}.docx")
    paper = paper_agent.build(pid, eid, "", authors)
    plan = colab_agent.get(eid)["plan"]
    bad = paper_agent.number_check(paper, S, plan)
    ck("Every decimal number in the paper comes from the verified results or the plan", not bad, f"unmatched: {bad[:8]}" if bad else "")
    independent(paper, S, Path(colab_agent.get(eid)["run_dir"]))
    if shutil.which("pdftotext"):
        txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
        (out / "paper.txt").write_text(txt)
        ck("PDF has numbered equations, an algorithm and no unresolved references",
           "Algorithm 1" in txt and "[[" not in txt and "(10)" in txt and " ? " not in txt)
        ck("PDF contains no image-topic text", not re.search(r"AI-generated image|real vs\.? fake|CIFAKE|diffusion", txt, re.I))


def independent(paper, S, run_dir: Path):
    """Recompute the primary metric per method from the raw .npz files with scikit-learn, independently of the app,
    and check that the clean-data table shows exactly these values."""
    import numpy as np
    from sklearn.metrics import f1_score, mean_squared_error
    k = S["primary"]
    vals = {}
    for d in sorted((run_dir / "runs").glob("*__seed*")):
        m = d.name.split("__seed")[0]
        for f in d.glob("pred_*.npz"):
            z = np.load(f)
            if str(z["condition"]) != "clean":
                continue
            v = f1_score(z["y_true"], z["y_pred"], average="macro") if k == "f1_macro" else np.sqrt(mean_squared_error(z["y_true"], z["y_pred"]))
            vals.setdefault(m, []).append(v)
    tab = next(x for x in paper["body"] if x[0] == "table" and x[1].startswith("Clean Test Results"))
    col = tab[2][0].index({"f1_macro": "Macro-F1", "rmse": "RMSE"}[k])
    ok, det = True, []
    for row in tab[2][1:]:
        cell = row[col]
        mean = float(cell.split("±")[0])
        match = [m for m, a in vals.items() if abs((100 * np.mean(a) if k == "f1_macro" else np.mean(a)) - mean) < 0.006]
        ok &= bool(match)
        det.append(f"{row[0]} {cell}")
    ck("Clean-results table equals an independent scikit-learn recomputation from the raw predictions", ok, "; ".join(det))


def write():
    lines = ["# v7 end-to-end checks (two non-image topics)", "",
             "Synthetic paper corpora, offline demo LLM, notebooks executed on this CPU with the real public datasets.", "",
             "| Topic | Check | Result | Detail |", "|---|---|---|---|"]
    lines += [f"| {t} | {n} | {'PASS' if ok else 'FAIL'} | {d.replace('|', '/')} |" for t, n, ok, d in CHECKS]
    lines += ["", f"{sum(c[2] for c in CHECKS)} of {len(CHECKS)} checks pass."]
    (OUT / "experiment_checks.md").write_text("\n".join(lines))


def main():
    t0 = time.time()
    which = sys.argv[2:] or ["medical", "spam"]
    for key in which:
        run_topic(key, {"medical": topics.MEDICAL, "spam": topics.SPAM}[key])
    write()
    print(f"total {(time.time() - t0) / 60:.1f} min; {sum(c[2] for c in CHECKS)}/{len(CHECKS)} pass")
    return 0 if all(c[2] for c in CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
