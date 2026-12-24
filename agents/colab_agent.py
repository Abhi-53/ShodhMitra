"""Agent - Experiment planner and notebook builder.
For the gap the researcher chose: dataset (dataset_agent), task and methods (task_agent), methodology with
equations (methodology_agent), experiment code (codegen_agent), then a self-contained Google Colab notebook
that runs a 2-minute self-check and the full experiment and downloads shodhmitra_results.zip."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from core import db
from core.config import EXPERIMENTS_DIR
from agents import codegen_agent, dataset_agent, methodology_agent, task_agent
from agents.gap_agent import all_gaps

NAME = "Experiment planner"
HARNESS = Path(__file__).resolve().parents[1] / "experiments" / "harness.py"


class NoDataset(ValueError):
    def __init__(self, msg, trail):
        super().__init__(msg)
        self.trail = trail


def _gap(project_id: int, gap_id: int | None) -> dict:
    gaps = all_gaps(project_id)
    p = db.get_project(project_id)
    gid = gap_id or p.get("chosen_gap_id")
    g = next((x for x in gaps if x["id"] == gid), None) or next((x for x in gaps if x.get("recommended")), None) or (gaps[0] if gaps else None)
    return g or {"id": None, "title": p["topic"], "description": p.get("objectives", ""), "solution": {}}


def make_plan(project_id: int, gap_id: int | None = None, dataset_ref: str | None = None, dry: bool = True,
              extra_env: dict | None = None) -> dict:
    gap = _gap(project_id, gap_id)
    pick = dataset_agent.choose(project_id)
    ds = pick["dataset"]
    if dataset_ref:
        ds, why = dataset_agent.manual(dataset_ref)
        if not ds:
            raise NoDataset(why, pick["trail"])
    if not ds:
        raise NoDataset("None of the datasets named in the ranked papers can be downloaded automatically (see the checks "
                        "below). Enter a public dataset to use instead.", pick["trail"])
    tp = task_agent.plan(project_id, gap, ds)
    plan = dict(gap={k: gap.get(k) for k in ("id", "title", "description")}, solution=gap.get("solution") or {},
                dataset=ds, dataset_trail=pick["trail"], **tp)
    gpu = tp["spec"]["family"] in ("image",) or any(m in ("distilbert", "bert", "roberta", "deberta") for m in tp["spec"]["methods"])
    plan["gpu"] = gpu
    hyps = [dict(id="H1", kind="clean", text=f"{tp['labels'][tp['proposed']]} achieves a better {_mname(tp['primary'])} than every "
                                              "baseline on clean test data.")]
    if len(tp["spec"]["conditions"]) > 1:
        hyps.append(dict(id="H2", kind="robust", text=f"{tp['labels'][tp['proposed']]} loses less {_mname(tp['primary'])} than every "
                                                       "baseline under the gap conditions."))
    plan["hypotheses"] = hyps
    plan["methodology"] = methodology_agent.build(project_id, plan)
    cg = codegen_agent.generate(project_id, plan, dry=dry, extra_env=extra_env)
    plan["code"], plan["code_source"], plan["code_checks"], plan["code_dry"] = cg["code"], cg["source"], cg["checks"], cg.get("dry")
    plan["code_sha1"] = cg["sha1"]
    if cg.get("meta", {}).get("labels"):
        plan["labels"].update(cg["meta"]["labels"])
    if cg.get("meta", {}).get("methods"):
        plan["methods_in_code"] = cg["meta"]["methods"]
    plan["plan_id"] = hashlib.sha1(json.dumps({k: plan.get(k) for k in ("spec", "seeds", "train_subsample")}, sort_keys=True, default=str).encode()
                                   + plan["code_sha1"].encode()).hexdigest()[:12]
    return plan


def _mname(m: str) -> str:
    return {"f1_macro": "macro-F1", "accuracy": "accuracy", "rmse": "RMSE", "roc_auc": "ROC-AUC"}.get(m, m)


def save_plan(project_id: int, gap_id: int | None = None, dataset_ref: str | None = None, **kw) -> int:
    plan = make_plan(project_id, gap_id, dataset_ref, **kw)
    eid = db.execute("INSERT INTO experiments (project_id, profile, status, plan_json, created_at) VALUES (?,?,?,?,?)",
                     (project_id, "colab", "planned", db.dumps(plan), db.now()))
    db.log_activity(project_id, NAME, f"Experiment plan #{eid}: {plan['dataset']['name']}, {len(plan['spec']['methods'])} methods, "
                                      f"{len(plan['spec']['conditions'])} conditions, code: {plan['code_source']}.")
    return eid


def get(exp_id: int) -> dict | None:
    r = db.query_one("SELECT * FROM experiments WHERE id=?", (exp_id,))
    if r:
        r["plan"] = db.loads(r.pop("plan_json"), {})
    return r


def latest(project_id: int) -> dict | None:
    r = db.query_one("SELECT id FROM experiments WHERE project_id=? AND profile='colab' ORDER BY id DESC LIMIT 1", (project_id,))
    return get(r["id"]) if r else None


def update_code(exp_id: int, res: dict) -> None:
    e = get(exp_id)
    plan = e["plan"]
    plan.setdefault("code_history", []).append(dict(sha1=plan["code_sha1"], source=plan["code_source"]))
    plan.update(code=res["code"], code_source=res["source"], code_sha1=res["sha1"], code_checks=plan["code_checks"] + res["checks"])
    plan["plan_id"] = hashlib.sha1(json.dumps({k: plan.get(k) for k in ("spec", "seeds", "train_subsample")}, sort_keys=True, default=str).encode()
                                   + plan["code_sha1"].encode()).hexdigest()[:12]
    db.execute("UPDATE experiments SET plan_json=?, status='planned' WHERE id=?", (db.dumps(plan), exp_id))


def _md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def _code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


def notebook(exp_id: int) -> str:
    e = get(exp_id)
    plan = e["plan"]
    spec = plan["spec"]
    L = plan["labels"]
    gpu = plan.get("gpu")
    cfg = dict(plan_id=plan["plan_id"], code_sha1=plan["code_sha1"], seeds=plan["seeds"], train_subsample=plan.get("train_subsample", 0.9), budget_minutes=plan["budget_minutes"],
               output_dir="/content/shodhmitra_run")
    pkgs = ["datasets"] if spec["dataset"]["source"] in ("hf", "hf_disk") else []
    if spec["family"] == "text" and any(m in ("distilbert", "bert", "roberta", "deberta") for m in spec["methods"]):
        pkgs += ["transformers", "accelerate"]
    if spec["family"] == "image":
        pkgs += ["timm"]
    title = f"ShodhMitra experiment #{exp_id}: {plan['gap'].get('title') or plan['dataset']['name']}"
    cells = [
        _md(f"# {title}\n\n"
            f"**Dataset:** {plan['dataset']['name']} ({plan['dataset'].get('note') or plan['dataset']['source'].get('source')})  \n"
            f"**Task:** {spec['family']} {spec['task']}, target `{spec['target']}`  \n"
            f"**Methods:** {', '.join(L.get(m, m) for m in spec['methods'])} (proposed: {L.get(plan['proposed'], plan['proposed'])})  \n"
            f"**Test conditions:** {', '.join(spec['conditions'])}  \n**Seeds:** {len(plan['seeds'])}\n\n"
            "### How to run\n"
            + ("1. **Runtime → Change runtime type → T4 GPU → Save**.\n" if gpu else
               "1. A normal CPU runtime is enough for these methods (a GPU is not needed).\n")
            + "2. **Runtime → Run all**. The first part is a 2-minute self-check of the code.\n"
              "3. If the self-check fails, copy the error it prints into ShodhMitra → Experiments → **Fix the code**, "
              "download the new notebook and run that one.\n"
              "4. At the end `shodhmitra_results.zip` downloads. Upload it on the Experiments page.\n\n"
              "Do not edit the code or configuration cells: the app checks that the results belong to this plan."),
        _code("USE_DRIVE = False   # True: keep progress in Google Drive (survives a disconnect)\n"
              "import os, json, sys\n"
              "TEST = os.environ.get('SHODHMITRA_NOTEBOOK_TEST') == '1'\n"
              "if not TEST:\n"
              + ("    import torch\n"
                 "    assert torch.cuda.is_available(), 'No GPU: choose Runtime > Change runtime type > T4 GPU, then run again.'\n" if gpu else "")
              + (f"    !pip -q install {' '.join(pkgs)}\n" if pkgs else "    pass\n")),
        _code("OUT = '/content/shodhmitra_run'\n"
              "if USE_DRIVE and not TEST:\n"
              "    from google.colab import drive\n"
              "    drive.mount('/content/drive')\n"
              f"    OUT = '/content/drive/MyDrive/shodhmitra_exp{exp_id}'\n"),
        _code("%%writefile harness.py\n" + HARNESS.read_text()),
        _code("%%writefile experiment.py\n" + plan["code"]),
        _code("CONFIG = json.loads(r'''" + json.dumps(cfg, indent=1) + "''')\n"
              "CONFIG['output_dir'] = OUT\n"
              "if TEST:\n"
              "    CONFIG.update(json.load(open(os.environ['SHODHMITRA_TEST_OVERRIDES'])))\n"
              "import importlib, harness, experiment\n"
              "importlib.reload(harness); importlib.reload(experiment)\n"),
        _md("### Step 1: self-check (about 2 minutes)"),
        _code("import traceback\n"
              "try:\n"
              "    harness.self_check(experiment)\n"
              "except Exception:\n"
              "    print('SELF-CHECK FAILED. Copy everything between the lines into ShodhMitra > Experiments > Fix the code.')\n"
              "    print('-----8<-----'); traceback.print_exc(); print('-----8<-----')\n"
              "    raise\n"),
        _md("### Step 2: full experiment"),
        _code("RESULTS = harness.run(experiment, CONFIG)\n"),
        _code("try:\n"
              "    from google.colab import files\n"
              "    files.download(RESULTS)\n"
              "except ImportError:\n"
              "    print('Results file:', RESULTS)\n"),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                                       "colab": {"provenance": []}, **({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}} if gpu else {})},
          "nbformat": 4, "nbformat_minor": 0}
    for c in nb["cells"]:
        c["source"] = c["source"].splitlines(keepends=True)
    out = EXPERIMENTS_DIR / f"exp{exp_id}"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"shodhmitra_experiment_{exp_id}_{plan['code_sha1'][:6]}.ipynb"
    text = json.dumps(nb, indent=1)
    if not (f.exists() and f.read_text() == text):
        f.write_text(text)
        db.add_file(e["project_id"], "notebook", f"Colab notebook (experiment {exp_id}, code {plan['code_sha1'][:6]})", str(f))
    db.execute("UPDATE experiments SET run_dir=? WHERE id=?", (str(out), exp_id))
    return str(f)
