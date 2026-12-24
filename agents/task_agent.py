"""Agent - Task planner.
From the chosen gap, the chosen dataset and the analysed papers it decides: the data type (tabular, text,
image), the task (classification or regression), target and input columns, the proposed method and two
baselines (from the methods the papers used and the best results they reported), the test conditions that
measure the gap, metrics, seeds and the time budget. The AI may refine the method and condition choice, but
only within what the code templates and the harness support, so the plan can always run."""
from __future__ import annotations

import re

from core import db, llm
from agents import analysis_agent
from agents.catalog import FAMILIES, GAP_CONDITIONS

NAME = "Task planner"
NUM = re.compile(r"(\d{2}(?:\.\d+)?)\s*%")

SYSTEM = ("You are an experimental-design assistant. You choose, from fixed lists, the methods and test conditions that "
          "best test a research gap. Return only JSON.")
PROMPT = """Topic: {topic}
Research gap: {gap}
Gap description: {desc}
Dataset: {dataset} ({modality}, {task}, target '{target}')
Methods the analysed papers used (key: label, papers using it, best reported %): {evidence}
Allowed method keys: {methods}
Allowed condition kinds and values: {conditions}

Return JSON: {{"proposed": "<method key>", "baselines": ["<key>", "<key>"],
 "conditions": ["<kind>_<value>", ...], "why_conditions": "one sentence: how these conditions measure the gap"}}
Use 2 to 4 conditions. The proposed method should be the strongest method supported by the papers.
"""


def method_evidence(project_id: int, family: str) -> dict[str, dict]:
    ms = FAMILIES[family]["methods"]
    out: dict[str, dict] = {}
    for rank, c in enumerate(analysis_agent.cards(project_id), 1):
        card = c["card"]
        text = " ".join(str((card.get(k) or {}).get(f, "")) for k in ("method", "results") for f in ("summary", "quote")) + " " + c["title"]
        res = " ".join(str((card.get("results") or {}).get(f, "")) for f in ("summary", "quote"))
        nums = [float(x) for x in NUM.findall(res) if 50 <= float(x) <= 100]
        for k, m in ms.items():
            if re.search(m["re"], text, re.I):
                e = out.setdefault(k, {"papers": [], "best": None, "best_rank": None})
                e["papers"].append({"rank": rank, "paper_id": c["paper_id"], "reported": max(nums) if nums else None})
                if nums and (e["best"] is None or max(nums) > e["best"]):
                    e["best"], e["best_rank"] = max(nums), rank
    return out


def _allowed_methods(family: str, task: str) -> list[str]:
    return [k for k, m in FAMILIES[family]["methods"].items() if m.get("task", task) == task
            and not (task == "regression" and k in ("logistic_regression",))]


def pick_methods(ev: dict, family: str, task: str) -> tuple[str, list[str], str]:
    allowed = _allowed_methods(family, task)
    ev = {k: v for k, v in ev.items() if k in allowed}
    labels = {k: m["label"] for k, m in FAMILIES[family]["methods"].items()}
    if ev:
        proposed = max(ev, key=lambda k: ((ev[k]["best"] or 0), len(ev[k]["papers"]), -min(p["rank"] for p in ev[k]["papers"])))
        e = ev[proposed]
        why = (f"{labels[proposed]} is used by {len(e['papers'])} of the analysed papers"
               + (f", and the highest result reported with it is {e['best']:g}% (rank-{e['best_rank']} paper)." if e["best"] is not None
                  else f" (best-ranked: rank {min(p['rank'] for p in e['papers'])}); no comparable percentage was reported."))
    else:
        proposed = FAMILIES[family]["defaults"][task][0]
        why = f"No supported method was named in the analysed papers, so {labels[proposed]} is used as a strong standard choice."
    kinds = {k: FAMILIES[family]["methods"][k]["kind"] for k in allowed}
    others = sorted((k for k in ev if k != proposed), key=lambda k: min(p["rank"] for p in ev[k]["papers"]))
    base = [k for k in others if kinds[k] != kinds[proposed]] + [k for k in others if kinds[k] == kinds[proposed]]
    for k in FAMILIES[family]["defaults"][task]:
        if k != proposed and k not in base:
            base.append(k)
    base = [k for k in base if k in allowed][:2]
    return proposed, base, why


def pick_conditions(gap: dict, family: str) -> tuple[list[str], str]:
    text = f"{gap.get('title', '')} {gap.get('description', '')}"
    allowed = FAMILIES[family]["conditions"]
    kinds = []
    for rx, ks in GAP_CONDITIONS:
        if re.search(rx, text, re.I):
            kinds += [k for k in ks if k in allowed and k not in kinds]
    if not kinds:
        conds = FAMILIES[family]["default_conditions"]
        return list(conds), "The gap does not name a specific condition, so standard stress tests for this data type are used."
    conds = [f"{k}_{v}" for k in kinds[:3] for v in allowed[k]][:5]
    return conds, "The conditions were chosen because the gap concerns " + ", ".join(k.replace("_", " ") for k in kinds[:3]) + "."


def _valid_cond(c: str, family: str) -> bool:
    kind, _, v = c.rpartition("_")
    try:
        return kind in FAMILIES[family]["conditions"] and float(v) in [float(x) for x in FAMILIES[family]["conditions"][kind]]
    except ValueError:
        return False


def plan(project_id: int, gap: dict, ds: dict) -> dict:
    p = db.get_project(project_id)
    family = ds.get("modality") or "tabular"
    task = ds.get("task") or "classification"
    if family not in FAMILIES or (family != "tabular" and task != "classification"):
        raise ValueError(f"{family} {task} is not supported yet; supported: tabular classification/regression, "
                         "text classification and image classification.")
    ev = method_evidence(project_id, family)
    proposed, base, why = pick_methods(ev, family, task)
    conds, why_c = pick_conditions(gap, family)
    labels = {k: m["label"] for k, m in FAMILIES[family]["methods"].items()}
    # the AI may refine the choice, within the allowed lists
    data = llm.complete_json(SYSTEM, PROMPT.format(
        topic=p["topic"], gap=gap.get("title", ""), desc=gap.get("description", ""), dataset=ds["name"], modality=family, task=task,
        target=ds.get("target"), methods=", ".join(_allowed_methods(family, task)),
        evidence="; ".join(f"{k}: {labels[k]}, {len(v['papers'])} papers, best {v['best']}" for k, v in ev.items()) or "none",
        conditions="; ".join(f"{k}: {v}" for k, v in FAMILIES[family]["conditions"].items())), default={})
    allowed = _allowed_methods(family, task)
    if data.get("proposed") in allowed and data["proposed"] != proposed and data["proposed"] in ev:
        proposed = data["proposed"]
        why = f"{labels[proposed]} was chosen from the methods used in the analysed papers as the strongest fit for the gap."
        base = [b for b in base if b != proposed][:2]
    ai_conds = [c for c in (data.get("conditions") or []) if isinstance(c, str) and _valid_cond(c, family)]
    if len(ai_conds) >= 2:
        conds, why_c = ai_conds[:5], str(data.get("why_conditions") or why_c)
    methods = [proposed] + [b for b in base if b != proposed]
    seeds = FAMILIES[family]["seeds"]
    spec = dict(family=family, task=task, target=ds.get("target"), text_column=ds.get("text_column"), image_column=ds.get("image_column"),
                dataset=dict(ds["source"]), methods=methods, conditions=["clean"] + conds, split_seed=1234,
                epochs=3 if family == "text" else 5, max_samples=20000 if family == "text" else (10000 if family == "image" else None),
                input_size=224, lr=2e-5 if family == "text" else 1e-4, max_len=128, drop_columns=[])
    primary = ("f1_macro" if task == "classification" else "rmse")
    return dict(spec=spec, proposed=proposed, baselines=methods[1:], model_why=why, conditions_why=why_c, primary=primary,
                labels={m: labels[m] for m in methods}, model_evidence={k: v["papers"] for k, v in ev.items()}, seeds=seeds,
                train_subsample=0.9, budget_minutes=170)
