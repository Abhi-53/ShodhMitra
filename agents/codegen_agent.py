"""Agent - Experiment code writer.
Writes experiment.py for the chosen gap. The AI writes the code from the plan, using the tested template for
the data type as a reference and a fixed contract (see experiments/harness.py). Every version is checked:
  1. it parses and defines SPEC, TASK, METHODS, CONDITIONS, load_data and run_method;
  2. it does not call anything unsafe (shell, process, deleting files, eval/exec, sockets);
  3. a small dry run (the harness self-check) on this computer, when the packages and the internet are available.
A failing version is sent back to the AI with the error (up to two repairs); if it still fails, the tested
template is used. The same repair runs when the user pastes an error from Colab."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pprint
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from core import db, llm

NAME = "Code writer"
ROOT = Path(__file__).resolve().parents[1] / "experiments"
REQUIRED = ("SPEC", "TASK", "METHODS", "CONDITIONS", "load_data", "run_method")
FORBIDDEN = [(r"\bsubprocess\b", "starts processes"), (r"\bos\.system\b|\bos\.popen\b", "runs shell commands"),
             (r"shutil\.rmtree|os\.remove|os\.unlink|os\.rmdir", "deletes files"), (r"(?<![\w.])eval\(|(?<![\w.])exec\(", "runs eval/exec"),
             (r"__import__\(|importlib\.import_module\(", "imports dynamically"), (r"\bsocket\b", "opens sockets"),
             (r"requests\.(post|put|delete)|urllib\.request\.Request\([^)]*data=", "sends data to the internet"),
             (r"^\s*[!%]", "contains notebook shell or magic commands")]
NET_ERR = re.compile(r"URLError|ConnectionError|ConnectTimeout|NameResolution|Temporary failure in name resolution|"
                     r"getaddrinfo|Network is unreachable|ProxyError|403 Forbidden|HTTPError|LocalEntryNotFoundError|"
                     r"OfflineModeIsEnabled|MaxRetryError|SSLError|ReadTimeout|Couldn't reach|Max retries", re.I)

SYSTEM = ("You are an expert research engineer. You write one complete, runnable Python module (experiment.py) that tests a "
          "research gap, following an exact contract. Use only the dataset and methods in the plan. Never print or invent "
          "results. Return only the code in one ```python block.")
PROMPT = """Research topic: {topic}
Research gap: {gap}
Gap description: {desc}
Proposed method: {proposed} ({proposed_label}); baselines: {baselines}.
How the conditions test the gap: {why_cond}

CONTRACT (the fixed harness imports your module and relies on exactly this):
- SPEC = <the dict below, unchanged>
- TASK = "classification" or "regression"; METHODS = list of method keys, METHODS[0] = the proposed method;
  CONDITIONS = list starting with "clean"; optional LABELS = {{method key: readable name}}.
- load_data(smoke: bool) -> {{"train": (X, y), "val": (X, y), "test": (X, y), "classes": list or None, "info": dict}}.
  With smoke=True use at most a few hundred samples so the self-check takes under 2 minutes.
  Remove duplicate samples before splitting; never let a test sample into training.
- run_method(method, data, seed, smoke) -> {{"predictions": {{condition: {{"y_true": ..., "y_pred": ..., "y_score": ... or None}}}},
  "n_params": int or None, "notes": str}}. Return predictions for every condition; y_true of "clean" covers the whole test set.
  Classification: y_pred are class indices, y_score class probabilities (n x k). Regression: y_score None.
- Do not set seeds, compute metrics, save files or call the harness: the harness does that.
- No shell commands, no subprocess, no deleting files, no eval/exec.

SPEC = {spec}

REFERENCE IMPLEMENTATION for this data type (tested; adapt it so the proposed method addresses the gap, for example a
gap-specific variant of the proposed method, but keep the contract):
```python
{template}
```
"""
REPAIR = """The experiment code below failed. Fix it and return the complete corrected module in one ```python block.
Keep the contract and SPEC unchanged.

ERROR:
{error}

CODE:
```python
{code}
```
"""


def template_code(spec: dict) -> str:
    src = (ROOT / "templates" / f"{spec['family']}.py").read_text()
    return src.replace("__SPEC__", pprint.pformat(spec, width=110, sort_dicts=False))


def _extract(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    return max(m, key=len).strip() + "\n" if m else (text or "").strip() + "\n"


def static_check(code: str) -> list[str]:
    problems = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    problems += [f"missing top-level definition: {n}" for n in REQUIRED if n not in names]
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("load_data", "run_method")):
        want = {"load_data": 1, "run_method": 4}[fn.name]
        if len(fn.args.args) != want:
            problems.append(f"{fn.name} must take {want} argument(s)")
    for rx, why in FORBIDDEN:
        if re.search(rx, code, re.M):
            problems.append(f"unsafe code: {why}")
    return problems


def dry_run(code: str, timeout: int = 300, extra_env: dict | None = None) -> tuple[str, str, dict]:
    """('passed' | 'failed' | 'skipped', message, meta). Runs the harness self-check in a separate process."""
    with tempfile.TemporaryDirectory(prefix="sm_dry_") as d:
        Path(d, "experiment.py").write_text(code)
        Path(d, "harness.py").write_text((ROOT / "harness.py").read_text())
        script = ("import json, harness, experiment\n"
                  "harness.self_check(experiment)\n"
                  "print('@@META' + json.dumps({'methods': list(experiment.METHODS), 'conditions': list(experiment.CONDITIONS),"
                  " 'task': experiment.TASK, 'labels': dict(getattr(experiment, 'LABELS', {}) or {})}))\n")
        env = dict(os.environ, PYTHONPATH=d, **(extra_env or {}))
        try:
            r = subprocess.run([sys.executable, "-c", script], cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "failed", f"The self-check took longer than {timeout} s (the smoke run must be small).", {}
    out = r.stdout + "\n" + r.stderr
    if r.returncode == 0 and "@@META" in r.stdout:
        meta = json.loads(r.stdout.split("@@META", 1)[1].splitlines()[0])
        return "passed", "Self-check passed on this computer.", meta
    tail = "\n".join(out.strip().splitlines()[-25:])
    mod = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", out)
    if mod:
        return "skipped", f"package '{mod.group(1)}' is not installed on this computer; the notebook checks the code in Colab first.", {}
    if NET_ERR.search(out):
        return "skipped", "the dataset or model could not be downloaded from this computer; the notebook checks the code in Colab first.", {}
    return "failed", tail, {}


def _ask(prompt: str) -> str:
    try:
        return _extract(llm.complete(SYSTEM, prompt))
    except Exception:
        return ""


def check(code: str, dry: bool = True, extra_env: dict | None = None) -> dict:
    probs = static_check(code)
    if probs:
        return dict(ok=False, stage="static", message="; ".join(probs))
    if not dry:
        return dict(ok=True, stage="static", message="Static checks passed (dry run not requested).", dry="skipped")
    st, msg, meta = dry_run(code, extra_env=extra_env)
    return dict(ok=st != "failed", stage="dry-run", dry=st, message=msg, meta=meta)


def generate(project_id: int, plan: dict, dry: bool = True, extra_env: dict | None = None) -> dict:
    """Returns {'code', 'source': 'ai'|'ai-repaired'|'template', 'checks': [...], 'dry': status}."""
    p = db.get_project(project_id)
    spec = plan["spec"]
    tmpl = template_code(spec)
    gap = plan.get("gap") or {}
    checks = []
    code = _ask(PROMPT.format(topic=p["topic"], gap=gap.get("title", ""), desc=gap.get("description", ""),
                              proposed=plan["proposed"], proposed_label=plan["labels"][plan["proposed"]],
                              baselines=", ".join(plan["labels"][b] for b in plan["baselines"]), why_cond=plan.get("conditions_why", ""),
                              spec=pprint.pformat(spec, width=110, sort_dicts=False), template=tmpl))
    source, res = "ai", None
    for attempt in range(3):
        if not code.strip():
            checks.append(dict(version="AI code" if attempt == 0 else f"AI repair {attempt}", ok=False, stage="ai",
                               message="the AI returned no code"))
            break
        r = check(code, dry, extra_env)
        checks.append(dict(version="AI code" if attempt == 0 else f"AI repair {attempt}", **{k: r[k] for k in ("ok", "stage", "message")}))
        if r["ok"]:
            res = dict(code=code, source=source, checks=checks, dry=r.get("dry"), meta=r.get("meta", {}))
            break
        if attempt < 2:
            code = _ask(REPAIR.format(error=r["message"][-3000:], code=code))
            source = "ai-repaired"
    if res is None:   # fall back to the tested template
        r = check(tmpl, dry, extra_env)
        checks.append(dict(version="tested template", **{k: r[k] for k in ("ok", "stage", "message")}))
        res = dict(code=tmpl, source="template", checks=checks, dry=r.get("dry"), meta=r.get("meta", {}), ok=r["ok"])
    res.setdefault("ok", True)
    res["sha1"] = hashlib.sha1(res["code"].encode()).hexdigest()[:12]
    db.log_activity(project_id, NAME, f"Experiment code ready ({res['source']}, dry run: {res.get('dry')}) after {len(checks)} checks.")
    return res


def repair(project_id: int, code: str, error: str, dry: bool = True, extra_env: dict | None = None) -> dict:
    """Fix code with an error the user copied from Colab."""
    checks = []
    new = _ask(REPAIR.format(error=error[-4000:], code=code))
    if new.strip() and new.strip() != code.strip():
        r = check(new, dry, extra_env)
        checks.append(dict(version="AI repair", **{k: r[k] for k in ("ok", "stage", "message")}))
        if r["ok"]:
            db.log_activity(project_id, NAME, "Repaired the experiment code from a Colab error.")
            return dict(code=new, source="ai-repaired", checks=checks, ok=True, dry=r.get("dry"),
                        sha1=hashlib.sha1(new.encode()).hexdigest()[:12])
    checks.append(dict(version="AI repair", ok=False, stage="ai", message="no working fix was produced"))
    return dict(code=code, source="unchanged", checks=checks, ok=False)
