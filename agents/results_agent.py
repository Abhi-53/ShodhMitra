"""Agent - Results checker and analyst (any task).
Imports shodhmitra_results.zip from Colab, checks it, and computes every number the paper may state.

Checks: the results belong to this plan (plan id) and this code (code hash); no test sample was found in the
training data; every method and seed finished (failed runs are listed); and every metric is RECOMPUTED here
from the raw saved predictions and must match what the notebook reported. Then: mean, standard deviation and
95% t-interval over seeds per method, condition and metric; the drop under each gap condition; paired t-tests
of the proposed method against every baseline; and a verdict for each hypothesis. No LLM is used here."""
from __future__ import annotations

import io
import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np

from core import db
from core.config import EXPERIMENTS_DIR
from experiments import harness

NAME = "Results checker"
MAX_ZIP = 500 * 1024 * 1024
LOWER_IS_BETTER = {"rmse", "mae"}
METRIC_NAME = {"accuracy": "Accuracy", "f1_macro": "Macro-F1", "precision_macro": "Precision", "recall_macro": "Recall",
               "roc_auc": "ROC-AUC", "rmse": "RMSE", "mae": "MAE", "r2": "R²"}
PCT = {"accuracy", "f1_macro", "precision_macro", "recall_macro", "roc_auc"}


class ResultsError(ValueError):
    pass


# ------------------------------------------------------------------ formatting helpers (shared with the paper)
def fmt(metric: str, x: float, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{100 * x:.{d}f}" if metric in PCT else f"{x:.{max(d, 3) if abs(x) < 10 else d}f}"


def ms(metric: str, a: dict, d: int = 2) -> str:
    if not a or a.get("n", 0) == 0:
        return "n/a"
    return f"{fmt(metric, a['mean'], d)} ± {fmt(metric, a['sd'], d)}" if a["n"] > 1 else fmt(metric, a["mean"], d)


def unit(metric: str) -> str:
    return " (%)" if metric in PCT else ""


# ------------------------------------------------------------------ import
def _safe_extract(data: bytes, dest: Path) -> None:
    if len(data) > MAX_ZIP:
        raise ResultsError("The results file is larger than 500 MB.")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ResultsError("This is not a zip file. Upload shodhmitra_results.zip from the notebook.")
    total = 0
    for info in z.infolist():
        name = info.filename
        if name.startswith("/") or ".." in Path(name).parts:
            raise ResultsError(f"Unsafe path in the zip: {name}")
        total += info.file_size
        if total > 4 * MAX_ZIP:
            raise ResultsError("The results file unpacks to more than 2 GB.")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    z.extractall(dest)
    # accept a zip that wraps everything in one folder
    if not (dest / "results" / "run.json").exists():
        subs = [p for p in dest.iterdir() if p.is_dir() and (p / "results" / "run.json").exists()]
        if subs:
            for p in subs[0].iterdir():
                shutil.move(str(p), dest / p.name)


def import_zip(exp_id: int, data: bytes) -> dict:
    """Unpack, verify and analyse an uploaded results zip. Raises ResultsError if it cannot be used."""
    from agents import colab_agent
    e = colab_agent.get(exp_id)
    if not e:
        raise ResultsError("Experiment not found.")
    dest = EXPERIMENTS_DIR / f"exp{exp_id}" / "results_upload"
    _safe_extract(data, dest)
    if not (dest / "results" / "run.json").exists():
        raise ResultsError("results/run.json is missing: the experiment did not finish. Run the last notebook cells again "
                           "(finished runs are skipped) and upload the new zip.")
    S = analyse(dest, e["plan"])
    if S["errors"]:
        db.execute("UPDATE experiments SET status='rejected', run_dir=? WHERE id=?", (str(dest), exp_id))
        db.log_activity(e["project_id"], NAME, f"Rejected results of experiment #{exp_id}: {'; '.join(S['errors'])}")
        raise ResultsError("The results did not pass the checks: " + "; ".join(S["errors"]))
    (dest / "results" / "analysis.json").write_text(json.dumps(S, indent=1, default=float))
    db.execute("UPDATE experiments SET status='finished', run_dir=?, finished_at=? WHERE id=?", (str(dest), db.now(), exp_id))
    db.log_activity(e["project_id"], NAME, f"Imported and verified results of experiment #{exp_id}: {len(S['methods'])} methods, "
                                           f"{len(S['conditions'])} conditions, {S['n_seeds']} seeds.")
    return S


def summary(exp_id: int) -> dict | None:
    from agents import colab_agent
    e = colab_agent.get(exp_id)
    if not e or e["status"] != "finished" or not e.get("run_dir"):
        return None
    f = Path(e["run_dir"]) / "results" / "analysis.json"
    return json.loads(f.read_text()) if f.exists() else analyse(Path(e["run_dir"]), e["plan"])


# ------------------------------------------------------------------ statistics
def agg(values: list[float]) -> dict:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    n = len(v)
    if n == 0:
        return dict(n=0, mean=float("nan"), sd=float("nan"), ci_lo=None, ci_hi=None, values=[])
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    lo = hi = None
    if n > 1:
        from scipy import stats
        h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
        lo, hi = mean - h, mean + h
    return dict(n=n, mean=mean, sd=sd, ci_lo=lo, ci_hi=hi, values=[float(x) for x in v])


def paired_p(diffs: list[float]) -> float | None:
    if len(diffs) < 2:
        return None
    d = np.asarray(diffs, dtype=float)
    if np.allclose(d, d[0]):
        return 0.0 if abs(d[0]) > 1e-12 else 1.0
    from scipy import stats
    return float(stats.ttest_1samp(d, 0).pvalue)


def verdict(diffs_by_baseline: dict[str, list[float]]) -> tuple[str, list[dict]]:
    """diffs are oriented so that > 0 favours the proposed method."""
    rows, better, worse = [], [], []
    for b, d in diffs_by_baseline.items():
        p = paired_p(d)
        m = float(np.mean(d)) if d else float("nan")
        rows.append(dict(baseline=b, mean_diff=m, p=p, n=len(d)))
        if p is not None and p < 0.05:
            (better if m > 0 else worse).append(b)
    n = min((len(d) for d in diffs_by_baseline.values()), default=0)
    if not diffs_by_baseline or n == 0:
        return "inconclusive (no paired runs)", rows
    if worse:
        return "not supported", rows
    if len(better) == len(diffs_by_baseline):
        return "supported", rows
    if n < 2:
        return "inconclusive (single seed)", rows
    if all(r["mean_diff"] > 0 for r in rows):
        return "same direction, not significant", rows
    return "not supported" if all(r["mean_diff"] <= 0 for r in rows) else "inconclusive", rows


# ------------------------------------------------------------------ analysis
def _load_runs(run_dir: Path, task: str) -> tuple[dict, list[dict], list[str]]:
    runs, failed, errors = {}, [], []
    for d in sorted((run_dir / "runs").glob("*__seed*")):
        if (d / "failed.json").exists() and not (d / "done.json").exists():
            failed.append(json.loads((d / "failed.json").read_text()))
            continue
        if not (d / "done.json").exists():
            continue
        done = json.loads((d / "done.json").read_text())
        recomputed = {}
        for f in sorted(d.glob("pred_*.npz")):
            z = np.load(f, allow_pickle=False)
            c = str(z["condition"])
            score = z["y_score"] if z["y_score"].size else None
            recomputed[c] = harness.metrics(task, z["y_true"], z["y_pred"], score)
            recomputed[c]["_n"] = int(len(z["y_true"]))
        for c, mets in done.get("metrics", {}).items():
            for k, v in mets.items():
                r = recomputed.get(c, {}).get(k)
                if r is None or (math.isfinite(v) and abs(r - v) > 1e-6 * max(1, abs(v))):
                    errors.append(f"{done['method']} seed {done['seed']}, {c}: reported {k} {v} but the saved predictions give {r}")
        runs[(done["method"], int(done["seed"]))] = dict(done=done, metrics=recomputed)
    return runs, failed, errors


def analyse(run_dir: Path, plan: dict) -> dict:
    run = json.loads((run_dir / "results" / "run.json").read_text())
    errors, warnings, checks = [], [], []

    def chk(name, ok, detail, hard=True):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))
        if not ok:
            (errors if hard else warnings).append(f"{name}: {detail}")

    chk("Results belong to this plan", run.get("plan_id") == plan.get("plan_id"),
        f"plan id in the results {run.get('plan_id')}, plan id in the app {plan.get('plan_id')}"
        + ("" if run.get("plan_id") == plan.get("plan_id") else " (download the current notebook and run it again)"))
    chk("Code is the reviewed version", run.get("code_sha1") == plan.get("code_sha1"),
        f"code hash {run.get('code_sha1')} (expected {plan.get('code_sha1')})", hard=False)
    task = run["task"]
    methods, conditions = list(run["methods"]), list(run["conditions"])
    sizes = run.get("sizes", {})
    ov = int(run.get("overlap_test_train", 0) or 0)
    chk("No test sample in the training data", ov == 0, f"{ov} of {sizes.get('test', '?')} test samples also occur in training data",
        hard=ov > 0.01 * max(1, sizes.get("test", 1)))
    runs, failed, rec_err = _load_runs(run_dir, task)
    chk("Metrics recomputed from raw predictions match", not rec_err,
        "all metrics match" if not rec_err else f"{len(rec_err)} mismatches, e.g. {rec_err[0]}")
    seeds = sorted({s for _, s in runs})
    missing = [(m, s) for m in methods for s in run.get("seeds", seeds) if (m, s) not in runs]
    chk("Every method and seed finished", not missing,
        "all runs finished" if not missing else "missing: " + ", ".join(f"{m} seed {s}" for m, s in missing), hard=False)
    bad_n = [(m, s) for (m, s), r in runs.items() if r["metrics"].get("clean", {}).get("_n") not in (None, sizes.get("test"))]
    chk("Every run was scored on the full test set", not bad_n,
        "yes" if not bad_n else ", ".join(f"{m} seed {s}" for m, s in bad_n))
    if methods[0] not in {m for m, _ in runs}:
        errors.append("the proposed method has no finished run")
    primary = plan.get("primary") or ("f1_macro" if task == "classification" else "rmse")
    lower = primary in LOWER_IS_BETTER
    metric_names = (["accuracy", "f1_macro", "precision_macro", "recall_macro", "roc_auc"] if task == "classification"
                    else ["rmse", "mae", "r2"])
    # seeds that every method finished: used for paired comparisons
    common = [s for s in seeds if all((m, s) in runs for m in methods)]
    per = {c: {m: {k: [runs[(m, s)]["metrics"].get(c, {}).get(k) for s in seeds if (m, s) in runs and c in runs[(m, s)]["metrics"]]
                   for k in metric_names} for m in methods} for c in conditions}
    A = {c: {m: {k: agg([x for x in per[c][m][k] if x is not None]) for k in metric_names} for m in methods} for c in conditions}
    metric_names = [k for k in metric_names if any(A["clean"][m][k]["n"] for m in methods)]

    def val(m, s, c, k=primary):
        return runs[(m, s)]["metrics"].get(c, {}).get(k)

    # degradation per condition: positive = worse than clean
    drop = {}
    for m in methods:
        for c in conditions[1:]:
            vals = [((val(m, s, c) - val(m, s, "clean")) if lower else (val(m, s, "clean") - val(m, s, c)))
                    for s in seeds if (m, s) in runs and val(m, s, c) is not None and val(m, s, "clean") is not None]
            drop.setdefault(m, {})[c] = agg(vals)
    mean_drop = {m: agg([float(np.mean([(val(m, s, c) - val(m, s, "clean")) if lower else (val(m, s, "clean") - val(m, s, c))
                                         for c in conditions[1:]])) for s in seeds if (m, s) in runs]) for m in methods} if len(conditions) > 1 else {}
    # hypotheses
    prop, bases = methods[0], methods[1:]
    sign = -1 if lower else 1
    hyp = {}
    for h in plan.get("hypotheses", []):
        if h["kind"] == "clean":
            d = {b: [sign * (val(prop, s, "clean") - val(b, s, "clean")) for s in common] for b in bases}
        elif h["kind"] == "robust" and len(conditions) > 1:
            def md(m, s):
                return float(np.mean([(val(m, s, c) - val(m, s, "clean")) if lower else (val(m, s, "clean") - val(m, s, c)) for c in conditions[1:]]))
            d = {b: [md(b, s) - md(prop, s) for s in common] for b in bases}
        else:
            continue
        v, rows = verdict(d)
        hyp[h["id"]] = dict(text=h["text"], verdict=v, rows=rows)
    best_clean = (min if lower else max)(methods, key=lambda m: A["clean"][m][primary]["mean"] if A["clean"][m][primary]["n"] else (math.inf if lower else -math.inf))
    most_robust = min(mean_drop, key=lambda m: mean_drop[m]["mean"] if mean_drop[m]["n"] else math.inf) if mean_drop else None
    worst_cond = {m: max(drop[m], key=lambda c: drop[m][c]["mean"] if drop[m][c]["n"] else -math.inf) for m in drop} if drop else {}
    eff = {m: dict(seconds=agg([runs[(m, s)]["done"]["seconds"] for s in seeds if (m, s) in runs]),
                   n_params=next((runs[(m, s)]["done"].get("n_params") for s in seeds if (m, s) in runs), None),
                   notes=next((runs[(m, s)]["done"].get("notes") for s in seeds if (m, s) in runs), "")) for m in methods}
    return dict(task=task, primary=primary, lower_is_better=lower, metrics=metric_names, methods=methods, proposed=prop,
                baselines=bases, conditions=conditions, seeds=seeds, paired_seeds=common, n_seeds=len(seeds), sizes=sizes,
                classes=run.get("classes"), info=run.get("info", {}), environment=run.get("environment", {}),
                budget=run.get("budget"), train_subsample=run.get("train_subsample", 1.0), total_minutes=run.get("total_minutes"), harness=run.get("harness"),
                code_sha1=run.get("code_sha1"), agg=A, drop=drop, mean_drop=mean_drop, hypotheses=hyp, best_clean=best_clean,
                most_robust=most_robust, worst_condition=worst_cond, efficiency=eff, failed=[dict(method=f["method"], seed=f["seed"],
                error=f["error"].strip().splitlines()[-1][:200]) for f in failed], checks=checks, errors=errors, warnings=warnings)


def allowed_numbers(S: dict, plan: dict) -> set[str]:
    """Every number any text may state (number guard for AI-written sentences)."""
    nums: set[str] = set()

    def add(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)) and math.isfinite(x):
            for v in (x, 100 * x, abs(x), 100 * abs(x)):
                for d in (0, 1, 2, 3):
                    nums.add(f"{v:.{d}f}")
        elif isinstance(x, dict):
            for y in x.values():
                add(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                add(y)
    add({k: v for k, v in S.items() if k not in ("checks",)})
    add({k: v for k, v in plan.items() if k in ("spec", "seeds", "budget_minutes")})
    return nums
