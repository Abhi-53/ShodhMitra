"""ShodhMitra experiment harness (fixed code, embedded in every generated Colab notebook).

The experiment code written for a gap (experiment.py) must define:
    SPEC        dict   the plan the app made (task, dataset, methods, conditions, metrics)
    TASK        str    "classification" or "regression"
    METHODS     list   method keys; METHODS[0] is the proposed method
    CONDITIONS  list   test conditions; "clean" first
    load_data(smoke: bool) -> {"train": (X, y), "val": (X, y), "test": (X, y), "classes": list | None, "info": dict}
    run_method(method: str, data: dict, seed: int, smoke: bool) ->
        {"predictions": {condition: {"y_true": array, "y_pred": array, "y_score": array | None}},
         "n_params": int | None, "notes": str}

The harness, not the generated code, sets the seeds, checks the outputs, computes every metric from the raw
predictions, checks for train/test overlap, times the runs, keeps the run inside the session budget, saves
everything and zips it. A 2-minute self-check (smoke=True) runs before the full experiment.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import random
import sys
import time
import traceback
import zipfile

import numpy as np

HARNESS_VERSION = "7.1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ metrics (the app recomputes these too)
def metrics(task: str, y_true, y_pred, y_score=None) -> dict:
    from sklearn import metrics as M
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if task == "regression":
        err = y_pred.astype(float) - y_true.astype(float)
        return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
                "r2": float(M.r2_score(y_true, y_pred))}
    out = {"accuracy": float(M.accuracy_score(y_true, y_pred)),
           "f1_macro": float(M.f1_score(y_true, y_pred, average="macro")),
           "precision_macro": float(M.precision_score(y_true, y_pred, average="macro", zero_division=0)),
           "recall_macro": float(M.recall_score(y_true, y_pred, average="macro", zero_division=0))}
    if y_score is not None:
        s = np.asarray(y_score, dtype=float)
        labels = np.unique(y_true)
        try:
            if s.ndim == 1 or s.shape[1] == 1:
                out["roc_auc"] = float(M.roc_auc_score(y_true, s.ravel()))
            elif s.shape[1] == 2 and len(labels) == 2:
                out["roc_auc"] = float(M.roc_auc_score(y_true, s[:, 1]))
            else:
                out["roc_auc"] = float(M.roc_auc_score(y_true, s, multi_class="ovr", average="macro", labels=list(range(s.shape[1]))))
        except ValueError:
            pass
    return out


def _hash(x) -> str:
    if hasattr(x, "tobytes"):
        return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()
    if isinstance(x, dict):
        x = tuple(sorted((k, str(v)) for k, v in x.items() if not hasattr(v, "save")))
    return hashlib.sha1(repr(x).encode()).hexdigest()


def _rows(X):
    """Iterate samples of a DataFrame, array, list or Hugging Face dataset."""
    if hasattr(X, "itertuples"):
        return (tuple(r) for r in X.itertuples(index=False))
    return iter(X)


def overlap(train_X, test_X, limit: int = 200000) -> int:
    try:
        tr = {_hash(r) for i, r in zip(range(limit), _rows(train_X))}
        return sum(1 for i, r in zip(range(limit), _rows(test_X)) if _hash(r) in tr)
    except Exception:
        return -1   # could not check


def _check_output(out: dict, conditions: list, task: str, n_test: int | None) -> None:
    P = out.get("predictions")
    assert isinstance(P, dict), "run_method must return {'predictions': {condition: {...}}}"
    missing = [c for c in conditions if c not in P]
    assert not missing, f"run_method returned no predictions for conditions {missing}"
    for c, p in P.items():
        yt, yp = np.asarray(p["y_true"]), np.asarray(p["y_pred"])
        assert len(yt) == len(yp) > 0, f"{c}: y_true and y_pred differ in length or are empty"
        if c == "clean" and n_test:
            assert len(yt) == n_test, f"clean predictions cover {len(yt)} of {n_test} test samples"
        if p.get("y_score") is not None:
            assert len(np.asarray(p["y_score"])) == len(yt), f"{c}: y_score length differs"
        metrics(task, yt, yp, p.get("y_score"))


def _env() -> dict:
    env = dict(python=sys.version.split()[0], platform=platform.platform(), cpu_count=os.cpu_count())
    try:
        import torch
        env["torch"] = torch.__version__
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        env["gpu"] = None
    for mod in ("sklearn", "transformers", "datasets", "timm", "xgboost", "pandas"):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:
            pass
    return env


def self_check(exp) -> dict:
    """Small dry run: a tiny subset, every method, seed 0. Raises on any contract problem."""
    t0 = time.time()
    set_seed(0)
    data = exp.load_data(True)
    for k in ("train", "val", "test"):
        assert k in data and len(data[k][0]) == len(data[k][1]) > 0, f"load_data(smoke=True) returned an empty or uneven '{k}' split"
    assert exp.TASK in ("classification", "regression"), "TASK must be 'classification' or 'regression'"
    assert exp.CONDITIONS and exp.CONDITIONS[0] == "clean", "CONDITIONS must start with 'clean'"
    times = {}
    for m in exp.METHODS:
        t = time.time()
        out = exp.run_method(m, data, 0, True)
        _check_output(out, exp.CONDITIONS, exp.TASK, len(data["test"][1]))
        times[m] = time.time() - t
    log(f"SELF-CHECK PASSED in {time.time() - t0:.0f} s ({len(exp.METHODS)} methods, {len(exp.CONDITIONS)} conditions)")
    return times


def _take(X, idx):
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    if hasattr(X, "select") and not isinstance(X, np.ndarray):
        return X.select(list(map(int, idx)))
    if isinstance(X, list):
        return [X[int(i)] for i in idx]
    return X[idx]


def subsample(data: dict, seed: int, frac: float) -> dict:
    """Seed-specific random subsample of the TRAINING split (the test set never changes), so that every method,
    including deterministic ones such as SVMs or TF-IDF models, varies across seeds and paired tests are meaningful."""
    if frac >= 1:
        return data
    X, y = data["train"]
    n = len(y)
    rng = np.random.default_rng(100_003 + seed)
    yy = np.asarray(y)
    idx = []
    if yy.dtype.kind in "iub" or yy.dtype.kind in "OSU":   # stratified for class labels
        for c in np.unique(yy):
            ci = np.flatnonzero(yy == c)
            idx.append(rng.choice(ci, max(1, int(round(frac * len(ci)))), replace=False))
        idx = np.sort(np.concatenate(idx))
    else:
        idx = np.sort(rng.choice(n, int(round(frac * n)), replace=False))
    out = dict(data)
    out["train"] = (_take(X, idx), _take(y, idx) if not isinstance(y, np.ndarray) else y[idx])
    return out


def run(exp, cfg: dict) -> str:
    out = cfg["output_dir"]
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    t_start = time.time()
    env = _env()
    log(f"Device: {env.get('gpu') or 'CPU'}")
    data = exp.load_data(False)
    sizes = {k: len(data[k][1]) for k in ("train", "val", "test")}
    ov = overlap(data["train"][0], data["test"][0])
    log(f"Data: {sizes}; test samples also in training data: {ov}")
    seeds = list(cfg["seeds"])
    frac = float(cfg.get("train_subsample", 0.9))
    budget = cfg.get("budget_minutes", 170) * 60
    done_runs, timing, adjusted = [], {}, None
    for si, seed in enumerate(seeds):
        for m in exp.METHODS:
            d = os.path.join(out, "runs", f"{_safe(m)}__seed{seed}")
            if os.path.exists(os.path.join(d, "done.json")):
                log(f"{m} seed {seed} already finished, skipping"); done_runs.append((m, seed)); continue
            os.makedirs(d, exist_ok=True)
            log(f"Running {m} with seed {seed}")
            set_seed(seed)
            t = time.time()
            try:
                res = exp.run_method(m, subsample(data, seed, frac), seed, False)
                _check_output(res, exp.CONDITIONS, exp.TASK, sizes["test"])
            except Exception:
                log(f"{m} seed {seed} FAILED; the other runs continue. Error:")
                traceback.print_exc()
                json.dump(dict(method=m, seed=seed, error=traceback.format_exc()[-3000:]), open(os.path.join(d, "failed.json"), "w"))
                continue
            secs = time.time() - t
            mets = {}
            for i, (c, p) in enumerate(res["predictions"].items()):
                np.savez_compressed(os.path.join(d, f"pred_{i}.npz"), y_true=np.asarray(p["y_true"]), y_pred=np.asarray(p["y_pred"]),
                                    y_score=np.asarray(p["y_score"], dtype=float) if p.get("y_score") is not None else np.zeros(0),
                                    condition=c)
                mets[c] = metrics(exp.TASK, p["y_true"], p["y_pred"], p.get("y_score"))
            json.dump(dict(method=m, seed=seed, seconds=secs, n_params=res.get("n_params"), notes=str(res.get("notes", ""))[:500],
                           metrics=mets, conditions=list(res["predictions"])), open(os.path.join(d, "done.json"), "w"), indent=1)
            timing.setdefault(m, []).append(secs)
            done_runs.append((m, seed))
            log(f"  {m} seed {seed}: " + ", ".join(f"{k} {v:.4f}" for k, v in mets["clean"].items()) + f" ({secs / 60:.1f} min)")
        # after the first seed, keep the whole run inside the budget: fewer seeds for every method alike (min. 2)
        if si == 0 and timing:
            per_seed = sum(np.mean(v) for v in timing.values())
            left = budget - (time.time() - t_start)
            can = max(1, int(left // max(per_seed, 1e-6)))
            if can < len(seeds) - 1 and len(seeds) > 2:
                keep = max(2, can + 1)
                adjusted = dict(seeds_planned=len(seeds), seeds_used=keep, minutes_per_seed=per_seed / 60)
                log(f"Budget: {per_seed / 60:.1f} min per seed; using {keep} seeds instead of {len(seeds)}")
                seeds[:] = seeds[:keep]
    summary = dict(harness=HARNESS_VERSION, plan_id=cfg.get("plan_id"), task=exp.TASK, methods=list(exp.METHODS),
                   proposed=exp.METHODS[0], conditions=list(exp.CONDITIONS), seeds=seeds, train_subsample=frac, sizes=sizes, overlap_test_train=ov,
                   classes=[str(c) for c in (data.get("classes") or [])] or None, info=_jsonable(data.get("info", {})),
                   environment=env, budget=adjusted, total_minutes=(time.time() - t_start) / 60,
                   code_sha1=cfg.get("code_sha1"), spec=_jsonable(getattr(exp, "SPEC", {})))
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    json.dump(summary, open(os.path.join(out, "results", "run.json"), "w"), indent=1)
    zpath = os.path.join(os.path.dirname(out.rstrip("/")) or ".", "shodhmitra_results.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, out))
        if os.path.exists("experiment.py"):
            z.write("experiment.py", "code/experiment.py")
    log(f"Finished in {(time.time() - t_start) / 60:.1f} min. Results: {zpath}")
    return zpath


def _safe(m: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in m)[:60]


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        return json.loads(json.dumps(x, default=str))


def main(cfg: dict) -> str:
    sys.path.insert(0, os.getcwd())
    exp = importlib.import_module("experiment")
    try:
        self_check(exp)
    except Exception:
        log("SELF-CHECK FAILED. Copy everything below into ShodhMitra > Experiments > 'Fix the code', then download the new notebook.")
        print("-----8<-----")
        traceback.print_exc()
        print("-----8<-----")
        raise SystemExit(1)
    if cfg.get("self_check_only"):
        return ""
    return run(exp, cfg)
