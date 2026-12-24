"""Agent - Dataset picker (any field).
Goes down the ranked papers (rank 1 first). For every dataset a paper used, it checks whether the data can be
downloaded automatically inside a free Google Colab session: a well-known public source, a public and ungated
Hugging Face dataset, or an OpenML dataset, small enough for one session. The first dataset that passes is
chosen, with its columns (schema); every check is recorded with its reason so the paper can explain the choice."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

from core import db
from agents import analysis_agent
from agents.catalog import KNOWN

NAME = "Dataset picker"
MAX_GB = 20.0
HF_API = "https://huggingface.co/api/datasets"
OPENML = "https://www.openml.org/api/v1/json"
NAME_RE = re.compile(r"\b([A-Z][A-Za-z0-9+\-]{1,}(?:[- ][A-Z0-9][A-Za-z0-9+\-]*){0,3})\s+(?i:dataset|benchmark|data ?set|corpus|database|collection)\b")
STOP = {"the", "this", "our", "new", "large", "public", "benchmark", "a", "an", "each", "every", "same", "real", "synthetic",
        "private", "proprietary", "in-house", "hospital", "clinical", "local", "custom", "we", "their", "its", "these", "that"}
TEXT_NAMES = ("text", "sentence", "review", "content", "message", "tweet", "document", "body", "question", "comment", "title", "abstract")
LABEL_NAMES = ("label", "labels", "target", "class", "category", "sentiment", "y", "outcome", "diagnosis")


def _fetch_json(url: str, timeout: int = 15):
    req = urllib.request.Request(url, headers={"User-Agent": "shodhmitra-dataset-check"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


FETCH = _fetch_json   # tests replace this


def _known(name: str):
    n = name.lower()
    return next((k for k in KNOWN if any(n == x.lower() for x in k["names"])), None)


def mentions(card: dict, paper: dict) -> list[str]:
    """Dataset names a paper reports using: catalogue names first, then '<Name> dataset' phrases."""
    text = " ".join(str((card.get(k) or {}).get(f, "")) for k in ("dataset", "method", "results") for f in ("summary", "quote"))
    text += " " + (paper.get("abstract") or "")
    found = []
    for k in KNOWN:
        for n in k["names"]:
            if re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", text, re.I):
                found.append(k["names"][0])
                break
    for m in NAME_RE.finditer(text):
        n = m.group(1).strip()
        if n.split()[0].lower() in STOP or _known(n) or any(n.lower() == f.lower() for f in found):
            continue
        found.append(n)
    return found


# ------------------------------------------------------------------ live checks
def _hf_schema(feats: list) -> dict:
    cols = []
    for f in feats:
        name, d = f.get("name"), f.get("dtype")
        s = json.dumps(f)
        if "class_label" in s:
            names = list(((f.get("dtype") or {}).get("class_label") or {}).get("names", {}).values()) if isinstance(d, dict) else []
            cols.append({"name": name, "type": "label", "classes": names})
        elif d == "image" or '"image"' in s:
            cols.append({"name": name, "type": "image"})
        elif d in ("string", "large_string"):
            cols.append({"name": name, "type": "text"})
        elif isinstance(d, str) and re.match(r"(u?int|float|bool)", d):
            cols.append({"name": name, "type": "numeric"})
        else:
            cols.append({"name": name, "type": "other"})
    return {"columns": cols}


def infer(schema: dict) -> dict:
    """modality, task, target and input column from a schema."""
    cols = schema["columns"]
    by = {c["name"]: c for c in cols}
    img = next((c["name"] for c in cols if c["type"] == "image"), None)
    texts = [c["name"] for c in cols if c["type"] == "text"]
    labels = [c["name"] for c in cols if c["type"] == "label"]
    target = next((n for n in labels if n.lower() in LABEL_NAMES), labels[0] if labels else None)
    if not target:
        target = next((c["name"] for c in cols if c["name"].lower() in LABEL_NAMES), None)
    if img:
        return dict(modality="image", task="classification", target=target, image_column=img)
    text_col = next((t for t in texts if t.lower() in TEXT_NAMES and t != target), None)
    if text_col and len([c for c in cols if c["type"] == "numeric"]) < 3:
        return dict(modality="text", task="classification", target=target, text_column=text_col)
    task = "classification" if (target and by.get(target, {}).get("type") in ("label", "text")) else "regression"
    return dict(modality="tabular", task=task, target=target)


def hf_check(hf_id: str) -> tuple[bool, str, dict]:
    try:
        info = FETCH(f"{HF_API}/{urllib.parse.quote(hf_id, safe='/')}")
    except Exception as e:
        return False, f"could not reach the Hugging Face Hub ({type(e).__name__})", {}
    if info.get("private"):
        return False, "private", {}
    if info.get("gated"):
        return False, "gated (needs an access request)", {}
    card = info.get("cardData") or {}
    di = card.get("dataset_info") or {}
    if isinstance(di, list):
        di = di[0] if di else {}
    size = di.get("download_size") or di.get("dataset_size")
    gb = round(size / 1e9, 2) if size else None
    if gb and gb > MAX_GB:
        return False, f"{gb} GB is too large for one free Colab session (limit {MAX_GB:g} GB)", {}
    feats = di.get("features") or []
    if not feats:
        return False, "no column description (dataset card has no features), so the code cannot be planned safely", {}
    schema = _hf_schema(feats)
    inf = infer(schema)
    if not inf["target"]:
        return False, "no label or target column", {}
    splits = di.get("splits") or []
    rows = sum(s.get("num_examples", 0) for s in splits) or None
    return True, "public, not gated, labelled" + (f", {gb} GB" if gb else ""), dict(schema=schema, rows=rows, gb=gb, **inf)


def openml_check(name: str) -> tuple[bool, str, dict]:
    try:
        res = FETCH(f"{OPENML}/data/list/data_name/{urllib.parse.quote(name)}/limit/5/status/active")
        d = res["data"]["dataset"][0]
        did = int(d["did"])
        info = FETCH(f"{OPENML}/data/{did}")["data_set_description"]
        feats = FETCH(f"{OPENML}/data/features/{did}")["data_features"]["feature"]
    except Exception as e:
        return False, f"not found on OpenML ({type(e).__name__})", {}
    target = info.get("default_target_attribute")
    if not target:
        return False, "OpenML entry has no target attribute", {}
    cols = [{"name": f["name"], "type": {"numeric": "numeric", "nominal": "label" if f["name"] == target else "categorical",
                                         "string": "text"}.get(f.get("data_type"), "other")} for f in feats]
    tt = next((c["type"] for c in cols if c["name"] == target), "numeric")
    return True, f"public OpenML dataset {did}", dict(source=dict(source="openml", id=did), schema={"columns": cols},
                                                       modality="tabular", task="classification" if tt == "label" else "regression",
                                                       target=target, rows=None)


def _hf_search(name: str) -> list[str]:
    try:
        res = FETCH(f"{HF_API}?search={urllib.parse.quote(name)}&limit=8")
    except Exception:
        return []
    if not isinstance(res, list):
        return []
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return [r["id"] for r in res if key and key in re.sub(r"[^a-z0-9]", "", r["id"].lower())]


def _from_known(k: dict) -> dict:
    d = {x: k.get(x) for x in ("modality", "task", "target", "text_column", "image_column", "rows", "ref", "note")}
    d["source"] = dict(k["source"])
    d["name"] = k["names"][0]
    return d


def check(name: str) -> tuple[bool, str, dict]:
    """Can this named dataset be used automatically? Returns (ok, reason, dataset dict)."""
    k = _known(name)
    if k and k.get("blocked"):
        return False, k["blocked"], {}
    if k:
        d = _from_known(k)
        if d["source"]["source"] == "hf":
            ok, why, extra = hf_check(d["source"]["id"])
            if not ok and "could not reach" not in why:
                return False, why, {}
            return True, ("public, checked catalogue entry" if ok else "checked catalogue entry (live check not possible: offline)"), d
        return True, f"public source ({d['source']['source']}), checked catalogue entry", d
    for hid in _hf_search(name)[:3]:
        ok, why, extra = hf_check(hid)
        if ok:
            return True, f"Hugging Face {hid}: {why}", dict(name=name, source=dict(source="hf", id=hid), **extra)
    ok, why, extra = openml_check(name)
    if ok:
        return True, why, dict(name=name, **extra)
    return False, "no public, ungated copy found on the Hugging Face Hub or OpenML", {}


def choose(project_id: int, max_rank: int = 30) -> dict:
    trail, checked = [], {}
    for rank, c in enumerate(analysis_agent.cards(project_id)[:max_rank], 1):
        paper = db.query_one("SELECT * FROM papers WHERE id=?", (c["paper_id"],)) or {}
        names = mentions(c["card"], paper)
        if not names:
            trail.append(dict(rank=rank, paper_id=c["paper_id"], title=c["title"], dataset=None, ok=False,
                              reason="the paper does not name a dataset"))
            continue
        for n in names:
            if n.lower() in checked:
                trail.append(dict(rank=rank, paper_id=c["paper_id"], title=c["title"], dataset=n, ok=False,
                                  reason=f"already checked (rank {checked[n.lower()]['rank']})"))
                continue
            ok, why, d = check(n)
            entry = dict(rank=rank, paper_id=c["paper_id"], title=c["title"], dataset=n, ok=ok, reason=why)
            checked[n.lower()] = entry
            trail.append(entry)
            if ok:
                d.update(rank=rank, paper_id=c["paper_id"])
                db.log_activity(project_id, NAME, f"Chose {d['name']} from the rank-{rank} paper after {len(trail)} checks.")
                return {"dataset": d, "trail": trail}
    db.log_activity(project_id, NAME, f"No accessible dataset found in the top {max_rank} papers.")
    return {"dataset": None, "trail": trail}


def manual(ref: str) -> tuple[dict | None, str]:
    """A dataset the user typed: a Hugging Face id (owner/name), an OpenML name or id, or a CSV link."""
    ref, _, target = (x.strip() for x in ref.partition("|"))
    if ref.startswith("http") and not ref.startswith("https://huggingface.co/datasets/"):
        return dict(name=ref.rsplit("/", 1)[-1], source=dict(source="csv", url=ref), modality="tabular", task="classification",
                    target=target or None, user_added=True, rank=None, paper_id=None,
                    note="CSV file given by the user" + ("" if target else "; the last column is the target")), "CSV link"
    hid = ref.removeprefix("https://huggingface.co/datasets/").strip("/")
    if re.fullmatch(r"[\w.\-]+/[\w.\-]+", hid):
        ok, why, extra = hf_check(hid)
        if not ok:
            return None, f"{hid}: {why}."
        return dict(name=hid.split("/")[-1], source=dict(source="hf", id=hid), user_added=True, rank=None, paper_id=None, **extra), why
    ok, why, d = check(ref)
    if not ok:
        return None, f"{ref}: {why}."
    d.update(user_added=True, rank=None, paper_id=None)
    return d, why
