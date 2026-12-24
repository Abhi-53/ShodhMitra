"""Experiment for a text-classification gap. Written by ShodhMitra from the plan in SPEC."""
import time

import numpy as np
import pandas as pd

SPEC = {'family': 'text',
 'task': 'classification',
 'target': 'label',
 'text_column': 'message',
 'image_column': None,
 'dataset': {'source': 'csv',
             'url': 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv',
             'sep': '\t',
             'header': None,
             'names': ['label', 'message']},
 'methods': ['tfidf_lr', 'tfidf_nb', 'tfidf_svm'],
 'conditions': ['clean', 'typo_0.05', 'word_dropout_0.2', 'reduced_train_0.25'],
 'split_seed': 1234,
 'epochs': 3,
 'max_samples': 20000,
 'input_size': 224,
 'lr': 2e-05,
 'max_len': 128,
 'drop_columns': []}
TASK = "classification"
METHODS = SPEC["methods"]
CONDITIONS = SPEC["conditions"]
TRANSFORMERS = {"distilbert": "distilbert-base-uncased", "bert": "bert-base-uncased", "roberta": "roberta-base",
                "deberta": "microsoft/deberta-v3-small", "albert": "albert-base-v2"}


def _frame():
    src = SPEC["dataset"]
    if src["source"] == "csv":
        return pd.read_csv(src["url"], sep=src.get("sep", ","), header=src.get("header", "infer"), names=src.get("names"),
                           encoding=src.get("encoding", "utf-8"), quoting=src.get("quoting", 0))
    if src["source"] == "hf":
        from datasets import load_dataset
        ds = load_dataset(src["id"], src.get("config"))
        df = pd.concat([ds[k].to_pandas() for k in ds], ignore_index=True)
        feat = ds[list(ds)[0]].features.get(SPEC["target"])
        if hasattr(feat, "names"):
            df[SPEC["target"]] = df[SPEC["target"]].map(lambda i: feat.names[i] if 0 <= i < len(feat.names) else i)
        return df
    raise ValueError(src["source"])


def load_data(smoke: bool) -> dict:
    from sklearn.model_selection import train_test_split
    df = _frame()[[SPEC["text_column"], SPEC["target"]]].dropna()
    df.columns = ["text", "label"]
    df["text"] = df["text"].astype(str)
    df = df.drop_duplicates("text").reset_index(drop=True)          # duplicates would leak into the test split
    classes = sorted(df["label"].astype(str).unique())
    y = df["label"].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = df["text"].tolist()
    cap = SPEC.get("max_samples")
    if cap and len(X) > cap:
        _, X, _, y = train_test_split(X, y, test_size=cap, random_state=SPEC["split_seed"], stratify=y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SPEC["split_seed"], stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.125, random_state=SPEC["split_seed"], stratify=y_tr)
    if smoke:
        X_tr, y_tr, X_va, y_va, X_te, y_te = X_tr[:300], y_tr[:300], X_va[:60], y_va[:60], X_te[:100], y_te[:100]
    info = {"n_texts": len(X), "duplicates_removed": True, "split": "70/10/20 stratified",
            "mean_words": float(np.mean([len(t.split()) for t in X]))}
    return {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te), "classes": classes, "info": info}


# ------------------------------------------------------------------ gap-specific test conditions
def _perturb(cond: str, texts, rng):
    kind, _, val = cond.rpartition("_")
    p = float(val)
    out = []
    for t in texts:
        if kind == "typo":                       # each character changed with probability p (swap, drop or replace)
            ch = list(t)
            for i in range(len(ch)):
                r = rng.random()
                if r < p / 3 and i + 1 < len(ch):
                    ch[i], ch[i + 1] = ch[i + 1], ch[i]
                elif r < 2 * p / 3:
                    ch[i] = ""
                elif r < p:
                    ch[i] = chr(97 + rng.integers(26))
            out.append("".join(ch))
        elif kind == "word_dropout":             # each word removed with probability p
            w = [x for x in t.split() if rng.random() >= p]
            out.append(" ".join(w) if w else t)
        else:
            raise ValueError(cond)
    return out


# ------------------------------------------------------------------ methods
def _sk(method, seed, smoke):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1 if smoke else 2, sublinear_tf=True, max_features=200000)
    clf = {"tfidf_lr": LogisticRegression(max_iter=3000, C=4.0),
           "tfidf_svm": CalibratedClassifierCV(LinearSVC(C=0.5, random_state=seed), cv=3),
           "tfidf_nb": ComplementNB(alpha=0.3)}[method]
    return Pipeline([("tfidf", vec), ("clf", clf)])


def _fit_transformer(name, X, y, n_classes, seed, smoke):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(TRANSFORMERS[name])
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMERS[name], num_labels=n_classes).to(dev)
    epochs = 1 if smoke else SPEC.get("epochs", 3)
    bs, max_len = 32, SPEC.get("max_len", 128)
    opt = torch.optim.AdamW(model.parameters(), lr=SPEC.get("lr", 2e-5), weight_decay=0.01)
    steps = epochs * int(np.ceil(len(X) / bs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps))) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        for i in np.array_split(rng.permutation(len(X)), max(1, len(X) // bs)):
            b = tok([X[j] for j in i], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with torch.autocast(dev, enabled=dev == "cuda", dtype=torch.float16):
                loss = model(**b, labels=torch.tensor(y[i], device=dev)).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    model.eval()

    def proba(texts):
        out = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda", dtype=torch.float16):
            for s in range(0, len(texts), 128):
                b = tok(texts[s:s + 128], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
                out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)
    return proba, sum(p.numel() for p in model.parameters())


def run_method(method: str, data: dict, seed: int, smoke: bool) -> dict:
    X_tr, y_tr = data["train"]
    X_te, y_te = data["test"]
    k = len(data["classes"])
    rng = np.random.default_rng(1000 + seed)

    def train(X, y):
        if method in TRANSFORMERS:
            return _fit_transformer(method, X, y, k, seed, smoke)
        pipe = _sk(method, seed, smoke).fit(X, y)
        return pipe.predict_proba, None

    def pred(proba, X):
        P = proba(X)
        return {"y_true": y_te, "y_pred": P.argmax(1), "y_score": P}

    proba, n_params = train(list(X_tr), np.asarray(y_tr))
    preds = {}
    for cond in CONDITIONS:
        if cond == "clean":
            preds[cond] = pred(proba, list(X_te))
        elif cond.startswith(("typo_", "word_dropout_")):
            preds[cond] = pred(proba, _perturb(cond, X_te, rng))
        elif cond.startswith("reduced_train_"):
            f = float(cond.rsplit("_", 1)[1])
            idx = rng.permutation(len(y_tr))[: max(20, int(f * len(y_tr)))]
            p2, _ = train([X_tr[i] for i in idx], np.asarray(y_tr)[idx])
            preds[cond] = pred(p2, list(X_te))
        else:
            raise ValueError(f"unknown condition {cond}")
    return {"predictions": preds, "n_params": n_params, "notes": method}
