"""Experiment for a tabular gap (classification or regression). Written by ShodhMitra from the plan in SPEC."""
import time

import numpy as np
import pandas as pd

SPEC = {'family': 'tabular',
 'task': 'classification',
 'target': 'target',
 'text_column': None,
 'image_column': None,
 'dataset': {'source': 'sklearn', 'id': 'load_breast_cancer'},
 'methods': ['gradient_boosting', 'svm', 'mlp'],
 'conditions': ['clean', 'feature_noise_0.1', 'missing_0.2', 'reduced_train_0.25'],
 'split_seed': 1234,
 'epochs': 5,
 'max_samples': None,
 'input_size': 224,
 'lr': 0.0001,
 'max_len': 128,
 'drop_columns': []}
TASK = SPEC["task"]
METHODS = SPEC["methods"]
CONDITIONS = SPEC["conditions"]


# ------------------------------------------------------------------ data
def _load_frame():
    src = SPEC["dataset"]
    kind = src["source"]
    if kind == "sklearn":
        import sklearn.datasets as D
        b = getattr(D, src["id"])(as_frame=True)
        return b.frame
    if kind == "openml":
        from sklearn.datasets import fetch_openml
        return fetch_openml(data_id=int(src["id"]), as_frame=True, parser="auto").frame
    if kind == "csv":
        return pd.read_csv(src["url"], sep=src.get("sep", ","), header=src.get("header", "infer"),
                           names=src.get("names"), encoding=src.get("encoding", "utf-8"))
    if kind == "hf":
        from datasets import load_dataset
        ds = load_dataset(src["id"], src.get("config"))
        parts = [ds[k].to_pandas() for k in ds]
        return pd.concat(parts, ignore_index=True)
    raise ValueError(f"unknown source {kind}")


def load_data(smoke: bool) -> dict:
    from sklearn.model_selection import train_test_split
    df = _load_frame()
    target = SPEC["target"] or df.columns[-1]          # a CSV without a named target: last column
    drop = [c for c in SPEC.get("drop_columns", []) if c in df.columns]
    df = df.drop(columns=drop).dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    y = df.pop(target)
    classes = None
    if TASK == "classification":
        classes = sorted(y.astype(str).unique())
        y = y.astype(str).map({c: i for i, c in enumerate(classes)}).astype(int)
    else:
        y = y.astype(float)
    X = df
    strat = y if TASK == "classification" else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SPEC["split_seed"], stratify=strat)
    strat2 = y_tr if TASK == "classification" else None
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, random_state=SPEC["split_seed"], stratify=strat2)
    if smoke:
        n = 200
        X_tr, y_tr = X_tr.iloc[:n], y_tr.iloc[:n]
        X_va, y_va = X_va.iloc[:100], y_va.iloc[:100]
        X_te, y_te = X_te.iloc[:100], y_te.iloc[:100]
    info = {"n_rows": int(len(df)), "n_features": int(X.shape[1]), "target": target,
            "numeric": [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])],
            "categorical": [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])],
            "split": "60/20/20 stratified" if TASK == "classification" else "60/20/20 random", "duplicates_removed": True}
    return {"train": (X_tr, y_tr.to_numpy()), "val": (X_va, y_va.to_numpy()), "test": (X_te, y_te.to_numpy()),
            "classes": classes, "info": info}


# ------------------------------------------------------------------ models
def _pre(X):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                              ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                                ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), cat)])


def _model(name: str, seed: int, smoke: bool):
    import sklearn.ensemble as E
    import sklearn.linear_model as LM
    import sklearn.neighbors as NB
    import sklearn.neural_network as NN
    import sklearn.svm as SV
    clf = TASK == "classification"
    it = 50 if smoke else 500
    if name == "logistic_regression":
        return LM.LogisticRegression(max_iter=2000, C=1.0) if clf else LM.Ridge(alpha=1.0)
    if name == "linear_regression":
        return LM.LinearRegression() if not clf else LM.LogisticRegression(max_iter=2000)
    if name == "random_forest":
        return (E.RandomForestClassifier if clf else E.RandomForestRegressor)(n_estimators=30 if smoke else 500, random_state=seed, n_jobs=-1)
    if name == "gradient_boosting":
        return (E.HistGradientBoostingClassifier if clf else E.HistGradientBoostingRegressor)(max_iter=it, early_stopping=True, random_state=seed)
    if name == "xgboost":
        try:
            import xgboost as xgb
            kw = dict(n_estimators=50 if smoke else 600, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9,
                      random_state=seed, tree_method="hist", device="cuda" if _gpu() else "cpu")
            return xgb.XGBClassifier(**kw) if clf else xgb.XGBRegressor(**kw)
        except ImportError:
            return _model("gradient_boosting", seed, smoke)
    if name == "svm":
        return SV.SVC(probability=True, random_state=seed) if clf else SV.SVR()
    if name == "knn":
        return NB.KNeighborsClassifier(15) if clf else NB.KNeighborsRegressor(15)
    if name == "mlp":
        return (NN.MLPClassifier if clf else NN.MLPRegressor)(hidden_layer_sizes=(128, 64), max_iter=it, early_stopping=True,
                                                              random_state=seed)
    raise ValueError(f"unknown method {name}")


def _gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ------------------------------------------------------------------ test conditions for the gap
def _apply(cond: str, X: pd.DataFrame, rng) -> pd.DataFrame:
    X = X.copy()
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    kind, _, val = cond.rpartition("_")
    if kind == "feature_noise":          # Gaussian noise of val x (column std) on numeric features
        for c in num:
            X[c] = X[c] + rng.normal(0, float(val) * (X[c].std() or 1.0), len(X))
    elif kind == "missing":              # val fraction of numeric entries removed (imputed by the pipeline)
        for c in num:
            X.loc[rng.random(len(X)) < float(val), c] = np.nan
    return X


def run_method(method: str, data: dict, seed: int, smoke: bool) -> dict:
    from sklearn.pipeline import Pipeline
    X_tr, y_tr = data["train"]
    X_te, y_te = data["test"]
    rng = np.random.default_rng(1000 + seed)
    preds, n_params = {}, None

    def fit(Xf, yf):
        pipe = Pipeline([("pre", _pre(X_tr)), ("model", _model(method, seed, smoke))])
        pipe.fit(Xf, yf)
        return pipe

    def predict(pipe, X):
        yp = pipe.predict(X)
        sc = pipe.predict_proba(X) if TASK == "classification" and hasattr(pipe, "predict_proba") else None
        return {"y_true": y_te, "y_pred": yp, "y_score": sc}

    base = fit(X_tr, y_tr)
    for cond in CONDITIONS:
        if cond == "clean" or cond.startswith(("feature_noise_", "missing_")):
            preds[cond] = predict(base, X_te if cond == "clean" else _apply(cond, X_te, rng))
        elif cond.startswith("reduced_train_"):          # learn from a fraction of the training data
            f = float(cond.rsplit("_", 1)[1])
            idx = rng.permutation(len(y_tr))[: max(10, int(f * len(y_tr)))]
            preds[cond] = predict(fit(X_tr.iloc[idx], y_tr[idx]), X_te)
        elif cond.startswith("label_noise_"):            # a fraction of training labels replaced at random
            f = float(cond.rsplit("_", 1)[1])
            yn = y_tr.copy()
            flip = rng.random(len(yn)) < f
            yn[flip] = rng.choice(np.unique(y_tr), flip.sum()) if TASK == "classification" else rng.permutation(y_tr)[: flip.sum()]
            preds[cond] = predict(fit(X_tr, yn), X_te)
        else:
            raise ValueError(f"unknown condition {cond}")
    m = base.named_steps["model"]
    for attr in ("coef_",):
        if hasattr(m, attr):
            n_params = int(np.size(getattr(m, attr)))
    return {"predictions": preds, "n_params": n_params, "notes": type(m).__name__}
