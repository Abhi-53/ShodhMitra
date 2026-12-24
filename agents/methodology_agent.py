"""Agent - Methodology writer (any task).
Turns the chosen gap and the experiment plan into a solution methodology: ordered steps, each with numbered
equations and an explanation of every symbol. Standard parts (problem formulation, preprocessing, the
methods, objective, the gap conditions, metrics, statistics) come from a library of correct formulas filled in
with the plan's settings; the AI adds gap-specific steps, and any AI equation that does not render is dropped."""
from __future__ import annotations

import re

from core import db, equations, llm
from agents.catalog import FAMILIES, cond_label

NAME = "Methodology writer"

SYSTEM = ("You are a research methodologist. You write the gap-specific part of a solution methodology with precise "
          "mathematics. Use only notation that matplotlib mathtext can render (no \\begin environments, no \\cases, no "
          "\\align). Never state results or invent numbers.")
PROMPT = """Topic: {topic}
Research gap: {gap}
Why it matters: {why}
Experiment: {task} on {dataset}; proposed method {proposed}; baselines {baselines}; test conditions: {conds}.

Write 1 or 2 extra methodology steps specific to this gap (for example what the proposed method changes and why,
or how the gap is quantified). Return JSON:
{{"steps": [{{"title": "short title", "text": "2-4 sentences", "equations": [{{"latex": "LaTeX without $", "explain": "meaning of every symbol"}}]}}]}}
"""


def E(latex, explain):
    return {"latex": latex, "explain": explain}


METHOD_MATH = {
    "logistic_regression": [E(r"P(y=1\mid\mathbf{x})=\sigma(\mathbf{w}^{\top}\mathbf{x}+b)=\frac{1}{1+e^{-(\mathbf{w}^{\top}\mathbf{x}+b)}}",
                              "w and b are the weights and bias; σ is the logistic function [k:cox1958] (softmax for more than two classes).")],
    "linear_regression": [E(r"\hat{y}=\mathbf{w}^{\top}\mathbf{x}+b,\qquad \min_{\mathbf{w},b}\sum_i(y_i-\hat{y}_i)^2+\alpha\|\mathbf{w}\|_2^2",
                            "ordinary least squares with an L2 (ridge) penalty α.")],
    "random_forest": [E(r"\hat{f}(\mathbf{x})=\frac{1}{T}\sum_{t=1}^{T}h_t(\mathbf{x};\Theta_t)",
                        "T decision trees h_t, each grown on a bootstrap sample with random feature subsets Θ_t [k:breiman2001]; votes are averaged.")],
    "gradient_boosting": [E(r"F_m(\mathbf{x})=F_{m-1}(\mathbf{x})+\nu\,h_m(\mathbf{x}),\qquad h_m=\arg\min_{h}\sum_i\left(r_{im}-h(\mathbf{x}_i)\right)^2",
                            "each new tree h_m fits the residuals (negative gradients) r_im of the loss; ν is the learning rate [k:friedman2001].")],
    "xgboost": [E(r"\mathcal{L}^{(m)}=\sum_i\ell\left(y_i,F_{m-1}(\mathbf{x}_i)+h_m(\mathbf{x}_i)\right)+\gamma T_m+\frac{1}{2}\lambda\|\mathbf{w}_m\|^2",
                  "a second-order boosting objective with a penalty on the number of leaves T_m and leaf weights w_m [k:chen2016].")],
    "svm": [E(r"\min_{\mathbf{w},b,\xi}\ \frac{1}{2}\|\mathbf{w}\|^2+C\sum_i\xi_i\quad \mathrm{s.t.}\ y_i(\mathbf{w}^{\top}\phi(\mathbf{x}_i)+b)\geq 1-\xi_i",
              "maximum-margin classifier with slack ξ_i, penalty C and an RBF kernel feature map φ [k:cortes1995].")],
    "knn": [E(r"\hat{y}(\mathbf{x})=\mathrm{mode}\{y_j: \mathbf{x}_j\in N_k(\mathbf{x})\}",
              "N_k(x) are the k nearest training points in Euclidean distance [k:cover1967].")],
    "mlp": [E(r"\mathbf{h}^{(l)}=\mathrm{ReLU}\left(W^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)}\right),\qquad \hat{\mathbf{p}}=\mathrm{softmax}(W^{(L)}\mathbf{h}^{(L-1)})",
              "a feed-forward network with two hidden layers (128 and 64 units) trained by back-propagation [k:rumelhart1986].")],
    "tfidf": [E(r"\mathrm{tfidf}(t,d)=\left(1+\log \mathrm{tf}(t,d)\right)\cdot\log\frac{1+N}{1+\mathrm{df}(t)}",
                "tf is the count of term t (word uni- and bigrams) in text d, df the number of texts containing t and N the number of texts [k:salton1988].")],
    "tfidf_nb": [E(r"\hat{y}=\arg\max_c\left[\log P(c)+\sum_t x_t\log\theta_{ct}\right]",
                   "multinomial naive Bayes on TF-IDF features x_t, with smoothed term probabilities θ_ct (complement form [k:rennie2003]).")],
    "transformer": [E(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V",
                      "Q, K, V are linear projections of the token embeddings and d_k the key dimension [k:vaswani2017]."),
                    E(r"\hat{\mathbf{p}}=\mathrm{softmax}\left(W\,\mathbf{h}_{[CLS]}+\mathbf{b}\right)",
                      "the final hidden state of the [CLS] token is classified by a new linear layer; all weights are fine-tuned [k:devlin2019].")],
    "cnn": [E(r"\mathbf{h}_{l+1}=\sigma\left(\mathcal{F}(\mathbf{h}_l;W_l)+\mathbf{h}_l\right)",
              "residual convolutional blocks [k:he2016]; F is a stack of convolutions with weights W_l.")],
    "vit": [E(r"\mathbf{z}_0=[\mathbf{x}_{cls};\,\mathbf{x}_p^{1}E;\dots;\mathbf{x}_p^{N}E]+E_{pos}",
              "image patches x_p^i are linearly embedded (E) with a class token and positional embeddings E_pos [k:dosovitskiy2021]."),
            E(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V", "self-attention between all patches [k:vaswani2017].")],
}
COND_MATH = {
    "feature_noise": E(r"\tilde{x}_{ij}=x_{ij}+\epsilon_{ij},\qquad \epsilon_{ij}\sim\mathcal{N}\left(0,(s\,\sigma_j)^2\right)",
                       "σ_j is the standard deviation of numeric feature j and s the noise level."),
    "missing": E(r"\tilde{x}_{ij}=(1-m_{ij})\,x_{ij}+m_{ij}\,\hat{\mu}_j,\qquad m_{ij}\sim\mathrm{Bernoulli}(p)",
                 "each numeric test value is removed with probability p and imputed with the training median μ̂_j."),
    "reduced_train": E(r"\mathcal{D}_{f}\subset\mathcal{D}_{train},\qquad |\mathcal{D}_{f}|=f\,|\mathcal{D}_{train}|",
                       "the model is retrained on a random fraction f of the training data."),
    "label_noise": E(r"\tilde{y}_i=(1-b_i)\,y_i+b_i\,u_i,\qquad b_i\sim\mathrm{Bernoulli}(\rho),\ u_i\sim\mathcal{U}(\mathcal{Y})",
                     "a fraction ρ of training labels is replaced by a random class."),
    "typo": E(r"P(\tilde{c}_k\neq c_k)=p", "every character c_k of a test text is swapped, deleted or replaced with probability p."),
    "word_dropout": E(r"\tilde{d}=(w_k: b_k=1),\qquad b_k\sim\mathrm{Bernoulli}(1-p)", "every word w_k of a test text is removed with probability p."),
    "jpeg": E(r"\tilde{\mathbf{x}}=\mathrm{JPEG}_q(\mathbf{x})", "test images re-encoded with JPEG quality q."),
    "blur": E(r"G_{\sigma}(u,v)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{u^2+v^2}{2\sigma^2}\right)", "Gaussian blur kernel applied to test images."),
    "noise": E(r"\tilde{\mathbf{x}}=\mathrm{clip}(\mathbf{x}+\mathbf{n}),\ \mathbf{n}\sim\mathcal{N}(0,\sigma^2 I)", "additive Gaussian noise on pixel values."),
    "downscale": E(r"\tilde{\mathbf{x}}=U_{1/s}\left(D_s(\mathbf{x})\right)", "down-sampling by factor s and up-sampling back to the original size."),
}


def _method_eqs(m: str, family: str) -> list[dict]:
    kind = FAMILIES[family]["methods"].get(m, {}).get("kind")
    if family == "text":
        if kind == "transformer":
            return METHOD_MATH["transformer"]
        return METHOD_MATH["tfidf"] + (METHOD_MATH["tfidf_nb"] if m == "tfidf_nb" else
                                       METHOD_MATH["svm"] if m == "tfidf_svm" else METHOD_MATH["logistic_regression"])
    if family == "image":
        return METHOD_MATH["vit" if kind == "vit" else "cnn"]
    return METHOD_MATH.get(m, [])


def build(project_id: int, plan: dict) -> dict:
    p = db.get_project(project_id)
    spec, L = plan["spec"], plan["labels"]
    fam, task = spec["family"], spec["task"]
    gap = plan.get("gap") or {}
    ds = plan["dataset"]
    conds = [c for c in spec["conditions"] if c != "clean"]
    steps = []
    reg = task == "regression"
    # 1 problem formulation
    steps.append({"title": "Problem formulation", "text": (
        f"The gap “{gap.get('title') or p['topic']}” is turned into a measurable {task} problem: a model f with parameters θ is learned from "
        f"{ds['name']} and judged both on clean test data and under the conditions that express the gap, so that a method "
        "that solves the gap must stay accurate where the others degrade."),
        "equations": [E(r"\mathcal{D}=\{(\mathbf{x}_i,y_i)\}_{i=1}^{N},\quad " + (r"y_i\in\mathbb{R}" if reg else r"y_i\in\{1,\dots,C\}"),
                        "x_i is one sample (" + {"tabular": "a row of features", "text": "a text", "image": "an image"}[fam] + ") and y_i its "
                        + ("numeric target." if reg else "class.")),
                      E(r"\theta^{*}=\arg\min_{\theta}\ \frac{1}{|\mathcal{D}_{train}|}\sum_{(\mathbf{x},y)\in\mathcal{D}_{train}}\ell\left(f_{\theta}(\mathbf{x}),y\right)",
                        "ℓ is the training loss defined below.")]})
    # 2 data preparation
    prep = {"tabular": [E(r"z_{ij}=\frac{x_{ij}-\hat{\mu}_j}{\hat{\sigma}_j}",
                          "numeric features are standardised with the training mean μ̂_j and deviation σ̂_j (after median imputation); "
                          "categorical features are one-hot encoded.")],
            "text": [], "image": [E(r"\tilde{\mathbf{x}}=\frac{\mathrm{Crop}_S(\mathrm{Resize}(\mathbf{x}))/255-\boldsymbol{\mu}}{\boldsymbol{\sigma}}",
                                    f"images are resized and centre-cropped to S = {spec.get('input_size', 224)} px and normalised.")]}[fam]
    steps.append({"title": "Data preparation and leakage control", "text": (
        f"{ds['name']} is downloaded from its public source. Exact duplicate samples are removed before splitting, and the data "
        "are split once with a fixed seed into training, validation and test sets"
        + (" stratified by class" if not reg else "") + "; the harness additionally hashes every test sample and reports how many "
        "also occur in the training data. All preprocessing statistics are learned on the training set only."),
        "equations": [E(r"h(\mathbf{x}_j)\notin\{h(\mathbf{x}_i):i\in\mathcal{D}_{train}\}\quad\forall j\in\mathcal{D}_{test}",
                        "h is a hash of the sample.")] + prep})
    # 3 methods
    eqs, txt = [], []
    for m in spec["methods"]:
        e = _method_eqs(m, fam)
        txt.append(f"{L.get(m, m)}" + (" (proposed)" if m == plan["proposed"] else ""))
        for q in e:
            if q not in eqs:
                eqs.append(q)
    steps.append({"title": "Methods", "text": (
        f"The proposed method is {L[plan['proposed']]}; {plan.get('model_why', '')} It is compared with "
        + ", ".join(L.get(b, b) for b in plan["baselines"]) + " under the same data, preprocessing and seeds. Methods: "
        + "; ".join(txt) + "."), "equations": eqs})
    # 4 objective
    obj = ([E(r"\ell_{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2", "mean squared error between target y_i and prediction ŷ_i.")] if reg else
           [E(r"\ell_{CE}=-\frac{1}{n}\sum_{i=1}^{n}\sum_{c=1}^{C}y_{ic}\log\hat{p}_{ic}", "cross-entropy between the one-hot label y_ic and the predicted probability p̂_ic.")])
    if fam in ("text", "image") and any(FAMILIES[fam]["methods"].get(m, {}).get("kind") in ("transformer", "cnn", "vit") for m in spec["methods"]):
        obj.append(E(r"\theta_t=\theta_{t-1}-\eta_t\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}+\lambda\theta_{t-1}\right)",
                     "AdamW update with bias-corrected moment estimates m_t, v_t, learning rate η_t and weight decay λ [k:loshchilov2019]."))
    steps.append({"title": "Training objective", "text": (
        "Every method minimises the same loss on the same training split" + (", with mixed-precision fine-tuning on a GPU for neural models" if plan.get("gpu") else "")
        + f". Each method is trained with {len(plan['seeds'])} random seeds ({', '.join(map(str, plan['seeds']))}); for every seed the "
        f"model is fitted on a different stratified random {100 * plan.get('train_subsample', 0.9):g}% subsample of the training split while "
        "the test set stays fixed, so that deterministic methods also show seed-to-seed variation and the comparisons are paired."),
        "equations": obj})
    # 5 gap conditions
    if conds:
        ce = []
        for c in conds:
            q = COND_MATH.get(c.rpartition("_")[0])
            if q and q not in ce:
                ce.append(q)
        primary = plan.get("primary", "f1_macro")
        ce.append(E(r"\Delta_k=M(\mathcal{D}_{test})-M\left(T_k(\mathcal{D}_{test})\right)" if not reg else
                    r"\Delta_k=M\left(T_k(\mathcal{D}_{test})\right)-M(\mathcal{D}_{test})",
                    f"M is the primary metric ({'RMSE' if reg else 'macro-F1'}) and T_k the k-th condition; a smaller Δ_k (the drop) means the method is less affected."))
        steps.append({"title": "Measuring the gap", "text": (
            f"{plan.get('conditions_why', '')} The conditions are: " + "; ".join(cond_label(c) for c in conds) + "."), "equations": ce})
    steps += _ai_steps(p, gap, plan)
    # 6 metrics
    met = ([E(r"\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat{y}_i)^2},\quad \mathrm{MAE}=\frac{1}{n}\sum_i|y_i-\hat{y}_i|,\quad R^2=1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}",
              "root mean squared error, mean absolute error and coefficient of determination.")] if reg else
           [E(r"\mathrm{Acc}=\frac{1}{n}\sum_i\mathbf{1}[\hat{y}_i=y_i],\qquad F_1^{macro}=\frac{1}{C}\sum_{c=1}^{C}\frac{2P_cR_c}{P_c+R_c}",
              "accuracy and macro-averaged F1, with per-class precision P_c and recall R_c."),
            E(r"\mathrm{AUC}=\frac{1}{n_{+}n_{-}}\sum_{i\in +}\sum_{j\in -}\mathbf{1}[s_i>s_j]",
              "area under the ROC curve from the predicted scores s (one-vs-rest average for more than two classes).")])
    steps.append({"title": "Evaluation metrics", "text": "All metrics are computed by the fixed harness from the saved predictions, and recomputed by ShodhMitra.",
                  "equations": met})
    # 7 statistics
    steps.append({"title": "Statistical analysis", "text": (
        "Results are reported as mean and standard deviation over seeds with 95% t-intervals. The proposed method is compared with "
        "each baseline with a paired t-test over seeds; a hypothesis is supported only if the proposed method is better than every "
        "baseline with p < 0.05."),
        "equations": [E(r"\bar{a}\pm t_{0.975,K-1}\frac{s}{\sqrt{K}},\qquad t=\frac{\bar{d}}{s_d/\sqrt{K}}",
                        "a is a metric over K seeds with standard deviation s; d_k is the per-seed difference between two methods.")]})
    algorithm = ["Download the dataset; remove duplicates; split train / validation / test with a fixed seed.",
                 "Fit preprocessing on the training split only.",
                 "Run a 2-minute self-check of the code on a small subset.",
                 "For every seed and every method: train on the training split; predict the clean test set"
                 + (" and every gap condition" if conds else "") + "; save the raw predictions.",
                 "Compute metrics from the predictions; check that no test sample is in the training data.",
                 "Compare the proposed method with each baseline across seeds (paired t-test)."]
    n_drop = 0
    for s in steps:
        ok = [q for q in s["equations"] if equations.valid(q["latex"])]
        n_drop += len(s["equations"]) - len(ok)
        s["equations"] = ok
    db.log_activity(project_id, NAME, f"Methodology: {len(steps)} steps, {sum(len(s['equations']) for s in steps)} equations"
                    + (f" ({n_drop} invalid equations dropped)" if n_drop else "") + ".")
    return {"steps": steps, "algorithm": algorithm}


def _ai_steps(p, gap, plan) -> list[dict]:
    spec, L = plan["spec"], plan["labels"]
    data = llm.complete_json(SYSTEM, PROMPT.format(
        topic=p["topic"], gap=gap.get("title", p["topic"]), why=gap.get("description", ""), task=f"{spec['family']} {spec['task']}",
        dataset=plan["dataset"]["name"], proposed=L[plan["proposed"]], baselines=", ".join(L[b] for b in plan["baselines"]),
        conds=", ".join(spec["conditions"])), default={})
    out = []
    for s in (data.get("steps") or [])[:2]:
        if not isinstance(s, dict) or not s.get("title"):
            continue
        text = " ".join(x for x in re.split(r"(?<=[.!?])\s+", str(s.get("text", ""))) if not re.search(r"\d+(\.\d+)?\s*%", x))
        eqs = [e for e in s.get("equations", []) if isinstance(e, dict) and e.get("latex") and e.get("explain")]
        out.append({"title": str(s["title"])[:80], "text": text, "equations": eqs, "ai": True})
    return out
