"""Shared knowledge for planning experiments in any field: method families, the conditions that can test a
gap, the code template for each data type, and a catalogue of well-known public datasets with exact
download sources (checked by hand). Unknown datasets are looked up live on the Hugging Face Hub and OpenML."""
from __future__ import annotations

FAMILIES = {
    "tabular": {
        "template": "tabular",
        "methods": {
            "logistic_regression": dict(label="Logistic regression", re=r"logistic regression", ref="cox1958", kind="linear"),
            "linear_regression": dict(label="Linear regression", re=r"linear regression|ridge", ref=None, kind="linear", task="regression"),
            "random_forest": dict(label="Random forest", re=r"random forest", ref="breiman2001", kind="trees"),
            "gradient_boosting": dict(label="Gradient boosting (HistGB)", re=r"gradient boost|gbdt|gbm|lightgbm|catboost", ref="friedman2001", kind="trees"),
            "xgboost": dict(label="XGBoost", re=r"xgboost|extreme gradient", ref="chen2016", kind="trees"),
            "svm": dict(label="SVM (RBF)", re=r"\bsvm\b|support vector", ref="cortes1995", kind="kernel"),
            "knn": dict(label="k-NN", re=r"\bk-?nn\b|nearest neighbou?r", ref="cover1967", kind="instance"),
            "mlp": dict(label="MLP", re=r"\bmlp\b|multi-?layer perceptron|artificial neural network|\bann\b|deep neural network",
                        ref="rumelhart1986", kind="neural"),
        },
        "defaults": {"classification": ["gradient_boosting", "random_forest", "logistic_regression"],
                     "regression": ["gradient_boosting", "random_forest", "linear_regression"]},
        "conditions": {"feature_noise": [0.1, 0.3], "missing": [0.1, 0.3], "reduced_train": [0.1, 0.25], "label_noise": [0.1, 0.2]},
        "default_conditions": ["feature_noise_0.1", "missing_0.2", "reduced_train_0.25"],
        "seeds": [0, 1, 2, 3, 4],
    },
    "text": {
        "template": "text",
        "methods": {
            "tfidf_lr": dict(label="TF-IDF + logistic regression", re=r"logistic regression|tf-?idf", ref="salton1988", kind="linear"),
            "tfidf_svm": dict(label="TF-IDF + linear SVM", re=r"\bsvm\b|support vector", ref="cortes1995", kind="linear"),
            "tfidf_nb": dict(label="TF-IDF + naive Bayes", re=r"naive bayes|\bnb\b", ref="rennie2003", kind="probabilistic"),
            "distilbert": dict(label="DistilBERT", re=r"distil-?bert", ref="sanh2019", kind="transformer"),
            "bert": dict(label="BERT-base", re=r"\bbert\b", ref="devlin2019", kind="transformer"),
            "roberta": dict(label="RoBERTa-base", re=r"roberta", ref="liu2019roberta", kind="transformer"),
            "deberta": dict(label="DeBERTa-v3-small", re=r"deberta", ref="he2021deberta", kind="transformer"),
        },
        "defaults": {"classification": ["distilbert", "tfidf_lr", "tfidf_svm"]},
        "conditions": {"typo": [0.05, 0.1], "word_dropout": [0.1, 0.2], "reduced_train": [0.1, 0.25]},
        "default_conditions": ["typo_0.05", "word_dropout_0.2", "reduced_train_0.25"],
        "seeds": [0, 1, 2],
    },
    "image": {
        "template": "image",
        "methods": {
            "resnet50": dict(label="ResNet-50", re=r"resnet", ref="he2016", kind="cnn"),
            "efficientnet_b0": dict(label="EfficientNet-B0", re=r"efficient-?net", ref="tan2019", kind="cnn"),
            "convnext_tiny": dict(label="ConvNeXt-T", re=r"convnext", ref="liu2022", kind="cnn"),
            "mobilenetv3": dict(label="MobileNetV3-L", re=r"mobile-?net", ref="howard2019mnv3", kind="cnn"),
            "vit_b16": dict(label="ViT-B/16", re=r"\bvit\b|vision transformer", ref="dosovitskiy2021", kind="vit"),
            "deit_s": dict(label="DeiT-S", re=r"\bdeit\b", ref="touvron2021", kind="vit"),
            "swin_t": dict(label="Swin-T", re=r"\bswin\b", ref="liu2021swin", kind="vit"),
        },
        "defaults": {"classification": ["vit_b16", "resnet50", "efficientnet_b0"]},
        "conditions": {"jpeg": [75, 50], "blur": [1.0, 2.0], "noise": [10, 20], "downscale": [0.5]},
        "default_conditions": ["jpeg_75", "blur_1.0", "noise_10", "downscale_0.5"],
        "seeds": [0, 1, 2],
    },
}

# gap words -> condition kinds that measure that gap
GAP_CONDITIONS = [
    (r"missing|incomplete|sparse record", ["missing"]),
    (r"noise|noisy|robust|perturb|corrupt|adversar", ["feature_noise", "typo", "word_dropout", "jpeg", "blur", "noise"]),
    (r"small|limited|scarce|few|low[- ]resource|data[- ]efficien|sample size|label(l)?ed data", ["reduced_train"]),
    (r"label noise|annotation|mislabel", ["label_noise"]),
    (r"compress|jpeg|social media|resiz|resolution", ["jpeg", "downscale"]),
    (r"typo|spelling|informal|slang|misspel", ["typo"]),
]

COND_TEXT = {
    "feature_noise": "Gaussian noise of {v} × the standard deviation added to every numeric test feature",
    "missing": "{p}% of numeric test values removed and imputed",
    "reduced_train": "trained on {p}% of the training data",
    "label_noise": "{p}% of training labels replaced at random",
    "typo": "each character of the test texts changed with probability {v}",
    "word_dropout": "each word of the test texts removed with probability {v}",
    "jpeg": "test images JPEG-compressed at quality {v}",
    "blur": "Gaussian blur σ = {v} px on test images",
    "noise": "Gaussian noise σ = {v} (0-255) on test images",
    "downscale": "test images downscaled by {v} and resized back",
}


def cond_label(c: str) -> str:
    if c == "clean":
        return "Clean test data"
    kind, _, v = c.rpartition("_")
    try:
        p = f"{float(v) * 100:g}"
    except ValueError:
        p = v
    return COND_TEXT.get(kind, kind).format(v=v, p=p)


def cond_short(c: str) -> str:
    if c == "clean":
        return "Clean"
    kind, _, v = c.rpartition("_")
    short = {"feature_noise": "Noise {v}σ", "missing": "Missing {p}%", "reduced_train": "{p}% train data", "label_noise": "Label noise {p}%",
             "typo": "Typos p={v}", "word_dropout": "Word drop p={v}", "jpeg": "JPEG q{v}", "blur": "Blur σ={v}", "noise": "Noise σ={v}",
             "downscale": "Downscale ×{v}"}.get(kind, c)
    try:
        p = f"{float(v) * 100:g}"
    except ValueError:
        p = v
    return short.format(v=v, p=p)


# Well-known datasets with exact, public download sources. modality, task and target are known, so no
# guessing is needed; anything else is looked up live.
KNOWN = [
    dict(names=["Wisconsin Diagnostic Breast Cancer", "WDBC", "Breast Cancer Wisconsin"], modality="tabular", task="classification",
         source=dict(source="sklearn", id="load_breast_cancer"), target="target", rows=569, ref="street1993",
         note="UCI Breast Cancer Wisconsin (Diagnostic), shipped with scikit-learn"),
    dict(names=["Pima Indians Diabetes", "PIMA"], modality="tabular", task="classification",
         source=dict(source="openml", id=37), target="class", rows=768, note="OpenML dataset 37"),
    dict(names=["Diabetes (Efron)", "sklearn diabetes"], modality="tabular", task="regression",
         source=dict(source="sklearn", id="load_diabetes"), target="target", rows=442, ref="efron2004",
         note="Efron et al. diabetes progression data, shipped with scikit-learn"),
    dict(names=["California Housing"], modality="tabular", task="regression", source=dict(source="sklearn", id="fetch_california_housing"),
         target="MedHouseVal", rows=20640, note="StatLib California housing, downloaded by scikit-learn"),
    dict(names=["Heart Disease", "Cleveland Heart Disease", "Statlog Heart"], modality="tabular", task="classification",
         source=dict(source="openml", id=53), target="class", rows=270, note="Statlog (Heart), OpenML dataset 53"),
    dict(names=["Iris"], modality="tabular", task="classification", source=dict(source="sklearn", id="load_iris"), target="target", rows=150),
    dict(names=["Wine"], modality="tabular", task="classification", source=dict(source="sklearn", id="load_wine"), target="target", rows=178),
    dict(names=["SMS Spam Collection", "SMS Spam"], modality="text", task="classification",
         source=dict(source="csv", url="https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
                     sep="\t", header=None, names=["label", "message"]),
         target="label", text_column="message", rows=5572, ref="almeida2011", note="public copy of the UCI SMS Spam Collection"),
    dict(names=["IMDB", "IMDb movie reviews", "Large Movie Review"], modality="text", task="classification",
         source=dict(source="hf", id="stanfordnlp/imdb"), target="label", text_column="text", rows=100000, ref="maas2011"),
    dict(names=["AG News", "AG's News"], modality="text", task="classification", source=dict(source="hf", id="fancyzhx/ag_news"),
         target="label", text_column="text", rows=127600),
    dict(names=["SST-2", "Stanford Sentiment Treebank"], modality="text", task="classification", source=dict(source="hf", id="stanfordnlp/sst2"),
         target="label", text_column="sentence", rows=70042),
    dict(names=["CIFAR-10"], modality="image", task="classification", source=dict(source="hf", id="uoft-cs/cifar10"),
         target="label", image_column="img", rows=60000, ref="krizhevsky2009"),
    dict(names=["MNIST"], modality="image", task="classification", source=dict(source="hf", id="ylecun/mnist"), target="label",
         image_column="image", rows=70000),
    dict(names=["Tiny-GenImage", "GenImage"], modality="image", task="classification", source=dict(source="hf", id="TheKernel01/Tiny-GenImage"),
         target="label", image_column="image", rows=35000, ref="zhu2023genimage",
         note="public 35,000-image subset of GenImage (real vs AI-generated)"),
    dict(names=["CIFAKE"], modality="image", task="classification", source=dict(source="hf", id="yanbax/CIFAKE_autotrain_compatible"),
         target="label", rows=100000, ref="bird2024"),
    # named in papers but not downloadable automatically inside a free Colab session
    dict(names=["MIMIC-III", "MIMIC-IV", "MIMIC"], blocked="credentialed access (PhysioNet training and data-use agreement)"),
    dict(names=["ImageNet", "ILSVRC"], blocked="registration and terms acceptance needed; about 150 GB"),
    dict(names=["ForenSynths", "CNNDetection"], blocked="training set is about 70 GB, too large for one free Colab session"),
    dict(names=["Kaggle"], blocked="Kaggle downloads need the user's API key inside Colab"),
]
