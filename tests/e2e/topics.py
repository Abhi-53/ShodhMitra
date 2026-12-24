"""Two non-image test topics for the v7 end-to-end test.

IMPORTANT: every title, author list and abstract below is SYNTHETIC text written for testing. They are not
real papers. Outputs built from these corpora are internal test runs and must not be cited.
The datasets they name are real and public (WDBC, MIMIC-III, SMS Spam Collection, Kaggle)."""
from __future__ import annotations


def _r(key, title, abstract, body, year=2021, oa=True, venue="Test Journal"):
    return dict(key=key, title=title, authors="A. Tester, B. Checker", year=year, venue=venue, oa=oa, abstract=abstract,
                body=body, label="relevant")


MEDICAL = dict(
    topic="Breast cancer diagnosis with machine learning",
    objectives="Find open problems in machine-learning diagnosis of breast cancer from clinical measurements",
    corpus=[
        _r("m1", "Machine learning for breast cancer diagnosis from electronic health records",
           "We study machine learning for breast cancer diagnosis using electronic health records from the MIMIC-III database. "
           "Gradient boosting achieved the best area under the curve among the compared machine learning models. "
           "Model performance degraded when clinical measurements were missing or noisy.",
           ["A key limitation is that measurement noise and missing values in clinical data were not evaluated systematically.",
            "Future work should test whether breast cancer diagnosis models remain reliable when measurements are noisy."]),
        _r("m2", "Random forest and gradient boosting for breast cancer diagnosis on the Wisconsin data",
           "We compare random forest, gradient boosting and logistic regression for breast cancer diagnosis on the "
           "Wisconsin Diagnostic Breast Cancer (WDBC) dataset of fine needle aspirate measurements. "
           "Gradient boosting reached the highest accuracy for breast cancer diagnosis in our cross-validation study.",
           ["The study reports accuracy only on clean measurements and does not evaluate robustness to measurement error.",
            "Future work should evaluate breast cancer diagnosis models with fewer labelled training samples."]),
        _r("m3", "Support vector machines for breast cancer diagnosis",
           "Support vector machines with a radial basis function kernel are applied to breast cancer diagnosis on the WDBC data. "
           "The support vector machine separates benign and malignant tumours with high accuracy after feature scaling. "
           "Results depend strongly on the choice of kernel parameters for breast cancer diagnosis.",
           ["Our models were evaluated on a single split without repeated random seeds, which limits the conclusions."]),
        _r("m4", "Deep neural networks for breast cancer diagnosis from clinical features",
           "A multilayer perceptron is trained for breast cancer diagnosis from tabular clinical features. "
           "The neural network matches gradient boosting on clean data but is more sensitive to label noise in breast cancer diagnosis. "
           "We discuss when deep learning is useful for small clinical tables.",
           ["Noisy diagnostic labels reduce the accuracy of the neural network more than that of tree ensembles."]),
        _r("m5", "Explainable machine learning for breast cancer diagnosis",
           "We combine logistic regression and random forest with feature attributions for breast cancer diagnosis. "
           "Explanations agree with clinical knowledge about nucleus size and texture in breast cancer diagnosis. "
           "Explanations change when input features are perturbed.",
           ["The stability of the diagnosis under perturbed inputs remains an open problem for clinical deployment."]),
        _r("m6", "k-nearest neighbour classification for breast cancer diagnosis",
           "k-nearest neighbour classification is evaluated for breast cancer diagnosis on fine needle aspirate features. "
           "Distance weighting improves breast cancer diagnosis accuracy for small values of k. "
           "Performance drops when irrelevant features are added to the data.",
           ["Future studies should compare k-nearest neighbour classification with ensembles under identical conditions."]),
    ])

SPAM = dict(
    topic="SMS spam detection",
    objectives="Find open problems in automatic SMS spam detection",
    corpus=[
        _r("s1", "SMS spam detection with machine learning on Kaggle data",
           "We build an SMS spam detection system using messages collected from a Kaggle competition dataset. "
           "A linear support vector machine on TF-IDF features gave the best F1 score for SMS spam detection. "
           "Spammers deliberately misspell words to evade SMS spam detection filters.",
           ["A limitation is that SMS spam detection models were not tested on messages with deliberate misspellings.",
            "Future work should evaluate SMS spam detection under obfuscated and noisy message text."]),
        _r("s2", "Naive Bayes and support vector machines for SMS spam detection",
           "We compare naive Bayes, logistic regression and a support vector machine for SMS spam detection on the "
           "SMS Spam Collection of 5,574 labelled messages. The support vector machine achieved the highest accuracy for SMS spam detection. "
           "Short messages with abbreviations remain hard for SMS spam detection.",
           ["Our evaluation does not consider spam messages with character-level obfuscation such as typos.",
            "Future work should study SMS spam detection with fewer labelled training messages."]),
        _r("s3", "Logistic regression baselines for SMS spam detection",
           "Logistic regression on word n-gram features is a strong baseline for SMS spam detection on the SMS Spam Collection. "
           "Character n-grams help SMS spam detection when words are misspelled. "
           "We release the preprocessing pipeline for SMS spam detection.",
           ["Results were obtained on a single random split, so their variability across seeds is unknown."]),
        _r("s4", "Feature engineering for SMS spam detection",
           "We study hand-crafted features such as message length and URLs for SMS spam detection with logistic regression. "
           "Simple features complement TF-IDF for SMS spam detection on short texts. "
           "Feature importance differs between spam campaigns.",
           ["Spam campaigns change over time, which can reduce SMS spam detection accuracy."]),
        _r("s5", "Robustness of SMS spam detection to adversarial text",
           "We examine how character swaps and word deletions affect SMS spam detection with naive Bayes and support vector machines. "
           "Small perturbations of the message text reduce SMS spam detection recall noticeably. "
           "Robust SMS spam detection needs evaluation under perturbed messages.",
           ["No standard protocol exists for testing SMS spam detection under typos and word dropout."]),
    ])
