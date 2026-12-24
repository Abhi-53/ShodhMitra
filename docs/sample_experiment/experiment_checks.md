# v7 end-to-end checks (two non-image topics)

Synthetic paper corpora, offline demo LLM, notebooks executed on this CPU with the real public datasets.

| Topic | Check | Result | Detail |
|---|---|---|---|
| medical | Literature pipeline produced gaps | PASS | 4 gaps; 6 analysed papers |
| medical | Dataset search starts at the rank-1 paper | PASS |  |
| medical | Every dataset check has a reason | PASS | 1 checks |
| medical | An accessible public dataset was chosen | PASS | Wisconsin Diagnostic Breast Cancer from the rank-1 paper |
| medical | Broken AI code was caught by the dry run | PASS | AI code: failed -> AI repair 1: ok |
| medical | The code was repaired automatically and passed the dry run | PASS | source ai-repaired, dry run passed (4 s) |
| medical | Plan: task, proposed method, baselines and conditions | PASS | tabular classification; proposed Gradient boosting (HistGB); baselines ['SVM (RBF)', 'MLP']; conditions ['clean', 'feature_noise_0.1', 'missing_0.2', 'reduced_train_0.25'] |
| medical | Methodology has solution steps with equations | PASS | 8 steps, 16 equations |
| medical | Every methodology equation renders | PASS |  |
| medical | An invalid AI equation was dropped | PASS |  |
| medical | No image-specific wording in a non-image plan | PASS |  |
| medical | 'Fix the code' returns checked, working code | PASS | Self-check passed on this computer. |
| medical | Notebook is valid and asks for a GPU only when needed | PASS | shodhmitra_experiment_1_69a213.ipynb; GPU needed: False |
| medical | Notebook self-check passed | PASS |  |
| medical | Notebook ran end to end and produced the results zip | PASS | 0.1 min on this CPU |
| medical | Upload with results from another plan is rejected | PASS | The results did not pass the checks: Results belong to this plan: plan id in the results someother, plan id in |
| medical | Upload with edited metrics is rejected | PASS | The results did not pass the checks: Metrics recomputed from raw predictions match: 60 mismatches, e.g. gradie |
| medical | Upload check: Results belong to this plan | PASS | plan id in the results dec57e2b5ec4, plan id in the app dec57e2b5ec4 |
| medical | Upload check: Code is the reviewed version | PASS | code hash 69a21325f55e (expected 69a21325f55e) |
| medical | Upload check: No test sample in the training data | PASS | 0 of 114 test samples also occur in training data |
| medical | Upload check: Metrics recomputed from raw predictions match | PASS | all metrics match |
| medical | Upload check: Every method and seed finished | PASS | all runs finished |
| medical | Upload check: Every run was scored on the full test set | PASS | yes |
| medical | Every decimal number in the paper comes from the verified results or the plan | PASS |  |
| medical | Clean-results table equals an independent scikit-learn recomputation from the raw predictions | PASS | Gradient boosting (HistGB) * 95.78 ± 1.10; SVM (RBF) 98.67 ± 0.52; MLP 94.82 ± 2.77 |
| medical | PDF has numbered equations, an algorithm and no unresolved references | PASS |  |
| medical | PDF contains no image-topic text | PASS |  |
| spam | Literature pipeline produced gaps | PASS | 4 gaps; 5 analysed papers |
| spam | Dataset search starts at the rank-1 paper | PASS |  |
| spam | Every dataset check has a reason | PASS | 1 checks |
| spam | An accessible public dataset was chosen | PASS | SMS Spam Collection from the rank-1 paper |
| spam | Broken AI code was caught by the dry run | PASS | AI code: failed -> AI repair 1: ok |
| spam | The code was repaired automatically and passed the dry run | PASS | source ai-repaired, dry run passed (4 s) |
| spam | Plan: task, proposed method, baselines and conditions | PASS | text classification; proposed TF-IDF + logistic regression; baselines ['TF-IDF + naive Bayes', 'TF-IDF + linear SVM']; conditions ['clean', 'typo_0.05', 'word_dropout_0.2', 'reduced_train_0.25'] |
| spam | Methodology has solution steps with equations | PASS | 8 steps, 16 equations |
| spam | Every methodology equation renders | PASS |  |
| spam | An invalid AI equation was dropped | PASS |  |
| spam | No image-specific wording in a non-image plan | PASS |  |
| spam | 'Fix the code' returns checked, working code | PASS | Self-check passed on this computer. |
| spam | Notebook is valid and asks for a GPU only when needed | PASS | shodhmitra_experiment_2_8ca1d4.ipynb; GPU needed: False |
| spam | Notebook self-check passed | PASS |  |
| spam | Notebook ran end to end and produced the results zip | PASS | 0.1 min on this CPU |
| spam | Upload with results from another plan is rejected | PASS | The results did not pass the checks: Results belong to this plan: plan id in the results someother, plan id in |
| spam | Upload with edited metrics is rejected | PASS | The results did not pass the checks: Metrics recomputed from raw predictions match: 60 mismatches, e.g. tfidf_ |
| spam | Upload check: Results belong to this plan | PASS | plan id in the results e7c8ce95ff5a, plan id in the app e7c8ce95ff5a |
| spam | Upload check: Code is the reviewed version | PASS | code hash 8ca1d4b360a9 (expected 8ca1d4b360a9) |
| spam | Upload check: No test sample in the training data | PASS | 0 of 1034 test samples also occur in training data |
| spam | Upload check: Metrics recomputed from raw predictions match | PASS | all metrics match |
| spam | Upload check: Every method and seed finished | PASS | all runs finished |
| spam | Upload check: Every run was scored on the full test set | PASS | yes |
| spam | Every decimal number in the paper comes from the verified results or the plan | PASS |  |
| spam | Clean-results table equals an independent scikit-learn recomputation from the raw predictions | PASS | TF-IDF + logistic regression * 96.28 ± 0.14; TF-IDF + naive Bayes 96.31 ± 0.01; TF-IDF + linear SVM 97.20 ± 0.24 |
| spam | PDF has numbered equations, an algorithm and no unresolved references | PASS |  |
| spam | PDF contains no image-topic text | PASS |  |

54 of 54 checks pass.