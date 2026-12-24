# Sample experiment outputs (internal test run)

Produced by `tests/e2e/run_experiment_e2e.py` on two non-image topics. The paper corpora (titles, abstracts) are
SYNTHETIC test fixtures and the gaps come from the offline demo AI, so these papers are for checking the app
only and must not be submitted. The datasets (WDBC, SMS Spam Collection) and all measured numbers are real:
the notebooks were executed and every number in the papers is recomputed from the raw predictions.

- `experimental_paper_medical.*`: breast cancer diagnosis; MIMIC-III (rank 1) skipped, WDBC chosen.
- `experimental_paper_spam.*`: SMS spam detection on the SMS Spam Collection.
- `notebook_*.ipynb`: the generated Colab notebooks; `experiment_*.py`: the checked experiment code.
- `dataset_trail_*.json`: every dataset check with its reason. `experiment_checks.md`: all checks.
