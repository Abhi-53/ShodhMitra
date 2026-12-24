"""Experiment code.

harness.py       fixed harness embedded in every generated Colab notebook: seeds, self-check, metrics from raw
                 predictions, train/test overlap check, time budget, results zip.
templates/       tested reference implementations per data type (tabular, text, image). The AI code writer
                 adapts them to the chosen gap; if its code fails the checks, the template is used.
references.py    verified references for the methods, datasets and statistics cited in experimental papers.
"""
