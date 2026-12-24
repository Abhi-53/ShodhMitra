# ShodhMitra

**An agentic AI framework that takes a research topic to a validated, feasible research gap, with proof from real papers.**

ShodhMitra searches the literature, ranks and reads papers, compares them, finds research gaps,
checks whether each gap is feasible, and then advises on a solution, with a mentor chat that
answers only from your papers. Every claim carries the paper name, page number and link.

---

## 1. Quick start on Windows

1. Install **Python 3.10 to 3.13** from https://www.python.org/downloads/ . During install, tick **"Add python.exe to PATH"**.
2. Unzip this folder somewhere simple, for example `C:\ShodhMitra`.
3. Double-click **`setup.bat`**. It creates a virtual environment and installs everything (5 to 10 minutes the first time).
4. Get a free Gemini key at https://aistudio.google.com/apikey (sign in with Google, "Create API key").
   Optionally get a free Groq key at https://console.groq.com/keys as a backup.
5. Open the **`.env`** file (created by setup) in Notepad, paste the key after `GOOGLE_API_KEY=`, save.
6. Double-click **`run.bat`**. Your browser opens at http://localhost:8501 .
7. Create an account, click **New research**, type your topic, and follow the dashboard.

No key yet? Double-click **`run_demo_mode.bat`** to try the interface with simulated answers.

Manual commands (any OS):

```
python -m venv .venv
.venv\Scripts\activate        (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         (then add your key)
streamlit run app.py
```

The first run downloads a small local embedding model (about 80 MB) once.

---

## 2. How it works

| # | Agent (file) | What it does | Uses AI tokens? |
|---|---|---|---|
| 1 | `agents/planning_agent.py` | Topic to research questions, keywords and search queries | 1 call |
| 2 | `agents/search_agent.py` | Searches OpenAlex, Semantic Scholar, arXiv, PubMed (+ IEEE Xplore with a key); removes duplicates | No |
| 3 | `agents/ranking_agent.py` | Scores relevance (local embeddings), citations, recency, venue | No |
| 3b | `agents/screening_agent.py` | PRISMA-style screening: removes off-topic, out-of-range and unscreenable records, then checks the rest against your inclusion/exclusion criteria; stores a reason for every decision; selects papers and flags paywalled ones for upload | 1 call per 20 records |
| 4 | `agents/reader_agent.py` | Downloads open PDFs, reads uploads, stores text with page numbers in ChromaDB | No |
| 5 | `agents/analysis_agent.py` | Paper cards: problem, method, dataset, results, limitations, future work, each with a verified quote | 1 per paper |
| 6 | `agents/comparison_agent.py` | Cross-paper matrix + agreements, conflicts, trend and a taxonomy of approaches | 1 call |
| 7 | `agents/gap_agent.py` | Research gaps backed by verified quotes, with what the closest existing methods already do, what they leave unsolved, and the novelty; unproven gaps are dropped | 1 call |
| 8 | `agents/feasibility_agent.py` | Searches Hugging Face and OpenAlex for datasets; scores a 100-point checklist | 1 call |
| 9 | `agents/validation_agent.py` | Re-checks every quote against the paper text; grades support | No |
| 10 | `agents/solution_agent.py` | Verdict (green / amber / red) + cited plan, or a roadmap if not feasible | 1 call |
| 11 | `agents/mentor_agent.py` | Mentor chat with auto-titled history, citations and suggested questions | 1 per question |
| 12 | `agents/reading_agent.py` | Which papers (and pages) to read for any question | No |
| 13 | `agents/gap_summary_agent.py` | One-page gap summary (PDF/DOCX) with paper, page and link proofs | No |
| 16 | `agents/dataset_agent.py` | Walks down the paper ranking and picks the first openly downloadable dataset (catalogue, Hugging Face Hub, OpenML), with a reason for every skip | No |
| 17 | `agents/task_agent.py` | Data type, task, target, proposed method and baselines (from the papers) and the test conditions that measure the gap | 1 call |
| 18 | `agents/methodology_agent.py` | Solution methodology: ordered steps with numbered equations and symbol explanations | 1 call |
| 19 | `agents/codegen_agent.py` | Writes the experiment code for the gap; checks syntax, contract and safety; dry-runs it; repairs it (also from a Colab error) | 1-3 calls |
| 20 | `agents/colab_agent.py` | Builds the Google Colab notebook (self-check, full run, results zip) | No |
| 21 | `agents/results_agent.py` | Verifies the uploaded results and recomputes every metric and test from the raw predictions | No |
| 22 | `agents/paper_agent.py` | Writes the research paper for the gap from the verified, measured results | Optional 1 call |
| 14 | `agents/report_agent.py` | Final report as an IEEE two-column systematic literature review: PRISMA-style methodology (databases, exact queries, dates, criteria, selection table), taxonomy, gaps vs. existing methods, evaluation protocol, threats to validity; fitted to the pages you choose (PDF/DOCX) | 1 call |

The agents are wired together with **LangGraph** in `graph/workflow.py`. The pipeline pauses for the
user after planning and after ranking, and can resume from any step.

### Feasibility verdicts

| Verdict | Score | Meaning |
|---|---|---|
| Evidence-backed | 70 to 100 | Data exists and the method has worked on a similar problem |
| Theoretically possible (Low / Medium confidence) | 40 to 69 | Partly supported; must be proven first |
| Not feasible right now | 0 to 39 | Missing data or contradicted; ShodhMitra gives a roadmap instead |

Score = data available (30, from real dataset search) + method proven elsewhere (30) + practical compute (20) + no conflicting evidence (20).
It is a transparent checklist, **not a probability**, and the app always shows this disclaimer.

### Honesty (anti-hallucination) rules
* Every extracted fact must have a quote that is found word-for-word (fuzzy match 88%+) in the paper text, or it is marked unverified or removed.
* References are built only from real metadata returned by the paper APIs.
* The AI is allowed to say "not stated" or "not covered by your papers".
* AI ideas that no paper supports are labelled **"Idea, not yet proven"**.

### Staying within free limits
* Only the most relevant chunks of each paper are sent to the AI, never whole PDFs.
* Calls are spaced (`LLM_RPM`, default 8 per minute); every answer is cached in SQLite.
* If Gemini hits a limit: retry, then Gemini Flash-Lite, then Groq.
* A full run on 10 papers is about 15 to 20 AI calls; the sidebar shows usage for today.

---

## 2b. Experiments: solve the gap you choose, then write the paper

ShodhMitra does not stop at a proposed investigation, and it is not tied to one topic. It works for tabular
data (for example medical or financial records), text (for example spam, sentiment or news) and images. After the
literature pipeline, open **Experiments**:

1. **Pick a gap** from the findings and press **Plan experiment and write the code**. The app
   * picks the **dataset of the rank-1 paper**; if it cannot be downloaded automatically (credentialed access such
     as MIMIC, Kaggle key, gated, private, too large, no labels) it moves down the ranking and records every check
     with its reason. You can also enter a public dataset yourself (Hugging Face id, OpenML name, or a CSV link);
   * decides the data type, task and target, the **proposed method** (the strongest method used in the analysed
     papers), two baselines, and the **test conditions that measure the gap** (for example noisy or missing
     measurements, typos in text, less training data, label noise, image compression);
   * writes the **solution methodology**: ordered steps with **numbered equations** and an explanation of every
     symbol, plus an algorithm box. Standard formulas come from a checked library; the AI adds gap-specific steps,
     and any equation that does not render is dropped;
   * has the AI **write the experiment code for this gap** against a fixed contract, then checks it: it must parse,
     define the required functions, contain nothing unsafe (shell, deleting files, eval), and pass a small **dry
     run** on your computer when the packages and the data are available. A failing version goes back to the AI
     with the error (up to two repairs); if it still fails, a tested reference implementation is used. You can
     read the code and every check on the **Experiment code** tab;
   * fixes the hypotheses before any result exists.
2. **Download the Colab notebook**, open it at colab.research.google.com (File → Upload notebook) and **Run all**
   (choose a T4 GPU only when the notebook says so, for transformer or image models). The notebook first runs a
   2-minute **self-check**; if it fails, paste the printed error into **Fix the code**, download the new notebook
   and run that. Then it downloads the dataset, removes duplicates, splits the data once, trains every method with
   every seed (each seed on a different 90% subsample of the training data, with a fixed test set), tests every
   gap condition, keeps the run inside the session budget, and downloads `shodhmitra_results.zip`.
3. **Upload the results file.** The app checks that it belongs to the plan and the code version, that no test
   sample is in the training data and that every run finished, and **recomputes every metric** from the raw
   per-sample predictions (an edited number is rejected). It then computes mean ± SD, 95% CIs, the degradation
   under each condition and paired t-tests, and judges each hypothesis.
4. **Write the paper** (PDF or Word, IEEE two-column): introduction from the gap and its evidence, related work
   from the analysed papers, the dataset choice, the methodology with equations, the setup, results tables and
   figures, hypothesis outcomes, discussion, limitations and conclusion. No number is invented.

The review paper (Reports) also gains a **Proposed Solution Methodology** section with the same steps and equations.

Supported today: tabular classification and regression (scikit-learn models, HistGB/XGBoost, MLP), text
classification (TF-IDF models; DistilBERT, BERT, RoBERTa, DeBERTa on a GPU) and image classification (timm CNNs and
vision transformers on a GPU). Other tasks (segmentation, detection, generation, time-series forecasting) are not
yet supported; the app says so instead of producing code that cannot be checked. The quality of AI-written code
depends on the model; the dry run, the Colab self-check and the result checks are what make it safe to rely on.
A CSV link is read as tabular data (add `| column` to name the target, otherwise the last column is used).

## 3. Project structure

```
shodhmitra/
  app.py                 Streamlit entry point (login, navigation, sidebar)
  agents/                one file per agent (see table above)
  graph/workflow.py      LangGraph orchestration
  sources/               OpenAlex, Semantic Scholar, arXiv, PubMed, IEEE, Hugging Face clients
  core/                  config, SQLite database, login, LLM router, PDF parsing, ChromaDB,
                         quote verification, PDF/DOCX export, offline mock LLM
  experiments/           harness.py (fixed part of every notebook), templates/ (tested reference code per
                         data type) and verified references
  views/                 dashboard pages and the colourful UI kit
  tests/                 pytest: unit tests + full pipeline test (offline)
  .streamlit/config.toml light and dark themes
  data/                  created at runtime: database, PDFs, vectors, generated files
```

## 4. Tech stack
Python, Streamlit, LangGraph, LangChain, Google Gemini (free tier) with Groq fallback, ChromaDB with
local all-MiniLM-L6-v2 embeddings (ONNX), SQLite, PyMuPDF, RapidFuzz, python-docx, ReportLab, Plotly, bcrypt.

## 5. Tests

```
.venv\Scripts\activate
pytest -q
```
Tests run fully offline with the mock LLM and fake paper sources.

### Internal end-to-end evaluation

Double-click `run_evaluation.bat` (or `python tests\e2e\run_review.py evaluation_output`). It runs the whole
pipeline on "AI-generated image detection" with a test corpus (including off-topic papers such as weed
detection, clinical decision support and FakeCatcher video deepfakes, duplicates, an out-of-range year and a
record without an abstract) and a simulated AI that makes deliberate mistakes (wrong screening decisions,
a paraphrased quote, a hallucinated gap, invalid paper ids, a citation of an excluded paper). It then checks
the results and the IEEE report against every reviewer point, runs a 100-paper review, and writes
`evaluation_output/evaluation_checklist.md` plus sample reports. Abstracts in the test corpus are synthetic,
so the sample reports are for checking the app only, not for submission.

`python tests\e2e\run_experiment_e2e.py <out>` tests the experiment workflow on two non-image topics (breast
cancer diagnosis on WDBC, SMS spam detection on the SMS Spam Collection): it picks the dataset down the ranking,
injects a broken AI code version that must be caught and repaired, executes the generated notebook with a Jupyter
kernel, rejects tampered result files, writes the paper and checks every number in it against the raw predictions.

## 6. Troubleshooting
* **"No AI key set"**: put `GOOGLE_API_KEY=...` in `.env` (no quotes, no spaces) and restart `run.bat`.
* **"model name not found"**: ShodhMitra already falls back to `gemini-flash-latest`. If it still fails, copy a free Flash model name from Google AI Studio into `GEMINI_MODEL` in `.env`.
* **Check everything is connected**: Settings & help > "Test AI connection" and "Test paper sources".
* **Limit reached**: wait a minute; finished steps are saved. Add a Groq key as backup.
* **No papers found**: check your internet connection or broaden the queries in the plan.
* **Light/dark**: menu (three dots, top right) > Settings > Theme.
* **Start fresh**: close the app and delete the `data` folder.
