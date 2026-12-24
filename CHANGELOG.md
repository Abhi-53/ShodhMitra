# Changelog

## v7 (6 Dec 2026): solve any gap with AI-written, checked experiment code
- Topic-agnostic: the researcher picks a gap from the findings and ShodhMitra writes the experiment for that gap,
  whatever the topic (tabular, text or image data). The v7 draft's fixed real-vs-AI-image pipeline is removed.
- Dataset picker: starts at the rank-1 paper's dataset and moves down the ranking until one is openly
  downloadable (catalogue of known public datasets, Hugging Face Hub, OpenML); credentialed, gated, private,
  Kaggle-only or too-large datasets are skipped with the reason. A user can enter a dataset instead.
- Task planner: data type, task and target from the dataset; proposed method and two baselines from the methods
  in the analysed papers; test conditions chosen to measure the gap.
- Solution methodology with numbered equations and symbol explanations for every method and condition,
  rendered in the PDF and Word papers; broken AI equations are dropped.
- AI code writer: writes experiment.py against a fixed contract; static checks (syntax, required functions,
  unsafe calls), a local dry run, up to two automatic repairs, and a tested fallback. "Fix the code" repairs the
  code from an error pasted from Colab.
- Google Colab notebook with a fixed harness: 2-minute self-check, seeds, metrics from raw predictions,
  train/test overlap check, per-seed training subsamples for paired tests, time budget, resumable runs, results zip.
- Results checker: plan and code version, overlap, finished runs, every metric recomputed from the predictions
  (edited numbers are rejected); mean ± SD, 95% CIs, degradation per condition, paired t-tests, hypothesis verdicts.
- Paper writer for any topic, plus a "Proposed Solution Methodology" section in the review paper.
- Tested end to end on two non-image topics (55 of 55 checks pass).

## v6 (6 Dec 2026): real experiments and an experimental paper
- New Experiments page and four agents (experiment design, experiment runner, results analysis, empirical paper
  writer). For AI-generated image detection the app now runs the study itself: downloads public datasets and
  pretrained weights (SHA-256 checked), generates DDPM / DCGAN / BigGAN-deep images, trains ResNet-50,
  EfficientNet-B0, ViT-B/16 and a CNN-ViT hybrid under identical conditions and several seeds, evaluates seen and
  unseen generators, a cross-dataset pair, 20 image transformations and computational cost, and computes
  statistics (mean ± SD, 95% CIs, DeLong, McNemar, Holm, paired t-tests).
- New experimental IEEE paper: methodology, dataset and model tables, results tables and figures, pre-registered
  hypotheses with outcomes, discussion, limitations and conclusion, all generated from the measured results.
  A number guard removes any AI-written sentence that contains a number that was not measured.
- Three experiment sizes (Quick CPU, Standard CPU overnight, Full GPU); runs continue in the background and resume.
- `tests/e2e/check_paper_numbers.py` recomputes the metrics from the raw predictions and checks every number in
  the paper.
- The review report is now labelled as a systematic review paper and points to Experiments for measured results.
- Tested end to end on real data on a 4-core CPU (Quick size, 3 seeds, 4 models): every number in the generated
  paper traced back to the saved predictions (`docs/sample_experiment/number_check.md`).
- Paper layout: table and figure numbers follow what is actually included, empty sections are skipped, columns
  never split numbers or model names, acronyms stay in capitals in captions, and names with characters the PDF
  font lacks (e.g. Lađević) are printed in their base letters instead of boxes.

## v5 (6 Dec 2026): internal end-to-end evaluation
- New evaluation harness (`tests/e2e/`, `run_evaluation.bat`): full pipeline on AI-generated image detection with
  off-topic papers and a simulated AI that makes deliberate mistakes; 62 automated checks against the reviewer's
  points, plus a 100-paper run. All 62 pass.
- Screening now uses two independent AI passes (lenient and strict reviewer, different record order),
  reports agreement and Cohen's kappa, and resolves disagreements with a third tie-break pass.
- Fixed: choosing a gap erased its prior methods, novelty and justification from the report.
- Fixed: the report could cite a paper that had been excluded in screening; only analysed papers can now be cited.
- Fixed: feasibility showed a score of 70+ next to "Theoretically possible"; the capped score is now shown.
- Fixed: method names such as ImagiNet, Bi-LORA and UnivFD were lower-cased in the report.
- Report: new "Characteristics of Included Studies" table, table columns sized to content, long cells cut at
  word boundaries, prior methods named with their authors ("Wu et al. [6] LASTED ..., but ...").

## v4 (6 Dec 2026): reviewer fixes
- Papers to read in depth: now up to 100 (5, 10, 15, 20, 30, 50, 75, 100). Search fetches up to 50 results
  per source per query when you ask for many papers.
- New Screening agent (between ranking and reading). Off-topic papers no longer reach the review:
  E1 low semantic similarity to the topic, E2 outside the year range, E3 no abstract, E4 below the screening pool,
  E5 fails your written inclusion/exclusion criteria (AI title/abstract screening). Every decision is stored
  with a reason; the Papers page has an "Excluded" tab and you can override any decision.
- The plan now has editable inclusion and exclusion criteria.
- Reproducible methodology: the app records the databases, exact queries, search date, year range, records per
  database, duplicates removed, exclusions by reason, eligible, selected, full text vs abstract only, analysed.
- Comparison agent builds a taxonomy of approaches; the report's related work is organised by it.
- Gap agent states, for every gap, what the closest existing methods already do and what they leave unsolved,
  why it is a real gap (number of supporting papers), and the novelty of addressing it.
- Report is now a systematic literature review: SLR title, PRISMA-style selection table, research questions,
  explicit contributions, eligibility criteria, taxonomy, gaps vs prior methods, proposed evaluation protocol
  (datasets, baselines, metrics), research agenda and a Threats to Validity section computed from the real counts.
- Tests: 13 automated tests, including off-topic screening.

## v3 (6 Dec 2026)
- Cleaner, more professional look: removed the emoji icons from buttons, headings, menus and messages.
- Final report is now a real IEEE conference paper (IEEEtran layout, US Letter): title, author block
  (up to 6 authors, 3 per row), Abstract and Index Terms in bold, two columns side by side, section headings
  I, II, III in small caps, A, B subsections in italics, TABLE I captions, numbered IEEE references in citation order,
  page numbers. One two-column sheet counts as one page. Also available as a two-column DOCX.
- The report asks how many pages you need (2 to 15) and fits the paper to that count, adding or trimming
  related work, gaps, quotes and tables automatically.
- Report form also asks for the paper title (optional) and the authors.
- Tests: 12 automated tests, including the IEEE two-column layout and page limit.

## v2 (5 Dec 2026)
- Default models updated to Google's current stable free models: `gemini-3.6-flash`, then `gemini-3.5-flash-lite`,
  then the `gemini-flash-latest` alias automatically if a model is renamed, then Groq.
- Clear error messages for an invalid key, a renamed model, a free-tier limit or a network problem.
- Paper APIs are called politely (arXiv 1 call per 3 s, Semantic Scholar 1 per s), with retries on busy servers,
  so searches are less likely to be blocked.
- Settings: new "Test paper sources" button shows which of OpenAlex, Semantic Scholar, arXiv, PubMed and Hugging Face are reachable.
- Dashboard: shows how many papers each source returned; if nothing is found, offers "Retry search" or "Edit the plan".
- Report: new "At a glance" summary table and a Methodology section.
- Tests: 10 automated tests (was 7), including AI fallback, clear errors, duplicate removal and a broken source.

## v1 (4 Dec 2026)
- First working version: login, dashboard, 14 agents with LangGraph, search, ranking, uploads, analysis,
  comparison, gaps with verdicts, solution advisor, mentor chat, reading list, files, insights, exports.
