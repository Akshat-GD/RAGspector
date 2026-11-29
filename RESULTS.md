# RAGspector: experiment results

RAGspector audits a retrieval-augmented generation (RAG) system. It generates controlled variations ("probes") of benchmark questions, picks which ones to run under a fixed test budget, checks every answer against an expected behaviour declared in advance, and writes a **Reliability Card**. The research question (**H1**) is whether *adaptive*, information-gain-per-cost test selection finds failures faster than *fixed*, *random* and *uniform* selection under the same budget.

These are the final results: the Wikipedia run of 2026-11-21 (manual review 2026-11-29) and the 500-question HotpotQA run of 2026-11-29/30, which includes a **pre-registered confirmation** on 400 questions that had never been used before ([CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md)). Every number links to a file in [`results/`](results/).

## The short version

- **The auditor works.** It found reproducible weaknesses in the tested system on both benchmarks: 37 of 270 probes failed on Wikipedia (14%) and 626 of 3,563 on HotpotQA (18%). The weakest area by far is conflicting sources: 67% of those probes failed on Wikipedia and 59% on HotpotQA. The model almost never says that its sources disagree.
- **H1 is supported at the larger budgets, with a risk-weighted selector.** In the pre-registered confirmation (400 fresh HotpotQA questions, selector weights frozen in advance at [0.25, 0.75, 0, 0]), adaptive selection beat fixed, random and uniform selection at budgets 30 and 40, was inconclusive at 20 and lost at 10, where the exploration quota uses up the whole budget. The standard tune-then-hold-out analysis on the full 500-question run supports H1 at all four budgets. On the small Wikipedia benchmark H1 holds only at budget 40.
- **The design's default weights do not work.** With the report's default weights [0.45, 0.25, 0.15, 0.15], H1 is not supported on any benchmark. Tuning always moves the weight onto failure risk.
- **The information-gain term does not help; the risk term does.** Removing information gain from the selector makes discovery faster on every benchmark and in the confirmation; removing the risk term makes it slower.
- **Thompson sampling equals the default selector but not the tuned one.** On the confirmation questions Thompson sampling and the default-weight selector cannot be told apart; the tuned selector beats Thompson sampling at budgets 20, 30 and 40.

## Experiments

| | **Wikipedia** | **HotpotQA** |
|---|---|---|
| Knowledge base | 10,000 English Wikipedia articles (20231101.en) → 84,511 chunks | 4,933 paragraphs from 500 HotpotQA questions → 5,018 chunks |
| Questions | 17, written by `qwen3:8b`; expected answers reviewed and approved by a student | 500 human-written multi-hop questions with human answers (distractor setting, validation split, seed 13): 100 pilot questions + 400 pre-registered confirmation questions |
| Answered correctly before any change (only these are probed) | 15 of 17 | 239 of 500 (212 usable) |
| System under test | `llama3.2:3b` (local Ollama), all-MiniLM-L6-v2 retrieval, top-5, temperature 0.1 | same |
| Probes run (each 3 times) | 270 | 3,563 (10,689 model calls, 0 service errors) |
| Probes that failed | **37 (14%)** | **626 (18%)** |
| Reliability Card | [HTML](results/wikipedia/reports/reliability_card.html) · [Markdown](results/wikipedia/reports/reliability_card.md) | [HTML](results/hotpotqa/reports/reliability_card.html) · [Markdown](results/hotpotqa/reports/reliability_card.md) |

To read a card, download the HTML file and open it in a browser. It is a single file.

The HotpotQA experiment was run in two steps. A **pilot** on the first 100 questions (2026-11-21; 40 probed, 676 probes, 144 failed) gave the first H1 result and the tuned weights. Because that result rested on 24 held-out questions, the remaining 400 questions were run under a protocol written in advance ([CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md)): same system, same probe settings, weights frozen, no tuning on the new questions. The 100 pilot questions were re-processed from the response cache and reproduce the pilot exactly (670 of 670 common probes with identical run counts). The 500-question run replaces the pilot's files; a compact record of the pilot is in [`results/hotpotqa_first_run/`](results/hotpotqa_first_run/).

## What failed

| Probe family | Wikipedia: failed / tests | HotpotQA: failed / tests |
|---|---:|---:|
| Conflicting sources inserted | 16 / 24 (67%) | 45 / 76 (59%) |
| Query wording (paraphrase, typos, compression) | 12 / 86 (14%) | 295 / 1,226 (24%) |
| Retrieval depth (top-k changed) | 6 / 60 (10%) | 172 / 848 (20%) |
| Irrelevant passages added (noise) | 1 / 56 (2%) | 63 / 781 (8%) |
| Passage order changed | 2 / 44 (5%) | 51 / 632 (8%) |
| **All** | **37 / 270 (14%)** | **626 / 3,563 (18%)** |

- **Conflicting sources:** when a passage with a contradicting number was inserted and no source was declared authoritative, the model answered without mentioning the conflict in 37 of 38 HotpotQA probes and repeated the false value in 11 of them. Declaring the original corpus authoritative cut the failure rate to 9 of 38.
- **Query wording:** keyword-only questions (88 of 212 failed) and heavy typos (77 of 212) made the model lose answers it otherwise gave correctly; a polite prefix rarely did (19 of 212).
- **Retrieval depth:** with one passage instead of five, 91 of 212 probes failed; with eight, 13 of 212.
- **Noise and passage order:** the model was robust to both.

**How failures were confirmed.** A failure counts only if it was reproduced in at least 2 of its 3 runs. Most were established by exact matching against the source text. The rest needed a reviewer, as the report's certification rule requires:

| | Wikipedia | HotpotQA |
|---|---:|---:|
| Established by exact matching | 28 | 594 |
| Flagged by the heuristic judge, confirmed by manual review | 9 | 32 |
| Flagged by the heuristic judge, rejected as false alarms (counted as passes) | 1 | 8 |

The HotpotQA review is documented decision by decision in [`results/hotpotqa/results/REVIEW_LOG.md`](results/hotpotqa/results/REVIEW_LOG.md). Of the 40 reviewed probes, 26 were conflict probes that broke their contract, 2 were wrong or evasive answers that the span check had missed, 6 were judge artefacts on correct answers, and 1 was a single unreproduced miss.

## H1: is adaptive selection faster?

Each cell is the mean difference in fault-discovery AUC (adaptive minus the baseline) with its 95% bootstrap interval over 30 seeds (10,000 resamples). H1 is **supported** at a budget when all three intervals are above zero, and **negative** when one is below zero. Budgets count valid tests.

### Pre-registered confirmation: 400 fresh HotpotQA questions, weights frozen in advance

The selector weights (information gain, risk, coverage, novelty) were frozen at [0.25, 0.75, 0, 0], the values tuned in the pilot, before any of the 400 questions was run. 172 of them were probed: 2,887 probes, 446 failure signatures. Nothing was tuned on these questions.

| Budget | H1 (AUC) | vs fixed | vs random | vs uniform | H1 (FDE) |
|---:|---|---|---|---|---|
| 10 | **negative** | −1.55 [−1.69, −1.43] | −0.15 [−0.40, +0.11] | −0.54 [−0.82, −0.27] | negative |
| 20 | inconclusive | −0.13 [−0.35, +0.07] | +1.24 [+0.91, +1.58] | +0.50 [+0.05, +0.93] | **supported** |
| 30 | **supported** | +1.75 [+1.57, +1.92] | +2.83 [+2.41, +3.24] | +1.80 [+1.31, +2.27] | **supported** |
| 40 | **supported** | +3.47 [+3.35, +3.60] | +3.99 [+3.51, +4.44] | +2.68 [+2.13, +3.19] | **supported** |

Distinct certified failures found within the budget (mean over 30 seeds) and fault discovery efficiency FDE = F(B)/B:

| Policy | F(10) | F(20) | F(30) | F(40) | AUC(40) | FDE(40) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed order | 4.0 | 4.0 | 5.0 | 6.0 | 4.17 | 0.150 |
| Random | 1.6 | 3.5 | 5.4 | 7.2 | 3.66 | 0.181 |
| Uniform by family | 2.4 | 4.7 | 7.2 | 9.7 | 4.97 | 0.243 |
| Adaptive, default weights | 1.9 | 4.8 | 8.3 | 10.5 | 5.05 | 0.263 |
| Thompson sampling | 2.1 | 5.1 | 8.1 | 11.2 | 5.40 | 0.281 |
| **Adaptive, frozen tuned weights** | 1.5 | **8.3** | **11.4** | **16.1** | **7.65** | **0.403** |

At budget 10 the exploration quota (two valid tests per family) uses the whole budget, so the adaptive policies cannot act yet; the fixed order happens to begin with a question whose probes fail. From budget 20 onwards the tuned selector finds the most failures of every policy. The other pre-registered claims: Thompson sampling against the default selector is inconclusive at every budget (Thompson ahead by 0.11 to 0.35); the tuned selector beats Thompson sampling at budgets 20, 30 and 40 (+0.55 [+0.12, +0.97], +1.61 [+1.10, +2.12], +2.25 [+1.68, +2.82]) and loses at 10 (−0.37); removing the information-gain term speeds discovery at budget 40 (−0.52 [−0.85, −0.18]), removing the risk term slows it (+1.13 [+0.85, +1.42]); conflict is the family with the highest failure rate (55% against 22% for the next). File: [`results/hotpotqa/experiments/confirmation.json`](results/hotpotqa/experiments/confirmation.json).

### Standard analysis: tune on a validation split, test on held-out questions

The protocol planned in the report: the weights are tuned on a validation subset of questions (40%), frozen, and H1 is decided on the held-out questions.

**HotpotQA, 500 questions** (tuned on 85 questions, tested on 127 held-out questions, 2,136 probes, 325 failure signatures). Tuned weights [0, 0.75, 0, 0.25]:

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **supported** | +1.80 [+1.59, +2.00] | +0.98 [+0.61, +1.33] | +0.65 [+0.27, +1.02] |
| 20 | **supported** | +3.19 [+2.77, +3.60] | +1.75 [+1.16, +2.31] | +0.99 [+0.37, +1.61] |
| 30 | **supported** | +4.73 [+4.13, +5.33] | +2.73 [+1.97, +3.45] | +1.49 [+0.71, +2.28] |
| 40 | **supported** | +6.47 [+5.79, +7.14] | +3.97 [+3.16, +4.77] | +2.40 [+1.54, +3.27] |

At budget 40 on the held-out questions the tuned selector reaches AUC 7.29 and FDE 0.400 (uniform 4.89 and 0.243, Thompson sampling 4.97 and 0.267, default-weight adaptive 4.84 and 0.235).

**Wikipedia** (tuned on 6 questions, tested on 9 held-out questions, 164 probes). Tuned weights [0.25, 0.5, 0.25, 0]:

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **negative** | −0.26 [−0.42, −0.10] | −0.41 [−0.72, −0.11] | −0.42 [−0.76, −0.07] |
| 20 | **negative** | +0.18 [−0.08, +0.43] | −0.61 [−1.05, −0.19] | −0.92 [−1.38, −0.45] |
| 30 | inconclusive | +1.59 [+1.30, +1.88] | +0.29 [−0.23, +0.79] | −0.25 [−0.77, +0.30] |
| 40 | **supported** | +2.77 [+2.55, +2.99] | +1.37 [+0.85, +1.88] | +0.57 [+0.07, +1.10] |

Every tuned weight vector puts most of the weight on failure risk and little or none on information gain.

### Secondary analysis: the default weights on all questions

No tuning, so no questions are held out. The weights are the report's defaults, [0.45, 0.25, 0.15, 0.15].

| Budget | HotpotQA (500 questions) | Wikipedia |
|---:|---|---|
| 10 | **negative** (vs uniform −0.32 [−0.61, −0.03]) | inconclusive (vs uniform +0.02 [−0.23, +0.28]) |
| 20 | inconclusive (vs uniform −0.03 [−0.45, +0.41]) | inconclusive (vs uniform +0.03 [−0.36, +0.43]) |
| 30 | inconclusive (vs uniform +0.14 [−0.37, +0.70]) | inconclusive (vs uniform −0.01 [−0.49, +0.49]) |
| 40 | inconclusive (vs uniform +0.38 [−0.28, +1.09]) | inconclusive (vs uniform +0.05 [−0.50, +0.62]) |

With the default weights adaptive selection beats fixed and random selection at most budgets but never reliably beats uniform selection. The default weights are the wrong weights.

### Thompson sampling and ablations

- **Thompson sampling** (extra baseline, not in the original plan) and the default-weight selector cannot be told apart: on the 500 HotpotQA questions the difference is within ±0.3 AUC at every budget with intervals that include zero (mean AUC at budget 40: 5.50 against 5.61), and the same holds on Wikipedia (4.55 against 4.18). The tuned selector is better than Thompson sampling at budgets 20 to 40 in the confirmation (see above).
- **Ablations at budget 40** (the full default-weight selector compared with one component removed; negative means the variant was faster):
  - **Information gain** removed: HotpotQA −0.72 [−1.29, −0.19], confirmation −0.52, Wikipedia −0.60. Removing it helps everywhere.
  - **Failure risk** removed: HotpotQA +1.25 [+0.90, +1.61], confirmation +1.13, Wikipedia +0.87. Removing it hurts everywhere.
  - **Novelty** removed: HotpotQA −1.70 [−2.17, −1.21], Wikipedia −0.43; in the confirmation no clear difference (−0.13).
  - **Coverage** removed: HotpotQA −0.77 [−1.47, −0.08], confirmation −0.66; Wikipedia no clear difference.

Details: `results/<experiment>/experiments/` holds `h1_decision.json` (secondary analysis), `weight_tuning.json` (tune-then-hold-out analysis), `policy_summary.json` (all policies, ablations, Thompson sampling), `confirmation.json` (HotpotQA only, the pre-registered analysis) and the figures.

### Reliability Cards of one adaptive audit (budget 40, default weights, seed 0)

| Dimension | Wikipedia | HotpotQA |
|---|---|---|
| Query | 0.89 (0.63–1.00), 0/7, Medium | 0.88 (0.59–1.00), 0/6, Medium |
| Retrieval | 0.88 (0.59–1.00), 0/6, Medium | 0.60 (0.30–0.86), 3/8, **Low** |
| Noise | 0.91 (0.69–1.00), 0/9, Medium | 0.88 (0.59–1.00), 0/6, Medium |
| Conflict | 0.43 (0.19–0.68), 7/12, **Low** | 0.33 (0.14–0.56), 11/16, **Low** |
| Order | 0.88 (0.59–1.00), 0/6, Medium | 0.83 (0.48–0.99), 0/4, Insufficient evidence |
| Faithfulness | 0.97 (0.88–1.00), 0/28, High | 0.88 (0.74–0.97), 2/24, Medium |

Robustness, 95% credible interval, failures/valid tests, label. The Wikipedia audit confirmed 7 failures (all conflict), the HotpotQA audit 13 (11 conflict, 2 retrieval). After 40 tests the intervals are still wide.

## Judge accuracy

Notebook 07 measured the claim judge used here (the lexical judge) on 299 human-annotated RAGTruth responses: **precision 0.33, recall 1.00**. It flags almost everything. For that reason a failure that only this judge supports is never counted without manual confirmation. The HotpotQA review found two systematic artefacts of this judge: an answer that cites "According to Document 3, …" is split into a claim beginning with "3," and the number is then checked against the passage; and the HotpotQA text "22 November 17615 July 1816" (a missing dash) is read as the number 17615. Both produce "contradicted" labels on correct answers; 6 such false alarms were rejected.

## How to look at the results

1. **Reliability Card:** open `results/<experiment>/reports/reliability_card.html` in any browser. It contains a summary, the method, all tests, results per question, the H1 comparison with charts, every failure with its evidence, judge accuracy, limitations and the run history.
2. **Dashboard** (all tabs, plus re-running audits as free replays):
   ```bash
   pip install -e .            # or: pip install -r requirements.txt
   ragspector serve --data-dir results
   # open http://127.0.0.1:8000
   ```
3. **Notebooks:** `notebooks/01`–`07` are saved *with their outputs* from the Wikipedia run, and `notebooks/hotpotqa_run/` holds the executed HotpotQA copies (500 questions). You can read them without running anything.
4. **Raw evidence:** `results/<experiment>/cache/responses.jsonl` holds every model answer, `results/outcome_table_v1.jsonl` every probe verdict, `results/human_confirmed_failures.json` and `human_rejected_failures.json` the review decisions (HotpotQA: `results/REVIEW_LOG.md` gives the reasons), and `benchmark/` the questions with their expected answers.

## How to reproduce

[HOW_TO_RUN.md](HOW_TO_RUN.md) is the step-by-step guide. In short:

1. `pip install -r requirements-rag.txt`, then install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b` and `ollama pull qwen3:8b`. Set `OLLAMA_CONTEXT_LENGTH=8192`.
2. Copy `.env.example` to `.env` (its defaults are the recorded setup). Never put an API key in a notebook.
3. `python scripts/run_notebooks.py --config configs/hotpotqa.toml --data-root <folder outside OneDrive>` runs notebooks 01 → 06 unattended and resumably (about 10 hours on a 4 GB GPU; the Wikipedia run about 3). Notebook 07 is the judge validation.
4. To reproduce the exact numbers above **without the model or the search index**, replay the recorded outcome table from a copy of an exported run:
   ```python
   import os; os.environ["RAGSPECTOR_NO_DOTENV"] = "1"
   os.environ["RAGSPECTOR_DATA_DIR"] = "copy_of_results/hotpotqa"   # work on a copy: files are rewritten
   from ragspector.nbtools import open_pipeline
   pipe = open_pipeline("configs/hotpotqa.toml")   # or configs/wikipedia.toml with a copy of results/wikipedia
   pipe.compare_policies()     # secondary analysis -> experiments/h1_decision.json
   pipe.tune_and_compare()     # tune-then-hold-out analysis -> experiments/weight_tuning.json
   pipe.build_card()           # Reliability Card   -> reports/
   ```
   and `python scripts/confirm_analysis.py copy_of_results/hotpotqa` for the pre-registered confirmation.

## What changed during the work

All of this is also recorded in each card's *Run history* and in `results/<experiment>/run_notes.json`.

1. **Expected answers were reviewed (Wikipedia).** The automatic "key facts" written by `qwen3:8b` often just repeated the question, so correct answers were scored as wrong (only 4 of 17 counted as correct). The project team drafted corrected key facts from the source passages only, never from model answers, and a student approved them.
2. **The system under test was switched** from OpenRouter's `nemotron-3-ultra:free` (50 requests a day, about 17 days) to a local `llama3.2:3b` before any probe was run.
3. **Evaluator fixes after the first complete run.** Each time, everything was re-scored from the recorded answers, with no new model calls:
   - An answer like "in 2000, *not* 1977" was counted as following the false value 1977.
   - Certification was too lenient: failures that only the heuristic judge supported were certified without a reviewer. They now need manual confirmation.
   - A false value written as "A$8,750" was not recognised as adopted.
4. **A cost bug changed the H1 result on Wikipedia.** The 13 reworded-question probes had a default cost of 1.0 instead of the formula's about 1.16. With that bug, the default-weight analysis on Wikipedia showed H1 supported at budgets 20, 30 and 40. With correct costs it is inconclusive at every budget. The earlier result was an artefact of the bug, which shows how sensitive the selector is on a 15-question benchmark.
5. **The HotpotQA pilot was followed by a pre-registered confirmation.** The pilot's H1 result (supported at budgets 10, 30 and 40 on 24 held-out questions) rested on few questions and on analysis choices made after seeing data. The remaining 400 sampled questions were run with every choice fixed in advance; the result is above. The 500-question run replaced the pilot's files.

Earlier versions of the results are kept for comparison in `C:\ragspector-data\superseded_*` on the machine that ran the experiments.

## Limitations

- **Small Wikipedia benchmark:** 17 questions (15 usable), and only 9 held out for the tune-then-hold-out analysis. The intervals are wide and the result is sensitive to small changes (see point 4 above).
- **One system under test**, a 3-billion-parameter local model with one retriever. The results do not transfer to other models or pipelines without re-running the audit.
- **HotpotQA's knowledge base is built from the benchmark's own paragraphs**, so retrieval is easier than on an open corpus; the multi-hop questions are still hard for the model (239 of 500 correct).
- **Single reviewer:** the Wikipedia expected answers and the 50 judge-only failures of both benchmarks were reviewed by one person each. Probe approval used an automatic checklist, not human review, and no inter-reviewer agreement was measured.
- **The lexical claim judge is imprecise** (precision 0.33) and has the two artefacts described above. Certified failures do not rest on it alone, but claim-level faithfulness numbers should not be over-interpreted. The card's "Faithfulness" rating counts only contradicted claims and unsupported key facts.
- **Exact matching has gaps:** an answer that refuses but repeats the expected name ("there is no mention of X"), or that reverses a comparison while naming the right entity, passes the key-fact check. Two such cases were caught only by the judge and the review.
- **H1 is measured by replay:** policies replay one recorded outcome table, so the 30 seeds measure the randomness of test selection, not variation in the RAG system. The fixed-order baseline is deterministic and its score depends on which question happens to come first.
- **Budget 10 is below the exploration quota** (two valid tests per family), so adaptive selection cannot differ from uniform selection there by design.
- **Not done:** the planted-fault experiment, PPI-based certification, the cost-budget variant and the RARE-Set dataset named in the proposal.

## Files

| Path | Contents |
|---|---|
| `src/ragspector/` | the auditor: knowledge base, benchmark, probes, selection, audit engine, evaluation, experiments, Reliability Card, dashboard API |
| `notebooks/` | the pipeline, notebooks 00–07, with outputs (Wikipedia); `hotpotqa_run/` for HotpotQA |
| `configs/` | `wikipedia.toml`, `hotpotqa.toml` (500 questions), `mock.toml` |
| `results/<experiment>/` | exported runs: `reports/` (card), `experiments/` (H1, confirmation, figures), `results/` (baselines, outcome table, review decisions and log), `benchmark/`, `candidates/` (probe pool), `cache/` (every model answer), `run_manifest.json`, `run_notes.json` |
| `results/hotpotqa_first_run/` | compact record of the 100-question pilot (summaries, tuned weights, card text) |
| `CONFIRMATION_PROTOCOL.md` | the pre-registered protocol of the confirmation run, its deviations and its results |
| `scripts/` | `run_notebooks.py` (unattended runner), `export_results.py`, `confirm_analysis.py`, `build_notebooks.py` |
| `tests/` | 257 automated tests |
