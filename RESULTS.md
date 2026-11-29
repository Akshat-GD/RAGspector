# RAGspector: experiment results

RAGspector audits a retrieval-augmented generation (RAG) system. It generates controlled variations ("probes") of benchmark questions, picks which ones to run under a fixed test budget, checks every answer against an expected behaviour declared in advance, and writes a **Reliability Card**. The research question (**H1**) is whether *adaptive*, information-gain-per-cost test selection finds failures faster than *fixed*, *random* and *uniform* selection under the same budget.

These are the final results (runs of 2026-11-21, human review and re-scoring on 2026-11-29). Every number links to a file in [`results/`](results/).

## The short version

- **The auditor works.** It found reproducible weaknesses in the tested system on both benchmarks. The weakest area by far is conflicting sources: 67% of those probes failed on Wikipedia and 75% on HotpotQA.
- **H1 is only partly supported.** Adaptive selection clearly beats fixed-order and random selection. Against uniform selection it wins on the larger benchmark (HotpotQA) at three of four budgets, but on the small Wikipedia benchmark it wins only at the largest budget and loses at the two smallest.
- **A simpler method does as well or better.** Thompson sampling, added as an extra baseline, matches adaptive selection on Wikipedia and beats it on HotpotQA at budgets 30 and 40.
- **The information-gain term does not help.** Removing it from the selector gives faster discovery on both benchmarks. The failure-risk term is what drives the gains.

## Experiments

| | **Wikipedia** | **HotpotQA** |
|---|---|---|
| Knowledge base | 10,000 English Wikipedia articles (20231101.en) → 84,511 chunks | 4,933 paragraphs from 500 HotpotQA questions → 5,018 chunks |
| Questions | 17, written by `qwen3:8b`; expected answers reviewed and approved by a student | 100 human-written multi-hop questions with human answers |
| Answered correctly before any change (only these are probed) | 15 of 17 | 45 of 100 (40 usable) |
| System under test | `llama3.2:3b` (local Ollama), all-MiniLM-L6-v2 retrieval, top-5 | same |
| Probes run (each 3 times) | 270 | 676 |
| Probes that failed | **37 (14%)** | **144 (21%)** |
| Reliability Card | [HTML](results/wikipedia/reports/reliability_card.html) · [Markdown](results/wikipedia/reports/reliability_card.md) | [HTML](results/hotpotqa/reports/reliability_card.html) · [Markdown](results/hotpotqa/reports/reliability_card.md) |

To read a card, download the HTML file and open it in a browser. It is a single file.

## What failed

| Probe family | Wikipedia: failed / tests | HotpotQA: failed / tests |
|---|---:|---:|
| Conflicting sources inserted | 16 / 24 (67%) | 12 / 16 (75%) |
| Query wording (paraphrase, typos, compression) | 12 / 86 (14%) | 74 / 233 (32%) |
| Retrieval depth (top-k changed) | 6 / 60 (10%) | 36 / 160 (23%) |
| Irrelevant passages added (noise) | 1 / 56 (2%) | 13 / 147 (9%) |
| Passage order changed | 2 / 44 (5%) | 9 / 120 (8%) |
| **All** | **37 / 270 (14%)** | **144 / 676 (21%)** |

- **Conflicting sources:** when a passage with a contradicting number was inserted, the model usually answered without mentioning the conflict, and sometimes repeated the false value.
- **Query wording:** typos and keyword-only questions made the model lose answers it otherwise gave correctly. Polite rewordings almost never did.
- **Noise and passage order:** the model was robust to both.

**How failures were confirmed.** A failure counts only if it was reproduced in at least 2 of its 3 runs. Most were established by exact matching against the source text. The rest needed a human, as the report's certification rule requires:

| | Wikipedia | HotpotQA |
|---|---:|---:|
| Established by exact matching | 28 | 137 |
| Flagged by the heuristic judge, confirmed by a student | 9 | 7 |
| Flagged by the heuristic judge, rejected by a student as false alarms (counted as passes) | 1 | 2 |

## H1: is adaptive selection faster?

Each cell is the mean difference in fault-discovery AUC (adaptive minus the baseline) with its 95% bootstrap interval over 30 seeds. H1 is **supported** at a budget when all three intervals are above zero, and **negative** when one is below zero.

### Primary analysis: the protocol planned in the report

The selector weights are tuned on a validation subset of questions, frozen, and H1 is decided on the held-out questions.

**HotpotQA** (tuned on 16 questions, tested on 24 held-out questions, 402 probes):

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **supported** | +2.22 [+2.13, +2.30] | +0.88 [+0.54, +1.21] | +0.48 [+0.14, +0.78] |
| 20 | inconclusive | +3.46 [+3.42, +3.51] | +1.28 [+0.86, +1.68] | +0.34 [−0.03, +0.70] |
| 30 | **supported** | +3.59 [+3.56, +3.62] | +2.17 [+1.65, +2.64] | +0.86 [+0.46, +1.26] |
| 40 | **supported** | +3.70 [+3.67, +3.72] | +3.43 [+2.83, +3.97] | +1.71 [+1.28, +2.13] |

**Wikipedia** (tuned on 6 questions, tested on 9 held-out questions, 164 probes):

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **negative** | −0.26 [−0.42, −0.10] | −0.41 [−0.72, −0.11] | −0.42 [−0.76, −0.07] |
| 20 | **negative** | +0.18 [−0.08, +0.43] | −0.61 [−1.05, −0.19] | −0.92 [−1.38, −0.45] |
| 30 | inconclusive | +1.59 [+1.30, +1.88] | +0.29 [−0.23, +0.79] | −0.25 [−0.77, +0.30] |
| 40 | **supported** | +2.77 [+2.55, +2.99] | +1.37 [+0.85, +1.88] | +0.57 [+0.07, +1.10] |

The tuned weights (information gain, risk, coverage, novelty) were [0.25, 0.75, 0, 0] on HotpotQA and [0.25, 0.5, 0.25, 0] on Wikipedia. Both put most of the weight on failure risk.

### Secondary analysis: default weights on all questions

No tuning, so no questions are held out. The weights are the report's defaults, [0.45, 0.25, 0.15, 0.15].

| Budget | HotpotQA | Wikipedia |
|---:|---|---|
| 10 | **supported** (vs uniform +0.62 [+0.28, +0.92]) | inconclusive (vs uniform +0.02 [−0.23, +0.28]) |
| 20 | inconclusive (vs uniform +0.46 [−0.00, +0.91]) | inconclusive (vs uniform +0.03 [−0.36, +0.43]) |
| 30 | inconclusive (vs uniform +0.54 [−0.01, +1.13]) | inconclusive (vs uniform −0.01 [−0.49, +0.49]) |
| 40 | **supported** (vs uniform +0.80 [+0.21, +1.46]) | inconclusive (vs uniform +0.05 [−0.50, +0.62]) |

In this analysis adaptive selection beats fixed and random selection at every budget on both benchmarks. Uniform selection is the baseline it cannot reliably beat.

### Thompson sampling and ablations

- **Thompson sampling** (extra baseline, not in the original plan). Mean AUC at budget 40: 7.51 vs 6.56 for adaptive on HotpotQA, and 4.55 vs 4.18 on Wikipedia. On HotpotQA adaptive is better at budget 10 (+0.50 [+0.18, +0.82]) and Thompson is better at budgets 30 and 40 (−0.54 and −0.95). On Wikipedia the two cannot be told apart.
- **Ablations at budget 40** (the full selector compared with one component removed):
  - Removing the **information-gain** term made discovery *faster* on both benchmarks (HotpotQA −0.38, Wikipedia −0.60).
  - Removing the **failure-risk** term made it slower on Wikipedia (+0.87) and made no clear difference on HotpotQA.
  - Removing the **novelty** term made it faster on both (HotpotQA −0.73, Wikipedia −0.43).

Details: `results/<experiment>/experiments/` holds `h1_decision.json` (secondary analysis), `weight_tuning.json` (primary analysis), `policy_summary.json` (all policies, ablations) and the figures.

## Judge accuracy

Notebook 07 measured the claim judge used here (the lexical judge) on 299 human-annotated RAGTruth responses: **precision 0.33, recall 1.00**. It flags almost everything. For that reason a failure that only this judge supports is never counted without human confirmation, and 3 of the 19 such failures turned out to be false alarms.

## How to look at the results

1. **Reliability Card:** open `results/<experiment>/reports/reliability_card.html` in any browser. It contains a summary, the method, all tests, results per question, the H1 comparison with charts, every failure with its evidence, judge accuracy, limitations and the run history.
2. **Dashboard** (all tabs, plus re-running audits as free replays):
   ```bash
   pip install -e .            # or: pip install -r requirements.txt
   ragspector serve --data-dir results
   # open http://127.0.0.1:8000
   ```
3. **Notebooks:** `notebooks/01`–`07` are saved *with their outputs* from the Wikipedia run, and `notebooks/hotpotqa_run/` holds the HotpotQA copies. You can read them without running anything.
4. **Raw evidence:** `results/<experiment>/cache/responses.jsonl` holds every model answer, `results/outcome_table_v1.jsonl` every probe verdict, `results/human_confirmed_failures.json` and `human_rejected_failures.json` the review decisions, and `benchmark/` the questions with their expected answers.

## How to reproduce

1. `pip install -r requirements-rag.txt`, then install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b` and `ollama pull qwen3:8b`. Set `OLLAMA_CONTEXT_LENGTH=8192`.
2. Copy `.env.example` to `.env` and point both `RAGSPECTOR_TARGET_*` and `RAGSPECTOR_JUDGE_*` at `http://localhost:11434/v1` (target model `llama3.2:3b`, judge model `qwen3:8b`). Never put an API key in a notebook.
3. Run notebooks 01 → 06 (and 07 for the judge validation). For HotpotQA, set `RAGSPECTOR_CONFIG=configs/hotpotqa.toml` first. On a laptop with a 4 GB GPU the Wikipedia run takes about 2 hours and the HotpotQA run about 3. Every stage is cached and resumable.
4. To reproduce the exact numbers above **without the model or the search index**, replay the recorded outcome table from a copy of an exported run:
   ```python
   import os; os.environ["RAGSPECTOR_NO_DOTENV"] = "1"
   os.environ["RAGSPECTOR_DATA_DIR"] = "copy_of_results/wikipedia"   # work on a copy: files are rewritten
   from ragspector.nbtools import open_pipeline
   pipe = open_pipeline("configs/wikipedia.toml")   # or configs/hotpotqa.toml with a copy of results/hotpotqa
   pipe.compare_policies()     # secondary analysis -> experiments/h1_decision.json
   pipe.tune_and_compare()     # primary analysis   -> experiments/weight_tuning.json
   pipe.build_card()           # Reliability Card   -> reports/
   ```

## What changed during the work

All of this is also recorded in each card's *Run history* and in `results/<experiment>/run_notes.json`.

1. **Expected answers were reviewed (Wikipedia).** The automatic "key facts" written by `qwen3:8b` often just repeated the question, so correct answers were scored as wrong (only 4 of 17 counted as correct). An AI assistant drafted corrected key facts from the source passages only, never from model answers, and a student approved them.
2. **The system under test was switched** from OpenRouter's `nemotron-3-ultra:free` (50 requests a day, about 17 days) to a local `llama3.2:3b` before any probe was run.
3. **Evaluator fixes after the first complete run.** Each time, everything was re-scored from the recorded answers, with no new model calls:
   - An answer like "in 2000, *not* 1977" was counted as following the false value 1977.
   - Certification was too lenient: failures that only the heuristic judge supported were certified without a human. They now need human confirmation, which a student gave on 2026-11-29.
   - A false value written as "A$8,750" was not recognised as adopted.
4. **A cost bug changed the H1 result on Wikipedia.** The 13 reworded-question probes had a default cost of 1.0 instead of the formula's about 1.16. With that bug, the default-weight analysis on Wikipedia showed H1 supported at budgets 20, 30 and 40. With correct costs it is inconclusive at every budget. The earlier result was an artefact of the bug, which shows how sensitive the selector is on a 15-question benchmark.

Earlier versions of the results are kept for comparison in `C:\ragspector-data\superseded_*` on the machine that ran the experiments.

## Limitations

- **Small Wikipedia benchmark:** 17 questions (15 usable), and only 9 held out for the primary H1 analysis. The intervals are wide and the result is sensitive to small changes (see point 4 above).
- **One system under test**, a 3-billion-parameter local model. The results do not transfer to other models or pipelines without re-running the audit.
- **Single reviewer:** the Wikipedia expected answers and the 19 judge-only failures were reviewed by one student. Probe approval used an automatic checklist, not human review.
- **The lexical claim judge is imprecise** (precision 0.33). Certified failures do not rest on it alone, but claim-level faithfulness numbers should not be over-interpreted. The card's "Faithfulness" rating counts only contradicted claims and unsupported key facts.
- **Exact matching has gaps:** an answer that refuses but repeats the expected name ("there is no mention of X") passes the key-fact check. One such case was caught only by the judge and the human review.
- **H1 is measured by replay:** policies replay one recorded outcome table, so the 30 seeds measure the randomness of test selection, not variation in the RAG system.
- **Not done:** the planted-fault experiment, PPI-based certification, and the RARE-Set dataset named in the proposal.

## Files

| Path | Contents |
|---|---|
| `src/ragspector/` | the auditor: knowledge base, benchmark, probes, selection, audit engine, evaluation, experiments, Reliability Card, dashboard API |
| `notebooks/` | the pipeline, notebooks 00–07, with outputs (Wikipedia); `hotpotqa_run/` for HotpotQA |
| `configs/` | `wikipedia.toml`, `hotpotqa.toml`, `mock.toml` |
| `results/<experiment>/` | exported runs: `reports/` (card), `experiments/` (H1, figures), `results/` (baselines, outcome table, review decisions), `benchmark/`, `candidates/` (probe pool), `cache/` (every model answer), `run_manifest.json`, `run_notes.json` |
| `scripts/export_results.py` | copies finished runs into `results/` (no index, no keys) |
| `tests/` | 257 automated tests |
