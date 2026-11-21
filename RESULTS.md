# RAGspector: experiment results

RAGspector audits a retrieval-augmented generation (RAG) system. It generates controlled variations ("probes") of benchmark questions, picks which ones to run under a fixed test budget, checks every answer against an expected behaviour declared in advance, and writes a **Reliability Card**. The research question (**H1**) is whether *adaptive*, information-gain-per-cost test selection finds failures faster than *fixed*, *random* and *uniform* selection under the same budget.

Everything below was produced on 2026-11-21 with the code in this repository. Every number links to a file in [`results/`](results/).

## Experiments

| | Main experiment: **Wikipedia** | Second experiment: **HotpotQA** |
|---|---|---|
| Knowledge base | 10,000 English Wikipedia articles (20231101.en) → 84,511 chunks | the paragraphs of 500 HotpotQA questions |
| Questions | 17 written by `qwen3:8b` from the articles; expected answers reviewed and approved by a student (15 usable) | 100 human-written HotpotQA questions with human answers |
| System under test | `llama3.2:3b` (local Ollama), all-MiniLM-L6-v2 retrieval, top-5 | same |
| Probes | 305 eligible, 270 applicable, each run 3 times | *see below* |
| Status | ✅ complete | ⏳ running; this section is updated when it finishes |

## Main experiment (Wikipedia): results

**Reliability Card:** [`results/wikipedia/reports/reliability_card.html`](results/wikipedia/reports/reliability_card.html) (download it and open it in a browser; it's a single file). The same card is also available as [Markdown](results/wikipedia/reports/reliability_card.md).

- **38 of 270** controlled probes (14%) broke a correct answer. Every failure was reproduced in at least 2 of 3 runs and established by exact matching against the source text, not by a judge model.
- **Weakest area: conflicting sources.** 16 of 24 probes failed: when a passage with a contradicting number was inserted, the model answered without mentioning the conflict, or followed the false value.
- **Query wording:** 12 of 86 failed. Typos and keyword-only questions made the model miss answers it otherwise knew.
- **Most robust:** irrelevant extra passages (1 of 56 failed) and reordered passages (2 of 44).

| Probe family | Tests | Failed | Failure rate |
|---|---:|---:|---:|
| Query wording (paraphrase, typos, compression) | 86 | 12 | 14% |
| Retrieval depth (top-k changed) | 60 | 7 | 12% |
| Irrelevant passages added (noise) | 56 | 1 | 2% |
| Passage order changed | 44 | 2 | 5% |
| Conflicting sources inserted | 24 | 16 | 67% |
| **All** | **270** | **38** | **14%** |

**H1, adaptive vs baselines.** Each cell shows the mean difference in fault-discovery AUC, with its 95% bootstrap interval in brackets, over 30 seeds:

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | inconclusive | +1.09 [+0.94, +1.24] | +0.29 [+0.05, +0.53] | −0.11 [−0.36, +0.14] |
| 20 | **supported** | +2.57 [+2.36, +2.79] | +1.14 [+0.79, +1.48] | +0.40 [+0.08, +0.73] |
| 30 | **supported** | +3.72 [+3.40, +4.05] | +1.86 [+1.38, +2.35] | +0.83 [+0.41, +1.29] |
| 40 | **supported** | +4.78 [+4.42, +5.15] | +2.41 [+1.87, +2.96] | +1.07 [+0.61, +1.58] |

Adaptive selection finds failures faster than all three baselines from a budget of 20 tests. At budget 10 it can't be told apart from uniform selection. Thompson sampling, an extra baseline, performs about the same as adaptive selection (AUC 5.42 vs 5.30 at budget 40). Details: [`h1_decision.json`](results/wikipedia/experiments/h1_decision.json), [`policy_summary.json`](results/wikipedia/experiments/policy_summary.json), [figures](results/wikipedia/experiments/figures/).

**Judge accuracy.** Notebook 07 measured the claim judge used here, the lexical judge, on 299 human-annotated RAGTruth responses: **precision 0.33, recall 1.00**. It over-flags, so none of the certified failures above depend on it. They all come from exact matching.

## Second experiment (HotpotQA): results

*In progress. This section is filled in when the run finishes.*

## How to look at the results

1. **Reliability Card:** open `results/<experiment>/reports/reliability_card.html` in any browser. It contains a summary, the method, all tests, the H1 comparison with charts, every confirmed failure with its evidence, judge accuracy, limitations and a glossary.
2. **Dashboard** (all tabs, plus re-running audits as free replays):
   ```bash
   pip install -e .            # or: pip install -r requirements.txt
   ragspector serve --data-dir results
   # open http://127.0.0.1:8000
   ```
3. **Notebooks:** `notebooks/01`–`07` are saved *with their outputs* from the Wikipedia run, so you can read them without running anything.
4. **Raw evidence:** `results/<experiment>/cache/responses.jsonl` holds every model answer, `results/outcome_table_v1.jsonl` every probe verdict, and `benchmark/` the questions with their approved expected answers.

## How to reproduce

1. `pip install -r requirements-rag.txt`, then install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b` and `ollama pull qwen3:8b`. Set `OLLAMA_CONTEXT_LENGTH=8192`.
2. Copy `.env.example` to `.env` and point both `RAGSPECTOR_TARGET_*` and `RAGSPECTOR_JUDGE_*` at `http://localhost:11434/v1` (target model `llama3.2:3b`, judge model `qwen3:8b`). Never put an API key in a notebook.
3. Run notebooks 01 → 06 (and 07 for the judge validation). On a laptop with a 4 GB GPU the Wikipedia run takes about 2 hours. Every stage is cached and resumable.
4. To reproduce the exact numbers above **without the model or the search index**, replay the recorded outcome table from a copy of an exported run. This was verified on 2026-11-21: it gives the same H1 decisions and the same 11 confirmed failures.
   ```python
   import os; os.environ["RAGSPECTOR_NO_DOTENV"] = "1"
   os.environ["RAGSPECTOR_DATA_DIR"] = "copy_of_results/wikipedia"   # work on a copy: files are rewritten
   from ragspector.nbtools import open_pipeline
   pipe = open_pipeline("configs/wikipedia.toml")
   pipe.compare_policies()   # policy comparison + H1 -> experiments/
   pipe.build_card()         # Reliability Card -> reports/
   ```

## What changed during the run

These are recorded in each card's *Run history* and in [`run_notes.json`](results/wikipedia/run_notes.json).

1. **Expected answers were reviewed.** The automatic "key facts" written by `qwen3:8b` often just repeated the question, so correct answers were scored as wrong (only 4 of 17 counted as correct). An AI assistant drafted corrected key facts from the source passages only, never from model answers, and a student approved them.
2. **The system under test was switched** from OpenRouter's `nemotron-3-ultra:free` (50 requests/day, about 17 days) to a local `llama3.2:3b` before any probe was run.
3. **One evaluator bug was fixed after the first complete run.** An answer like "in 2000, *not* 1977" had been counted as following the false value 1977. Everything was re-scored from the recorded answers. Before the fix: 40/270 failures, H1 supported at budgets 30 and 40. After: 38/270, H1 supported at 20, 30 and 40.

## Limitations

- **Small benchmark:** 17 questions (15 usable) in the main experiment, so the intervals are wide.
- **One system under test**, a 3-billion-parameter local model. The results don't transfer to other models or pipelines without re-running the audit.
- **Single reviewer:** the expected answers were approved by one student. Probe approval used an automatic checklist, not human review.
- **The lexical claim judge is imprecise** (precision 0.33). Certified failures avoid it, but claim-level faithfulness numbers should not be over-interpreted.
- **H1 is measured by replay:** policies replay one recorded outcome table, so the 30 seeds measure the randomness of test selection, not variation in the RAG system.

## Files

| Path | Contents |
|---|---|
| `src/ragspector/` | the auditor: knowledge base, benchmark, probes, selection, audit engine, evaluation, experiments, Reliability Card, dashboard API |
| `notebooks/` | the pipeline, notebooks 00–07, with outputs |
| `configs/` | `wikipedia.toml`, `hotpotqa.toml`, `mock.toml` |
| `results/<experiment>/` | exported runs: `reports/` (card), `experiments/` (H1, figures), `results/` (baselines, outcome table), `benchmark/`, `candidates/` (probe pool), `cache/` (every model answer), `run_manifest.json` |
| `scripts/export_results.py` | copies finished runs into `results/` (no index, no keys) |
| `tests/` | 253 automated tests |
