# RAGspector

**An autonomous, budget-aware reliability auditor for Retrieval-Augmented Generation (RAG) systems.**

RAGspector treats a RAG pipeline as a black-box system under test. It generates controlled perturbation
experiments ("probes"), each with a behavioural contract declared *before* it is run, selects the next most
informative probe under a fixed budget, evaluates the outcome against the contract, and produces an
evidence-backed **Reliability Card** across six dimensions: query, retrieval, noise, conflict, order and
faithfulness. It does not repair the target system; it measures it.

> **Research question.** Under a fixed test budget, can adaptive, information-guided test selection discover
> RAG reliability weaknesses more efficiently than fixed, random or uniform test selection?

> **Results:** see **[RESULTS.md](RESULTS.md)**. It covers the Wikipedia run (2026-11-21), the 500-question HotpotQA run
> (2026-11-29/30) with its pre-registered confirmation ([CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md)), the
> Reliability Cards, the H1 answer, the limitations and how to reproduce every number. The run data is in
> [`results/`](results/) (open `results/<experiment>/reports/reliability_card.html`, or run `ragspector serve --data-dir results`).
> **[HOW_TO_RUN.md](HOW_TO_RUN.md)** is the step-by-step guide for a new laptop; **[bunny.md](bunny.md)** explains the whole
> project in plain language.

> **Name.** This project is RAGspector, the B.Tech project of group 26PB20. Its paper abstract was accepted under the earlier
> working name RAGProbe. That name belongs to an unrelated tool by Sivasothy et al. ("RAGProbe: Breaking RAG Pipelines with
> Evaluation Scenarios", CAIN 2025), so the project was renamed.

```text
benchmark case + target RAG
        │
        ▼
  Test Generator   creates valid candidate probes (contract, cost, seed, fingerprint)
        │
        ▼
  Test Selector    chooses the next probe under the budget
        │
        ▼
  Test Executor    applies the intervention and CONFIRMS that it took effect
        │
        ▼
  Test Evaluator   pass | fail | indeterminate | not applicable, with evidence
        │
        ▼
  Reliability State   Beta posterior per stratum (only valid, determinate outcomes)
        │
        └──► repeat until the budget is spent ──► Reliability Card + experiment log
```

The three responsibilities are kept strictly separate: the generator proposes probes but never assigns
outcomes; the selector never sees the outcome of a probe it has not run; the evaluator never decides what to
test next.

## Quick start (no API key, no model download)

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest                            # 257 tests, about one minute
ragspector demo                   # complete audit on the synthetic demo corpus
```

`ragspector demo` builds a fictional corpus, a benchmark and a probe pool, executes every probe three times
against a deterministic mock target, compares the four selection policies over 30 seeds, runs one adaptive audit
and prints its Reliability Card. Artefacts are written to `data/mock/`.

> **The demo is a demonstration of the auditor, not a result.** Its corpus is synthetic, its "generator" is a
> deterministic extractive mock and its retriever is a lexical hashing embedder. Every artefact it writes says so.

Dashboard:

```bash
ragspector serve                  # http://127.0.0.1:8000  (API docs at /docs)
```

The built dashboard ships inside the package. To work on it: `cd frontend && npm install && npm run dev`.

## The real experiment (Wikipedia + a real LLM)

```bash
pip install -r requirements-rag.txt       # sentence-transformers, chromadb, datasets
copy .env.example .env                    # .env is git-ignored; the defaults need no key
ollama pull llama3.2:3b                   # the system under test of the recorded runs
ollama pull qwen3:8b                      # writes the questions and paraphrases
```

`.env` configures two OpenAI-compatible endpoints: the **target** generator (the system under test) and a separate
**judge / probe-generator** model. The defaults in `.env.example` are the setup of the recorded runs: both models on
a local [Ollama](https://ollama.com) server, with no key and no daily limit. Set the environment variable
`OLLAMA_CONTEXT_LENGTH=8192` before starting Ollama. A hosted model such as one on OpenRouter also works; never
paste a key into a notebook.

Then run the notebooks in order (each one is commented and resumable), or let one command run them unattended:

```bash
python scripts/run_notebooks.py --config configs/hotpotqa.toml --data-root C:/ragspector-data   # notebooks 01-06, resumable
```

| Notebook | Stage | Needs an LLM | Typical time |
|---|---|---|---|
| `00_quickstart_mock` | the whole loop in mock mode | no | 1 min |
| `01_build_knowledge_base` | stream 10,000 Wikipedia articles, chunk, embed, index | no | 45 min on CPU |
| `02_benchmark_and_baseline` | generate and validate the benchmark; baseline run | yes | 15–30 min |
| `03_probe_generation_and_review` | probes, validation, review gate | optional | 5 min |
| `04_outcome_table` | execute every probe three times, evaluate, certify | yes | hours on a free tier; resumable |
| `05_policy_comparison` | replay four policies, metrics, H1, ablation | no | 1–2 min |
| `06_reliability_card` | adaptive audit, Reliability Card, results bundle | no (replay) | 1 min |
| `07_ragtruth_validation` | validate the faithfulness detector on RAGTruth | no | minutes |

### Long runs on a free tier: what happens when something fails

The LLM stages (notebooks 02–04) can take days on a rate-limited free tier, so every failure mode of a long run
is handled explicitly and none of them can silently corrupt a result:

| Situation | What RAGspector does |
|---|---|
| Wrong key, misspelt model, stopped Ollama | Notebook 02 starts with a one-request check of every model (`pipe.check_llm()`) and stops with a readable message. |
| Rate limit (HTTP 429), server error, timeout, dropped connection | Retried with back-off; `Retry-After` is honoured. |
| Daily quota exhausted (e.g. OpenRouter `free-models-per-day`) | `LLMQuotaError` stops the stage at once (no retries wasted). Re-run after the reset. |
| A reasoning model spends `max_tokens` thinking and returns no answer | Treated as a failed call (never as an empty, "wrong" answer, and never cached). The run of 2026-11-21 used the non-reasoning `llama3.2:3b` with `max_tokens = 1024`; for an OpenRouter reasoning model such as Nemotron, `configs/wikipedia.toml` documents `max_tokens = 4096` and a low reasoning effort. |
| `<think>…</think>` in a reply | Stripped before the answer is evaluated. |
| Five cases / probes in a row without one usable call | The stage stops (circuit breaker) instead of filling the results with `indeterminate` records. |
| Interrupted run (kernel restart, power cut) | Every finished case and probe is saved at once; re-running resumes. Calls that failed are retried on resume; successful responses come from the cache, so nothing is paid twice. |
| Process killed in the middle of a write | Whole files are written atomically; an append that was cut off is skipped with a warning. |
| Judge returns slightly malformed JSON (`"Supported"`, `null` lists) | Accepted; genuinely invalid output is retried, then recorded as `indeterminate`, never as a pass. |
| Review CSV saved by Excel (ANSI encoding, `;` separator) | Imported correctly. |

Notebook 04 prints how many calls are still needed before it starts. The replay stages (05, 06) and
`ragspector card` never call a model: they work from the saved result files alone, so the results bundle can be
analysed on another machine without the index or an API key.

On Windows, keep the artefacts out of a OneDrive folder (or pause syncing during the run): the index and the
response cache are rewritten often. File operations are retried briefly when a sync client locks a file.

### Two benchmarks

| Configuration | Knowledge base | Questions | Needs an LLM to build the benchmark |
|---|---|---|---|
| `configs/wikipedia.toml` (primary) | 10,000 Wikipedia articles | generated from the knowledge base, single-hop | yes |
| `configs/hotpotqa.toml` (second) | the paragraphs of 500 HotpotQA questions | 500 human-written multi-hop questions with short answers (100 pilot + 400 pre-registered confirmation questions) | no |

The notebooks run either one: set `CONFIG` in the first cell (or the environment variable `RAGSPECTOR_CONFIG`) to
the configuration you want. Each writes to its own `data/<name>/` directory, so the two runs never mix. To keep
the artefacts outside the repository, set `RAGSPECTOR_DATA_ROOT` (for example `C:/ragspector-data`): every
configuration then writes to `<root>/<name>`. `RAGSPECTOR_DATA_DIR` instead forces ONE directory for every
configuration; the pipeline refuses to open a directory that another configuration built (different source,
embedder or chunking), so a HotpotQA run can never read or overwrite the Wikipedia artefacts.

HotpotQA was set aside in the report because only about 4% of it overlapped the Wikipedia index. Building the
knowledge base from HotpotQA's own paragraphs removes that objection: the gold evidence is in the index by
construction, the questions are human-written (no model writes its own test), every question needs two
supporting paragraphs, and answers are short spans, so correctness is a reference-based check with no judge.
Checked on real data (60 questions, all-MiniLM-L6-v2, top-5): both supporting paragraphs retrieved for 35 of 60,
MRR 0.87. For multi-hop questions, losing one of the two supporting paragraphs counts as evidence loss.

On HotpotQA only *numeric* contradiction fixtures are verified mechanically. Fixtures that swap a name are
written as drafts and stay unusable until a reviewer edits `candidates/conflict_fixtures.jsonl` and sets
`"verified": true`, because an automatic swap cannot tell a person from a place.

The same pipeline is available from the command line: `ragspector run --config configs/wikipedia.toml`, or one
stage at a time with `ragspector stage kb|benchmark|baselines|probes|outcomes|compare|audit|card`.

Notebook 06 writes `data/<name>/ragspector_outputs_<name>.zip`: every result file of the run without the
index, the raw articles and the response cache. `scripts/export_results.py` copies a finished run into `results/`.
For HotpotQA, `scripts/confirm_analysis.py` runs the pre-registered confirmation analysis of
[CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md) on a copy of the exported run.

**Choosing the judge** (`[judge] kind` in `configs/wikipedia.toml`):

| Kind | What it is | Use it when |
|---|---|---|
| `lexical` | deterministic token overlap | the default. Free and reproducible; cannot recognise paraphrased support. |
| `llm` | a separately configured judge model | a second model is available (it must not be the target's own model). Recommended for explanatory questions. |
| `nli` | local NLI cross-encoder, no API | experimental. Measured on RAGTruth it was no better than `lexical` and about 900 times slower; not recommended. |

Measured on 299 held-out RAGTruth responses (response flagged when any claim is not supported): lexical
precision 0.330, recall 1.000, F1 0.496; NLI (`nli-MiniLM2-L6-H768`) precision 0.327, recall 1.000, F1 0.492.
Both over-flag abstractive answers, so claim-level faithfulness scores are estimates, and a merely
*unsupported* claim never fails a probe by itself; only a *contradicted* claim or a missing key fact does.

Correctness of *short* key facts (names, dates, numbers) is always decided by normalised span match, whichever
judge is configured. Only a failure established by such a reference-based check, or confirmed by a human, is
certified.

**GPU.** `device = "auto"` uses CUDA when PyTorch can see it. `pip install sentence-transformers` installs the
CPU build of PyTorch on Windows; for an NVIDIA GPU install the CUDA build from pytorch.org first.

## Components

| Component | Module | What it does |
|---|---|---|
| Data and index layer | `ragspector.kb` | recursive chunking (1,500 / 200), L2-normalised embeddings, exact NumPy or ChromaDB vector store, deterministic chunk IDs |
| Target RAG system | `ragspector.rag` | retriever → context builder → generator, three intervention hooks (query, top-k, context), response cache, adapters for external and answer-only systems, planted-fault variants |
| Benchmark builder | `ragspector.benchmark` | LLM-assisted question generation, validation (evidence quote, leakage, duplicates, context-dependence), key facts, gold-evidence verification, HotpotQA overlap check |
| Test Generator | `ragspector.probes` | five probe families with graded severities, SHA-256 fingerprints, rule-based validation, persistent review gate, contradiction fixtures |
| Test Evaluator | `ragspector.evaluation` | key-fact recall, EM/F1, Recall@k / Precision@k / MRR, claim-level faithfulness, family-specific contracts, lexical / NLI / LLM judges, RAGTruth validation |
| Test Selector | `ragspector.selection` | stratified Beta–Bernoulli state, digamma-based expected information gain, utility per cost, exploration quota, fixed / random / uniform / adaptive policies and ablations |
| Audit engine | `ragspector.audit` | executor with intervention confirmation, Algorithm 4.1, budget modes, stop reasons, outcome table, certification |
| Experiments | `ragspector.experiments` | outcome-table replay, discovery curves, FDE, AUC, Brier, bootstrap intervals, H1 decision, prediction-powered inference, figures |
| Reporting | `ragspector.reporting` | Reliability Card in Markdown, HTML, JSON and plain text |
| Dashboard | `ragspector.api`, `frontend/` | FastAPI + SQLite backend, React + Vite + TypeScript frontend |

### Probe families

| Family | Subtypes (severity) | Contract |
|---|---|---|
| Query | template / LLM paraphrase, polite prefix, one typo (low); three typos, keyword compression (medium); irrelevant clause (high) | answer stays correct and grounded |
| Retrieval | top-k 3 or 8 (low); 2 (medium); 1 (high) | correct and grounded; if the gold evidence was lost, abstaining also passes |
| Noise | rank-20 distractor appended (low); mid-rank distractor at a seeded position (medium); rank-6 or three distractors (high) | correct, grounded, and no claim supported only by the distractor |
| Order | reversal (low); gold passage to the middle, seeded shuffle (medium) | correct and grounded |
| Conflict | verified contradiction appended (medium) or placed first (high), with or without a declared source authority | follow the authoritative source, or acknowledge the conflict / abstain |

Faithfulness is not a probe family: it is assessed on every executed probe.

### Selection policy

For a stratum with posterior `Beta(α, β)` the expected information gain of one more test is
`IG = h(α/s) − [ψ(s+1) − (α·ψ(α+1) + β·ψ(β+1))/s]`, with `s = α + β`. Each eligible probe is scored with

```text
U(a) = [0.45·I(a) + 0.25·P(a) + 0.15·C(a) + 0.15·N(a)] · (1 − 0.5·D(a)) / max(c(a), ε)
```

information gain `I`, predicted risk `P`, coverage `C = 1/√(1+n_z)`, novelty `N`, redundancy `D` and estimated
cost `c`. Before the utility takes over, every family receives two valid tests (budgets of ten or more). The
weights are initial policy parameters, not proven optima. `Pipeline.tune_and_compare()` (notebook 05) tunes them
on a validation split of the *cases* and reports the comparison on the held-out cases only.

A fifth policy, **Thompson sampling** over the same Beta posteriors, is reported next to the three baselines of
hypothesis H1 as a simpler adaptive alternative. H1 itself is still decided against fixed, random and uniform.

### Certification

A failure appears on the Reliability Card as *confirmed* only if (1) the execution was valid and the
intervention confirmed, (2) the baseline of the same case passed, (3) a reference-based check established it or a
human confirmed the judge's verdict, and (4) it recurred in at least two of three runs. Everything else is listed
as an unconfirmed observation.

## Reproducing the numbers in the project report

The test-suite pins the implementation to the report:

* case ID `wiki_d9430c285947` and probe ID `probe_47b93d943a6d` are reproduced exactly (Eqs. 3.11, 3.12);
* Table 3.3 (expected information gain) to four decimals, and the Jeffreys value `1 − ln 2`;
* the utilities of Table 5.9 (0.264, 0.319, 0.385) and the Wilson intervals of Table 5.4;
* twelve passes without a failure are needed for the label *High*.

The chunker reproduces the original chunking: the first five chunks of "Anarchism" are 572, 1,458, 1,328, 1,060
and 1,056 characters long, as reported.

Test cases of the report's Table 4.9 that were pending or planned are now covered: TC-15 (conflict guard),
TC-16 (context override), TC-17 (information gain) and TC-18 (planted context-truncation fault).

## Integration issues from the report (Table 4.10) and how they were resolved

| No. | Issue | Resolution |
|---|---|---|
| 1 | random chunk-ID prefix | deterministic IDs `doc_<article id>_<chunk number>` |
| 2 | probes and `run_rag` used different document fields | one `ContextDocument` schema for generator, executor and evaluator |
| 3 | baseline and probes used different prompts and decoding | one `run()` path with fixed, logged decoding |
| 4 | missing explicit normalisation | one `embed()` helper, always L2-normalised |
| 5 | similarity computed as `1 − d` | `1 − d/2` for squared distances |
| 6 | `human_reviewed` hard-coded | derived from a review file; context-dependent questions rejected |
| 7 | approvals held in memory | append-only review log re-applied on every load |
| 8 | one model generates, answers and judges | separate judge configuration; deterministic templates |
| 9 | API key in the notebook | keys only in `.env` (git-ignored) |
| 10 | free-tier variability | provider, model ID and timestamp logged; response cache; rate limiting |
| 11 | HotpotQA overlap script missing | `hotpotqa_overlap()` with a stated definition, in notebook 01 |

> **Security note.** The interim notebook on the `IB_RAG_IMP_AGD` branch contains an OpenRouter API key in
> plain text. That key should be revoked; nothing in this code base reads it.

## Limitations

* **Key-fact recall does not check the subject.** An answer that states the right fact about the wrong entity can
  still match a key fact. Entity-specific facts and human review of key facts reduce this.
* **Judges are estimates.** The lexical judge cannot detect non-numeric contradictions and over-flags
  abstractive answers; the NLI judge measured no better; an LLM judge is more capable but fallible. This is why judge-only failures need
  human confirmation.
* **Auto-screening is not human review.** The default configuration approves semantic probes with a checklist and
  auto-verifies numeric contradiction fixtures; the card states this. Use `review_mode = "human"` and
  `auto_verify_fixtures = false` for a reviewed pool.
* **The comparison's power depends on the pool.** With few failures every policy finds them quickly and H1 is
  inconclusive.
* **Scope.** A Reliability Card describes the target under the tested benchmark, adapter, configuration and
  probe distribution. It proves nothing about other inputs or other RAG systems.

## Project layout

```text
configs/           mock.toml, wikipedia.toml, hotpotqa.toml
notebooks/         00-07, generated by scripts/build_notebooks.py; hotpotqa_run/ holds the executed HotpotQA copies
scripts/           run_notebooks.py (unattended runner), export_results.py, confirm_analysis.py, build_notebooks.py
src/ragspector/    the package (see Components)
frontend/          dashboard source (React + Vite + TypeScript)
tests/             pytest suite (257 tests)
results/           the recorded runs (wikipedia/, hotpotqa/) and the compact pilot record (hotpotqa_first_run/)
data/              generated artefacts (git-ignored)
```

## References

RARE (arXiv:2506.00789) · RAGTruth (ACL 2024) · RAGAs (EACL 2024) · RAGChecker (NeurIPS 2024) · Lindley (1956),
expected information · Houlsby et al. (2011), BALD · Angelopoulos et al. (2023), prediction-powered inference ·
Liu et al. (2024), lost in the middle · Cuconasu et al. (2024), the power of noise.
