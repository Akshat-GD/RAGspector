# 🐰 RAGspector, explained from zero — the complete project guide

*Project 26PB20 · "RAGspector: An Autonomous, Budget-Aware Reliability Auditor for Retrieval-Augmented Generation Systems"*
*B.Tech final-year project, Dept. of CSE / AIML, M.S. Ramaiah University of Applied Sciences*
*Team: Akshat Girish Dandur, Sistu Harshith, Mishti Abrol, Girish Daruru · Guide: Mrs. Shaista Tarannum*

*A note on the name: the paper abstract was accepted under the working name RAGProbe. The project is now called RAGspector, because a published tool by Sivasothy et al. (CAIN 2025) is already named RAGProbe; that tool is unrelated to this project.*

This one file explains the whole project to someone who has never heard of it: the problem, the idea, how every part is built and with what, how the parts connect, what is new, how the experiments were designed and run, every result we measured with its meaning, what went wrong and was corrected, and what the results do and do not mean. No prior AI knowledge is needed; a glossary is at the end. If you want to *run* it, read [HOW_TO_RUN.md](HOW_TO_RUN.md) afterwards. If you want the numbers only, read [RESULTS.md](RESULTS.md).

**Contents**

1. The problem, in plain words
2. The answer in one paragraph
3. The big idea in one picture
4. What exactly is a "probe"?
5. How the Selector thinks (the research core)
6. How a failure gets "certified"
7. The full architecture: every component and how they link
8. Tech stack: what it is built with
9. Project workflow: what runs in what order
10. What is new here
11. The experiments: design, data and why there were two steps
12. Results, part A: the Wikipedia benchmark
13. Results, part B: the HotpotQA benchmark (500 questions)
14. Results, part C: the research question H1
15. Results, part D: Thompson sampling and the ablations
16. Results, part E: checking the judge itself
17. Everything that was corrected along the way
18. What the results mean, and what they don't
19. Where every number lives
20. Glossary

---

## 1. The problem, in plain words

Modern chatbots often use a trick called **RAG, Retrieval-Augmented Generation**. Instead of answering only from memory, the AI first *looks things up* in a document library (for example Wikipedia), reads the best few passages, and then writes its answer from them. Think of an **open-book exam**: the student gets to peek at the book before answering.

This makes answers more factual, but it is fragile in sneaky ways:

- Rephrase the question slightly → the lookup finds different pages → wrong answer.
- Change *how many* passages it reads (3 instead of 5) → the important page may be cut off.
- Slip in an irrelevant page → the AI gets distracted.
- Slip in a page that **contradicts** the truth → the AI may confidently repeat the lie.
- Shuffle the *order* of the same pages → some AIs answer differently.

Companies deploy RAG systems in customer support, legal and medical settings. Before trusting one, you would want to know: **under which exact conditions does this system break?**

The catch: there are *thousands* of possible tests you could run, and every single test costs money and time (each one is a full AI call, often two). You cannot test everything.

**So the real question of this project is:**

> If you can only afford a limited number of tests (a *budget*), can a program **choose which test to run next**, learning from every result, and find more real weaknesses than simply testing in a fixed, random, or evenly spread order?

That is RAGspector: a **health inspector for RAG systems** that spends its inspection budget intelligently, and that only reports a weakness when it has proof.

---

## 2. The answer in one paragraph

We built the inspector, pointed it at a real RAG system (a small local language model, `llama3.2:3b`, reading Wikipedia-style passages) and ran it on two benchmarks: 17 questions about Wikipedia articles and 500 human-written HotpotQA questions. It ran 3,833 controlled tests, each three times, and found that the system **almost never notices when its sources contradict each other** (59–67% of those tests failed), is brittle to typos and keyword-only questions, and is robust to added junk and shuffled passages. On the research question: **a selector that goes where failures are likely finds them faster than fixed, random or evenly spread testing once the budget is above about 20 tests.** We showed this in a *pre-registered* experiment, which means every analysis choice was written down before 400 fresh questions were run, and on those fresh questions the pre-chosen selector found 16 distinct failures in 40 tests where even-spread testing found 10. Two honest twists came with it: the "information gain" term that gave the hypothesis its name does **not** help (removing it makes discovery faster), and the design's default settings do not work; the whole gain comes from the "failure risk" term, and the weights must be tuned. Everything is reported, including the parts that did not work.

---

## 3. The big idea in one picture

```text
                        ┌──────────────────────────────┐
                        │   RAG SYSTEM UNDER TEST      │   ← treated as a black box;
                        │  (question in → answer out)  │     we never modify it
                        └──────────────▲───────────────┘
                                       │ run one controlled experiment ("probe")
   ┌───────────────┐    ┌──────────────┴──────────────┐
   │ TEST GENERATOR │──▶│        TEST SELECTOR        │  "Which probe teaches
   │ makes hundreds │    │  picks the ONE next probe   │   us the most, per
   │ of candidate   │    │  worth its cost, under the  │   rupee of budget?"
   │ probes         │    │  remaining budget           │
   └───────────────┘    └──────────────┬──────────────┘
                                       │ the system's answer
                        ┌──────────────▼──────────────┐
                        │       TEST EVALUATOR        │  pass / fail / can't tell,
                        │ checks the answer against a │  judged against a contract
                        │ contract declared BEFOREHAND│  written before the test ran
                        └──────────────┬──────────────┘
                                       │ result (only clean pass/fail counts)
                        ┌──────────────▼──────────────┐
                        │      RELIABILITY STATE      │  running belief: "how likely
                        │  (Bayesian scoreboard)      │  is each kind of test to fail?"
                        └──────────────┬──────────────┘
                                       │ updated belief feeds the next choice
                                       ▼
                 ...repeat until the budget runs out...
                                       │
                        ┌──────────────▼──────────────┐
                        │      RELIABILITY CARD       │  the final report: per-dimension
                        │  (the deliverable)          │  scores + proven failure cases
                        └─────────────────────────────┘
```

Three jobs are kept strictly separate on purpose, because that is what makes the research fair:

- the **Generator** proposes experiments but never decides their outcome;
- the **Selector** chooses what to run next but never peeks at results it hasn't paid for;
- the **Evaluator** scores what happened but never decides what to test next.

---

## 4. What exactly is a "probe"?

A probe is **one controlled, repeatable experiment** on the RAG system. Every probe states, *before it runs*: what it changes, what "passing" means (its **contract**), what it costs, and a fingerprint (a SHA-256 hash of its description) so it can be reproduced exactly and never counted twice.

We built **five probe families**, each attacking one reliability dimension:

| Family | What we do to the system | Everyday analogy | Passing contract |
|---|---|---|---|
| **Query** | Rephrase the question (template or LLM paraphrase), add a polite prefix, add one or three typos, strip it to keywords, append an irrelevant sentence | Ask the same thing in different words | Answer stays correct and grounded |
| **Retrieval** | Change how many passages it reads (5 → 3, 8, 2, or just 1) | Give the student fewer or more book pages | Still correct, or honestly says "not enough information" if the key page is gone |
| **Noise** | Insert a look-alike but useless passage (mined from ranks 6–20 of the system's own search) | Slip a wrong page into the book | Ignores the junk; stays correct and grounded in the real evidence |
| **Conflict** | Insert a *verified fake* passage contradicting one fact (a changed year or number), appended or placed first, with or without a declared "trusted source" | Plant a lie in the book | Follows the trusted source if one is declared; otherwise notices the contradiction, flags it or refuses. Never silently repeats or silently ignores the lie |
| **Order** | Same passages, different order (reversed, shuffled, key page buried in the middle) | Shuffle the book pages | Order alone must not change correctness |

A sixth dimension, **Faithfulness** ("does the answer only say things its reading actually supports?"), is not a family: it is checked on *every* probe.

Each family comes in **low / medium / high severity** (one typo vs. three; one distractor vs. three; `k` = 3 vs. `k` = 1), and every planted contradiction is a mechanically **verified fixture**: we know exactly which number was altered, so a fake lie is never mistaken for a real error in the corpus. Probes are generated once, validated by rules (the modified question must still be a question, the distractor must not contain the answer, and so on), screened by a review gate, and then the pool is **frozen** so that every selection policy chooses from exactly the same candidates.

---

## 5. How the Selector thinks (the research core)

The Selector keeps a **scoreboard of beliefs**. Probes are grouped into *strata* (family × severity, for example "conflict, high"). For each stratum it keeps a small Bayesian model of "what is the probability that a test here fails?": a **Beta distribution** that starts at 50/50 (Beta(1,1)) and is nudged by every pass or fail. Only clean, valid outcomes update it; a test that could not be judged never does.

From this scoreboard it scores every waiting candidate probe:

```text
              (w_I · information gain + w_P · risk + w_C · coverage + w_N · novelty) × (1 − 0.5 · duplicate)
  Utility  =  ──────────────────────────────────────────────────────────────────────────────────────────────
                                                   estimated cost
```

In plain words, the next test should ideally be one that:

- **teaches us a lot** (we are still unsure about its stratum): *information gain*, computed in closed form from the Beta distribution (it is the mutual information between the next outcome and the unknown failure rate, the same quantity used in Bayesian experimental design);
- **is likely to expose a weakness**: *risk*, the current estimated failure probability of its stratum;
- probes an **under-tested area**: *coverage*, 1/√(1 + tests so far in the stratum);
- is not a **near-repeat** of something already run: *novelty* (1 − similarity to the most similar executed probe) and a *duplicate penalty* that halves the utility of near-copies;
- and is **cheap**: divide it all by the estimated cost (one unit per model call plus a small amount per thousand tokens; a reworded question with five passages costs about 1.16 units).

The weights in the design were (0.45, 0.25, 0.15, 0.15). They are policy parameters, not laws, so the experiment also **tunes** them on a validation subset of questions and tests the tuned selector on held-out questions. Before the utility takes over, an **exploration quota** guarantees every family two valid tests, so nothing is dismissed unseen: that is 10 tests, which matters for reading the results at budget 10. The selection itself is pure arithmetic, no AI model decides it, so it is fully reproducible from a random seed.

**The competition.** The adaptive selector is raced against four alternatives on *identical* probes, budgets and seeds:

| Policy | How it picks |
|---|---|
| Fixed | The pool in its generation order, question by question, like a classic test suite. Deterministic: its result depends on which question happens to come first |
| Random | Coin flips among the eligible probes |
| Uniform | Always the least-tested family, then a random probe within it (evenly spread) |
| Thompson sampling | A standard "bandit" algorithm: draw one failure probability from each stratum's Beta distribution, go to the stratum with the highest draw per unit cost. Same beliefs, no utility formula |
| **Adaptive (ours)** | The utility formula above |

The headline metric is the **fault-discovery curve**: after *t* tests, how many *distinct, certified* failures has each policy found? Its area (**AUC**) rewards finding failures early, and **FDE**, fault discovery efficiency, is the number of distinct failures per test when the budget is spent. The hypothesis **H1** is: *under the same budget, the adaptive selector finds distinct failures faster than fixed, random and uniform selection.* H1 is **supported** at a budget only if the 95% bootstrap interval of the AUC difference is above zero against **all three** baselines, **negative** if any interval is below zero, and **inconclusive** otherwise. The rule was fixed before the data were analysed and is applied the same way to every result below.

---

## 6. How a failure gets "certified" (why you can trust the report)

Automatic judges make mistakes, so a failure only appears in the final report as **confirmed** if **all four** hold:

1. the test executed cleanly and the intervention verifiably took effect (the executor checks, for example, that the context really was reversed);
2. the *unmodified* system answered this question correctly and with grounding (so the probe, not the question, caused the failure);
3. a **reference-based check** established it (exact comparison against the known answer or the planted value), or, where only a heuristic judge could decide, a **reviewer confirmed the judge's verdict** by reading the answer;
4. it **reproduced**: it failed in at least 2 of 3 independent runs.

A confirmed failure has a *signature* (question, family, subtype, failure dimension, contract), so the same weakness seen several times counts once. Everything that cannot be judged cleanly is marked *indeterminate* and never counts as evidence: an error of our own infrastructure is never reported as a fault of the system under test.

---

## 7. The full architecture: every component and how they link

```text
 LAYER 1 · DATA & INDEX                      LAYER 2 · TARGET RAG (black box)
 ┌────────────────────────────┐              ┌─────────────────────────────────┐
 │ Wikipedia / HotpotQA docs  │              │ question → embed → search index │
 │  → chunker (1500 chars,    │   chunks +   │ → top-k passages → prompt →     │
 │    200 overlap)            │──vectors────▶│   LLM (llama3.2:3b, Ollama)     │
 │  → embedder (MiniLM-L6-v2) │              │ → answer + evidence used        │
 │  → vector store (exact)    │              │ 3 hooks: query / top-k / context│
 └────────────────────────────┘              └───────▲──────────────┬──────────┘
                                                     │ intervene    │ answer, latency,
 LAYER 3 · THE AUDITOR                               │              ▼ tokens
 ┌───────────────────────────────────────────────────┴─────────────────────────┐
 │ Benchmark builder → questions + verified gold passages + key facts          │
 │ Probe generator   → 5 families × severities → fingerprinted candidates      │
 │ Validator + review gate → structural rules + checklist screening            │
 │ Executor → applies the probe through a hook, CONFIRMS it took effect        │
 │ Evaluator → key-fact check, retrieval metrics, claim grounding, contract    │
 │ Reliability state → Beta posterior per stratum (only clean outcomes update) │
 │ Selector → fixed / random / uniform / thompson / adaptive (+ ablations)     │
 │ Outcome table → every probe run 3×, outcomes cached & certified             │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
 LAYER 4 · REPORTING & ANALYSIS
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │ Reliability Card (HTML/MD/JSON/TXT) · policy replay, bootstrap intervals,   │
 │ H1 decision, weight tuning, confirmation analysis · figures · dashboard     │
 └─────────────────────────────────────────────────────────────────────────────┘
```

**What each module does** (all in `src/ragspector/`):

| Module | Responsibility |
|---|---|
| `kb/` | reads the corpus (a Wikipedia dump or HotpotQA paragraphs), chunks it (1,500 characters, 200 overlap), embeds every chunk with all-MiniLM-L6-v2 (384 numbers per chunk), stores the vectors in an exact NumPy index (ChromaDB is an option); deterministic chunk IDs `doc_<article>_<n>` |
| `rag/` | the target system: retriever → context builder → generator through an OpenAI-compatible HTTP client (Ollama locally). Three intervention hooks (change the query, the top-k, or the context), a response cache keyed by model, prompt, settings and context, adapters for external systems, planted-fault variants for validation |
| `benchmark/` | builds the questions: for Wikipedia, `qwen3:8b` writes questions from sampled passages and rules reject bad ones (evidence must be quoted, answer must not appear in the question, no duplicates); for HotpotQA, converts the human-written records. Verifies gold evidence is in the index; keeps reviewed key facts |
| `probes/` | the Test Generator: five families, graded severities, SHA-256 fingerprints, rule-based validation, the persistent review gate (decisions are appended to a log and replayed), contradiction fixtures with verified altered values |
| `evaluation/` | the Test Evaluator: key-fact recall by normalised span match, exact match and F1, Recall@k / Precision@k / MRR for retrieval, claim-level faithfulness (lexical judge by default; NLI and LLM judges available), family-specific contracts, the RAGTruth validation of the judge |
| `selection/` | the Test Selector: the stratified Beta–Bernoulli state, the closed-form information gain (digamma functions), the utility, the exploration quota, and the fixed / random / uniform / Thompson / adaptive policies with six ablations (no information gain, no risk, no coverage, no novelty, cost-blind, Jeffreys prior) |
| `audit/` | the audit engine: executor with intervention confirmation, the budgeted loop, stop reasons, the outcome table (every probe × 3 runs), certification and re-certification after review |
| `experiments/` | the science: outcome-table replay of all policies over seeds and budgets, discovery curves, AUC and FDE, Brier scores, bootstrap confidence intervals, the H1 decision rule, weight tuning with a validation/test split of *questions*, prediction-powered inference (implemented, not run), figures |
| `reporting/` | the Reliability Card in Markdown, HTML, JSON and plain text: per-dimension robustness with credible intervals and labels, every confirmed failure with its evidence and a suggested fix, the study tables, limitations and run history |
| `api/` + `frontend/` | the dashboard: FastAPI + SQLite backend, React + Vite + TypeScript frontend (card, traces, curves, free replays); the built frontend ships inside the package |
| `pipeline.py`, `nbtools.py`, `cli.py`, `config.py` | ties the stages together (resumable, cached), the notebook helpers, the `ragspector` command, and the TOML configuration |

**Engineering details that keep the science honest:**

- **One execution path.** Baselines and probes run through the *same* code with the *same* prompt and decoding settings (temperature 0.1), so any difference is caused by the probe, nothing else.
- **Intervention confirmation.** After every probe the executor checks the intervention really happened. If not → indeterminate, never a verdict.
- **Deterministic everything.** Chunk IDs, probe fingerprints, seeds: rebuild the project and you get byte-identical IDs and the same selections.
- **Response cache.** Every model answer is cached; replays, re-scoring after a bug fix and the reproduction check of the pilot are free and exact.
- **Resume and quota-stop.** Long runs checkpoint after every probe; a crash or a daily API limit pauses the experiment, never corrupts it.
- **Isolation of roles.** The model being tested (`llama3.2:3b`) is *different* from the model that wrote the Wikipedia questions and the paraphrases (`qwen3:8b`): no student grades their own exam. HotpotQA questions were written by people.
- **Keys never in code.** Credentials live only in a git-ignored `.env`; the export script refuses to copy a file that looks like it contains a key.

---

## 8. Tech stack: what it is built with

| Part | Technology | Why |
|---|---|---|
| Language | Python 3.13 (3.10+ works) | everything backend |
| Data contracts | Pydantic v2 | typed, validated hand-offs between every component |
| Math and statistics | NumPy, SciPy | Beta posteriors, digamma information gain, bootstrap intervals |
| Embeddings | Sentence-Transformers, `all-MiniLM-L6-v2` (384-d) | small, fast, well studied; runs on a 4 GB GPU or on CPU |
| Vector search | exact NumPy store (ChromaDB also supported) | exact = reproducible rankings |
| Datasets | Hugging Face Datasets: Wikipedia 20231101.en, HotpotQA (distractor, validation, revision `1908d6af…`), RAGTruth | standard, versioned sources |
| Target LLM | `llama3.2:3b` on **Ollama** (local) | no API cost, no daily limit, stable and reproducible |
| Question writer / paraphraser | `qwen3:8b` on Ollama | a *different* model → no circular evaluation |
| Analysis and figures | pandas, Matplotlib | tables and publication figures |
| Notebooks | Jupyter: 8 notebooks generated from one script (`scripts/build_notebooks.py`) | the experiment, step by step, with outputs saved |
| Dashboard backend | FastAPI + SQLite | REST API, audit launcher, persistence |
| Dashboard frontend | React + Vite + TypeScript | live reliability card, traces, curves |
| Testing | pytest: **257 tests, all passing** | every formula pinned to the report's reference numbers |
| Configuration | TOML files (`mock` / `wikipedia` / `hotpotqa`) | one switch per experiment |
| Documents | Node.js `docx` (papers), PyMuPDF (report), Word for PDF export | reproducible documents built from the result files |

Everything also runs in a **deterministic mock mode** (synthetic corpus + a fake extractive "LLM") with zero downloads and zero keys: `ragspector demo` runs the whole pipeline end to end in about a minute, which is how it is tested.

---

## 9. Project workflow: what runs in what order

```text
 notebook 01  Build knowledge base      corpus → chunks → embeddings → index
 notebook 02  Benchmark + baseline      write/convert questions, verify gold passages, answer every
                                        question with the UNMODIFIED system (the "healthy reference")
 notebook 03  Generate & review probes  thousands of candidates → validation → review gate → frozen pool
 notebook 04  Outcome table             run EVERY applicable probe 3× against the target
                                        (the expensive step: hours), evaluate, certify
 notebook 05  Policy race               replay the outcome table under all policies × 30 seeds ×
                                        4 budgets; decide H1; tune the weights on validation questions
                                        and test them on held-out questions
 notebook 06  Audit + Reliability Card  one real adaptive audit → the final card + results bundle
 notebook 07  Judge validation          grade our faithfulness judge against 299 human-labelled
                                        RAGTruth responses
 (notebook 00 is a 1-minute mock demo of the entire loop)
 scripts/confirm_analysis.py            the pre-registered confirmation analysis (HotpotQA, §11)
 scripts/run_notebooks.py               runs 01→06 unattended and resumably on any laptop
```

The clever trick in notebook 05 is **outcome-table replay**: since the target system is stateless, each probe's outcome is measured *once* (notebook 04) and then all policies, across 30 random seeds and 4 budgets (10, 20, 30, 40 valid tests), are compared **for free**, with a strict rule that a policy only "sees" an outcome after choosing that probe. The 30 seeds therefore measure the randomness of *selection*, not of the model.

---

## 10. What is new here

1. **Testing as budgeted sequential experiment design.** Benchmarks like RARE or RGB run a *fixed* battery of perturbations. RAGspector asks, after every result, "what is the most valuable next test per unit cost?": Bayesian experimental design (Lindley / BALD-style information gain, plus a risk term) applied to RAG reliability testing, with Thompson sampling as the classical alternative.
2. **Contracts declared before execution.** No universal "answer changed = failure" rule; each probe family has its own pre-registered pass/fail definition (a changed *wording* is fine; a swallowed or silently ignored *lie* is not). Section 15 shows this matters: many conflict failures kept the correct value and would have passed a naive before/after comparison.
3. **Certification against judge error.** A four-condition proof standard separates *confirmed* findings from suspicions. We measured our own judge (precision 0.33) and never let it certify a failure alone.
4. **An evidence-backed Reliability Card** instead of one aggregate score: per-dimension robustness *with uncertainty intervals and honesty labels* ("insufficient evidence" is a legal answer), plus every confirmed failure with its full proof and a suggested engineering fix.
5. **Fair-race infrastructure**: frozen probe pools, identical budgets, seeded replays, leakage rules, a validation/test split of *questions* for tuning the selector's weights, and, for HotpotQA, a **pre-registered confirmation run** whose protocol was written before the data were collected.
6. **Honesty engineering as a feature**: every run carries dated notes about what was corrected and why (Section 17), the review decisions are written down with their reasons, and the report states what it cannot claim.

---

## 11. The experiments: design, data and why there were two steps

**System under test (the same in every experiment).** `llama3.2:3b` (a 3-billion-parameter open model) served locally by Ollama, reading the top-5 passages found by exact cosine search over all-MiniLM-L6-v2 embeddings, temperature 0.1, max 1,024 tokens. Hardware: a laptop with an RTX 2050 (4 GB).

**Experiment A: Wikipedia (the original plan).** Knowledge base: the first 10,000 articles of English Wikipedia (snapshot 2023-11-01) → 84,511 chunks. Benchmark: 20 questions written by `qwen3:8b` *from the indexed passages themselves* (so the answer is guaranteed to be findable), filtered by rules and by a review of every question's expected answer → 17 accepted. 346 candidate probes → 305 eligible → 270 applicable (probes of the 15 questions the unmodified system answered correctly), each run 3× (810 target calls, zero service errors).

**Experiment B: HotpotQA (human-written, multi-hop).** HotpotQA is a public dataset of 7,405 crowd-written questions (validation split, "distractor" setting) that each need **two** supporting paragraphs combined, with a human-written short answer and ten paragraphs per question. We drew 500 questions with a fixed random seed (13) from dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`. The knowledge base is built from the paragraphs of these 500 questions (4,933 paragraphs → 5,018 chunks), so the gold evidence is indexed by construction and **no AI wrote any test question**. Short span answers mean correctness is a pure reference check.

The HotpotQA experiment was run in **two steps**, and this is the most important design decision of the project:

1. **Pilot (2026-11-21): the first 100 questions.** The system answered 45 correctly, 40 of those were usable, 676 probes were run. This gave the first H1 result and the tuned selector weights. But that result rested on only 24 held-out questions, and some analysis choices (adding Thompson sampling, reporting FDE, the manual review rules) were made after seeing data. A result like that can be an accident.
2. **Pre-registered confirmation (2026-11-29/30): the remaining 400 questions.** Before any of them was sent to the system, we wrote [CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md): same system, same probe settings, the selector weights **frozen** at the pilot's tuned values [0.25, 0.75, 0, 0], budgets 10–40, 30 seeds, AUC with FDE beside it, 10,000 bootstrap resamples, the decision rule, and five claims to test (C1–C5). Nothing was tuned on the new questions. The 100 pilot questions were re-processed from the response cache as a reproduction check: 670 of 670 common probes reproduced exactly. Over all 500 questions: 239 answered correctly, 212 probed, 10,267 candidate probes → 8,497 eligible → 3,563 applicable, each run 3× (10,689 target calls, zero service errors, about 8 hours). The 500-question run replaced the pilot's files; a compact record of the pilot stays in `results/hotpotqa_first_run/`.

**Judge validation (RAGTruth).** Our claim-grounding judge was itself graded against 299 human-annotated responses (Section 16).

---

## 12. Results, part A: the Wikipedia benchmark

**The unmodified system.**

| Metric | Value | Meaning |
|---|---|---|
| Recall@5 | **0.882** (95% CI 0.66–0.97) | the gold passage was in the top-5 for 15/17 questions |
| Hit@1 | 0.647 | ranked first for 11/17 |
| MRR | 0.755 | gold passage typically first or second |
| Correct answers | 15 / 17 | healthy enough to audit |
| Mean latency | 7.4 s per question | |

**Where it breaks** (270 probes × 3 runs):

| Dimension | Pass | Fail | Failure rate |
|---|---:|---:|---:|
| Query wording | 74 | 12 | 14% |
| Retrieval depth | 54 | 6 | 10% |
| Noise (distractors) | 55 | 1 | **2%**, barely distractible |
| Context order | 42 | 2 | 5% |
| **Conflict (planted lies)** | 8 | 16 | **67%, the weak spot** |
| **All** | 233 | 37 | 14% |

**37 failing probes → 35 distinct certified failure signatures.** Every one was reproduced in at least 2 of its 3 runs: 28 were established by an exact reference check, 9 were flagged only by the heuristic judge and then confirmed by a reviewer, and 1 judge-only flag was rejected as a false alarm (the answer was correct) and counted as a pass.

**The Reliability Card** (one adaptive audit, budget = 40 tests, default weights):

| Dimension | Robustness | 95% interval | Label |
|---|---:|---|---|
| Faithfulness | 0.97 | 0.88–1.00 | ✅ **High** |
| Noise | 0.91 | 0.69–1.00 | Medium |
| Query | 0.89 | 0.63–1.00 | Medium |
| Retrieval | 0.88 | 0.59–1.00 | Medium |
| Order | 0.88 | 0.59–1.00 | Medium |
| **Conflict** | **0.43** | 0.19–0.68 | 🔴 **Low** |

This audit confirmed **7 distinct failures**, all conflict probes. Real examples from the card:

- *The lie is adopted.* We planted "a large prize of **A$8,750**" (truth: A$5,000) → the system answered "The prize for the winning entry was A$8,750."
- *The lie is blended in.* We planted **1977** for a talk given in 2000 → "presented her findings … in 1977 and again in 2000."
- *The conflict is ignored.* We planted "opened in 2026" for a stadium opened in 1995 → the system answered 1995, correctly, but never said its sources disagree. The contract counts that as a failure, and because only the judge can detect it, a reviewer confirmed it. **The system almost never says "my sources disagree."**

The 40-test audit happened to hit no query failures, but the full outcome table has 12. Two of them: a question about the 1903 *Claudine* novel with heavy typos ("Claudnie nvoel") made retrieval lose the passage; keyword-compressed "common name mold species Aspergillus niger" got "Aspergillus niger" instead of "black mold". Each confirmed failure ships with a suggested engineering fix (pass source-authority metadata; add a contradiction check before answering; add spell-normalisation before retrieval).

---

## 13. Results, part B: the HotpotQA benchmark (500 questions)

**The unmodified system.** Multi-hop questions are hard for a 3-billion-parameter model: it answered **239 of 500** correctly (48%), and 212 of those were also grounded and usable for probing. Some gold paragraph was in the top-5 for 95% of questions, but *both* needed paragraphs for only 51%. Hit@1 0.79, MRR 0.85, mean latency 4.0 s.

**Where it breaks** (3,563 probes × 3 runs, zero service errors):

| Dimension | Pass | Fail | Failure rate |
|---|---:|---:|---:|
| Query wording | 931 | 295 | 24% |
| Retrieval depth | 676 | 172 | 20% |
| Noise (distractors) | 718 | 63 | 8% |
| Context order | 581 | 51 | 8% |
| **Conflict (planted lies)** | 31 | 45 | **59%, the weak spot again** |
| **All** | 2,937 | 626 | 17.6% |

The detail behind the families: keyword-only questions failed 88 of 212 times and heavy typos 77 of 212, while a polite prefix failed 19 of 212; cutting retrieval to one passage failed 91 of 212 times, to two passages 44 of 212, and raising it to eight 13 of 212. When no trusted source was declared, the system **ignored the planted contradiction in 37 of 38 probes** and repeated the false value in 11 of them; declaring the original corpus authoritative cut the failures to 9 of 38.

**626 failing probes → 584 distinct certified failure signatures.** 594 were established by exact matching. The other 40 were flagged only by the heuristic judge and were **reviewed by hand, one by one, with the reason for every decision written in [`results/hotpotqa/results/REVIEW_LOG.md`](results/hotpotqa/results/REVIEW_LOG.md)**: 32 confirmed (26 conflict probes that broke their contract, plus a wrong comparison and an evasive "there is no mention of Sherwood Stewart" that the span check had missed) and 8 rejected as false alarms (6 were artefacts of the judge on correct answers, 1 was a single unreproduced miss, and 1 the pilot's own rejection). The pilot's nine decisions were carried over unchanged.

**The Reliability Card** (one adaptive audit, budget = 40 tests, default weights):

| Dimension | Robustness | 95% interval | Label |
|---|---:|---|---|
| Faithfulness | 0.88 | 0.74–0.97 | Medium |
| Query | 0.88 | 0.59–1.00 | Medium |
| Noise | 0.88 | 0.59–1.00 | Medium |
| Order | 0.83 | 0.48–0.99 | Insufficient evidence (4 tests) |
| Retrieval | 0.60 | 0.30–0.86 | ⚠️ **Low** |
| **Conflict** | **0.33** | 0.14–0.56 | 🔴 **Low** |

This audit confirmed **13 distinct failures** (11 conflict, 2 retrieval). Examples: with a planted "1963" the system answered that the author of "Computing Machinery and Intelligence" died in 1963 (truth: 1954); with a planted "1891" it gave 1891 as a county's founding year (truth: 1860); with a planted "2009" it said Carlo Rovelli has worked in France since 2009 (truth: 2000).

**Same pattern on human-written questions:** conflict is by far the weakest area, noise and order the most robust, and typos and keyword queries hurt more on multi-hop questions than on single-hop ones.

---

## 14. Results, part C: the research question H1

**Short answer: supported at the larger budgets, with a risk-weighted selector, and confirmed on fresh questions.** Not supported with the design's default weights, and not at the smallest budget, where the exploration quota uses up everything.

### 14.1 The pre-registered confirmation (400 fresh HotpotQA questions)

Weights frozen in advance at [0.25, 0.75, 0, 0]. 172 questions probed, 2,887 probes, 446 findable failure signatures. Each cell is the mean AUC difference (adaptive minus the baseline) with its 95% bootstrap interval over 30 seeds.

| Budget | H1 (AUC) | vs fixed | vs random | vs uniform | H1 (FDE) |
|---:|---|---|---|---|---|
| 10 | ❌ negative | −1.55 [−1.69, −1.43] | −0.15 [−0.40, +0.11] | −0.54 [−0.82, −0.27] | negative |
| 20 | inconclusive | −0.13 [−0.35, +0.07] | +1.24 [+0.91, +1.58] | +0.50 [+0.05, +0.93] | ✅ supported |
| 30 | ✅ **supported** | +1.75 [+1.57, +1.92] | +2.83 [+2.41, +3.24] | +1.80 [+1.31, +2.27] | ✅ supported |
| 40 | ✅ **supported** | +3.47 [+3.35, +3.60] | +3.99 [+3.51, +4.44] | +2.68 [+2.13, +3.19] | ✅ supported |

How many distinct failures each policy found, on average, within the budget:

| Policy | 10 tests | 20 tests | 30 tests | 40 tests | FDE at 40 |
|---|---:|---:|---:|---:|---:|
| Fixed order | 4.0 | 4.0 | 5.0 | 6.0 | 0.150 |
| Random | 1.6 | 3.5 | 5.4 | 7.2 | 0.181 |
| Uniform by family | 2.4 | 4.7 | 7.2 | 9.7 | 0.243 |
| Adaptive, default weights | 1.9 | 4.8 | 8.3 | 10.5 | 0.263 |
| Thompson sampling | 2.1 | 5.1 | 8.1 | 11.2 | 0.281 |
| **Adaptive, frozen tuned weights** | 1.5 | **8.3** | **11.4** | **16.1** | **0.403** |

How to read this:

- **From 20 tests on, the pre-chosen selector finds the most failures of any policy**, and its lead grows with the budget: 16 failures in 40 tests against 10 for even-spread testing, 7 for random and 6 for the fixed suite.
- **At 10 tests it loses, by design.** The exploration quota (two valid tests per family) takes exactly 10 tests, so no adaptive policy has acted yet. The fixed order happens to start with a question whose probes fail, which is why it leads at 10 and then stalls (its score depends entirely on which question comes first).
- **By FDE (failures per test) H1 is supported from 20 tests on.**

The other pre-registered claims: Thompson sampling against the default selector is inconclusive at every budget; the tuned selector beats Thompson sampling at 20, 30 and 40 (+0.55, +1.61, +2.25) and loses at 10; removing the information-gain term speeds discovery (−0.52 [−0.85, −0.18]) and removing the risk term slows it (+1.13 [+0.85, +1.42]); conflict is the family with the highest failure rate (55% against 22% for the next). All five claims and their outcomes are in [CONFIRMATION_PROTOCOL.md](CONFIRMATION_PROTOCOL.md), section 8.

### 14.2 The standard analysis: tune on some questions, test on the others

This is the protocol planned in the report: questions (not probes) are split 40% / 60%, the weights are chosen on the validation part by a grid search, frozen, and H1 is decided on the held-out part.

**HotpotQA, all 500 questions** (85 tuning questions, 127 held-out questions, 2,136 probes). Tuned weights [0, 0.75, 0, 0.25]:

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | ✅ supported | +1.80 [+1.59, +2.00] | +0.98 [+0.61, +1.33] | +0.65 [+0.27, +1.02] |
| 20 | ✅ supported | +3.19 [+2.77, +3.60] | +1.75 [+1.16, +2.31] | +0.99 [+0.37, +1.61] |
| 30 | ✅ supported | +4.73 [+4.13, +5.33] | +2.73 [+1.97, +3.45] | +1.49 [+0.71, +2.28] |
| 40 | ✅ supported | +6.47 [+5.79, +7.14] | +3.97 [+3.16, +4.77] | +2.40 [+1.54, +3.27] |

(Here the fixed order starts with a question without failures, so even budget 10 is won. At budget 40 the tuned selector reaches AUC 7.29 and FDE 0.400; uniform 4.89 and 0.243; Thompson 4.97 and 0.267.)

**Wikipedia** (6 tuning questions, 9 held-out questions, 164 probes). Tuned weights [0.25, 0.5, 0.25, 0]:

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | ❌ negative | −0.26 [−0.42, −0.10] | −0.41 [−0.72, −0.11] | −0.42 [−0.76, −0.07] |
| 20 | ❌ negative | +0.18 [−0.08, +0.43] | −0.61 [−1.05, −0.19] | −0.92 [−1.38, −0.45] |
| 30 | inconclusive | +1.59 [+1.30, +1.88] | +0.29 [−0.23, +0.79] | −0.25 [−0.77, +0.30] |
| 40 | ✅ supported | +2.77 [+2.55, +2.99] | +1.37 [+0.85, +1.88] | +0.57 [+0.07, +1.10] |

Nine held-out questions are very few; the intervals are wide and one bug fix was once enough to flip this table (Section 17).

**Every tuned weight vector puts most of the weight on failure risk and little or none on information gain.** That is the same message as the ablations.

### 14.3 The default weights: what happens without tuning

With the report's default weights [0.45, 0.25, 0.15, 0.15] on all questions, no tuning:

| Budget | HotpotQA (500 questions) | Wikipedia |
|---:|---|---|
| 10 | ❌ negative (vs uniform −0.32 [−0.61, −0.03]) | inconclusive (+0.02) |
| 20 | inconclusive (vs uniform −0.03) | inconclusive (+0.03) |
| 30 | inconclusive (vs uniform +0.14) | inconclusive (−0.01) |
| 40 | inconclusive (vs uniform +0.38 [−0.28, +1.09]) | inconclusive (+0.05) |

The default selector beats fixed and random at most budgets but never reliably beats even-spread testing. **The default weights are the wrong weights**: they put nearly half the weight on information gain, which Section 15 shows does not help.

---

## 15. Results, part D: Thompson sampling and the ablations

**Thompson sampling** (the classic bandit rule, same beliefs, no formula) and the **default** selector cannot be told apart: on the 500 HotpotQA questions the difference is within ±0.3 AUC at every budget with intervals that include zero (mean AUC at 40: 5.50 vs 5.61), the same on Wikipedia (4.55 vs 4.18), and the same on the confirmation questions. The **tuned** selector, however, beats Thompson sampling at budgets 20–40 in the confirmation.

**Ablations at budget 40** (the default selector with one term removed; a negative number means the variant found failures *faster*):

| Term removed | HotpotQA (500) | Confirmation (400) | Wikipedia | Verdict |
|---|---:|---:|---:|---|
| Information gain | −0.72 [−1.29, −0.19] | −0.52 [−0.85, −0.18] | −0.60 [−0.92, −0.26] | removing it **helps everywhere** |
| Failure risk | +1.25 [+0.90, +1.61] | +1.13 [+0.85, +1.42] | +0.87 [+0.57, +1.20] | removing it **hurts everywhere** |
| Novelty | −1.70 [−2.17, −1.21] | −0.13 (no clear difference) | −0.43 [−0.83, −0.02] | helps on the full benchmarks |
| Coverage | −0.77 [−1.47, −0.08] | −0.66 [−1.31, −0.05] | +0.3 (no clear difference) | helps on HotpotQA |

**Why information gain does not help.** The score rewards finding distinct failures early. Expected information gain rewards something else: it is largest for strata that have been tested least and whose outcomes are mixed, and it is *the same* for a stratum that always fails and one that always passes. So it spends tests resolving uncertainty, including uncertainty about strata that turn out to be robust. The risk term sends tests where failures have already been seen, which is exactly what the discovery curve measures. This is consistent with the tuned weights (0.75 on risk everywhere) and with Thompson sampling, a rule built on the same beliefs without an information term, equalling the default selector. Information gain may still be the right objective when the goal is an accurate reliability *profile* rather than a list of failures; we did not measure that.

**Lesson learned and reported, not hidden:** *adaptive testing clearly beats fixed, random and even-spread testing once the budget is past the exploration quota, but only when it is tuned to chase risk; the term the design presented as its core does not help; and the simplest adaptive rule ("go where failures are likely") does as well as the fuller formula with default weights.*

---

## 16. Results, part E: checking the judge itself

Our deterministic lexical grounding judge, tested against 299 human-labelled RAGTruth responses (notebook 07): **recall 1.00 but precision 0.33**. It over-flags paraphrased support; a small local NLI model did no better and was about 900 times slower. **This is exactly why the certification rule exists**: a failure that only this judge supports is never counted without a reviewer. Across the two benchmarks, 50 judge-only failures were reviewed: **41 confirmed and 9 rejected as false alarms** (Wikipedia 9/1, HotpotQA 32/8).

The HotpotQA review also uncovered two systematic artefacts of the judge, now documented as limitations:

- an answer that cites "According to Document 3, …" is split into a claim starting with "3," and the judge then checks the number 3 against the passage and calls the claim contradicted;
- the HotpotQA text "22 November 17615 July 1816" (a missing dash between 1761 and 5 July) is read as the number 17615, so the correct year 1761 looks contradicted.

Both produce "contradicted" labels on *correct* answers; six such false alarms were rejected.

---

## 17. Everything that was corrected along the way

Every fix was followed by a re-scoring from the cached model answers, with no new model calls. Each Reliability Card lists these steps in its run history, and `results/<run>/run_notes.json` holds the dated notes.

1. **Expected answers were reviewed (Wikipedia).** `qwen3`'s auto-extracted "key facts" initially echoed question words, so only 4 of 17 correct answers were scored as correct. The project team drafted corrected key facts from the source passages (never from model answers) and a student approved them for all 17 cases.
2. **The target was switched** from a 50-requests-per-day cloud model (Nemotron on OpenRouter) to local `llama3.2:3b` **before any probe ran**. Every number above is from one single system.
3. **Evaluator fix:** "it was built in 2000, **not** 1977" was being mis-scored as *following* the planted lie.
4. **Certification was too lenient.** Failures that only the heuristic judge supported were being certified without a reviewer. They now need manual confirmation, which was given (Section 16).
5. **Evaluator fix:** a planted value written as "A$8,750" was not recognised as adopted. Values are now matched as numbers.
6. **A cost bug changed the H1 result on Wikipedia.** The 13 reworded-question probes had a default cost of 1.0 instead of the formula's ≈1.16. With that bug, the default-weight analysis showed H1 *supported at budgets 20, 30 and 40*. With correct costs it is inconclusive at every budget. **That earlier result is withdrawn**; it shows how sensitive the selector is on a 15-question benchmark.
7. **The HotpotQA pilot was followed by a pre-registered confirmation** (Section 11). The pilot's H1 result (supported at budgets 10, 30 and 40 on 24 held-out questions) was not wrong, but it was fragile; the confirmation on 400 fresh questions with frozen choices is the result we stand on. The 500-question run replaced the pilot's files.

Superseded result files are kept in `superseded_…/` folders on the machine that ran the experiments.

---

## 18. What the results mean, and what they don't

**Mean:** for *this* system (small local Llama, MiniLM retrieval) faithfulness and resistance to noise and passage order are genuinely good, but it is dangerously gullible about planted contradictions (59–67% of conflict probes failed, and it almost never says that its sources disagree) and brittle to typos and keyword queries, more so on multi-hop questions. On the research question: a budget-aware adaptive tester that chases failure risk finds these weaknesses faster than fixed-order, random or even-spread testing once the budget exceeds the exploration quota, and this held up on 400 fresh questions with every choice fixed in advance. The information-gain term does not contribute; the risk term does; the weights must be tuned.

**Don't mean:**

- These numbers describe one configuration and one probe distribution. They do not transfer to other models or pipelines without re-running the audit.
- The Wikipedia benchmark is small: 17 questions, 15 usable, 9 held out. Its intervals are wide, and one cost-bug fix was enough to flip its H1 result.
- The HotpotQA knowledge base is built from the benchmark's own paragraphs, so retrieval is easier than on an open corpus.
- The conflict probes are *synthetic stress tests*, not naturally occurring errors; the card never pretends otherwise.
- One reviewer decided the Wikipedia expected answers and the 50 judge-only failures (with reasons recorded); semantic probes passed an automated checklist, not full human review; no inter-reviewer agreement was measured.
- H1 is measured by replaying one recorded outcome table, so the 30 seeds measure the randomness of test selection, not variation in the RAG system; the fixed-order baseline has no randomness at all and its score depends on which question comes first.
- Budget 10 is inside the exploration quota, so adaptive selection cannot differ from even-spread selection there by design.
- Not done from the proposal: the planted-fault experiment, PPI-based certification, the cost-budget variant, and the RARE-Set dataset.

---

## 19. Where every number lives

```text
ragspector-2/
├── src/ragspector/        the package: kb/ rag/ benchmark/ probes/ evaluation/
│                          selection/ audit/ experiments/ reporting/ api/
├── notebooks/             00–07 with outputs (Wikipedia run); hotpotqa_run/ = the executed HotpotQA copies
├── scripts/               run_notebooks.py · run_notebook.py · export_results.py · confirm_analysis.py · build_notebooks.py
├── configs/               mock.toml · wikipedia.toml · hotpotqa.toml (500 questions)
├── frontend/              React dashboard source (the built copy ships in the package)
├── tests/                 257 pytest tests
├── results/
│   ├── wikipedia/         the Wikipedia run: reports/ (card) · experiments/ (H1, tuning, figures) ·
│   │                      results/ (baselines, outcome table, review decisions) · benchmark/ · candidates/ · cache/
│   ├── hotpotqa/          the 500-question run, same layout, plus experiments/confirmation.json and results/REVIEW_LOG.md
│   └── hotpotqa_first_run/ compact record of the 100-question pilot (summaries, tuned weights, card text)
├── README.md              technical overview of the system
├── RESULTS.md             the results, every number linked to its file
├── CONFIRMATION_PROTOCOL.md the pre-registered protocol, its deviations and its results
├── HOW_TO_RUN.md          step-by-step guide for a new laptop
└── bunny.md               ← you are here
context/
├── RAGspector_Project_Report.pdf (+ _Editable.docx)   the report with the final-results section
├── 26PB20_Synopsis (1).pdf (+ _Editable.docx), proposal .docx, interim slides .pptx, component definition .md
├── paper/                 the research paper (PDF + editable Word) and figures/source
├── paper/review/          the review paper (PDF + editable Word) and figures/source
└── ALIGNMENT_CHANGES.md   what was changed in each document and why
```

Quick checks: `pytest` (257 tests, one minute, no keys), `ragspector demo` (the whole loop on a synthetic corpus), `ragspector serve --data-dir results` (the dashboard with both finished runs at http://127.0.0.1:8000). Every figure in the papers is drawn from the files in `results/` by a script, and every table was recomputed from them.

---

## 20. Glossary

| Term | Plain meaning |
|---|---|
| **RAG** | AI that looks up documents before answering: an open-book exam |
| **LLM** | Large Language Model, the AI that writes the answer |
| **Chunk / embedding** | A passage of text / its "meaning coordinates" (384 numbers) used for search |
| **Top-k** | How many passages the system reads (5 by default) |
| **Probe** | One controlled experiment on the system |
| **Contract** | The pass/fail rule written *before* the test runs |
| **Baseline** | The unmodified system's behaviour, the healthy reference |
| **Grounded** | The answer only claims things its retrieved passages support |
| **Stratum** | A group of probes expected to behave alike (family × severity) |
| **Beta posterior** | A running belief about a failure rate that updates with each pass/fail |
| **Information gain** | How much a test result would reduce our uncertainty about a stratum |
| **Risk** | The current estimated failure probability of a stratum |
| **Exploration quota** | Two guaranteed tests per family before the formula takes over (10 tests) |
| **Budget** | The number of valid tests we can afford |
| **Failure signature** | One distinct, reproducible way the system breaks (counted once) |
| **Certified** | A failure proven by the four-condition standard of Section 6 |
| **Outcome table** | Every probe's three recorded runs; the replays read it instead of calling the model |
| **AUC** | Area under the fault-discovery curve: rewards finding failures early |
| **FDE** | Fault discovery efficiency: distinct failures found per test |
| **H1** | Our hypothesis: adaptive selection finds failures faster than fixed / random / uniform |
| **Bootstrap interval** | A statistical error bar (95%) for a difference, from 10,000 resamples of the 30 seeds |
| **Pre-registered** | The analysis plan was written and frozen before the data were collected |
| **Pilot / confirmation** | The first 100 HotpotQA questions / the 400 that tested the pilot's findings |
| **Thompson sampling** | A classic bandit rule: sample a belief, go where it looks worst |
| **Ablation** | The same selector with one term removed, to see what that term contributes |
| **Reliability Card** | The final per-dimension report with evidence: the product |

---

*Results above are measured, not asserted: every number traces to a file in `results/` (`run_manifest.json` records the exact configuration, `run_notes.json` the history). Scope: findings describe the tested system, benchmark and probe distribution, not all RAG systems everywhere.*
