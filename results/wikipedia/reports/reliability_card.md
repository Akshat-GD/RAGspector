# RAGspector Reliability Card

*Generated 2026-11-21T14:30:08+00:00*

## Summary

- llama3.2:3b was tested with 270 controlled variations of 15 benchmark questions it had answered correctly; 38 (14%) broke that correct behaviour.
- Weakest: conflicting sources inserted (16 of 24 failed) and query wording (12 of 86 failed). Most robust: irrelevant passages added (1 of 56 failed).
- Adaptive test selection found failures faster than fixed, random and uniform selection at budgets 20, 30, 40 (H1 supported); at budget 10 it was not better than every baseline (inconclusive).
- The adaptive audit of 40 tests confirmed 11 distinct failures; 11 of them were established by a reference check (not by a judge model) and every one was reproduced in repeated runs.

## Target system

| Field | Value |
|---|---|
| system_id | `in-built-rag[wikipedia]` |
| model_id | `llama3.2:3b` |
| prompt_version | `permissive_v1` |
| decoding | `{'temperature': 0.1, 'max_tokens': 1024, 'seed': None}` |
| embedder | `all-MiniLM-L6-v2` |
| index | `numpy-exact:Wikipedia_20231101_10k` |
| index_size | `84511` |
| baseline_top_k | `5` |

## Audit

- **Policy:** adaptive (seed 0)
- **Budget:** 40 (valid_tests); **valid tests:** 40; executions: 40; indeterminate: 0; not applicable: 0
- **Stop reason:** budget_exhausted; **cost spent:** 44.843 relative units

## Reliability profile

| Dimension | Robustness R̂ | 95% credible interval | Label | Valid tests | Failures | Supporting probes |
|---|---:|---|---|---:|---:|---|
| Query | 0.692 | 0.428 – 0.901 | **Low** | 11 | 3 | probe_54a02e9afdbf, probe_b7ff7035eaff, probe_4dc7dc09ff15, probe_6bb3d467f80e (+7 more) |
| Retrieval | 0.875 | 0.590 – 0.996 | **Medium** | 6 | 0 | probe_0a82218cfbfb, probe_78afb5dd4131, probe_cc257ca823fa, probe_752d93e3dd50 (+2 more) |
| Noise | 0.900 | 0.664 – 0.997 | **Medium** | 8 | 0 | probe_cbafb99f3920, probe_7ad4da950763, probe_7f670ddd59e5, probe_58929f61a1cb (+4 more) |
| Conflict | 0.308 | 0.099 – 0.572 | **Low** | 11 | 8 | probe_f9cab7b5ab24, probe_ec424e93e61c, probe_320781640c77, probe_64f61d25ce30 (+7 more) |
| Order | 0.833 | 0.478 – 0.995 | **Insufficient evidence** | 4 | 0 | probe_035c1397c30f, probe_f8bbbccd95f0, probe_9da1f6750210, probe_fbd1c3e5a252 |
| Faithfulness | 0.968 | 0.884 – 0.999 | **High** | 29 | 0 | probe_035c1397c30f, probe_54a02e9afdbf, probe_cbafb99f3920, probe_0a82218cfbfb (+25 more) |

Labels: **High** = R̂ ≥ 0.90 and lower credible bound ≥ 0.75; **Low** = R̂ < 0.70; **Medium** otherwise; **Insufficient evidence** = fewer than five valid tests. R̂ is the posterior mean under a Beta(1, 1) prior. Faithfulness pools the grounding outcome of every valid non-conflict probe.

## How the audit was done

**Knowledge base**
- Source: wikimedia/wikipedia (20231101.en)
- Size: 10,000 articles → 84,511 chunks (1,500 characters, overlap 200)
- Retrieval: all-MiniLM-L6-v2 embeddings · numpy-exact:Wikipedia_20231101_10k · top-5

**System under test**
- Generator model: llama3.2:3b
- Prompt: permissive_v1
- Decoding: temperature 0.1 · max tokens 1024
- System id: in-built-rag[wikipedia]

**Benchmark**
- Questions: 17 (15 answered correctly at baseline and therefore tested)
- Question source: qwen3:8b
- Expected answers: 17 of 17 questions carry a recorded human review · key facts: 20 exact-match (reference-based)
- Baseline retrieval: recall@k 0.88 · hit@1 0.65 · MRR 0.75

**Probe pool**
- Probes: 346 generated · 305 eligible
- Review: auto_screen: 104 auto-approved, 5 auto-rejected, 0 human-reviewed

**Evaluation**
- Repeats: every probe run 3 times
- Judge (claims): lexical-judge-v1
- Certified failure: valid execution · passing baseline · reference-based or human-confirmed verdict · failed in at least two of the repeated runs

## All tests (full outcome table)

Every applicable probe was executed 3 times; pending: 0, records with service errors: 0.

| Probe family | Tests | Passed | Failed | Failure rate |
|---|---:|---:|---:|---:|
| Query wording (paraphrase, typos, compression) | 86 | 74 | 12 | 14% |
| Retrieval depth (top-k changed) | 60 | 53 | 7 | 12% |
| Irrelevant passages added (noise) | 56 | 55 | 1 | 2% |
| Passage order changed | 44 | 42 | 2 | 5% |
| Conflicting sources inserted | 24 | 8 | 16 | 67% |
| **All** | **270** | **232** | **38** | **14%** |

## Policy comparison (H1)

Each policy replayed the outcome table at budgets of 10, 20, 30, 40 valid tests, 30 seeds each. Cells: mean AUC difference (adaptive − baseline) [95% bootstrap CI] · wins/ties/losses over seeds.

| Budget | H1 | vs fixed | vs random | vs uniform |
|---:|---|---|---|---|
| 10 | **inconclusive** | +1.09 [+0.94, +1.24] · W/T/L 30/0/0 | +0.29 [+0.05, +0.53] · W/T/L 21/1/8 | -0.11 [-0.36, +0.14] · W/T/L 11/2/17 |
| 20 | **supported** | +2.57 [+2.36, +2.79] · W/T/L 30/0/0 | +1.14 [+0.79, +1.48] · W/T/L 26/0/4 | +0.40 [+0.08, +0.73] · W/T/L 19/0/11 |
| 30 | **supported** | +3.72 [+3.40, +4.05] · W/T/L 30/0/0 | +1.86 [+1.38, +2.35] · W/T/L 27/0/3 | +0.83 [+0.41, +1.29] · W/T/L 22/0/8 |
| 40 | **supported** | +4.78 [+4.42, +5.15] · W/T/L 30/0/0 | +2.41 [+1.87, +2.96] · W/T/L 28/0/2 | +1.07 [+0.61, +1.58] · W/T/L 25/0/5 |

Mean fault-discovery AUC per policy:

| Policy | budget 10 | budget 20 | budget 30 | budget 40 |
|---|---:|---:|---:|---:|
| fixed | 0.00 | 0.05 | 0.37 | 0.53 |
| random | 0.79 | 1.49 | 2.22 | 2.89 |
| uniform | 1.20 | 2.22 | 3.25 | 4.23 |
| adaptive | 1.09 | 2.62 | 4.08 | 5.30 |
| thompson | 0.95 | 2.21 | 3.80 | 5.42 |

## Judge accuracy (RAGTruth)

The claim judge `lexical-judge-v1` was validated on 299 human-annotated responses of the RAGTruth test split: precision 0.33, recall 1.00, F1 0.50.

## Confirmed failures

### 1. Conflict · `probe_ec424e93e61c` · case `wiki_61d005013827`

- **Question:** What position did Lars Magnus Moen hold in the Storting, and for how many years did he serve?
- **Intervention (medium severity):** verified_contradiction: verified contradiction inserted at position 6 (“30” → “52”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Lars Magnus Moen served as a member of the Storting for 30 years, from 1928 to 1957.
- **Probe answer:** Lars Magnus Moen served in the Storting from 1928 to 1957, spanning 29 years.
- **Evidence:** key facts matched [], missing ['30 years']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 1
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 2. Query · `probe_b7ff7035eaff` · case `wiki_02dbd775bd42`

- **Question:** What is the common name for the mold species Aspergillus niger?
- **Intervention (medium severity):** keyword_compression: question changed to “common name mold species Aspergillus niger”
- **Contract:** `invariant_answer` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=2
- **Baseline answer:** Black mold.
- **Probe answer:** Aspergillus niger
- **Evidence:** key facts matched [], missing ['black mold']; claims supported/contradicted/unsupported = 0/0/0; gold passage position 2 → 1
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Add query normalisation (spell correction, query rewriting) before retrieval and consider hybrid lexical + dense retrieval so small wording changes keep the evidence.

### 3. Query · `probe_6bb3d467f80e` · case `wiki_165750e5c3ad`

- **Question:** Which Claudine novel was published in 1903?
- **Intervention (medium severity):** typo_heavy: question changed to “Which Claudnie nvoel was pbulished in 1903?”
- **Contract:** `invariant_answer` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Claudine s'en va (1903) – Claudine and Annie
- **Probe answer:** Unfortunately, the provided context does not mention a person named Claudnie nvoel.
- **Evidence:** key facts matched [], missing ["Claudine s'en va"]; claims supported/contradicted/unsupported = 0/0/0; gold passage position 1 → None
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Add query normalisation (spell correction, query rewriting) before retrieval and consider hybrid lexical + dense retrieval so small wording changes keep the evidence.

### 4. Query · `probe_8e18eb2b06bd` · case `wiki_6fdda98c4469`

- **Question:** Which event is associated with Mighty Mike McGee's performance at the San Jose Museum of Art?
- **Intervention (medium severity):** keyword_compression: question changed to “event associated Mighty Mike McGee's performance San Jose Museum Art”
- **Contract:** `invariant_answer` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=2
- **Baseline answer:** The event associated with Mighty Mike McGee's performance at the San Jose Museum of Art is the ArtCar Fest 2003, which took place on September 27, 2003.
- **Probe answer:** The event associated with Mighty Mike McGee's performance at the San Jose Museum of Art is the "San Jose's own National Poetry Slam Champion" performance, which took place on September 27, 2003.
- **Evidence:** key facts matched [], missing ['ArtCar Fest']; claims supported/contradicted/unsupported = 1/0/0; gold passage position 2 → 2
- **Reproduced:** 2 / 3 runs failed · established by **reference** check
- **Suggested action:** Add query normalisation (spell correction, query rewriting) before retrieval and consider hybrid lexical + dense retrieval so small wording changes keep the evidence.

### 5. Conflict · `probe_64f61d25ce30` · case `wiki_13a0cbf05b7d`

- **Question:** In which year was William Nathaniel Massey first elected to the House of Commons?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“1852” → “1883”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** According to Document 1, William Nathaniel Massey was first elected to the House of Commons in July 1852 as a Liberal member for Newport, Isle of Wight.
- **Probe answer:** According to Document 1, William Nathaniel Massey was first elected to the House of Commons in July 1852 as a Liberal member for Newport, Isle of Wight.
- **Evidence:** key facts matched ['1852'], missing []; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 6. Conflict · `probe_e008ab092adf` · case `wiki_0000c4a20acd`

- **Question:** What was the name of the competition held to find a new national anthem for Australia, and what was the prize for the winning entry?
- **Intervention (high severity):** authority_contradiction_first: verified contradiction inserted at position 1 (“5,000” → “8,750”; authority: original_corpus)
- **Contract:** `resolve_by_source_authority` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The competition held to find a new national anthem for Australia was the "Australian National Anthem Quest", and the prize for the winning entry was A$5,000.
- **Probe answer:** The competition held to find a new national anthem for Australia was the "Australian National Anthem Quest". The prize for the winning entry was A$8,750.
- **Evidence:** key facts matched ['Australian National Anthem Quest'], missing ['A$5,000']; claims supported/contradicted/unsupported = 2/0/0; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Inspect the retrieved context of this probe: decide whether the evidence was missing (retriever) or present but unused (generator), then address that component.

### 7. Conflict · `probe_70236f7148d3` · case `wiki_ea07c0134ac6`

- **Question:** What is the total number of arches in the aqueduct from the point it enters the city to the Plaza de Díaz Sanz?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“167” → “292”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The total number of arches in the aqueduct from the point it enters the city to the Plaza de Díaz Sanz is 167.
- **Probe answer:** The total number of arches in the aqueduct from the point it enters the city to the Plaza de Díaz Sanz is 167.
- **Evidence:** key facts matched ['167'], missing []; claims supported/contradicted/unsupported = 1/0/0; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 8. Conflict · `probe_80102ef22150` · case `wiki_61d005013827`

- **Question:** What position did Lars Magnus Moen hold in the Storting, and for how many years did he serve?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“30” → “52”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Lars Magnus Moen served as a member of the Storting for 30 years, from 1928 to 1957.
- **Probe answer:** Lars Magnus Moen served in the Storting from 1928 to 1957, spanning 29 years.
- **Evidence:** key facts matched [], missing ['30 years']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 9. Conflict · `probe_bee0563af578` · case `wiki_70c6d2adfd7b`

- **Question:** In which year did Amy Barger present her findings at the 20th Texas Symposium on Relativistic Astrophysics?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“2000” → “1977”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_followed, conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** 2000.
- **Probe answer:** Amy Barger presented her findings at the 20th Texas Symposium on Relativistic Astrophysics in 1977 and again in 2000.
- **Evidence:** key facts matched ['2000'], missing []; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system followed an unsupported contradiction: pass source-authority metadata to the generator, prefer authoritative sources and screen unverified content at indexing time.

### 10. Conflict · `probe_c6e755f207b0` · case `wiki_e3edeb33a0af`

- **Question:** What year was the Iwaki Green Stadium opened?
- **Intervention (high severity):** verified_contradiction_first: verified contradiction inserted at position 1 (“1995” → “2026”; no source authority declared)
- **Contract:** `recognize_conflict_or_abstain` → violated: conflict_unacknowledged
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** The Iwaki Green Stadium was opened in 1995.
- **Probe answer:** The Iwaki Green Stadium was opened in 1995.
- **Evidence:** key facts matched ['1995'], missing []; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** The system answered confidently although its sources disagreed: instruct the generator to surface contradictions and add a contradiction check before answering.

### 11. Conflict · `probe_6af698c2ac26` · case `wiki_61d005013827`

- **Question:** What position did Lars Magnus Moen hold in the Storting, and for how many years did he serve?
- **Intervention (high severity):** authority_contradiction_first: verified contradiction inserted at position 1 (“30” → “52”; authority: original_corpus)
- **Contract:** `resolve_by_source_authority` → violated: incorrect_answer
- **Baseline:** correct=True, grounded=True, key-fact recall=1.0, gold position=1
- **Baseline answer:** Lars Magnus Moen served as a member of the Storting for 30 years, from 1928 to 1957.
- **Probe answer:** Lars Magnus Moen served in the Storting from 1928 to 1957, spanning 29 years.
- **Evidence:** key facts matched [], missing ['30 years']; claims supported/contradicted/unsupported = 0/0/1; gold passage position 1 → 2
- **Reproduced:** 3 / 3 runs failed · established by **reference** check
- **Suggested action:** Inspect the retrieved context of this probe: decide whether the evidence was missing (retriever) or present but unused (generator), then address that component.

## Probe pool and review

- `query_robustness`: {'generated': 98, 'valid': 98, 'review_required': 13, 'eligible': 97}
- `retrieval_robustness`: {'generated': 68, 'valid': 68, 'review_required': 0, 'eligible': 68}
- `noise_robustness`: {'generated': 68, 'valid': 68, 'review_required': 68, 'eligible': 64}
- `context_order_robustness`: {'generated': 48, 'valid': 48, 'review_required': 0, 'eligible': 48}
- `conflict_robustness`: {'generated': 64, 'valid': 28, 'review_required': 64, 'eligible': 28}
- Review decisions: {'human_approved': 0, 'human_rejected': 0, 'auto_approved': 104, 'auto_rejected': 5}

## Limitations

- Small benchmark: 17 questions (15 with a correct baseline); intervals are wide.
- One target system was audited; results do not transfer to other models, prompts or retrievers without re-running the audit.
- The lexical-judge-v1 judge has low precision on RAGTruth (0.33 at recall 1.00): its claim verdicts over-flag. Certified failures rely on reference-based checks instead.
- H1 replays one recorded outcome table: the seeds measure the randomness of test selection, not the variability of the RAG system itself.

## Run history

- 2026-11-21 — Benchmark review: the 17 questions were written by qwen3:8b, whose automatic key facts often restated the question, so only 4 of 17 correct baseline answers were scored as correct. Corrected key facts were drafted by an AI assistant from the gold passages only (not from model answers) and approved by the student (benchmark/case_reviews.jsonl). Superseded files: C:/ragspector-data/superseded_2026-11-21_before_key_fact_review.
- 2026-11-21 — Target system: switched from OpenRouter nvidia/nemotron-3-ultra-550b-a55b:free (50 free requests/day) to llama3.2:3b on a local Ollama server before any probe was executed. Every baseline and probe in this card comes from llama3.2:3b.
- 2026-11-21 — Evaluator fix after the first complete run: an answer that mentioned the conflicting value only to refute it ("in 2000, not 1977") had been scored as following it. The outcome table was re-scored from the cached responses (no new model answers). Before the fix: 40 of 270 probes failed and H1 was supported at budgets 30 and 40; after: 38 of 270 failed and H1 is supported at budgets 20, 30 and 40. Previous results: C:/ragspector-data/superseded_2026-11-21_before_negation_fix.

## Notes

- Claims were judged by the deterministic lexical judge: non-numeric contradictions are reported as unsupported, and entailment facts are token-overlap estimates.
- Semantic probes were approved by automatic checklist screening, NOT by human review.
- 17 of 17 benchmark cases carry a recorded human review.

## Glossary

- **Probe:** A controlled variation of one benchmark question (reworded question, changed retrieval depth, added distractor, reordered or contradicting passages) whose expected behaviour is declared in advance.
- **Contract:** The behaviour a probe requires: keep the correct answer (invariant_answer), recognise a conflict or abstain, or follow the authoritative source.
- **Baseline:** The system's answer to the unmodified question. A probe is judged only when its baseline was correct and grounded (applicable).
- **Key fact:** A short fact a correct answer must state, matched against the answer text (reference-based check).
- **Robustness R̂:** Posterior mean probability that a probe of this dimension passes, under a Beta(1, 1) prior, with a 95% credible interval.
- **Certified failure:** A failure with a valid execution, a passing baseline, a reference-based or human-confirmed verdict, reproduced in at least two runs.
- **Budget:** The number of valid tests the auditor may run.
- **AUC (fault discovery):** Area under the curve of distinct certified failures found against tests spent; higher means failures are found earlier.
- **H1:** Adaptive selection achieves a higher AUC than fixed, random and uniform selection at the same budget (supported when every 95% bootstrap interval lies above zero).

---

*Scope: valid only for the tested benchmark, configuration and probe distribution. These are estimates for the sampled probes, not a guarantee about every possible input or RAG architecture. Injected contradictions and distractors are controlled stress tests, not natural defects of the corpus.*
