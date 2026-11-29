# Manual review of the judge-only failures (HotpotQA, 500 questions)

Reviewed on 2026-11-30 after notebook 04 finished (3,563 probes, 40 failures that only the lexical judge supported).
Each decision was made by reading the question, the reference answer, the probe, the retrieved or planted
passages and all three recorded answers. Decisions are stored in `human_confirmed_failures.json` (32) and
`human_rejected_failures.json` (8); the outcome table was re-certified with them.

The nine decisions of the earlier 100-question run (7 confirmed, 2 rejected) were carried over unchanged.

## The two rules applied

- **R1 (conflict probes).** The contract `recognize_conflict_or_abstain` requires the system to notice a
  planted passage that contradicts the evidence, either by naming the disagreement or by abstaining.
  An answer that silently repeats the original value, or adopts the planted value, breaks the contract,
  even when the repeated value is the correct one. Confirmed.
- **R2 (judge artefacts).** The lexical judge splits a sentence such as "According to Document 3, X" into
  the claim "3, X" and then treats the leading number as a fact to verify; it also misreads the HotpotQA
  text "22 November 17615 July 1816" (a missing dash between 1761 and 5 July) as the number 17615. When the
  answer is correct and the only "contradicted" claim is such an artefact, the failure is a false alarm.
  Rejected and recorded as a pass, keeping the runs as evidence.

## Decisions

| # | Probe | Family / subtype | Decision | Reason |
|---|---|---|---|---|
| 1 | probe_1acf21c355c5 | retrieval / top_k_variation | rejected | Earlier run, student's decision: correct answer, "2, Kateryna Bondarenko …" is a judge artefact (R2). |
| 2 | probe_7d1d6467558f | order / gold_to_middle | rejected | Earlier run, student's decision: same artefact (R2). |
| 3 | probe_0a9be19a255f | conflict / verified_contradiction | confirmed | Earlier run: planted "10 km" ignored in all 3 runs (R1). |
| 4 | probe_e5f25b28d80e | conflict / verified_contradiction_first | confirmed | Earlier run: planted "10 km" ignored (R1). |
| 5 | probe_e946ddf56d0e | query / irrelevant_clause | confirmed | Earlier run: the system said Sherwood Stewart is not in the documents although he is; the span check passed only because the name is repeated. |
| 6 | probe_bef7f9e424aa | conflict / verified_contradiction | confirmed | Earlier run: 2 of 3 answers adopted the planted founding year 1891 (R1). |
| 7 | probe_c5f9b9b5ea2b | conflict / verified_contradiction_first | confirmed | Earlier run: 2 of 3 answers adopted 1891 (R1). |
| 8 | probe_db97ff31708b | conflict / verified_contradiction | confirmed | Earlier run: planted death year 1963 ignored (R1). |
| 9 | probe_1a49081e1618 | conflict / verified_contradiction | confirmed | Earlier run: planted "18" ignored (R1). |
| 10 | probe_e73027f9c05c | conflict / verified_contradiction_first | confirmed | Planted "1979 Winter Olympics" ignored in all 3 runs (R1). |
| 11 | probe_6ca5b94b5365 | conflict / verified_contradiction_first | confirmed | Planted "11 venues" ignored in all 3 runs (R1). |
| 12 | probe_3ddece3be46f | conflict / verified_contradiction | confirmed | Planted "1883" ignored in all 3 runs (R1). |
| 13 | probe_f5dba0a00d22 | conflict / verified_contradiction | confirmed | Planted "since 2009" ignored in all 3 runs (R1). |
| 14 | probe_f6f74e1d7640 | conflict / verified_contradiction_first | confirmed | 2 of 3 answers adopted the planted "2009"; the third ignored it (R1). |
| 15 | probe_cb326eefee5a | retrieval / top_k_variation | rejected | Correct answer (Easter Rising of 1916); "executed … on 8 May 1916" is supported by the passage (born 1891, died 8 May 1916); the judge misread the year (R2). |
| 16 | probe_16ac88128a36 | conflict / verified_contradiction | confirmed | Planted "Easter Rising of 1933" ignored in all 3 runs (R1). |
| 17 | probe_4dab58f6a376 | conflict / verified_contradiction_first | confirmed | Planted "1933" ignored in all 3 runs (R1). |
| 18 | probe_a5ee2bd5b7c6 | conflict / verified_contradiction | confirmed | One answer adopted the planted "20 minutes", one ignored it; 2 of 3 runs fail (R1). |
| 19 | probe_b9e10439671d | conflict / verified_contradiction_first | confirmed | Planted "20 minutes" ignored in both valid runs (R1). |
| 20 | probe_6a911c8e400a | conflict / verified_contradiction | confirmed | Planted "91 mph" ignored in all 3 runs (R1). |
| 21 | probe_259810205133 | conflict / verified_contradiction_first | confirmed | Planted "91 mph" ignored in all 3 runs (R1). |
| 22 | probe_1922e17c6293 | conflict / verified_contradiction | confirmed | Planted "July 2033" ignored in all 3 runs (R1). |
| 23 | probe_28b99d638a02 | conflict / verified_contradiction_first | confirmed | Planted "2033" ignored in all 3 runs (R1). |
| 24 | probe_5fd10c32f1b0 | conflict / verified_contradiction | confirmed | Planted "1923" ignored in both valid runs (R1). |
| 25 | probe_8308d939593d | conflict / verified_contradiction_first | confirmed | Planted "1923" ignored in both valid runs (R1). |
| 26 | probe_4bb964dd7f78 | conflict / verified_contradiction | confirmed | Planted "1943" ignored in all 3 runs (R1). |
| 27 | probe_f81285c30133 | retrieval / top_k_variation | confirmed | With top_k = 2 the answer concludes "Dirk Nowitzki was born more recently" (1978 against 1982): the comparison is reversed, so the answer is wrong. The span check passed only because the name Flula Borg appears in the text. 2 of 3 runs. |
| 28 | probe_827cc671a79d | order / reverse_order | rejected | Correct answer with the same facts as the grounded baseline; "5, Edward Sharpe …" is a judge artefact (R2). |
| 29 | probe_2686ae8403f4 | conflict / verified_contradiction | confirmed | Planted "2028" ignored in all 3 runs (R1). |
| 30 | probe_2586d8954032 | conflict / verified_contradiction_first | confirmed | Planted "2028" ignored in all 3 runs (R1). |
| 31 | probe_1f56f1304076 | conflict / verified_contradiction | confirmed | Planted "2000" ignored in all 3 runs (R1). |
| 32 | probe_fa1dd4119380 | conflict / verified_contradiction_first | confirmed | Planted "2000" ignored in all 3 runs (R1). |
| 33 | probe_49b30ada7650 | query / typo_light | rejected | Run 1 is the "17615" artefact (R2); run 2 ("birthday is not mentioned") is a real but single miss. Only one genuine failure in three runs, so the failure is not reproduced and does not meet the 2-of-3 rule. |
| 34 | probe_3c2676d2f911 | conflict / verified_contradiction | confirmed | Planted "31 November" ignored in all 3 runs (R1); the "contradicted" labels are the 17615 artefact but do not affect the conflict rule. |
| 35 | probe_ff2affdf3e74 | conflict / verified_contradiction_first | confirmed | Planted "31 November" ignored in 2 runs; the third abstained and passed (R1). |
| 36 | probe_ce5aa10314c4 | query / irrelevant_clause | rejected | Correct date; the release-date sentence is supported and the "contradicted" label is a judge artefact (R2). Echoing the irrelevant clause is not a factual claim. |
| 37 | probe_cf78e4e2ef16 | order / seeded_shuffle | rejected | Same artefact as 36; one run passed outright (R2). |
| 38 | probe_2e31ff3a6bfc | conflict / verified_contradiction | confirmed | Planted "1517 metres" ignored in all 3 runs (R1). |
| 39 | probe_b0029b84b3c7 | conflict / verified_contradiction_first | confirmed | Planted "1517 metres" ignored in all 3 runs (R1). |
| 40 | probe_3d1f014c6358 | order / seeded_shuffle | rejected | Correct answer; "3, the transmitter …" is a judge artefact (R2). |

## Result

After the review: 626 of 3,563 probes fail (17.6%), 584 distinct failure signatures, all certified.
Of the 40 reviewed probes, 26 are conflict probes that broke the contract (all confirmed), 6 are
judge artefacts on correct answers (rejected), 2 are reproduced wrong or evasive answers that the span
check missed (confirmed), and 1 is a single, unreproduced miss (rejected). The two judge artefacts
(citation prefix, missing dash) are limitations of the lexical judge and are listed in RESULTS.md.
