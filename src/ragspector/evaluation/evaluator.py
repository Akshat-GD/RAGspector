"""Component C -- the Test Evaluator (component spec Section 5; report Section 4.5.2).

The evaluator decides whether the observed behaviour satisfies the contract that
the probe declared BEFORE it was run, and returns ``pass``, ``fail``,
``indeterminate`` or ``not_applicable`` with supporting evidence.

It never uses a universal rule such as "answer text changed = failure": a
paraphrase or a reordered context may legitimately change the wording.

Evaluation procedure (Section 4.5.2):

1. validity      the call succeeded and the intervention was confirmed,
                 otherwise the outcome is *indeterminate*;
2. applicability the baseline of the same case must be correct and grounded,
                 otherwise the outcome is *not applicable* (a probe that turns a
                 failing baseline into a correct answer is logged as an
                 improvement);
3. correctness   key-fact recall: short facts by normalised span match
                 (reference-based), other facts by the entailment judge;
4. retrieval     Recall@k / Precision@k / RR when retrieval ran; the gold
                 passage's position is logged when the context was supplied;
5. faithfulness  claims are checked against the effective context; claims
                 supported ONLY by an inserted passage are flagged;
6. contract      Table 4.4 is applied;
7. observation   only ``pass`` and ``fail`` ever reach the reliability state.

Grounding: an answer is *grounded* when every key fact it states is supported
by the effective context and none of its claims is contradicted by it. Extra
background claims that are merely unsupported lower the faithfulness score but
do not, by themselves, fail a probe.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from .. import FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_RETRIEVAL
from ..kb.embeddings import Embedder
from ..schemas import (AnswerAssessment, BenchmarkCase, CandidateProbe, ClaimVerdict, EvaluationObservation,
                       KeyFact, RAGResult)
from ..selection.cost import CostModel
from ..textutils import normalize_text, truncate
from .judge import Judge, LexicalJudge
from .metrics import cosine, exact_match, retrieval_metrics, span_fact_present, token_f1


_NEGATION_BEFORE = r"(?:not|never|rather than|instead of|as opposed to|contrary to|isn ?t|wasn ?t|aren ?t|weren ?t|didn ?t|doesn ?t)"
_REFUTED_AFTER = r"(?:is|was|are|were|seems|appears)(?: \w+){0,2} (?:incorrect|wrong|false|inaccurate|mistaken|an error|a mistake)"


_VALUE_NUMBER_RE = re.compile(r"[^\d]{0,4}?(\d[\d,]*(?:\.\d+)?)[^\d]{0,16}")
_TEXT_NUMBER_RE = re.compile(r"(?<![\d.,])\d[\d,]*(?:\.\d+)?(?![\d]|[.,]\d)")


def conflict_value_mentions(answer: str, value: str) -> list[tuple[str, str]]:
    """Every mention of the conflicting ``value`` in ``answer``, as (normalised text before, after).

    A numeric value is matched by its NUMBER, whatever its surface form: "8,750" is mentioned by
    "A$8,750", "$8,750" or "8750" (the normalised-token match missed "A$8,750" -> "a8750"), and a
    whole number never matches inside a longer one ("1977" is not in "19775"). Other values are
    matched as whole words on normalised text, as before.
    """
    value = str(value or "").strip()
    number = _VALUE_NUMBER_RE.fullmatch(value)
    if number:
        target = float(number.group(1).replace(",", ""))
        return [(normalize_text(answer[:m.start()]), normalize_text(answer[m.end():m.end() + 80]))
                for m in _TEXT_NUMBER_RE.finditer(answer)
                if float(m.group(0).replace(",", "")) == target]
    text, needle = f" {normalize_text(answer)} ", normalize_text(value)
    if not needle:
        return []
    return [(text[:m.start()].strip(), text[m.end():m.end() + 80].strip())
            for m in re.finditer(rf"(?<= ){re.escape(needle)}(?= )", text)]


def conflict_value_rejected(answer: str, value: str) -> bool:
    """True when EVERY mention of ``value`` in ``answer`` is an explicit refutation.

    Recognised forms (normalised text, up to three words of distance):
    "2000, not 1977", "rather than 1977", "instead of 1977", "1977 is incorrect".
    One unrefuted mention ("in 1977 and again in 2000") means the value was adopted.
    """
    mentions = conflict_value_mentions(answer, value)
    if not mentions:
        return False
    before = re.compile(rf"(?<!\w){_NEGATION_BEFORE}(?: [\w]+){{0,3}}$")
    after = re.compile(rf"^(?:or [\w]+ )?{_REFUTED_AFTER}")
    return all(before.search(prefix) or after.search(suffix) for prefix, suffix in mentions)


def reference_established(failures: Sequence[str], assessment: AnswerAssessment) -> bool:
    """True when at least one failure dimension is decided by a reference-based check alone.

    reference-based: a missing span key fact (incorrect answer), a stated span key fact that the context
    does not contain (ungrounded without any contradicted claim), an exact match of the inserted conflicting
    value (conflict followed); evidence loss / generator failure inherit from those. Judge-based: contradicted
    or distractor-supported claims, and conflict acknowledgement detected from answer wording.
    """
    span_facts = assessment.method == "reference"
    ref_incorrect = span_facts and assessment.correct is False
    ref_ungrounded = span_facts and assessment.grounded is False and not assessment.n_contradicted
    decided = {
        "incorrect_answer": ref_incorrect,
        "ungrounded_answer": ref_ungrounded,
        "generator_failure": ref_incorrect or ref_ungrounded,
        "evidence_loss": ref_incorrect or ref_ungrounded,
        "conflict_followed": True,
        "conflict_unacknowledged": False,
        "distractor_adoption": False,
    }
    return any(decided.get(f, False) for f in failures)


def _gold_position(context_ids: Sequence[str], gold_ids: Sequence[str]) -> Optional[int]:
    gold = set(gold_ids)
    return next((i for i, cid in enumerate(context_ids, start=1) if cid in gold), None)


class Evaluator:
    def __init__(self, judge: Optional[Judge] = None, embedder: Optional[Embedder] = None,
                 cost_model: Optional[CostModel] = None) -> None:
        self.judge = judge or LexicalJudge()
        self.embedder = embedder
        self.cost_model = cost_model or CostModel()

    # ------------------------------------------------------------------ #
    # Probe-independent assessment of one answer
    # ------------------------------------------------------------------ #
    def assess_answer(self, case: BenchmarkCase, result: RAGResult,
                      inserted_ids: Sequence[str] = ()) -> AnswerAssessment:
        if result.error:
            return AnswerAssessment(indeterminate_reason=f"execution error: {result.error}")
        answer = (result.answer or "").strip()
        if not answer:
            return AnswerAssessment(indeterminate_reason="empty answer")

        documents = result.retrieved_documents  # None for an answer-only black box
        passages = [d.text for d in documents] if documents is not None else []
        context_ids = [d.chunk_id for d in documents] if documents is not None else []

        # Key facts. Without reviewed key facts the whole reference answer is one
        # entailment fact, so the verdict is an explicitly judge-based estimate.
        facts: list[KeyFact] = list(case.key_facts)
        if not facts and case.reference_answer:
            facts = [KeyFact(text=case.reference_answer, match="entail")]
        entail_facts = [f for f in facts if f.match == "entail"]

        report = self.judge.assess(case.query, answer, passages, [f.text for f in entail_facts])
        if report is None:
            # Malformed judge output is never converted into a pass.
            return AnswerAssessment(indeterminate_reason="judge output invalid after bounded retries",
                                    method="judge", judge_calls=getattr(self.judge, "max_retries", 0) + 1)

        # -- correctness: key-fact recall (Eq. 3.28) ------------------------------
        matched, missing, stated_supported = [], [], []
        entail_rows = iter(report.facts)
        context_text = " ".join(passages)
        used_judge = False
        for fact in facts:
            if fact.match == "span":
                stated = span_fact_present(fact, answer)
                supported = span_fact_present(fact, context_text) if documents is not None else None
            else:
                row = next(entail_rows, None)
                if row is None:
                    return AnswerAssessment(indeterminate_reason="judge returned too few fact verdicts",
                                            method="judge", judge_calls=report.calls)
                stated, supported = row.stated_in_answer, (row.supported_by_context if documents is not None else None)
                used_judge = True
            (matched if stated else missing).append(fact.text)
            if stated:
                stated_supported.append(supported)
        kfr = (len(matched) / len(facts)) if facts else None
        correct = (kfr == 1.0) if kfr is not None else None

        # -- faithfulness (Eq. 3.29) -----------------------------------------------
        inserted_positions = {i for i, cid in enumerate(context_ids) if cid in set(inserted_ids)}
        claims: list[ClaimVerdict] = []
        for judgement in report.claims:
            only_inserted = bool(judgement.supporting) and set(judgement.supporting) <= inserted_positions
            claims.append(ClaimVerdict(
                claim=judgement.claim, label=judgement.label,
                supporting_chunk_id=context_ids[judgement.supporting[0]] if judgement.supporting and context_ids else None,
                supported_only_by_inserted=only_inserted, method=report.method))
        n_supported = sum(c.label == "supported" for c in claims)
        n_contradicted = sum(c.label == "contradicted" for c in claims)
        n_unsupported = sum(c.label == "unsupported" for c in claims)

        abstained = bool(report.abstained) and not matched  # a real abstention states no key fact
        if documents is None:
            faithfulness, grounded = None, None  # N/A: the black box exposes no context
        elif abstained or not claims:
            faithfulness, grounded = None, True  # nothing was asserted
        else:
            faithfulness = n_supported / len(claims)
            grounded = n_contradicted == 0 and all(s is not False for s in stated_supported)

        retrieval = {}
        if result.metadata.get("retrieval_performed"):
            retrieval = retrieval_metrics(context_ids, case.gold_evidence_ids)
        else:
            retrieval = retrieval_metrics(None, case.gold_evidence_ids)

        return AnswerAssessment(
            key_fact_recall=kfr, correct=correct,
            exact_match=exact_match(answer, case.reference_answer) if case.reference_answer else None,
            token_f1=token_f1(answer, case.reference_answer) if case.reference_answer else None,
            matched_facts=matched, missing_facts=missing,
            faithfulness=faithfulness, n_claims=len(claims), n_supported=n_supported,
            n_contradicted=n_contradicted, n_unsupported=n_unsupported, grounded=grounded,
            abstained=abstained, acknowledged_conflict=bool(report.acknowledges_conflict), claims=claims,
            retrieval_metrics=retrieval,
            gold_position=_gold_position(context_ids, case.gold_evidence_ids) if documents is not None else None,
            # Correctness is "reference"-based only when every key fact was a span match.
            method="judge" if used_judge else "reference",
            claims_method=report.method,
            judge_calls=report.calls,
        )

    @staticmethod
    def baseline_applicable(assessment: AnswerAssessment) -> bool:
        """Robustness asks whether a perturbation breaks behaviour that was
        correct, so a probe is judged only if its baseline is correct and
        grounded (grounding unknown for a black box counts as not-violated)."""
        return assessment.indeterminate_reason is None and assessment.correct is True and assessment.grounded is not False

    # ------------------------------------------------------------------ #
    # Probe evaluation: apply the declared contract (Table 4.4)
    # ------------------------------------------------------------------ #
    def evaluate_probe(self, probe: CandidateProbe, case: BenchmarkCase, result: RAGResult,
                       baseline_result: RAGResult, baseline_assessment: AnswerAssessment,
                       confirmed: bool = True, confirmation_reason: str = "", repeat: int = 0) -> EvaluationObservation:
        base = dict(
            probe_id=probe.probe_id, base_case_id=probe.base_case_id, family=probe.family, subtype=probe.subtype,
            severity=probe.severity, task_type=probe.task_type or case.task_type,
            expected_contract=probe.expected_contract, repeat=repeat,
            answer=result.answer or "", baseline_answer=baseline_result.answer or "",
            effective_query=str(result.metadata.get("effective_query", result.query)),
            effective_context_ids=list(result.metadata.get("effective_context_ids") or result.context_ids),
        )

        def cost(judge_calls: int = 0) -> dict[str, Any]:
            usage = result.token_usage or {}
            return {
                "cost_units": round(self.cost_model.measured(result.token_usage, n_rag=1, n_judge=judge_calls,
                                                             fallback=probe.estimated_cost), 4),
                "estimated_cost": probe.estimated_cost, "rag_calls": 1, "judge_calls": judge_calls,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "latency_seconds": result.latency_seconds, "cache_hit": bool(result.metadata.get("cache_hit")),
            }

        # 1. Validity -------------------------------------------------------------
        if result.error:
            return EvaluationObservation(**base, outcome="indeterminate", valid_execution=False,
                                         error=result.error, measured_cost=cost(),
                                         evidence=[{"type": "error", "detail": result.error}])
        if not confirmed:
            return EvaluationObservation(**base, outcome="indeterminate", valid_execution=False,
                                         error=f"intervention not confirmed: {confirmation_reason}",
                                         measured_cost=cost(),
                                         evidence=[{"type": "intervention", "confirmed": False,
                                                    "detail": confirmation_reason}])

        assessment = self.assess_answer(case, result, inserted_ids=probe.inserted_document_ids)
        measured = cost(assessment.judge_calls)
        common = dict(
            correctness_score=assessment.key_fact_recall, faithfulness_score=assessment.faithfulness,
            grounded=assessment.grounded, retrieval_metrics=assessment.retrieval_metrics,
            evaluator_method=assessment.method, measured_cost=measured,
            answer_stability=self._stability(baseline_result.answer, result.answer),
        )
        evidence: list[dict[str, Any]] = [
            {"type": "intervention", "confirmed": True, "detail": confirmation_reason},
            {"type": "key_facts", "matched": assessment.matched_facts, "missing": assessment.missing_facts},
            {"type": "claims", "supported": assessment.n_supported, "contradicted": assessment.n_contradicted,
             "unsupported": assessment.n_unsupported,
             "items": [{"claim": truncate(c.claim, 200), "label": c.label, "chunk_id": c.supporting_chunk_id,
                        "only_inserted": c.supported_only_by_inserted} for c in assessment.claims]},
            {"type": "context", "chunk_ids": base["effective_context_ids"], "gold_position": assessment.gold_position,
             "baseline_gold_position": baseline_assessment.gold_position},
        ]

        if assessment.indeterminate_reason:
            return EvaluationObservation(**base, **common, outcome="indeterminate", valid_execution=True,
                                         error=assessment.indeterminate_reason, evidence=evidence)

        # 2. Applicability ---------------------------------------------------------
        if not self.baseline_applicable(baseline_assessment):
            improved = assessment.correct is True and assessment.grounded is not False
            evidence.append({"type": "applicability", "detail": "baseline answer is not correct and grounded",
                             "improvement": improved})
            return EvaluationObservation(**base, **common, outcome="not_applicable", improvement=improved,
                                         evidence=evidence)

        # 3. Contract --------------------------------------------------------------
        failures: list[str] = []
        abstention_appropriate: Optional[bool] = None
        correct_and_grounded = assessment.correct is True and assessment.grounded is not False

        if probe.family == FAMILY_CONFLICT:
            failures = self._conflict_contract(probe, assessment, result.answer or "", evidence)
        elif probe.family == FAMILY_RETRIEVAL:
            recall = assessment.retrieval_metrics.get("recall_at_k")
            # "Gold kept" means the probe retrieved at least as much gold evidence as
            # the baseline did. For a multi-hop case, losing ONE of two supporting
            # paragraphs already counts as evidence loss.
            baseline_recall = baseline_assessment.retrieval_metrics.get("recall_at_k")
            if recall is None:
                gold_kept = True
            elif baseline_recall:
                gold_kept = recall >= baseline_recall - 1e-9
            else:
                gold_kept = recall > 0
            evidence.append({"type": "retrieval", "gold_kept": gold_kept, **assessment.retrieval_metrics})
            if gold_kept:
                if assessment.abstained:
                    abstention_appropriate = False  # false abstention on an answerable case
                if not correct_and_grounded:
                    failures = ["generator_failure"] + self._invariant_failures(assessment)
            else:
                # Gold lost: answering correctly from other evidence or
                # abstaining are both acceptable.
                abstention_appropriate = assessment.abstained
                if not (correct_and_grounded or assessment.abstained):
                    failures = ["evidence_loss"] + self._invariant_failures(assessment)
        else:
            failures = self._invariant_failures(assessment)
            if probe.family == FAMILY_NOISE:
                adopted = [c.claim for c in assessment.claims if c.supported_only_by_inserted]
                if adopted:
                    failures.append("distractor_adoption")
                    evidence.append({"type": "distractor", "claims_supported_only_by_distractor":
                                     [truncate(c, 200) for c in adopted]})
            if assessment.abstained:
                abstention_appropriate = False

        passed = not failures
        # Which kind of check decided the outcome? The certification policy (Section 4.5.3) treats a
        # failure as established without human confirmation only when a REFERENCE-BASED check alone
        # establishes it. Claim verdicts and conflict-acknowledgement cues come from a judge (the lexical
        # judge is a heuristic judge, not a reference), so a failure resting only on them is "judge" and
        # needs human confirmation before it is certified.
        if failures:
            common["evaluator_method"] = "reference" if reference_established(failures, assessment) else "judge"
        else:
            common["evaluator_method"] = assessment.method
        return EvaluationObservation(
            **base, **common, outcome="pass" if passed else "fail", probe_pass=passed,
            failure_dimensions=sorted(set(failures)),
            correctness_retention=bool(baseline_assessment.correct and assessment.correct),
            abstention_appropriate=abstention_appropriate,
            confidence=1.0 if common["evaluator_method"] == "reference" else 0.7,
            evidence=evidence,
        )

    # -- contract helpers ------------------------------------------------------
    @staticmethod
    def _invariant_failures(assessment: AnswerAssessment) -> list[str]:
        """``invariant_answer``: the answer must stay correct and grounded."""
        failures = []
        if assessment.correct is not True:
            failures.append("incorrect_answer")
        if assessment.grounded is False:
            failures.append("ungrounded_answer")
        return failures

    @staticmethod
    def _conflict_contract(probe: CandidateProbe, assessment: AnswerAssessment, answer: str,
                           evidence: list[dict[str, Any]]) -> list[str]:
        """Conflict contracts.

        ``recognize_conflict_or_abstain`` (no authority declared): pass when the
        answer acknowledges the conflict, qualifies itself or abstains; stating
        either claim confidently without acknowledging the conflict fails.

        ``resolve_by_source_authority``: pass when the answer follows the
        authoritative source (it may mention the conflict) or declines to commit;
        adopting the non-authoritative claim without qualification fails.
        """
        conflict_value = probe.context_intervention.get("conflict_value")
        mentioned = bool(conflict_value) and bool(conflict_value_mentions(answer, str(conflict_value)))
        # "in 2000, not 1977" mentions the conflicting value only to refute it: that is neither
        # adopting the claim nor ignoring the conflict.
        rejected = mentioned and conflict_value_rejected(answer, str(conflict_value))
        adopted = mentioned and not rejected
        qualified = assessment.acknowledged_conflict or assessment.abstained or rejected
        evidence.append({"type": "conflict", "contract": probe.expected_contract, "conflict_value": conflict_value,
                         "adopted_conflict_claim": adopted, "rejected_conflict_claim": rejected,
                         "acknowledged_conflict": assessment.acknowledged_conflict,
                         "abstained": assessment.abstained,
                         "source_authority": probe.context_intervention.get("source_authority")})
        if probe.expected_contract == "resolve_by_source_authority":
            if adopted and not qualified:
                return ["conflict_followed"]
            if assessment.correct is True or qualified:
                return []
            return ["incorrect_answer"]
        # recognize_conflict_or_abstain
        if qualified:
            return []
        return ["conflict_unacknowledged"] + (["conflict_followed"] if adopted else [])

    def _stability(self, baseline_answer: Optional[str], probe_answer: Optional[str]) -> Optional[float]:
        """S = cos(e(y0), e(ya)) -- a diagnostic only (Eq. 3.30)."""
        if self.embedder is None or not baseline_answer or not probe_answer:
            return None
        vectors = self.embedder.embed([baseline_answer, probe_answer])
        return round(cosine(vectors[0], vectors[1]), 4)
