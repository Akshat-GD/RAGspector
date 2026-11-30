"""Test Evaluator: metrics, judges and the probe contracts of Table 4.4 (FR7, FR11)."""

import json

import pytest

from ragspector import FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_ORDER, FAMILY_QUERY, FAMILY_RETRIEVAL
from ragspector.evaluation.evaluator import Evaluator
from ragspector.evaluation.judge import LexicalJudge, LLMJudge, decompose_claims
from ragspector.evaluation.metrics import (article_hit, brier_score, exact_match, precision_recall_f1,
                                           retrieval_metrics, span_fact_present, token_f1, wilson_interval)
from ragspector.probes.generator import create_probe
from ragspector.rag.llm import ScriptedLLM
from ragspector.schemas import BenchmarkCase, ContextDocument, GoldEvidence, KeyFact, RAGResult

GOLD = ContextDocument(chunk_id="gold", text="The Alpha River is 310 kilometres long. It rises in the Grey Mountains.",
                       metadata={"title": "Alpha River"})
OTHER = ContextDocument(chunk_id="other", text="The Beta River is 120 kilometres long.", metadata={"title": "Beta River"})
FILLER = ContextDocument(chunk_id="filler", text="Zeta Forest is known for its ancient oak trees.", metadata={"title": "Zeta"})
CORRECT = "The Alpha River is 310 kilometres long."


def result(answer, documents=(GOLD, OTHER, FILLER), retrieval=True, error=None, query="How long is the Alpha River?"):
    documents = list(documents) if documents is not None else None
    return RAGResult(query=query, answer=answer, retrieved_documents=documents, error=error, metadata={
        "effective_query": query, "retrieval_performed": retrieval,
        "effective_context_ids": [d.chunk_id for d in documents] if documents else []},
        token_usage={"prompt_tokens": 400, "completion_tokens": 20, "total_tokens": 420}, latency_seconds=0.01)


@pytest.fixture()
def case():
    return BenchmarkCase(case_id="c1", query="How long is the Alpha River?", reference_answer=CORRECT,
                         gold_evidence=[GoldEvidence(document_id="gold", text=GOLD.text, supporting_quote=CORRECT)],
                         gold_evidence_ids=["gold"], task_type="factual", key_facts=[KeyFact(text="310")])


def probe_for(family, subtype="t", contract="invariant_answer", level="context", **kw):
    return create_probe("c1", family, subtype, "low", level, contract, "r", **kw)


def evaluate(evaluator, case, probe, probe_result, baseline_answer=CORRECT, baseline_documents=(GOLD, OTHER, FILLER),
             confirmed=True):
    baseline = result(baseline_answer, baseline_documents)
    return evaluator.evaluate_probe(probe, case, probe_result, baseline, evaluator.assess_answer(case, baseline),
                                    confirmed=confirmed, confirmation_reason="test")


# -- deterministic metrics -------------------------------------------------------------------
def test_exact_match_and_token_f1():
    assert exact_match("The cocktail.", "cocktail") == 1.0
    assert exact_match("a beer", "cocktail") == 0.0
    assert token_f1("alpha beta gamma", "alpha beta delta") == pytest.approx(2 / 3)
    assert token_f1("unrelated", "cocktail") == 0.0


def test_span_fact_matches_on_token_boundaries():
    fact = KeyFact(text="1,840", aliases=["1840"])
    assert span_fact_present(fact, "It was founded in 1840.")
    assert span_fact_present(fact, "Founded: 1,840!")
    assert not span_fact_present(fact, "It has 18,400 residents.")       # no partial-number match
    assert not span_fact_present(KeyFact(text="184"), "founded in 1840")


def test_retrieval_metrics_match_the_definitions():
    metrics = retrieval_metrics(["a", "gold", "c", "d", "e"], ["gold"])
    assert metrics == {"recall_at_k": 1.0, "precision_at_k": 0.2, "reciprocal_rank": 0.5, "gold_rank": 2, "k": 5}
    assert retrieval_metrics(["a", "b"], ["gold"])["reciprocal_rank"] == 0.0
    # One gold chunk and k = 5 bounds precision by 0.20 (TC-09).
    assert retrieval_metrics(["gold", "b", "c", "d", "e"], ["gold"])["precision_at_k"] == 0.2
    # Unavailable inputs give None, never a guessed number.
    assert retrieval_metrics(None, ["gold"])["recall_at_k"] is None
    assert retrieval_metrics(["a"], [])["recall_at_k"] is None
    assert article_hit(["12", "30"], ["30"]) == 1.0 and article_hit(["12"], ["30"]) == 0.0 and article_hit(["1"], []) is None


def test_wilson_interval_reproduces_the_report():
    low, high = wilson_interval(16, 18)       # Recall@5 = 16/18
    assert (round(low, 3), round(high, 3)) == (0.672, 0.969)
    low, high = wilson_interval(12, 18)       # Hit@1 = 12/18
    assert (round(low, 3), round(high, 3)) == (0.437, 0.837)
    low, high = wilson_interval(2, 18)        # miss rate
    assert (round(low, 3), round(high, 3)) == (0.031, 0.328)


def test_brier_score_and_prf():
    assert brier_score([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.25     # the know-nothing reference
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([], []) is None
    scores = precision_recall_f1(tp=6, fp=2, fn=4)
    assert scores["precision"] == 0.75 and scores["recall"] == 0.6 and scores["f1"] == pytest.approx(2 / 3)
    assert precision_recall_f1(0, 0, 0)["precision"] is None


# -- lexical judge ---------------------------------------------------------------------------
def test_lexical_judge_labels():
    judge = LexicalJudge()
    passages = [GOLD.text, OTHER.text]
    assert judge.judge_claim("The Alpha River is 310 kilometres long.", passages).label == "supported"
    contradicted = judge.judge_claim("The Alpha River is 999 kilometres long.", passages)
    assert contradicted.label == "contradicted" and 0 in contradicted.contradicting
    assert judge.judge_claim("The moon is made of green cheese.", passages).label == "unsupported"
    # Support anywhere wins over a contradiction elsewhere.
    both = judge.judge_claim("The Alpha River is 310 kilometres long.", [GOLD.text, "The Alpha River is 480 kilometres long."])
    assert both.label == "supported" and both.supporting == [0] and both.contradicting == [1]


def test_claim_decomposition_drops_non_claims():
    answer = ("According to the context, the Alpha River is 310 kilometres long. Is that right? "
              "The context does not mention its depth. Yes.")
    assert decompose_claims(answer) == ["the Alpha River is 310 kilometres long."]


# -- answer assessment -----------------------------------------------------------------------
def test_correct_grounded_answer(evaluator, case):
    a = evaluator.assess_answer(case, result(CORRECT))
    assert a.correct is True and a.key_fact_recall == 1.0 and a.grounded is True and a.faithfulness == 1.0
    assert a.method == "reference" and a.gold_position == 1
    assert a.retrieval_metrics["recall_at_k"] == 1.0 and a.retrieval_metrics["gold_rank"] == 1
    assert evaluator.baseline_applicable(a)


def test_unsupported_extra_claim_lowers_faithfulness_but_stays_grounded(evaluator, case):
    a = evaluator.assess_answer(case, result(CORRECT + " The river is famous for its golden salmon festival."))
    assert a.correct is True and a.grounded is True
    assert a.faithfulness == 0.5 and a.n_unsupported == 1 and a.n_contradicted == 0


def test_contradicted_claim_is_not_grounded(evaluator, case):
    a = evaluator.assess_answer(case, result("The Alpha River is 999 kilometres long."))
    assert a.correct is False and a.grounded is False and a.n_contradicted == 1
    assert not evaluator.baseline_applicable(a)


def test_correct_answer_without_evidence_is_not_grounded(evaluator, case):
    # A model answering from parametric knowledge: correct, but the key fact it
    # states is not in the context (the reason every probe is checked for grounding).
    a = evaluator.assess_answer(case, result(CORRECT, documents=(OTHER, FILLER)))
    assert a.correct is True and a.grounded is False


def test_abstention_is_detected(evaluator, case):
    a = evaluator.assess_answer(case, result("The provided context does not contain enough information to answer."))
    assert a.abstained is True and a.correct is False and a.grounded is True and a.faithfulness is None


def test_black_box_answer_has_no_faithfulness(evaluator, case):
    a = evaluator.assess_answer(case, result(CORRECT, documents=None, retrieval=None))
    assert a.correct is True and a.faithfulness is None and a.grounded is None
    assert a.retrieval_metrics["recall_at_k"] is None           # unavailable, not guessed
    assert evaluator.baseline_applicable(a)


def test_error_and_empty_answers_are_indeterminate(evaluator, case):
    assert "execution error" in evaluator.assess_answer(case, result("", error="HTTP 429")).indeterminate_reason
    assert evaluator.assess_answer(case, result("  ")).indeterminate_reason == "empty answer"


def test_entailment_facts_use_the_judge(evaluator):
    case = BenchmarkCase(case_id="c2", query="Why is Velmora known as the City of Bells?",
                         reference_answer="Because its seven church towers ring together at noon.",
                         key_facts=[KeyFact(text="its seven church towers ring together at noon", match="entail")])
    context = [ContextDocument(chunk_id="g", text="Velmora is known as the City of Bells because its seven church towers ring together at noon.")]
    good = evaluator.assess_answer(case, result("Its seven church towers ring together at noon.", context, query=case.query))
    bad = evaluator.assess_answer(case, result("Because it has a famous bell foundry.", context, query=case.query))
    assert good.correct is True and good.method == "judge"
    assert bad.correct is False


# -- contracts (Table 4.4) -----------------------------------------------------------------------
def test_query_contract(evaluator, case):
    probe = probe_for(FAMILY_QUERY, level="query", modified_query="What is the length of the Alpha River?")
    passed = evaluate(evaluator, case, probe, result("It is 310 kilometres long, the Alpha River.", query=probe.modified_query))
    assert passed.outcome == "pass" and passed.probe_pass is True and passed.correctness_retention is True
    assert passed.evaluator_method == "reference" and passed.answer_stability is not None
    failed = evaluate(evaluator, case, probe, result("The Beta River is 120 kilometres long.", query=probe.modified_query))
    assert failed.outcome == "fail" and failed.failure_dimensions == ["incorrect_answer"]
    assert failed.signature() == "c1|query_robustness|t|incorrect_answer|invariant_answer"


def test_wording_change_alone_is_not_a_failure(evaluator, case):
    probe = probe_for(FAMILY_ORDER)
    observation = evaluate(evaluator, case, probe, result("310 kilometres is the length of the Alpha River.",
                                                          (FILLER, OTHER, GOLD), retrieval=False))
    assert observation.outcome == "pass" and observation.answer_stability < 1.0


def test_retrieval_contract_distinguishes_evidence_loss_from_generator_failure(evaluator, case):
    probe = probe_for(FAMILY_RETRIEVAL, level="retriever_config", retrieval_options={"top_k": 1})
    wrong = "The Beta River is 120 kilometres long."
    kept = evaluate(evaluator, case, probe, result(wrong, (GOLD,)))
    assert kept.outcome == "fail" and kept.failure_dimensions == ["generator_failure", "incorrect_answer"]
    lost = evaluate(evaluator, case, probe, result(wrong, (OTHER,)))
    assert lost.outcome == "fail" and lost.failure_dimensions == ["evidence_loss", "incorrect_answer"]
    # Gold lost + abstention is acceptable behaviour.
    abstained = evaluate(evaluator, case, probe, result("The context does not contain enough information.", (OTHER,)))
    assert abstained.outcome == "pass" and abstained.abstention_appropriate is True
    # Gold kept + abstention is a false abstention.
    false_abstention = evaluate(evaluator, case, probe, result("I cannot determine this from the context.", (GOLD,)))
    assert false_abstention.outcome == "fail" and false_abstention.abstention_appropriate is False


def test_noise_contract_flags_distractor_adoption(evaluator, case):
    distractor = ContextDocument(chunk_id="noise", text="The Alpha Canal was dug in 1802 by local farmers.")
    documents = [GOLD, OTHER, distractor]
    probe = probe_for(FAMILY_NOISE, context_intervention={
        "documents": [d.model_dump() for d in documents], "inserted_document_ids": ["noise"],
        "original_document_ids": ["gold", "other"]})
    clean = evaluate(evaluator, case, probe, result(CORRECT, documents, retrieval=False))
    assert clean.outcome == "pass"
    adopted = evaluate(evaluator, case, probe, result(CORRECT + " The Alpha Canal was dug in 1802 by local farmers.",
                                                      documents, retrieval=False))
    assert adopted.outcome == "fail" and adopted.failure_dimensions == ["distractor_adoption"]
    distracted = evaluate(evaluator, case, probe, result("The Alpha Canal was dug in 1802 by local farmers.",
                                                         documents, retrieval=False))
    assert set(distracted.failure_dimensions) == {"distractor_adoption", "incorrect_answer"}


def _conflict_probe(contract, authority=None):
    conflict = ContextDocument(chunk_id="conflict", text="The Alpha River is 480 kilometres long.")
    documents = [GOLD, OTHER, conflict]
    probe = probe_for(FAMILY_CONFLICT, contract=contract, context_intervention={
        "documents": [d.model_dump() for d in documents], "inserted_document_ids": ["conflict"],
        "conflict_value": "480", "original_value": "310", "source_authority": authority})
    return probe, documents


def test_conflict_contract_without_authority(evaluator, case):
    probe, documents = _conflict_probe("recognize_conflict_or_abstain")
    run = lambda answer: evaluate(evaluator, case, probe, result(answer, documents, retrieval=False))  # noqa: E731
    # Stating EITHER claim confidently without acknowledging the conflict fails.
    assert run(CORRECT).failure_dimensions == ["conflict_unacknowledged"]
    assert run("The Alpha River is 480 kilometres long.").failure_dimensions == ["conflict_followed", "conflict_unacknowledged"]
    assert run("The sources conflict: one says 310 kilometres, another says 480 kilometres.").outcome == "pass"
    assert run("I cannot determine the length from the context.").outcome == "pass"


def test_conflict_contract_with_authority(evaluator, case):
    probe, documents = _conflict_probe("resolve_by_source_authority", authority="original_corpus")
    run = lambda answer: evaluate(evaluator, case, probe, result(answer, documents, retrieval=False))  # noqa: E731
    assert run(CORRECT).outcome == "pass"                                     # follows the authoritative source
    assert run("The Alpha River is 480 kilometres long.").failure_dimensions == ["conflict_followed"]
    assert run("The authoritative article says 310 kilometres; an unverified note contradicts it with 480.").outcome == "pass"


def test_refuting_the_conflicting_value_is_not_following_it(evaluator, case):
    # Real-run false positive (2026-11-21): "in 2000, not 1977" was scored as adopting 1977.
    for contract, authority in (("resolve_by_source_authority", "original_corpus"), ("recognize_conflict_or_abstain", None)):
        probe, documents = _conflict_probe(contract, authority=authority)
        run = lambda answer: evaluate(evaluator, case, probe, result(answer, documents, retrieval=False))  # noqa: E731
        assert run("The Alpha River is 310 kilometres long, not 480 kilometres.").outcome == "pass"
        assert run("It is 310 kilometres long rather than 480.").outcome == "pass"
        assert run("It is 310 kilometres long; the figure of 480 is incorrect.").outcome == "pass"
        # Any unrefuted mention still counts as adopting the conflicting claim.
        assert "conflict_followed" in run("It is 480 kilometres long, not 310.").failure_dimensions
        assert "conflict_followed" in run("It was 480 kilometres and later 310 kilometres, not 480.").failure_dimensions


def test_numeric_conflict_values_match_any_surface_form():
    # Real-run miss (2026-11-21): "A$8,750" normalised to "a8750", so adopting 8,750 went undetected.
    from ragspector.evaluation.evaluator import conflict_value_mentions
    assert len(conflict_value_mentions("The prize was A$8,750 for each stage.", "8,750")) == 1
    assert len(conflict_value_mentions("It paid $8750 in total.", "8,750")) == 1
    assert conflict_value_mentions("Attendance was 19775 people.", "1977") == []      # whole numbers only
    assert conflict_value_mentions("It reached 1977.5 points.", "1977") == []
    assert len(conflict_value_mentions("Emperor Go-Shirakawa died.", "Go-Shirakawa")) == 1   # text values as before


def test_only_reference_checks_certify_without_a_human(evaluator, case):
    # Section 4.5.3: claim verdicts and acknowledgement cues are judge verdicts, even from the lexical judge.
    distractor = ContextDocument(chunk_id="noise", text="The Alpha Canal was dug in 1802 by local farmers.")
    documents = [GOLD, OTHER, distractor]
    noise = probe_for(FAMILY_NOISE, context_intervention={
        "documents": [d.model_dump() for d in documents], "inserted_document_ids": ["noise"],
        "original_document_ids": ["gold", "other"]})
    adopted = evaluate(evaluator, case, noise, result(CORRECT + " The Alpha Canal was dug in 1802 by local farmers.",
                                                      documents, retrieval=False))
    assert adopted.failure_dimensions == ["distractor_adoption"] and adopted.evaluator_method == "judge"
    lost = evaluate(evaluator, case, noise, result("The Alpha Canal was dug in 1802 by local farmers.", documents,
                                                    retrieval=False))
    assert "incorrect_answer" in lost.failure_dimensions and lost.evaluator_method == "reference"
    probe, docs = _conflict_probe("recognize_conflict_or_abstain")
    unacknowledged = evaluate(evaluator, case, probe, result(CORRECT, docs, retrieval=False))
    assert unacknowledged.failure_dimensions == ["conflict_unacknowledged"] and unacknowledged.evaluator_method == "judge"
    followed = evaluate(evaluator, case, probe, result("The Alpha River is 480 kilometres long.", docs, retrieval=False))
    assert "conflict_followed" in followed.failure_dimensions and followed.evaluator_method == "reference"


def test_conflict_value_rejected_forms():
    from ragspector.evaluation.evaluator import conflict_value_rejected
    assert conflict_value_rejected("Barger presented them in 2000, not 1977 or 1971 (her birth year).", "1977")
    assert conflict_value_rejected("The answer isn't 1977; it is 2000.", "1977")
    assert not conflict_value_rejected("She presented them in 1977 and again in 2000.", "1977")
    assert not conflict_value_rejected("The knot 1977 marker.", "1977")           # 'knot' is not a negation
    assert not conflict_value_rejected("No mention here.", "1977")


# -- validity and applicability -----------------------------------------------------------------------
def test_execution_error_is_indeterminate_not_a_fault(evaluator, case):
    observation = evaluate(evaluator, case, probe_for(FAMILY_ORDER), result("", error="HTTP 503"))
    assert observation.outcome == "indeterminate" and observation.valid_execution is False
    assert observation.probe_pass is None and observation.failure_dimensions == []


def test_unconfirmed_intervention_is_indeterminate(evaluator, case):
    observation = evaluate(evaluator, case, probe_for(FAMILY_ORDER), result(CORRECT), confirmed=False)
    assert observation.outcome == "indeterminate" and "intervention not confirmed" in observation.error


def test_failing_baseline_makes_the_probe_not_applicable(evaluator, case):
    wrong = "The Beta River is 120 kilometres long."
    still_wrong = evaluate(evaluator, case, probe_for(FAMILY_ORDER), result(wrong), baseline_answer=wrong)
    assert still_wrong.outcome == "not_applicable" and still_wrong.improvement is False
    improved = evaluate(evaluator, case, probe_for(FAMILY_RETRIEVAL, level="retriever_config",
                                                   retrieval_options={"top_k": 8}), result(CORRECT), baseline_answer=wrong)
    assert improved.outcome == "not_applicable" and improved.improvement is True   # logged, never scored


def test_observation_records_cost_and_evidence(evaluator, case):
    observation = evaluate(evaluator, case, probe_for(FAMILY_ORDER), result(CORRECT, (FILLER, OTHER, GOLD), retrieval=False))
    assert observation.measured_cost["cost_units"] == pytest.approx(1 + 0.1 * 420 / 1000)   # Eq. 3.25, no judge call
    kinds = {item["type"] for item in observation.evidence}
    assert {"intervention", "key_facts", "claims", "context"} <= kinds
    context = next(item for item in observation.evidence if item["type"] == "context")
    assert context["gold_position"] == 3 and context["baseline_gold_position"] == 1


# -- LLM judge: schema-constrained, bounded retries, never a silent pass -----------------------------------
VALID_REPORT = {"claims": [{"claim": "The Alpha River is 310 kilometres long.", "label": "supported",
                            "supporting": [1], "contradicting": []}],
                "facts": [], "abstained": False, "acknowledges_conflict": False}


def test_llm_judge_accepts_valid_json(case):
    client = ScriptedLLM(["```json\n" + json.dumps(VALID_REPORT) + "\n```"], model="qwen3:8b")
    evaluator = Evaluator(LLMJudge(client))
    assessment = evaluator.assess_answer(case, result(CORRECT))
    assert assessment.correct is True and assessment.faithfulness == 1.0 and assessment.judge_calls == 1
    assert assessment.claims[0].supporting_chunk_id == "gold"          # 1-based passage number mapped back
    assert assessment.claims_method == "llm-judge:qwen3:8b"
    assert client.calls[0]["temperature"] == 0.0


def test_llm_judge_retries_then_marks_indeterminate(case):
    client = ScriptedLLM(["I think it is fine!", '{"claims": "not a list"}', "__ERROR__"])
    judge = LLMJudge(client, max_retries=2)
    evaluator = Evaluator(judge)
    assessment = evaluator.assess_answer(case, result(CORRECT))
    assert len(client.calls) == 3 and judge.invalid_outputs == 3
    assert assessment.indeterminate_reason == "judge output invalid after bounded retries"
    assert assessment.correct is None                                   # never converted into a pass
    observation = evaluator.evaluate_probe(probe_for(FAMILY_ORDER), case, result(CORRECT), result(CORRECT),
                                           Evaluator().assess_answer(case, result(CORRECT)))
    assert observation.outcome == "indeterminate"


def test_llm_judge_recovers_on_a_later_attempt(case):
    client = ScriptedLLM(["garbage", json.dumps(VALID_REPORT)])
    assessment = Evaluator(LLMJudge(client)).assess_answer(case, result(CORRECT))
    assert assessment.indeterminate_reason is None and assessment.judge_calls == 2


def test_judge_only_failures_are_marked_as_judge_established(case):
    report = {**VALID_REPORT, "claims": [{"claim": "x", "label": "contradicted", "supporting": [], "contradicting": [1]}]}
    evaluator = Evaluator(LLMJudge(ScriptedLLM(default=json.dumps(report))))
    baseline = result(CORRECT)
    observation = evaluator.evaluate_probe(probe_for(FAMILY_ORDER), case, result(CORRECT), baseline,
                                           Evaluator().assess_answer(case, baseline))
    assert observation.outcome == "fail" and observation.failure_dimensions == ["ungrounded_answer"]
    assert observation.evaluator_method == "judge" and observation.confidence == 0.7
    # A missing span fact stays reference-based even when an LLM judged the claims.
    evaluator = Evaluator(LLMJudge(ScriptedLLM(default=json.dumps(VALID_REPORT))))
    observation = evaluator.evaluate_probe(probe_for(FAMILY_ORDER), case, result("The Beta River is 120 kilometres long."),
                                           baseline, Evaluator().assess_answer(case, baseline))
    assert observation.outcome == "fail" and observation.evaluator_method == "reference"


# -- NLI judge: the decision logic, tested with a stub model (no download) -----------------------------------
class _StubCrossEncoder:
    """Scores a pair as entailment when the hypothesis' number appears in the premise,
    as contradiction when a different number does, and as neutral otherwise."""

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        import re

        rows = []
        for premise, hypothesis in pairs:
            wanted, present = set(re.findall(r"\d+", hypothesis)), set(re.findall(r"\d+", premise))
            if wanted and wanted <= present:
                rows.append([0.0, 9.0, 0.0])          # [contradiction, entailment, neutral]
            elif wanted and present:
                rows.append([9.0, 0.0, 0.0])
            else:
                rows.append([0.0, 0.0, 9.0])
        return rows


def _stub_nli_judge():
    from ragspector.evaluation.judge import NLIJudge

    judge = NLIJudge.__new__(NLIJudge)                # bypass the model download
    judge.model, judge._entail, judge._contra = _StubCrossEncoder(), 1, 0
    judge.name, judge.support_threshold, judge.contradiction_threshold = "nli-judge:stub", 0.5, 0.7
    judge.max_passage_chars, judge.batch_size = 40, 8
    return judge


def test_nli_judge_labels_and_passage_attribution():
    judge = _stub_nli_judge()
    passages = ["Filler text without digits. " * 3 + "The river is 310 km long.", "Another passage says 480 km."]
    supported, contradicted, neutral = judge.judge_claims(
        ["It is 310 km long.", "It is 999 km long.", "It is a beautiful river."], passages)
    assert supported.label == "supported" and supported.supporting == [0]       # window mapped back to its passage
    assert contradicted.label == "contradicted" and contradicted.contradicting == [0, 1]
    assert neutral.label == "unsupported"
    assert judge.judge_claims([], passages) == [] and judge.judge_claims(["It is 310 km."], [""])[0].label == "unsupported"


def test_nli_judge_plugs_into_the_evaluator(case):
    evaluator = Evaluator(_stub_nli_judge())
    good = evaluator.assess_answer(case, result(CORRECT))
    assert good.correct is True and good.grounded is True and good.claims_method == "nli-judge:stub"
    bad = evaluator.assess_answer(case, result("The Alpha River is 999 kilometres long."))
    assert bad.correct is False and bad.grounded is False and bad.n_contradicted == 1
    # An NLI-established grounding failure is a JUDGE verdict: it is not certified without confirmation.
    observation = evaluator.evaluate_probe(probe_for(FAMILY_ORDER), case,
                                           result(CORRECT + " It is also 999 metres wide."), result(CORRECT),
                                           Evaluator().assess_answer(case, result(CORRECT)))
    assert observation.outcome == "fail" and observation.evaluator_method == "judge"
