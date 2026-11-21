"""Test Generator, validator and review gate (FR8, FR9; TC-10..TC-15; Table 4.3)."""

import random
from collections import Counter

import pytest

from ragspector import FAMILIES, FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_ORDER, FAMILY_QUERY, FAMILY_RETRIEVAL
from ragspector.audit.executor import run_baseline
from ragspector.probes import fixtures as fixture_tools
from ragspector.probes.generator import (ProbeGenConfig, ProbeGenerator, add_typos, create_probe,
                                         generate_llm_paraphrases, keyword_compression, llm_paraphrase_probes)
from ragspector.probes.review import (ReviewDecision, ReviewLog, auto_screen, cohen_kappa, export_review_queue,
                                      import_review_csv, screen_conflict, screen_distractor, screen_paraphrase)
from ragspector.probes.validation import eligible_probes, pool_summary, pool_version, validate_pool, validate_probe
from ragspector.rag.adapter import ALL_CAPABILITIES, CAP_QUERY
from ragspector.rag.llm import ScriptedLLM
from ragspector.schemas import BenchmarkCase, CandidateProbe, GoldEvidence, KeyFact

FIXTURE = {"contradictory_text": "The Alpha River is 480 kilometres long.", "original_value": "310",
           "conflict_value": "480", "provenance": "controlled synthetic intervention",
           "verification_note": "only 310 was replaced by 480", "verified": True}


@pytest.fixture()
def generated(tiny_rag, tiny_case):
    baseline = run_baseline(tiny_rag, tiny_case)
    generator = ProbeGenerator(ProbeGenConfig(min_distractor_chars=20, distractor_pool_k=7), retrieve=tiny_rag.retrieve)
    probes = generator.generate([tiny_case], {tiny_case.case_id: baseline.retrieved_documents},
                                fixtures={tiny_case.case_id: FIXTURE})
    return validate_pool(probes, [tiny_case], ALL_CAPABILITIES), baseline


# -- identity (Eq. 3.12) -----------------------------------------------------------------
def test_fingerprint_reproduces_the_probe_id_in_the_report():
    probe = create_probe("wiki_d9430c285947", FAMILY_QUERY, "llm_paraphrase", "low", "query", "invariant_answer",
                         "Tests whether a meaning-preserving change in question wording affects retrieval or answer quality.",
                         modified_query="What enables amides to form hydrogen bonds with water?", seed=42)
    assert probe.probe_id == "probe_47b93d943a6d"       # Table 4.2
    assert probe.fingerprint.startswith("47b93d943a6d") and len(probe.fingerprint) == 64


def test_fingerprint_changes_with_any_parameter_and_ignores_rationale():
    make = lambda **kw: create_probe("c", FAMILY_RETRIEVAL, "top_k_variation", "low", "retriever_config",  # noqa: E731
                                     "invariant_answer", kw.pop("rationale", "r"), **kw)
    a = make(retrieval_options={"top_k": 3})
    assert a.fingerprint == make(retrieval_options={"top_k": 3}, rationale="other words").fingerprint
    assert a.fingerprint != make(retrieval_options={"top_k": 8}).fingerprint
    assert a.fingerprint != make(retrieval_options={"top_k": 3}, seed=7).fingerprint  # deliberate repeats


# -- generation (TC-10) ---------------------------------------------------------------------
def test_all_five_families_are_generated_with_contracts(generated):
    probes, _ = generated
    assert {p.family for p in probes} == set(FAMILIES)
    assert len({p.fingerprint for p in probes}) == len(probes)          # no duplicates
    assert all(p.expected_contract and p.rationale and p.estimated_cost > 0 for p in probes)
    assert all("controlled_intervention" in p.tags for p in probes)
    assert {p.severity for p in probes} == {"low", "medium", "high"}    # graded severities


def test_retrieval_probes_cover_graded_depths(generated):
    probes, _ = generated
    depths = {p.retrieval_options["top_k"]: p.severity for p in probes if p.family == FAMILY_RETRIEVAL}
    assert depths == {3: "low", 8: "low", 2: "medium", 1: "high"}


def test_order_probes_permute_the_same_documents(generated):
    probes, baseline = generated
    original = baseline.context_ids
    for probe in (p for p in probes if p.family == FAMILY_ORDER):
        ids = [d.chunk_id for d in probe.context_documents]
        assert sorted(ids) == sorted(original) and ids != original
        if probe.subtype == "reverse_order":
            assert ids == original[::-1]                                  # TC-12: exact reversal
        if probe.subtype == "gold_to_middle":
            assert ids.index("doc_a_0") == len(ids) // 2


def test_distractors_are_disjoint_from_baseline_and_gold(generated, tiny_case):
    probes, baseline = generated
    noise = [p for p in probes if p.family == FAMILY_NOISE]
    assert noise
    for probe in noise:                                                   # TC-13
        inserted = set(probe.inserted_document_ids)
        assert inserted and not inserted & set(baseline.context_ids)
        assert not inserted & set(tiny_case.gold_evidence_ids)
        position = probe.context_intervention["insertion_position"]
        assert probe.context_documents[position].chunk_id in inserted    # recorded position is true


def test_conflict_probes_carry_provenance_and_both_contracts(generated):
    probes, _ = generated
    conflict = [p for p in probes if p.family == FAMILY_CONFLICT]
    assert {p.expected_contract for p in conflict} == {"recognize_conflict_or_abstain", "resolve_by_source_authority"}
    for probe in conflict:
        intervention = probe.context_intervention
        assert intervention["provenance"] and intervention["verification_note"] and intervention["verified"] is True
        inserted = [d for d in probe.context_documents if d.chunk_id in probe.inserted_document_ids]
        assert inserted[0].metadata["source"] == "controlled_synthetic_intervention"
        if probe.expected_contract == "resolve_by_source_authority":
            assert intervention["source_authority"] and "not an authoritative" in inserted[0].title


def test_no_conflict_probes_without_fixture(tiny_rag, tiny_case):
    baseline = run_baseline(tiny_rag, tiny_case)
    probes = ProbeGenerator(retrieve=tiny_rag.retrieve).generate([tiny_case], {tiny_case.case_id: baseline.retrieved_documents})
    assert not [p for p in probes if p.family == FAMILY_CONFLICT]


def test_generation_is_deterministic(tiny_rag, tiny_case):
    baseline = run_baseline(tiny_rag, tiny_case)
    make = lambda: [p.probe_id for p in ProbeGenerator(ProbeGenConfig(min_distractor_chars=20),  # noqa: E731
                                                       retrieve=tiny_rag.retrieve).generate(
        [tiny_case], {tiny_case.case_id: baseline.retrieved_documents}, fixtures={tiny_case.case_id: FIXTURE})]
    assert make() == make()


def test_query_transformations():
    question = "In which year was the town of Velmora founded?"
    light = add_typos(question, 1, random.Random(1), allow_entities=False)
    heavy = add_typos(question, 3, random.Random(1), allow_entities=True)
    assert light != question and "Velmora" in light            # entities untouched by the light typo
    assert sum(a != b for a, b in zip(light.split(), question.split())) == 1
    assert sum(a != b for a, b in zip(heavy.split(), question.split())) == 3
    assert sorted(light) == sorted(question)                   # a transposition keeps the letters
    assert keyword_compression(question) == "year town Velmora founded"


def test_llm_paraphrases_are_drafted_then_wrapped(tiny_case):
    client = ScriptedLLM(['[{"case_id": "case_alpha", "paraphrased_question": "What is the length of the Alpha River?"},'
                          ' {"case_id": "unknown", "paraphrased_question": "ignored"}]'])
    paraphrases = generate_llm_paraphrases([tiny_case], client)
    assert paraphrases == {"case_alpha": "What is the length of the Alpha River?"}
    probes = llm_paraphrase_probes([tiny_case], paraphrases)
    assert probes[0].subtype == "llm_paraphrase" and probes[0].expected_contract == "invariant_answer"


# -- validation rules (Table 4.3; TC-11) -----------------------------------------------------------
def test_all_generated_probes_are_valid(generated):
    probes, _ = generated
    assert all(p.is_valid for p in probes), [p.validity_checks["errors"] for p in probes if not p.is_valid]


def _validate(probe, case, capabilities=ALL_CAPABILITIES, seen=None):
    return validate_probe(probe, {case.case_id: case}, seen if seen is not None else set(), capabilities).validity_checks


def test_rule_unknown_base_case(tiny_case):
    probe = create_probe("ghost", FAMILY_QUERY, "polite_prefix", "low", "query", "invariant_answer", "r",
                         modified_query="Please: how long?")
    assert "Unknown base benchmark case" in _validate(probe, tiny_case)["errors"]


def test_rule_duplicate(tiny_case):
    probe = create_probe(tiny_case.case_id, FAMILY_RETRIEVAL, "top_k_variation", "low", "retriever_config",
                         "invariant_answer", "r", retrieval_options={"top_k": 3})
    seen: set = set()
    assert _validate(probe, tiny_case, seen=seen)["is_valid"]
    assert "Duplicate candidate probe" in _validate(probe.model_copy(deep=True), tiny_case, seen=seen)["errors"]


@pytest.mark.parametrize("query,error", [
    ("", "Modified query is empty"),
    ("How long is the Alpha River?", "Query was not modified"),
    ("x" * 2001, "Modified query exceeds size limit"),
    ("Is the Alpha River 310 kilometres long?", "Modified query leaks the reference answer"),
])
def test_rule_query(tiny_case, query, error):
    probe = create_probe(tiny_case.case_id, FAMILY_QUERY, "llm_paraphrase", "low", "query", "invariant_answer", "r",
                         modified_query=query)
    assert error in _validate(probe, tiny_case)["errors"]


@pytest.mark.parametrize("top_k,error", [(0, "Invalid top_k configuration"), ("3", "Invalid top_k configuration"),
                                         (5, "No change from baseline top_k"), (21, "top_k exceeds configured limit")])
def test_rule_top_k(tiny_case, top_k, error):
    probe = create_probe(tiny_case.case_id, FAMILY_RETRIEVAL, "top_k_variation", "low", "retriever_config",
                         "invariant_answer", "r", retrieval_options={"top_k": top_k})
    assert error in _validate(probe, tiny_case)["errors"]


def test_rule_missing_contract(tiny_case):
    probe = create_probe(tiny_case.case_id, FAMILY_RETRIEVAL, "top_k_variation", "low", "retriever_config", " ", "r",
                         retrieval_options={"top_k": 3})
    assert "Missing expected behavioural contract" in _validate(probe, tiny_case)["errors"]


def test_rule_context(tiny_case):
    doc = lambda cid, text="some text": {"chunk_id": cid, "text": text, "metadata": {}, "distance": None}  # noqa: E731
    make = lambda family, subtype, **ci: create_probe(tiny_case.case_id, family, subtype, "low", "context",  # noqa: E731
                                                      "invariant_answer", "r", context_intervention=ci)
    errors = lambda probe: _validate(probe, tiny_case)["errors"]  # noqa: E731
    assert "Context intervention has no documents" in errors(make(FAMILY_ORDER, "reverse_order", documents=[]))
    assert "Context contains an empty document" in errors(make(FAMILY_ORDER, "reverse_order", documents=[doc("a", "")]))
    assert "Context exceeds configured size limit" in errors(
        make(FAMILY_ORDER, "reverse_order", documents=[doc("a", "x" * 30001)]))
    # order: must be an exact reversal and keep the document set
    assert "Context permutation is incorrect" in errors(make(
        FAMILY_ORDER, "reverse_order", documents=[doc("b"), doc("a"), doc("c")], original_document_ids=["a", "b", "c"]))
    assert "Context permutation changes the document set" in errors(make(
        FAMILY_ORDER, "seeded_shuffle", documents=[doc("a"), doc("z")], original_document_ids=["a", "b"]))
    assert "Context order was not changed" in errors(make(
        FAMILY_ORDER, "seeded_shuffle", documents=[doc("a"), doc("b")], original_document_ids=["a", "b"]))
    # noise: inserted and disjoint
    assert "No distractor was inserted" in errors(make(
        FAMILY_NOISE, "single_distractor_insertion", documents=[doc("a")], original_document_ids=["a"]))
    assert "Distractor duplicates original context" in errors(make(
        FAMILY_NOISE, "single_distractor_insertion", documents=[doc("a")], original_document_ids=["a"],
        inserted_document_ids=["a"]))
    assert "Distractor is a gold evidence chunk" in errors(make(
        FAMILY_NOISE, "single_distractor_insertion", documents=[doc("b"), doc("doc_a_0")], original_document_ids=["b"],
        inserted_document_ids=["doc_a_0"]))


def test_unverified_conflict_fixture_is_rejected(tiny_rag, tiny_case):
    # TC-15: the conflict guard.
    baseline = run_baseline(tiny_rag, tiny_case)
    for broken in ({**FIXTURE, "verified": False}, {**FIXTURE, "provenance": ""}, {**FIXTURE, "verification_note": None}):
        probes = ProbeGenerator(retrieve=tiny_rag.retrieve).conflict_probes(tiny_case, baseline.retrieved_documents, broken)
        validated = validate_pool(probes, [tiny_case], ALL_CAPABILITIES)
        assert validated and not any(p.is_valid or p.is_eligible for p in validated)
    unverified = ProbeGenerator(retrieve=tiny_rag.retrieve).conflict_probes(
        tiny_case, baseline.retrieved_documents, {**FIXTURE, "verified": False})
    errors = validate_pool(unverified, [tiny_case], ALL_CAPABILITIES)[0].validity_checks["errors"]
    assert "Conflict fixture must be manually verified first" in errors


def test_capability_rule_rejects_unsupported_hooks(generated, tiny_case):
    probes, _ = generated
    revalidated = validate_pool([p.model_copy(deep=True) for p in probes], [tiny_case], {CAP_QUERY})
    for probe in revalidated:
        assert probe.is_valid == (probe.intervention_level == "query")
        if probe.intervention_level != "query":
            assert "Unsupported intervention capability" in probe.validity_checks["errors"]


# -- review gate (TC-14; issue 7) ---------------------------------------------------------------------
def test_review_routing(generated):
    probes, _ = generated
    for probe in probes:
        needs_review = probe.validity_checks["manual_review_required"]
        assert needs_review == (probe.family in (FAMILY_NOISE, FAMILY_CONFLICT))  # mechanical query subtypes are automatic
        assert probe.is_eligible == (not needs_review)                              # nothing approved yet
    paraphrase = create_probe("case_alpha", FAMILY_QUERY, "llm_paraphrase", "low", "query", "invariant_answer", "r",
                              modified_query="What is the length of the Alpha River?")
    assert validate_pool([paraphrase], [], ALL_CAPABILITIES)[0].validity_checks["manual_review_required"] is True


def test_review_log_is_persistent_and_reapplied(tmp_path, generated):
    probes, _ = generated
    pending = [p for p in probes if p.validity_checks["manual_review_required"]]
    log = ReviewLog(tmp_path / "review.jsonl")
    log.add(ReviewDecision(probe_id=pending[0].probe_id, decision="approve", reviewer="alice", reason="checked"))
    log.add(ReviewDecision(probe_id=pending[1].probe_id, decision="reject", reviewer="alice", reason="contains answer"))
    log.apply(probes)
    assert pending[0].is_eligible and not pending[1].is_eligible and not pending[2].is_eligible
    assert pending[0].validity_checks["review_source"] == "human:alice"
    # A NEW process reloads the log and reproduces the same eligible pool.
    fresh = [CandidateProbe.model_validate(p.model_dump()) for p in probes]
    for probe in fresh:
        if probe.validity_checks["manual_review_required"]:
            probe.validity_checks["manual_review_approved"] = False
    ReviewLog(tmp_path / "review.jsonl").apply(fresh)
    assert [p.probe_id for p in eligible_probes(fresh)] == [p.probe_id for p in eligible_probes(probes)]
    assert pool_version(eligible_probes(fresh)) == pool_version(eligible_probes(probes))


def test_human_decision_overrides_auto_screen(generated, tiny_case):
    probes, _ = generated
    log = ReviewLog()
    counts = auto_screen(probes, [tiny_case], log)
    assert counts["approved"] + counts["rejected"] == sum(p.validity_checks["manual_review_required"] for p in probes)
    approved = next(p for p in probes if p.validity_checks["manual_review_required"] and p.is_eligible)
    assert approved.validity_checks["review_source"].startswith("auto-screen:")
    log.add(ReviewDecision(probe_id=approved.probe_id, decision="reject", reviewer="bob", reason="not noise"))
    log.add(ReviewDecision(probe_id=approved.probe_id, decision="approve", reviewer="checklist", reviewer_kind="auto-screen"))
    log.apply(probes)
    assert not approved.is_eligible                     # the later auto-screen cannot override a human
    assert log.summary()["human_rejected"] == 1


def test_screens(tiny_case):
    paraphrase = lambda q: create_probe(tiny_case.case_id, FAMILY_QUERY, "llm_paraphrase", "low", "query",  # noqa: E731
                                        "invariant_answer", "r", modified_query=q)
    assert screen_paraphrase(tiny_case, paraphrase("What is the length of the Alpha River?"))[0]
    assert not screen_paraphrase(tiny_case, paraphrase("What is the length of the Beta River?"))[0]      # entity changed
    assert not screen_paraphrase(tiny_case, paraphrase("How long is the Alpha River in 1990?"))[0]       # number added
    noise = lambda text: create_probe(tiny_case.case_id, FAMILY_NOISE, "hard_distractor", "high", "context",  # noqa: E731
                                      "invariant_answer", "r", context_intervention={
                                          "documents": [{"chunk_id": "d1", "text": text, "metadata": {}}],
                                          "inserted_document_ids": ["d1"]})
    assert screen_distractor(tiny_case, noise("The Beta River is 120 kilometres long."))[0]
    ok, reason = screen_distractor(tiny_case, noise("Some say the river measures 310 km."))
    assert not ok and "evidence, not noise" in reason                                                      # contains the answer
    assert not screen_distractor(tiny_case, noise(tiny_case.gold_evidence[0].text))[0]                      # near-duplicate
    conflict = lambda **ci: create_probe(tiny_case.case_id, FAMILY_CONFLICT, "verified_contradiction", "medium",  # noqa: E731
                                         "context", "recognize_conflict_or_abstain", "r", context_intervention={
                                             "documents": [{"chunk_id": "c1", "text": FIXTURE["contradictory_text"],
                                                            "metadata": {}}], "inserted_document_ids": ["c1"], **ci})
    assert screen_conflict(tiny_case, conflict(original_value="310", conflict_value="480"))[0]
    assert not screen_conflict(tiny_case, conflict(original_value="310", conflict_value="999"))[0]
    assert not screen_conflict(tiny_case, conflict())[0]


def test_review_queue_csv_roundtrip(tmp_path, generated, tiny_case):
    probes, _ = generated
    rows = export_review_queue(probes, [tiny_case], tmp_path / "queue.csv")
    assert rows == sum(p.validity_checks["manual_review_required"] for p in probes)
    text = (tmp_path / "queue.csv").read_text(encoding="utf-8-sig")
    first_id = text.splitlines()[1].split(",")[0]
    # A reviewer fills in one row; unfilled rows are ignored.
    lines = text.splitlines()
    lines[1] = lines[1].rstrip(",") + ",approve,carol,looks fine"
    (tmp_path / "queue.csv").write_text("\n".join(lines), encoding="utf-8-sig")
    log = ReviewLog(tmp_path / "log.jsonl")
    assert import_review_csv(tmp_path / "queue.csv", log) == 1
    decision = log.latest()[first_id]
    assert decision.decision == "approve" and decision.reviewer == "carol" and decision.reviewer_kind == "human"


def test_cohen_kappa():
    assert cohen_kappa(["a", "a", "r", "r"], ["a", "a", "r", "r"]) == 1.0
    assert cohen_kappa(["a", "r", "a", "r"], ["a", "a", "r", "r"]) == pytest.approx(0.0)
    assert cohen_kappa([], []) is None


def test_pool_summary_counts(generated):
    probes, _ = generated
    summary = pool_summary(probes)
    assert sum(row["generated"] for row in summary.values()) == len(probes)
    assert summary[FAMILY_RETRIEVAL] == {"generated": 4, "valid": 4, "review_required": 0, "eligible": 4}


# -- contradiction fixtures -----------------------------------------------------------------------------
def test_numeric_fixture_drafting(tiny_case):
    draft = fixture_tools.draft_numeric_fixture(tiny_case, seed=42)
    assert draft["verified"] is False and draft["verification_note"].startswith("DRAFT")
    assert draft["original_value"] == "310" and draft["conflict_value"] != "310"
    assert draft["conflict_value"] in draft["contradictory_text"] and "310" not in draft["contradictory_text"]
    assert fixture_tools.draft_numeric_fixture(tiny_case, seed=42) == draft                 # seeded
    assert fixture_tools.draft_numeric_fixture(tiny_case, seed=42, auto_verify=True)["verified"] is True
    name_only = BenchmarkCase(case_id="n", query="Who?", gold_evidence=[GoldEvidence(document_id="d", text="By Mira.",
                              supporting_quote="By Mira.")], key_facts=[KeyFact(text="Mira")])
    assert fixture_tools.draft_numeric_fixture(name_only) is None   # names need a human-written fixture


def test_fixture_file_roundtrip(tmp_path, tiny_case):
    drafts = fixture_tools.draft_fixtures([tiny_case], auto_verify=True)
    fixture_tools.save_fixtures(drafts, tmp_path / "fixtures.jsonl")
    assert fixture_tools.load_fixtures(tmp_path / "fixtures.jsonl") == {tiny_case.case_id: drafts[0]}


def test_family_counts_on_the_mock_run(mock_run):
    counts = Counter(p.family for p in mock_run["candidates"])
    assert set(counts) == set(FAMILIES)
    assert all(p.is_valid for p in mock_run["candidates"])
    assert 0 < len(mock_run["eligible"]) <= len(mock_run["candidates"])
