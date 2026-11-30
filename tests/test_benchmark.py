"""Benchmark construction and validation (FR6; TC-06, TC-07; Eqs. 3.10, 3.11, 3.13)."""

import json

from ragspector.benchmark import builder as bench
from ragspector.demo import synthetic
from ragspector.kb.chunking import RecursiveCharacterSplitter
from ragspector.kb.embeddings import HashingEmbedder
from ragspector.kb.ingest import build_knowledge_base
from ragspector.kb.vector_store import NumpyVectorStore
from ragspector.rag.llm import ScriptedLLM
from ragspector.textutils import sha1_hex

PASSAGE = {"source_id": "doc_904c0e24_9793", "title": "Amide", "article_id": "9",
           "text": "Amides can form hydrogen bonds with water. The carbonyl oxygen acts as a hydrogen bond acceptor, "
                   "and the N-H hydrogen atoms act as hydrogen bond donors. Berkelium was first synthesised in 1949."}
LOOKUP = {PASSAGE["source_id"]: PASSAGE}


def candidate(**overrides):
    base = {"source_id": PASSAGE["source_id"], "status": "ok",
            "question": "Why can amides participate in hydrogen bonding with water?",
            "answer": "Because the carbonyl oxygen accepts hydrogen bonds and the N-H hydrogens donate them.",
            "evidence_quote": "The carbonyl oxygen acts as a hydrogen bond acceptor",
            "key_facts": ["carbonyl oxygen", "the N-H hydrogens donate hydrogen bonds to water molecules"],
            "task_type": "conceptual", "difficulty": "medium"}
    base.update(overrides)
    return base


def test_valid_candidate_is_accepted():
    assert bench.validate_candidate(candidate(), LOOKUP, set()) == []


def test_each_rejection_rule_of_eq_3_10():
    check = lambda **kw: bench.validate_candidate(candidate(**kw), LOOKUP, set())  # noqa: E731
    assert check(status="skip") == ["generation_skip"]
    assert check(source_id="nope") == ["unknown_source_id"]
    assert check(question="") == ["missing_question"]
    assert "evidence_quote_not_found" in check(evidence_quote="This sentence is not in the passage")
    assert "possible_answer_leakage" in check(question="Is it true that 1949 was the year?", answer="1949")
    assert "invalid_task_type" in check(task_type="trivia")
    assert "invalid_difficulty" in check(difficulty="impossible")
    seen = {"why can amides participate in hydrogen bonding with water"}
    assert "duplicate_question" in bench.validate_candidate(candidate(), LOOKUP, seen)


def test_context_dependent_questions_are_rejected():
    # The two defective questions the report found in the original benchmark.
    for question in ("What are the main categories under which the various entries for 'Bar' are organized in this passage?",
                     "According to the passage, when did flowering plants diverge?"):
        assert "context_dependent_question" in bench.validate_candidate(candidate(question=question), LOOKUP, set())


def test_evidence_quote_check_is_normalised():
    assert bench.validate_candidate(candidate(evidence_quote="THE carbonyl  oxygen acts as a hydrogen bond acceptor,"),
                                    LOOKUP, set()) == []


def test_case_id_matches_the_report_formula():
    # Eq. 3.11: case_id = "wiki_" + SHA-1(gold chunk ID)[0:12]; value quoted in the report.
    cases, rejections = bench.build_cases([candidate()], [PASSAGE], generator_model="test-model")
    assert rejections == []
    assert cases[0].case_id == "wiki_d9430c285947" == "wiki_" + sha1_hex("doc_904c0e24_9793")[:12]
    assert cases[0].gold_evidence_ids == ["doc_904c0e24_9793"]
    # Issue 6: the review flag is no longer hard-coded to True.
    assert cases[0].metadata["human_reviewed"] is False
    assert cases[0].metadata["generation_model"] == "test-model"


def test_key_facts_are_typed_by_verifiability():
    cases, _ = bench.build_cases([candidate()], [PASSAGE], generator_model="m")
    facts = {f.text: f.match for f in cases[0].key_facts}
    assert facts["carbonyl oxygen"] == "span"                      # verbatim in the passage
    assert facts["the N-H hydrogens donate hydrogen bonds to water molecules"] == "entail"
    # No key facts supplied -> the whole answer becomes ONE entailment fact (never guessed spans).
    cases, _ = bench.build_cases([candidate(key_facts=[])], [PASSAGE], generator_model="m")
    assert [f.match for f in cases[0].key_facts] == ["entail"]


def test_rejections_are_logged_with_reasons():
    cases, rejections = bench.build_cases([candidate(), candidate()], [PASSAGE], generator_model="m")
    assert len(cases) == 1
    assert rejections[0]["errors"] == ["duplicate_question"]


def test_generate_questions_retries_and_never_fabricates():
    good = json.dumps([candidate()])
    client = ScriptedLLM(["not json at all", f"```json\n{good}\n```"])
    generated = bench.generate_questions([PASSAGE], client, batch_size=4, max_retries=2)
    assert len(client.calls) == 2 and generated[0]["question"].startswith("Why can amides")
    assert client.calls[0]["temperature"] == 0.0
    failing = ScriptedLLM(["__ERROR__", "__ERROR__", "__ERROR__"])
    generated = bench.generate_questions([PASSAGE], failing, max_retries=2)
    assert generated[0]["status"] == "error"
    assert bench.validate_candidate(generated[0], LOOKUP, set()) == ["generation_error"]


def test_apply_case_reviews_drops_rejected_and_marks_reviewed():
    cases, _ = bench.build_cases([candidate()], [PASSAGE], generator_model="m")
    approved = bench.apply_case_reviews(cases, [{"case_id": cases[0].case_id, "decision": "approve",
                                                "reviewer": "r1", "key_facts": ["carbonyl oxygen"]}])
    assert approved[0].metadata["human_reviewed"] is True and approved[0].metadata["key_facts_reviewed"] is True
    assert [f.text for f in approved[0].key_facts] == ["carbonyl oxygen"]
    assert bench.apply_case_reviews(cases, [{"case_id": cases[0].case_id, "decision": "reject"}]) == []
    assert cases[0].metadata["human_reviewed"] is False  # the input is not mutated


# -- synthetic demo benchmark -----------------------------------------------------------
def _demo(n_cases=30):
    entities = synthetic.build_world(seed=7, n_towns=10, n_scientists=10, n_minerals=10)
    store = NumpyVectorStore()
    build_knowledge_base(synthetic.world_articles(entities), HashingEmbedder(), store,
                         RecursiveCharacterSplitter(320, 60))
    return entities, store, synthetic.build_benchmark(entities, n_cases=n_cases, seed=42)


def test_synthetic_world_is_reproducible():
    a = synthetic.world_articles(synthetic.build_world(seed=7))
    b = synthetic.world_articles(synthetic.build_world(seed=7))
    c = synthetic.world_articles(synthetic.build_world(seed=8))
    assert a == b and a != c and len(a) == 60
    assert len({article["title"] for article in a}) == 60


def test_synthetic_benchmark_evidence_is_in_the_index():
    _, store, cases = _demo()
    availability = bench.evidence_availability(cases, store)  # Eq. 3.13 / TC-07
    assert availability["availability"] == 1.0 and availability["missing"] == []
    assert len(cases) == 30 and len({c.case_id for c in cases}) == 30
    for case in cases:
        assert case.metadata["source"] == "synthetic-demo"
        assert case.key_facts and case.reference_answer
        gold_text = " ".join(case.gold_evidence_texts)
        for fact in case.key_facts:  # every key fact is supported by the gold evidence
            assert fact.text in gold_text
        assert not bench.DEICTIC_RE.search(case.query)


def test_synthetic_conflict_fixtures_alter_exactly_one_value():
    _, _, cases = _demo()
    fixtures = [c.metadata["conflict_fixture"] for c in cases if c.metadata["conflict_fixture"]]
    assert fixtures
    for fixture in fixtures:
        assert fixture["verified"] is True
        assert fixture["conflict_value"] in fixture["contradictory_text"]
        assert fixture["original_value"] not in fixture["contradictory_text"]


def test_evidence_availability_reports_missing_chunks():
    _, store, cases = _demo(5)
    cases[0].gold_evidence_ids = ["doc_does_not_exist"]
    availability = bench.evidence_availability(cases, store)
    assert availability["missing"] == ["doc_does_not_exist"] and availability["availability"] < 1.0


def test_sample_source_passages_is_seeded_and_filters_length():
    _, store, _ = _demo(5)
    first = bench.sample_source_passages(store, n_articles=10, seed=42, min_chars=100, max_chars=3000)
    second = bench.sample_source_passages(store, n_articles=10, seed=42, min_chars=100, max_chars=3000)
    assert [p["source_id"] for p in first] == [p["source_id"] for p in second]
    assert all(100 <= len(p["text"]) <= 3000 for p in first)
    assert len({p["title"] for p in first}) == len(first)  # distinct articles


# -- HotpotQA assessment (Section 4.2.2, issue 11) -------------------------------------------
HOTPOT = {"id": "5ac083b0", "question": "What kind of beverage do Planter's Punch and Black Velvet have in common?",
          "answer": "cocktail", "type": "comparison", "level": "hard",
          "supporting_facts": {"title": ["Planter's Punch", "Black Velvet (beer cocktail)"], "sent_id": [0, 0]},
          "context": {"title": ["Planter's Punch", "Black Velvet (beer cocktail)", "Other"],
                      "sentences": [["Planter's Punch is an IBA Official Cocktail."],
                                    ["The Black Velvet is a beer cocktail."], ["Unrelated."]]}}


def test_hotpotqa_conversion_and_overlap():
    case = bench.convert_hotpotqa_record(HOTPOT)
    assert case["reference_answer"] == "cocktail" and len(case["gold_evidence"]) == 2
    assert case["task_type"] == "comparison" and len(case["context_documents"]) == 3
    none = bench.hotpotqa_overlap([case], {"Anarchism"})
    partial = bench.hotpotqa_overlap([case], {"planter's punch"})
    full = bench.hotpotqa_overlap([case], {"Planter's Punch", "Black Velvet (beer cocktail)"})
    assert none["case_coverage"] == 0.0 and none["title_coverage"] == 0.0
    assert partial["case_coverage"] == 0.0 and partial["title_coverage"] == 0.5
    assert full["case_coverage"] == 1.0
