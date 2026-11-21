"""HotpotQA as a second benchmark, the Thompson-sampling baseline, weight tuning on a
validation split, and span contradiction fixtures. All offline: HotpotQA records
are supplied through the on-disk cache the loader uses."""

from collections import Counter

import pytest

from ragspector import FAMILIES, FAMILY_CONFLICT, FAMILY_ORDER, FAMILY_RETRIEVAL
from ragspector.benchmark import hotpot
from ragspector.benchmark.builder import evidence_availability
from ragspector.config import Settings
from ragspector.evaluation.evaluator import Evaluator
from ragspector.experiments.tuning import split_cases, tune_weights, tuned_config, weight_grid
from ragspector.io import read_json, write_jsonl
from ragspector.kb.chunking import RecursiveCharacterSplitter
from ragspector.pipeline import Pipeline
from ragspector.probes import fixtures as fixture_tools
from ragspector.probes.generator import create_probe
from ragspector.schemas import BenchmarkCase, ContextDocument, GoldEvidence, KeyFact, RAGResult
from ragspector.selection.policies import SelectorConfig, make_policy
from ragspector.selection.state import ReliabilityState

from test_audit import conflict_fails, make_probe, simple_pool, synthetic_table
from test_selection import drive

PEOPLE = ["Mira Stone", "Arlen Voss", "Dalia Ravel", "Corin Hawke", "Petra Quist", "Soren Thorne", "Lyra Oakes",
          "Marek Pryce", "Nessa Brandt", "Ivo Castell", "Runa Ellery", "Kaspar Morrow"]
TOWNS = ["Velmora", "Tarnsby", "Brenwick", "Cordale", "Dalholm", "Eskford", "Fenstead", "Garmere", "Holton",
         "Isthaven", "Jorgard", "Kelmoor"]


def fake_records(n=12):
    """HotpotQA-shaped records: a two-hop bridge question per person/town pair."""
    records = []
    for i in range(n):
        person, town = PEOPLE[i], TOWNS[i]
        year = 1700 + 7 * i
        titles = [f"{person}", f"{town}", f"Distractor {i}a", f"Distractor {i}b"]
        sentences = [
            [f"{person} was a clockmaker of the guild.", f" {person} was born in the town of {town}."],
            [f"{town} is a market town on the river.", f" {town}, the town where {person} was born, was founded in {year}.",
             " It hosts a fair."],
            [f"The guild of clockmakers met every spring in hall {i}.", " Its records are kept in an archive."],
            [f"Market towns on the river traded wool in season {i}.", " Many were founded in the middle ages."],
        ]
        records.append({"id": f"hp{i:04d}", "question": f"In which year was the town where {person} was born founded?",
                        "answer": str(year), "type": "bridge", "level": "medium",
                        "supporting_facts": {"title": [person, town], "sent_id": [1, 1]},
                        "context": {"title": titles, "sentences": sentences}})
    # two comparison questions with a name answer (each is the other's alternative
    # for a span contradiction), and one yes/no question
    for i in (0, 2):
        if i < n:
            records[i]["question"] = f"Who was born in {TOWNS[i]}, {PEOPLE[i]} or {PEOPLE[i + 1]}?"
            records[i]["answer"], records[i]["type"] = PEOPLE[i], "comparison"
    if n > 1:
        records[1]["question"] = f"Was {PEOPLE[1]} born in {TOWNS[1]}?"
        records[1]["answer"], records[1]["type"] = "yes", "comparison"
    return records


def hotpot_settings(tmp_path, n_cases=10):
    settings = Settings.mock(data_dir=str(tmp_path / "hotpot"))
    settings.name = "hotpot-test"
    settings.kb.source, settings.kb.hotpot_questions = "hotpotqa", 12
    settings.kb.chunk_size, settings.kb.chunk_overlap = 1500, 200
    settings.benchmark.n_cases = n_cases
    settings.probes.min_distractor_chars = 30
    settings.experiment.n_seeds, settings.experiment.budgets = 3, [10, 20]
    settings.experiment.bootstrap_samples, settings.experiment.ablations = 200, False
    settings.experiment.tuning_seeds, settings.experiment.tuning_grid_step = 2, 0.5
    write_jsonl(fake_records(), settings.paths["hotpot_records"])     # the loader's cache: no network
    return settings


# -- HotpotQA conversion ----------------------------------------------------------------------------
def test_articles_are_deduplicated_by_title():
    records = fake_records(3)
    records[2]["context"]["title"][2] = records[0]["context"]["title"][2]     # a repeated paragraph
    articles = hotpot.articles_from_records(records)
    assert len(articles) == 11 and len({a["id"] for a in articles}) == 11
    assert articles[0]["id"] == hotpot.article_id(PEOPLE[0]) and articles[0]["id"].startswith("hp")
    assert articles[0]["text"] == f"{PEOPLE[0]} was a clockmaker of the guild. {PEOPLE[0]} was born in the town of {TOWNS[0]}."


def test_cases_have_two_verified_gold_paragraphs():
    cases, rejections = hotpot.cases_from_records(fake_records(), RecursiveCharacterSplitter(1500, 200))
    assert len(cases) == 12 and rejections == []
    case = cases[3]
    assert case.reference_answer == "1721" and [(f.text, f.match) for f in case.key_facts] == [("1721", "span")]
    assert len(case.gold_evidence_ids) == 2 and case.metadata["question_type"] == "multi_hop"
    assert case.gold_evidence_ids == [f"doc_{hotpot.article_id(PEOPLE[3])}_0", f"doc_{hotpot.article_id(TOWNS[3])}_0"]
    assert case.task_type == "bridge" and case.case_id.startswith("hotpot_")
    assert "was founded in 1721" in case.gold_evidence[1].supporting_quote
    assert case.metadata["generation_method"].startswith("human-written")
    assert len(hotpot.cases_from_records(fake_records(), RecursiveCharacterSplitter(1500, 200), n_cases=5)[0]) == 5


def test_unlocatable_supporting_facts_are_rejected_not_guessed():
    records = fake_records(3)
    records[0]["supporting_facts"] = {"title": ["No such paragraph"], "sent_id": [0]}
    records[1]["supporting_facts"] = {"title": [PEOPLE[1]], "sent_id": [9]}
    records[2]["answer"] = " "
    cases, rejections = hotpot.cases_from_records(records, RecursiveCharacterSplitter(1500, 200))
    assert cases == []
    assert [r["errors"][0] for r in rejections] == ["supporting_fact_not_in_context", "supporting_fact_not_in_context",
                                                    "missing_answer"]


def test_load_records_uses_the_cache(tmp_path):
    cache = tmp_path / "records.jsonl"
    write_jsonl(fake_records(), cache)
    assert [r["id"] for r in hotpot.load_records(5, cache_path=cache)] == [f"hp{i:04d}" for i in range(5)]


# -- HotpotQA through the whole pipeline ------------------------------------------------------------------
@pytest.fixture(scope="module")
def hotpot_run(tmp_path_factory):
    settings = hotpot_settings(tmp_path_factory.mktemp("hotpot_run"))
    pipeline = Pipeline(settings, log=None)
    result = pipeline.run_all(force=True)
    result.update(pipeline=pipeline, settings=settings)
    return result


def test_hotpot_knowledge_base_and_benchmark(hotpot_run):
    assert hotpot_run["kb"]["articles"] == 48 and hotpot_run["kb"]["chunks"] == 48      # one chunk per paragraph
    cases = hotpot_run["cases"]
    assert len(cases) == 10 and all(len(c.gold_evidence_ids) == 2 for c in cases)
    availability = evidence_availability(cases, hotpot_run["pipeline"].store)
    assert availability["availability"] == 1.0                                          # in the index by construction
    summary = read_json(hotpot_run["settings"].paths["baseline_summary"])
    assert summary["cases"] == 10 and 0.0 <= summary["recall_at_k"] <= 1.0
    assert summary["full_recall_rate"] <= summary["any_gold_hit_rate"]             # multi-hop: both proportions reported
    assert len(summary["full_recall_wilson_95"]) == 2 and len(summary["any_gold_hit_wilson_95"]) == 2


def test_hotpot_pool_has_every_family_and_span_conflicts(hotpot_run):
    families = Counter(p.family for p in hotpot_run["candidates"])
    assert set(families) == set(FAMILIES)
    fixtures = fixture_tools.load_fixtures(hotpot_run["settings"].paths["fixtures"])
    kinds = Counter("numeric" if f["original_value"].isdigit() else "span" for f in fixtures.values())
    assert kinds["numeric"] >= 5 and kinds["span"] == 2          # both name answers got a span fixture; yes/no got none
    spans = {f["original_value"]: f for f in fixtures.values() if not f["original_value"].isdigit()}
    assert set(spans) == {PEOPLE[0], PEOPLE[2]}
    span = spans[PEOPLE[0]]
    assert span["conflict_value"] == PEOPLE[2]                                   # the only other name answer
    assert PEOPLE[0] not in span["contradictory_text"] and PEOPLE[2] in span["contradictory_text"]
    # Span swaps are never auto-verified: their probes stay invalid until a reviewer verifies the fixture.
    assert span["verified"] is False and span["verification_note"].startswith("DRAFT")
    from_span = [p for p in hotpot_run["candidates"] if p.family == FAMILY_CONFLICT
                 and p.context_intervention.get("original_value") == PEOPLE[0]]
    assert from_span and not any(p.is_valid or p.is_eligible for p in from_span)
    numeric = [p for p in hotpot_run["candidates"] if p.family == FAMILY_CONFLICT
               and str(p.context_intervention.get("original_value")).isdigit()]
    assert numeric and all(p.is_valid for p in numeric)


def test_hotpot_audit_and_card(hotpot_run):
    card = hotpot_run["card"]
    assert card.audit["valid_tests"] > 0 and card.audit["stop_reason"] in ("budget_exhausted", "pool_exhausted")
    assert any("HotpotQA" in note for note in card.notes)
    manifest = read_json(hotpot_run["settings"].paths["manifest"])
    assert manifest["settings"]["kb"]["source"] == "hotpotqa"
    assert hotpot_run["settings"].paths["hotpot_records"].exists()


def test_hotpot_config_file_loads():
    settings = Settings.load("configs/hotpotqa.toml")
    assert settings.kb.source == "hotpotqa" and settings.kb.hotpot_questions == 500 and settings.benchmark.n_cases == 100
    assert settings.judge.kind == "lexical" and settings.experiment.validation_fraction == 0.4


# -- multi-hop retrieval contract ---------------------------------------------------------------------------
def test_losing_one_of_two_gold_paragraphs_is_evidence_loss():
    hop1 = ContextDocument(chunk_id="g1", text="Mira Stone was born in the town of Velmora.")
    hop2 = ContextDocument(chunk_id="g2", text="Velmora was founded in 1700.")
    other = ContextDocument(chunk_id="x", text="Tarnsby was founded in 1707.")
    case = BenchmarkCase(case_id="c", query="In which year was the town where Mira Stone was born founded?",
                         reference_answer="1700", gold_evidence_ids=["g1", "g2"], key_facts=[KeyFact(text="1700")],
                         gold_evidence=[GoldEvidence(document_id="g1", text=hop1.text), GoldEvidence(document_id="g2", text=hop2.text)])

    def run(answer, documents):
        return RAGResult(query=case.query, answer=answer, retrieved_documents=list(documents),
                         metadata={"effective_query": case.query, "retrieval_performed": True})

    evaluator = Evaluator()
    baseline = run("Velmora was founded in 1700.", [hop1, hop2, other])
    probe = create_probe("c", FAMILY_RETRIEVAL, "top_k_variation", "high", "retriever_config", "invariant_answer", "r",
                         retrieval_options={"top_k": 1})
    lost = evaluator.evaluate_probe(probe, case, run("Tarnsby was founded in 1707.", [hop1, other]), baseline,
                                    evaluator.assess_answer(case, baseline))
    assert lost.outcome == "fail" and "evidence_loss" in lost.failure_dimensions
    kept = evaluator.evaluate_probe(probe, case, run("Tarnsby was founded in 1707.", [hop2, hop1, other]), baseline,
                                    evaluator.assess_answer(case, baseline))
    assert kept.outcome == "fail" and "generator_failure" in kept.failure_dimensions


# -- span contradiction fixtures -------------------------------------------------------------------------------
def test_span_fixture_rules():
    cases, _ = hotpot.cases_from_records(fake_records(), RecursiveCharacterSplitter(1500, 200))
    name_case, yes_case, year_case = cases[0], cases[1], cases[3]
    draft = fixture_tools.draft_span_fixture(name_case, PEOPLE + ["1999", "yes"], seed=1)
    assert draft["verified"] is False and draft["verification_note"].startswith("DRAFT")
    assert draft["conflict_value"] in PEOPLE and draft["conflict_value"] != PEOPLE[0]
    assert draft["conflict_value"] != PEOPLE[1]                       # an answer option named in the question is excluded
    assert fixture_tools.draft_span_fixture(name_case, PEOPLE, seed=1) == draft          # seeded
    assert fixture_tools.draft_span_fixture(name_case, PEOPLE, seed=1, auto_verify=True)["verified"] is False
    assert fixture_tools.draft_span_fixture(yes_case, PEOPLE) is None                    # yes/no: no fixture
    assert fixture_tools.draft_span_fixture(name_case, ["lower case words"]) is None     # no alternative of the same shape
    assert fixture_tools.draft_numeric_fixture(year_case)["original_value"] == "1721"    # found in the SECOND gold paragraph


# -- Thompson sampling ---------------------------------------------------------------------------------------------
def test_thompson_policy_is_seeded_and_learns():
    probes = simple_pool(12)
    outcomes = lambda p: "fail" if p.family == FAMILY_CONFLICT else "pass"  # noqa: E731
    ids = lambda seed: [s.probe.probe_id for s in drive("thompson", probes, outcomes, 30, seed=seed)[0]]  # noqa: E731
    assert ids(1) == ids(1) and ids(1) != ids(2) and len(set(ids(1))) == 30
    chosen, _ = drive("thompson", probes, outcomes, 40, seed=0)
    assert all(s.phase == "thompson" for s in chosen)
    late = Counter(s.probe.family for s in chosen[20:])
    assert late.most_common(1)[0][0] == FAMILY_CONFLICT                 # it concentrates on the failing family
    assert make_policy("thompson").name == "thompson"


def test_thompson_prefers_cheap_strata_unless_cost_blind():
    cheap = make_probe("a", FAMILY_ORDER, 0, cost=1.0)
    dear = make_probe("b", FAMILY_RETRIEVAL, 0, cost=50.0)
    picks = Counter()
    for seed in range(40):
        policy = make_policy("thompson")
        policy.reset([cheap, dear], seed, 5)
        picks[policy.select([cheap, dear], ReliabilityState()).probe.family] += 1
    assert picks[FAMILY_ORDER] >= 38


def test_comparison_reports_thompson_separately_from_h1(mock_run):
    comparison = mock_run["comparison"]
    assert "thompson" in {s["policy"] for s in comparison["summary"]}
    assert all({c["baseline"] for c in d["comparisons"]} == {"fixed", "random", "uniform"} for d in comparison["h1"])
    assert all([c["baseline"] for c in d["comparisons"]] == ["thompson"] for d in comparison["versus_thompson"])


# -- weight tuning on a validation split -------------------------------------------------------------------------------
def test_split_is_by_case_seeded_and_disjoint():
    ids = [f"case{i}" for i in range(10)] * 3                  # several probes per case
    validation, test = split_cases(ids, 0.4, seed=0)
    assert len(validation) == 4 and len(test) == 6 and not validation & test
    assert split_cases(ids, 0.4, seed=0) == (validation, test) and split_cases(ids, 0.4, seed=1) != (validation, test)
    assert split_cases(["only"], 0.4) == ({"only"}, set())


def test_weight_grid_is_the_simplex():
    grid = weight_grid(0.25)
    assert len(grid) == 35 and all(abs(sum(w) - 1) < 1e-9 and min(w) >= 0 for w in grid)
    assert (0.25, 0.25, 0.25, 0.25) in grid and len(weight_grid(0.5)) == 10


def test_tuning_uses_only_the_validation_pool():
    pool = simple_pool(10)
    table = synthetic_table(pool, conflict_fails)
    validation_ids, test_ids = split_cases([p.base_case_id for p in pool], 0.4, seed=0)
    validation = [p for p in pool if p.base_case_id in validation_ids]
    result = tune_weights(validation, table, budget=15, seeds=range(3), step=0.5)
    assert result["validation_pool"] == len(validation) == 40
    assert len(result["grid"]) == 11 and result["grid"][0]["mean_auc"] == result["best_mean_auc"]   # default + 10 grid points
    assert result["best_mean_auc"] >= result["default_mean_auc"]
    assert abs(sum(result["best_weights"]) - 1) < 1e-9
    config = tuned_config(SelectorConfig(), result["best_weights"])
    assert list(config.weights()) == result["best_weights"] and config.rho == 0.5


def test_tune_and_compare_reports_on_held_out_cases(hotpot_run):
    result = hotpot_run["pipeline"].tune_and_compare()
    audited_cases = {q.base_case_id for q in hotpot_run["eligible"] if q.probe_id in hotpot_run["table"]}
    assert result["validation_cases"] + result["test_cases"] == len(audited_cases)
    assert result["test_pool"] > 0 and result["validation_pool"] > 0
    assert {"adaptive", "adaptive-tuned", "thompson", "fixed", "random", "uniform"} == {s["policy"] for s in result["summary"]}
    for key in ("h1_default", "h1_tuned", "tuned_vs_default"):
        assert all(d["decision"] in ("supported", "inconclusive", "negative") for d in result[key])
    assert hotpot_run["settings"].paths["tuning"].exists()
