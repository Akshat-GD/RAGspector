"""Audit engine, outcome table, certification, replay experiments and planted faults
(FR13, FR14; TC-18; Algorithm 4.1)."""

from collections import Counter

import pytest

from ragspector import FAMILIES, FAMILY_CONFLICT, FAMILY_ORDER, FAMILY_QUERY, FAMILY_RETRIEVAL
from ragspector.audit.engine import (STOP_BUDGET, STOP_CANCELLED, STOP_FATAL, STOP_LOW_UTILITY, STOP_POOL, LiveOracle,
                                     ReplayOracle, applicable_pool, run_audit)
from ragspector.audit.outcome_table import (build_outcome_table, certify, load_outcome_table, recertify,
                                            run_baselines, save_outcome_table, summarise_runs, table_summary)
from ragspector.experiments.replay import (compare_policies, cost_auc, discovery_curve, pool_failure_signatures,
                                           run_metrics, summarise)
from ragspector.experiments.stats import bootstrap_ci, decide_h1, paired_differences, ppi_mean
from ragspector.pipeline import Pipeline
from ragspector.probes.generator import create_probe
from ragspector.rag.planted import truncation_ground_truth
from ragspector.schemas import EvaluationObservation
from ragspector.selection.policies import POLICY_NAMES, SelectorConfig, make_policy

from conftest import small_settings

LEVEL = {FAMILY_QUERY: "query", FAMILY_RETRIEVAL: "retriever_config"}


def make_probe(case, family, n=0, cost=1.0):
    level = LEVEL.get(family, "context")
    extra = {"modified_query": f"q {case} {n}"} if level == "query" else \
        {"retrieval_options": {"top_k": 3 + n}} if level == "retriever_config" else \
        {"context_intervention": {"documents": [{"chunk_id": f"{case}-{family}-{n}", "text": "t"}]}}
    probe = create_probe(case, family, "sub", "low", level, "invariant_answer", "r", estimated_cost=cost, **extra)
    probe.validity_checks = {"is_valid": True, "manual_review_approved": True}
    return probe


def run_obs(probe, outcome, method="reference", valid=True, repeat=0, grounded=True):
    return EvaluationObservation(
        probe_id=probe.probe_id, base_case_id=probe.base_case_id, family=probe.family, subtype=probe.subtype,
        severity=probe.severity, expected_contract=probe.expected_contract, outcome=outcome, repeat=repeat,
        valid_execution=valid, evaluator_method=method, grounded=grounded,
        failure_dimensions=["incorrect_answer"] if outcome == "fail" else [],
        measured_cost={"cost_units": probe.estimated_cost})


def synthetic_table(probes, outcome_of):
    """Three identical runs per probe -> a certified, reproducible outcome table."""
    return {p.probe_id: summarise_runs(p, [run_obs(p, outcome_of(p), repeat=r) for r in range(3)]) for p in probes}


def simple_pool(n_cases=8, per_family=2):
    return [make_probe(f"case{c}", family, n) for c in range(n_cases) for family in FAMILIES for n in range(per_family)]


conflict_fails = lambda probe: "fail" if probe.family == FAMILY_CONFLICT else "pass"  # noqa: E731


class CountingOracle(ReplayOracle):
    """Records every probe whose outcome was revealed."""

    def __init__(self, table):
        super().__init__(table)
        self.revealed = []

    def observe(self, probe):
        self.revealed.append(probe.probe_id)
        return super().observe(probe)


# -- certification (Section 4.5.3) -------------------------------------------------------------------
def test_majority_outcome_and_reproduction():
    probe = make_probe("c", FAMILY_ORDER)
    two_of_three = summarise_runs(probe, [run_obs(probe, "fail"), run_obs(probe, "pass"), run_obs(probe, "fail")])
    assert two_of_three.outcome == "fail" and two_of_three.n_fail == 2 and two_of_three.certified
    assert two_of_three.certification["reproduced"] and two_of_three.signature.startswith("c|")
    one_of_three = summarise_runs(probe, [run_obs(probe, "fail"), run_obs(probe, "pass"), run_obs(probe, "pass")])
    assert one_of_three.outcome == "pass" and not one_of_three.certified and one_of_three.signature is None


def test_single_failing_run_is_not_certified():
    probe = make_probe("c", FAMILY_ORDER)
    record = summarise_runs(probe, [run_obs(probe, "fail")])
    assert record.outcome == "fail" and not record.certified            # sampling noise cannot be ruled out
    assert record.certification["reproduced"] is False


def test_judge_only_failures_need_human_confirmation():
    probe = make_probe("c", FAMILY_ORDER)
    runs = [run_obs(probe, "fail", method="judge") for _ in range(3)]
    record = summarise_runs(probe, runs)
    assert record.outcome == "fail" and not record.certified
    assert record.certification["established_by"] == "judge"
    assert record.certification["reference_based_or_human_confirmed"] is False
    assert summarise_runs(probe, runs, human_confirmed=[probe.probe_id]).certified
    table = recertify({probe.probe_id: record}, [probe.probe_id])
    assert table[probe.probe_id].certified and certify(record, [probe.probe_id])["certified"]


def test_human_rejection_turns_a_judge_only_failure_into_a_pass():
    judge_probe, ref_probe = make_probe("c", FAMILY_ORDER), make_probe("d", FAMILY_ORDER)
    judged = summarise_runs(judge_probe, [run_obs(judge_probe, "fail", method="judge") for _ in range(3)])
    exact = summarise_runs(ref_probe, [run_obs(ref_probe, "fail") for _ in range(3)])
    table = recertify({judge_probe.probe_id: judged, ref_probe.probe_id: exact}, [],
                      [judge_probe.probe_id, ref_probe.probe_id])
    overturned = table[judge_probe.probe_id]
    assert overturned.outcome == "pass" and not overturned.certified and overturned.signature is None
    assert overturned.certification["overturned_by_human_review"] and overturned.n_fail == 3   # runs kept as evidence
    assert overturned.certification["previous_failure_dimensions"] == ["incorrect_answer"]
    assert table[ref_probe.probe_id].outcome == "fail" and table[ref_probe.probe_id].certified  # exact checks stand
    again = recertify(table, [], [judge_probe.probe_id])                                        # idempotent
    assert again[judge_probe.probe_id].outcome == "pass"


def test_indeterminate_and_not_applicable_records():
    probe = make_probe("c", FAMILY_ORDER)
    errors = summarise_runs(probe, [run_obs(probe, "indeterminate", valid=False) for _ in range(3)])
    assert errors.outcome == "indeterminate" and not errors.certified
    na = summarise_runs(probe, [run_obs(probe, "not_applicable") for _ in range(3)])
    assert na.outcome == "not_applicable"
    assert errors.representative().outcome == "indeterminate"


# -- engine (Algorithm 4.1) --------------------------------------------------------------------------
def test_budget_counts_only_valid_tests():
    pool = simple_pool()
    outcome = lambda p: "indeterminate" if p.family == FAMILY_ORDER else "pass"  # noqa: E731
    table = {p.probe_id: summarise_runs(p, [run_obs(p, outcome(p), valid=(outcome(p) != "indeterminate"))]) for p in pool}
    result = run_audit(make_policy("fixed"), pool, ReplayOracle(table), budget=12)
    assert result.stop_reason == STOP_BUDGET and result.valid_tests == 12
    assert result.total_executions > 12 and result.indeterminate == result.total_executions - 12
    # Indeterminate outcomes never update the posterior.
    order_strata = [s for s in result.state["strata"] if s["stratum"]["family"] == FAMILY_ORDER]
    assert all(s["alpha"] == 1 and s["beta"] == 1 and s["n_valid"] == 0 for s in order_strata)
    assert sum(s["n_indeterminate"] for s in order_strata) == result.indeterminate


def test_selector_never_sees_unexecuted_outcomes():
    pool = simple_pool()
    oracle = CountingOracle(synthetic_table(pool, conflict_fails))
    result = run_audit(make_policy("adaptive"), pool, oracle, budget=20, seed=1)
    assert oracle.revealed == [s.probe_id for s in result.steps]       # exactly the selected probes, in order
    assert len(set(oracle.revealed)) == len(oracle.revealed) == 20     # one reveal per probe, never twice


def test_trace_logs_every_component_and_the_pre_test_prediction():
    pool = simple_pool()
    result = run_audit(make_policy("adaptive"), pool, ReplayOracle(synthetic_table(pool, conflict_fails)), budget=15)
    first = result.steps[0]
    assert first.predicted_failure == 0.5 and first.remaining_budget == 15 and first.phase == "exploration"
    for step in result.steps:
        assert 0 <= step.info_gain <= 1 and 0 <= step.risk <= 1 and 0 < step.coverage <= 1 and 0 <= step.novelty <= 1
        assert step.utility > 0 and step.estimated_cost > 0
    assert [s.cumulative_valid for s in result.steps] == list(range(1, 16))
    assert result.steps[-1].cumulative_signatures == result.distinct_signatures
    assert result.selector["w_info"] == 0.45 and result.selector["prior"] == [1.0, 1.0]


def test_stop_reasons_are_always_recorded():
    pool = simple_pool(2)
    table = synthetic_table(pool, conflict_fails)
    assert run_audit(make_policy("random"), pool, ReplayOracle(table), budget=1000).stop_reason == STOP_POOL
    assert run_audit(make_policy("random"), pool, ReplayOracle(table), budget=5).stop_reason == STOP_BUDGET
    assert run_audit(make_policy("random"), pool, ReplayOracle(table), budget=5,
                     should_cancel=lambda: True).stop_reason == STOP_CANCELLED
    stopper = make_policy("adaptive", SelectorConfig(tau_stop=99.0, exploration_quota=0))
    assert run_audit(stopper, pool, ReplayOracle(table), budget=10).stop_reason == STOP_LOW_UTILITY
    with pytest.raises(ValueError):
        run_audit(make_policy("random"), pool, ReplayOracle(table), budget=5, budget_mode="tokens")


def test_repeated_service_failures_stop_the_audit_loudly():
    pool = simple_pool()
    table = {p.probe_id: summarise_runs(p, [run_obs(p, "indeterminate", valid=False)]) for p in pool}
    result = run_audit(make_policy("fixed"), pool, ReplayOracle(table), budget=10, max_consecutive_errors=4)
    assert result.stop_reason == STOP_FATAL and result.total_executions == 4 and result.valid_tests == 0
    assert result.confirmed_failures == 0                                # an infrastructure error is not a RAG fault


def test_cost_budget_mode():
    pool = [make_probe(f"c{i}", FAMILY_ORDER, cost=2.0) for i in range(10)]
    result = run_audit(make_policy("fixed"), pool, ReplayOracle(synthetic_table(pool, lambda p: "pass")), budget=7.0,
                       budget_mode="cost")
    assert result.stop_reason == STOP_BUDGET and result.total_executions == 3 and result.spent_cost == 6.0


def test_same_failure_signature_counts_once():
    probe = make_probe("c", FAMILY_ORDER, 0)
    twin = make_probe("c", FAMILY_ORDER, 1)
    table = synthetic_table([probe, twin], lambda p: "fail")
    assert table[probe.probe_id].signature == table[twin.probe_id].signature
    result = run_audit(make_policy("fixed"), [probe, twin], ReplayOracle(table), budget=2)
    assert result.confirmed_failures == 2 and result.distinct_signatures == 1
    assert [s.new_signature for s in result.steps] == [True, False]


def test_audits_are_reproducible_per_seed():
    pool = simple_pool()
    table = synthetic_table(pool, conflict_fails)
    trace = lambda name, seed: [s.probe_id for s in run_audit(make_policy(name), pool, ReplayOracle(table),  # noqa: E731
                                                              budget=20, seed=seed).steps]
    for name in POLICY_NAMES:
        assert trace(name, 7) == trace(name, 7)
    assert trace("random", 7) != trace("random", 8)


def test_family_coverage_metric():
    pool = simple_pool()
    table = synthetic_table(pool, conflict_fails)
    adaptive = run_audit(make_policy("adaptive"), pool, ReplayOracle(table), budget=10)
    fixed = run_audit(make_policy("fixed"), pool, ReplayOracle(table), budget=10)
    assert adaptive.families_meeting_quota == 5 and len(adaptive.enabled_families) == 5
    assert run_metrics(adaptive, 8)["family_coverage"] == 1.0
    assert run_metrics(fixed, 8)["family_coverage"] == 1.0   # 10 probes of one case cover all five families twice


# -- selector metrics (Section 3.6.7 E) -----------------------------------------------------------------
def test_run_metrics_formulas():
    pool = [make_probe(f"c{i}", FAMILY_ORDER) for i in range(6)]
    failing = {pool[1].probe_id, pool[3].probe_id}
    table = synthetic_table(pool, lambda p: "fail" if p.probe_id in failing else "pass")
    result = run_audit(make_policy("fixed"), pool, ReplayOracle(table), budget=4)
    assert discovery_curve(result, 4) == [0, 1, 1, 2]
    metrics = run_metrics(result, f_pool=pool_failure_signatures(pool, table))
    assert metrics["f_pool"] == 2 and metrics["distinct_signatures"] == 2
    assert metrics["fde"] == 2 / 4                               # Eq. 3.34
    assert metrics["valid_test_efficiency"] == 2 / 4             # Eq. 3.35
    assert metrics["auc"] == (0 + 1 + 1 + 2) / 4                 # Eq. 3.40
    assert metrics["auc_norm"] == 0.5
    assert metrics["cost_per_failure"] == 4.0 / 2                # Eq. 3.38
    assert metrics["redundancy_rate"] == 0.0
    # Brier (Eq. 3.39) of the logged pre-test predictions 1/2, 1/3, 2/4, 2/5 against 0, 1, 0, 1.
    expected = ((1 / 2) ** 2 + (1 - 1 / 3) ** 2 + (2 / 4) ** 2 + (1 - 2 / 5) ** 2) / 4
    assert metrics["brier"] == pytest.approx(expected)
    assert discovery_curve(result, 6) == [0, 1, 1, 2, 2, 2]      # padded when the audit stopped early
    assert cost_auc(result, 4.0) == pytest.approx((0 + 0 + 1 + 1) / 4)


def test_cost_per_failure_is_undefined_without_failures():
    pool = [make_probe(f"c{i}", FAMILY_ORDER) for i in range(3)]
    result = run_audit(make_policy("fixed"), pool, ReplayOracle(synthetic_table(pool, lambda p: "pass")), budget=3)
    metrics = run_metrics(result, 0)
    assert metrics["cost_per_failure"] is None and metrics["auc_norm"] is None and metrics["fde"] == 0.0


def test_compare_policies_uses_one_pool_and_paired_seeds():
    pool = simple_pool(10)
    table = synthetic_table(pool, conflict_fails)
    rows = compare_policies(pool, table, budgets=(10, 20), seeds=range(5))
    assert len(rows) == 4 * 2 * 5
    assert {r["f_pool"] for r in rows} == {pool_failure_signatures(pool, table)}
    assert {(r["policy"], r["budget"]) for r in rows} == {(p, b) for p in POLICY_NAMES for b in (10, 20)}
    assert all(r["valid_tests"] == r["budget"] for r in rows)
    summary = summarise(rows)
    by = {(s["policy"], s["budget"]): s for s in summary}
    assert all(s["runs"] == 5 for s in summary)
    # With one always-failing family, adaptive selection must out-discover random sampling.
    assert by[("adaptive", 20)]["distinct_signatures_mean"] > by[("random", 20)]["distinct_signatures_mean"]
    assert by[("fixed", 10)]["distinct_signatures_sd"] == 0.0     # the fixed policy ignores the seed
    assert len(paired_differences(rows, "adaptive", "random", 20)) == 5


# -- statistics --------------------------------------------------------------------------------------
def test_bootstrap_interval():
    low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=2000, seed=1)
    assert 1.0 <= low < 3.0 < high <= 5.0
    assert bootstrap_ci([2.0, 2.0, 2.0]) == (2.0, 2.0)
    assert bootstrap_ci([1.0, 2.0, 3.0], seed=3) == bootstrap_ci([1.0, 2.0, 3.0], seed=3)


def _rows(adaptive, fixed, random_, uniform):
    rows = []
    for policy, values in (("adaptive", adaptive), ("fixed", fixed), ("random", random_), ("uniform", uniform)):
        rows += [{"policy": policy, "budget": 20, "seed": seed, "auc": value} for seed, value in enumerate(values)]
    return rows


def test_h1_decision_rule():
    better = decide_h1(_rows([5, 6, 5.5, 6.2], [2, 2.5, 2.1, 2.4], [3, 3.2, 2.9, 3.1], [3.5, 3.9, 3.6, 3.4]), n_boot=500)[0]
    assert better["decision"] == "supported" and all(c["ci_low"] > 0 for c in better["comparisons"])
    assert better["comparisons"][0]["wins"] == 4
    worse = decide_h1(_rows([1, 1.2, 0.9, 1.1], [2, 2.5, 2.1, 2.4], [3, 3.2, 2.9, 3.1], [0.5, 0.4, 0.6, 0.5]), n_boot=500)[0]
    assert worse["decision"] == "negative"
    mixed = decide_h1(_rows([3, 2, 4, 1], [2, 3, 3, 2], [1, 1, 1, 1], [1, 1, 1, 1]), n_boot=500)[0]
    assert mixed["decision"] == "inconclusive"
    # A pool without failures gives identical curves: never "supported".
    flat = decide_h1(_rows([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]), n_boot=200)[0]
    assert flat["decision"] == "inconclusive"


def test_prediction_powered_inference_corrects_judge_bias():
    # The judge over-reports failures (0.5 on everything); humans label 20% on the subset.
    judge_all = [1, 0] * 200
    human = [1] + [0] * 4
    estimate = ppi_mean(judge_all, judge_labelled=[1, 0, 1, 0, 1][:5], human_labelled=human)
    assert estimate["estimate"] == pytest.approx(0.5 + (0.2 - 0.6))
    assert estimate["ci_low"] <= estimate["estimate"] <= estimate["ci_high"]
    assert ppi_mean([], [], [])["estimate"] is None


# -- outcome table on the real mock pipeline ----------------------------------------------------------------
def test_outcome_table_roundtrip_and_summary(tmp_path, mock_run):
    table = mock_run["table"]
    save_outcome_table(table, tmp_path / "table.jsonl")
    loaded = load_outcome_table(tmp_path / "table.jsonl")
    assert set(loaded) == set(table)
    assert all(loaded[k].outcome == table[k].outcome and loaded[k].n_runs == 3 for k in table)
    summary = table_summary(table)
    assert summary["probes"] == len(table) and sum(summary["outcomes"].values()) == len(table)
    assert summary["failure_signatures_certified"] > 0


def test_applicable_pool_excludes_probes_of_failing_baselines(mock_run):
    eligible, baselines = mock_run["eligible"], mock_run["baselines"]
    pool = applicable_pool(eligible, baselines)
    failing_cases = {case_id for case_id, record in baselines.items() if not record.applicable}
    assert all(p.base_case_id not in failing_cases for p in pool)
    assert len(pool) == sum(p.base_case_id not in failing_cases for p in eligible)
    assert set(mock_run["table"]) == {p.probe_id for p in pool}


def test_outcome_table_is_resumable(tmp_path, mock_run):
    pipeline = mock_run["pipeline"]
    pool = applicable_pool(mock_run["eligible"], mock_run["baselines"])[:12]
    checkpoint = tmp_path / "partial.jsonl"
    first = build_outcome_table(pipeline.rag, pipeline.evaluator, mock_run["cases"], pool[:5], mock_run["baselines"],
                                repeats=2, checkpoint_path=checkpoint)
    messages = []
    second = build_outcome_table(pipeline.rag, pipeline.evaluator, mock_run["cases"], pool, mock_run["baselines"],
                                 repeats=2, checkpoint_path=checkpoint, log=messages.append)
    assert len(first) == 5 and len(second) == 12 and "resuming: 5 records" in messages[0]
    assert len(load_outcome_table(checkpoint)) == 12


def test_live_oracle_confirms_failures_by_re_execution(mock_run):
    pipeline, table = mock_run["pipeline"], mock_run["table"]
    oracle = LiveOracle(pipeline.rag, pipeline.evaluator, mock_run["cases"], mock_run["baselines"], repeats=3)
    by_id = {p.probe_id: p for p in mock_run["eligible"]}
    failing = next(r for r in table.values() if r.outcome == "fail")
    passing = next(r for r in table.values() if r.outcome == "pass")
    assert oracle.observe(by_id[failing.probe_id]).n_runs == 3          # re-executed to reproduce the failure
    assert oracle.observe(by_id[failing.probe_id]).certified
    assert oracle.observe(by_id[passing.probe_id]).n_runs == 1          # a pass needs no confirmation


def test_live_and_replay_audits_agree(mock_run):
    pipeline = mock_run["pipeline"]
    replay = pipeline.run_audit(policy="adaptive", budget=15, seed=3, save=False)
    live = pipeline.run_audit(policy="adaptive", budget=15, seed=3, live=True, save=False)
    assert [s.probe_id for s in live.steps] == [s.probe_id for s in replay.steps]
    assert [s.outcome for s in live.steps] == [s.outcome for s in replay.steps]


# -- TC-18: planted fault ---------------------------------------------------------------------------------
def test_planted_context_truncation_is_detected_in_the_affected_order_probes(tmp_path):
    healthy = Pipeline(small_settings(str(tmp_path / "healthy")), log=None)
    faulty = Pipeline(small_settings(str(tmp_path / "faulty"), planted_fault="context_truncation"), log=None)
    for pipeline in (healthy, faulty):
        pipeline.build_outcome_table()
    cases = {c.case_id: c for c in faulty.build_benchmark()}
    baselines = faulty.run_baselines()
    _, eligible = faulty.build_probes()
    table = faulty.build_outcome_table()

    affected = unaffected = detected = false_alarms = 0
    for probe in eligible:
        if probe.family != FAMILY_ORDER or probe.probe_id not in table:
            continue
        expected = truncation_ground_truth(probe, cases[probe.base_case_id].gold_evidence_ids,
                                           [d.chunk_id for d in baselines[probe.base_case_id].documents], keep=3)
        failed = table[probe.probe_id].outcome == "fail"
        if expected is True:
            affected += 1
            detected += failed
        elif expected is False:
            unaffected += 1
            false_alarms += failed and "incorrect_answer" in table[probe.probe_id].failure_dimensions \
                and healthy.build_outcome_table().get(probe.probe_id) is not None \
                and healthy.build_outcome_table()[probe.probe_id].outcome == "pass"
    assert affected > 0 and unaffected > 0
    assert detected / affected >= 0.9            # the planted fault is found where it was planted
    assert false_alarms == 0                     # and not reported where it was not
    # The fault raises the order-family failure rate relative to the healthy target.
    order_failures = lambda pipe: sum(r.outcome == "fail" and r.family == FAMILY_ORDER  # noqa: E731
                                      for r in pipe.build_outcome_table().values())
    assert order_failures(faulty) > order_failures(healthy)
    assert "context_truncation" in faulty.rag.describe()["system_id"]
