"""Test Selector: information gain, reliability state, utility and policies
(FR12, FR13; TC-17; Tables 3.3, 3.4 and 5.9)."""

import math
from collections import Counter

import pytest

from ragspector import FAMILIES, FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_ORDER, FAMILY_QUERY, FAMILY_RETRIEVAL
from ragspector.probes.generator import create_probe
from ragspector.schemas import EvaluationObservation
from ragspector.selection.cost import CostModel
from ragspector.selection.info_gain import (LN2, binary_entropy, expected_entropy, expected_information_gain,
                                            normalised_information_gain)
from ragspector.selection.policies import (ABLATION_NAMES, POLICY_NAMES, SelectorConfig, coverage_bonus, make_policy,
                                           score_probe, utility)
from ragspector.selection.similarity import SimilarityIndex, descriptors
from ragspector.selection.state import ReliabilityState, robustness_label, robustness_posterior

LEVEL = {FAMILY_QUERY: "query", FAMILY_RETRIEVAL: "retriever_config"}


def make_probe(case, family, n=0, severity="low", cost=1.0):
    level = LEVEL.get(family, "context")
    extra = {}
    if level == "query":
        extra["modified_query"] = f"question {case} variant {n}"
    elif level == "retriever_config":
        extra["retrieval_options"] = {"top_k": 3 + n}
    else:
        extra["context_intervention"] = {"documents": [{"chunk_id": f"{case}-{family}-{n}", "text": "t"}]}
    return create_probe(case, family, "sub", severity, level, "invariant_answer", "r", estimated_cost=cost, **extra)


def observe(probe, outcome, grounded=True):
    return EvaluationObservation(probe_id=probe.probe_id, base_case_id=probe.base_case_id, family=probe.family,
                                 subtype=probe.subtype, severity=probe.severity, outcome=outcome, grounded=grounded,
                                 failure_dimensions=["incorrect_answer"] if outcome == "fail" else [])


def pool(n_cases=6):
    return [make_probe(f"case{c}", family, n) for c in range(n_cases) for family in FAMILIES for n in range(2)]


# -- expected information gain (TC-17) --------------------------------------------------------------
TABLE_3_3 = [  # (alpha, beta, m, h(m), E[h(p)], IG, I_norm)
    (1, 1, 0.500, 0.6931, 0.5000, 0.1931, 0.279),
    (2, 2, 0.500, 0.6931, 0.5833, 0.1098, 0.158),
    (3, 3, 0.500, 0.6931, 0.6167, 0.0765, 0.110),
    (1, 5, 0.167, 0.4506, 0.3806, 0.0700, 0.101),
    (5, 1, 0.833, 0.4506, 0.3806, 0.0700, 0.101),
    (2, 8, 0.200, 0.5004, 0.4547, 0.0457, 0.066),
    (6, 6, 0.500, 0.6931, 0.6532, 0.0399, 0.058),
    (1, 11, 0.083, 0.2868, 0.2517, 0.0352, 0.051),
]


@pytest.mark.parametrize("alpha,beta,m,h_m,e_h,ig,i_norm", TABLE_3_3)
def test_information_gain_reproduces_table_3_3(alpha, beta, m, h_m, e_h, ig, i_norm):
    assert alpha / (alpha + beta) == pytest.approx(m, abs=5e-4)
    assert binary_entropy(alpha / (alpha + beta)) == pytest.approx(h_m, abs=1e-4)
    assert expected_entropy(alpha, beta) == pytest.approx(e_h, abs=1e-4)
    assert expected_information_gain(alpha, beta) == pytest.approx(ig, abs=1e-4)     # TC-17: error <= 1e-4
    assert normalised_information_gain(alpha, beta) == pytest.approx(i_norm, abs=1e-3)


def test_information_gain_properties():
    # 1. falls as evidence accumulates; 2. largest for mixed outcomes; 3. symmetric.
    assert expected_information_gain(1, 1) > expected_information_gain(2, 2) > expected_information_gain(6, 6)
    assert expected_information_gain(3, 3) > expected_information_gain(1, 5)
    assert expected_information_gain(2, 7) == pytest.approx(expected_information_gain(7, 2))
    # Jeffreys prior: initial gain 1 - ln 2.
    assert expected_information_gain(0.5, 0.5) == pytest.approx(1 - LN2, abs=1e-4)
    for alpha, beta in [(1, 1), (40, 1), (0.5, 0.5), (300, 700)]:
        assert 0.0 <= normalised_information_gain(alpha, beta) <= 1.0
    assert binary_entropy(0.0) == binary_entropy(1.0) == 0.0
    with pytest.raises(ValueError):
        expected_information_gain(0, 1)


def test_information_gain_matches_monte_carlo():
    import numpy as np

    rng = np.random.default_rng(0)
    samples = rng.beta(3, 5, size=400_000)
    entropy = -(samples * np.log(samples) + (1 - samples) * np.log(1 - samples))
    assert expected_entropy(3, 5) == pytest.approx(float(entropy.mean()), abs=2e-3)


# -- reliability state (Eqs. 3.14-3.16) ------------------------------------------------------------------
def test_only_determinate_outcomes_update_the_posterior():
    state = ReliabilityState()
    probe = make_probe("c", FAMILY_ORDER)
    assert state.update(observe(probe, "indeterminate")) is False
    assert state.update(observe(probe, "not_applicable")) is False
    stratum = state.get(state.stratum_of(probe))
    assert (stratum.alpha, stratum.beta, stratum.n_valid) == (1.0, 1.0, 0)
    assert (stratum.n_indeterminate, stratum.n_not_applicable) == (1, 1)
    assert state.update(observe(probe, "fail")) is True and state.update(observe(probe, "pass")) is True
    assert (stratum.alpha, stratum.beta, stratum.n_valid, stratum.n_fail) == (2.0, 2.0, 2, 1)
    assert stratum.predictive_failure == 0.5 and stratum.robustness == 0.5
    assert stratum.variance == pytest.approx(2 * 2 / (16 * 5))


def test_posteriors_of_the_worked_example_in_section_5_7():
    state = ReliabilityState()
    outcomes = {FAMILY_QUERY: ["pass", "pass"], FAMILY_RETRIEVAL: ["pass", "pass"], FAMILY_ORDER: ["pass", "fail"],
                FAMILY_NOISE: ["fail"]}
    for family, results in outcomes.items():
        for i, outcome in enumerate(results):
            state.update(observe(make_probe("c", family, i), outcome))
    get = lambda family: state.get((family, "low"))  # noqa: E731
    assert (get(FAMILY_QUERY).alpha, get(FAMILY_QUERY).beta) == (1, 3)
    assert (get(FAMILY_ORDER).alpha, get(FAMILY_ORDER).beta) == (2, 2)
    assert (get(FAMILY_NOISE).alpha, get(FAMILY_NOISE).beta) == (2, 1)
    assert get(FAMILY_QUERY).information_gain == pytest.approx(0.150, abs=1e-3)
    assert get(FAMILY_NOISE).information_gain == pytest.approx(0.197, abs=1e-3)
    assert state.family_valid_counts()[FAMILY_NOISE] == 1


def test_utility_reproduces_table_5_9():
    # Equal novelty 0.667, no redundancy, cost 1.2, default weights.
    assert utility(0.150, 0.250, coverage_bonus(2), 0.667, 0, 1.2) == pytest.approx(0.264, abs=1e-3)   # query, retrieval
    assert utility(0.158, 0.500, coverage_bonus(2), 0.667, 0, 1.2) == pytest.approx(0.319, abs=1e-3)   # order
    assert utility(0.197, 2 / 3, coverage_bonus(1), 0.667, 0, 1.2) == pytest.approx(0.385, abs=1e-3)   # noise
    assert coverage_bonus(2) == pytest.approx(0.577, abs=1e-3) and coverage_bonus(1) == pytest.approx(0.707, abs=1e-3)


def test_utility_terms():
    config = SelectorConfig()
    assert config.weights() == (0.45, 0.25, 0.15, 0.15) and sum(config.weights()) == pytest.approx(1.0)
    base = utility(0.3, 0.3, 0.3, 0.3, 0, 1.0)
    assert utility(0.3, 0.3, 0.3, 0.3, 1, 1.0) == pytest.approx(base / 2)      # rho = 0.5 halves a near-duplicate
    assert utility(0.3, 0.3, 0.3, 0.3, 0, 2.0) == pytest.approx(base / 2)      # dividing by cost favours cheap probes
    assert utility(0.3, 0.3, 0.3, 0.3, 0, 0.0) == pytest.approx(base / 1e-6)   # epsilon guards division by zero
    assert utility(0.3, 0.3, 0.3, 0.3, 0, 2.0, SelectorConfig(cost_blind=True)) == pytest.approx(base)


def test_labels_follow_section_3_6_4():
    assert robustness_label(0.95, 0.80, 4) == "Insufficient evidence"
    assert robustness_label(0.95, 0.80, 12) == "High"
    assert robustness_label(0.95, 0.70, 12) == "Medium"       # mean is high but the lower bound is not
    assert robustness_label(0.69, 0.40, 12) == "Low"
    # With no failures, "High" first becomes reachable after twelve passes.
    assert robustness_posterior(0, 11)["label"] == "Medium"
    twelve = robustness_posterior(0, 12)
    assert twelve["label"] == "High" and twelve["ci_lower"] == pytest.approx(0.025 ** (1 / 13), abs=1e-6)
    assert twelve["robustness"] == pytest.approx(13 / 14)
    five_fail = robustness_posterior(5, 10)
    assert five_fail["label"] == "Low" and five_fail["empirical_robustness"] == 0.5


def test_dimension_profile_pools_strata_and_faithfulness():
    state = ReliabilityState()
    for i in range(3):
        state.update(observe(make_probe("c", FAMILY_QUERY, i, severity="low"), "pass"))
    state.update(observe(make_probe("c", FAMILY_QUERY, 9, severity="high"), "fail", grounded=False))
    state.update(observe(make_probe("c", FAMILY_CONFLICT, 0), "fail", grounded=False))
    profile = state.dimension_profile()
    assert (profile["query"]["valid_tests"], profile["query"]["failures"]) == (4, 1)     # low + high strata pooled
    assert profile["query"]["robustness"] == pytest.approx(4 / 6)
    assert len(profile["query"]["supporting_probes"]) == 4 and len(profile["query"]["failing_probes"]) == 1
    # Faithfulness pools grounding over all families except conflict probes.
    assert (profile["faithfulness"]["valid_tests"], profile["faithfulness"]["failures"]) == (4, 1)
    assert profile["noise"]["label"] == "Insufficient evidence" and profile["noise"]["robustness"] == 0.5
    assert set(profile) == {"query", "retrieval", "noise", "conflict", "order", "faithfulness"}


def test_jeffreys_prior_and_full_stratum_key():
    state = ReliabilityState(prior=(0.5, 0.5), stratify_by=("family", "severity", "task_type"))
    probe = make_probe("c", FAMILY_ORDER)
    assert state.stratum_of(probe) == (FAMILY_ORDER, "low", "unknown")
    assert state.get(state.stratum_of(probe)).predictive_failure == 0.5
    snapshot = state.snapshot()
    assert snapshot["prior"] == [0.5, 0.5] and snapshot["strata"][0]["stratum"]["task_type"] == "unknown"


# -- similarity, novelty, redundancy (Eqs. 3.22-3.24) --------------------------------------------------------
def test_similarity_examples_from_the_report():
    index = SimilarityIndex()
    k3, k8 = make_probe("caseA", FAMILY_RETRIEVAL, 0), make_probe("caseA", FAMILY_RETRIEVAL, 5)
    assert len(descriptors(k3)) == 4
    assert index.sim(k3, k8) == pytest.approx(0.6)                        # share three of five descriptors
    other_case = make_probe("caseB", FAMILY_RETRIEVAL, 3)
    assert index.novelty(other_case, [k3, k8]) == pytest.approx(0.667, abs=1e-3)   # new case, new parameters
    assert index.novelty(k3, []) == 1.0                                   # empty history
    assert index.sim(k3, k3) == 1.0
    assert index.sim(k3, make_probe("caseA", FAMILY_QUERY)) == pytest.approx(2 / 6)   # case + subtype shared


def test_query_embeddings_can_raise_similarity():
    import numpy as np

    a, b = make_probe("caseA", FAMILY_QUERY, 0), make_probe("caseA", FAMILY_QUERY, 1)
    vector = np.array([1.0, 0.0])
    assert SimilarityIndex().sim(a, b) == pytest.approx(0.6)
    assert SimilarityIndex({a.probe_id: vector, b.probe_id: vector}).sim(a, b) == pytest.approx(1.0)


def test_redundancy_flag_uses_tau_dup():
    state = ReliabilityState()
    probe = make_probe("c", FAMILY_ORDER)
    assert score_probe(probe, state, 0.95, SelectorConfig(), "x").redundancy == 1.0
    assert score_probe(probe, state, 0.60, SelectorConfig(), "x").redundancy == 0.0


def test_cost_model():
    cost = CostModel()
    assert cost.estimate(n_rag=1, tokens_in=1850, tokens_out=100) == pytest.approx(1.195)      # "about 1.2"
    assert cost.estimate(n_rag=1, n_judge=1, tokens_in=1850, tokens_out=100) == pytest.approx(2.195)
    assert cost.estimate(n_rag=1, n_gen=1) == 1.5
    assert cost.measured({"prompt_tokens": 1000, "completion_tokens": 0}) == pytest.approx(1.1)
    assert cost.measured(None, fallback=1.3) == 1.3


# -- policies -----------------------------------------------------------------------------------------
def drive(policy_name, probes, outcomes, budget, seed=0, config=None):
    """Minimal loop: the policy only ever learns the outcome of the probe it selected."""
    policy = make_policy(policy_name, config)
    state = ReliabilityState()
    state.register(probes)
    policy.reset(probes, seed, budget)
    remaining = {p.probe_id: p for p in probes}
    chosen = []
    while remaining and len(chosen) < budget:
        selection = policy.select(list(remaining.values()), state)
        if selection is None:
            break
        observation = observe(selection.probe, outcomes(selection.probe))
        state.update(observation)
        policy.observe(selection.probe, observation)
        del remaining[selection.probe.probe_id]
        chosen.append(selection)
    return chosen, state


always_pass = lambda probe: "pass"  # noqa: E731


def test_fixed_policy_follows_the_frozen_order():
    probes = pool()
    chosen, _ = drive("fixed", probes, always_pass, 12)
    assert [s.probe.probe_id for s in chosen] == [p.probe_id for p in probes[:12]]
    assert drive("fixed", probes, always_pass, 12, seed=99)[0][5].probe.probe_id == chosen[5].probe.probe_id


def test_random_policy_is_seeded():
    probes = pool()
    ids = lambda seed: [s.probe.probe_id for s in drive("random", probes, always_pass, 15, seed=seed)[0]]  # noqa: E731
    assert ids(1) == ids(1) and ids(1) != ids(2)
    assert len(set(ids(1))) == 15                                         # no probe is executed twice


def test_uniform_policy_balances_families():
    chosen, _ = drive("uniform", pool(), always_pass, 20, seed=3)
    assert set(Counter(s.probe.family for s in chosen).values()) == {4}


def test_adaptive_policy_meets_the_exploration_quota_first():
    chosen, state = drive("adaptive", pool(), always_pass, 20, seed=0)
    first_ten = Counter(s.probe.family for s in chosen[:10])
    assert set(first_ten) == set(FAMILIES) and set(first_ten.values()) == {2}     # q = 2 valid probes per family
    assert all(s.phase == "exploration" for s in chosen[:10])
    assert all(s.phase == "exploitation" for s in chosen[10:])


def test_adaptive_policy_rotates_families_for_small_budgets():
    chosen, _ = drive("adaptive", pool(), always_pass, 7, seed=0)
    assert len({s.probe.family for s in chosen[:5]}) == 5                 # every family before any repeat
    assert max(Counter(s.probe.family for s in chosen).values()) == 2


def test_small_budget_rotates_once_then_uses_utility():
    # B < 10 (report §3.6.6): one rotation through the families, then the utility decides.
    # Before the fix the rotation never ended, so the argmax was never reached.
    outcomes = lambda probe: "fail" if probe.family == FAMILY_CONFLICT else "pass"  # noqa: E731
    chosen, _ = drive("adaptive", pool(12), outcomes, 9, seed=0)
    assert all(s.phase == "exploration" for s in chosen[:5])
    assert all(s.phase == "exploitation" for s in chosen[5:])
    assert Counter(s.probe.family for s in chosen[5:]).most_common(1)[0][0] == FAMILY_CONFLICT


def test_adaptive_policy_skips_exhausted_families():
    probes = [p for p in pool() if p.family != FAMILY_NOISE] + [make_probe("solo", FAMILY_NOISE)]
    chosen, state = drive("adaptive", probes, always_pass, 14, seed=0)
    assert state.family_valid_counts()[FAMILY_NOISE] == 1                 # only one eligible noise probe existed
    assert len(chosen) == 14


def test_adaptive_policy_concentrates_on_the_failing_family():
    outcomes = lambda probe: "fail" if probe.family == FAMILY_CONFLICT else "pass"  # noqa: E731
    chosen, _ = drive("adaptive", pool(12), outcomes, 40, seed=0)
    after_exploration = Counter(s.probe.family for s in chosen[10:])
    assert after_exploration.most_common(1)[0][0] == FAMILY_CONFLICT
    random_chosen, _ = drive("random", pool(12), outcomes, 40, seed=0)
    assert sum(s.probe.family == FAMILY_CONFLICT for s in chosen) > sum(
        s.probe.family == FAMILY_CONFLICT for s in random_chosen)


def test_adaptive_policy_prefers_cheap_probes_unless_cost_blind():
    cheap, dear = make_probe("a", FAMILY_ORDER, 0, cost=1.0), make_probe("b", FAMILY_ORDER, 1, cost=3.0)
    state = ReliabilityState()
    policy = make_policy("adaptive")
    policy.reset([cheap, dear], 0, 5)
    assert policy.select([dear, cheap], state).probe.probe_id == cheap.probe_id
    picks = set()
    for seed in range(20):      # cost-blind: equal utility -> the seeded tie-break decides
        blind = make_policy("adaptive-cost-blind")
        blind.reset([cheap, dear], seed, 5)
        picks.add(blind.select([dear, cheap], state).probe.probe_id)
    assert picks == {cheap.probe_id, dear.probe_id}


def test_predicted_failure_is_logged_before_execution():
    probes = pool()
    chosen, _ = drive("adaptive", probes, lambda p: "fail", 6, seed=0)
    assert chosen[0].predicted_failure == 0.5                 # the prior, not the (future) outcome
    assert all(0.0 < s.predicted_failure < 1.0 for s in chosen)


def test_stopping_threshold():
    policy = make_policy("adaptive", SelectorConfig(tau_stop=10.0, exploration_quota=0))
    probes = pool(2)
    policy.reset(probes, 0, 20)
    state = ReliabilityState()
    assert policy.select(probes, state) is None and policy.low_utility_stop is True


def test_policy_factory():
    assert [make_policy(name).name for name in POLICY_NAMES] == list(POLICY_NAMES)
    assert make_policy("adaptive-no-risk").config.w_risk == 0.0
    assert make_policy("adaptive-jeffreys").config.prior == (0.5, 0.5)
    assert len(ABLATION_NAMES) == 6
    with pytest.raises(ValueError):
        make_policy("oracle")
    assert math.isclose(sum(make_policy("adaptive").config.weights()), 1.0)
