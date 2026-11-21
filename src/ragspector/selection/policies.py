"""Component B -- the Test Selector (component spec Section 4; report 3.6.6, 4.5.1).

Four policies choose from the SAME eligible pool under the SAME budget:

    fixed     a predefined sequence frozen before evaluation (case by case, and
              within a case the families in canonical order) -- how a
              conventional test suite is run;
    random    uniform sampling with a recorded seed;
    uniform   the least-tested family, then a random probe within it;
    adaptive  the information-gain-per-cost utility of Eq. 3.26 after an initial
              coverage quota.

Leakage control: a policy sees candidate metadata, the outcomes of probes
ALREADY executed (through the reliability state), and the remaining budget.
It never sees the outcome of a probe it has not run. No LLM is involved in
selection -- it is pure, reproducible mathematics.

Utility (Eq. 3.26):

    U(a) = [w_I I(a) + w_P P(a) + w_C C(a) + w_N N(a)] * (1 - rho D(a)) / max(c(a), eps)

    I(a)  normalised expected information gain of the probe's stratum
    P(a)  posterior predictive failure risk of the stratum
    C(a)  coverage bonus 1 / sqrt(1 + n_z)                         (3.21)
    N(a)  novelty 1 - max similarity to executed probes            (3.22)
    D(a)  redundancy indicator: max similarity >= tau_dup          (3.23)
    c(a)  estimated cost                                           (3.25)

The weights are initial policy parameters, not proven optima: tune them on a
validation subset, then freeze them before the final runs.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

from .. import FAMILIES
from ..schemas import CandidateProbe, EvaluationObservation
from .similarity import SimilarityIndex
from .state import ReliabilityState


@dataclass(frozen=True)
class SelectorConfig:
    """Default selector parameters (report, Table 3.4)."""

    w_info: float = 0.45         # w_I
    w_risk: float = 0.25         # w_P
    w_coverage: float = 0.15     # w_C
    w_novelty: float = 0.15      # w_N
    rho: float = 0.5             # redundancy penalty: halves a near-duplicate's utility
    tau_dup: float = 0.9         # near-duplicate threshold
    epsilon: float = 1e-6        # division guard
    exploration_quota: int = 2   # valid probes per family when B >= 10
    quota_min_budget: int = 10
    tau_stop: float = 0.0        # stopping threshold (0 disables it; set on validation data)
    cost_blind: bool = False     # ablation: ignore c(a)
    prior: tuple[float, float] = (1.0, 1.0)   # Jeffreys (0.5, 0.5) for the sensitivity run
    stratify_by: tuple[str, ...] = ("family", "severity")

    def weights(self) -> tuple[float, float, float, float]:
        return (self.w_info, self.w_risk, self.w_coverage, self.w_novelty)


@dataclass
class Selection:
    """One selection decision with every utility component (selection trace)."""

    probe: CandidateProbe
    phase: str
    stratum: tuple[str, ...]
    info_gain: float
    risk: float
    coverage: float
    novelty: float
    redundancy: float
    cost: float
    utility: float
    #: Failure probability predicted BEFORE execution -- makes the Brier score computable.
    predicted_failure: float


def utility(info_gain: float, risk: float, coverage: float, novelty: float, redundancy: float, cost: float,
            config: SelectorConfig = SelectorConfig()) -> float:
    """Combined utility U(a) (Eq. 3.26)."""
    w_i, w_p, w_c, w_n = config.weights()
    value = (w_i * info_gain + w_p * risk + w_c * coverage + w_n * novelty) * (1.0 - config.rho * redundancy)
    return value / (1.0 if config.cost_blind else max(cost, config.epsilon))


def coverage_bonus(n_valid: int) -> float:
    """C(a) = 1 / sqrt(1 + n_z) (Eq. 3.21)."""
    return 1.0 / math.sqrt(1.0 + n_valid)


def score_probe(probe: CandidateProbe, state: ReliabilityState, max_similarity: float, config: SelectorConfig,
                phase: str) -> Selection:
    """Compute every utility component for one candidate."""
    stratum_key = state.stratum_of(probe)
    stratum = state.get(stratum_key)
    info, risk = stratum.information_gain, stratum.predictive_failure
    coverage = coverage_bonus(stratum.n_valid)
    novelty = 1.0 - max_similarity
    redundancy = 1.0 if max_similarity >= config.tau_dup else 0.0
    cost = float(probe.estimated_cost)
    return Selection(probe=probe, phase=phase, stratum=stratum_key, info_gain=info, risk=risk, coverage=coverage,
                     novelty=novelty, redundancy=redundancy, cost=cost,
                     utility=utility(info, risk, coverage, novelty, redundancy, cost, config), predicted_failure=risk)


class Policy(Protocol):
    name: str

    def reset(self, pool: Sequence[CandidateProbe], seed: int, total_budget: float) -> None: ...

    def select(self, candidates: Sequence[CandidateProbe], state: ReliabilityState) -> Optional[Selection]: ...

    def observe(self, probe: CandidateProbe, observation: EvaluationObservation) -> None: ...


class _BasePolicy:
    """Shared bookkeeping: seeded RNG, history of valid probes, similarity cache."""

    name = "base"

    def __init__(self, config: Optional[SelectorConfig] = None, similarity: Optional[SimilarityIndex] = None) -> None:
        self.config = config or SelectorConfig()
        self.similarity = similarity or SimilarityIndex()
        self.rng = random.Random(0)
        self.history: list[CandidateProbe] = []
        self.total_budget = 0.0
        self.enabled_families: list[str] = []
        self.low_utility_stop = False

    def reset(self, pool, seed, total_budget) -> None:
        self.rng = random.Random(seed)
        self.history = []
        self.total_budget = total_budget
        present = {p.family for p in pool}
        self.enabled_families = [f for f in FAMILIES if f in present]
        self.low_utility_stop = False
        self._on_reset(pool)

    def _on_reset(self, pool) -> None:  # hook for subclasses
        pass

    def observe(self, probe, observation) -> None:
        # H is the history of VALID executed probes (Section 3.6.6).
        if observation.is_determinate:
            self.history.append(probe)
            self._on_valid(probe)

    def _on_valid(self, probe) -> None:
        pass

    def _score(self, probe, state, phase) -> Selection:
        return score_probe(probe, state, self.similarity.max_similarity(probe, self.history), self.config, phase)

    def _least_tested_families(self, candidates, state) -> list[str]:
        """Families with remaining candidates, restricted to the minimum valid count."""
        available = {p.family for p in candidates}
        counts = state.family_valid_counts()
        families = [f for f in self.enabled_families if f in available]
        if not families:
            return []
        fewest = min(counts.get(f, 0) for f in families)
        return [f for f in families if counts.get(f, 0) == fewest]


class FixedPolicy(_BasePolicy):
    """Execute the pool in its frozen generation order."""

    name = "fixed"

    def _on_reset(self, pool) -> None:
        self._order = {p.probe_id: i for i, p in enumerate(pool)}

    def select(self, candidates, state) -> Optional[Selection]:
        if not candidates:
            return None
        return self._score(min(candidates, key=lambda p: self._order.get(p.probe_id, 1 << 30)), state, "fixed")


class RandomPolicy(_BasePolicy):
    """Choose uniformly at random among eligible probes (recorded seed)."""

    name = "random"

    def select(self, candidates, state) -> Optional[Selection]:
        if not candidates:
            return None
        return self._score(self.rng.choice(list(candidates)), state, "random")


class UniformFamilyPolicy(_BasePolicy):
    """Least-tested family (ties at random), then a random probe within it."""

    name = "uniform"

    def select(self, candidates, state) -> Optional[Selection]:
        families = self._least_tested_families(candidates, state)
        if not families:
            return None
        family = self.rng.choice(families)
        return self._score(self.rng.choice([p for p in candidates if p.family == family]), state, "uniform")


class ThompsonPolicy(_BasePolicy):
    """Thompson sampling over strata: a simpler adaptive baseline.

    One failure probability is drawn from every stratum's Beta posterior; the
    stratum with the highest draw per unit cost is tested next, with a random
    probe from it. It uses the same reliability state as the utility policy but
    no information-gain, coverage or novelty terms, so it answers the question
    "does a standard bandit rule do just as well?".
    """

    name = "thompson"

    def select(self, candidates, state) -> Optional[Selection]:
        if not candidates:
            return None
        by_stratum: dict[tuple[str, ...], list[CandidateProbe]] = {}
        for probe in candidates:
            by_stratum.setdefault(state.stratum_of(probe), []).append(probe)
        best_key, best_value = None, -1.0
        for key in sorted(by_stratum):                      # sorted: reproducible draw order
            stratum = state.get(key)
            draw = self.rng.betavariate(stratum.alpha, stratum.beta)
            cost = 1.0 if self.config.cost_blind else max(
                min(p.estimated_cost for p in by_stratum[key]), self.config.epsilon)
            if draw / cost > best_value:
                best_key, best_value = key, draw / cost
        return self._score(self.rng.choice(by_stratum[best_key]), state, "thompson")


class AdaptivePolicy(_BasePolicy):
    """Exploration quota first, then a* = argmax U(a) with a seeded tie-break."""

    name = "adaptive"

    def __init__(self, config: Optional[SelectorConfig] = None, similarity: Optional[SimilarityIndex] = None,
                 name: str = "adaptive") -> None:
        super().__init__(config, similarity)
        self.name = name
        self._max_sim: dict[str, float] = {}
        self._pool: dict[str, CandidateProbe] = {}

    def _on_reset(self, pool) -> None:
        # Incremental novelty cache: max similarity of every candidate to the
        # history, updated in O(|pool|) whenever a valid probe is added.
        self._pool = {p.probe_id: p for p in pool}
        self._max_sim = {p.probe_id: 0.0 for p in pool}

    def _on_valid(self, probe) -> None:
        for probe_id, other in self._pool.items():
            sim = self.similarity.sim(other, probe)
            if sim > self._max_sim[probe_id]:
                self._max_sim[probe_id] = sim

    def _score(self, probe, state, phase) -> Selection:
        max_sim = self._max_sim.get(probe.probe_id)
        if max_sim is None:
            max_sim = self.similarity.max_similarity(probe, self.history)
        return score_probe(probe, state, max_sim, self.config, phase)

    def _argmax(self, candidates, state, phase) -> Selection:
        """a* = argmax U(a). Stratum-level terms (I, P, C) are computed once per
        stratum per step, because every probe of a stratum shares them."""
        cfg = self.config
        stratum_terms: dict[tuple[str, ...], tuple[float, float, float]] = {}
        best_value, best = -1.0, []
        for probe in candidates:
            key = state.stratum_of(probe)
            terms = stratum_terms.get(key)
            if terms is None:
                stratum = state.get(key)
                terms = (stratum.information_gain, stratum.predictive_failure, coverage_bonus(stratum.n_valid))
                stratum_terms[key] = terms
            max_sim = self._max_sim.get(probe.probe_id, 0.0)
            value = utility(terms[0], terms[1], terms[2], 1.0 - max_sim, 1.0 if max_sim >= cfg.tau_dup else 0.0,
                            float(probe.estimated_cost), cfg)
            if value > best_value + 1e-12:
                best_value, best = value, [probe]
            elif abs(value - best_value) <= 1e-12:
                best.append(probe)
        return self._score(self.rng.choice(best), state, phase)  # seeded random tie-break

    def select(self, candidates, state) -> Optional[Selection]:
        if not candidates:
            return None
        cfg = self.config
        counts = state.family_valid_counts()
        available = {p.family for p in candidates}

        # --- exploration ---------------------------------------------------------
        # B >= 10: every enabled family receives up to `quota` valid tests.
        # B <  10: rotate through the families before repeating any of them.
        # A family whose eligible probes are exhausted is skipped.
        if self.total_budget >= cfg.quota_min_budget:
            pending = [f for f in self.enabled_families if f in available and counts.get(f, 0) < cfg.exploration_quota]
        else:
            # One rotation (each family tested once), then utility takes over (report §3.6.6).
            pending = [f for f in self.enabled_families if f in available and counts.get(f, 0) < 1]
        if pending:
            fewest = min(counts.get(f, 0) for f in pending)
            family = self.rng.choice([f for f in pending if counts.get(f, 0) == fewest])
            return self._argmax([p for p in candidates if p.family == family], state, "exploration")

        # --- exploitation: argmax utility -----------------------------------------
        best = self._argmax(candidates, state, "exploitation")
        if best.utility < cfg.tau_stop:
            self.low_utility_stop = True  # the engine records the stop reason
            return None
        return best


def exploration_quota_met(state: ReliabilityState, families: Sequence[str], quota: int) -> bool:
    counts = state.family_valid_counts()
    return all(counts.get(f, 0) >= quota for f in families)


def make_policy(name: str, config: Optional[SelectorConfig] = None,
                similarity: Optional[SimilarityIndex] = None) -> Policy:
    """Factory for the four policies and the named ablations of the adaptive one.

    Ablations (Section 4.5.1, step 7): ``adaptive-no-info``, ``adaptive-no-risk``,
    ``adaptive-no-coverage``, ``adaptive-no-novelty`` set one weight to zero;
    ``adaptive-cost-blind`` ignores the cost; ``adaptive-jeffreys`` uses the
    Beta(0.5, 0.5) prior.
    """
    from dataclasses import replace

    config = config or SelectorConfig()
    if name == "fixed":
        return FixedPolicy(config, similarity)
    if name == "random":
        return RandomPolicy(config, similarity)
    if name == "uniform":
        return UniformFamilyPolicy(config, similarity)
    if name == "thompson":
        return ThompsonPolicy(config, similarity)
    variants = {
        "adaptive": config,
        "adaptive-no-info": replace(config, w_info=0.0),
        "adaptive-no-risk": replace(config, w_risk=0.0),
        "adaptive-no-coverage": replace(config, w_coverage=0.0),
        "adaptive-no-novelty": replace(config, w_novelty=0.0),
        "adaptive-cost-blind": replace(config, cost_blind=True),
        "adaptive-jeffreys": replace(config, prior=(0.5, 0.5)),
    }
    if name in variants:
        return AdaptivePolicy(variants[name], similarity, name=name)
    raise ValueError(f"Unknown policy: {name!r}")


POLICY_NAMES = ("fixed", "random", "uniform", "adaptive")
#: Additional adaptive baseline, reported next to (not instead of) the three
#: baselines of hypothesis H1.
EXTRA_BASELINES = ("thompson",)
ABLATION_NAMES = ("adaptive-no-info", "adaptive-no-risk", "adaptive-no-coverage", "adaptive-no-novelty",
                  "adaptive-cost-blind", "adaptive-jeffreys")
