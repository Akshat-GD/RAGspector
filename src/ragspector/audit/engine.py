"""The audit engine: Algorithm 4.1 of the report (FR13).

    1  alpha_z, beta_z <- prior for every stratum;  H <- {};  spent <- 0
    2  while A is not empty and the budget covers the cheapest candidate:
    3      if the exploration quota is not met:
    4          a* <- highest-utility probe in the least-tested family
    5      else:
    6          a* <- argmax U(a)                       (seeded tie-break)
    7          if U(a*) < tau_stop: stop with reason "low utility"
    8      log p_hat, I, P, C, N, D, c, U and the remaining budget
    9      r <- T.run(intervention of a*)              (verify the intervention)
   10      o <- E.evaluate(a*, r, baseline)            (pass | fail | ⊥ | N/A)
   11      if o in {pass, fail}: update alpha_z, beta_z;  H <- H + {a*}
   12      spent <- spent + cost(a*);  A <- A \\ {a*}
   13  return state, trace, confirmed failures and evidence

Steps 3-7 live in the policy object; steps 9-10 live in the *oracle*, which is
either live (executor + evaluator) or a replay of a stored outcome table. The
engine itself is identical for all four policies, which is what makes their
comparison fair.

Budget modes
    ``valid_tests`` (primary)   one unit per valid, determinate execution;
    ``cost`` (secondary)        the measured cost of every execution.

The stop reason is ALWAYS recorded; a failed LLM request never ends an audit
silently.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol, Sequence

from pydantic import BaseModel, Field

from ..evaluation.evaluator import Evaluator
from ..rag.adapter import TargetAdapter
from ..schemas import BenchmarkCase, CandidateProbe, EvaluationObservation
from ..selection.policies import Policy, SelectorConfig
from ..selection.state import ReliabilityState
from .outcome_table import BaselineRecord, OutcomeRecord, run_probe, summarise_runs

STOP_BUDGET = "budget_exhausted"
STOP_POOL = "pool_exhausted"
STOP_LOW_UTILITY = "low_utility"
STOP_CANCELLED = "cancelled"
STOP_FATAL = "fatal_service_failure"


class Oracle(Protocol):
    """Reveals the outcome of ONE probe -- only the one just selected."""

    def observe(self, probe: CandidateProbe) -> OutcomeRecord: ...


class ReplayOracle:
    """Replays a stored outcome table (the experimental protocol)."""

    def __init__(self, table: dict[str, OutcomeRecord]) -> None:
        self._table = table

    def observe(self, probe: CandidateProbe) -> OutcomeRecord:
        return self._table[probe.probe_id]


class LiveOracle:
    """Executes probes against the real target system.

    When ``confirm_failures`` is set, a probe that fails on its first run is
    re-executed until ``repeats`` runs exist, so that a reported failure can
    satisfy the reproduction condition of the certification policy.
    """

    def __init__(self, adapter: TargetAdapter, evaluator: Evaluator, cases: Sequence[BenchmarkCase],
                 baselines: dict[str, BaselineRecord], repeats: int = 3, confirm_failures: bool = True,
                 human_confirmed: Sequence[str] = ()) -> None:
        self.adapter, self.evaluator = adapter, evaluator
        self.cases = {c.case_id: c for c in cases}
        self.baselines = baselines
        self.repeats, self.confirm_failures = repeats, confirm_failures
        self.human_confirmed = set(human_confirmed)

    def observe(self, probe: CandidateProbe) -> OutcomeRecord:
        case, baseline = self.cases[probe.base_case_id], self.baselines[probe.base_case_id]
        runs = [run_probe(self.adapter, self.evaluator, probe, case, baseline, repeat=0)]
        if runs[0].outcome == "fail" and self.confirm_failures:
            runs += [run_probe(self.adapter, self.evaluator, probe, case, baseline, repeat=r)
                     for r in range(1, self.repeats)]
        return summarise_runs(probe, runs, self.human_confirmed)


class TraceStep(BaseModel):
    """One row of the selection trace (Section 4.5.1)."""

    step: int
    probe_id: str
    base_case_id: str
    family: str
    subtype: str
    severity: str
    stratum: list[str]
    phase: str
    info_gain: float
    risk: float
    coverage: float
    novelty: float
    redundancy: float
    estimated_cost: float
    utility: float
    predicted_failure: float
    remaining_budget: float
    outcome: str
    valid: bool
    failed: bool
    certified: bool
    signature: Optional[str] = None
    new_signature: bool = False
    failure_dimensions: list[str] = Field(default_factory=list)
    measured_cost: float = 0.0
    cumulative_valid: int = 0
    cumulative_cost: float = 0.0
    cumulative_failures: int = 0       # confirmed failures (valid failed contracts)
    cumulative_signatures: int = 0     # F_t: distinct certified failure signatures
    cumulative_observed_signatures: int = 0


class AuditResult(BaseModel):
    policy: str
    seed: int
    budget: float
    budget_mode: str
    stop_reason: str
    steps: list[TraceStep] = Field(default_factory=list)
    observations: list[EvaluationObservation] = Field(default_factory=list)
    records: list[OutcomeRecord] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)
    profile: dict[str, dict[str, Any]] = Field(default_factory=dict)
    valid_tests: int = 0
    total_executions: int = 0
    indeterminate: int = 0
    not_applicable: int = 0
    spent_cost: float = 0.0
    confirmed_failures: int = 0
    distinct_signatures: int = 0
    pool_size: int = 0
    enabled_families: list[str] = Field(default_factory=list)
    families_meeting_quota: int = 0
    selector: dict[str, Any] = Field(default_factory=dict)


def run_audit(policy: Policy, pool: Sequence[CandidateProbe], oracle: Oracle, budget: float, seed: int = 0,
              budget_mode: str = "valid_tests", selector_config: Optional[SelectorConfig] = None,
              max_consecutive_errors: int = 5, should_cancel: Optional[Callable[[], bool]] = None,
              on_step: Optional[Callable[[TraceStep], None]] = None, keep_records: bool = True) -> AuditResult:
    """Run one audit with ``policy`` over the eligible ``pool``.

    ``pool`` must already be restricted to eligible (valid, approved, applicable)
    probes; it is the same list for every policy.
    """
    if budget_mode not in ("valid_tests", "cost"):
        raise ValueError("budget_mode must be 'valid_tests' or 'cost'")
    config = selector_config or getattr(policy, "config", None) or SelectorConfig()
    state = ReliabilityState(prior=config.prior, stratify_by=config.stratify_by)
    state.register(pool)
    policy.reset(pool, seed, budget)

    remaining: dict[str, CandidateProbe] = {p.probe_id: p for p in pool}
    result = AuditResult(policy=policy.name, seed=seed, budget=budget, budget_mode=budget_mode, stop_reason="",
                         pool_size=len(pool), enabled_families=list(getattr(policy, "enabled_families", [])),
                         selector={"w_info": config.w_info, "w_risk": config.w_risk, "w_coverage": config.w_coverage,
                                   "w_novelty": config.w_novelty, "rho": config.rho, "tau_dup": config.tau_dup,
                                   "tau_stop": config.tau_stop, "exploration_quota": config.exploration_quota,
                                   "cost_blind": config.cost_blind, "prior": list(config.prior),
                                   "stratify_by": list(config.stratify_by)})
    valid_tests = 0
    spent_cost = 0.0
    failures = 0
    certified_signatures: set[str] = set()
    observed_signatures: set[str] = set()
    consecutive_errors = 0
    step = 0

    while True:
        if should_cancel is not None and should_cancel():
            result.stop_reason = STOP_CANCELLED
            break
        if not remaining:
            result.stop_reason = STOP_POOL
            break

        # Budget check: can the cheapest remaining candidate still be afforded?
        if budget_mode == "valid_tests":
            budget_left = budget - valid_tests
            if budget_left < 1:
                result.stop_reason = STOP_BUDGET
                break
            candidates = list(remaining.values())
        else:
            budget_left = budget - spent_cost
            candidates = [p for p in remaining.values() if p.estimated_cost <= budget_left + 1e-9]
            if not candidates:
                result.stop_reason = STOP_BUDGET
                break

        selection = policy.select(candidates, state)                       # steps 3-7
        if selection is None:
            result.stop_reason = STOP_LOW_UTILITY if getattr(policy, "low_utility_stop", False) else STOP_POOL
            break
        probe = selection.probe
        step += 1

        record = oracle.observe(probe)                                      # steps 9-10
        observation = record.representative()
        state.update(observation)                                 # step 11
        policy.observe(probe, observation)
        del remaining[probe.probe_id]                                       # step 12

        valid = observation.is_determinate
        failed = observation.outcome == "fail"
        cost = float(record.total_cost if isinstance(oracle, LiveOracle) else record.measured_cost)
        spent_cost += cost
        valid_tests += int(valid)
        failures += int(failed)
        new_signature = False
        if failed and record.signature:
            observed_signatures.add(record.signature)
            if record.certified and record.signature not in certified_signatures:
                certified_signatures.add(record.signature)
                new_signature = True

        # Fatal-service guard: several consecutive execution errors stop the
        # audit with an explicit reason instead of burning the whole pool.
        errored = observation.outcome == "indeterminate" and not observation.valid_execution
        consecutive_errors = consecutive_errors + 1 if errored else 0

        trace = TraceStep(
            step=step, probe_id=probe.probe_id, base_case_id=probe.base_case_id, family=probe.family,
            subtype=probe.subtype, severity=probe.severity, stratum=list(selection.stratum), phase=selection.phase,
            info_gain=selection.info_gain, risk=selection.risk, coverage=selection.coverage,
            novelty=selection.novelty, redundancy=selection.redundancy, estimated_cost=selection.cost,
            utility=selection.utility, predicted_failure=selection.predicted_failure,
            remaining_budget=budget_left, outcome=observation.outcome, valid=valid, failed=failed,
            certified=bool(record.certified), signature=record.signature, new_signature=new_signature,
            failure_dimensions=list(observation.failure_dimensions), measured_cost=cost,
            cumulative_valid=valid_tests, cumulative_cost=spent_cost, cumulative_failures=failures,
            cumulative_signatures=len(certified_signatures),
            cumulative_observed_signatures=len(observed_signatures),
        )
        result.steps.append(trace)
        result.observations.append(observation)
        if keep_records:
            result.records.append(record)
        if on_step is not None:
            on_step(trace)

        if consecutive_errors >= max_consecutive_errors:
            result.stop_reason = STOP_FATAL
            break

    result.state = state.snapshot()
    result.profile = state.dimension_profile()
    result.valid_tests = valid_tests
    result.total_executions = step
    result.indeterminate = state.n_indeterminate
    result.not_applicable = state.n_not_applicable
    result.spent_cost = spent_cost
    result.confirmed_failures = failures
    result.distinct_signatures = len(certified_signatures)
    families = result.enabled_families or sorted({p.family for p in pool})
    counts = state.family_valid_counts()
    result.families_meeting_quota = sum(counts.get(f, 0) >= config.exploration_quota for f in families)
    result.enabled_families = list(families)
    return result


def applicable_pool(probes: Sequence[CandidateProbe], baselines: dict[str, BaselineRecord]) -> list[CandidateProbe]:
    """Eligible probes whose baseline is correct and grounded.

    Baselines are run BEFORE any selection, so this filter uses no future
    information: a probe whose baseline fails could only ever be *not
    applicable* and would waste budget (report, Section 5.4).
    """
    return [p for p in probes if p.is_eligible and baselines.get(p.base_case_id) is not None
            and baselines[p.base_case_id].applicable]
