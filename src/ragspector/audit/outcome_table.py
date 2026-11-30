"""Baselines, the outcome table and the certification policy.

Outcome-table replay (report, Section 4.5.1). Running four policies live over
many seeds and budgets would multiply the cost of the experiment. The target
system is stateless -- no outcome depends on which probes ran before it -- so
each probe's outcome can be measured ONCE and then replayed:

1. freeze the pool;
2. execute every eligible probe, and the baseline of every case, ``r`` times
   with fixed decoding settings; evaluate every run;
3. give each policy an oracle that reveals the stored outcome only for the
   probe it has just selected.

Certification (Section 4.5.3). A failure enters the Reliability Card only if
ALL four conditions hold:

1. the execution was valid and the intervention confirmed;
2. the baseline of the same case passed, so the failure is attributable to the
   perturbation;
3. the failure is established by a reference-based check or, where only a judge
   could decide, a human reviewer confirmed the judge's verdict;
4. the failure recurs in at least two of three executions at fixed decoding
   settings, separating systematic failures from sampling noise.

Unreviewed judge verdicts may still inform the selector's state, which tolerates
noise, but they are never presented as confirmed findings.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Optional, Sequence

from pydantic import BaseModel, Field

from ..evaluation.evaluator import Evaluator
from ..io import read_jsonl, write_jsonl
from ..rag.adapter import TargetAdapter
from ..schemas import (AnswerAssessment, BenchmarkCase, CandidateProbe, ContextDocument, EvaluationObservation,
                       Outcome, RAGResult)
from .executor import confirm_intervention, execute_probe, run_baseline

MIN_RECURRENCE = 2  # condition 4: fails in at least two executions

#: Circuit breaker: this many consecutive cases / probes whose every run failed
#: for a service reason stop the stage (completed work is already saved).
MAX_CONSECUTIVE_FAILURES = 5

#: Indeterminate reasons that are properties of the probe, not of the service:
#: re-running cannot change them, so they are never retried.
_PERMANENT_PREFIXES = ("intervention not confirmed", "adapter does not support", "unsupported intervention")


class ServiceFailure(RuntimeError):
    """The target or judge kept failing: the stage stopped instead of filling
    the artefacts with indeterminate records. Re-running the stage resumes."""


def is_retryable(observation: EvaluationObservation) -> bool:
    """An indeterminate run caused by the SERVICE (network error, rate limit,
    empty reply, unusable judge output) -- worth re-running on resume."""
    if observation.outcome != "indeterminate":
        return False
    reason = (observation.error or "").strip().lower()
    return not any(reason.startswith(prefix) for prefix in _PERMANENT_PREFIXES)


def record_retryable(record: "OutcomeRecord") -> bool:
    return any(is_retryable(run) for run in record.runs)


def baseline_retryable(record: "BaselineRecord") -> bool:
    """A baseline with a failed call or an unusable judgement is re-run on resume."""
    return any(result.error for result in record.results) or any(
        a.indeterminate_reason is not None for a in record.assessments)


class BaselineRecord(BaseModel):
    """Baseline runs of one benchmark case and their assessments."""

    case_id: str
    results: list[RAGResult]
    assessments: list[AnswerAssessment]
    #: Correct and grounded in the majority of runs -> probes of this case are applicable.
    applicable: bool

    @property
    def result(self) -> RAGResult:
        return self.results[0]

    @property
    def assessment(self) -> AnswerAssessment:
        return self.assessments[0]

    @property
    def documents(self) -> list[ContextDocument]:
        return list(self.results[0].retrieved_documents or [])

    def pair(self, repeat: int) -> tuple[RAGResult, AnswerAssessment]:
        index = min(repeat, len(self.results) - 1)
        return self.results[index], self.assessments[index]


def run_baselines(adapter: TargetAdapter, evaluator: Evaluator, cases: Sequence[BenchmarkCase], repeats: int = 1,
                  log: Callable[[str], None] | None = None, existing: Optional[dict[str, BaselineRecord]] = None,
                  checkpoint_path=None, max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
                  retry_errors: bool = True) -> dict[str, BaselineRecord]:
    """Run and assess the unperturbed system on every case (FR7).

    Resumable: records in ``existing`` are kept unless one of their runs failed
    for a service reason (then the case is re-run; successful responses come
    from the cache). With ``checkpoint_path`` every finished case is appended
    at once, so an interruption loses at most one case.
    """
    from ..io import append_jsonl

    existing = dict(existing or {})
    records: dict[str, BaselineRecord] = {}
    consecutive_failures = 0
    for index, case in enumerate(cases, start=1):
        previous = existing.get(case.case_id)
        if previous is not None and len(previous.results) >= repeats and \
                not (retry_errors and baseline_retryable(previous)):
            records[case.case_id] = previous
            continue
        results = [run_baseline(adapter, case, repeat=r) for r in range(repeats)]
        assessments = [evaluator.assess_answer(case, result) for result in results]
        applicable_runs = sum(evaluator.baseline_applicable(a) for a in assessments)
        record = BaselineRecord(case_id=case.case_id, results=results, assessments=assessments,
                                applicable=applicable_runs * 2 > len(assessments))
        records[case.case_id] = record
        if checkpoint_path:
            append_jsonl(record, checkpoint_path)
        if log:
            a = assessments[0]
            errors = sum(bool(r.error) for r in results)
            log(f"baseline {index}/{len(cases)} {case.case_id}: correct={a.correct} grounded={a.grounded} "
                f"gold_rank={a.retrieval_metrics.get('gold_rank')}" + (f" ({errors} failed calls)" if errors else ""))
        if all(r.error or a.indeterminate_reason for r, a in zip(results, assessments)):
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                last = next((r.error for r in results if r.error), None) or assessments[-1].indeterminate_reason
                raise ServiceFailure(
                    f"Stopped: every run of {consecutive_failures} consecutive cases failed (last error: {last}). "
                    "Finished cases are saved; fix the endpoint or wait for the rate limit, then re-run to resume.")
        else:
            consecutive_failures = 0
    return records


def save_baselines(records: dict[str, BaselineRecord], path) -> None:
    write_jsonl(records.values(), path)


def load_baselines(path) -> dict[str, BaselineRecord]:
    """Load baselines; for a checkpoint with repeated case IDs the LAST record wins."""
    return {r.case_id: r for r in read_jsonl(path, BaselineRecord)}


# --------------------------------------------------------------------------- #
# Outcome records
# --------------------------------------------------------------------------- #
class OutcomeRecord(BaseModel):
    """All executions of one probe plus the confirmed outcome."""

    probe_id: str
    base_case_id: str
    family: str
    subtype: str
    severity: str = "low"
    task_type: Optional[str] = None
    expected_contract: str = ""
    runs: list[EvaluationObservation] = Field(default_factory=list)
    outcome: Outcome = "indeterminate"
    n_fail: int = 0
    n_pass: int = 0
    n_indeterminate: int = 0
    n_not_applicable: int = 0
    failure_dimensions: list[str] = Field(default_factory=list)
    signature: Optional[str] = None
    certified: bool = False
    certification: dict[str, Any] = Field(default_factory=dict)
    improvement: bool = False
    #: Mean measured cost of ONE execution, in relative cost units.
    measured_cost: float = 1.0
    #: Total cost actually spent on this record (all runs).
    total_cost: float = 0.0
    mean_latency: Optional[float] = None

    @property
    def n_runs(self) -> int:
        return len(self.runs)

    def representative(self) -> EvaluationObservation:
        """The run that best represents the confirmed outcome, with the
        outcome fields set to the confirmed values."""
        chosen = next((r for r in self.runs if r.outcome == self.outcome), self.runs[0])
        chosen = chosen.model_copy(deep=True)
        chosen.outcome = self.outcome
        chosen.probe_pass = {"pass": True, "fail": False}.get(self.outcome)
        if self.outcome == "fail":
            chosen.failure_dimensions = list(self.failure_dimensions)
        return chosen


def certify(record: OutcomeRecord, human_confirmed: Iterable[str] = ()) -> dict[str, Any]:
    """Apply the four certification conditions to a failing record."""
    failing = [r for r in record.runs if r.outcome == "fail"]
    reference_based = bool(failing) and all(r.evaluator_method == "reference" for r in failing)
    conditions = {
        "valid_and_confirmed": bool(failing) and all(r.valid_execution for r in failing),
        "baseline_passed": record.outcome == "fail",  # a 'fail' is only ever issued for an applicable baseline
        "reference_based_or_human_confirmed": reference_based or record.probe_id in set(human_confirmed),
        "reproduced": record.n_fail >= MIN_RECURRENCE,
    }
    return {**conditions, "certified": all(conditions.values()), "runs_failed": record.n_fail,
            "runs": record.n_runs, "established_by": "reference" if reference_based else "judge"}


def summarise_runs(probe: CandidateProbe, runs: Sequence[EvaluationObservation],
                   human_confirmed: Iterable[str] = ()) -> OutcomeRecord:
    """Collapse the executions of one probe into a confirmed outcome.

    The confirmed outcome is the majority among determinate runs; a probe with
    no determinate run is *not applicable* if every run was, else *indeterminate*.
    """
    counts = Counter(r.outcome for r in runs)
    n_fail, n_pass = counts.get("fail", 0), counts.get("pass", 0)
    if n_fail + n_pass == 0:
        outcome: Outcome = "not_applicable" if counts.get("not_applicable", 0) == len(runs) and runs else "indeterminate"
    else:
        outcome = "fail" if n_fail > n_pass else "pass"

    failing = [r for r in runs if r.outcome == "fail"]
    dimensions: list[str] = []
    signature = None
    if outcome == "fail":
        # The most frequent failure signature is the one reported.
        common_signature, _ = Counter(r.signature() for r in failing).most_common(1)[0]
        representative = next(r for r in failing if r.signature() == common_signature)
        dimensions, signature = list(representative.failure_dimensions), common_signature

    costs = [float(r.measured_cost.get("cost_units") or probe.estimated_cost) for r in runs]
    latencies = [r.measured_cost.get("latency_seconds") for r in runs if r.measured_cost.get("latency_seconds") is not None]
    record = OutcomeRecord(
        probe_id=probe.probe_id, base_case_id=probe.base_case_id, family=probe.family, subtype=probe.subtype,
        severity=probe.severity, task_type=probe.task_type, expected_contract=probe.expected_contract,
        runs=list(runs), outcome=outcome, n_fail=n_fail, n_pass=n_pass,
        n_indeterminate=counts.get("indeterminate", 0), n_not_applicable=counts.get("not_applicable", 0),
        failure_dimensions=dimensions, signature=signature, improvement=any(r.improvement for r in runs),
        measured_cost=(sum(costs) / len(costs)) if costs else float(probe.estimated_cost), total_cost=sum(costs),
        mean_latency=(sum(latencies) / len(latencies)) if latencies else None,
    )
    if outcome == "fail":
        record.certification = certify(record, human_confirmed)
        record.certified = bool(record.certification["certified"])
    return record


def run_probe(adapter: TargetAdapter, evaluator: Evaluator, probe: CandidateProbe, case: BenchmarkCase,
              baseline: BaselineRecord, repeat: int = 0) -> EvaluationObservation:
    """Execute, confirm and evaluate ONE run of one probe."""
    result = execute_probe(adapter, probe, case, repeat=repeat)
    confirmed, reason = confirm_intervention(probe, case, result)
    baseline_result, baseline_assessment = baseline.pair(repeat)
    return evaluator.evaluate_probe(probe, case, result, baseline_result, baseline_assessment,
                                    confirmed=confirmed, confirmation_reason=reason, repeat=repeat)


def build_outcome_table(adapter: TargetAdapter, evaluator: Evaluator, cases: Sequence[BenchmarkCase],
                        probes: Sequence[CandidateProbe], baselines: dict[str, BaselineRecord], repeats: int = 3,
                        human_confirmed: Iterable[str] = (), log: Callable[[str], None] | None = None,
                        checkpoint_path=None, max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES
                        ) -> dict[str, OutcomeRecord]:
    """Execute every probe ``repeats`` times and store the confirmed outcomes.

    With ``checkpoint_path`` the table is resumable: records already on disk are
    reused, and each new record is appended as soon as it is complete -- useful
    on rate-limited free-tier endpoints. A stored record with a run that failed
    for a SERVICE reason (network, rate limit, unusable judge output) is
    executed again on resume; its successful runs come from the response cache.

    The circuit breaker raises ``ServiceFailure`` after
    ``max_consecutive_failures`` consecutive probes without a single usable
    run, instead of filling the table with indeterminate records.
    """
    from ..io import append_jsonl
    from pathlib import Path

    cases_by_id = {c.case_id: c for c in cases}
    table: dict[str, OutcomeRecord] = {}
    if checkpoint_path and Path(checkpoint_path).exists():
        table = load_outcome_table(checkpoint_path)
        if log and table:
            wanted = {p.probe_id for p in probes}
            retry = sum(record_retryable(r) for pid, r in table.items() if pid in wanted)
            log(f"resuming: {len(table)} records already in {checkpoint_path}"
                + (f"; {retry} with transient errors will be re-run" if retry else ""))

    consecutive_failures = 0
    for index, probe in enumerate(probes, start=1):
        previous = table.get(probe.probe_id)
        if previous is not None and previous.n_runs >= repeats and not record_retryable(previous):
            continue
        case, baseline = cases_by_id[probe.base_case_id], baselines[probe.base_case_id]
        runs = [run_probe(adapter, evaluator, probe, case, baseline, repeat=r) for r in range(repeats)]
        record = summarise_runs(probe, runs, human_confirmed)
        table[probe.probe_id] = record
        if checkpoint_path:
            append_jsonl(record, checkpoint_path)
        if log:
            log(f"probe {index}/{len(probes)} {probe.probe_id} {probe.family}/{probe.subtype}: {record.outcome} "
                f"({record.n_fail} fail / {record.n_pass} pass of {record.n_runs})")
        if runs and all(is_retryable(run) for run in runs):
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                raise ServiceFailure(
                    f"Stopped: every run of {consecutive_failures} consecutive probes failed "
                    f"(last error: {runs[-1].error}). Finished probes are saved; fix the endpoint or wait for "
                    "the rate limit, then re-run to resume.")
        else:
            consecutive_failures = 0
    return table


def save_outcome_table(table: dict[str, OutcomeRecord], path) -> None:
    write_jsonl(table.values(), path)


def load_outcome_table(path) -> dict[str, OutcomeRecord]:
    """Load the table; for a checkpoint with repeated probe IDs the LAST record wins."""
    return {r.probe_id: r for r in read_jsonl(path, OutcomeRecord)}


def recertify(table: dict[str, OutcomeRecord], human_confirmed: Iterable[str],
              human_rejected: Iterable[str] = ()) -> dict[str, OutcomeRecord]:
    """Re-apply certification after human review decisions were recorded.

    ``human_confirmed``: judge-only failures a reviewer confirmed (they become certified).
    ``human_rejected``: judge-only failures a reviewer rejected as false alarms: the reviewer's verdict
    replaces the judge's, so the record becomes a PASS (its runs are kept unchanged as evidence). A
    failure established by a reference-based check cannot be overturned this way. Idempotent.
    """
    confirmed, rejected = set(human_confirmed), set(human_rejected)
    for record in table.values():
        if record.certification.get("overturned_by_human_review"):
            continue  # already overturned in an earlier pass
        if record.outcome != "fail":
            continue
        record.certification = certify(record, confirmed)
        record.certified = bool(record.certification["certified"])
        if record.probe_id in rejected and record.certification.get("established_by") != "reference":
            overturn(record)
    return table


def overturn(record: OutcomeRecord) -> OutcomeRecord:
    """A reviewer rejected a judge-only failure: record it as a pass, keeping what the judge said."""
    record.certification = {"overturned_by_human_review": True, "previous_outcome": record.outcome,
                            "previous_failure_dimensions": list(record.failure_dimensions),
                            "runs_failed": record.n_fail, "runs": record.n_runs, "certified": False,
                            "established_by": "human"}
    record.outcome = "pass"
    record.failure_dimensions = []
    record.signature = None
    record.certified = False
    return record


def table_summary(table: dict[str, OutcomeRecord]) -> dict[str, Any]:
    """Counts by family and the number of distinct failure signatures (F_pool)."""
    by_family: dict[str, Counter] = {}
    for record in table.values():
        by_family.setdefault(record.family, Counter())[record.outcome] += 1
    certified = {r.signature for r in table.values() if r.certified and r.signature}
    observed = {r.signature for r in table.values() if r.outcome == "fail" and r.signature}
    return {
        "probes": len(table),
        "by_family": {family: dict(counter) for family, counter in by_family.items()},
        "outcomes": dict(Counter(r.outcome for r in table.values())),
        "failure_signatures_observed": len(observed),
        "failure_signatures_certified": len(certified),   # F_pool of Eq. 3.40
        "improvements": sum(r.improvement for r in table.values()),
    }
