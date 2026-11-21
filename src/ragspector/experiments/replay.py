"""Policy comparison by outcome-table replay (report Section 4.5.1; FR14).

Every policy receives the same frozen pool, the same outcome table and the same
budget; only the order in which it asks for outcomes differs. The metrics are
those of Section 3.6.7 E:

    F_t            distinct certified failure signatures after t valid tests
    FDE(B)         F(B) / B                                         (3.34)
    efficiency     confirmed failures / valid tests                 (3.35)
    redundancy     near-duplicate valid tests / valid tests         (3.36)
    coverage       families meeting the quota / enabled families    (3.37)
    cost/failure   cumulative cost / confirmed failures             (3.38)
    Brier          mean (p_hat_i - y_i)^2 of pre-test predictions   (3.39)
    AUC_B          (1/B) sum_{t=1..B} F_t;  AUC_norm = AUC_B / F_pool (3.40)

Fair-comparison rules enforced here: identical pool, identical outcome table,
identical budgets, paired seeds, and no policy can see an outcome before it
selects the probe.
"""

from __future__ import annotations

import statistics
from typing import Any, Callable, Optional, Sequence

from ..audit.engine import AuditResult, ReplayOracle, run_audit
from ..audit.outcome_table import OutcomeRecord
from ..evaluation.metrics import brier_score
from ..schemas import CandidateProbe
from ..selection.policies import POLICY_NAMES, AdaptivePolicy, SelectorConfig, make_policy
from ..selection.similarity import SimilarityIndex


def pool_failure_signatures(pool: Sequence[CandidateProbe], table: dict[str, OutcomeRecord]) -> int:
    """F_pool: distinct certified failure signatures in the whole frozen pool."""
    return len({table[p.probe_id].signature for p in pool
                if p.probe_id in table and table[p.probe_id].certified and table[p.probe_id].signature})


def discovery_curve(result: AuditResult, budget: int) -> list[int]:
    """F_t for t = 1..B (indexed by VALID tests).

    If the audit stopped early (pool exhausted) the curve is padded with its
    last value: no further discoveries were possible.
    """
    curve: list[int] = []
    for step in result.steps:
        if step.valid:
            curve.append(step.cumulative_signatures)
    last = curve[-1] if curve else 0
    curve = curve[:budget] + [last] * max(0, budget - len(curve))
    return curve


def cost_auc(result: AuditResult, budget: float) -> float:
    """(1/B) * integral_0^B F(b) db for the cost-based analysis."""
    area, previous_cost, previous_f = 0.0, 0.0, 0
    for step in result.steps:
        cost = min(step.cumulative_cost, budget)
        area += previous_f * max(0.0, cost - previous_cost)
        previous_cost, previous_f = cost, step.cumulative_signatures
    area += previous_f * max(0.0, budget - previous_cost)
    return area / budget if budget > 0 else 0.0


def run_metrics(result: AuditResult, f_pool: int) -> dict[str, Any]:
    """All selector metrics for one audit run."""
    budget = result.budget
    valid_steps = [s for s in result.steps if s.valid]
    n_valid = len(valid_steps)
    if result.budget_mode == "valid_tests":
        curve = discovery_curve(result, int(budget))
        auc = (sum(curve) / len(curve)) if curve else 0.0
    else:
        curve = [s.cumulative_signatures for s in result.steps]
        auc = cost_auc(result, budget)
    costs = [s.measured_cost for s in result.steps]
    failure_types = {(s.family, "+".join(s.failure_dimensions)) for s in valid_steps if s.failed}
    return {
        "policy": result.policy, "seed": result.seed, "budget": budget, "budget_mode": result.budget_mode,
        "stop_reason": result.stop_reason,
        "valid_tests": n_valid, "executions": result.total_executions,
        "indeterminate": result.indeterminate, "not_applicable": result.not_applicable,
        "confirmed_failures": result.confirmed_failures,
        "distinct_signatures": result.distinct_signatures,
        "unique_failure_types": len(failure_types),
        "fde": (result.distinct_signatures / budget) if budget else None,
        "fde_cost": (result.distinct_signatures / result.spent_cost) if result.spent_cost else None,
        "valid_test_efficiency": (result.confirmed_failures / n_valid) if n_valid else None,
        "redundancy_rate": (sum(s.redundancy for s in valid_steps) / n_valid) if n_valid else None,
        "family_coverage": (result.families_meeting_quota / len(result.enabled_families))
        if result.enabled_families else None,
        "spent_cost": result.spent_cost,
        "cost_per_failure": (result.spent_cost / result.confirmed_failures) if result.confirmed_failures else None,
        "mean_cost_per_test": statistics.fmean(costs) if costs else None,
        "median_cost_per_test": statistics.median(costs) if costs else None,
        "mean_info_gain": statistics.fmean(s.info_gain for s in valid_steps) if valid_steps else None,
        "brier": brier_score([s.predicted_failure for s in valid_steps], [int(s.failed) for s in valid_steps]),
        "auc": auc,
        "auc_norm": (auc / f_pool) if f_pool else None,
        "f_pool": f_pool,
        "curve": curve,
    }


def compare_policies(pool: Sequence[CandidateProbe], table: dict[str, OutcomeRecord],
                     budgets: Sequence[int] = (10, 20, 30, 40), seeds: Sequence[int] = tuple(range(30)),
                     policies: Sequence[str] = POLICY_NAMES, selector_config: Optional[SelectorConfig] = None,
                     similarity: Optional[SimilarityIndex] = None, budget_mode: str = "valid_tests",
                     log: Callable[[str], None] | None = None,
                     custom: Optional[dict[str, SelectorConfig]] = None) -> list[dict[str, Any]]:
    """Run every policy for every budget and seed. Returns one metrics row per run.

    ``custom`` maps a policy name to a ``SelectorConfig``: an adaptive policy with
    those parameters is run under that name (used for tuned weights).
    """
    custom = custom or {}
    selector_config = selector_config or SelectorConfig()
    similarity = similarity or SimilarityIndex()
    oracle = ReplayOracle(table)
    f_pool = pool_failure_signatures(pool, table)
    rows: list[dict[str, Any]] = []
    for budget in budgets:
        for name in policies:
            for seed in seeds:
                policy = (AdaptivePolicy(custom[name], similarity, name=name) if name in custom
                          else make_policy(name, selector_config, similarity))
                result = run_audit(policy, pool, oracle, budget=budget, seed=seed, budget_mode=budget_mode,
                                   keep_records=False)
                rows.append(run_metrics(result, f_pool))
            if log:
                subset = [r for r in rows if r["policy"] == name and r["budget"] == budget]
                log(f"budget {budget:>4} {name:<22} mean F = {statistics.fmean(r['distinct_signatures'] for r in subset):.2f}"
                    f"  mean AUC = {statistics.fmean(r['auc'] for r in subset):.2f}")
    return rows


SUMMARY_METRICS = ("distinct_signatures", "confirmed_failures", "fde", "auc", "auc_norm", "valid_test_efficiency",
                   "redundancy_rate", "family_coverage", "cost_per_failure", "mean_cost_per_test", "brier",
                   "mean_info_gain", "unique_failure_types", "spent_cost")


def summarise(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and standard deviation of every metric per (policy, budget)."""
    groups: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["policy"], row["budget"]), []).append(row)
    summary = []
    for (policy, budget), group in groups.items():
        entry: dict[str, Any] = {"policy": policy, "budget": budget, "runs": len(group)}
        for metric in SUMMARY_METRICS:
            values = [r[metric] for r in group if r.get(metric) is not None]
            entry[f"{metric}_mean"] = statistics.fmean(values) if values else None
            entry[f"{metric}_sd"] = statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None)
        summary.append(entry)
    return summary


def mean_curves(rows: Sequence[dict[str, Any]]) -> dict[float, dict[str, dict[str, list[float]]]]:
    """Mean discovery curve with a 10-90% band per policy and budget (for figures)."""
    import numpy as np

    grouped: dict[float, dict[str, list[list[int]]]] = {}
    for row in rows:
        grouped.setdefault(row["budget"], {}).setdefault(row["policy"], []).append(row["curve"])
    output: dict[float, dict[str, dict[str, list[float]]]] = {}
    for budget, by_policy in grouped.items():
        output[budget] = {}
        for policy, curves in by_policy.items():
            length = min(len(c) for c in curves)
            matrix = np.array([c[:length] for c in curves], dtype=float)
            output[budget][policy] = {
                "mean": matrix.mean(axis=0).tolist(),
                "low": np.percentile(matrix, 10, axis=0).tolist(),
                "high": np.percentile(matrix, 90, axis=0).tolist(),
            }
    return output
