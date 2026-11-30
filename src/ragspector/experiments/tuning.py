"""Weight tuning on a validation split (component spec, Section 4.4).

The utility weights w_I, w_P, w_C, w_N are policy parameters, not proven optima.
The methodologically sound procedure is:

1. split the benchmark CASES (not the probes) into a validation and a test set,
   so no probe of a test case is ever seen during tuning;
2. grid-search the weights on the validation pool only;
3. freeze the best weights and compare policies on the held-out test pool.

Tuning and reporting on the same pool would overstate the adaptive policy.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import replace
from itertools import product
from typing import Any, Optional, Sequence

from ..audit.engine import ReplayOracle, run_audit
from ..audit.outcome_table import OutcomeRecord
from ..schemas import CandidateProbe
from ..selection.policies import AdaptivePolicy, SelectorConfig
from ..selection.similarity import SimilarityIndex
from .replay import pool_failure_signatures, run_metrics


def split_cases(case_ids: Sequence[str], validation_fraction: float = 0.4, seed: int = 0) -> tuple[set[str], set[str]]:
    """Seeded split of case IDs into ``(validation, test)``."""
    ordered = sorted(set(case_ids))
    random.Random(seed).shuffle(ordered)
    cut = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction))) if len(ordered) > 1 else len(ordered)
    return set(ordered[:cut]), set(ordered[cut:])


def weight_grid(step: float = 0.25) -> list[tuple[float, float, float, float]]:
    """All weight vectors on the simplex with the given step (they sum to 1)."""
    levels = [round(i * step, 10) for i in range(int(round(1 / step)) + 1)]
    return [(a, b, c, round(1 - a - b - c, 10)) for a, b, c in product(levels, repeat=3) if a + b + c <= 1 + 1e-9]


def tune_weights(pool: Sequence[CandidateProbe], table: dict[str, OutcomeRecord], budget: int,
                 seeds: Sequence[int] = tuple(range(10)), base: Optional[SelectorConfig] = None,
                 similarity: Optional[SimilarityIndex] = None, step: float = 0.25) -> dict[str, Any]:
    """Grid-search the utility weights on ``pool`` (the VALIDATION pool).

    The objective is the mean AUC of the discovery curve at ``budget``. Ties are
    broken in favour of the default weights, then the earliest grid point.
    """
    base = base or SelectorConfig()
    similarity = similarity or SimilarityIndex()
    oracle = ReplayOracle(table)
    f_pool = pool_failure_signatures(pool, table)
    budget = min(budget, len(pool))
    results = []
    for weights in [base.weights()] + [w for w in weight_grid(step) if w != base.weights()]:
        config = replace(base, w_info=weights[0], w_risk=weights[1], w_coverage=weights[2], w_novelty=weights[3])
        aucs = []
        for seed in seeds:
            result = run_audit(AdaptivePolicy(config, similarity), pool, oracle, budget=budget, seed=seed,
                               keep_records=False)
            aucs.append(run_metrics(result, f_pool)["auc"])
        results.append({"weights": list(weights), "mean_auc": statistics.fmean(aucs)})
    best = max(results, key=lambda r: r["mean_auc"])           # max() keeps the FIRST maximum: the default wins ties
    return {"best_weights": best["weights"], "best_mean_auc": best["mean_auc"],
            "default_weights": list(base.weights()), "default_mean_auc": results[0]["mean_auc"],
            "budget": budget, "seeds": len(seeds), "validation_pool": len(pool), "validation_f_pool": f_pool,
            "grid": sorted(results, key=lambda r: -r["mean_auc"])}


def tuned_config(base: SelectorConfig, weights: Sequence[float]) -> SelectorConfig:
    return replace(base, w_info=weights[0], w_risk=weights[1], w_coverage=weights[2], w_novelty=weights[3])
