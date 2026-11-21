"""Statistics for the policy comparison (report, Section 3.6.7 F).

* ``bootstrap_ci``      95% percentile bootstrap interval over seeds [Efron & Tibshirani].
* ``test_h1``           the pre-registered decision rule for hypothesis H1.
* ``ppi_mean``          prediction-powered inference: combine many judge labels
                        with a small set of human labels so that an interval
                        stays valid when the judge errs.

Hypothesis H1: under identical pools, cases, evaluators and budgets, the adaptive
policy attains a larger area under the fault-discovery curve than the fixed,
random and uniform-by-family policies. H1 is *supported at a budget* only if the
bootstrap interval of the per-seed AUC difference lies above zero for ALL three
baselines. Otherwise the result is reported as inconclusive or negative -- the
project is designed so that either outcome is reported faithfully.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Optional, Sequence

from scipy.stats import norm


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean."""
    values = list(values)
    if not values:
        return (float("nan"), float("nan"))
    if len(values) == 1 or len(set(values)) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(n_boot))
    tail = (1.0 - level) / 2.0
    return (means[int(math.floor(tail * (n_boot - 1)))], means[int(math.ceil((1.0 - tail) * (n_boot - 1)))])


def paired_differences(rows: Sequence[dict[str, Any]], policy_a: str, policy_b: str, budget: float,
                       metric: str = "auc") -> list[float]:
    """Per-seed difference ``metric(a) - metric(b)`` at one budget."""
    a = {r["seed"]: r[metric] for r in rows if r["policy"] == policy_a and r["budget"] == budget and r[metric] is not None}
    b = {r["seed"]: r[metric] for r in rows if r["policy"] == policy_b and r["budget"] == budget and r[metric] is not None}
    return [a[seed] - b[seed] for seed in sorted(set(a) & set(b))]


def decide_h1(rows: Sequence[dict[str, Any]], adaptive: str = "adaptive",
            baselines: Sequence[str] = ("fixed", "random", "uniform"), metric: str = "auc",
            n_boot: int = 10_000, seed: int = 0) -> list[dict[str, Any]]:
    """Decide H1 separately for every budget.

    Decision per budget:
        ``supported``     every interval lies above zero;
        ``negative``      at least one interval lies entirely below zero;
        ``inconclusive``  anything else (including a pool with no failures).
    """
    decisions = []
    for budget in sorted({r["budget"] for r in rows}):
        comparisons = []
        for baseline in baselines:
            diffs = paired_differences(rows, adaptive, baseline, budget, metric)
            if not diffs:
                continue
            low, high = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
            comparisons.append({"baseline": baseline, "mean_difference": statistics.fmean(diffs),
                                "ci_low": low, "ci_high": high, "n_seeds": len(diffs),
                                "wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
                                "losses": sum(d < 0 for d in diffs)})
        if not comparisons:
            decision = "inconclusive"
        elif all(c["ci_low"] > 0 for c in comparisons):
            decision = "supported"
        elif any(c["ci_high"] < 0 for c in comparisons):
            decision = "negative"
        else:
            decision = "inconclusive"
        decisions.append({"budget": budget, "metric": metric, "decision": decision, "comparisons": comparisons})
    return decisions




def ppi_mean(judge_all: Sequence[float], judge_labelled: Sequence[float], human_labelled: Sequence[float],
             level: float = 0.95) -> dict[str, Optional[float]]:
    """Prediction-powered estimate of a mean (Angelopoulos et al., 2023).

        theta = mean(judge on ALL items) + mean(human - judge on the labelled subset)

    The first term uses every (cheap) judge label; the second term, the
    *rectifier*, corrects the judge's bias using the small human-labelled
    subset. The normal-approximation interval remains valid when the judge is
    wrong, as long as the labelled subset is a random sample.
    """
    n_all, n_lab = len(judge_all), len(human_labelled)
    if n_all == 0 or n_lab == 0 or len(judge_labelled) != n_lab:
        return {"estimate": None, "ci_low": None, "ci_high": None, "rectifier": None, "n_all": n_all, "n_labelled": n_lab}
    rectifiers = [h - j for h, j in zip(human_labelled, judge_labelled)]
    estimate = statistics.fmean(judge_all) + statistics.fmean(rectifiers)
    var_all = statistics.pvariance(judge_all) / n_all if n_all > 1 else 0.0
    var_rect = statistics.pvariance(rectifiers) / n_lab if n_lab > 1 else 0.0
    half = norm.ppf(1.0 - (1.0 - level) / 2.0) * math.sqrt(var_all + var_rect)
    return {"estimate": estimate, "ci_low": max(0.0, estimate - half), "ci_high": min(1.0, estimate + half),
            "rectifier": statistics.fmean(rectifiers), "n_all": n_all, "n_labelled": n_lab}
