"""The reliability state: stratified Beta-Bernoulli beliefs (Eqs. 3.14-3.16; FR12).

For every stratum ``z`` -- by default ``(probe family, severity)``; the full key
``(family, severity, task type)`` is available but spreads a small pool too thin
(report, Section 4.4.1) -- the state keeps a Beta posterior over the unknown
probability ``p_z`` that a valid probe in that stratum violates its contract.

    prior      p_z ~ Beta(1, 1)                                (3.14)
    update     alpha += y,  beta += (1 - y)   for y in {0, 1}   (3.15)
    estimates  p_hat = alpha / (alpha + beta),  R_hat = 1 - p_hat (3.16)

ONLY valid, determinate outcomes update the posterior. Infrastructure errors,
unconfirmed interventions, unjudgeable answers and not-applicable probes are
counted separately and reported, but never change ``alpha`` or ``beta``.

These are estimates for the sampled probe distribution, not a guarantee about
every possible input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from scipy.stats import beta as beta_dist

from .. import DIMENSIONS, FAMILIES, FAMILY_CONFLICT, FAMILY_TO_DIMENSION
from ..schemas import CandidateProbe, EvaluationObservation
from .info_gain import normalised_information_gain

Stratum = tuple[str, ...]

#: Reliability Card labels (Section 3.6.4) -- frozen before the experiments.
LABEL_HIGH_MEAN = 0.90
LABEL_HIGH_LOWER = 0.75
LABEL_LOW_MEAN = 0.70
MIN_TESTS_FOR_LABEL = 5


@dataclass
class StratumState:
    alpha: float
    beta: float
    n_valid: int = 0
    n_fail: int = 0
    n_indeterminate: int = 0
    n_not_applicable: int = 0

    @property
    def predictive_failure(self) -> float:
        """Posterior predictive failure probability p_hat (Eq. 3.16)."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def robustness(self) -> float:
        return 1.0 - self.predictive_failure

    @property
    def variance(self) -> float:
        s = self.alpha + self.beta
        return self.alpha * self.beta / (s * s * (s + 1.0))

    @property
    def information_gain(self) -> float:
        return normalised_information_gain(self.alpha, self.beta)

    def credible_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Equal-tailed credible interval of the FAILURE probability."""
        tail = (1.0 - level) / 2.0
        return (float(beta_dist.ppf(tail, self.alpha, self.beta)),
                float(beta_dist.ppf(1.0 - tail, self.alpha, self.beta)))


def robustness_label(mean: float, lower: float, n_valid: int) -> str:
    """High / Medium / Low / Insufficient evidence (Section 3.6.4).

    ``High`` is deliberately demanding: with no failures it needs at least
    twelve passes before the lower credible bound reaches 0.75.
    """
    if n_valid < MIN_TESTS_FOR_LABEL:
        return "Insufficient evidence"
    if mean >= LABEL_HIGH_MEAN and lower >= LABEL_HIGH_LOWER:
        return "High"
    if mean < LABEL_LOW_MEAN:
        return "Low"
    return "Medium"


def robustness_posterior(failures: int, valid: int, prior: tuple[float, float] = (1.0, 1.0),
                         level: float = 0.95) -> dict[str, Any]:
    """Pooled dimension-level profile.

    With f failures among v valid tests the failure probability follows
    Beta(a0 + f, b0 + v - f), so the robustness R = 1 - p follows
    Beta(b0 + v - f, a0 + f).
    """
    a0, b0 = prior
    a, b = b0 + valid - failures, a0 + failures          # parameters of the ROBUSTNESS posterior
    tail = (1.0 - level) / 2.0
    mean = a / (a + b)
    lower, upper = float(beta_dist.ppf(tail, a, b)), float(beta_dist.ppf(1.0 - tail, a, b))
    return {"robustness": mean, "ci_lower": lower, "ci_upper": upper, "valid_tests": valid, "failures": failures,
            "empirical_robustness": (1.0 - failures / valid) if valid else None,   # Eq. 3.32
            "label": robustness_label(mean, lower, valid)}


class ReliabilityState:
    """Beta posteriors per stratum plus pooled dimension-level counts."""

    def __init__(self, prior: tuple[float, float] = (1.0, 1.0),
                 stratify_by: Sequence[str] = ("family", "severity")) -> None:
        self.prior = (float(prior[0]), float(prior[1]))
        self.stratify_by = tuple(stratify_by)
        self.strata: dict[Stratum, StratumState] = {}
        #: Faithfulness is assessed on every executed probe, so its profile
        #: pools grounding outcomes from all families.
        self.faithfulness_valid = 0
        self.faithfulness_failures = 0
        self.supporting: dict[str, list[str]] = {d: [] for d in DIMENSIONS}
        self.failing: dict[str, list[str]] = {d: [] for d in DIMENSIONS}
        self.n_indeterminate = 0
        self.n_not_applicable = 0
        self.n_improvements = 0

    # -- strata ----------------------------------------------------------------
    def stratum_of(self, item: CandidateProbe | EvaluationObservation) -> Stratum:
        return tuple(str(getattr(item, key) or "unknown") for key in self.stratify_by)

    def get(self, stratum: Stratum) -> StratumState:
        if stratum not in self.strata:
            self.strata[stratum] = StratumState(alpha=self.prior[0], beta=self.prior[1])
        return self.strata[stratum]

    def register(self, probes: Iterable[CandidateProbe]) -> None:
        """Create the prior for every stratum present in the pool."""
        for probe in probes:
            self.get(self.stratum_of(probe))

    # -- update (Eq. 3.15) -------------------------------------------------------
    def update(self, observation: EvaluationObservation) -> bool:
        """Apply one observation. Returns True when the posterior changed."""
        stratum = self.get(self.stratum_of(observation))
        dimension = FAMILY_TO_DIMENSION.get(observation.family)

        if observation.outcome == "indeterminate":
            stratum.n_indeterminate += 1
            self.n_indeterminate += 1
            return False
        if observation.outcome == "not_applicable":
            stratum.n_not_applicable += 1
            self.n_not_applicable += 1
            self.n_improvements += int(observation.improvement)
            return False

        failed = observation.outcome == "fail"
        stratum.alpha += 1.0 if failed else 0.0
        stratum.beta += 0.0 if failed else 1.0
        stratum.n_valid += 1
        stratum.n_fail += int(failed)
        if dimension:
            self.supporting[dimension].append(observation.probe_id)
            if failed:
                self.failing[dimension].append(observation.probe_id)

        # Faithfulness: grounding of the answer under an unambiguous context.
        # Conflict probes inject a contradiction on purpose, so "grounded" is
        # not well defined for them and they are left out of this pool.
        if observation.grounded is not None and observation.family != FAMILY_CONFLICT:
            self.faithfulness_valid += 1
            self.supporting["faithfulness"].append(observation.probe_id)
            if observation.grounded is False:
                self.faithfulness_failures += 1
                self.failing["faithfulness"].append(observation.probe_id)
        return True

    # -- views -------------------------------------------------------------------
    def family_valid_counts(self) -> dict[str, int]:
        counts = {family: 0 for family in FAMILIES}
        position = self.stratify_by.index("family") if "family" in self.stratify_by else None
        if position is None:
            return counts
        for stratum, state in self.strata.items():
            counts[stratum[position]] = counts.get(stratum[position], 0) + state.n_valid
        return counts

    def dimension_profile(self, level: float = 0.95) -> dict[str, dict[str, Any]]:
        """Per-dimension robustness with a credible interval and a label."""
        position = self.stratify_by.index("family") if "family" in self.stratify_by else None
        pooled = {d: [0, 0] for d in DIMENSIONS}  # dimension -> [failures, valid]
        if position is not None:
            for stratum, state in self.strata.items():
                dimension = FAMILY_TO_DIMENSION.get(stratum[position])
                if dimension:
                    pooled[dimension][0] += state.n_fail
                    pooled[dimension][1] += state.n_valid
        pooled["faithfulness"] = [self.faithfulness_failures, self.faithfulness_valid]
        profile = {}
        for dimension in DIMENSIONS:
            failures, valid = pooled[dimension]
            row = robustness_posterior(failures, valid, self.prior, level)
            row["supporting_probes"] = list(self.supporting[dimension])
            row["failing_probes"] = list(self.failing[dimension])
            profile[dimension] = row
        return profile

    def snapshot(self) -> dict[str, Any]:
        """JSON-serialisable view of every stratum."""
        rows = []
        for stratum, state in sorted(self.strata.items()):
            lower, upper = state.credible_interval()
            rows.append({
                "stratum": dict(zip(self.stratify_by, stratum)), "alpha": state.alpha, "beta": state.beta,
                "n_valid": state.n_valid, "n_fail": state.n_fail, "n_indeterminate": state.n_indeterminate,
                "n_not_applicable": state.n_not_applicable, "p_fail": state.predictive_failure,
                "robustness": state.robustness, "p_fail_ci": [lower, upper], "variance": state.variance,
                "information_gain": state.information_gain,
            })
        return {"prior": list(self.prior), "stratify_by": list(self.stratify_by), "strata": rows,
                "n_indeterminate": self.n_indeterminate, "n_not_applicable": self.n_not_applicable,
                "n_improvements": self.n_improvements}
