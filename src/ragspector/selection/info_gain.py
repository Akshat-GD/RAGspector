"""Expected information gain of one more Bernoulli observation (Eqs. 3.17-3.20).

For a stratum whose failure probability has posterior ``Beta(alpha, beta)``, the
value of running one more probe is the expected reduction in uncertainty about
that probability: the mutual information between the next outcome and ``p``
(Lindley's expected information; the BALD criterion).

    h(p)        = -p ln p - (1 - p) ln(1 - p)                       (3.17)
    IG(a, b)    = h(m) - E_{p ~ Beta(a, b)}[h(p)],   m = a / (a + b)  (3.18)
    E[h(p)]     = psi(s + 1) - [a psi(a + 1) + b psi(b + 1)] / s      (3.19)
    I_norm      = clip(IG / ln 2, 0, 1)                              (3.20)

with ``s = a + b`` and ``psi`` the digamma function. One binary outcome carries
at most ln 2 nats, hence the normalisation.
"""

from __future__ import annotations

import math

from scipy.special import digamma

LN2 = math.log(2.0)


def binary_entropy(p: float) -> float:
    """Binary entropy in nats; 0 at the boundaries."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


def expected_entropy(alpha: float, beta: float) -> float:
    """Closed form of E[h(p)] for p ~ Beta(alpha, beta) (Eq. 3.19)."""
    s = alpha + beta
    return float(digamma(s + 1.0) - (alpha * digamma(alpha + 1.0) + beta * digamma(beta + 1.0)) / s)


def expected_information_gain(alpha: float, beta: float) -> float:
    """IG(alpha, beta) in nats (Eq. 3.18). Always >= 0 by Jensen's inequality."""
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Beta parameters must be positive")
    return binary_entropy(alpha / (alpha + beta)) - expected_entropy(alpha, beta)


def normalised_information_gain(alpha: float, beta: float) -> float:
    """I_norm in [0, 1] (Eq. 3.20)."""
    return min(max(expected_information_gain(alpha, beta) / LN2, 0.0), 1.0)
