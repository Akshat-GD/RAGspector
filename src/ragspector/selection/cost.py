"""Cost model (Eq. 3.25).

    c(a) = n_RAG + lambda_J * n_judge + lambda_G * n_gen + lambda_T * (T_in + T_out) / 1000

The weights are *relative cost units*, engineering defaults rather than monetary
prices; they are meant to be recalibrated from measured usage. If a provider
reports an actual monetary cost it is recorded separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class CostModel:
    lambda_judge: float = 1.0      # lambda_J
    lambda_generation: float = 0.5  # lambda_G
    lambda_tokens: float = 0.1     # lambda_T, per 1,000 tokens

    def estimate(self, n_rag: float = 1, n_judge: float = 0, n_gen: float = 0, tokens_in: float = 0,
                 tokens_out: float = 0) -> float:
        return (n_rag + self.lambda_judge * n_judge + self.lambda_generation * n_gen
                + self.lambda_tokens * (tokens_in + tokens_out) / 1000.0)

    def measured(self, token_usage: Optional[dict[str, Any]], n_rag: int = 1, n_judge: int = 0, n_gen: int = 0,
                 fallback: Optional[float] = None) -> float:
        """Cost from the usage the provider actually reported.

        When usage is unavailable the predeclared estimate (``fallback``) is
        charged instead, consistently for every policy.
        """
        if not token_usage:
            return fallback if fallback is not None else self.estimate(n_rag, n_judge, n_gen)
        tokens_in = token_usage.get("prompt_tokens") or 0
        tokens_out = token_usage.get("completion_tokens") or 0
        if not tokens_in and not tokens_out:
            tokens_in = token_usage.get("total_tokens") or 0
        return self.estimate(n_rag, n_judge, n_gen, tokens_in, tokens_out)
