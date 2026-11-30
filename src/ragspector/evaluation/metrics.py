"""Deterministic metrics (report, Sections 3.6.2 and 3.6.7; component spec 5.2).

Interpretation rules that the code enforces:

* a metric that cannot be computed is ``None`` ("N/A"), never a guessed number;
* semantic similarity (stability) is a diagnostic, never a correctness measure;
* faithfulness is not correctness: an answer can faithfully repeat a false
  statement that is present in its context.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Optional, Sequence

import numpy as np

from ..schemas import KeyFact
from ..textutils import normalize_text, squad_normalize


# --------------------------------------------------------------------------- #
# Answer correctness
# --------------------------------------------------------------------------- #
def exact_match(prediction: str, reference: str) -> float:
    """EM = 1[norm(y) = norm(y*)] after SQuAD-style normalisation (Eq. 3.27)."""
    return float(squad_normalize(prediction) == squad_normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """Token-overlap F1 with multiset intersection (Eq. 3.27)."""
    pred, ref = squad_normalize(prediction).split(), squad_normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    shared = sum((Counter(pred) & Counter(ref)).values())
    if shared == 0:
        return 0.0
    precision, recall = shared / len(pred), shared / len(ref)
    return 2 * precision * recall / (precision + recall)


def span_fact_present(fact: KeyFact, text: str) -> bool:
    """Normalised span match of a short fact (or any alias) inside ``text``.

    The match is on token boundaries, so "184" does not match inside "1840".
    """
    haystack = f" {normalize_text(text)} "
    for surface in [fact.text, *fact.aliases]:
        needle = normalize_text(surface)
        if needle and f" {needle} " in haystack:
            return True
    return False


# --------------------------------------------------------------------------- #
# Retrieval (Eqs. 3.5-3.8)
# --------------------------------------------------------------------------- #
def retrieval_metrics(retrieved_ids: Optional[Sequence[str]], gold_ids: Optional[Sequence[str]]) -> dict[str, Any]:
    """Recall@k, Precision@k and reciprocal rank for one case.

    Convention (kept fixed): Precision@k divides by the number of results
    actually returned, |R_k|. Returns ``None`` values when the retrieved list or
    the gold labels are unavailable (black-box adapter, unlabelled case).
    """
    if retrieved_ids is None or not gold_ids:
        return {"recall_at_k": None, "precision_at_k": None, "reciprocal_rank": None, "gold_rank": None, "k": None}
    gold = set(gold_ids)
    retrieved = list(retrieved_ids)
    relevant = set(retrieved) & gold
    rank = next((i for i, cid in enumerate(retrieved, start=1) if cid in gold), None)
    return {
        "recall_at_k": len(relevant) / len(gold),
        "precision_at_k": (len(relevant) / len(retrieved)) if retrieved else 0.0,
        "reciprocal_rank": (1.0 / rank) if rank else 0.0,
        "gold_rank": rank,
        "k": len(retrieved),
    }


def article_hit(retrieved_article_ids: Sequence[str], gold_article_ids: Sequence[str]) -> Optional[float]:
    """ArticleHit@k (Eq. 3.8): does any retrieved chunk come from a gold article?"""
    if not gold_article_ids:
        return None
    return float(bool(set(map(str, retrieved_article_ids)) & set(map(str, gold_article_ids))))


def mean(values: Sequence[Optional[float]]) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return float(np.mean(kept)) if kept else None


# --------------------------------------------------------------------------- #
# Intervals and agreement
# --------------------------------------------------------------------------- #
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (Eq. 3.9)."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denominator = 1 + z * z / n
    return ((centre - margin) / denominator, (centre + margin) / denominator)


def brier_score(predictions: Sequence[float], outcomes: Sequence[int]) -> Optional[float]:
    """BS = (1/N) sum (p_i - y_i)^2 (Eq. 3.39); lower is better.

    ``p_i`` must be the failure probability logged BEFORE test i was executed.
    A constant prediction of 0.5, which learns nothing, scores 0.25.
    """
    if not predictions:
        return None
    p, y = np.asarray(predictions, dtype=float), np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, Optional[float]]:
    """Detector validation metrics (Eq. 3.33)."""
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    return {"precision": precision, "recall": recall, "f1": f1}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (answer stability, Eq. 3.30)."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0
