"""Probe similarity, novelty and redundancy (Eqs. 3.22-3.24).

Probe similarity is the Jaccard index of descriptor sets, where

    desc(a) = {base case, family, subtype, each intervention parameter}

Worked examples from the report:

* the k = 3 and k = 8 probes of the same case share three of their five distinct
  descriptors, so ``sim = 0.6``;
* a probe on a NEW case whose parameters differ from every executed probe of
  its subtype shares only {family, subtype}, so ``sim = 2/6`` and novelty = 0.667.

For two query probes of the same case the cosine similarity of their question
embeddings may replace the parameter descriptor (pass ``query_vectors``).

Only METADATA of executed and candidate probes enters these terms -- never an
unobserved outcome.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .. import FAMILY_QUERY
from ..schemas import CandidateProbe
from ..textutils import normalize_text, sha256_hex


def descriptors(probe: CandidateProbe) -> frozenset[str]:
    """Descriptor set ``desc(a)`` of a probe."""
    items = {f"case:{probe.base_case_id}", f"family:{probe.family}", f"subtype:{probe.subtype}"}
    if probe.intervention_level == "query":
        items.add("query:" + sha256_hex(normalize_text(probe.modified_query or ""))[:16])
    elif probe.intervention_level == "retriever_config":
        items.add(f"top_k:{probe.retrieval_options.get('top_k')}")
    else:
        documents = probe.context_intervention.get("documents") or []
        # The ordered context identifies the intervention; inserted passages are
        # individual parameters so that two probes sharing a distractor overlap.
        items.add("context:" + sha256_hex("|".join(str(d.get("chunk_id")) for d in documents))[:16])
        for inserted in probe.context_intervention.get("inserted_document_ids") or []:
            items.add(f"inserted:{inserted}")
    return frozenset(items)


class SimilarityIndex:
    """Caches descriptor sets and answers ``sim(a, b)`` quickly."""

    def __init__(self, query_vectors: Optional[dict[str, np.ndarray]] = None) -> None:
        self._descriptors: dict[str, frozenset[str]] = {}
        self._query_vectors = query_vectors or {}

    def desc(self, probe: CandidateProbe) -> frozenset[str]:
        cached = self._descriptors.get(probe.probe_id)
        if cached is None:
            cached = descriptors(probe)
            self._descriptors[probe.probe_id] = cached
        return cached

    def sim(self, a: CandidateProbe, b: CandidateProbe) -> float:
        da, db = self.desc(a), self.desc(b)
        union = len(da | db)
        value = (len(da & db) / union) if union else 1.0
        if (self._query_vectors and a.family == FAMILY_QUERY and b.family == FAMILY_QUERY
                and a.base_case_id == b.base_case_id):
            va, vb = self._query_vectors.get(a.probe_id), self._query_vectors.get(b.probe_id)
            if va is not None and vb is not None:
                value = max(value, float(np.clip(np.dot(va, vb), 0.0, 1.0)))
        return value

    def max_similarity(self, probe: CandidateProbe, history: list[CandidateProbe]) -> float:
        """max_{b in H} sim(a, b); 0 when the history is empty."""
        return max((self.sim(probe, other) for other in history), default=0.0)

    def novelty(self, probe: CandidateProbe, history: list[CandidateProbe]) -> float:
        """N(a) = 1 - max sim; N = 1 when nothing has been executed (Eq. 3.22)."""
        return 1.0 - self.max_similarity(probe, history)


def build_query_vectors(probes, embedder) -> dict[str, np.ndarray]:
    """Embed the modified question of every query probe (optional refinement)."""
    query_probes = [p for p in probes if p.family == FAMILY_QUERY and p.modified_query]
    if not query_probes:
        return {}
    vectors = embedder.embed([p.modified_query for p in query_probes])
    return {p.probe_id: vectors[i] for i, p in enumerate(query_probes)}
