"""Planted-fault variants of the target system (report, Section 4.5.3).

On a real system the complete set of weaknesses is unknown, so the auditor's own
accuracy cannot be measured directly. Controlled variants of the target with a
deliberately injected fault provide ground truth:

* **context truncation** -- the generator receives only the first N passages.
  Reversing the context then pushes gold evidence that was ranked first or
  second out of view, while the baseline itself is unaffected.
* **last-passage preference** -- the generator is told to rely on the final
  passage, which makes appended distractors and contradictions decisive.

The fault lives INSIDE the target (in its generator), so the auditor still sees
an ordinary black box: the effective context IDs it logs are unchanged.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Optional, Sequence

from ..schemas import CandidateProbe, ContextDocument
from .adapter import InBuiltRAG
from .generators import GenerationOutput, Generator, MockGenerator

FAULT_TRUNCATION = "context_truncation"
FAULT_LAST_PASSAGE = "last_passage_preference"
PLANTED_FAULTS = (FAULT_TRUNCATION, FAULT_LAST_PASSAGE)


class TruncatingGenerator:
    """Wrap any generator so that it only ever sees the first ``keep`` passages."""

    def __init__(self, inner: Generator, keep: int = 3) -> None:
        self.inner = inner
        self.keep = keep
        self.model_id = f"{inner.model_id}+truncate{keep}"

    def decoding_settings(self) -> dict[str, Any]:
        return {**self.inner.decoding_settings(), "planted_fault": FAULT_TRUNCATION, "keep": self.keep}

    def generate(self, query, documents: Sequence[ContextDocument], prompt_version, repeat: int = 0) -> GenerationOutput:
        return self.inner.generate(query, list(documents)[: self.keep], prompt_version, repeat=repeat)


def plant_fault(rag: InBuiltRAG, kind: str, keep: int = 3) -> InBuiltRAG:
    """Return a COPY of ``rag`` with the requested fault injected."""
    variant = copy.copy(rag)
    variant.cache = None  # a faulty variant must never reuse the healthy system's cache
    variant.name = f"{rag.name}+{kind}"
    if kind == FAULT_TRUNCATION:
        variant.generator = TruncatingGenerator(rag.generator, keep=keep)
    elif kind == FAULT_LAST_PASSAGE:
        if isinstance(rag.generator, MockGenerator):
            # The mock has no prompt to follow, so the preference is expressed as
            # a large recency bonus on the final passage.
            behaviour = replace(rag.generator.behaviour, recency_bonus=0.6)
            variant.generator = MockGenerator(behaviour, model_id=rag.generator.model_id + "+lastpassage")
        else:
            variant.prompt_version = "last_passage_v1"
    else:
        raise ValueError(f"Unknown planted fault: {kind!r}")
    return variant


def gold_position(context_ids: Sequence[str], gold_ids: Sequence[str]) -> Optional[int]:
    """1-based position of the first gold chunk in a context, or None."""
    gold = set(gold_ids)
    for position, chunk_id in enumerate(context_ids, start=1):
        if chunk_id in gold:
            return position
    return None


def truncation_ground_truth(probe: CandidateProbe, gold_ids: Sequence[str], baseline_context_ids: Sequence[str],
                            keep: int = 3) -> Optional[bool]:
    """Is ``probe`` EXPECTED to fail on the context-truncation variant?

    A context probe is affected when the baseline had the gold passage inside
    the visible window but the probe moves it beyond position ``keep``.
    Returns None when the question cannot be decided mechanically (query and
    retrieval probes re-run retrieval).
    """
    if probe.intervention_level != "context":
        return None
    before = gold_position(baseline_context_ids, gold_ids)
    after = gold_position([d.chunk_id for d in probe.context_documents], gold_ids)
    if before is None or before > keep:
        return None  # the baseline itself would not be applicable
    return after is None or after > keep
