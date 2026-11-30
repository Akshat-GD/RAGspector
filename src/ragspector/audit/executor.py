"""The Test Executor (report, Section 4.3; FR10).

The executor applies a probe's intervention through the adapter's hooks and then
CONFIRMS that the intervention demonstrably took effect. An outcome is used only
if it did:

* query probes      the effective query equals the probe's modified question;
* retrieval probes  retrieval ran with the requested k and returned k chunks;
* context probes    retrieval was skipped and the effective context IDs equal
                    the probe's document IDs, in the probe's order.

Otherwise the outcome is *indeterminate* and the reason is logged. Baselines and
probes share one execution path with identical decoding settings.
"""

from __future__ import annotations

from typing import Optional

from ..rag.adapter import REQUIRED_CAPABILITY, TargetAdapter
from ..schemas import BenchmarkCase, CandidateProbe, RAGResult


def run_baseline(adapter: TargetAdapter, case: BenchmarkCase, repeat: int = 0) -> RAGResult:
    """Unperturbed run: original question, baseline depth, no context override."""
    return adapter.run(case.query, repeat=repeat)


def execute_probe(adapter: TargetAdapter, probe: CandidateProbe, case: BenchmarkCase, repeat: int = 0) -> RAGResult:
    """Map the probe family to its hook and call the target system."""
    required = REQUIRED_CAPABILITY.get(probe.intervention_level)
    if required not in adapter.capabilities():
        return RAGResult(query=case.query, error=f"adapter does not support {required}",
                         metadata={"effective_query": case.query})
    if probe.intervention_level == "query":
        return adapter.run(probe.modified_query or "", repeat=repeat)
    if probe.intervention_level == "retriever_config":
        return adapter.run(case.query, top_k=int(probe.retrieval_options["top_k"]), repeat=repeat)
    return adapter.run(case.query, context=probe.context_documents, repeat=repeat)


def confirm_intervention(probe: CandidateProbe, case: BenchmarkCase, result: RAGResult) -> tuple[bool, str]:
    """Return ``(confirmed, reason)`` for an executed probe."""
    if result.error:
        return False, f"execution error: {result.error}"
    meta = result.metadata

    if probe.intervention_level == "query":
        effective = meta.get("effective_query")
        if effective != probe.modified_query:
            return False, "effective query differs from the probe's modified question"
        if effective == case.query:
            return False, "effective query equals the original question"
        return True, "effective query equals the modified question"

    if probe.intervention_level == "retriever_config":
        requested = probe.retrieval_options.get("top_k")
        applied: Optional[int] = (meta.get("applied_retrieval_options") or {}).get("top_k")
        if not meta.get("retrieval_performed"):
            return False, "retrieval did not run"
        if applied != requested:
            return False, f"retrieval ran with top_k={applied}, requested {requested}"
        returned = len(result.retrieved_documents or [])
        if returned != requested:
            return False, f"retrieval returned {returned} chunks, requested {requested}"
        return True, f"retrieval ran with top_k={requested} and returned {returned} chunks"

    # context probes
    expected_ids = [d.chunk_id for d in probe.context_documents]
    if meta.get("retrieval_performed"):
        return False, "retrieval ran although the context was overridden"
    effective_ids = list(meta.get("effective_context_ids") or [])
    if effective_ids != expected_ids:
        return False, "effective context IDs differ from the probe's documents (or their order)"
    return True, "retrieval skipped; effective context equals the probe's documents in order"
