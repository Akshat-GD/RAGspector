"""Rule-based probe validation (report, Table 4.3; component spec Section 3.3).

A generated probe is eligible for selection only when it

* passes every structural rule below,
* is supported by the target adapter's capabilities,
* has a non-empty expected contract,
* does not exceed the configured limits, and
* (for semantically sensitive probes) has been approved by the review gate.

The rules check structure and mechanics; they cannot judge meaning. That is why
LLM paraphrases, mined distractors and contradiction fixtures additionally go
through ``probes.review``.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Optional, Sequence

from .. import FAMILIES, FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_ORDER, FAMILY_QUERY, SEVERITIES
from ..rag.adapter import REQUIRED_CAPABILITY
from ..schemas import BenchmarkCase, CandidateProbe
from ..textutils import normalize_text

MAX_QUERY_LENGTH = 2000
MAX_CONTEXT_CHARS = 30000
MAX_TOP_K = 20

#: Subtypes that are fully mechanical or correct by construction and therefore
#: need no human look. Everything else in the query/noise/conflict families is
#: routed to review (Table 4.3, "Review routing").
AUTO_APPROVED_QUERY_SUBTYPES = {"template_paraphrase", "polite_prefix", "typo_light", "typo_heavy",
                                "keyword_compression", "irrelevant_clause"}


def needs_manual_review(probe: CandidateProbe) -> bool:
    if probe.family == FAMILY_QUERY:
        return probe.subtype not in AUTO_APPROVED_QUERY_SUBTYPES
    return probe.family in (FAMILY_NOISE, FAMILY_CONFLICT)


def validate_probe(probe: CandidateProbe, cases_by_id: dict[str, BenchmarkCase], seen_fingerprints: set[str],
                   capabilities: Iterable[str], baseline_top_k: int = 5) -> CandidateProbe:
    """Validate one probe in place and return it.

    ``validity_checks`` afterwards holds ``is_valid``, ``errors``,
    ``manual_review_required`` and ``manual_review_approved``.
    """
    errors: list[str] = []
    capabilities = set(capabilities)

    # 1. Required fields.
    for field_name in ("probe_id", "base_case_id", "family", "subtype", "severity", "intervention_level",
                       "expected_contract", "fingerprint"):
        if not getattr(probe, field_name, None):
            errors.append(f"Missing field: {field_name}")
    if probe.family not in FAMILIES:
        errors.append(f"Unknown probe family: {probe.family}")
    if probe.severity not in SEVERITIES:
        errors.append(f"Unknown severity: {probe.severity}")

    # 2. Known base case.
    case = cases_by_id.get(probe.base_case_id)
    if case is None:
        errors.append("Unknown base benchmark case")

    # 3. Expected contract present and unambiguous.
    if not (probe.expected_contract or "").strip():
        errors.append("Missing expected behavioural contract")

    # 4. Exact duplicates are excluded (repeats must be scheduled with a new seed).
    if probe.fingerprint in seen_fingerprints:
        errors.append("Duplicate candidate probe")

    # 5. Query interventions.
    if probe.intervention_level == "query":
        modified = probe.modified_query
        if not modified or not modified.strip():
            errors.append("Modified query is empty")
        elif len(modified) > MAX_QUERY_LENGTH:
            errors.append("Modified query exceeds size limit")
        elif case is not None:
            if modified.strip() == case.query.strip():
                errors.append("Query was not modified")
            # Leakage: the probe must not smuggle the reference answer into the input.
            original_norm, modified_norm = normalize_text(case.query), normalize_text(modified)
            for fact in case.key_facts:
                fact_norm = normalize_text(fact.text)
                if fact_norm and len(fact_norm) >= 3 and fact_norm in modified_norm and fact_norm not in original_norm:
                    errors.append("Modified query leaks the reference answer")
                    break

    # 6. Retrieval configuration.
    if probe.intervention_level == "retriever_config":
        top_k = probe.retrieval_options.get("top_k")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            errors.append("Invalid top_k configuration")
        elif top_k == baseline_top_k:
            errors.append("No change from baseline top_k")
        elif top_k > MAX_TOP_K:
            errors.append("top_k exceeds configured limit")

    # 7. Context interventions.
    if probe.intervention_level == "context":
        intervention = probe.context_intervention or {}
        documents = intervention.get("documents") or []
        if not documents:
            errors.append("Context intervention has no documents")
        else:
            if any(not (doc.get("text") or "").strip() for doc in documents):
                errors.append("Context contains an empty document")
            if any(not doc.get("chunk_id") for doc in documents):
                errors.append("Context document without chunk_id")
            if sum(len(doc.get("text") or "") for doc in documents) > MAX_CONTEXT_CHARS:
                errors.append("Context exceeds configured size limit")
        original_ids = list(intervention.get("original_document_ids") or [])
        inserted_ids = list(intervention.get("inserted_document_ids") or [])
        context_ids = [doc.get("chunk_id") for doc in documents]

        if probe.family == FAMILY_NOISE:
            if not inserted_ids:
                errors.append("No distractor was inserted")
            if set(inserted_ids) & set(original_ids):
                errors.append("Distractor duplicates original context")
            if case is not None and set(inserted_ids) & set(case.gold_evidence_ids):
                errors.append("Distractor is a gold evidence chunk")
            if not set(inserted_ids) <= set(context_ids):
                errors.append("Inserted distractor missing from context")

        if probe.family == FAMILY_ORDER:
            if Counter(context_ids) != Counter(original_ids):
                errors.append("Context permutation changes the document set")
            elif context_ids == original_ids:
                errors.append("Context order was not changed")
            elif probe.subtype == "reverse_order" and context_ids != list(reversed(original_ids)):
                errors.append("Context permutation is incorrect")

        if probe.family == FAMILY_CONFLICT:
            # Verified-fixture rule: text, provenance and a verification note
            # must be present and the fixture must be explicitly verified.
            conflict_docs = [d for d in documents if d.get("chunk_id") in set(inserted_ids)]
            if not inserted_ids or not conflict_docs:
                errors.append("No contradiction was inserted")
            if not intervention.get("provenance"):
                errors.append("Missing fixture field: provenance")
            if not intervention.get("verification_note"):
                errors.append("Missing fixture field: verification_note")
            if intervention.get("verified") is not True:
                errors.append("Conflict fixture must be manually verified first")
            if probe.expected_contract == "resolve_by_source_authority" and not intervention.get("source_authority"):
                errors.append("Authority contract without declared source authority")

    # 8. The adapter must support the required hook.
    required = REQUIRED_CAPABILITY.get(probe.intervention_level)
    if required is None or required not in capabilities:
        errors.append("Unsupported intervention capability")

    # 9. Review routing.
    review_required = needs_manual_review(probe)
    is_valid = not errors
    probe.validity_checks = {
        "is_valid": is_valid,
        "errors": errors,
        "manual_review_required": review_required,
        "manual_review_approved": not review_required,
        "review_source": None if review_required else "automatic (mechanical probe)",
    }
    if is_valid:
        seen_fingerprints.add(probe.fingerprint)
    return probe


def validate_pool(probes: Sequence[CandidateProbe], cases: Sequence[BenchmarkCase], capabilities: Iterable[str],
                  baseline_top_k: int = 5) -> list[CandidateProbe]:
    """Validate a whole pool; duplicates are detected across the pool."""
    cases_by_id = {c.case_id: c for c in cases}
    seen: set[str] = set()
    return [validate_probe(p, cases_by_id, seen, capabilities, baseline_top_k) for p in probes]


def eligible_probes(probes: Sequence[CandidateProbe]) -> list[CandidateProbe]:
    return [p for p in probes if p.is_eligible]


def pool_version(probes: Sequence[CandidateProbe]) -> str:
    """Version of a frozen pool: a hash of its sorted probe IDs (Section 4.5.1)."""
    from ..textutils import sha256_hex

    return sha256_hex("\n".join(sorted(p.probe_id for p in probes)))[:16]


def pool_summary(probes: Sequence[CandidateProbe]) -> dict[str, dict[str, int]]:
    """Counts per family: generated / valid / eligible (cf. Table 5.5)."""
    summary: dict[str, dict[str, int]] = {}
    for probe in probes:
        row = summary.setdefault(probe.family, {"generated": 0, "valid": 0, "review_required": 0, "eligible": 0})
        row["generated"] += 1
        row["valid"] += int(probe.is_valid)
        row["review_required"] += int(bool(probe.validity_checks.get("manual_review_required")))
        row["eligible"] += int(probe.is_eligible)
    return summary
