"""Typed data contracts exchanged between components (component spec, Section 2).

Every component boundary uses one of these Pydantic models, so the generator,
executor and evaluator can never disagree about field names again (this fixes
integration issue 2 of the report, Table 4.10: probes stored ``{chunk_id, text}``
while ``run_rag`` read ``{id, document}``).
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal["pass", "fail", "indeterminate", "not_applicable"]
Severity = Literal["low", "medium", "high"]
InterventionLevel = Literal["query", "retriever_config", "context"]


class _Model(BaseModel):
    """Base model: tolerate unknown keys so older artefact files still load."""

    model_config = ConfigDict(extra="ignore")


# --------------------------------------------------------------------------- #
# Knowledge base
# --------------------------------------------------------------------------- #
class ContextDocument(_Model):
    """One passage of context: THE shared document schema (issue 2).

    The same record is produced by the retriever, stored inside context probes
    and consumed by the executor and the evaluator.
    """

    chunk_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    #: Squared Euclidean distance to the query (None for injected passages).
    distance: Optional[float] = None

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", "Unknown"))

    @property
    def similarity(self) -> Optional[float]:
        """Cosine similarity recovered from the squared distance (Eq. 3.3).

        ``d = 2 - 2 cos`` for unit vectors, hence ``cos = 1 - d/2`` (NOT ``1 - d``;
        that was integration issue 5).
        """
        return None if self.distance is None else 1.0 - self.distance / 2.0


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
class GoldEvidence(_Model):
    document_id: str
    title: str = ""
    text: str = ""
    supporting_quote: str = ""


class KeyFact(_Model):
    """An atomic fact that a correct answer must state (Eq. 3.28).

    ``match="span"``: a short fact (name, date, number) checked by normalised
    span match against ``text`` or any of ``aliases`` -- a reference-based check.
    ``match="entail"``: a longer fact checked by the entailment judge; its
    verdict is an *estimate* and is reported as such.
    """

    text: str
    match: Literal["span", "entail"] = "span"
    aliases: list[str] = Field(default_factory=list)


class BenchmarkCase(_Model):
    case_id: str
    query: str
    reference_answer: Optional[str] = None
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)
    gold_evidence_ids: list[str] = Field(default_factory=list)
    corpus_document_ids: list[str] = Field(default_factory=list)
    task_type: Optional[str] = None
    difficulty: Optional[str] = None
    key_facts: list[KeyFact] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def gold_evidence_texts(self) -> list[str]:
        return [g.text for g in self.gold_evidence]

    @property
    def gold_article_ids(self) -> set[str]:
        """Article IDs of the gold chunks (for ArticleHit@k, Eq. 3.8)."""
        return {str(a) for a in self.metadata.get("gold_article_ids", [])}


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #
class CandidateProbe(_Model):
    """A controlled, interpretable candidate experiment (report, Table 4.2)."""

    probe_id: str
    base_case_id: str
    family: str
    subtype: str
    severity: Severity = "low"
    intervention_level: InterventionLevel
    modified_query: Optional[str] = None
    retrieval_options: dict[str, Any] = Field(default_factory=dict)
    context_intervention: dict[str, Any] = Field(default_factory=dict)
    expected_contract: str
    estimated_cost: float = 1.0
    seed: int = 42
    fingerprint: str
    rationale: str = ""
    validity_checks: dict[str, Any] = Field(default_factory=dict)
    #: ``controlled_intervention`` (always, for generated probes) -- kept so a
    #: synthetic stress test is never reported as a natural corpus defect.
    tags: list[str] = Field(default_factory=lambda: ["controlled_intervention"])
    task_type: Optional[str] = None

    # -- convenience accessors ------------------------------------------------
    @property
    def context_documents(self) -> list[ContextDocument]:
        docs = self.context_intervention.get("documents") or []
        return [d if isinstance(d, ContextDocument) else ContextDocument(**d) for d in docs]

    @property
    def inserted_document_ids(self) -> list[str]:
        return list(self.context_intervention.get("inserted_document_ids") or [])

    @property
    def is_valid(self) -> bool:
        return bool(self.validity_checks.get("is_valid"))

    @property
    def is_eligible(self) -> bool:
        """Eligible for selection: valid AND (no review needed OR approved)."""
        checks = self.validity_checks
        return bool(checks.get("is_valid")) and bool(checks.get("manual_review_approved"))


# --------------------------------------------------------------------------- #
# Target system
# --------------------------------------------------------------------------- #
class RAGResult(_Model):
    """What the black box returns (component spec, Section 2.3).

    A black-box API may return only an answer; retrieval-only metrics are then
    reported as *unavailable*, never guessed.
    """

    query: str
    answer: str = ""
    retrieved_documents: Optional[list[ContextDocument]] = None
    retrieval_scores: Optional[list[float]] = None
    latency_seconds: Optional[float] = None
    token_usage: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    #: Set when the call failed (network error, rate limit...). An errored
    #: result is always evaluated as *indeterminate*.
    error: Optional[str] = None

    @property
    def context_ids(self) -> list[str]:
        return [d.chunk_id for d in (self.retrieved_documents or [])]


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
class ClaimVerdict(_Model):
    claim: str
    label: Literal["supported", "contradicted", "unsupported", "uncertain"]
    supporting_chunk_id: Optional[str] = None
    #: True when the only supporting passage is one the probe inserted.
    supported_only_by_inserted: bool = False
    method: str = "lexical"


class AnswerAssessment(_Model):
    """Probe-independent assessment of ONE answer against ONE context."""

    key_fact_recall: Optional[float] = None
    correct: Optional[bool] = None
    exact_match: Optional[float] = None
    token_f1: Optional[float] = None
    matched_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    faithfulness: Optional[float] = None
    n_claims: int = 0
    n_supported: int = 0
    n_contradicted: int = 0
    n_unsupported: int = 0
    grounded: Optional[bool] = None
    abstained: bool = False
    acknowledged_conflict: bool = False
    claims: list[ClaimVerdict] = Field(default_factory=list)
    retrieval_metrics: dict[str, Any] = Field(default_factory=dict)
    gold_position: Optional[int] = None
    #: "reference" when every decisive check was a reference-based span match,
    #: "judge" when an entailment judge had to decide.
    method: str = "reference"
    #: Which judge labelled the claims (the deterministic lexical judge or an LLM).
    claims_method: str = "lexical-judge-v1"
    judge_calls: int = 0
    indeterminate_reason: Optional[str] = None


class EvaluationObservation(_Model):
    """The record released by the evaluator (component spec, Section 2.4).

    Only ``outcome in {"pass", "fail"}`` ever reaches the reliability state.
    """

    probe_id: str
    base_case_id: str
    family: str
    subtype: str
    severity: str = "low"
    task_type: Optional[str] = None
    expected_contract: str = ""
    repeat: int = 0

    outcome: Outcome
    valid_execution: bool = True
    probe_pass: Optional[bool] = None
    failure_dimensions: list[str] = Field(default_factory=list)
    #: A failing baseline that the probe turned into a correct answer.
    improvement: bool = False

    correctness_score: Optional[float] = None
    faithfulness_score: Optional[float] = None
    grounded: Optional[bool] = None
    retrieval_metrics: dict[str, Any] = Field(default_factory=dict)
    answer_stability: Optional[float] = None
    correctness_retention: Optional[bool] = None
    abstention_appropriate: Optional[bool] = None
    confidence: Optional[float] = None
    evaluator_method: str = "reference"
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    measured_cost: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None

    answer: str = ""
    baseline_answer: str = ""
    effective_query: str = ""
    effective_context_ids: list[str] = Field(default_factory=list)

    @property
    def is_determinate(self) -> bool:
        return self.outcome in ("pass", "fail")

    @property
    def failed(self) -> bool:
        return self.outcome == "fail"

    def signature(self) -> str:
        """Failure signature sigma = (case, family, subtype, dimension, contract).

        Repeated observations of the same failure count once (Eq. 3.34 ff.).
        """
        dims = "+".join(sorted(self.failure_dimensions)) or "unspecified"
        return "|".join([self.base_case_id, self.family, self.subtype, dims, self.expected_contract])
