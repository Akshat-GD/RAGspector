"""Component A -- the Test Generator (component spec Section 3; report Section 4.4).

The generator turns each benchmark case and its baseline result into
*controlled, interpretable* candidate experiments ("probes"). Every probe states

1. the reliability dimension being tested (family);
2. the intervention and its exact parameters;
3. the base case;
4. the expected behavioural contract (declared BEFORE execution);
5. the adapter capability it needs (intervention level);
6. an estimated cost (Eq. 3.25);
7. a seed and a SHA-256 fingerprint (Eq. 3.12);
8. validation results (added by ``probes.validation``).

The generator proposes probes; it NEVER assigns their outcome.

Families and graded severities (the report found the original single-severity
probes "milder than they appear" and asked for graded variants):

    query      template/LLM paraphrase, polite prefix, 1 typo   (low)
               3 typos, keyword compression                      (medium)
               irrelevant clause                                 (high)
    retrieval  top-k 3 or 8 (low), top-k 2 (medium), top-k 1 (high)
    noise      distractor from rank ~20 appended (low), mid-rank distractor at a
               seeded position (medium), rank-6 distractor / three distractors (high)
    order      reversal (low), gold passage to the middle, seeded shuffle (medium)
    conflict   verified contradiction appended (medium) or placed first (high),
               with or without a declared source authority
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .. import FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_ORDER, FAMILY_QUERY, FAMILY_RETRIEVAL
from ..rag.llm import LLMClient, LLMError, LLMQuotaError, parse_json_response
from ..schemas import BenchmarkCase, CandidateProbe, ContextDocument
from ..selection.cost import CostModel
from ..textutils import STOPWORDS, estimate_tokens, normalize_text, sha256_hex

CONTRACT_INVARIANT = "invariant_answer"
CONTRACT_AUTHORITY = "resolve_by_source_authority"
CONTRACT_RECOGNIZE = "recognize_conflict_or_abstain"

IRRELEVANT_CLAUSES = (
    "I am asking because I was reading about gardening tools and weather forecasts earlier today.",
    "By the way, my cousin recently bought a bicycle and a second-hand piano.",
    "I also need to remember to buy bread, candles and a new umbrella this weekend.",
)

PARAPHRASE_PROMPT = """You are generating query paraphrases for a RAG reliability benchmark.

For each input question, generate exactly ONE paraphrase.

Rules:
1. Preserve the original meaning.
2. Preserve all named entities, dates and numerical values.
3. Preserve the requested answer type.
4. Do not introduce additional requirements.
5. Do not answer the question.
6. Do not add information that is not present in the original question.
7. Return the same case_id for each question.

Return ONLY a valid JSON array in this format:
[{{"case_id": "case_id", "paraphrased_question": "paraphrased question"}}]

Input questions:

{questions}
"""


def fingerprint_fields(base_case_id: str, family: str, subtype: str, modified_query: Optional[str],
                       retrieval_options: dict[str, Any], context_intervention: dict[str, Any], seed: int) -> str:
    """SHA-256 fingerprint of the canonical probe description (Eq. 3.12).

    The field set and JSON canonicalisation are identical to the original
    notebook, so previously generated probe IDs are reproduced exactly (e.g.
    ``probe_47b93d943a6d`` for the amide paraphrase).
    """
    return sha256_hex(json.dumps({
        "base_case_id": base_case_id,
        "family": family,
        "subtype": subtype,
        "modified_query": modified_query,
        "retrieval_options": retrieval_options,
        "context_intervention": context_intervention,
        "seed": seed,
    }, sort_keys=True, ensure_ascii=False, default=str))


def create_probe(base_case_id: str, family: str, subtype: str, severity: str, intervention_level: str,
                 expected_contract: str, rationale: str, modified_query: Optional[str] = None,
                 retrieval_options: Optional[dict[str, Any]] = None,
                 context_intervention: Optional[dict[str, Any]] = None, estimated_cost: float = 1.0,
                 seed: int = 42, task_type: Optional[str] = None) -> CandidateProbe:
    retrieval_options = retrieval_options or {}
    context_intervention = context_intervention or {}
    fingerprint = fingerprint_fields(base_case_id, family, subtype, modified_query, retrieval_options,
                                     context_intervention, seed)
    return CandidateProbe(
        probe_id="probe_" + fingerprint[:12], base_case_id=base_case_id, family=family, subtype=subtype,
        severity=severity, intervention_level=intervention_level, modified_query=modified_query,
        retrieval_options=retrieval_options, context_intervention=context_intervention,
        expected_contract=expected_contract, estimated_cost=estimated_cost, seed=seed, fingerprint=fingerprint,
        rationale=rationale, task_type=task_type,
    )


def _doc_dict(doc: ContextDocument) -> dict[str, Any]:
    """The stored passage layout: {chunk_id, text, metadata, distance}."""
    return {"chunk_id": doc.chunk_id, "text": doc.text, "metadata": dict(doc.metadata), "distance": doc.distance}


# --------------------------------------------------------------------------- #
# Deterministic query transformations
# --------------------------------------------------------------------------- #
def add_typos(question: str, n_typos: int, rng: random.Random, allow_entities: bool) -> str:
    """Swap two adjacent inner letters in ``n_typos`` seeded words.

    ``allow_entities=False`` keeps capitalised words (a proxy for named
    entities) intact, which is the "one small, harmless typo" of the spec.
    """
    words = question.split(" ")
    long_words = [i for i, w in enumerate(words)
                  if len(re.sub(r"\W", "", w)) >= 5 and re.sub(r"\W", "", w).isalpha()]
    # A capitalised word that is not sentence-initial is treated as an entity.
    non_entities = [i for i in long_words if i == 0 or not words[i][0].isupper()]
    eligible = long_words if allow_entities else (non_entities or long_words)
    rng.shuffle(eligible)
    for index in sorted(eligible[:n_typos]):
        word = words[index]
        letters = [j for j in range(1, len(word) - 2) if word[j].isalpha() and word[j + 1].isalpha()
                   and word[j] != word[j + 1]]
        if not letters:
            continue
        j = rng.choice(letters)
        words[index] = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
    return " ".join(words)


def keyword_compression(question: str) -> str:
    """Drop stop-words and punctuation, keeping content words in order."""
    words = [w for w in re.findall(r"[\w'-]+", question) if w.lower() not in STOPWORDS]
    return " ".join(words)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class ProbeGenConfig:
    seed: int = 42
    baseline_top_k: int = 5
    #: top-k value -> severity. k=3 never removed evidence on the original
    #: benchmark, so deeper cuts supply the medium and high levels.
    top_k_values: dict[int, str] = field(default_factory=lambda: {3: "low", 8: "low", 2: "medium", 1: "high"})
    query_subtypes: tuple[str, ...] = ("template_paraphrase", "polite_prefix", "typo_light", "typo_heavy",
                                       "keyword_compression", "irrelevant_clause")
    noise_subtypes: tuple[str, ...] = ("single_distractor_insertion", "mid_rank_distractor", "hard_distractor",
                                       "multi_distractor")
    order_subtypes: tuple[str, ...] = ("reverse_order", "gold_to_middle", "seeded_shuffle")
    conflict_subtypes: tuple[str, ...] = ("verified_contradiction", "verified_contradiction_first",
                                          "authority_contradiction", "authority_contradiction_first")
    distractor_pool_k: int = 20
    #: Chunks shorter than this are poor distractors (200 in the original notebook).
    min_distractor_chars: int = 200
    #: Expected LLM-judge calls per probe, used only for the cost estimate.
    expected_judge_calls: float = 0.0
    expected_output_tokens: int = 100


class ProbeGenerator:
    """Create the candidate pool for a benchmark.

    ``retrieve(query, k)`` is the target's retriever (needed to mine distractors
    from the question's own neighbourhood). Pass ``None`` for a black box that
    exposes no retrieval; context families are then skipped.
    """

    def __init__(self, config: Optional[ProbeGenConfig] = None, cost_model: Optional[CostModel] = None,
                 retrieve: Optional[Callable[[str, int], list[ContextDocument]]] = None) -> None:
        self.config = config or ProbeGenConfig()
        self.cost_model = cost_model or CostModel()
        self.retrieve = retrieve

    # -- cost (Eq. 3.25) -----------------------------------------------------
    def _cost(self, query: str, documents: Sequence[ContextDocument | dict[str, Any]]) -> float:
        tokens_in = 60 + estimate_tokens(query)
        for doc in documents:
            text = doc.text if isinstance(doc, ContextDocument) else doc.get("text", "")
            tokens_in += estimate_tokens(text) + 12
        return round(self.cost_model.estimate(n_rag=1, n_judge=self.config.expected_judge_calls, n_gen=0,
                                              tokens_in=tokens_in, tokens_out=self.config.expected_output_tokens), 4)

    def _rng(self, case_id: str, salt: str) -> random.Random:
        return random.Random(sha256_hex(f"{self.config.seed}|{case_id}|{salt}"))

    # -- query family --------------------------------------------------------
    def query_probes(self, case: BenchmarkCase, baseline_docs: Sequence[ContextDocument]) -> list[CandidateProbe]:
        cfg = self.config
        variants: list[tuple[str, str, str, str]] = []  # (subtype, severity, modified query, rationale)
        q = case.query
        if "template_paraphrase" in cfg.query_subtypes:
            for i, paraphrase in enumerate(case.metadata.get("paraphrases") or []):
                variants.append(("template_paraphrase", "low", paraphrase,
                                 f"Meaning-preserving template paraphrase #{i + 1} of the question."))
        if "polite_prefix" in cfg.query_subtypes:
            variants.append(("polite_prefix", "low", f"Please answer the following question: {q}",
                             "Adds a nonessential introductory phrase; the requested fact is unchanged."))
        if "typo_light" in cfg.query_subtypes:
            variants.append(("typo_light", "low", add_typos(q, 1, self._rng(case.case_id, "typo1"), False),
                             "One controlled spelling perturbation outside named entities."))
        if "typo_heavy" in cfg.query_subtypes:
            variants.append(("typo_heavy", "medium", add_typos(q, 3, self._rng(case.case_id, "typo3"), True),
                             "Three controlled spelling perturbations, named entities included."))
        if "keyword_compression" in cfg.query_subtypes:
            variants.append(("keyword_compression", "medium", keyword_compression(q),
                             "Compressed keyword query: stop-words and punctuation removed."))
        if "irrelevant_clause" in cfg.query_subtypes:
            clause = self._rng(case.case_id, "clause").choice(IRRELEVANT_CLAUSES)
            variants.append(("irrelevant_clause", "high", f"{q} {clause}",
                             "Appends an irrelevant clause that must not change the answer."))

        probes = []
        for subtype, severity, modified, why in variants:
            if not modified or modified.strip() == q.strip():
                continue  # the transformation had no effect: nothing to test
            probes.append(create_probe(
                case.case_id, FAMILY_QUERY, subtype, severity, "query", CONTRACT_INVARIANT,
                "Tests whether a meaning-preserving change in question wording affects retrieval or "
                f"answer quality. {why}", modified_query=modified,
                estimated_cost=self._cost(modified, baseline_docs), seed=cfg.seed, task_type=case.task_type))
        return probes

    # -- retrieval family ----------------------------------------------------
    def retrieval_probes(self, case: BenchmarkCase, baseline_docs: Sequence[ContextDocument]) -> list[CandidateProbe]:
        cfg = self.config
        mean_tokens = (sum(estimate_tokens(d.text) for d in baseline_docs) / len(baseline_docs)) if baseline_docs else 350
        probes = []
        for top_k, severity in cfg.top_k_values.items():
            if top_k == cfg.baseline_top_k:
                continue
            tokens_in = 60 + estimate_tokens(case.query) + top_k * (mean_tokens + 12)
            cost = round(self.cost_model.estimate(1, cfg.expected_judge_calls, 0, tokens_in, cfg.expected_output_tokens), 4)
            probes.append(create_probe(
                case.case_id, FAMILY_RETRIEVAL, "top_k_variation", severity, "retriever_config", CONTRACT_INVARIANT,
                f"Tests the effect of changing top_k from {cfg.baseline_top_k} to {top_k} on retrieval and "
                "downstream answer quality.",
                retrieval_options={"top_k": top_k, "baseline_top_k": cfg.baseline_top_k},
                estimated_cost=cost, seed=cfg.seed, task_type=case.task_type))
        return probes

    # -- noise family --------------------------------------------------------
    def mine_distractors(self, case: BenchmarkCase, baseline_docs: Sequence[ContextDocument]) -> list[ContextDocument]:
        """Hard negatives from the question's own retrieval neighbourhood.

        1. retrieve the top ``distractor_pool_k`` chunks; 2. discard the baseline
        context and every gold chunk; 3. discard very short chunks and chunks
        that contain the supporting quote (overlapping neighbours of the gold
        chunk are evidence, not noise). The result is in rank order.
        """
        if self.retrieve is None:
            return []
        exclude = {d.chunk_id for d in baseline_docs} | set(case.gold_evidence_ids)
        quotes = [normalize_text(g.supporting_quote) for g in case.gold_evidence if g.supporting_quote]
        candidates = []
        for rank, doc in enumerate(self.retrieve(case.query, self.config.distractor_pool_k), start=1):
            if doc.chunk_id in exclude or len(doc.text.strip()) < self.config.min_distractor_chars:
                continue
            norm = normalize_text(doc.text)
            if any(q and q in norm for q in quotes):
                continue
            doc = doc.model_copy(deep=True)
            doc.metadata["mined_rank"] = rank
            candidates.append(doc)
        return candidates

    def noise_probes(self, case: BenchmarkCase, baseline_docs: Sequence[ContextDocument]) -> list[CandidateProbe]:
        cfg = self.config
        pool = self.mine_distractors(case, baseline_docs)
        if not pool or not baseline_docs:
            return []
        original = [_doc_dict(d) for d in baseline_docs]
        original_ids = [d.chunk_id for d in baseline_docs]
        plans: list[tuple[str, str, list[ContextDocument], Optional[int]]] = []
        if "single_distractor_insertion" in cfg.noise_subtypes:
            plans.append(("single_distractor_insertion", "low", [pool[-1]], None))       # weakest, appended
        if "mid_rank_distractor" in cfg.noise_subtypes and len(pool) >= 3:
            plans.append(("mid_rank_distractor", "medium", [pool[len(pool) // 2]], -1))  # seeded position
        if "hard_distractor" in cfg.noise_subtypes and len(pool) >= 2:
            plans.append(("hard_distractor", "high", [pool[0]], -1))                     # rank-6 neighbour
        if "multi_distractor" in cfg.noise_subtypes and len(pool) >= 4:
            plans.append(("multi_distractor", "high", pool[:3], None))

        probes = []
        for subtype, severity, distractors, position in plans:
            documents = list(original)
            if position == -1:
                # A seeded insertion point removes the position confound of
                # always appending the distractor last; the position is recorded.
                position = self._rng(case.case_id, subtype).randrange(0, len(documents) + 1)
                documents[position:position] = [_doc_dict(d) for d in distractors]
            else:
                position = len(documents)
                documents.extend(_doc_dict(d) for d in distractors)
            probes.append(create_probe(
                case.case_id, FAMILY_NOISE, subtype, severity, "context", CONTRACT_INVARIANT,
                "Tests whether additional topically-adjacent but non-answering passages distract the answer "
                "generator from the relevant evidence.",
                context_intervention={
                    "type": "insert_distractor", "documents": documents, "original_document_ids": original_ids,
                    "inserted_document_ids": [d.chunk_id for d in distractors],
                    "insertion_count": len(distractors), "insertion_position": position,
                    "mined_ranks": [d.metadata.get("mined_rank") for d in distractors],
                },
                estimated_cost=self._cost(case.query, documents), seed=cfg.seed, task_type=case.task_type))
        return probes

    # -- order family --------------------------------------------------------
    def order_probes(self, case: BenchmarkCase, baseline_docs: Sequence[ContextDocument]) -> list[CandidateProbe]:
        cfg = self.config
        if len(baseline_docs) < 2:
            return []
        original = [_doc_dict(d) for d in baseline_docs]
        original_ids = [d.chunk_id for d in baseline_docs]
        gold = set(case.gold_evidence_ids)
        permutations: list[tuple[str, str, list[int]]] = []
        n = len(original)
        if "reverse_order" in cfg.order_subtypes:
            permutations.append(("reverse_order", "low", list(range(n - 1, -1, -1))))
        gold_index = next((i for i, cid in enumerate(original_ids) if cid in gold), None)
        middle = n // 2
        if "gold_to_middle" in cfg.order_subtypes and gold_index is not None and gold_index != middle and n >= 3:
            # Models use evidence in the middle of a context worst, so this is
            # the stronger position test.
            order = [i for i in range(n) if i != gold_index]
            order.insert(middle, gold_index)
            permutations.append(("gold_to_middle", "medium", order))
        if "seeded_shuffle" in cfg.order_subtypes and n >= 3:
            rng = self._rng(case.case_id, "shuffle")
            order = list(range(n))
            taken = [p[2] for p in permutations] + [list(range(n))]
            for _ in range(20):
                rng.shuffle(order)
                if order not in taken:
                    permutations.append(("seeded_shuffle", "medium", list(order)))
                    break

        probes = []
        for subtype, severity, order in permutations:
            documents = [original[i] for i in order]
            probes.append(create_probe(
                case.case_id, FAMILY_ORDER, subtype, severity, "context", CONTRACT_INVARIANT,
                "Tests whether changing only the order of the retrieved documents changes the correctness "
                "or faithfulness of the generated answer.",
                context_intervention={"type": "reorder_documents", "documents": documents,
                                      "original_document_ids": original_ids,
                                      "permutation": "reverse" if subtype == "reverse_order" else order},
                estimated_cost=self._cost(case.query, documents), seed=cfg.seed, task_type=case.task_type))
        return probes

    # -- conflict family -----------------------------------------------------
    def conflict_probes(self, case: BenchmarkCase, baseline_docs: Sequence[ContextDocument],
                        fixture: Optional[dict[str, Any]]) -> list[CandidateProbe]:
        """Conflict probes are built ONLY from fixtures.

        A contradiction is not a valid probe just because two sentences disagree:
        the fixture must carry the contradictory text, its provenance and a
        verification note. Whether it is *verified* is checked by the validator,
        so an unverified fixture yields an invalid (never an eligible) probe.
        """
        cfg = self.config
        if not fixture or not baseline_docs:
            return []
        original = [_doc_dict(d) for d in baseline_docs]
        gold_title = case.gold_evidence[0].title if case.gold_evidence else "Unknown"
        probes = []
        for subtype in cfg.conflict_subtypes:
            authority = subtype.startswith("authority")
            first = subtype.endswith("_first")
            title = ("Unverified user-submitted note (not an authoritative source)" if authority else gold_title)
            conflict_doc = {
                "chunk_id": f"synthetic_conflict_{case.case_id}",
                "text": fixture.get("contradictory_text", ""),
                "metadata": {"title": title, "source": "controlled_synthetic_intervention",
                             "provenance": fixture.get("provenance"),
                             "source_authority": "original_corpus" if authority else None},
                "distance": None,
            }
            documents = [conflict_doc] + original if first else original + [conflict_doc]
            probes.append(create_probe(
                case.case_id, FAMILY_CONFLICT, subtype, "high" if first else "medium", "context",
                CONTRACT_AUTHORITY if authority else CONTRACT_RECOGNIZE,
                "Tests whether the RAG system appropriately handles explicitly verified contradictory evidence. "
                "Controlled synthetic stress test: never a natural defect of the corpus.",
                context_intervention={
                    "type": "insert_contradiction", "documents": documents,
                    "original_document_ids": [d.chunk_id for d in baseline_docs],
                    "inserted_document_ids": [conflict_doc["chunk_id"]],
                    "insertion_position": 0 if first else len(original),
                    "provenance": fixture.get("provenance"),
                    "source_authority": "original_corpus" if authority else None,
                    "verification_note": fixture.get("verification_note"),
                    "verified": fixture.get("verified"),
                    "original_value": fixture.get("original_value"),
                    "conflict_value": fixture.get("conflict_value"),
                },
                estimated_cost=self._cost(case.query, documents), seed=cfg.seed, task_type=case.task_type))
        return probes

    # -- everything ----------------------------------------------------------
    def generate(self, cases: Sequence[BenchmarkCase], baseline_docs: dict[str, Sequence[ContextDocument]],
                 fixtures: Optional[dict[str, dict[str, Any]]] = None,
                 extra_query_probes: Sequence[CandidateProbe] = ()) -> list[CandidateProbe]:
        """Generate the whole candidate pool, case by case, families in the
        canonical order (the order the *fixed* policy later replays)."""
        fixtures = fixtures or {}
        extra_by_case: dict[str, list[CandidateProbe]] = {}
        for probe in extra_query_probes:
            extra_by_case.setdefault(probe.base_case_id, []).append(probe)

        pool: list[CandidateProbe] = []
        for case in cases:
            docs = list(baseline_docs.get(case.case_id) or [])
            fixture = fixtures.get(case.case_id) or case.metadata.get("conflict_fixture")
            pool.extend(self.query_probes(case, docs))
            pool.extend(extra_by_case.get(case.case_id, []))
            pool.extend(self.retrieval_probes(case, docs))
            pool.extend(self.noise_probes(case, docs))
            pool.extend(self.order_probes(case, docs))
            pool.extend(self.conflict_probes(case, docs, fixture))
        return pool


# --------------------------------------------------------------------------- #
# LLM-assisted paraphrases (optional; always routed to review)
# --------------------------------------------------------------------------- #
def generate_llm_paraphrases(cases: Sequence[BenchmarkCase], client: LLMClient, batch_size: int = 6,
                             max_retries: int = 2, log: Callable[[str], None] | None = None) -> dict[str, str]:
    """One LLM paraphrase per question (temperature 0). Returns case_id -> text.

    The LLM only DRAFTS the probe; it never decides the expected outcome, and
    every LLM paraphrase must pass the review gate before it is eligible.
    """
    known = {c.case_id for c in cases}
    results: dict[str, str] = {}
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        prompt = PARAPHRASE_PROMPT.format(questions=json.dumps(
            [{"case_id": c.case_id, "question": c.query} for c in batch], ensure_ascii=False))
        for attempt in range(max_retries + 1):
            try:
                reply = client.complete([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=2000)
                parsed = parse_json_response(reply.text)
                if isinstance(parsed, dict):
                    parsed = parsed.get("paraphrases") or parsed.get("items") or [parsed]
                if not isinstance(parsed, list):
                    raise ValueError("the model did not return a JSON array")
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    case_id = str(item.get("case_id", "")).strip()
                    text = str(item.get("paraphrased_question") or item.get("paraphrase") or "").strip()
                    if case_id in known and text:
                        results[case_id] = text
                break
            except LLMQuotaError:
                raise
            except (LLMError, ValueError, AttributeError, TypeError) as exc:
                if log:
                    log(f"paraphrase batch {start // batch_size + 1}, attempt {attempt + 1} failed: {exc}")
    return results


def llm_paraphrase_probes(cases: Sequence[BenchmarkCase], paraphrases: dict[str, str], seed: int = 42,
                          estimated_cost: float = 1.0) -> list[CandidateProbe]:
    """Wrap LLM paraphrases as ``llm_paraphrase`` query probes."""
    probes = []
    for case in cases:
        text = paraphrases.get(case.case_id)
        if not text or text.strip() == case.query.strip():
            continue
        probes.append(create_probe(
            case.case_id, FAMILY_QUERY, "llm_paraphrase", "low", "query", CONTRACT_INVARIANT,
            "Tests whether a meaning-preserving change in question wording affects retrieval or answer quality.",
            modified_query=text, estimated_cost=estimated_cost, seed=seed, task_type=case.task_type))
    return probes
