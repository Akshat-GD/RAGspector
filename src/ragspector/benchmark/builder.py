"""Knowledge-base-aligned benchmark construction (report, Section 4.2.3; FR6).

Pipeline (Figure 4.3):

    sample articles -> one random chunk each -> length filter -> LLM question
    generation -> automatic checks (Eq. 3.10) -> schema conversion -> key facts
    -> verify that every gold chunk exists in the index (Eq. 3.13)

Improvements over the original notebook, all taken from the report's own
review (Table 4.10 and Section 4.2.3 "Quality observations"):

* context-dependent ("deictic") questions such as "... in this passage" are
  rejected -- in open retrieval there is no passage, so they are underspecified;
* rejection reasons are logged instead of being discarded;
* ``human_reviewed`` is no longer hard-coded to ``True`` (issue 6): it is derived
  from a review record and defaults to ``False``;
* the generator model is recorded so that circularity with the target model
  (issue 8) is visible in the artefact.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from typing import Any, Callable, Optional, Sequence

from ..kb.vector_store import VectorStore
from ..rag.llm import LLMClient, LLMError, LLMQuotaError, parse_json_response
from ..schemas import BenchmarkCase, GoldEvidence, KeyFact
from ..textutils import normalize_text, sha1_hex

VALID_TASK_TYPES = {"factual", "conceptual", "descriptive"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}

#: Phrases that presuppose a passage the retriever never sees.
DEICTIC_RE = re.compile(
    r"\b(this|the|that|above|following|given|provided)\s+(passage|text|excerpt|paragraph|article|context|document|section)\b"
    r"|\baccording to the (passage|text|excerpt|author)\b|\bin the passage\b|\bmentioned (above|here)\b",
    re.IGNORECASE,
)

QUESTION_PROMPT = """You are generating benchmark questions for evaluating a Retrieval-Augmented Generation (RAG) system.

Generate exactly ONE high-quality question for each provided source passage.

STRICT REQUIREMENTS:
1. The question must be answerable using ONLY its corresponding passage.
2. The reference answer must be factually supported by that passage.
3. Do not introduce external knowledge.
4. Do not include the answer in the question.
5. Avoid vague questions and questions with ambiguous answers.
6. The evidence_quote must be copied exactly from the passage.
7. Prefer questions that test understanding rather than simple copying of a sentence.
8. The question must be SELF-CONTAINED: it will be asked without the passage, so it must name
   its subject explicitly and must never refer to "the passage", "this text" or "the author".
9. If a passage does not support a meaningful question, mark its status as "skip".

For every passage, return an object with:
- source_id
- status: "ok" or "skip"
- question
- answer
- evidence_quote
- key_facts: a list of 1 to 4 short atomic facts that a correct answer MUST state. Prefer the
  shortest exact phrase from the passage (a name, a date, a number, a short noun phrase).
- task_type: "factual", "conceptual", or "descriptive"
- difficulty: "easy", "medium", or "hard"

Return ONLY a valid JSON array.

Input passages:

{passages}
"""


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def sample_source_passages(store: VectorStore, n_articles: int = 40, seed: int = 42, min_chars: int = 300,
                           max_chars: int = 3000) -> list[dict[str, Any]]:
    """Sample ``n_articles`` titles and one random chunk from each (seeded)."""
    article_chunks: dict[str, list[str]] = defaultdict(list)
    for chunk_id, metadata in store.iter_metadata():
        if metadata and metadata.get("title"):
            article_chunks[metadata["title"]].append(chunk_id)

    rng = random.Random(seed)
    titles = rng.sample(sorted(article_chunks), min(n_articles, len(article_chunks)))
    chunk_ids = [rng.choice(sorted(article_chunks[t])) for t in titles]

    passages = []
    for doc in store.get(chunk_ids):
        text = doc.text.strip()
        if not (min_chars <= len(text) <= max_chars):
            continue  # length filter
        passages.append({"source_id": doc.chunk_id, "title": doc.title, "text": text,
                         "article_id": str(doc.metadata.get("article_id", ""))})
    return passages


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def generate_questions(passages: Sequence[dict[str, Any]], client: LLMClient, batch_size: int = 4,
                       max_tokens: int = 3000, max_retries: int = 2,
                       log: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Ask the LLM for one question per passage, in batches, at temperature 0."""
    generated: list[dict[str, Any]] = []
    for start in range(0, len(passages), batch_size):
        batch = passages[start : start + batch_size]
        payload = [{"source_id": p["source_id"], "title": p["title"], "passage": p["text"]} for p in batch]
        prompt = QUESTION_PROMPT.format(passages=json.dumps(payload, ensure_ascii=False))
        if log:
            log(f"generating questions for passages {start + 1} to {start + len(batch)}")
        for attempt in range(max_retries + 1):
            try:
                response = client.complete([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=max_tokens)
                parsed = parse_json_response(response.text)
                if isinstance(parsed, dict):
                    parsed = next((parsed[key] for key in ("questions", "items", "results", "data")
                                   if isinstance(parsed.get(key), list)), [parsed])
                if not isinstance(parsed, list):
                    raise ValueError("the model did not return a JSON array")
                generated.extend(item for item in parsed if isinstance(item, dict))
                break
            except LLMQuotaError:
                raise
            except (LLMError, ValueError) as exc:
                if log:
                    log(f"  attempt {attempt + 1} failed: {exc}")
                if attempt == max_retries:
                    # Never fabricate: record the batch as skipped.
                    generated.extend({"source_id": p["source_id"], "status": "error", "error": str(exc)} for p in batch)
    return generated


# --------------------------------------------------------------------------- #
# Validation (Eq. 3.10)
# --------------------------------------------------------------------------- #
def normalise_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Harmless clean-up of model output before validation: string IDs,
    lower-case enumerations ("Factual" -> "factual"), stripped text, and
    ``key_facts`` as a list. Nothing is invented or repaired semantically."""
    item = dict(candidate)
    for key in ("source_id", "question", "answer", "evidence_quote"):
        if item.get(key) is not None:
            item[key] = str(item[key]).strip()
    for key in ("status", "task_type", "difficulty"):
        if item.get(key) is not None:
            item[key] = str(item[key]).strip().lower()
    facts = item.get("key_facts")
    if isinstance(facts, str):
        item["key_facts"] = [facts]
    elif facts is not None and not isinstance(facts, list):
        item["key_facts"] = []
    return item


def _contains_phrase(haystack: str, needle: str) -> bool:
    """Normalised phrase match on word boundaries ("5" is not inside "1950")."""
    needle = normalize_text(needle)
    return bool(needle) and f" {needle} " in f" {normalize_text(haystack)} "


def validate_candidate(candidate: dict[str, Any], source_lookup: dict[str, dict[str, Any]],
                       seen_questions: set[str], seen_sources: Optional[set[str]] = None) -> list[str]:
    """Return the list of validation errors (empty list = accepted).

    accept(c) = [status ok] * [quote in passage] * [no answer leakage]
                * [not a duplicate] * [valid task type] * [valid difficulty]
                * [question is self-contained]            (new rule)
                * [one question per passage]              (new rule: the case ID is derived from the passage)
    """
    if candidate.get("status") != "ok":
        return ["generation_" + str(candidate.get("status", "skipped"))]
    source = source_lookup.get(candidate.get("source_id"))
    if source is None:
        return ["unknown_source_id"]

    question = str(candidate.get("question", "")).strip()
    answer = str(candidate.get("answer", "")).strip()
    quote = str(candidate.get("evidence_quote", "")).strip()
    errors = []
    if not question:
        errors.append("missing_question")
    if not answer:
        errors.append("missing_answer")
    if not quote:
        errors.append("missing_evidence_quote")
    if errors:
        return errors

    if normalize_text(quote) not in normalize_text(source["text"]):
        errors.append("evidence_quote_not_found")
    if _contains_phrase(question, answer):
        errors.append("possible_answer_leakage")
    if normalize_text(question) in seen_questions:
        errors.append("duplicate_question")
    if candidate.get("task_type") not in VALID_TASK_TYPES:
        errors.append("invalid_task_type")
    if candidate.get("difficulty") not in VALID_DIFFICULTIES:
        errors.append("invalid_difficulty")
    if DEICTIC_RE.search(question):
        errors.append("context_dependent_question")
    if not errors and seen_sources is not None and candidate.get("source_id") in seen_sources:
        # A second question for the same passage would get the same case ID.
        errors.append("duplicate_source_passage")
    return errors


def derive_key_facts(candidate: dict[str, Any], source_text: str) -> list[KeyFact]:
    """Turn the generator's ``key_facts`` into typed facts.

    A fact that appears verbatim (after normalisation) in the source passage and
    is short is a *span* fact -- it can be checked without a judge. Anything else
    is an *entailment* fact whose verdict is reported as an estimate.
    If the generator supplied no facts, the whole reference answer becomes one
    entailment fact (never guessed span facts).
    """
    facts: list[KeyFact] = []
    seen: set[str] = set()
    for raw in candidate.get("key_facts") or []:
        if isinstance(raw, dict):   # some models return [{"fact": "..."}] instead of plain strings
            raw = raw.get("text") or raw.get("fact") or raw.get("key_fact") or ""
        text = str(raw).strip().rstrip(".").strip()
        if not text or normalize_text(text) in seen:
            continue
        seen.add(normalize_text(text))
        # Same word-boundary rule as the evaluator's span match, so a span fact
        # is always one the evaluator can actually find.
        is_span = len(text) <= 60 and _contains_phrase(source_text, text)
        facts.append(KeyFact(text=text, match="span" if is_span else "entail"))
    if not facts:
        facts.append(KeyFact(text=str(candidate.get("answer", "")).strip(), match="entail"))
    return facts[:4]


def build_cases(candidates: Sequence[dict[str, Any]], passages: Sequence[dict[str, Any]],
                generator_model: str, snapshot: str = "2023-11-01", source: str = "Wikipedia"
                ) -> tuple[list[BenchmarkCase], list[dict[str, Any]]]:
    """Validate candidates and convert the accepted ones to benchmark cases.

    Returns ``(cases, rejections)``; rejections carry the reasons (they were not
    logged in the original notebook).
    """
    source_lookup = {p["source_id"]: p for p in passages}
    seen: set[str] = set()
    seen_sources: set[str] = set()
    cases: list[BenchmarkCase] = []
    rejections: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate = normalise_candidate(candidate)
        errors = validate_candidate(candidate, source_lookup, seen, seen_sources)
        if errors:
            rejections.append({"source_id": candidate.get("source_id"), "question": candidate.get("question"),
                               "errors": errors, **({"detail": candidate["error"]} if candidate.get("error") else {})})
            continue
        seen.add(normalize_text(candidate["question"]))
        seen_sources.add(candidate["source_id"])
        src = source_lookup[candidate["source_id"]]
        cases.append(BenchmarkCase(
            case_id="wiki_" + sha1_hex(candidate["source_id"])[:12],  # Eq. 3.11
            query=candidate["question"].strip(),
            reference_answer=candidate["answer"].strip(),
            gold_evidence=[GoldEvidence(document_id=candidate["source_id"], title=src["title"], text=src["text"],
                                        supporting_quote=candidate["evidence_quote"].strip())],
            gold_evidence_ids=[candidate["source_id"]],
            corpus_document_ids=[candidate["source_id"]],
            task_type=candidate["task_type"],
            difficulty=candidate["difficulty"],
            key_facts=derive_key_facts(candidate, src["text"]),
            metadata={
                "source": source,
                "snapshot": snapshot,
                "generation_model": generator_model,
                "generation_method": "LLM-assisted",
                "question_type": "single_hop",
                "gold_article_ids": [src.get("article_id", "")],
                "human_reviewed": False,        # derived from the review log, never hard-coded
                "key_facts_reviewed": False,
            },
        ))
    return cases, rejections


def evidence_availability(cases: Sequence[BenchmarkCase], store: VectorStore) -> dict[str, Any]:
    """Eq. 3.13: fraction of gold chunk IDs that exist in the index (TC-07)."""
    gold_ids = sorted({g for case in cases for g in case.gold_evidence_ids})
    present = {d.chunk_id for d in store.get(gold_ids)}
    missing = [g for g in gold_ids if g not in present]
    return {"total": len(gold_ids), "present": len(present), "missing": missing,
            "availability": (len(present) / len(gold_ids)) if gold_ids else None}


def apply_case_reviews(cases: Sequence[BenchmarkCase], reviews: Sequence[dict[str, Any]]) -> list[BenchmarkCase]:
    """Apply a persisted review record to the benchmark (issue 6).

    Each review row: ``{"case_id", "decision": "approve"|"reject", "reviewer",
    "key_facts": [...optional corrected facts...]}``. Rejected cases are dropped;
    ``human_reviewed`` becomes true only for cases a reviewer approved.
    """
    by_id = {r["case_id"]: r for r in reviews}
    kept: list[BenchmarkCase] = []
    for case in cases:
        review = by_id.get(case.case_id)
        if review is None:
            kept.append(case)
            continue
        if review.get("decision") == "reject":
            continue
        updated = case.model_copy(deep=True)
        updated.metadata["human_reviewed"] = True
        updated.metadata["reviewer"] = review.get("reviewer", "unknown")
        if review.get("key_facts"):
            updated.key_facts = [KeyFact.model_validate(f) if isinstance(f, dict) else KeyFact(text=str(f))
                                 for f in review["key_facts"]]
            updated.metadata["key_facts_reviewed"] = True
        kept.append(updated)
    return kept


# --------------------------------------------------------------------------- #
# HotpotQA (assessed, not used for auditing -- Section 4.2.2)
# --------------------------------------------------------------------------- #
def convert_hotpotqa_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a HotpotQA (distractor setting) record to the internal schema."""
    titles = record["context"]["title"]
    sentences = record["context"]["sentences"]
    gold = []
    for title, sent_id in zip(record["supporting_facts"]["title"], record["supporting_facts"]["sent_id"]):
        if title in titles:
            article_sentences = sentences[titles.index(title)]
            if 0 <= sent_id < len(article_sentences):
                gold.append({"title": title, "sentence_id": sent_id, "text": article_sentences[sent_id]})
    return {
        "case_id": str(record["id"]),
        "query": record["question"],
        "reference_answer": record["answer"],
        "gold_evidence": gold,
        "corpus_document_ids": list(dict.fromkeys(titles)),
        "task_type": record["type"],
        "difficulty": record["level"],
        "context_documents": [{"title": t, "text": " ".join(s)} for t, s in zip(titles, sentences)],
    }


def hotpotqa_overlap(hotpot_cases: Sequence[dict[str, Any]], kb_titles: set[str]) -> dict[str, Any]:
    """Coverage of a HotpotQA subset by the knowledge base (issue 11).

    Definition of overlap: a case is *covered* when the article title of EVERY
    gold supporting fact is present in the knowledge base (so the evidence could
    in principle be retrieved). The partial figure counts gold titles one by one.
    The original script was missing from the notebook; this function makes the
    reported "about 4%" figure reproducible.
    """
    kb = {t.strip().lower() for t in kb_titles}
    covered = 0
    gold_total = 0
    gold_present = 0
    for case in hotpot_cases:
        gold_titles = {g["title"].strip().lower() for g in case.get("gold_evidence", [])}
        if not gold_titles:
            continue
        hits = len(gold_titles & kb)
        gold_total += len(gold_titles)
        gold_present += hits
        covered += int(hits == len(gold_titles))
    n = len(hotpot_cases)
    return {"cases": n, "fully_covered_cases": covered, "case_coverage": covered / n if n else None,
            "gold_titles": gold_total, "gold_titles_present": gold_present,
            "title_coverage": gold_present / gold_total if gold_total else None}
