"""HotpotQA as a second, human-written benchmark.

HotpotQA was not mixed into the Wikipedia index, because only about 4% of it overlapped the
project's Wikipedia index: a retrieval miss would then measure corpus coverage,
not robustness. That objection disappears when the knowledge base is built from
HotpotQA's OWN paragraphs. In the *distractor* setting every question ships with
ten paragraphs -- the supporting ones plus eight distractors -- so:

* the gold evidence is in the index by construction (availability 100%);
* questions and answers are written by people, which removes the circularity of
  a model generating its own test items (integration issue 8);
* answers are short spans, so correctness is a reference-based span check and
  needs no judge;
* every question is multi-hop (two supporting paragraphs), which the
  single-hop Wikipedia benchmark does not cover;
* the other questions' paragraphs act as natural hard negatives.

The Wikipedia benchmark remains the primary experiment; HotpotQA is reported
alongside it.

Dataset: ``hotpotqa/hotpot_qa``, configuration ``distractor``, split
``validation`` (7,405 questions). Fields used: ``id``, ``question``, ``answer``,
``type`` (bridge | comparison), ``level``, ``supporting_facts`` {title, sent_id},
``context`` {title, sentences}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from ..io import read_jsonl, write_jsonl
from ..kb.chunking import RecursiveCharacterSplitter
from ..kb.ingest import chunk_articles
from ..schemas import BenchmarkCase, GoldEvidence, KeyFact
from ..textutils import normalize_text, sha1_hex

SOURCE_TAG = "HotpotQA (distractor setting, validation split)"


def load_records(n_questions: int, seed: int = 13, cache_path: Optional[str | Path] = None,
                 dataset_name: str = "hotpotqa/hotpot_qa", config: str = "distractor",
                 split: str = "validation") -> list[dict[str, Any]]:
    """Load ``n_questions`` seeded-shuffled HotpotQA records.

    The sample is cached as JSON Lines, so later stages (and other machines) use
    exactly the same questions without contacting the Hub again.
    """
    if cache_path and Path(cache_path).exists():
        cached = read_jsonl(cache_path)
        if len(cached) >= n_questions:
            return cached[:n_questions]
    from datasets import load_dataset  # lazy optional dependency

    dataset = load_dataset(dataset_name, config, split=split).shuffle(seed=seed)
    records = []
    for record in dataset.select(range(min(n_questions, len(dataset)))):
        records.append({
            "id": str(record["id"]), "question": record["question"], "answer": record["answer"],
            "type": record["type"], "level": record["level"],
            "supporting_facts": {"title": list(record["supporting_facts"]["title"]),
                                 "sent_id": [int(i) for i in record["supporting_facts"]["sent_id"]]},
            "context": {"title": list(record["context"]["title"]),
                        "sentences": [list(s) for s in record["context"]["sentences"]]},
        })
    if cache_path:
        write_jsonl(records, cache_path)
    return records


def article_id(title: str) -> str:
    """Stable article ID derived from the paragraph title."""
    return "hp" + sha1_hex(title)[:10]


def _paragraph_text(sentences: Sequence[str]) -> str:
    return " ".join(s.strip() for s in sentences if s.strip())


def articles_from_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One article per distinct paragraph title (the first occurrence wins)."""
    articles: dict[str, dict[str, Any]] = {}
    for record in records:
        for title, sentences in zip(record["context"]["title"], record["context"]["sentences"]):
            text = _paragraph_text(sentences)
            if title in articles or not text:
                continue
            articles[title] = {"id": article_id(title), "title": title,
                               "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"), "text": text}
    return list(articles.values())


def cases_from_records(records: Sequence[dict[str, Any]], splitter: RecursiveCharacterSplitter,
                       n_cases: Optional[int] = None) -> tuple[list[BenchmarkCase], list[dict[str, Any]]]:
    """Turn HotpotQA records into benchmark cases with verified gold chunks.

    A case is kept only if EVERY supporting sentence can be located in a chunk
    of the index; otherwise it is rejected with a reason (never guessed).
    Returns ``(cases, rejections)``.
    """
    chunks_by_article: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunk_articles(articles_from_records(records), splitter):
        chunks_by_article.setdefault(chunk["metadata"]["article_id"], []).append(chunk)

    cases: list[BenchmarkCase] = []
    rejections: list[dict[str, Any]] = []
    for record in records:
        if n_cases is not None and len(cases) >= n_cases:
            break
        titles, sentences = record["context"]["title"], record["context"]["sentences"]
        answer = str(record["answer"]).strip()
        # Supporting sentences grouped by paragraph title.
        by_title: dict[str, list[str]] = {}
        problem = None
        for title, sent_id in zip(record["supporting_facts"]["title"], record["supporting_facts"]["sent_id"]):
            if title not in titles or not 0 <= sent_id < len(sentences[titles.index(title)]):
                problem = "supporting_fact_not_in_context"
                break
            by_title.setdefault(title, []).append(sentences[titles.index(title)][sent_id].strip())
        if problem is None and not by_title:
            problem = "no_supporting_facts"
        if problem is None and not answer:
            problem = "missing_answer"

        gold: list[GoldEvidence] = []
        if problem is None:
            for title, quotes in by_title.items():
                located = [c for c in chunks_by_article.get(article_id(title), [])
                           if any(normalize_text(q) and normalize_text(q) in normalize_text(c["text"]) for q in quotes)]
                if not located:
                    problem = "supporting_sentence_not_found_in_index"
                    break
                gold.extend(GoldEvidence(document_id=c["chunk_id"], title=title, text=c["text"],
                                         supporting_quote=" ".join(quotes)) for c in located)
        if problem is not None:
            rejections.append({"source_id": record["id"], "question": record["question"], "errors": [problem]})
            continue

        gold_ids = list(dict.fromkeys(g.document_id for g in gold))
        cases.append(BenchmarkCase(
            case_id="hotpot_" + sha1_hex(record["id"])[:12],
            query=record["question"].strip(),
            reference_answer=answer,
            gold_evidence=gold,
            gold_evidence_ids=gold_ids,
            corpus_document_ids=gold_ids,
            task_type=record["type"],                 # bridge | comparison
            difficulty=record["level"],
            # The answer is a short human-written span: a reference-based check.
            key_facts=[KeyFact(text=answer, match="span")],
            metadata={
                "source": SOURCE_TAG,
                "hotpot_id": record["id"],
                "generation_method": "human-written (crowd-sourced)",
                "question_type": "multi_hop",
                "gold_article_ids": [article_id(t) for t in by_title],
                "n_supporting_paragraphs": len(by_title),
                "human_reviewed": False,              # no review was recorded by THIS project
                "key_facts_reviewed": "dataset answer",
            },
        ))
    return cases, rejections
