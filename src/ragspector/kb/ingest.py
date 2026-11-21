"""Knowledge-base construction (report, Section 4.2.1; FR1-FR3).

Pipeline: streamed Wikipedia snapshot -> JSON Lines -> recursive chunking ->
embeddings -> vector store.

Fix for integration issue 1 (Table 4.10): chunk IDs are now DETERMINISTIC,
``doc_<article id>_<chunk number within the article>``, so rebuilding the index
reproduces every ID and gold-evidence references never break.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

from .chunking import RecursiveCharacterSplitter
from .embeddings import Embedder
from .vector_store import VectorStore


def stream_wikipedia(output_file: str | Path, max_articles: int = 10_000,
                     dataset_name: str = "wikimedia/wikipedia", dataset_config: str = "20231101.en",
                     split: str = "train", progress: bool = True) -> dict[str, Any]:
    """Stream the first ``max_articles`` non-empty articles to a gzip JSONL file.

    Streaming mode means the full dump is never downloaded (FR1). Records with an
    empty title or text are skipped, exactly as in the original notebook.
    """
    from datasets import load_dataset  # lazy optional dependency

    from ..io import retry_on_lock

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    iterator: Iterable = dataset
    if progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(dataset, desc="Streaming articles", total=max_articles)
        except Exception:  # pragma: no cover - tqdm is optional
            pass

    started = time.perf_counter()
    count = 0
    first_title = None
    # Written to a temporary file and renamed only when complete: an interrupted
    # download must never be mistaken for the full snapshot on the next run.
    partial = output_file.with_name(output_file.name + ".partial")
    with gzip.open(partial, "wt", encoding="utf-8") as handle:
        for article in iterator:
            if count >= max_articles:
                break
            title, text = str(article.get("title") or "").strip(), str(article.get("text") or "").strip()
            if not title or not text:
                continue  # skip empty or unusable records
            record = {"id": str(article["id"]), "title": title, "url": str(article.get("url") or "").strip(),
                      "text": text}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            first_title = first_title or title
            count += 1
    if hasattr(iterator, "close"):
        iterator.close()
    if count == 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"No articles were streamed from {dataset_name}/{dataset_config}.")
    retry_on_lock(lambda: os.replace(partial, output_file))
    return {"articles": count, "first_title": first_title, "seconds": time.perf_counter() - started,
            "dataset": dataset_name, "config": dataset_config, "path": str(output_file)}


def iter_articles(path: str | Path) -> Iterator[dict[str, Any]]:
    """Plain JSON Lines reader (replaces the deprecated LangChain JSONLoader)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def chunk_articles(articles: Iterable[dict[str, Any]], splitter: RecursiveCharacterSplitter) -> Iterator[dict[str, Any]]:
    """Yield one record per chunk with a deterministic ID and article metadata (FR2)."""
    global_index = 0
    for article in articles:
        for chunk_no, text in enumerate(splitter.split_text(article["text"])):
            yield {
                "chunk_id": f"doc_{article['id']}_{chunk_no}",
                "text": text,
                "metadata": {
                    "article_id": str(article["id"]),
                    "title": article["title"],
                    "url": article.get("url", ""),
                    "chunk_no": chunk_no,
                    "doc_index": global_index,
                    "content_length": len(text),
                },
            }
            global_index += 1


def build_knowledge_base(articles: Iterable[dict[str, Any]], embedder: Embedder, store: VectorStore,
                         splitter: Optional[RecursiveCharacterSplitter] = None, batch_size: int = 512,
                         log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Chunk, embed and index ``articles`` (FR2, FR3). Returns build statistics."""
    splitter = splitter or RecursiveCharacterSplitter()
    started = time.perf_counter()
    n_articles = 0
    n_chunks = 0
    batch: list[dict[str, Any]] = []
    seen_articles: set[str] = set()
    last_log = [started]

    def flush() -> None:
        nonlocal n_chunks
        if not batch:
            return
        vectors = embedder.embed([c["text"] for c in batch])
        store.add([c["chunk_id"] for c in batch], np.asarray(vectors), [c["text"] for c in batch],
                  [c["metadata"] for c in batch])
        n_chunks += len(batch)
        now = time.perf_counter()
        if log and now - last_log[0] >= 30.0:   # a progress line every ~30 s, not every batch
            last_log[0] = now
            rate = n_chunks / max(now - started, 1e-9)
            log(f"indexed {n_chunks} chunks from {len(seen_articles)} articles ({rate:.0f} chunks/s)")
        batch.clear()

    for chunk in chunk_articles(articles, splitter):
        seen_articles.add(chunk["metadata"]["article_id"])
        batch.append(chunk)
        if len(batch) >= batch_size:
            flush()
    flush()
    n_articles = len(seen_articles)
    return {
        "articles": n_articles,
        "chunks": n_chunks,
        "chunks_per_article": (n_chunks / n_articles) if n_articles else 0.0,
        "chunk_size": splitter.chunk_size,
        "chunk_overlap": splitter.chunk_overlap,
        "embedder": embedder.name,
        "dimension": embedder.dimension,
        "vector_store": store.name,
        "seconds": time.perf_counter() - started,
    }


def index_completeness(store: VectorStore) -> dict[str, Any]:
    """Completeness check (TC-05): page through the index and group by article."""
    per_article: dict[str, list[str]] = defaultdict(list)
    for chunk_id, metadata in store.iter_metadata():
        key = str((metadata or {}).get("article_id") or (metadata or {}).get("title") or "?")
        per_article[key].append(chunk_id)
    return {"chunks": sum(len(v) for v in per_article.values()), "articles": len(per_article),
            "article_chunks": dict(per_article)}
