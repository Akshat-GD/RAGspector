"""Target RAG system and its intervention interface (report, Section 4.3; FR4, FR5).

The auditor talks to the system under test only through ``TargetAdapter``:

    capabilities() -> subset of {"query_override", "top_k_override", "context_override"}
    run(query, top_k=None, context=None) -> RAGResult

Auditing a different RAG pipeline therefore needs a new adapter, not changes to
the auditor. ``InBuiltRAG`` is the built-in baseline pipeline; ``HTTPRAGAdapter``
wraps an external RAG API; ``QueryOnlyAdapter`` models a black box that accepts
only a question.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

from ..io import append_jsonl, iter_jsonl
from ..kb.embeddings import Embedder
from ..kb.vector_store import VectorStore
from ..schemas import ContextDocument, RAGResult
from ..textutils import sha256_hex
from .generators import Generator
from .llm import LLMError, LLMQuotaError

CAP_QUERY = "query_override"
CAP_TOP_K = "top_k_override"
CAP_CONTEXT = "context_override"
ALL_CAPABILITIES = frozenset({CAP_QUERY, CAP_TOP_K, CAP_CONTEXT})

#: Hook required by each intervention level.
REQUIRED_CAPABILITY = {"query": CAP_QUERY, "retriever_config": CAP_TOP_K, "context": CAP_CONTEXT}


class TargetAdapter(Protocol):
    """The adapter contract (report, Section 4.3)."""

    name: str
    baseline_top_k: int

    def capabilities(self) -> set[str]: ...

    def run(self, query: str, top_k: Optional[int] = None,
            context: Optional[Sequence[ContextDocument]] = None, repeat: int = 0) -> RAGResult: ...

    def describe(self) -> dict[str, Any]: ...


class ResponseCache:
    """Disk cache so repeated or replayed probes are never billed twice.

    The key hashes the model ID, decoding settings, prompt version, effective
    query, effective context IDs and the repeat index (report, Section 4.3).
    """

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path else None
        self._items: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        if self.path and self.path.exists():
            for row in iter_jsonl(self.path):
                self._items[row["key"]] = row["result"]

    def get(self, key: str) -> Optional[RAGResult]:
        row = self._items.get(key)
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        result = RAGResult.model_validate(row)
        result.metadata["cache_hit"] = True
        return result

    def put(self, key: str, result: RAGResult) -> None:
        payload = result.model_dump(mode="json")
        self._items[key] = payload
        if self.path:
            append_jsonl({"key": key, "result": payload}, self.path)

    def __len__(self) -> int:
        return len(self._items)


class InBuiltRAG:
    """query -> retriever -> context builder -> generator -> answer.

    Baselines and probes go through the SAME ``run`` method with the SAME prompt
    and decoding settings, so the only difference between a baseline and a probe
    is the declared intervention.
    """

    def __init__(self, embedder: Embedder, store: VectorStore, generator: Generator, baseline_top_k: int = 5,
                 prompt_version: str = "permissive_v1", cache: Optional[ResponseCache] = None,
                 name: str = "in-built-rag") -> None:
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.baseline_top_k = baseline_top_k
        self.prompt_version = prompt_version
        self.cache = cache
        self.name = name

    def capabilities(self) -> set[str]:
        return set(ALL_CAPABILITIES)

    def describe(self) -> dict[str, Any]:
        return {
            "system_id": self.name,
            "model_id": self.generator.model_id,
            "prompt_version": self.prompt_version,
            "decoding": self.generator.decoding_settings(),
            "embedder": self.embedder.name,
            "index": self.store.name,
            "index_size": self.store.count(),
            "baseline_top_k": self.baseline_top_k,
            "capabilities": sorted(self.capabilities()),
        }

    def retrieve(self, query: str, top_k: int) -> list[ContextDocument]:
        """Embed the query with the same encoder as the chunks and search (Eq. 3.4)."""
        return self.store.query(self.embedder.embed([query])[0], top_k)

    def _cache_key(self, query: str, context_ids: Sequence[str], retrieval: dict[str, Any], repeat: int) -> str:
        return sha256_hex({
            "model": self.generator.model_id,
            "decoding": self.generator.decoding_settings(),
            "prompt": self.prompt_version,
            "query": query,
            "context_ids": list(context_ids),
            "retrieval": retrieval,
            "repeat": repeat,
        })

    def run(self, query: str, top_k: Optional[int] = None,
            context: Optional[Sequence[ContextDocument]] = None, repeat: int = 0) -> RAGResult:
        started = time.perf_counter()
        if context is None:
            effective_k = top_k if top_k is not None else self.baseline_top_k
            documents = self.retrieve(query, effective_k)
            retrieval_performed, retrieval_options = True, {"top_k": effective_k}
        else:
            # Context override: retrieval is skipped and the given passages are
            # used in the given order.
            documents = [d if isinstance(d, ContextDocument) else ContextDocument(**d) for d in context]
            retrieval_performed, retrieval_options = False, {}

        context_ids = [d.chunk_id for d in documents]
        metadata = {
            "effective_query": query,
            "effective_context_ids": context_ids,
            "applied_retrieval_options": retrieval_options,
            "retrieval_performed": retrieval_performed,
            "context_override_used": context is not None,
            "prompt_version": self.prompt_version,
            "system_id": self.name,
            "repeat": repeat,
        }

        key = self._cache_key(query, context_ids, retrieval_options, repeat)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached

        try:
            output = self.generator.generate(query, documents, self.prompt_version, repeat=repeat)
        except LLMQuotaError:
            raise  # no request can succeed until the quota resets: stop the stage (progress is saved)
        except LLMError as exc:
            # A failed request is reported, never hidden and never cached.
            return RAGResult(query=query, retrieved_documents=documents,
                             latency_seconds=time.perf_counter() - started, metadata=metadata, error=str(exc))
        if not (output.answer or "").strip():
            return RAGResult(query=query, retrieved_documents=documents,
                             latency_seconds=time.perf_counter() - started, metadata=metadata,
                             error="empty answer from the generator")

        metadata.update({"model_id": output.model or self.generator.model_id, "provider": output.provider,
                         "decoding": output.decoding, "timestamp": output.timestamp, "cache_hit": False,
                         "finish_reason": output.finish_reason})
        result = RAGResult(
            query=query,
            answer=output.answer,
            retrieved_documents=documents,
            retrieval_scores=[d.similarity for d in documents] if retrieval_performed else None,
            latency_seconds=time.perf_counter() - started,
            token_usage=output.usage,
            metadata=metadata,
        )
        if self.cache is not None:
            self.cache.put(key, result)
        return result


class QueryOnlyAdapter:
    """A black box that accepts only a question and returns only an answer.

    Wrapping any adapter with this class shows how RAGspector degrades
    gracefully: only query probes are eligible, and retrieval metrics are
    reported as unavailable rather than estimated.
    """

    def __init__(self, inner: TargetAdapter) -> None:
        self._inner = inner
        self.name = f"{inner.name}[query-only]"
        self.baseline_top_k = inner.baseline_top_k

    def capabilities(self) -> set[str]:
        return {CAP_QUERY}

    def describe(self) -> dict[str, Any]:
        return {**self._inner.describe(), "system_id": self.name, "capabilities": [CAP_QUERY]}

    def run(self, query, top_k=None, context=None, repeat: int = 0) -> RAGResult:
        if top_k is not None or context is not None:
            return RAGResult(query=query, error="unsupported intervention for a query-only adapter",
                             metadata={"effective_query": query})
        result = self._inner.run(query, repeat=repeat)
        return RAGResult(query=query, answer=result.answer, retrieved_documents=None, retrieval_scores=None,
                         latency_seconds=result.latency_seconds, token_usage=result.token_usage,
                         metadata={"effective_query": query, "retrieval_performed": None,
                                   "context_override_used": False, "system_id": self.name}, error=result.error)


class HTTPRAGAdapter:
    """Adapter for an external RAG service exposed over HTTP.

    The service receives ``{"query": ..., "top_k": ..., "context": [...]}`` and
    must answer with ``{"answer": ..., "documents": [{"chunk_id", "text", ...}]}``.
    ``documents`` is optional; declare only the hooks the service really honours.
    """

    def __init__(self, url: str, capabilities: Sequence[str] = (CAP_QUERY,), baseline_top_k: int = 5,
                 name: str = "external-rag", timeout: float = 120.0, headers: Optional[dict[str, str]] = None) -> None:
        unknown = set(capabilities) - ALL_CAPABILITIES
        if unknown:
            raise ValueError(f"Unknown capabilities: {sorted(unknown)}")
        self.url = url
        self._capabilities = set(capabilities)
        self.baseline_top_k = baseline_top_k
        self.name = name
        self.timeout = timeout
        self._headers = {"Content-Type": "application/json", **(headers or {})}

    def capabilities(self) -> set[str]:
        return set(self._capabilities)

    def describe(self) -> dict[str, Any]:
        return {"system_id": self.name, "model_id": "external", "prompt_version": "external",
                "index": self.url, "capabilities": sorted(self._capabilities), "baseline_top_k": self.baseline_top_k}

    def run(self, query, top_k=None, context=None, repeat: int = 0) -> RAGResult:
        started = time.perf_counter()
        payload: dict[str, Any] = {"query": query}
        if top_k is not None:
            payload["top_k"] = top_k
        if context is not None:
            payload["context"] = [ContextDocument.model_validate(d).model_dump(mode="json") for d in context]
        metadata = {"effective_query": query, "system_id": self.name, "repeat": repeat,
                    "context_override_used": context is not None}
        try:
            request = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                             headers=self._headers, method="POST")
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # network errors become indeterminate outcomes
            return RAGResult(query=query, latency_seconds=time.perf_counter() - started, metadata=metadata,
                             error=f"{type(exc).__name__}: {exc}")
        documents = None
        if isinstance(body.get("documents"), list):
            documents = [ContextDocument.model_validate(d) for d in body["documents"]]
            metadata["effective_context_ids"] = [d.chunk_id for d in documents]
            metadata["retrieval_performed"] = context is None
            if context is None:
                metadata["applied_retrieval_options"] = {"top_k": top_k if top_k is not None else self.baseline_top_k}
        return RAGResult(query=query, answer=str(body.get("answer", "")), retrieved_documents=documents,
                         latency_seconds=time.perf_counter() - started, token_usage=body.get("usage"),
                         metadata=metadata)
