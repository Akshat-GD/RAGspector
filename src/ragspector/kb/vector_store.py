"""Vector stores (report, Section 3.6.1 C and Section 4.2.1).

Two interchangeable back-ends implement the same small interface:

* ``NumpyVectorStore`` -- exact nearest-neighbour search over a NumPy matrix.
  Deterministic, dependency-free, and for 84,511 x 384 vectors (about 130 MB) a
  query is a single matrix-vector product. Because the search is exact, the
  top-3 list is always a prefix of the top-5 list, an assumption the report
  makes when it derives Table 5.8.
* ``ChromaVectorStore`` -- the persistent ChromaDB collection used in the
  original notebook (HNSW index, squared Euclidean distance).

Both return distances as squared Euclidean distance ``d = 2 - 2 cos`` (Eq. 3.3),
so ranking by increasing ``d`` equals ranking by decreasing cosine similarity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol, Sequence

import numpy as np

from ..schemas import ContextDocument


class VectorStore(Protocol):
    name: str

    def add(self, ids: Sequence[str], embeddings: np.ndarray, documents: Sequence[str],
            metadatas: Sequence[dict[str, Any]]) -> None: ...

    def query(self, embedding: np.ndarray, top_k: int) -> list[ContextDocument]: ...

    def get(self, ids: Sequence[str]) -> list[ContextDocument]: ...

    def count(self) -> int: ...

    def iter_metadata(self) -> Iterable[tuple[str, dict[str, Any]]]: ...


class NumpyVectorStore:
    """Exact, deterministic in-memory vector store with on-disk persistence."""

    def __init__(self, name: str = "numpy-exact") -> None:
        self.name = name
        self._ids: list[str] = []
        self._documents: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._matrix: Optional[np.ndarray] = None
        self._pending: list[np.ndarray] = []
        self._index: dict[str, int] = {}

    # -- writing -----------------------------------------------------------------
    def add(self, ids, embeddings, documents, metadatas) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError("ids, embeddings, documents and metadatas must have equal length")
        for chunk_id in ids:
            if chunk_id in self._index:
                raise ValueError(f"Duplicate chunk id: {chunk_id}")
            self._index[chunk_id] = len(self._ids)
            self._ids.append(chunk_id)
        self._documents.extend(documents)
        self._metadatas.extend(dict(m) for m in metadatas)
        self._pending.append(embeddings)

    def _materialise(self) -> np.ndarray:
        """Stack batches lazily so repeated ``add`` calls stay cheap."""
        if self._pending:
            parts = ([self._matrix] if self._matrix is not None else []) + self._pending
            self._matrix = np.vstack(parts).astype(np.float32)
            self._pending = []
        if self._matrix is None:
            self._matrix = np.zeros((0, 1), dtype=np.float32)
        return self._matrix

    # -- reading -----------------------------------------------------------------
    def count(self) -> int:
        return len(self._ids)

    def _document(self, position: int, distance: Optional[float] = None) -> ContextDocument:
        return ContextDocument(chunk_id=self._ids[position], text=self._documents[position],
                               metadata=dict(self._metadatas[position]), distance=distance)

    def query(self, embedding: np.ndarray, top_k: int) -> list[ContextDocument]:
        matrix = self._materialise()
        if matrix.shape[0] == 0:
            return []
        scores = matrix @ np.asarray(embedding, dtype=np.float32).reshape(-1)
        # Stable sort: ties are broken by insertion order, never randomly.
        order = np.argsort(-scores, kind="stable")[: max(0, top_k)]
        return [self._document(int(i), float(max(0.0, 2.0 - 2.0 * float(scores[i])))) for i in order]

    def get(self, ids: Sequence[str]) -> list[ContextDocument]:
        return [self._document(self._index[i]) for i in ids if i in self._index]

    def has(self, chunk_id: str) -> bool:
        return chunk_id in self._index

    def iter_metadata(self):
        return zip(self._ids, self._metadatas)

    def embedding_of(self, chunk_id: str) -> np.ndarray:
        return self._materialise()[self._index[chunk_id]]

    # -- persistence -------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Persist atomically: chunks first, embeddings last, each via a
        temporary file. ``exists()`` needs both files, so an interrupted save
        is never mistaken for a complete index."""
        from ..io import atomic_write

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        matrix = self._materialise()
        stale = directory / "embeddings.npy"
        if stale.exists():
            stale.unlink()   # the pair is only valid when written together

        def write_chunks(temporary: Path) -> None:
            with open(temporary, "w", encoding="utf-8") as handle:
                for chunk_id, text, meta in zip(self._ids, self._documents, self._metadatas):
                    handle.write(json.dumps({"chunk_id": chunk_id, "text": text, "metadata": meta},
                                            ensure_ascii=False) + "\n")

        def write_matrix(temporary: Path) -> None:
            with open(temporary, "wb") as handle:   # a handle: np.save would append ".npy" to a path
                np.save(handle, matrix)

        atomic_write(directory / "chunks.jsonl", write_chunks)
        atomic_write(directory / "embeddings.npy", write_matrix)
        return directory

    @classmethod
    def load(cls, directory: str | Path, name: str = "numpy-exact") -> "NumpyVectorStore":
        directory = Path(directory)
        store = cls(name=name)
        store._matrix = np.load(directory / "embeddings.npy")
        with open(directory / "chunks.jsonl", "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                store._index[row["chunk_id"]] = len(store._ids)
                store._ids.append(row["chunk_id"])
                store._documents.append(row["text"])
                store._metadatas.append(row.get("metadata", {}))
        if store._matrix.shape[0] != len(store._ids):
            raise ValueError(f"{directory}: embeddings.npy and chunks.jsonl disagree on the number of chunks "
                             "(an interrupted build?). Delete the index directory and rebuild it.")
        return store

    @staticmethod
    def exists(directory: str | Path) -> bool:
        directory = Path(directory)
        return (directory / "embeddings.npy").exists() and (directory / "chunks.jsonl").exists()


class ChromaVectorStore:
    """Persistent ChromaDB collection (the store used in the original notebook)."""

    MAX_BATCH = 5000  # below the client's reported maximum of 5,461

    def __init__(self, persist_directory: str | Path, collection_name: str = "Wikipedia_20231101_10k") -> None:
        import chromadb  # lazy: optional dependency

        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_directory))
        # Chroma's default space is squared L2, matching Eq. 3.3.
        self._collection = self._client.get_or_create_collection(name=collection_name)
        self.name = f"chromadb:{collection_name}"

    def add(self, ids, embeddings, documents, metadatas) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        for start in range(0, len(ids), self.MAX_BATCH):
            end = start + self.MAX_BATCH
            self._collection.add(
                ids=list(ids[start:end]),
                embeddings=embeddings[start:end].tolist(),
                documents=list(documents[start:end]),
                # Chroma rejects empty metadata dicts.
                metadatas=[dict(m) or {"_": ""} for m in metadatas[start:end]],
            )

    def count(self) -> int:
        return int(self._collection.count())

    def query(self, embedding: np.ndarray, top_k: int) -> list[ContextDocument]:
        result = self._collection.query(
            query_embeddings=[np.asarray(embedding, dtype=np.float32).reshape(-1).tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            ContextDocument(chunk_id=cid, text=doc, metadata=dict(meta or {}), distance=float(dist))
            for cid, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                            result["metadatas"][0], result["distances"][0])
        ]

    def get(self, ids: Sequence[str]) -> list[ContextDocument]:
        if not ids:
            return []
        result = self._collection.get(ids=list(ids), include=["documents", "metadatas"])
        by_id = {
            cid: ContextDocument(chunk_id=cid, text=doc, metadata=dict(meta or {}))
            for cid, doc, meta in zip(result["ids"], result["documents"], result["metadatas"])
        }
        return [by_id[i] for i in ids if i in by_id]  # preserve the requested order

    def has(self, chunk_id: str) -> bool:
        return bool(self._collection.get(ids=[chunk_id], include=[])["ids"])

    def iter_metadata(self, page_size: int = 500):
        total = self.count()
        for offset in range(0, total, page_size):
            page = self._collection.get(limit=page_size, offset=offset, include=["metadatas"])
            yield from zip(page["ids"], page["metadatas"])


def open_vector_store(backend: str, directory: str | Path, collection_name: str = "ragspector") -> VectorStore:
    """Open an existing store (or create an empty one) for the given back-end."""
    if backend == "numpy":
        return NumpyVectorStore.load(directory) if NumpyVectorStore.exists(directory) else NumpyVectorStore()
    if backend == "chroma":
        return ChromaVectorStore(directory, collection_name)
    raise ValueError(f"Unknown vector-store backend: {backend!r}")
