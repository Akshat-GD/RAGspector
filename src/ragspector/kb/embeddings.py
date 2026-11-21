"""Text embedders (report, Section 3.6.1 B).

Every embedder returns L2-normalised vectors (Eq. 3.2), so cosine similarity is a
dot product and squared Euclidean distance is ``2 - 2 cos`` (Eq. 3.3).

One ``embed()`` helper is used everywhere (integration issue 4: two functions in
the original notebook omitted explicit normalisation).

* ``HashingEmbedder`` -- deterministic, no model download; used by mock mode and
  the test-suite. It is a lexical (bag-of-words + character n-gram) embedder,
  NOT a semantic model, and is labelled as such in every artefact.
* ``SentenceTransformerEmbedder`` -- the real encoder (all-MiniLM-L6-v2 by
  default; bge-small-en-v1.5 is the 512-token alternative named in the report).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol, Sequence

import numpy as np

from ..textutils import STOPWORDS, light_stem, tokenize


class Embedder(Protocol):
    """Anything that turns texts into unit-length vectors."""

    name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Deterministic feature-hashing embedder for mock mode.

    Each content word (stemmed, stop-words removed) and each character trigram of
    it is hashed with MD5 -- not Python's salted ``hash`` -- into a signed bucket,
    so the vectors are identical on every machine and every run.

    The character trigrams make the embedder degrade gracefully, rather than
    catastrophically, under typos: a realistic property for a query-robustness
    test-bed.
    """

    def __init__(self, dimension: int = 384, ngram_weight: float = 0.35) -> None:
        self.dimension = dimension
        self.ngram_weight = ngram_weight
        self.name = f"hashing-{dimension}d (deterministic mock, lexical)"
        self._cache: dict[str, tuple[int, float]] = {}

    def _bucket(self, feature: str) -> tuple[int, float]:
        cached = self._cache.get(feature)
        if cached is None:
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            cached = (index, sign)
            self._cache[feature] = cached
        return cached

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        counts = Counter(light_stem(t) for t in tokenize(text) if t not in STOPWORDS)
        for token, count in counts.items():
            weight = 1.0 + math.log(count)  # sub-linear term frequency
            index, sign = self._bucket("w:" + token)
            vector[index] += sign * weight
            if len(token) >= 4 and not token.isdigit():
                padded = f"#{token}#"
                grams = [padded[i : i + 3] for i in range(len(padded) - 2)]
                share = self.ngram_weight * weight / len(grams)
                for gram in grams:
                    index, sign = self._bucket("g:" + gram)
                    vector[index] += sign * share
        return vector

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        matrix = np.vstack([self._embed_one(t) for t in texts]) if len(texts) else np.zeros((0, self.dimension), np.float32)
        return l2_normalize(matrix).astype(np.float32)


class SentenceTransformerEmbedder:
    """Sentence-Transformers encoder with explicit L2 normalisation.

    ``device="auto"`` uses the GPU when one is available (the "GPU processing
    option" from the project's next-steps list) and falls back to the CPU.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "auto", batch_size: int = 32) -> None:
        # Imported lazily so that mock mode never needs torch.
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:  # pragma: no cover - torch always ships with s-t
                device = "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        self.device = device
        self.batch_size = batch_size
        getter = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = int(getter())

    def embed(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # Eq. 3.2
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def build_embedder(kind: str = "hashing", model_name: str = "all-MiniLM-L6-v2", device: str = "auto",
                   dimension: int = 384, batch_size: int = 32) -> Embedder:
    """Factory used by the configuration layer."""
    if kind == "hashing":
        return HashingEmbedder(dimension=dimension)
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name=model_name, device=device, batch_size=batch_size)
    raise ValueError(f"Unknown embedder kind: {kind!r}")
