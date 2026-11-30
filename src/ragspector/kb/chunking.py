"""Recursive character chunking (report, Section 3.6.1 A).

This is a dependency-free re-implementation of the recursive character splitter
used in the original notebook (LangChain's ``RecursiveCharacterTextSplitter``
with ``keep_separator=True``). The report notes that ``langchain-community`` is
being sunset, so the loader and the splitter were replaced by plain Python.

The splitter tries separators in order -- paragraph break, line break, sentence
boundary (". "), space and finally single characters -- and merges the pieces
into chunks of at most ``chunk_size`` characters with ``chunk_overlap``
characters of overlap between consecutive chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def _split_keep_separator(text: str, separator: str) -> list[str]:
    """Split ``text`` on ``separator``; the separator stays attached to the
    START of the following piece (LangChain's default behaviour)."""
    if not separator:
        return [ch for ch in text]
    parts = re.split(f"({re.escape(separator)})", text)
    pieces = [parts[i] + parts[i + 1] for i in range(1, len(parts) - 1, 2)]
    if len(parts) % 2 == 0:
        pieces += parts[-1:]
    pieces = [parts[0]] + pieces
    return [p for p in pieces if p != ""]


@dataclass
class RecursiveCharacterSplitter:
    """Split text into overlapping chunks, breaking at natural boundaries."""

    chunk_size: int = 1500
    chunk_overlap: int = 200
    separators: tuple[str, ...] = field(default=DEFAULT_SEPARATORS)

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    # -- public API ------------------------------------------------------------
    def split_text(self, text: str) -> list[str]:
        return self._split(text, list(self.separators))

    # -- internals ---------------------------------------------------------------
    def _split(self, text: str, separators: list[str]) -> list[str]:
        # Pick the first separator that actually occurs in the text.
        separator = separators[-1]
        remaining: list[str] = []
        for i, candidate in enumerate(separators):
            if candidate == "":
                separator = candidate
                break
            if candidate in text:
                separator = candidate
                remaining = separators[i + 1 :]
                break

        final_chunks: list[str] = []
        good: list[str] = []  # pieces already small enough, waiting to be merged
        for piece in _split_keep_separator(text, separator):
            if len(piece) < self.chunk_size:
                good.append(piece)
                continue
            if good:
                final_chunks.extend(self._merge(good))
                good = []
            if not remaining:
                final_chunks.append(piece)  # cannot be split any further
            else:
                final_chunks.extend(self._split(piece, remaining))
        if good:
            final_chunks.extend(self._merge(good))
        return final_chunks

    def _merge(self, pieces: list[str]) -> list[str]:
        """Greedily pack pieces into chunks, carrying ``chunk_overlap`` characters
        from the end of one chunk into the start of the next."""
        chunks: list[str] = []
        current: list[str] = []
        total = 0
        for piece in pieces:
            length = len(piece)
            if total + length > self.chunk_size and current:
                joined = "".join(current).strip()
                if joined:
                    chunks.append(joined)
                # Drop pieces from the front until only the overlap remains (and
                # until the new piece fits).
                while total > self.chunk_overlap or (total + length > self.chunk_size and total > 0):
                    total -= len(current[0])
                    current = current[1:]
            current.append(piece)
            total += length
        joined = "".join(current).strip()
        if joined:
            chunks.append(joined)
        return chunks


def expected_chunk_count(n_chars: int, chunk_size: int = 1500, overlap: int = 200) -> int:
    """Full-length estimate of Eq. 3.1: ``ceil((n - O) / (L - O))``.

    Real counts are somewhat higher because the splitter breaks at separators
    before the chunk is full.
    """
    if n_chars <= chunk_size:
        return 1
    return -(-(n_chars - overlap) // (chunk_size - overlap))
