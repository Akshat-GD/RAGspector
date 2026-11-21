"""Small, dependency-free text helpers shared by every component.

Keeping normalisation in one place matters: the benchmark validator, the probe
validator and the evaluator must all agree on what "the same text" means.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from typing import Any, Iterable

# A compact English stop-word list. It is used by the deterministic (mock)
# components and by the lexical judge; it is deliberately small and fixed so
# results are reproducible across machines.
STOPWORDS = frozenset(
    """a an the and or but if then else of in on at by for with about against between into through
    during before after above below to from up down out off over under again further once here there
    when where why how all any both each few more most other some such no nor not only own same so than
    too very can will just should now is are was were be been being have has had having do does did
    doing would could may might must shall this that these those i me my we our you your he him his she
    her it its they them their what which who whom whose as also per via""".split()
)

_WS_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Sentence boundary: ., ! or ? followed by whitespace and an upper-case letter,
# digit or quote. Abbreviations are rare in the corpora used here; the splitter
# only has to be deterministic, not perfect.
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def normalize_text(text: str) -> str:
    """Normalisation ``norm(t)`` of the report, Section 3.6.3 A.

    1. lower-case, 2. trim, 3. collapse whitespace, 4. drop every character that
    is neither a word character nor whitespace.
    """
    text = text.lower().strip()
    text = _WS_RE.sub(" ", text)
    return _NON_WORD_RE.sub("", text)


def squad_normalize(text: str) -> str:
    """SQuAD-style answer normalisation used for EM and token F1 (Eq. 3.27)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens (numbers such as ``1,234`` stay whole)."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def content_tokens(text: str) -> list[str]:
    """Tokens with stop-words removed and a light plural/tense stem applied."""
    return [light_stem(t) for t in tokenize(text) if t not in STOPWORDS]


def light_stem(token: str) -> str:
    """A tiny, deterministic suffix stripper (``rivers`` -> ``river``).

    It is intentionally conservative: digits and short tokens are untouched.
    """
    if len(token) <= 4 or token.isdigit():
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def extract_numbers(text: str) -> set[str]:
    """All numeric literals in ``text`` with thousands separators removed."""
    return {n.replace(",", "") for n in _NUMBER_RE.findall(text)}


def extract_capitalised(text: str) -> set[str]:
    """Capitalised words that are not sentence-initial: a cheap proxy for named
    entities, used to pre-screen paraphrases (all entities must be preserved)."""
    found: set[str] = set()
    for sentence in split_sentences(text):
        words = re.findall(r"[A-Za-z][\w'-]*", sentence)
        for i, word in enumerate(words):
            if i > 0 and word[0].isupper():
                found.add(word.lower())
    return found


def split_sentences(text: str) -> list[str]:
    """Deterministic sentence splitter (also splits on line breaks)."""
    sentences: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        sentences.extend(s.strip() for s in _SENT_RE.split(block) if s.strip())
    return sentences


def jaccard(a: Iterable[Any], b: Iterable[Any]) -> float:
    """Jaccard index of two collections (1.0 when both are empty)."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def canonical_json(data: Any) -> str:
    """Canonical JSON with sorted keys: the input of every fingerprint."""
    return json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)


def sha256_hex(data: Any) -> str:
    """SHA-256 of a string or of the canonical JSON of any other object."""
    payload = data if isinstance(data, str) else canonical_json(data)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about four characters per token for English).

    Used only for *pre-execution* cost estimates (Eq. 3.25); measured usage
    reported by the provider always takes precedence afterwards.
    """
    return max(1, round(len(text) / 4))


def truncate(text: str, limit: int = 280) -> str:
    text = _WS_RE.sub(" ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
