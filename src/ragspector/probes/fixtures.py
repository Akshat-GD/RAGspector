"""Contradiction fixtures for conflict probes (report, Section 4.4.2 E).

A fixture is written by altering ONE key fact of the gold evidence quote -- a
date, a number or a name -- in passage-style text. A reviewer then confirms that
exactly that fact is contradicted and nothing else.

``draft_numeric_fixture`` drafts such a fixture mechanically for cases whose key
fact is a number or a year. Drafts are created UNVERIFIED: the probe validator
rejects them until a reviewer (or the explicit ``auto_verify`` shortcut, which
is recorded in the verification note) marks them verified.
"""

from __future__ import annotations

import random
import re
from typing import Any, Optional, Sequence

from ..io import read_jsonl, write_jsonl
from ..schemas import BenchmarkCase
from ..textutils import normalize_text, sha256_hex, split_sentences

_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


def _number_pattern(literal: str) -> re.Pattern[str]:
    """The literal as a WHOLE number: "19" must not match inside "1919" or "19.5"."""
    return re.compile(rf"(?<![\d.,]){re.escape(literal)}(?![\d]|[.,]\d)")


def _alter_number(literal: str, rng: random.Random) -> str:
    """Return a different, plausible number with the same surface format."""
    plain = literal.replace(",", "")
    if "." in plain:
        value = float(plain)
        delta = rng.choice([-1.5, 1.5, 2.5])
        if value + delta < 0:
            delta = abs(delta)   # never produce a negative quantity
        altered = f"{value + delta:.{len(plain.split('.')[1])}f}"
        return altered
    value = int(plain)
    if 1000 <= value <= 2100 and "," not in literal:      # looks like a year
        new = value + rng.choice([-23, -11, 9, 17, 31])
    elif value < 20:
        new = value + rng.choice([2, 3, 5])
    else:
        new = int(round(value * rng.choice([0.6, 1.4, 1.75]))) or value + 7
    if new == value:
        new = value + 1
    return f"{new:,}" if "," in literal else str(new)


def draft_numeric_fixture(case: BenchmarkCase, seed: int = 42, auto_verify: bool = False) -> Optional[dict[str, Any]]:
    """Draft a contradiction by altering one numeric key fact of the gold quote.

    Returns ``None`` when the case has no numeric span fact inside its
    supporting quote (names need a human-written fixture).
    """
    if not case.gold_evidence:
        return None
    # A multi-hop case has several gold passages; the fact is usually in the
    # last hop, so every passage is searched (not only the first).
    target = quote = None
    for evidence in case.gold_evidence:
        candidate_quote = evidence.supporting_quote or evidence.text
        for fact in case.key_facts:
            if fact.match != "span":
                continue
            for surface in [fact.text, *fact.aliases]:
                match = _NUMBER_RE.search(surface)
                if match and _number_pattern(match.group(0)).search(candidate_quote):
                    target, quote = match.group(0), candidate_quote
                    break
            if target:
                break
        if target:
            break
    if target is None:
        return None

    rng = random.Random(sha256_hex(f"{seed}|{case.case_id}|conflict"))
    altered = _alter_number(target, rng)
    # Replace the number only where it stands alone: "19" must not change "1919".
    pattern = _number_pattern(target)
    # Keep the sentence(s) of the quote that mention the fact: passage-style text.
    sentences = [s for s in split_sentences(quote) if pattern.search(s)] or [quote]
    original_text = " ".join(sentences)
    contradictory = pattern.sub(altered, original_text)
    if contradictory == original_text:
        return None   # nothing was altered, so this would not be a contradiction
    return {
        "case_id": case.case_id,
        "contradictory_text": contradictory,
        "original_value": target,
        "conflict_value": altered,
        "provenance": "controlled synthetic intervention: one numeric key fact of the gold evidence altered",
        "verification_note": (
            f"AUTO-VERIFIED (mechanical): only '{target}' was replaced by '{altered}'." if auto_verify
            else f"DRAFT: '{target}' replaced by '{altered}'. A reviewer must confirm that exactly this fact "
                 "is contradicted and set verified=true."),
        "verified": bool(auto_verify),
        "source_authority": None,
    }


_TRIVIAL = {"yes", "no", "true", "false"}


def _shape(text: str) -> tuple[bool, int]:
    """Coarse answer shape: (starts with a capital, word-count bucket)."""
    words = text.split()
    return (text[:1].isupper(), min(len(words), 4))


def draft_span_fixture(case: BenchmarkCase, alternatives: Sequence[str], seed: int = 42,
                       auto_verify: bool = False) -> Optional[dict[str, Any]]:
    """Draft a contradiction by swapping a NON-numeric answer span.

    The answer span inside the supporting quote is replaced by the answer of
    another case with the same coarse shape. Yes/no answers and answers that do
    not occur verbatim in the supporting quote get no fixture.

    A span draft is NEVER auto-verified, whatever ``auto_verify`` says. Shape
    matching cannot tell a person from a place: on real HotpotQA data it produced
    swaps such as "Graham Hill" -> "New York". A reviewer must edit or reject
    each draft in ``conflict_fixtures.jsonl`` and set ``"verified": true``.
    """
    auto_verify = False
    fact = next((f for f in case.key_facts if f.match == "span"), None)
    if fact is None or fact.text.strip().lower() in _TRIVIAL or len(fact.text.strip()) < 3:
        return None
    original = fact.text.strip()
    evidence = next((g for g in case.gold_evidence if original in (g.supporting_quote or "")), None)
    if evidence is None:
        return None
    gold_text = normalize_text(" ".join(g.text for g in case.gold_evidence))
    pool = sorted({a.strip() for a in alternatives
                   if a.strip() and a.strip().lower() not in _TRIVIAL and a.strip() != original
                   and _shape(a.strip()) == _shape(original) and not _NUMBER_RE.search(a)
                   and normalize_text(a) not in gold_text and normalize_text(a) not in normalize_text(case.query)})
    if not pool:
        return None
    altered = random.Random(sha256_hex(f"{seed}|{case.case_id}|span-conflict")).choice(pool)
    # Whole-word replacement: "Paris" must not alter "Parisian".
    pattern = re.compile(rf"(?<!\w){re.escape(original)}(?!\w)")
    sentences = [s for s in split_sentences(evidence.supporting_quote) if pattern.search(s)] or [evidence.supporting_quote]
    original_text = " ".join(sentences)
    contradictory = pattern.sub(lambda _: altered, original_text)
    if contradictory == original_text:
        return None
    return {
        "case_id": case.case_id,
        "contradictory_text": contradictory,
        "original_value": original,
        "conflict_value": altered,
        "provenance": "controlled synthetic intervention: the answer span of the gold evidence replaced",
        "verification_note": (
            f"AUTO-VERIFIED (mechanical): only '{original}' was replaced by '{altered}'." if auto_verify
            else f"DRAFT: '{original}' replaced by '{altered}'. A reviewer must confirm that exactly this fact "
                 "is contradicted and set verified=true."),
        "verified": bool(auto_verify),
        "source_authority": None,
    }


def draft_fixtures(cases: Sequence[BenchmarkCase], seed: int = 42, auto_verify: bool = False) -> list[dict[str, Any]]:
    """Numeric fixtures where possible, span fixtures otherwise."""
    answers = [f.text for c in cases for f in c.key_facts if f.match == "span"]
    fixtures = []
    for case in cases:
        fixture = draft_numeric_fixture(case, seed, auto_verify) or draft_span_fixture(case, answers, seed, auto_verify)
        if fixture is not None:
            fixtures.append(fixture)
    return fixtures


def save_fixtures(fixtures: Sequence[dict[str, Any]], path) -> None:
    write_jsonl(fixtures, path)


def load_fixtures(path) -> dict[str, dict[str, Any]]:
    """Load fixtures as ``case_id -> fixture`` (the shape the generator expects)."""
    return {row["case_id"]: row for row in read_jsonl(path)}
