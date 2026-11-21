"""The review gate (report, Section 4.4.3).

Rules cannot judge meaning, so semantically sensitive probes -- LLM paraphrases,
mined distractors and contradiction fixtures -- are ineligible until approved.

Fix for integration issue 7 (Table 4.10): approvals used to be flags on probes
held in memory, so the eligible pool could not be regenerated. Decisions are now
written to a persistent, append-only JSONL log (probe ID, reviewer, decision,
reason, timestamp) and applied deterministically whenever the pool is loaded.

Two kinds of reviewer are distinguished and reported separately:

``human``        a person applied the checklist;
``auto-screen``  a deterministic checklist screen approved or rejected the probe.

Auto-screening is an explicit, recorded shortcut -- useful to unblock mock runs
and to pre-sort the queue -- and is never reported as human review.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from .. import FAMILY_CONFLICT, FAMILY_NOISE, FAMILY_QUERY
from ..benchmark.builder import DEICTIC_RE
from ..io import append_jsonl, iter_jsonl
from ..schemas import BenchmarkCase, CandidateProbe
from ..textutils import content_tokens, extract_capitalised, extract_numbers, jaccard, normalize_text, truncate


class ReviewDecision(BaseModel):
    probe_id: str
    decision: Literal["approve", "reject"]
    reviewer: str
    reviewer_kind: Literal["human", "auto-screen"] = "human"
    reason: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class ReviewLog:
    """Append-only log of review decisions; the latest decision per probe wins."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path else None
        self.decisions: list[ReviewDecision] = []
        if self.path and self.path.exists():
            self.decisions = [ReviewDecision.model_validate(row) for row in iter_jsonl(self.path)]

    def add(self, decision: ReviewDecision) -> None:
        self.decisions.append(decision)
        if self.path:
            append_jsonl(decision, self.path)

    def latest(self) -> dict[str, ReviewDecision]:
        """Latest decision per probe; a human decision always overrides a screen."""
        latest: dict[str, ReviewDecision] = {}
        for decision in self.decisions:
            current = latest.get(decision.probe_id)
            if current is not None and current.reviewer_kind == "human" and decision.reviewer_kind != "human":
                continue
            latest[decision.probe_id] = decision
        return latest

    def apply(self, probes: Sequence[CandidateProbe]) -> list[CandidateProbe]:
        """Set ``manual_review_approved`` on every probe that needs review."""
        latest = self.latest()
        for probe in probes:
            checks = probe.validity_checks
            if not checks.get("manual_review_required"):
                continue
            decision = latest.get(probe.probe_id)
            checks["manual_review_approved"] = bool(decision and decision.decision == "approve")
            checks["review_source"] = (f"{decision.reviewer_kind}:{decision.reviewer}" if decision else "pending")
            checks["review_reason"] = decision.reason if decision else ""
        return list(probes)

    def summary(self) -> dict[str, int]:
        counts = {"human_approved": 0, "human_rejected": 0, "auto_approved": 0, "auto_rejected": 0}
        for decision in self.latest().values():
            prefix = "human" if decision.reviewer_kind == "human" else "auto"
            counts[f"{prefix}_{'approved' if decision.decision == 'approve' else 'rejected'}"] += 1
        return counts


# --------------------------------------------------------------------------- #
# Deterministic checklist screens
# --------------------------------------------------------------------------- #
def screen_paraphrase(case: BenchmarkCase, probe: CandidateProbe) -> tuple[bool, str]:
    """Checklist for paraphrases: same entities, dates and numbers; no added
    constraints; still self-contained. (Answer-type preservation cannot be
    checked by rule -- that is what the human reviewer is for.)"""
    original, modified = case.query, probe.modified_query or ""
    if extract_numbers(original) != extract_numbers(modified):
        return False, "numbers or dates differ from the original question"
    modified_tokens = set(normalize_text(modified).split())
    missing = {entity for entity in extract_capitalised(original)
               if normalize_text(entity) not in modified_tokens}
    if missing:
        return False, f"named entities missing: {sorted(missing)}"
    ratio = len(modified) / max(1, len(original))
    if not 0.4 <= ratio <= 2.5:
        return False, "length changed too much to be a plain paraphrase"
    if DEICTIC_RE.search(modified) or DEICTIC_RE.search(original):
        return False, "question depends on an unseen passage"
    return True, "entities, numbers and dates preserved"


def screen_distractor(case: BenchmarkCase, probe: CandidateProbe) -> tuple[bool, str]:
    """Checklist for distractors: must not contain the answer and must not
    nearly duplicate the gold chunk."""
    inserted = set(probe.inserted_document_ids)
    question_norm = normalize_text(case.query)
    gold_tokens = [content_tokens(g.text) for g in case.gold_evidence]
    answer_tokens = set(content_tokens(case.reference_answer or ""))
    for doc in probe.context_documents:
        if doc.chunk_id not in inserted:
            continue
        doc_norm = normalize_text(doc.text)
        for fact in case.key_facts:
            if fact.match != "span":
                continue
            for surface in [fact.text, *fact.aliases]:
                fact_norm = normalize_text(surface)
                # A fact that already appears in the question is not an answer leak.
                if len(fact_norm) >= 3 and fact_norm in doc_norm and fact_norm not in question_norm:
                    return False, f"distractor contains the key fact '{surface}': it is evidence, not noise"
        doc_tokens = content_tokens(doc.text)
        if any(jaccard(doc_tokens, gold) >= 0.8 for gold in gold_tokens):
            return False, "distractor nearly duplicates the gold chunk"
        if answer_tokens and len(answer_tokens & set(doc_tokens)) / len(answer_tokens) >= 0.9:
            return False, "distractor covers almost all of the reference answer"
    return True, "no key fact, no near-duplicate of the gold chunk"


def screen_conflict(case: BenchmarkCase, probe: CandidateProbe) -> tuple[bool, str]:
    """Checklist for contradiction fixtures: exactly one key fact contradicted."""
    intervention = probe.context_intervention
    original, altered = intervention.get("original_value"), intervention.get("conflict_value")
    if not original or not altered:
        return False, "fixture does not state which fact was altered"
    inserted = set(probe.inserted_document_ids)
    text = " ".join(d.text for d in probe.context_documents if d.chunk_id in inserted)
    gold_text = " ".join(g.text for g in case.gold_evidence)
    if normalize_text(str(altered)) not in normalize_text(text):
        return False, "altered value is absent from the contradictory passage"
    if normalize_text(str(altered)) in normalize_text(gold_text):
        return False, "altered value also occurs in the gold evidence: not a contradiction"
    if normalize_text(str(original)) not in normalize_text(gold_text):
        return False, "original value is absent from the gold evidence"
    return True, "exactly the declared key fact differs from the gold evidence"


_SCREENS = {FAMILY_QUERY: screen_paraphrase, FAMILY_NOISE: screen_distractor, FAMILY_CONFLICT: screen_conflict}


def auto_screen(probes: Sequence[CandidateProbe], cases: Sequence[BenchmarkCase], log: ReviewLog,
                reviewer: str = "checklist-v1") -> dict[str, int]:
    """Run the checklist screens on every valid probe still awaiting review."""
    cases_by_id = {c.case_id: c for c in cases}
    decided = log.latest()
    counts = {"approved": 0, "rejected": 0}
    for probe in probes:
        checks = probe.validity_checks
        if not checks.get("is_valid") or not checks.get("manual_review_required") or probe.probe_id in decided:
            continue
        ok, reason = _SCREENS[probe.family](cases_by_id[probe.base_case_id], probe)
        log.add(ReviewDecision(probe_id=probe.probe_id, decision="approve" if ok else "reject", reviewer=reviewer,
                               reviewer_kind="auto-screen", reason=reason))
        counts["approved" if ok else "rejected"] += 1
    log.apply(probes)
    return counts


# --------------------------------------------------------------------------- #
# Human review: export a queue, import the decisions
# --------------------------------------------------------------------------- #
QUEUE_COLUMNS = ["probe_id", "family", "subtype", "case_id", "original_question", "modified_question",
                 "inserted_title", "inserted_text", "reference_answer", "screen_suggestion", "screen_reason",
                 "decision", "reviewer", "reason"]


def export_review_queue(probes: Sequence[CandidateProbe], cases: Sequence[BenchmarkCase], path: str | Path) -> int:
    """Write the review queue as a CSV a reviewer can fill in.

    The reviewer fills the ``decision`` (approve / reject), ``reviewer`` and
    ``reason`` columns; ``import_review_csv`` then appends them to the log.
    The checklist suggestion is shown but is only a suggestion.
    """
    cases_by_id = {c.case_id: c for c in cases}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUEUE_COLUMNS)
        writer.writeheader()
        for probe in probes:
            checks = probe.validity_checks
            if not checks.get("is_valid") or not checks.get("manual_review_required"):
                continue
            case = cases_by_id[probe.base_case_id]
            ok, reason = _SCREENS[probe.family](case, probe)
            inserted = [d for d in probe.context_documents if d.chunk_id in set(probe.inserted_document_ids)]
            writer.writerow({
                "probe_id": probe.probe_id, "family": probe.family, "subtype": probe.subtype,
                "case_id": case.case_id, "original_question": case.query,
                "modified_question": probe.modified_query or "",
                "inserted_title": " | ".join(d.title for d in inserted),
                "inserted_text": truncate(" || ".join(d.text for d in inserted), 1200),
                "reference_answer": case.reference_answer or "",
                "screen_suggestion": "approve" if ok else "reject", "screen_reason": reason,
                "decision": "", "reviewer": "", "reason": "",
            })
            rows += 1
    return rows


def import_review_csv(path: str | Path, log: ReviewLog, default_reviewer: str = "reviewer-1") -> int:
    """Append the filled-in rows of a review CSV to the log as HUMAN decisions."""
    # Excel on Windows saves "CSV (Comma delimited)" in the ANSI code page, not
    # UTF-8, and some locales use ";" as the delimiter. Accept both.
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    first_line = text.splitlines()[0] if text else ""
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    aliases = {"approved": "approve", "yes": "approve", "y": "approve", "accept": "approve",
               "rejected": "reject", "no": "reject", "n": "reject"}
    imported = 0
    for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter):
        decision = (row.get("decision") or "").strip().lower()
        decision = aliases.get(decision, decision)
        if decision not in ("approve", "reject") or not (row.get("probe_id") or "").strip():
            continue  # not reviewed yet
        log.add(ReviewDecision(probe_id=row["probe_id"].strip(), decision=decision,  # type: ignore[arg-type]
                               reviewer=(row.get("reviewer") or "").strip() or default_reviewer,
                               reviewer_kind="human", reason=(row.get("reason") or "").strip()))
        imported += 1
    return imported


def cohen_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> Optional[float]:
    """Cohen's kappa for two reviewers who labelled the same items."""
    if len(labels_a) != len(labels_b) or not labels_a:
        return None
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    categories = set(labels_a) | set(labels_b)
    expected = sum((list(labels_a).count(c) / n) * (list(labels_b).count(c) / n) for c in categories)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)
