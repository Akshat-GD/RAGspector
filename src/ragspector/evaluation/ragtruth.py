"""Validation of the faithfulness detector on RAGTruth (report Section 4.5.2;
component spec Section 5.4).

RAGTruth validates the EVALUATOR, not the target system: it tells us how far the
claim-level hallucination detector agrees with human annotators before its
outputs are trusted.

Schema of ``wandb/RAGTruth-processed`` (inspected on the real data, not assumed):

    id, query, context, output, task_type, quality, model, temperature,
    hallucination_labels            JSON string: list of span annotations with
                                    start, end, text, meta, label_type,
                                    implicit_true, due_to_null
    hallucination_labels_processed  {"evident_conflict": n, "baseless_info": n}
    splits: train, test

Response-level mapping rule (documented, fixed before evaluation):

    hallucinated = 1  iff at least one annotated span remains after filtering.

* Rows whose ``quality`` is not ``"good"`` (e.g. truncated outputs, incorrect
  refusals) are annotation-quality artefacts and are EXCLUDED from the sample.
* Spans flagged ``implicit_true`` are kept by default: they are true in the
  world but NOT supported by the context, which is exactly what a faithfulness
  detector must flag. Set ``exclude_implicit_true=True`` for the sensitivity run.
* Spans flagged ``due_to_null`` (caused by null fields in data-to-text inputs)
  are kept by default; ``exclude_due_to_null=True`` removes them.

The official TEST split is held out: do not tune prompts or thresholds on it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Callable, Iterable, Optional, Sequence

from .judge import Judge, LexicalJudge
from .metrics import precision_recall_f1


def parse_spans(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Span annotations of one row (the field is a JSON string in the release)."""
    raw = row.get("hallucination_labels")
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    return [span for span in raw if isinstance(span, dict)]


def response_label(row: dict[str, Any], exclude_implicit_true: bool = False,
                   exclude_due_to_null: bool = False) -> dict[str, Any]:
    """Map span annotations to a response-level label and annotation types."""
    spans = []
    for span in parse_spans(row):
        if exclude_implicit_true and span.get("implicit_true"):
            continue
        if exclude_due_to_null and span.get("due_to_null"):
            continue
        spans.append(span)
    types = {str(span.get("label_type", "")).lower() for span in spans}
    return {
        "hallucinated": int(bool(spans)),
        "n_spans": len(spans),
        "evident_conflict": any("conflict" in t for t in types),
        "baseless_info": any("baseless" in t for t in types),
    }


def split_context(context: Any, max_passage_chars: int = 2000) -> list[str]:
    """Turn the row's context into passages for the judge."""
    if isinstance(context, (list, tuple)):
        text = "\n\n".join(str(c) for c in context)
    elif isinstance(context, dict):
        text = json.dumps(context, ensure_ascii=False)
    else:
        text = str(context or "")
    passages, current = [], ""
    for block in text.split("\n"):
        if len(current) + len(block) > max_passage_chars and current:
            passages.append(current.strip())
            current = ""
        current += block + "\n"
    if current.strip():
        passages.append(current.strip())
    # Very long single blocks are cut hard so no passage exceeds the limit.
    return [p[i : i + max_passage_chars] for p in passages for i in range(0, len(p), max_passage_chars)] or [""]


def detect_hallucination(judge: Judge, question: str, answer: str, passages: Sequence[str]) -> Optional[dict[str, Any]]:
    """Response-level detector: hallucinated iff any claim is not supported.

    Returns ``None`` when the judge output is unusable (indeterminate).
    """
    report = judge.assess(question, answer, passages, [])
    if report is None:
        return None
    contradicted = sum(c.label == "contradicted" for c in report.claims)
    unsupported = sum(c.label == "unsupported" for c in report.claims)
    return {"predicted": int(contradicted + unsupported > 0), "n_claims": len(report.claims),
            "contradicted": contradicted, "unsupported": unsupported}


def validate_detector(rows: Iterable[dict[str, Any]], judge: Optional[Judge] = None, limit: Optional[int] = None,
                      exclude_implicit_true: bool = False, exclude_due_to_null: bool = False,
                      log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Compare the detector with the human labels (Eq. 3.33).

    Reports precision, recall, F1 and the confusion matrix overall and per task
    type, plus recall separately for evident-conflict and baseless-information
    annotations.
    """
    judge = judge or LexicalJudge()
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    by_type = {"evident_conflict": [0, 0], "baseless_info": [0, 0]}  # [detected, total]
    skipped_quality = indeterminate = evaluated = 0
    records = []
    for row in rows:
        if limit is not None and evaluated >= limit:
            break
        if str(row.get("quality", "good")).lower() != "good":
            skipped_quality += 1
            continue
        gold = response_label(row, exclude_implicit_true, exclude_due_to_null)
        result = detect_hallucination(judge, str(row.get("query", "")), str(row.get("output", "")),
                                      split_context(row.get("context")))
        if result is None:
            indeterminate += 1
            continue
        evaluated += 1
        predicted, actual = result["predicted"], gold["hallucinated"]
        cell = "tp" if predicted and actual else "fp" if predicted else "fn" if actual else "tn"
        for key in ("overall", str(row.get("task_type", "unknown"))):
            confusion[key][cell] += 1
        for kind in by_type:
            if gold[kind]:
                by_type[kind][1] += 1
                by_type[kind][0] += predicted
        records.append({"id": row.get("id"), "task_type": row.get("task_type"), "gold": actual,
                        "predicted": predicted, **{k: result[k] for k in ("n_claims", "contradicted", "unsupported")}})
        if log and evaluated % 100 == 0:
            log(f"evaluated {evaluated} responses")

    def scores(cells: dict[str, int]) -> dict[str, Any]:
        total = sum(cells.values())
        return {**cells, "n": total, **precision_recall_f1(cells["tp"], cells["fp"], cells["fn"]),
                "accuracy": (cells["tp"] + cells["tn"]) / total if total else None}

    return {
        "detector": judge.name,
        "evaluated": evaluated, "indeterminate": indeterminate, "skipped_quality": skipped_quality,
        "mapping_rule": {"exclude_implicit_true": exclude_implicit_true, "exclude_due_to_null": exclude_due_to_null,
                         "quality": "rows with quality != 'good' excluded"},
        "overall": scores(confusion["overall"]),
        "by_task_type": {k: scores(v) for k, v in confusion.items() if k != "overall"},
        "recall_by_annotation_type": {kind: {"detected": d, "total": t, "recall": (d / t) if t else None}
                                      for kind, (d, t) in by_type.items()},
        "records": records,
    }
