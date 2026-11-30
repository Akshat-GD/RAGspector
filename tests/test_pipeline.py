"""End-to-end integration: pipeline, Reliability Card, reproducibility, CLI, figures,
RAGTruth validation (FR15 and the Definition of Done of the component spec)."""

import json

import pytest

from ragspector import DIMENSIONS
from ragspector.cli import main as cli_main
from ragspector.config import Settings
from ragspector.evaluation import ragtruth
from ragspector.evaluation.judge import LexicalJudge
from ragspector.experiments import plots
from ragspector.io import read_json, read_jsonl
from ragspector.pipeline import Pipeline
from ragspector.probes.validation import pool_version
from ragspector.reporting.card import SCOPE, ReliabilityCard, render_html, render_markdown, render_text, suggest_action

from conftest import small_settings


# -- the complete loop ---------------------------------------------------------------------------
def test_every_stage_persists_its_artefact(mock_run):
    paths = mock_run["settings"].paths
    for name in ("index", "kb_stats", "benchmark", "baselines", "baseline_summary", "candidates", "eligible",
                 "review_log", "review_queue", "pool_summary", "outcome_table", "outcome_summary", "policy_runs",
                 "policy_summary", "h1", "audit", "trace", "card_json", "card_md", "card_html", "card_txt", "manifest"):
        assert paths[name].exists(), name


def test_baseline_summary_matches_the_records(mock_run):
    summary = read_json(mock_run["settings"].paths["baseline_summary"])
    assert summary["cases"] == 20 and summary["top_k"] == 5
    assert 0.0 <= summary["mrr"] <= 1.0 and summary["precision_at_k"] <= summary["recall_at_k"]
    assert summary["applicable"] == sum(r.applicable for r in mock_run["baselines"].values())
    assert len(summary["recall_wilson_95"]) == 2
    # ArticleHit@k (Eq. 3.8) is reported and is never below chunk-level hit: a gold chunk is from a gold article.
    if summary["article_hit_at_k"] is not None:
        assert summary["article_hit_at_k"] >= summary["any_gold_hit_rate"] - 1e-9


def test_audit_respects_the_budget_and_the_policy(mock_run):
    audit = mock_run["audit"]
    assert audit.policy == "adaptive" and audit.valid_tests == 40 and audit.stop_reason == "budget_exhausted"
    assert audit.families_meeting_quota == len(audit.enabled_families) == 5
    trace = read_jsonl(mock_run["settings"].paths["trace"])
    assert len(trace) == audit.total_executions and trace[0]["phase"] == "exploration"


def test_reliability_card_content(mock_run):
    card: ReliabilityCard = mock_run["card"]
    assert [row.dimension for row in card.dimensions] == list(DIMENSIONS)
    for row in card.dimensions:
        assert 0.0 <= row.ci_lower <= row.robustness <= row.ci_upper <= 1.0
        assert row.label in ("High", "Medium", "Low", "Insufficient evidence")
        assert row.failures <= row.valid_tests == len(row.supporting_probes)
    probed = [row for row in card.dimensions if row.dimension != "faithfulness"]
    assert sum(row.valid_tests for row in probed) == card.audit["valid_tests"] == 40
    assert card.confirmed_failures, "the mock target has planted weaknesses the audit must find"
    for failure in card.confirmed_failures:
        assert failure.certified and failure.reproduced.startswith(("2 /", "3 /"))
        assert failure.suggested_action and failure.intervention and failure.question
        assert failure.failure_dimensions and failure.probe_id.startswith("probe_")
        assert failure.certification["baseline_passed"] and failure.certification["valid_and_confirmed"]
    # Honesty notes travel with the card.
    notes = " ".join(card.notes)
    assert "SYNTHETIC DEMO" in notes and "MOCK" in notes and "NOT by human review" in notes
    assert card.scope == SCOPE and card.target["model_id"] == "deterministic-mock-extractive"


def test_card_renderers(mock_run):
    card = mock_run["card"]
    text, markdown, html = render_text(card), render_markdown(card), render_html(card)
    assert text.startswith("RELIABILITY CARD") and "Scope: valid only for the tested benchmark" in text
    for dimension in DIMENSIONS:
        assert dimension.capitalize() in text and dimension.capitalize() in markdown and dimension.capitalize() in html
    assert "| Dimension | Robustness" in markdown and "## Confirmed failures" in markdown
    assert html.startswith("<!doctype html>") and "<script" not in html and "prefers-color-scheme" in html
    assert json.loads(mock_run["settings"].paths["card_json"].read_text(encoding="utf-8"))["audit"]["policy"] == "adaptive"


def test_card_without_failures_says_so(mock_run):
    card = mock_run["card"].model_copy(update={"confirmed_failures": [], "unconfirmed_failures": []})
    assert "No confirmed failures within this audit's budget." in render_text(card)
    assert "No confirmed failures" in render_markdown(card) and "No confirmed failures" in render_html(card)


def test_suggested_actions_cover_every_failure_dimension():
    assert "authority" in suggest_action("conflict_robustness", ["conflict_followed"])
    assert "top-k" in suggest_action("retrieval_robustness", ["evidence_loss", "incorrect_answer"])
    assert "spell" in suggest_action("query_robustness", ["incorrect_answer"])
    assert "rerank" in suggest_action("context_order_robustness", ["incorrect_answer"])
    assert suggest_action("unknown_family", ["incorrect_answer"])


def test_policy_comparison_outputs(mock_run):
    comparison = mock_run["comparison"]
    assert comparison["budgets"] == [10, 20] and comparison["seeds"] == 4 and comparison["f_pool"] > 0
    assert {(s["policy"], s["budget"]) for s in comparison["summary"]} == {
        (p, b) for p in ("fixed", "random", "uniform", "adaptive", "thompson") for b in (10, 20)}
    for decision in comparison["h1"]:
        assert decision["decision"] in ("supported", "inconclusive", "negative")
        assert {c["baseline"] for c in decision["comparisons"]} == {"fixed", "random", "uniform"}
    saved = read_json(mock_run["settings"].paths["h1"])
    assert [d["decision"] for d in saved] == [d["decision"] for d in comparison["h1"]]


def test_manifest_records_the_configuration(mock_run):
    manifest = read_json(mock_run["settings"].paths["manifest"])
    assert manifest["settings"]["kb"]["source"] == "synthetic" and manifest["judge"] == "lexical-judge-v1"
    assert manifest["target"]["prompt_version"] == "permissive_v1" and manifest["ragspector_version"]


# -- reproducibility ---------------------------------------------------------------------------------
def test_two_independent_runs_are_identical(tmp_path, mock_run):
    again = Pipeline(small_settings(str(tmp_path / "again")), log=None).run_all(force=True, compare=False)
    assert pool_version(again["eligible"]) == pool_version(mock_run["eligible"])
    assert [c.case_id for c in again["cases"]] == [c.case_id for c in mock_run["cases"]]
    assert {k: v.outcome for k, v in again["table"].items()} == {k: v.outcome for k, v in mock_run["table"].items()}
    assert [s.probe_id for s in again["audit"].steps] == [s.probe_id for s in mock_run["audit"].steps]
    assert [(r.dimension, r.robustness, r.label) for r in again["card"].dimensions] == \
        [(r.dimension, r.robustness, r.label) for r in mock_run["card"].dimensions]


def test_artefacts_are_reused_and_reviews_reapplied(tmp_path):
    settings = small_settings(str(tmp_path / "reuse"))
    first = Pipeline(settings, log=None)
    _, eligible = first.build_probes()
    messages = []
    second = Pipeline(settings, log=messages.append)        # a fresh process on the same directory
    _, eligible_again = second.build_probes()
    assert any("probe pool loaded" in m for m in messages)
    assert second._store is None            # nothing was rebuilt: the index was not even opened
    assert [p.probe_id for p in eligible_again] == [p.probe_id for p in eligible]


def test_human_review_mode_keeps_semantic_probes_out_until_reviewed(tmp_path):
    settings = small_settings(str(tmp_path / "human"))
    settings.probes.review_mode = "human"
    candidates, eligible = Pipeline(settings, log=None).build_probes()
    pending = [p for p in candidates if p.validity_checks["manual_review_required"]]
    assert pending and not any(p.is_eligible for p in pending)
    assert {p.family for p in eligible} == {"query_robustness", "retrieval_robustness", "context_order_robustness"}
    assert settings.paths["review_queue"].exists()


def test_settings_load_from_toml():
    mock = Settings.load("configs/mock.toml")
    assert mock.kb.source == "synthetic" and mock.target.generator == "mock" and mock.kb.chunk_size == 320
    wiki = Settings.load("configs/wikipedia.toml")
    assert wiki.kb.max_articles == 10000 and wiki.kb.chunk_size == 1500 and wiki.kb.chunk_overlap == 200
    assert wiki.target.generator == "llm" and wiki.audit.repeats == 3 and wiki.experiment.n_seeds == 30


def test_cli_demo(tmp_path, capsys):
    assert cli_main(["demo", "--data-dir", str(tmp_path / "cli"), "--seeds", "2", "--no-compare"]) == 0
    out = capsys.readouterr().out
    assert "RELIABILITY CARD" in out and "Scope: valid only" in out
    assert cli_main(["card", "--data-dir", str(tmp_path / "cli")]) == 0


# -- figures -----------------------------------------------------------------------------------------
def test_figures_are_written(tmp_path, mock_run):
    comparison = mock_run["comparison"]
    budget = comparison["budgets"][-1]
    plots.plot_discovery_curves(comparison["curves"][budget], budget, comparison["f_pool"], tmp_path / "curve.png")
    plots.plot_auc_by_budget(comparison["summary"], tmp_path / "auc.png")
    plots.plot_h1(comparison["h1"], tmp_path / "h1.png")
    plots.plot_reliability_profile(mock_run["audit"].profile, tmp_path / "profile.png")
    plots.plot_baseline_retrieval([1.0, 0.5, 0.0], ["C1", "C2", "C3"], tmp_path / "rr.png")
    for name in ("curve", "auc", "h1", "profile", "rr"):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000
    assert set(plots.POLICY_COLOURS) == {"adaptive", "fixed", "random", "uniform"}


# -- RAGTruth mapping (schema verified against the real dataset) ----------------------------------------
def ragtruth_row(output, labels, quality="good", task="QA"):
    return {"id": "1", "query": "How long is the Alpha River?", "task_type": task, "quality": quality,
            "context": "The Alpha River is 310 kilometres long.\nIt rises in the Grey Mountains.",
            "output": output, "hallucination_labels": json.dumps(labels),
            "hallucination_labels_processed": {"evident_conflict": 0, "baseless_info": 0}}


CONFLICT_SPAN = {"start": 0, "end": 10, "text": "999", "label_type": "Evident Conflict", "implicit_true": False,
                 "due_to_null": False}
BASELESS_SPAN = {"start": 0, "end": 10, "text": "x", "label_type": "Evident Baseless Info", "implicit_true": True,
                 "due_to_null": False}


def test_ragtruth_response_label_mapping():
    assert ragtruth.response_label(ragtruth_row("a", []))["hallucinated"] == 0
    label = ragtruth.response_label(ragtruth_row("a", [CONFLICT_SPAN, BASELESS_SPAN]))
    assert label == {"hallucinated": 1, "n_spans": 2, "evident_conflict": True, "baseless_info": True}
    # Sensitivity rule: drop spans that are true in the world but absent from the context.
    assert ragtruth.response_label(ragtruth_row("a", [BASELESS_SPAN]), exclude_implicit_true=True)["hallucinated"] == 0
    assert ragtruth.parse_spans({"hallucination_labels": "not json"}) == []
    assert ragtruth.parse_spans({"hallucination_labels": [CONFLICT_SPAN]}) == [CONFLICT_SPAN]   # already parsed


def test_ragtruth_detector_validation():
    rows = [
        ragtruth_row("The Alpha River is 310 kilometres long.", []),                                  # TN
        ragtruth_row("The Alpha River is 999 kilometres long.", [CONFLICT_SPAN]),                     # TP
        ragtruth_row("The Alpha River is 310 kilometres long. It hosts a famous regatta every summer.", [BASELESS_SPAN], task="Summary"),  # TP
        ragtruth_row("The Alpha River is 310 kilometres long.", [CONFLICT_SPAN]),                     # FN
        ragtruth_row("The river is extremely popular with international tourists.", []),              # FP
        ragtruth_row("truncated", [], quality="truncated"),                                           # excluded
    ]
    report = ragtruth.validate_detector(rows, LexicalJudge())
    assert report["evaluated"] == 5 and report["skipped_quality"] == 1 and report["indeterminate"] == 0
    overall = report["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"], overall["tn"]) == (2, 1, 1, 1)
    assert overall["precision"] == pytest.approx(2 / 3) and overall["recall"] == pytest.approx(2 / 3)
    assert report["recall_by_annotation_type"]["evident_conflict"] == {"detected": 1, "total": 2, "recall": 0.5}
    assert report["recall_by_annotation_type"]["baseless_info"]["recall"] == 1.0
    assert set(report["by_task_type"]) == {"QA", "Summary"}
    assert ragtruth.validate_detector(rows, limit=2)["evaluated"] == 2


def test_ragtruth_context_splitting():
    passages = ragtruth.split_context("a" * 5000, max_passage_chars=2000)
    assert [len(p) for p in passages] == [2000, 2000, 1000]
    assert ragtruth.split_context(["p1", "p2"]) == ["p1\n\np2"]
    assert ragtruth.split_context(None) == [""]
