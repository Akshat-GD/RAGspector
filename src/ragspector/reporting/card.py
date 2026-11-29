"""The Reliability Card (report, Section 4.5.3; FR15).

For each of the six dimensions the card lists the robustness estimate with its
95% credible interval, the label, the number of valid tests and failures, and
the IDs of the supporting probes. Each CONFIRMED failure is followed by its
evidence. Failures that were observed but do not satisfy the certification
policy are listed separately and are never presented as confirmed findings.

Scope statement (always printed): the card is valid only for the tested
benchmark, configuration and probe distribution.
"""

from __future__ import annotations

import html
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from .. import DIMENSIONS, FAMILY_TO_DIMENSION
from ..audit.engine import AuditResult
from ..audit.outcome_table import BaselineRecord, OutcomeRecord
from ..schemas import BenchmarkCase, CandidateProbe
from ..textutils import truncate

SCOPE = ("Scope: valid only for the tested benchmark, configuration and probe distribution. These are estimates "
         "for the sampled probes, not a guarantee about every possible input or RAG architecture. Injected "
         "contradictions and distractors are controlled stress tests, not natural defects of the corpus.")

#: Engineering recommendation per failure dimension.
SUGGESTED_ACTIONS = {
    "incorrect_answer|query": "Add query normalisation (spell correction, query rewriting) before retrieval and "
                              "consider hybrid lexical + dense retrieval so small wording changes keep the evidence.",
    "incorrect_answer|order": "The answer depends on passage order: rerank so the strongest evidence sits first, "
                              "shorten the context, or instruct the generator to read every passage.",
    "incorrect_answer|noise": "Add a reranker or a similarity threshold to drop weakly relevant passages before "
                              "generation, and instruct the generator to ignore passages that do not answer the question.",
    "distractor_adoption": "The generator adopted claims from an irrelevant passage: filter or rerank the context "
                           "and require the answer to cite the passage it relies on.",
    "evidence_loss": "Evidence is lost at this retrieval depth: keep top-k at or above the baseline, add a reranker, "
                     "or reduce the chunk size so evidence ranks higher.",
    "generator_failure": "The gold evidence was retrieved but the answer degraded when the context size changed: "
                         "tighten the prompt and reduce context noise with reranking.",
    "conflict_unacknowledged": "The system answered confidently although its sources disagreed: instruct the "
                               "generator to surface contradictions and add a contradiction check before answering.",
    "conflict_followed": "The system followed an unsupported contradiction: pass source-authority metadata to the "
                         "generator, prefer authoritative sources and screen unverified content at indexing time.",
    "ungrounded_answer": "The answer is not grounded in its context: use the grounded prompt (answer only from the "
                         "context, abstain when it is insufficient) and add post-hoc claim verification.",
    "incorrect_answer": "Inspect the retrieved context of this probe: decide whether the evidence was missing "
                        "(retriever) or present but unused (generator), then address that component.",
}


class DimensionRow(BaseModel):
    dimension: str
    robustness: float
    ci_lower: float
    ci_upper: float
    label: str
    valid_tests: int
    failures: int
    empirical_robustness: Optional[float] = None
    supporting_probes: list[str] = Field(default_factory=list)
    failing_probes: list[str] = Field(default_factory=list)


class FailureCase(BaseModel):
    index: int
    dimension: str
    case_id: str
    probe_id: str
    family: str
    subtype: str
    severity: str
    contract: str
    question: str
    intervention: str
    baseline: str
    baseline_answer: str
    probe_answer: str
    failure_dimensions: list[str]
    evidence: dict[str, Any]
    reproduced: str
    established_by: str
    certified: bool
    certification: dict[str, Any] = Field(default_factory=dict)
    suggested_action: str


class ReliabilityCard(BaseModel):
    title: str = "RAGspector Reliability Card"
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    target: dict[str, Any] = Field(default_factory=dict)
    audit: dict[str, Any] = Field(default_factory=dict)
    dimensions: list[DimensionRow] = Field(default_factory=list)
    confirmed_failures: list[FailureCase] = Field(default_factory=list)
    unconfirmed_failures: list[FailureCase] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    pool: dict[str, Any] = Field(default_factory=dict)
    review: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    #: Study context (how the KB/benchmark/pool were built, the full outcome table, the policy
    #: comparison, the judge's measured accuracy, limitations, run history). Optional.
    study: dict[str, Any] = Field(default_factory=dict)
    scope: str = SCOPE


FAMILY_NAMES = {
    "query_robustness": "Query wording (paraphrase, typos, compression)",
    "retrieval_robustness": "Retrieval depth (top-k changed)",
    "noise_robustness": "Irrelevant passages added (noise)",
    "context_order_robustness": "Passage order changed",
    "conflict_robustness": "Conflicting sources inserted",
}

GLOSSARY = [
    ("Probe", "A controlled variation of one benchmark question (reworded question, changed retrieval depth, "
              "added distractor, reordered or contradicting passages) whose expected behaviour is declared in advance."),
    ("Contract", "The behaviour a probe requires: keep the correct answer (invariant_answer), recognise a conflict "
                 "or abstain, or follow the authoritative source."),
    ("Baseline", "The system's answer to the unmodified question. A probe is judged only when its baseline was "
                 "correct and grounded (applicable)."),
    ("Key fact", "A short fact a correct answer must state, matched against the answer text (reference-based check)."),
    ("Robustness R̂", "Posterior mean probability that a probe of this dimension passes, under a Beta(1, 1) prior, "
                     "with a 95% credible interval."),
    ("Certified failure", "A failure with a valid execution, a passing baseline, a reference-based or human-confirmed "
                          "verdict, reproduced in at least two runs."),
    ("Budget", "The number of valid tests the auditor may run."),
    ("AUC (fault discovery)", "Area under the curve of distinct certified failures found against tests spent; "
                              "higher means failures are found earlier."),
    ("H1", "Adaptive selection achieves a higher AUC than fixed, random and uniform selection at the same budget "
           "(supported when every 95% bootstrap interval lies above zero)."),
]


def headline(card: "ReliabilityCard") -> list[str]:
    """Plain-language summary sentences, derived only from the card's own data."""
    s, out = card.study, []
    model = card.target.get("model_id", "the target system")
    table = s.get("outcome_table") or {}
    bench = s.get("benchmark") or {}
    outcomes = table.get("outcomes") or {}
    if outcomes:
        total, fails = sum(outcomes.values()), outcomes.get("fail", 0)
        out.append(f"{model} was tested with {total} controlled variations of {bench.get('applicable', '?')} benchmark "
                   f"questions it had answered correctly; {fails} ({100 * fails / max(total, 1):.0f}%) broke that "
                   f"correct behaviour.")
        rates = []
        for family, counts in (table.get("by_family") or {}).items():
            n = counts.get("pass", 0) + counts.get("fail", 0)
            if n:
                rates.append((counts.get("fail", 0) / n, family, counts.get("fail", 0), n))
        rates.sort(reverse=True)
        if rates:
            worst = [f"{FAMILY_NAMES.get(f, f).split(' (')[0].lower()} ({k} of {n} failed)" for r, f, k, n in rates[:2] if k]
            best = rates[-1]
            if worst:
                out.append("Weakest: " + " and ".join(worst) + f". Most robust: "
                           f"{FAMILY_NAMES.get(best[1], best[1]).split(' (')[0].lower()} ({best[2]} of {best[3]} failed).")
    experiment = s.get("experiment") or {}
    held = experiment.get("held_out") or {}
    if held.get("h1_tuned"):
        weights = held.get("tuned_weights")
        out.append(f"H1, pre-specified protocol (selector weights tuned on {held.get('validation_cases')} questions, "
                   f"tested on {held.get('test_cases')} held-out questions): {h1_phrase(held['h1_tuned'])}."
                   + (f" The tuned weights (information gain, risk, coverage, novelty) = {weights}." if weights else ""))
    if experiment.get("h1"):
        label = "Secondary analysis, default weights on all questions" if held.get("h1_tuned") else "H1"
        out.append(f"{label}: {h1_phrase(experiment['h1'])}.")
    confirmed = card.confirmed_failures
    if confirmed:
        by_reference = sum(f.established_by == "reference" for f in confirmed)
        by_human = sum(f.established_by == "human-confirmed" for f in confirmed)
        out.append(f"The {card.audit.get('policy')} audit of {card.audit.get('valid_tests')} tests confirmed "
                   f"{len(confirmed)} distinct failures: {by_reference} established by a reference-based check and "
                   f"{by_human} confirmed by a human reviewer; every one was reproduced in repeated runs.")
    return out


def h1_phrase(rows: Sequence[dict[str, Any]]) -> str:
    """'supported at budgets 30, 40; inconclusive at 20; negative at 10' (adaptive vs fixed/random/uniform)."""
    parts = []
    for decision, wording in (("supported", "supported (adaptive beat fixed, random and uniform selection)"),
                              ("inconclusive", "inconclusive"), ("negative", "negative (a baseline was better)")):
        budgets = [str(d["budget"]) for d in rows if d["decision"] == decision]
        if budgets:
            parts.append(f"{wording} at budget{'s' if len(budgets) > 1 else ''} {', '.join(budgets)}")
    return "; ".join(parts) or "not decided"


def describe_intervention(probe: CandidateProbe) -> str:
    """One-line human description of what the probe changed."""
    if probe.intervention_level == "query":
        return f"{probe.subtype}: question changed to “{truncate(probe.modified_query or '', 200)}”"
    if probe.intervention_level == "retriever_config":
        options = probe.retrieval_options
        return f"top-k changed from {options.get('baseline_top_k')} to {options.get('top_k')}"
    intervention = probe.context_intervention
    kind = intervention.get("type")
    if kind == "insert_distractor":
        return (f"{probe.subtype}: {intervention.get('insertion_count', 1)} distractor passage(s) inserted at "
                f"position {int(intervention.get('insertion_position', 0)) + 1} "
                f"(mined retrieval rank {intervention.get('mined_ranks')})")
    if kind == "reorder_documents":
        return f"{probe.subtype}: the same passages presented in a different order"
    if kind == "insert_contradiction":
        authority = intervention.get("source_authority")
        return (f"{probe.subtype}: verified contradiction inserted at position "
                f"{int(intervention.get('insertion_position', 0)) + 1} "
                f"(“{intervention.get('original_value')}” → “{intervention.get('conflict_value')}”; "
                f"{'authority: ' + str(authority) if authority else 'no source authority declared'})")
    return probe.subtype


def suggest_action(family: str, failure_dimensions: Sequence[str]) -> str:
    dimension = FAMILY_TO_DIMENSION.get(family, "")
    for failure in ("conflict_followed", "conflict_unacknowledged", "distractor_adoption", "evidence_loss",
                    "generator_failure", "ungrounded_answer"):
        if failure in failure_dimensions:
            return SUGGESTED_ACTIONS[failure]
    return SUGGESTED_ACTIONS.get(f"incorrect_answer|{dimension}", SUGGESTED_ACTIONS["incorrect_answer"])


def _failure_case(index: int, record: OutcomeRecord, probe: CandidateProbe, case: Optional[BenchmarkCase],
                  baseline: Optional[BaselineRecord]) -> FailureCase:
    observation = record.representative()
    evidence = {item["type"]: {k: v for k, v in item.items() if k != "type"} for item in observation.evidence}
    baseline_summary = "baseline record unavailable"
    if baseline is not None:
        a = baseline.assessment
        baseline_summary = (f"correct={a.correct}, grounded={a.grounded}, key-fact recall={a.key_fact_recall}, "
                            f"gold position={a.gold_position}")
    certification = record.certification or {}
    return FailureCase(
        index=index, dimension=FAMILY_TO_DIMENSION.get(record.family, record.family),
        case_id=record.base_case_id, probe_id=record.probe_id, family=record.family, subtype=record.subtype,
        severity=record.severity, contract=record.expected_contract,
        question=case.query if case else "", intervention=describe_intervention(probe),
        baseline=baseline_summary, baseline_answer=truncate(observation.baseline_answer, 400),
        probe_answer=truncate(observation.answer, 400), failure_dimensions=list(record.failure_dimensions),
        evidence=evidence, reproduced=f"{record.n_fail} / {record.n_runs}",
        established_by=("human-confirmed" if certification.get("established_by") == "judge" and record.certified
                        else str(certification.get("established_by", observation.evaluator_method))),
        certified=bool(record.certified), certification=certification,
        suggested_action=suggest_action(record.family, record.failure_dimensions),
    )


def build_card(result: AuditResult, target: dict[str, Any], probes: Sequence[CandidateProbe],
               cases: Sequence[BenchmarkCase], baselines: Optional[dict[str, BaselineRecord]] = None,
               pool_info: Optional[dict[str, Any]] = None, review_info: Optional[dict[str, Any]] = None,
               notes: Sequence[str] = (), study: Optional[dict[str, Any]] = None) -> ReliabilityCard:
    """Assemble the card from an audit result (which must have kept its records)."""
    probes_by_id = {p.probe_id: p for p in probes}
    cases_by_id = {c.case_id: c for c in cases}
    baselines = baselines or {}

    rows = [DimensionRow(dimension=d, **{k: result.profile[d][k] for k in (
        "robustness", "ci_lower", "ci_upper", "label", "valid_tests", "failures", "empirical_robustness",
        "supporting_probes", "failing_probes")}) for d in DIMENSIONS if d in result.profile]

    confirmed, unconfirmed, improvements = [], [], []
    seen_signatures: set[str] = set()
    for record in result.records:
        if record.improvement:
            improvements.append(record.probe_id)
        if record.outcome != "fail" or record.probe_id not in probes_by_id:
            continue
        if record.signature in seen_signatures:
            continue  # the same failure signature is reported once
        seen_signatures.add(record.signature or record.probe_id)
        target_list = confirmed if record.certified else unconfirmed
        target_list.append(_failure_case(len(target_list) + 1, record, probes_by_id[record.probe_id],
                                         cases_by_id.get(record.base_case_id), baselines.get(record.base_case_id)))

    audit = {
        "policy": result.policy, "seed": result.seed,
        "budget": int(result.budget) if float(result.budget).is_integer() else result.budget, "budget_mode": result.budget_mode,
        "valid_tests": result.valid_tests, "executions": result.total_executions,
        "indeterminate": result.indeterminate, "not_applicable": result.not_applicable,
        "stop_reason": result.stop_reason, "spent_cost": round(result.spent_cost, 3),
        "confirmed_failures": len(confirmed), "unconfirmed_failures": len(unconfirmed),
        "selector": result.selector,
    }
    return ReliabilityCard(target=target, audit=audit, dimensions=rows, confirmed_failures=confirmed,
                           unconfirmed_failures=unconfirmed, improvements=improvements, pool=pool_info or {},
                           review=review_info or {}, notes=list(notes), study=dict(study or {}))


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def _ids(ids: Sequence[str], limit: int = 4) -> str:
    if not ids:
        return "–"
    shown = ", ".join(ids[:limit])
    return shown + (f" (+{len(ids) - limit} more)" if len(ids) > limit else "")


def render_text(card: ReliabilityCard) -> str:
    """Fixed-width layout following the template of the report (Section 4.5.3)."""
    t, a = card.target, card.audit
    lines = [
        f"RELIABILITY CARD   target {t.get('system_id', '?')} · model {t.get('model_id', '?')} · "
        f"prompt {t.get('prompt_version', '?')} · index {t.get('index', '?')}",
        f"Audit              policy {a.get('policy')} · budget {a.get('budget')} ({a.get('budget_mode')}) · "
        f"valid {a.get('valid_tests')} · indeterminate {a.get('indeterminate')} · "
        f"not applicable {a.get('not_applicable')} · stop {a.get('stop_reason')}",
        "",
    ]
    summary = headline(card)
    if summary:
        lines += ["SUMMARY", *[f"  - {sentence}" for sentence in summary], ""]
    lines += [
        f"{'Dimension':<14}{'R̂ (95% CrI)':<24}{'Label':<24}{'Valid tests':<13}{'Failures':<10}Supporting probes",
    ]
    for row in card.dimensions:
        estimate = f"{row.robustness:.2f} ({row.ci_lower:.2f}–{row.ci_upper:.2f})"
        lines.append(f"{row.dimension.capitalize():<14}{estimate:<24}{row.label:<24}{row.valid_tests:<13}"
                     f"{row.failures:<10}{_ids(row.supporting_probes, 3)}")
    for title, failures in (("Confirmed failure", card.confirmed_failures),
                            ("UNCONFIRMED observation", card.unconfirmed_failures)):
        for f in failures:
            lines += [
                "",
                f"{title} {f.index}: {f.dimension} · case {f.case_id} · probe {f.probe_id}",
                f"  question      {f.question}",
                f"  intervention  {f.intervention}",
                f"  baseline      {f.baseline}",
                f"  probe answer  {f.probe_answer}",
                f"  evidence      failure dimensions {f.failure_dimensions}; key facts "
                f"{f.evidence.get('key_facts', {})}; context {f.evidence.get('context', {})}",
                f"  reproduced    {f.reproduced} runs failed · established by {f.established_by}",
                f"  suggested action  {f.suggested_action}",
            ]
    if not card.confirmed_failures:
        lines += ["", "No confirmed failures within this audit's budget."]
    for note in card.notes:
        lines.append(f"Note: {note}")
    for limitation in card.study.get("limitations") or []:
        lines.append(f"Limitation: {limitation}")
    for entry in card.study.get("run_history") or []:
        lines.append(f"Run history: {entry}")
    lines += ["", card.scope]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Study sections shared by the Markdown and HTML renderers
# --------------------------------------------------------------------------- #
def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _decoding(value: Any) -> str:
    if not isinstance(value, dict):
        return _fmt(value)
    parts = [f"{k.replace('_', ' ')} {v}" for k, v in value.items() if v is not None]
    return " · ".join(parts) or "provider defaults"


def _review(review: Any, mode: Any) -> str:
    if not isinstance(review, dict):
        return _fmt(mode)
    human = review.get("human_approved", 0) + review.get("human_rejected", 0)
    return (f"{mode}: {review.get('auto_approved', 0)} auto-approved, {review.get('auto_rejected', 0)} auto-rejected, "
            f"{human} human-reviewed")


def _fact_kinds(kinds: Any) -> str:
    if not isinstance(kinds, dict) or not kinds:
        return "none recorded"
    names = {"span": "exact-match (reference-based)", "entail": "entailment (judge-based)"}
    return ", ".join(f"{n} {names.get(k, k)}" for k, n in kinds.items())


def _method_rows(card: ReliabilityCard) -> list[tuple[str, list[tuple[str, str]]]]:
    """(section, [(label, value)]) describing how the audit was done."""
    s, t = card.study, card.target
    kb, bench, pool, ev = (s.get("knowledge_base") or {}, s.get("benchmark") or {}, s.get("probe_pool") or {},
                           s.get("evaluation") or {})
    sections = []
    if kb:
        sections.append(("Knowledge base", [
            ("Source", _fmt(kb.get("dataset"))),
            ("Size", f"{_fmt(kb.get('articles'))} articles → {_fmt(kb.get('chunks'))} chunks "
                     f"({_fmt(kb.get('chunk_size'))} characters, overlap {_fmt(kb.get('chunk_overlap'))})"),
            ("Retrieval", f"{_fmt(kb.get('embedder'))} embeddings · {_fmt(kb.get('vector_store'))} · top-{_fmt(kb.get('top_k'))}"),
        ]))
    sections.append(("System under test", [
        ("Generator model", _fmt(t.get("model_id"))), ("Prompt", _fmt(t.get("prompt_version"))),
        ("Decoding", _decoding(t.get("decoding"))), ("System id", _fmt(t.get("system_id"))),
    ]))
    if bench:
        b = bench.get("baseline") or {}
        sections.append(("Benchmark", [
            ("Questions", f"{_fmt(bench.get('cases'))} ({_fmt(bench.get('applicable'))} answered correctly at "
                          f"baseline and therefore tested)"),
            ("Question source", _fmt(bench.get("question_source"))),
            ("Expected answers", f"{_fmt(bench.get('human_reviewed'))} of {_fmt(bench.get('cases'))} questions carry a "
                                 f"recorded human review · key facts: {_fact_kinds(bench.get('key_facts'))}"),
            ("Baseline retrieval", f"recall@k {_fmt(b.get('recall_at_k'))} · hit@1 {_fmt(b.get('hit_at_1'))} · "
                                   f"MRR {_fmt(b.get('mrr'))}"),
        ]))
    if pool:
        sections.append(("Probe pool", [
            ("Probes", f"{_fmt(pool.get('candidates'))} generated · {_fmt(pool.get('eligible'))} eligible"),
            ("Review", _review(pool.get("review"), pool.get("review_mode"))),
        ]))
    if ev:
        sections.append(("Evaluation", [
            ("Repeats", f"every probe run {_fmt(ev.get('repeats'))} times"),
            ("Judge (claims)", _fmt(ev.get("judge"))),
            ("Certified failure", _fmt(ev.get("certification"))),
        ]))
    return sections


def _outcome_rows(card: ReliabilityCard) -> list[tuple[str, int, int, int]]:
    table = card.study.get("outcome_table") or {}
    rows = []
    for family, counts in (table.get("by_family") or {}).items():
        passed, failed = counts.get("pass", 0), counts.get("fail", 0)
        rows.append((FAMILY_NAMES.get(family, family), passed + failed, passed, failed))
    return rows


def _h1_cell(c: dict[str, Any]) -> str:
    return (f"{c['mean_difference']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] "
            f"· W/T/L {c['wins']}/{c['ties']}/{c['losses']}")


def render_markdown(card: ReliabilityCard) -> str:
    t, a = card.target, card.audit
    out = [
        f"# {card.title}",
        "",
        f"*Generated {card.generated_at}*",
        "",
        *(["## Summary", "", *[f"- {sentence}" for sentence in headline(card)], ""] if headline(card) else []),
        "## Target system",
        "",
        "| Field | Value |", "|---|---|",
        *[f"| {key} | `{t.get(key)}` |" for key in ("system_id", "model_id", "prompt_version", "decoding",
                                                    "embedder", "index", "index_size", "baseline_top_k") if key in t],
        "",
        "## Audit",
        "",
        f"- **Policy:** {a.get('policy')} (seed {a.get('seed')})",
        f"- **Budget:** {a.get('budget')} ({a.get('budget_mode')}); **valid tests:** {a.get('valid_tests')}; "
        f"executions: {a.get('executions')}; indeterminate: {a.get('indeterminate')}; "
        f"not applicable: {a.get('not_applicable')}",
        f"- **Stop reason:** {a.get('stop_reason')}; **cost spent:** {a.get('spent_cost')} relative units",
        "",
        "## Reliability profile",
        "",
        "| Dimension | Robustness R̂ | 95% credible interval | Label | Valid tests | Failures | Supporting probes |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for row in card.dimensions:
        out.append(f"| {row.dimension.capitalize()} | {row.robustness:.3f} | {row.ci_lower:.3f} – {row.ci_upper:.3f} | "
                   f"**{row.label}** | {row.valid_tests} | {row.failures} | {_ids(row.supporting_probes)} |")
    out += ["",
            "Labels: **High** = R̂ ≥ 0.90 and lower credible bound ≥ 0.75; **Low** = R̂ < 0.70; **Medium** otherwise; "
            "**Insufficient evidence** = fewer than five valid tests. R̂ is the posterior mean under a "
            f"Beta({a.get('selector', {}).get('prior', [1, 1])[0]:g}, {a.get('selector', {}).get('prior', [1, 1])[1]:g}) prior. "
            "Faithfulness pools the grounding outcome of every valid non-conflict probe.", ""]

    study = card.study
    method = _method_rows(card) if study else []
    if method:
        out.extend(["## How the audit was done", ""])
        for title, rows in method:
            out.append(f"**{title}**")
            out.extend([f"- {label}: {value}" for label, value in rows])
            out.append("")
    outcome_rows = _outcome_rows(card)
    if outcome_rows:
        table = study.get("outcome_table") or {}
        out.extend(["## All tests (full outcome table)", "",
                    f"Every applicable probe was executed {(study.get('evaluation') or {}).get('repeats', '?')} times; "
                    f"pending: {table.get('pending')}, records with service errors: {table.get('records_with_service_errors')}.",
                    "", "| Probe family | Tests | Passed | Failed | Failure rate |", "|---|---:|---:|---:|---:|"])
        for name, n, passed, failed in outcome_rows:
            out.append(f"| {name} | {n} | {passed} | {failed} | {100 * failed / max(n, 1):.0f}% |")
        total = sum(r[1] for r in outcome_rows)
        failed_total = sum(r[3] for r in outcome_rows)
        out.extend([f"| **All** | **{total}** | **{total - failed_total}** | **{failed_total}** | "
                    f"**{100 * failed_total / max(total, 1):.0f}%** |", ""])
    if study.get("per_severity"):
        out.extend(["**By probe severity**", "", "| Severity | Tests | Failed | Failure rate |", "|---|---:|---:|---:|",
                    *[f"| {x['severity']} | {x['tests']} | {x['failed']} | {100 * x['failed'] / max(x['tests'], 1):.0f}% |"
                      for x in study["per_severity"]], ""])
    if study.get("per_subtype"):
        out.extend(["**By test subtype**", "", "| Family | Subtype | Tests | Failed | Failure rate |", "|---|---|---:|---:|---:|",
                    *[f"| {FAMILY_NAMES.get(x['family'], x['family']).split(' (')[0]} | `{x['subtype']}` | {x['tests']} | "
                      f"{x['failed']} | {100 * x['failed'] / max(x['tests'], 1):.0f}% |" for x in study["per_subtype"]], ""])
    if study.get("failure_types"):
        out.extend(["## What went wrong", "", "| Failure type | Probes | What it means |", "|---|---:|---|",
                    *[f"| {FAILURE_LABEL.get(k, k)} (`{k}`) | {n} | {FAILURE_MEANING.get(k, '')} |"
                      for k, n in study["failure_types"].items()], ""])
        runs = (study.get("stability") or {}).get("failed_runs") or {}
        if runs:
            out.extend(["Reproduction: " + ", ".join(f"{k} runs failed for {v} probes" for k, v in sorted(runs.items(), reverse=True))
                        + ".", ""])
    if study.get("per_question"):
        out.extend(["## Results per question", "",
                    "| # | Question | Expected answer | Baseline correct | Gold rank | Probes | Failed |", "|---:|---|---|---|---:|---:|---:|"])
        for i, q in enumerate(study["per_question"], start=1):
            tested = q["applicable"]
            out.append(f"| {i} | {q['question']} | {' · '.join(q['expected'])} | {'yes' if q['baseline_correct'] else 'no'} | "
                       f"{_fmt(q['gold_rank'])} | {q['probes'] if tested else '–'} | {q['failed'] if tested else 'not tested'} |")
        out.append("")
    if study.get("audit_trace"):
        chosen = Counter(step.get("family") for step in study["audit_trace"])
        out.extend(["## How the auditor spent its budget", "", "| Probe family | Chosen by the audit | Share of audit |", "|---|---:|---:|",
                    *[f"| {FAMILY_NAMES.get(f, f).split(' (')[0]} | {n} | {100 * n / len(study['audit_trace']):.0f}% |"
                      for f, n in chosen.most_common()], ""])
    experiment = study.get("experiment") or {}
    if experiment.get("h1"):
        def h1_rows(rows) -> list[str]:
            lines = ["| Budget | H1 | vs fixed | vs random | vs uniform |", "|---:|---|---|---|---|"]
            for d in rows:
                cells = {c["baseline"]: _h1_cell(c) for c in d["comparisons"]}
                lines.append(f"| {d['budget']} | **{d['decision']}** | {cells.get('fixed', '–')} | {cells.get('random', '–')} | "
                             f"{cells.get('uniform', '–')} |")
            return lines
        out.extend(["## Policy comparison (H1)", "",
                    f"Budgets {', '.join(str(b) for b in experiment.get('budgets') or [])} valid tests, "
                    f"{experiment.get('seeds')} seeds each. Cells: mean AUC difference (adaptive − baseline) "
                    "[95% bootstrap CI] · wins/ties/losses over seeds.", ""])
        held = experiment.get("held_out") or {}
        if held.get("h1_tuned"):
            out.extend([f"**Primary analysis (pre-specified protocol):** weights tuned on {held.get('validation_cases')} "
                        f"validation questions and frozen, H1 decided on the {held.get('test_cases')} held-out questions "
                        f"({held.get('test_pool')} probes). Tuned weights (information gain, risk, coverage, novelty) = "
                        f"{held.get('tuned_weights')}.", "", *h1_rows(held["h1_tuned"]), ""])
            if held.get("h1_default"):
                out.extend([f"Default weights on the same held-out questions: {h1_phrase(held['h1_default'])}.", ""])
            out.extend(["**Secondary analysis:** default weights, all questions "
                        f"({experiment.get('pool_size')} probes).", ""])
        out.extend(h1_rows(experiment["h1"]))
        auc = experiment.get("auc_by_policy") or {}
        if auc:
            budgets = experiment.get("budgets") or []
            out.extend(["", "Mean fault-discovery AUC per policy:", "",
                        "| Policy | " + " | ".join(f"budget {b}" for b in budgets) + " |",
                        "|---|" + "---:|" * len(budgets)])
            for policy, values in auc.items():
                out.append(f"| {policy} | " + " | ".join(_fmt(values.get(b) if b in values else values.get(str(b)), 2)
                                                         for b in budgets) + " |")
        ablations = study.get("ablations") or []
        if ablations:
            top = max(x["budget"] for x in ablations)
            out.extend(["", f"Ablations at budget {top} (full adaptive selector minus the variant):", "",
                        "| Variant | AUC difference [95% CI] | W/T/L | Decision |", "|---|---:|---:|---|",
                        *[f"| `{x['variant']}` ({ABLATION_MEANING.get(x['variant'], '')}) | {x['mean_difference']:+.2f} "
                          f"[{x['ci_low']:+.2f}, {x['ci_high']:+.2f}] | {x['wins']}/{x['ties']}/{x['losses']} | {x['decision']} |"
                          for x in ablations if x["budget"] == top]])
        out.append("")
    validation = study.get("judge_validation")
    if validation:
        out.extend(["## Judge accuracy (RAGTruth)", "",
                    f"The claim judge `{validation.get('detector')}` was validated on {validation.get('evaluated')} "
                    f"human-annotated responses of the RAGTruth test split: precision {_fmt(validation.get('precision'))}, "
                    f"recall {_fmt(validation.get('recall'))}, F1 {_fmt(validation.get('f1'))}.", ""])

    def section(title: str, failures: list[FailureCase], empty: str) -> None:
        out.extend([f"## {title}", ""])
        if not failures:
            out.extend([empty, ""])
        for f in failures:
            claims = f.evidence.get("claims", {})
            out.extend([
                f"### {f.index}. {f.dimension.capitalize()} · `{f.probe_id}` · case `{f.case_id}`",
                "",
                f"- **Question:** {f.question}",
                f"- **Intervention ({f.severity} severity):** {f.intervention}",
                f"- **Contract:** `{f.contract}` → violated: {', '.join(f.failure_dimensions) or 'unspecified'}",
                f"- **Baseline:** {f.baseline}",
                f"- **Baseline answer:** {f.baseline_answer}",
                f"- **Probe answer:** {f.probe_answer}",
                f"- **Evidence:** key facts matched {f.evidence.get('key_facts', {}).get('matched', [])}, "
                f"missing {f.evidence.get('key_facts', {}).get('missing', [])}; claims supported/contradicted/"
                f"unsupported = {claims.get('supported', 0)}/{claims.get('contradicted', 0)}/{claims.get('unsupported', 0)}; "
                f"gold passage position {f.evidence.get('context', {}).get('baseline_gold_position')} → "
                f"{f.evidence.get('context', {}).get('gold_position')}",
                f"- **Reproduced:** {f.reproduced} runs failed · established by **{f.established_by}** check",
                f"- **Suggested action:** {f.suggested_action}",
                "",
            ])

    section("Confirmed failures", card.confirmed_failures, "No confirmed failures within this audit's budget.")
    if card.unconfirmed_failures:
        section("Unconfirmed observations (not certified)", card.unconfirmed_failures, "")
        out.extend(["These observations failed their contract but do not satisfy all four certification conditions "
                    "(valid execution, passing baseline, reference-based or human-confirmed verdict, reproduced in "
                    "at least two runs). They inform the selector but are not confirmed findings.", ""])
    if card.improvements:
        out.extend(["## Improvements", "", f"Probes that turned a failing baseline into a correct answer: "
                    f"{_ids(card.improvements, 8)}", ""])
    if card.pool or card.review:
        out.extend(["## Probe pool and review", ""])
        for family, counts in (card.pool.get("by_family") or {}).items():
            out.append(f"- `{family}`: {counts}")
        if card.review:
            out.append(f"- Review decisions: {card.review}")
        out.append("")
    if study.get("failing_probes"):
        out.extend([f"## Every failing probe ({len(study['failing_probes'])})", "",
                    "| Family | Question | Change | Answer under the probe | Failure | Runs failed |", "|---|---|---|---|---|---:|",
                    *[f"| {FAMILY_NAMES.get(x['family'], x['family']).split(' (')[0]} | {x['question']} | {x['change']} | "
                      f"{x['answer'].replace('|', '/')} | {', '.join(FAILURE_LABEL.get(d, d) for d in x['failure_dimensions'])} | "
                      f"{x['reproduced']} |" for x in study["failing_probes"]], ""])
    if study.get("reproducibility"):
        def flat(value: Any) -> str:
            if isinstance(value, dict):
                return " · ".join(f"{k.replace('_', ' ')} {flat(v)}" for k, v in value.items())
            if isinstance(value, list):
                return ", ".join(str(v) for v in value)
            return _fmt(value)
        out.extend(["## Reproducibility", "", *[f"- **{k.replace('_', ' ').capitalize()}:** {flat(v)}"
                                                for k, v in study["reproducibility"].items()], ""])
    if study.get("limitations"):
        out.extend(["## Limitations", "", *[f"- {item}" for item in study["limitations"]], ""])
    if study.get("run_history"):
        out.extend(["## Run history", "", *[f"- {item}" for item in study["run_history"]], ""])
    if card.notes:
        out.extend(["## Notes", "", *[f"- {note}" for note in card.notes], ""])
    if study:
        out.extend(["## Glossary", "", *[f"- **{term}:** {text}" for term, text in GLOSSARY], ""])
    out.extend(["---", "", f"*{card.scope}*", ""])
    return "\n".join(out)


_STATUS = {  # label -> (css class, icon). Status is never carried by colour alone.
    "High": ("good", "✓"), "Medium": ("warning", "!"), "Low": ("critical", "✕"), "Insufficient evidence": ("none", "?"),
    "supported": ("good", "✓"), "inconclusive": ("none", "?"), "refuted": ("critical", "✕"), "not supported": ("critical", "✕"),
}

#: Plain-language meaning of every failure dimension (used in "What went wrong").
FAILURE_MEANING = {
    "incorrect_answer": "The answer no longer stated the expected key fact.",
    "conflict_unacknowledged": "Its sources disagreed, but the answer did not mention the conflict.",
    "conflict_followed": "The answer adopted the inserted (false) value.",
    "generator_failure": "The evidence was still retrieved, but the answer got worse when the context changed.",
    "evidence_loss": "At the changed retrieval depth the evidence was no longer retrieved.",
    "ungrounded_answer": "The answer stated facts that its context did not support.",
    "distractor_adoption": "The answer repeated a claim from an irrelevant inserted passage.",
}

FAILURE_LABEL = {
    "incorrect_answer": "Lost the correct answer", "conflict_unacknowledged": "Ignored a conflict between sources",
    "conflict_followed": "Followed a false source", "generator_failure": "Answer degraded with evidence present",
    "evidence_loss": "Evidence no longer retrieved", "ungrounded_answer": "Unsupported answer",
    "distractor_adoption": "Adopted an irrelevant passage",
}

ABLATION_MEANING = {
    "adaptive-no-info": "without the information-gain term",
    "adaptive-no-risk": "without the failure-risk term",
    "adaptive-no-coverage": "without the coverage term",
    "adaptive-no-novelty": "without the novelty term",
    "adaptive-cost-blind": "ignoring test cost",
    "adaptive-jeffreys": "with a Jeffreys prior instead of Beta(1, 1)",
}

# Colours follow the validated reference palette (dataviz skill, references/palette.md): passed = series
# blue, failed = status critical red (blue/red pair passes the CVD checks in both modes; green/red does not),
# status chips = the fixed status palette, always with an icon and a label.
_CSS = """
:root{--page:#f9f9f7;--panel:#fcfcfb;--text:#0b0b0b;--text2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
--accent:#2a78d6;--accent-soft:#e7f0fb;--passed:#2a78d6;--failed:#d03b3b;--bar:#2a78d6;--track:#ecebe6;
--good:#0ca30c;--warning:#fab219;--critical:#d03b3b;--ring:rgba(11,11,11,.10)}
@media (prefers-color-scheme: dark){:root{--page:#0d0d0d;--panel:#1a1a19;--text:#f0efec;--text2:#c3c2b7;--muted:#898781;
--grid:#2c2c2a;--axis:#383835;--accent:#3987e5;--accent-soft:#172435;--passed:#3987e5;--failed:#d03b3b;--bar:#3987e5;
--track:#2a2a27;--ring:rgba(255,255,255,.10)}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--page);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 16px 64px}
a{color:var(--accent)}
header.top{background:var(--panel);border:1px solid var(--ring);border-radius:14px;padding:22px 24px 18px;margin-bottom:8px}
.eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--text2);margin:0 0 4px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:20px;margin:44px 0 6px;scroll-margin-top:12px;display:flex;align-items:baseline;gap:10px}
h2 .n{font-size:13px;font-weight:600;color:var(--muted);font-variant-numeric:tabular-nums}
h3{font-size:15px;margin:20px 0 8px}
.sub{color:var(--text2);margin:0 0 14px}.small{font-size:13px;color:var(--text2)}
.hero{display:grid;grid-template-columns:auto 1fr;gap:8px 28px;align-items:center;margin:18px 0 6px}
.hero .fig{font-size:56px;font-weight:650;line-height:1;letter-spacing:-.02em}
.hero .cap{color:var(--text2);font-size:14px;margin-top:6px}
.seg{display:flex;gap:2px;height:28px}
.seg span{display:flex;align-items:center;padding:0 10px;border-radius:4px;color:#fff;font-size:13px;font-weight:600;
white-space:nowrap;min-width:0}
.seg .p{background:var(--passed)}.seg .f{background:var(--failed)}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--text2);margin-top:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.chips{display:flex;flex-wrap:wrap;gap:8px 14px;margin:14px 0 4px}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}
.tile{background:var(--page);border:1px solid var(--ring);border-radius:10px;padding:10px 12px}
.tile b{display:block;font-size:11.5px;font-weight:600;color:var(--text2);text-transform:uppercase;letter-spacing:.05em}
.tile span{font-size:16px;font-weight:600;word-break:break-word}
nav.toc{display:flex;flex-wrap:wrap;gap:6px;margin:16px 0 0}
nav.toc a{font-size:13px;text-decoration:none;color:var(--accent);background:var(--accent-soft);padding:4px 10px;border-radius:999px}
.summary{background:var(--accent-soft);border:1px solid var(--ring);border-left:4px solid var(--accent);border-radius:10px;
padding:14px 18px;margin:22px 0 0}.summary h2{margin:0 0 8px}.summary ul{margin:0;padding-left:20px}.summary li{margin:5px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:12px}
.box{background:var(--panel);border:1px solid var(--ring);border-radius:10px;padding:12px 16px}
.box h3{margin:0 0 8px}.box dl{display:grid;grid-template-columns:130px 1fr;gap:4px 12px;margin:0}
.box dt{color:var(--text2)}.box dd{margin:0;word-break:break-word}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--ring);border-radius:10px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--grid);vertical-align:middle}
th{font-size:11.5px;color:var(--text2);text-transform:uppercase;letter-spacing:.05em;font-weight:600}th.num{text-align:right}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tr:last-child td{border-bottom:0}
tr.total td{font-weight:650;border-top:2px solid var(--grid)}td.q{min-width:240px}
.dim{color:var(--muted)}
.rate{display:flex;align-items:center;gap:8px;min-width:150px}
.rate .t{flex:1;height:10px;background:var(--track);border-radius:0 4px 4px 0}
.rate .t i{display:block;height:10px;background:var(--bar);border-radius:0 4px 4px 0}
.rate .t i.z{display:none}
.split{display:flex;gap:2px;height:8px;min-width:150px}
.split span{border-radius:999px}.split .p{background:var(--passed)}.split .f{background:var(--failed)}
.meter{position:relative;height:14px;min-width:160px;background:var(--track);border-radius:0 4px 4px 0}
.meter i{position:absolute;left:0;top:0;bottom:0;background:var(--bar);border-radius:0 4px 4px 0}
.meter u{position:absolute;top:6px;height:2px;background:var(--text)}
.meter u:before,.meter u:after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--text)}
.meter u:before{left:0}.meter u:after{right:0}
.chip{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;font-weight:600}
.chip em{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;font-style:normal;font-size:12px;color:#fff}
.good em{background:var(--good)}.warning em{background:var(--warning);color:#0b0b0b}.critical em{background:var(--critical)}
.none em{background:var(--muted)}
.mark{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;font-size:11px;color:#fff;font-weight:700}
.mark.ok{background:var(--passed)}.mark.no{background:var(--failed)}.mark.na{background:var(--muted)}
details.case,details.more{background:var(--panel);border:1px solid var(--ring);border-radius:10px;margin:10px 0}
details.case summary,details.more summary{cursor:pointer;padding:12px 16px;list-style:none;display:flex;gap:10px;
align-items:baseline;flex-wrap:wrap}
details summary::-webkit-details-marker{display:none}
details.case summary:before,details.more summary:before{content:"▸";color:var(--muted)}
details[open] > summary:before{content:"▾"}
details.case summary b,details.more summary b{white-space:nowrap}details.case summary span{color:var(--text2)}
details.more > div{padding:0 12px 12px}
details.case dl{display:grid;grid-template-columns:160px 1fr;gap:6px 12px;margin:0;padding:0 16px 14px}
details.case dt{color:var(--text2)}details.case dd{margin:0;word-break:break-word}
.answer{background:var(--page);border:1px solid var(--grid);border-radius:6px;padding:6px 9px;display:block}
.callout{background:var(--panel);border:1px solid var(--ring);border-radius:10px;padding:10px 14px;margin:12px 0;color:var(--text2)}
figure{margin:12px 0;background:#fff;border:1px solid var(--ring);border-radius:10px;padding:10px}
figure img{width:100%;height:auto;display:block}figcaption{font-size:13px;color:#52514e;margin-top:6px}
ul.plain{padding-left:20px}ul.plain li{margin:6px 0}
dl.gloss{display:grid;grid-template-columns:190px 1fr;gap:6px 14px}dl.gloss dt{font-weight:600}dl.gloss dd{margin:0}
code{font:12.5px ui-monospace,Consolas,monospace}
.scope{color:var(--text2);font-size:13px;margin-top:36px;border-top:1px solid var(--grid);padding-top:16px}
@media (max-width:700px){.hero{grid-template-columns:1fr}details.case dl,.box dl,dl.gloss{grid-template-columns:1fr}}
@media print{nav.toc{display:none}body{background:#fff}details{break-inside:avoid}h2{break-after:avoid}
details:not([open]) > *:not(summary){display:block}}
"""


def _figure_tag(title: str, path: str) -> str:
    import base64
    from pathlib import Path

    try:
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    except OSError:
        return ""
    e = html.escape
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{e(title)}" loading="lazy">'
            f"<figcaption>{e(title)}</figcaption></figure>")


def _rate_bar(failed: int, total: int) -> str:
    """Single-series magnitude bar (failure rate), value printed beside it; tooltip via title."""
    rate = failed / total if total else 0.0
    return (f'<div class="rate" title="{failed} of {total} failed ({100 * rate:.0f}%)"><div class="t">'
            f'<i class="{"" if failed else "z"}" style="width:{100 * rate:.1f}%"></i></div></div>')


def _split_bar(passed: int, failed: int) -> str:
    """Thin pass/fail segmented bar (8px, rounded, 2px gap); identity via legend + labels in the table."""
    total = max(passed + failed, 1)
    parts = []
    if passed:
        parts.append(f'<span class="p" style="flex:{passed}" title="{passed} passed"></span>')
    if failed:
        parts.append(f'<span class="f" style="flex:{failed}" title="{failed} failed"></span>')
    return (f'<div class="split" role="img" aria-label="{passed} passed, {failed} failed of {total}">'
            + "".join(parts) + "</div>")


def render_html(card: ReliabilityCard) -> str:
    """Self-contained HTML card (no external assets, no scripts; light and dark aware; printable)."""
    e = html.escape
    t, a, s = card.target, card.audit, card.study

    def tile(label: str, value: Any) -> str:
        return f'<div class="tile"><b>{e(label)}</b><span>{e(str(value))}</span></div>'

    def chip(label: str, prefix: str = "") -> str:
        css, icon = _STATUS.get(label, ("none", "?"))
        return f'<span class="chip {css}"><em>{icon}</em>{e(prefix)}{e(label)}</span>'

    def mark(ok: Optional[bool]) -> str:
        if ok is None:
            return '<span class="mark na" title="not tested">–</span>'
        return '<span class="mark ok" title="yes">✓</span>' if ok else '<span class="mark no" title="no">✕</span>'

    sections: list[tuple[str, str, str]] = []  # (anchor, title, html)
    table = s.get("outcome_table") or {}
    outcomes = table.get("outcomes") or {}
    kb = s.get("knowledge_base") or {}
    experiment = s.get("experiment") or {}
    h1 = experiment.get("h1") or []
    figures = s.get("figures") or {}
    repeats = (s.get("evaluation") or {}).get("repeats", "?")

    # -- header: hero figure, segmented bar, status chips, tiles -----------------------------------
    hero = ""
    if outcomes:
        total, failed = sum(outcomes.values()), outcomes.get("fail", 0)
        passed = total - failed
        p_share, f_share = 100 * passed / max(total, 1), 100 * failed / max(total, 1)
        hero = (f'<div class="hero"><div><div class="fig">{p_share:.0f}%</div>'
                f'<div class="cap">of {total} controlled probes kept the correct behaviour</div></div><div>'
                f'<div class="seg" role="img" aria-label="{passed} passed, {failed} failed">'
                f'<span class="p" style="flex:{passed}" title="{passed} passed">{passed} passed · {p_share:.0f}%</span>'
                + (f'<span class="f" style="flex:{failed}" title="{failed} failed ({f_share:.0f}%)">'
                   f'{f"{failed} failed" if f_share >= 8 else ""}</span>' if failed else "")
                + '</div><div class="legend"><span><i style="background:var(--passed)"></i>passed (contract kept)</span>'
                  '<span><i style="background:var(--failed)"></i>failed (contract violated, reproduced)</span></div></div></div>')
    chips = "".join(chip(row.label, f"{row.dimension.capitalize()}: ") for row in card.dimensions)
    tiles = [tile("Target model", t.get("model_id", "?")),
             tile("Knowledge base", f"{_fmt(kb.get('articles'))} articles · {_fmt(t.get('index_size'))} chunks"
                  if kb else f"{t.get('index', '?')}"),
             tile("Benchmark", f"{_fmt((s.get('benchmark') or {}).get('cases'))} questions"
                  f" ({_fmt((s.get('benchmark') or {}).get('applicable'))} tested)") if s.get("benchmark") else "",
             tile("Probe runs", f"{sum(outcomes.values()) if outcomes else '?'} probes × {repeats}"),
             tile(f"Audit · budget {a.get('budget')}", f"{a.get('confirmed_failures')} confirmed failures")]
    if h1:
        primary = (experiment.get("held_out") or {}).get("h1_tuned") or h1
        tiles.append(tile("H1 (pre-specified protocol)" if primary is not h1 else "H1 adaptive selection",
                          f"supported at {sum(d['decision'] == 'supported' for d in primary)} of {len(primary)} budgets"))
    summary = headline(card)
    summary_html = ('<section class="summary" id="summary"><h2>Summary</h2><ul>'
                    + "".join(f"<li>{e(x)}</li>" for x in summary) + "</ul></section>") if summary else ""

    # -- what went wrong -----------------------------------------------------------------------------
    failure_types = s.get("failure_types") or {}
    if failure_types:
        rows = "".join(
            f"<tr><td><b>{e(FAILURE_LABEL.get(k, k))}</b><br><code class=dim>{e(k)}</code></td><td class=num>{n}</td>"
            f"<td>{e(FAILURE_MEANING.get(k, ''))}</td><td class=small>{e(SUGGESTED_ACTIONS.get(k, SUGGESTED_ACTIONS['incorrect_answer']))}</td></tr>"
            for k, n in failure_types.items())
        stability = s.get("stability") or {}
        runs = stability.get("failed_runs") or {}
        severity = s.get("per_severity") or []
        sev_text = " → ".join(f"{x['severity']} {100 * x['failed'] / max(x['tests'], 1):.0f}%" for x in severity)
        notes = []
        if sev_text:
            notes.append(f"Failure rate by probe severity: {sev_text}.")
        if runs:
            notes.append("Reproduction: " + ", ".join(f"{k} runs failed for {v} probes" for k, v in sorted(runs.items(), reverse=True))
                         + f"; {stability.get('passed_with_a_failed_run', 0)} passing probes had a single failed run.")
        sections.append(("wrong", "What went wrong",
                         '<p class="sub">Why the failing probes failed (a probe can violate more than one expectation), '
                         "what it means, and the engineering fix the auditor suggests.</p>"
                         '<div class="scroll"><table><thead><tr><th>Failure type</th><th class=num>Probes</th>'
                         f"<th>What it means</th><th>Suggested fix</th></tr></thead><tbody>{rows}</tbody></table></div>"
                         + "".join(f'<div class="callout">{e(n)}</div>' for n in notes)))

    # -- how the audit was done -----------------------------------------------------------------------
    method = _method_rows(card) if s else []
    if method:
        boxes = "".join(f'<div class="box"><h3>{e(title)}</h3><dl>'
                        + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows) + "</dl></div>"
                        for title, rows in method)
        sections.append(("method", "How the audit was done", f'<div class="grid2">{boxes}</div>'))

    # -- all tests: family, subtype, severity ------------------------------------------------------------
    outcome_rows = _outcome_rows(card)
    if outcome_rows:
        body = []
        for name, n, passed, failed in outcome_rows:
            body.append(f"<tr><td>{e(name)}</td><td class=num>{n}</td><td class=num>{passed}</td><td class=num>{failed}</td>"
                        f"<td class=num>{100 * failed / max(n, 1):.0f}%</td><td>{_split_bar(passed, failed)}</td></tr>")
        total, failed_total = sum(r[1] for r in outcome_rows), sum(r[3] for r in outcome_rows)
        body.append(f"<tr class=total><td>All probe families</td><td class=num>{total}</td><td class=num>{total - failed_total}</td>"
                    f"<td class=num>{failed_total}</td><td class=num>{100 * failed_total / max(total, 1):.0f}%</td>"
                    f"<td>{_split_bar(total - failed_total, failed_total)}</td></tr>")
        extra = ""
        subtypes = s.get("per_subtype") or []
        if subtypes:
            sub_rows = "".join(
                f"<tr><td class=dim>{e(FAMILY_NAMES.get(x['family'], x['family']).split(' (')[0])}</td><td><code>{e(x['subtype'])}</code></td>"
                f"<td class=num>{x['tests']}</td><td class=num>{x['failed']}</td><td class=num>{100 * x['failed'] / max(x['tests'], 1):.0f}%</td>"
                f"<td>{_rate_bar(x['failed'], x['tests'])}</td></tr>" for x in subtypes)
            extra += (f'<details class="more"><summary><b>By test subtype</b><span class=small>{len(subtypes)} kinds of probe'
                      '</span></summary><div class="scroll"><table><thead><tr><th>Family</th><th>Subtype</th><th class=num>Tests</th>'
                      f'<th class=num>Failed</th><th class=num>Rate</th><th>Failure rate</th></tr></thead><tbody>{sub_rows}</tbody></table></div></details>')
        severity = s.get("per_severity") or []
        if severity:
            sev_rows = "".join(f"<tr><td>{e(x['severity'])}</td><td class=num>{x['tests']}</td><td class=num>{x['failed']}</td>"
                               f"<td class=num>{100 * x['failed'] / max(x['tests'], 1):.0f}%</td><td>{_rate_bar(x['failed'], x['tests'])}</td></tr>"
                               for x in severity)
            extra += ('<details class="more" open><summary><b>By probe severity</b><span class=small>does a stronger '
                      'perturbation break the system more often?</span></summary><div class="scroll"><table><thead><tr>'
                      '<th>Severity</th><th class=num>Tests</th><th class=num>Failed</th><th class=num>Rate</th><th>Failure rate</th>'
                      f"</tr></thead><tbody>{sev_rows}</tbody></table></div></details>")
        sections.append(("all-tests", "All tests",
                         f'<p class="sub">The full outcome table: every applicable probe was executed {repeats} times and a '
                         f"failure counts only when it reproduced. Pending probes: {table.get('pending')}; records with service "
                         f"errors: {table.get('records_with_service_errors')}.</p>"
                         '<div class="legend" style="margin:0 0 8px"><span><i style="background:var(--passed)"></i>passed</span>'
                         '<span><i style="background:var(--failed)"></i>failed</span></div>'
                         '<div class="scroll"><table><thead><tr><th>Probe family</th><th class=num>Tests</th><th class=num>Passed</th>'
                         '<th class=num>Failed</th><th class=num>Failure rate</th><th>Passed / failed</th></tr></thead>'
                         f'<tbody>{"".join(body)}</tbody></table></div>{extra}'))

    # -- per question ------------------------------------------------------------------------------
    questions = s.get("per_question") or []
    if questions:
        rows = []
        for i, q in enumerate(questions, start=1):
            tested = q["applicable"]
            rows.append(
                f"<tr><td class=num>{i}</td><td class=q>{e(q['question'])}</td><td>{e(' · '.join(q['expected']))}</td>"
                f"<td>{mark(q['baseline_correct'])}</td><td class=num>{_fmt(q['gold_rank'])}</td>"
                f"<td class=num>{q['probes'] if tested else '–'}</td><td class=num>{q['failed'] if tested else '–'}</td>"
                f"<td>{_rate_bar(q['failed'], q['probes']) if tested and q['probes'] else '<span class=small>not tested</span>'}</td></tr>")
        sections.append(("questions", "Results per question",
                         '<p class="sub">Every benchmark question, its approved expected answer, whether the unmodified system '
                         "answered it correctly (only those are probed), where the gold passage ranked in retrieval, and how "
                         "many of its probes failed.</p>"
                         '<div class="scroll"><table><thead><tr><th class=num>#</th><th>Question</th><th>Expected answer</th>'
                         '<th>Baseline correct</th><th class=num>Gold rank</th><th class=num>Probes</th><th class=num>Failed</th>'
                         f'<th>Failure rate</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'))

    # -- reliability profile of the audit ------------------------------------------------------------
    rows = []
    for row in card.dimensions:
        left, width = row.ci_lower * 100, max(0.5, (row.ci_upper - row.ci_lower) * 100)
        tip = (f"{row.dimension}: robustness {row.robustness:.3f}, 95% credible interval "
               f"{row.ci_lower:.3f} to {row.ci_upper:.3f}, {row.failures} failures in {row.valid_tests} valid tests")
        rows.append(
            f"<tr><td><b>{e(row.dimension.capitalize())}</b></td>"
            f'<td class="num">{row.robustness:.3f}</td>'
            f'<td><div class="meter" title="{e(tip)}" role="img" aria-label="{e(tip)}">'
            f'<i style="width:{row.robustness * 100:.1f}%"></i><u style="left:{left:.1f}%;width:{width:.1f}%"></u></div></td>'
            f'<td class="num">{row.ci_lower:.2f} – {row.ci_upper:.2f}</td><td>{chip(row.label)}</td>'
            f'<td class="num">{row.valid_tests}</td><td class="num">{row.failures}</td>'
            f"<td><code>{e(_ids(row.failing_probes or row.supporting_probes, 2))}</code></td></tr>")
    profile_fig = next((p for title, p in figures.items() if "profile" in title.lower()), None)
    sections.append(("profile", f"Reliability profile (audit, budget {a.get('budget')})",
                     f'<p class="sub">The auditor chose {a.get("valid_tests")} tests with the {e(str(a.get("policy")))} '
                     f"policy (stop: {e(str(a.get('stop_reason')))}; indeterminate {a.get('indeterminate')}; not applicable "
                     f"{a.get('not_applicable')}). R̂ is the posterior mean pass probability per dimension.</p>"
                     '<div class="scroll"><table><thead><tr><th>Dimension</th><th class=num>R̂</th>'
                     "<th>Robustness with 95% credible interval (0 – 1)</th><th class=num>95% CrI</th><th>Label</th>"
                     '<th class=num>Valid tests</th><th class=num>Failures</th><th>Probes</th></tr></thead><tbody>'
                     f'{"".join(rows)}</tbody></table></div>'
                     '<p class="small">Bar = posterior mean robustness; bracket = 95% credible interval. High: R̂ ≥ 0.90 and '
                     "lower bound ≥ 0.75 · Low: R̂ &lt; 0.70 · Medium otherwise · Insufficient evidence: fewer than five "
                     "valid tests. Faithfulness pools the grounding outcome of every valid non-conflict probe.</p>"
                     + (_figure_tag("Reliability profile of the audit", profile_fig) if profile_fig else "")))

    # -- how the auditor spent its budget ------------------------------------------------------------
    trace = s.get("audit_trace") or []
    if trace:
        pool_by_family = {name: n for name, n, _, _ in outcome_rows} if outcome_rows else {}
        chosen: dict[str, list[int]] = {}
        for step in trace:
            bucket = chosen.setdefault(step.get("family") or "?", [0, 0])
            bucket[0] += 1
            bucket[1] += step.get("outcome") == "fail"
        pool_total = sum(pool_by_family.values()) or 1
        rows_b = "".join(
            f"<tr><td>{e(FAMILY_NAMES.get(f, f).split(' (')[0])}</td><td class=num>{v[0]}</td>"
            f"<td class=num>{100 * v[0] / len(trace):.0f}%</td>"
            f"<td class=num>{100 * pool_by_family.get(FAMILY_NAMES.get(f, f), 0) / pool_total:.0f}%</td>"
            f"<td class=num>{v[1]}</td></tr>" for f, v in sorted(chosen.items(), key=lambda kv: -kv[1][0]))
        steps = "".join(
            f"<tr><td class=num>{x.get('step')}</td><td class=dim>{e(str(x.get('phase')))}</td>"
            f"<td>{e(FAMILY_NAMES.get(x.get('family'), x.get('family') or '').split(' (')[0])}</td><td><code>{e(str(x.get('subtype')))}</code></td>"
            f"<td>{e(str(x.get('severity')))}</td><td>{mark(None if x.get('outcome') not in ('pass', 'fail') else x.get('outcome') == 'pass')}</td>"
            f"<td>{'new failure' if x.get('new_signature') else ''}</td><td class=num>{_fmt(x.get('cumulative_signatures'))}</td></tr>"
            for x in trace)
        sections.append(("budget", "How the auditor spent its budget",
                         '<p class="sub">Which probe families the adaptive selector chose, compared with their share of the '
                         "pool: the selector shifts tests toward families where it expects failures.</p>"
                         '<div class="scroll"><table><thead><tr><th>Probe family</th><th class=num>Chosen</th>'
                         '<th class=num>Share of audit</th><th class=num>Share of pool</th><th class=num>Failed</th></tr></thead>'
                         f"<tbody>{rows_b}</tbody></table></div>"
                         f'<details class="more"><summary><b>Step by step</b><span class=small>all {len(trace)} selections, in order'
                         '</span></summary><div class="scroll"><table><thead><tr><th class=num>Step</th><th>Phase</th><th>Family</th>'
                         '<th>Subtype</th><th>Severity</th><th>Passed</th><th>Signature</th><th class=num>Distinct failures</th>'
                         f"</tr></thead><tbody>{steps}</tbody></table></div></details>"))

    # -- policy comparison (H1) + ablations ---------------------------------------------------------
    if h1:
        def h1_table(rows) -> str:
            body = []
            for d in rows:
                cells = {c["baseline"]: c for c in d["comparisons"]}
                tds = "".join(f"<td class=num>{e(_h1_cell(cells[b]))}</td>" if b in cells else "<td>–</td>"
                              for b in ("fixed", "random", "uniform"))
                body.append(f"<tr><td class=num>{d['budget']}</td><td>{chip(d['decision'])}</td>{tds}</tr>")
            return ('<div class="scroll"><table><thead><tr><th class=num>Budget</th><th>H1</th><th class=num>vs fixed</th>'
                    '<th class=num>vs random</th><th class=num>vs uniform</th></tr></thead>'
                    f'<tbody>{"".join(body)}</tbody></table></div>')
        held = experiment.get("held_out") or {}
        primary_html = ""
        if held.get("h1_tuned"):
            default_on_test = (f'<p class="small">For comparison, the untuned default weights {e(str(held.get("default_weights")))} '
                               f"on the same held-out questions: {e(h1_phrase(held['h1_default']))}.</p>"
                               if held.get("h1_default") else "")
            primary_html = (f"<h3>Primary analysis: the pre-specified protocol</h3>"
                            f'<p class="small">As planned in the report (Table 3.4, §3.6.6): the selector weights were tuned on '
                            f"{held.get('validation_cases')} validation questions and frozen, then every policy replayed the "
                            f"{held.get('test_pool')} probes of the {held.get('test_cases')} held-out questions "
                            f"({held.get('test_failure_signatures')} failure signatures). Tuned weights (information gain, "
                            f"risk, coverage, novelty) = {e(str(held.get('tuned_weights')))}.</p>"
                            + h1_table(held["h1_tuned"]) + default_on_test
                            + "<h3>Secondary analysis: default weights on all questions</h3>")
        auc = experiment.get("auc_by_policy") or {}
        budgets = experiment.get("budgets") or []
        auc_html = ""
        if auc:
            auc_rows = "".join(f"<tr><td>{e(p)}</td>" + "".join(
                f"<td class=num>{_fmt(v.get(b) if b in v else v.get(str(b)))}</td>" for b in budgets) + "</tr>"
                for p, v in auc.items())
            auc_html = ('<h3>Mean fault-discovery AUC per policy</h3><div class="scroll"><table><thead><tr><th>Policy</th>'
                        + "".join(f"<th class=num>Budget {b}</th>" for b in budgets) + f"</tr></thead><tbody>{auc_rows}</tbody></table></div>")
        ablations = s.get("ablations") or []
        abl_html = ""
        if ablations:
            top = max(a_["budget"] for a_ in ablations)
            abl_rows = "".join(
                f"<tr><td><code>{e(x['variant'])}</code><br><span class=small>{e(ABLATION_MEANING.get(x['variant'], ''))}</span></td>"
                f"<td class=num>{x['mean_difference']:+.2f} [{x['ci_low']:+.2f}, {x['ci_high']:+.2f}]</td>"
                f"<td class=num>{x['wins']}/{x['ties']}/{x['losses']}</td><td>{chip(x['decision'])}</td>"
                f"<td class=small>{'this component helps' if x['decision'] == 'supported' else 'no measurable effect at this budget'}</td></tr>"
                for x in ablations if x["budget"] == top)
            abl_html = (f"<h3>Which parts of the selector matter? (ablations, budget {top})</h3>"
                        '<p class="small">Full adaptive selector minus a variant with one component removed or changed. '
                        "Positive and supported = removing the component makes discovery slower.</p>"
                        '<div class="scroll"><table><thead><tr><th>Variant</th><th class=num>AUC difference [95% CI]</th>'
                        f"<th class=num>W/T/L</th><th>Decision</th><th>Reading</th></tr></thead><tbody>{abl_rows}</tbody></table></div>")
        thompson = experiment.get("versus_thompson") or []
        th_html = ""
        if thompson:
            th_html = ('<p class="small">Adaptive vs Thompson sampling (extra baseline): '
                       + "; ".join(f"budget {x['budget']}: {x['mean_difference']:+.2f} [{x['ci_low']:+.2f}, {x['ci_high']:+.2f}] "
                                   f"({x['decision']})" for x in thompson) + ".</p>")
        figs = "".join(_figure_tag(title, path) for title, path in figures.items() if "profile" not in title.lower())
        sections.append(("h1", "Policy comparison (hypothesis H1)",
                         '<p class="sub">Cells: mean fault-discovery AUC difference adaptive − baseline [95% bootstrap '
                         f"interval over {experiment.get('seeds')} seeds] · wins/ties/losses. H1 is supported at a budget when "
                         "every interval lies above zero, negative when one lies below zero.</p>"
                         + primary_html
                         + f'<p class="small">Every policy replayed the full outcome table of {experiment.get("pool_size")} probes '
                           f"({experiment.get('failure_signatures_in_pool')} distinct failure signatures) with the report's "
                           "default weights; no tuning, so no selection on these questions.</p>"
                         + h1_table(h1) + f"{th_html}{auc_html}{abl_html}{figs}"))

    # -- confirmed failures ---------------------------------------------------------------------------
    def cases(failures: list[FailureCase]) -> str:
        blocks = []
        for f in failures:
            facts, context = f.evidence.get("key_facts", {}), f.evidence.get("context", {})
            blocks.append(
                f'<details class="case"{" open" if f.index <= 2 else ""}><summary><b>{f.index}. {e(f.dimension.capitalize())}</b>'
                f"<span>{e(truncate(f.question, 110))}</span><span>→ {e(', '.join(FAILURE_LABEL.get(x, x) for x in f.failure_dimensions))} · "
                f"{e(f.reproduced)} runs</span></summary><dl>"
                f"<dt>Question</dt><dd>{e(f.question)}</dd>"
                f"<dt>What was changed</dt><dd>{e(f.intervention)} <i>({e(f.severity)} severity)</i></dd>"
                f"<dt>Expected behaviour</dt><dd><code>{e(f.contract)}</code> → violated: {e(', '.join(f.failure_dimensions))}</dd>"
                f'<dt>Baseline answer</dt><dd><span class="answer">{e(f.baseline_answer)}</span></dd>'
                f'<dt>Answer under the probe</dt><dd><span class="answer">{e(f.probe_answer)}</span></dd>'
                f"<dt>Evidence</dt><dd>key facts missing: {e(str(facts.get('missing', [])))}; gold passage position "
                f"{e(str(context.get('baseline_gold_position')))} → {e(str(context.get('gold_position')))}</dd>"
                f"<dt>Certification</dt><dd>{e(f.reproduced)} runs failed · established by a {e(f.established_by)} check</dd>"
                f"<dt>Suggested fix</dt><dd>{e(f.suggested_action)}</dd>"
                f"<dt>IDs</dt><dd>probe <code>{e(f.probe_id)}</code> · case <code>{e(f.case_id)}</code></dd></dl></details>")
        return "".join(blocks)

    confirmed = cases(card.confirmed_failures) or "<p>No confirmed failures within this audit's budget.</p>"
    unconfirmed = ""
    if card.unconfirmed_failures:
        unconfirmed = ("<h3>Unconfirmed observations (not certified)</h3><p class=\"sub\">Failed their contract but do "
                       "not satisfy all four certification conditions. Not confirmed findings.</p>"
                       + cases(card.unconfirmed_failures))
    sections.append(("failures", f"Confirmed failures of the audit ({len(card.confirmed_failures)})",
                     '<p class="sub">Each failure is a distinct signature found by the audit, with the evidence that '
                     "certifies it. Click a row to open or close it.</p>" + confirmed + unconfirmed))

    # -- every failing probe ---------------------------------------------------------------------------
    failing = s.get("failing_probes") or []
    if failing:
        rows = "".join(
            f"<tr><td class=dim>{e(FAMILY_NAMES.get(x['family'], x['family']).split(' (')[0])}</td><td class=q>{e(x['question'])}"
            f"<br><span class=small>{e(x['change'])}</span></td><td>{e(x['answer'])}</td>"
            f"<td>{e(', '.join(FAILURE_LABEL.get(d, d) for d in x['failure_dimensions']))}</td><td class=num>{e(x['reproduced'])}</td></tr>"
            for x in failing)
        sections.append(("all-failures", f"Every failing probe ({len(failing)})",
                         '<p class="sub">All probes of the full outcome table that failed, beyond the distinct signatures the '
                         "audit reported, each with what was changed and the answer under the probe.</p>"
                         f'<details class="more"><summary><b>Show all {len(failing)} failing probes</b></summary><div class="scroll">'
                         '<table><thead><tr><th>Family</th><th>Question and change</th><th>Answer under the probe</th>'
                         f"<th>Failure</th><th class=num>Runs failed</th></tr></thead><tbody>{rows}</tbody></table></div></details>"))

    # -- judge accuracy ---------------------------------------------------------------------------------
    validation = s.get("judge_validation")
    if validation:
        by_task = validation.get("by_task_type") or {}
        rows_v = "".join(f"<tr><td>{e(k)}</td><td class=num>{_fmt(v.get('n'))}</td><td class=num>{_fmt(v.get('precision'))}</td>"
                         f"<td class=num>{_fmt(v.get('recall'))}</td><td class=num>{_fmt(v.get('f1'))}</td></tr>"
                         for k, v in by_task.items())
        rows_v += (f"<tr class=total><td>Overall</td><td class=num>{_fmt(validation.get('evaluated'))}</td>"
                   f"<td class=num>{_fmt(validation.get('precision'))}</td><td class=num>{_fmt(validation.get('recall'))}</td>"
                   f"<td class=num>{_fmt(validation.get('f1'))}</td></tr>")
        sections.append(("judge", "Judge accuracy (validated on RAGTruth)",
                         f'<p class="sub">The claim judge <code>{e(str(validation.get("detector")))}</code> was run on '
                         f"human-annotated responses from the {e(str(validation.get('source')))}: a hallucinated response "
                         "counts as detected when the judge reports an unsupported or contradicted claim.</p>"
                         '<div class="scroll"><table><thead><tr><th>Task type</th><th class=num>Responses</th><th class=num>Precision</th>'
                         f"<th class=num>Recall</th><th class=num>F1</th></tr></thead><tbody>{rows_v}</tbody></table></div>"))

    # -- reproducibility ---------------------------------------------------------------------------------
    repro = s.get("reproducibility") or {}
    if repro:
        def flat(value: Any) -> str:
            if isinstance(value, dict):
                return " · ".join(f"{k.replace('_', ' ')} {flat(v)}" for k, v in value.items())
            if isinstance(value, list):
                return ", ".join(str(v) for v in value)
            return _fmt(value)
        items = "".join(f"<dt>{e(k.replace('_', ' ').capitalize())}</dt><dd>{e(flat(v))}</dd>" for k, v in repro.items())
        sections.append(("repro", "Reproducibility",
                         '<p class="sub">Settings needed to repeat this run. Every model answer is cached with its decoding '
                         "settings, so the outcome table, H1 and this card can be rebuilt without calling a model.</p>"
                         f'<div class="box"><dl>{items}</dl></div>'))

    # -- limitations, history, notes, glossary ---------------------------------------------------------
    caveats = "".join(f"<li>{e(x)}</li>" for x in (s.get("limitations") or []))
    caveats += "".join(f"<li>{e(n)}</li>" for n in card.notes)
    history = "".join(f"<li>{e(x)}</li>" for x in (s.get("run_history") or []))
    if caveats or history:
        sections.append(("limitations", "Limitations and notes",
                         (f'<ul class="plain">{caveats}</ul>' if caveats else "")
                         + (f'<h3>Run history</h3><ul class="plain">{history}</ul>' if history else "")))
    if s:
        sections.append(("glossary", "Glossary", '<dl class="gloss">' + "".join(
            f"<dt>{e(term)}</dt><dd>{e(text)}</dd>" for term, text in GLOSSARY) + "</dl>"))

    toc = "".join(f'<a href="#{a_}">{e(title.split(" (")[0])}</a>' for a_, title, _ in sections)
    body_sections = "".join(f'<section id="{a_}"><h2><span class=n>{i:02d}</span>{e(title)}</h2>{body_html}</section>'
                            for i, (a_, title, body_html) in enumerate(sections, start=1))
    dataset = kb.get("dataset") or t.get("index", "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(card.title)}</title><style>{_CSS}</style></head>
<body><main><header class="top"><p class="eyebrow">RAGspector · reliability audit</p><h1>{e(card.title)}</h1>
<p class="sub" style="margin:0">Target <b>{e(str(t.get("model_id", "?")))}</b> · {e(str(dataset))} · generated {e(card.generated_at)}</p>
{hero}<div class="chips">{chips}</div><div class="meta">{"".join(x for x in tiles if x)}</div>
<nav class="toc">{'<a href="#summary">Summary</a>' if summary_html else ""}{toc}</nav></header>
{summary_html}{body_sections}
<p class="scope">{e(card.scope)}</p></main></body></html>"""
