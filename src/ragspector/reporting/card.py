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
    h1 = (s.get("experiment") or {}).get("h1") or []
    if h1:
        supported = [str(d["budget"]) for d in h1 if d["decision"] == "supported"]
        other = [str(d["budget"]) for d in h1 if d["decision"] != "supported"]
        sentence = ("Adaptive test selection found failures faster than fixed, random and uniform selection "
                    f"at budget{'s' if len(supported) > 1 else ''} {', '.join(supported)} (H1 supported)" if supported
                    else "H1 was not supported at any budget")
        if other and supported:
            sentence += f"; at budget {', '.join(other)} it was not better than every baseline (inconclusive)"
        out.append(sentence + ".")
    confirmed = card.confirmed_failures
    if confirmed:
        by_reference = sum(f.established_by == "reference" for f in confirmed)
        out.append(f"The {card.audit.get('policy')} audit of {card.audit.get('valid_tests')} tests confirmed "
                   f"{len(confirmed)} distinct failures; {by_reference} of them were established by a reference "
                   f"check (not by a judge model) and every one was reproduced in repeated runs.")
    return out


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
        established_by=str(certification.get("established_by", observation.evaluator_method)),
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
    experiment = study.get("experiment") or {}
    if experiment.get("h1"):
        out.extend(["## Policy comparison (H1)", "",
                    f"Each policy replayed the outcome table at budgets of {', '.join(str(b) for b in experiment.get('budgets') or [])} valid tests, "
                    f"{experiment.get('seeds')} seeds each. Cells: mean AUC difference (adaptive − baseline) "
                    "[95% bootstrap CI] · wins/ties/losses over seeds.", "",
                    "| Budget | H1 | vs fixed | vs random | vs uniform |", "|---:|---|---|---|---|"])
        for d in experiment["h1"]:
            cells = {c["baseline"]: _h1_cell(c) for c in d["comparisons"]}
            out.append(f"| {d['budget']} | **{d['decision']}** | {cells.get('fixed', '–')} | {cells.get('random', '–')} | "
                       f"{cells.get('uniform', '–')} |")
        auc = experiment.get("auc_by_policy") or {}
        if auc:
            budgets = experiment.get("budgets") or []
            out.extend(["", "Mean fault-discovery AUC per policy:", "",
                        "| Policy | " + " | ".join(f"budget {b}" for b in budgets) + " |",
                        "|---|" + "---:|" * len(budgets)])
            for policy, values in auc.items():
                out.append(f"| {policy} | " + " | ".join(_fmt(values.get(b) if b in values else values.get(str(b)), 2)
                                                         for b in budgets) + " |")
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

_CSS = """
:root{--surface:#f7f7f5;--panel:#ffffff;--text:#151514;--text2:#55544f;--muted:#8a8984;--grid:#e3e2dd;
--accent:#2a62c9;--accent-soft:#e8effb;--bar:#2a78d6;--track:#ecebe7;--good:#118a3a;--warning:#c98a00;--critical:#c93434;
--fail:#d9534f;--pass:#3f9b5f}
@media (prefers-color-scheme: dark){:root{--surface:#141413;--panel:#1e1e1d;--text:#efeeea;--text2:#c2c1b8;
--muted:#8f8e86;--grid:#34342f;--accent:#7aa7f0;--accent-soft:#1f2a3d;--bar:#4a90e8;--track:#2b2b28;
--good:#3fbf6a;--warning:#e5a823;--critical:#ef6a6a;--fail:#e06a66;--pass:#4fb878}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--surface);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 16px 64px}
header.top{border-bottom:1px solid var(--grid);padding-bottom:16px;margin-bottom:8px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:19px;margin:40px 0 12px;scroll-margin-top:12px}
h3{font-size:15px;margin:18px 0 8px}
.sub{color:var(--text2);margin:0 0 16px}.small{font-size:13px;color:var(--text2)}
nav.toc{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0 6px}
nav.toc a{font-size:13px;text-decoration:none;color:var(--accent);background:var(--accent-soft);padding:4px 10px;border-radius:999px}
.summary{background:var(--accent-soft);border:1px solid var(--grid);border-left:4px solid var(--accent);border-radius:10px;
padding:14px 18px;margin:18px 0}.summary h2{margin:0 0 8px}.summary ul{margin:0;padding-left:20px}.summary li{margin:4px 0}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:12px}
.tile{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:12px 14px}
.tile b{display:block;font-size:11.5px;font-weight:600;color:var(--text2);text-transform:uppercase;letter-spacing:.05em}
.tile span{font-size:16px;word-break:break-word}.tile span.big{font-size:24px;font-weight:650}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.box{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:12px 16px}
.box h3{margin:0 0 8px}.box dl{display:grid;grid-template-columns:130px 1fr;gap:4px 12px;margin:0}
.box dt{color:var(--text2)}.box dd{margin:0;word-break:break-word}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--grid);border-radius:10px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--grid);vertical-align:middle}
th{font-size:11.5px;color:var(--text2);text-transform:uppercase;letter-spacing:.05em}th.num{text-align:right}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tr:last-child td{border-bottom:0}
tr.total td{font-weight:650;border-top:2px solid var(--grid)}
.meter{position:relative;height:14px;min-width:160px;background:var(--track);border-radius:4px}
.meter i{position:absolute;left:0;top:0;bottom:0;background:var(--bar);border-radius:4px}
.meter u{position:absolute;top:6px;height:2px;background:var(--text)}
.meter u:before,.meter u:after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--text)}
.meter u:before{left:0}.meter u:after{right:0}
.split{display:flex;height:14px;min-width:160px;border-radius:4px;overflow:hidden;background:var(--track)}
.split .p{background:var(--pass)}.split .f{background:var(--fail)}
.chip{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;font-weight:600}
.chip em{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;font-style:normal;font-size:12px;color:#fff}
.good em{background:var(--good)}.warning em{background:var(--warning);color:#111}.critical em{background:var(--critical)}
.none em{background:var(--muted)}
details.case{background:var(--panel);border:1px solid var(--grid);border-radius:10px;margin:10px 0}
details.case summary{cursor:pointer;padding:12px 16px;list-style:none;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
details.case summary::-webkit-details-marker{display:none}
details.case summary:before{content:"▸";color:var(--muted)}details.case[open] summary:before{content:"▾"}
details.case summary b{white-space:nowrap}details.case summary span{color:var(--text2)}
details.case dl{display:grid;grid-template-columns:150px 1fr;gap:6px 12px;margin:0;padding:0 16px 14px}
details.case dt{color:var(--text2)}details.case dd{margin:0;word-break:break-word}
.answer{background:var(--surface);border:1px solid var(--grid);border-radius:6px;padding:6px 9px;display:block}
figure{margin:12px 0;background:#fff;border:1px solid var(--grid);border-radius:10px;padding:10px}
figure img{width:100%;height:auto;display:block}figcaption{font-size:13px;color:#55544f;margin-top:6px}
ul.plain{padding-left:20px}ul.plain li{margin:5px 0}
dl.gloss{display:grid;grid-template-columns:190px 1fr;gap:6px 14px}dl.gloss dt{font-weight:600}dl.gloss dd{margin:0}
code{font:12.5px ui-monospace,Consolas,monospace}
.scope{color:var(--text2);font-size:13px;margin-top:36px;border-top:1px solid var(--grid);padding-top:16px}
@media (max-width:640px){details.case dl,.box dl,dl.gloss{grid-template-columns:1fr}}
@media print{nav.toc{display:none}body{background:#fff}details.case{break-inside:avoid}details.case dl{display:grid}
h2{break-after:avoid}}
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


def render_html(card: ReliabilityCard) -> str:
    """Self-contained HTML card (no external assets, no scripts; light and dark aware; printable)."""
    e = html.escape
    t, a, s = card.target, card.audit, card.study

    def tile(label: str, value: Any, big: bool = False) -> str:
        return f'<div class="tile"><b>{e(label)}</b><span{" class=big" if big else ""}>{e(str(value))}</span></div>'

    def chip(label: str) -> str:
        css, icon = _STATUS.get(label, ("none", "?"))
        return f'<span class="chip {css}"><em>{icon}</em>{e(label)}</span>'

    sections: list[tuple[str, str, str]] = []  # (anchor, title, html)

    # -- summary + key numbers ------------------------------------------------------------
    summary = headline(card)
    table = s.get("outcome_table") or {}
    outcomes = table.get("outcomes") or {}
    kb = s.get("knowledge_base") or {}
    h1 = (s.get("experiment") or {}).get("h1") or []
    tiles = [tile("Target model", t.get("model_id", "?")),
             tile("Knowledge base", f"{_fmt(kb.get('articles'))} articles · {_fmt(t.get('index_size'))} chunks"
                  if kb else f"{t.get('index', '?')} ({t.get('index_size', '?')} chunks)")]
    if outcomes:
        total = sum(outcomes.values())
        tiles.append(tile("Tests run (all probes × repeats)",
                          f"{total} × {(s.get('evaluation') or {}).get('repeats', '?')}"))
        tiles.append(tile("Tests failed", f"{outcomes.get('fail', 0)} ({100 * outcomes.get('fail', 0) / max(total, 1):.0f}%)"))
    tiles.append(tile(f"Audit ({a.get('policy')}, budget {a.get('budget')})", f"{a.get('confirmed_failures')} confirmed failures"))
    if h1:
        tiles.append(tile("H1 (adaptive selection)",
                          f"supported at {sum(d['decision'] == 'supported' for d in h1)} of {len(h1)} budgets"))
    summary_html = ""
    if summary:
        summary_html = ('<section class="summary" id="summary"><h2>Summary</h2><ul>'
                        + "".join(f"<li>{e(x)}</li>" for x in summary) + "</ul></section>")

    # -- how the audit was done -------------------------------------------------------------
    method = _method_rows(card) if s else []
    if method:
        boxes = "".join(f'<div class="box"><h3>{e(title)}</h3><dl>'
                        + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows) + "</dl></div>"
                        for title, rows in method)
        sections.append(("method", "How the audit was done", f'<div class="grid2">{boxes}</div>'))

    # -- full outcome table -------------------------------------------------------------------
    outcome_rows = _outcome_rows(card)
    if outcome_rows:
        body = []
        for name, n, passed, failed in outcome_rows:
            pw = 100 * passed / max(n, 1)
            body.append(f"<tr><td>{e(name)}</td><td class=num>{n}</td><td class=num>{passed}</td><td class=num>{failed}</td>"
                        f"<td class=num>{100 * failed / max(n, 1):.0f}%</td><td><div class=split role=img "
                        f'aria-label="{passed} passed, {failed} failed"><span class=p style="width:{pw:.1f}%"></span>'
                        f'<span class=f style="width:{100 - pw:.1f}%"></span></div></td></tr>')
        total, failed_total = sum(r[1] for r in outcome_rows), sum(r[3] for r in outcome_rows)
        body.append(f"<tr class=total><td>All probe families</td><td class=num>{total}</td><td class=num>{total - failed_total}</td>"
                    f"<td class=num>{failed_total}</td><td class=num>{100 * failed_total / max(total, 1):.0f}%</td><td></td></tr>")
        sections.append(("all-tests", "All tests (full outcome table)",
                         f'<p class="sub">Every applicable probe was executed {(s.get("evaluation") or {}).get("repeats", "?")} '
                         f"times and certified only when the failure reproduced. Pending probes: {table.get('pending')}; "
                         f"records with service errors: {table.get('records_with_service_errors')}. Green = passed, red = failed.</p>"
                         '<div class="scroll"><table><thead><tr><th>Probe family</th><th class=num>Tests</th><th class=num>Passed</th><th class=num>Failed</th>'
                         f'<th class=num>Failure rate</th><th>Pass / fail</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>'))

    # -- reliability profile of the audit ------------------------------------------------------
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
    sections.append(("profile", f"Reliability profile ({a.get('policy')} audit, budget {a.get('budget')})",
                     f'<p class="sub">The auditor chose {a.get("valid_tests")} tests with the {e(str(a.get("policy")))} '
                     f"policy (stop: {e(str(a.get('stop_reason')))}; indeterminate {a.get('indeterminate')}; not applicable "
                     f"{a.get('not_applicable')}). R̂ is the posterior mean pass probability per dimension.</p>"
                     '<div class="scroll"><table><thead><tr><th>Dimension</th><th class=num>R̂</th>'
                     "<th>Robustness with 95% credible interval (0 – 1)</th><th class=num>95% CrI</th><th>Label</th><th class=num>Valid tests</th>"
                     f'<th class=num>Failures</th><th>Probes</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
                     '<p class="small">Bar = posterior mean robustness; bracket = 95% credible interval. High: R̂ ≥ 0.90 and '
                     "lower bound ≥ 0.75 · Low: R̂ &lt; 0.70 · Medium otherwise · Insufficient evidence: fewer than five "
                     "valid tests. Faithfulness pools the grounding outcome of every valid non-conflict probe.</p>"))

    # -- policy comparison (H1) --------------------------------------------------------------------
    experiment = s.get("experiment") or {}
    figures = s.get("figures") or {}
    if h1:
        body = []
        for d in h1:
            cells = {c["baseline"]: c for c in d["comparisons"]}
            tds = "".join(f"<td class=num>{e(_h1_cell(cells[b]))}</td>" if b in cells else "<td>–</td>"
                          for b in ("fixed", "random", "uniform"))
            body.append(f"<tr><td class=num>{d['budget']}</td><td>{chip(d['decision'])}</td>{tds}</tr>")
        auc = experiment.get("auc_by_policy") or {}
        budgets = experiment.get("budgets") or []
        auc_html = ""
        if auc:
            auc_rows = "".join(f"<tr><td>{e(p)}</td>" + "".join(
                f"<td class=num>{_fmt(v.get(b) if b in v else v.get(str(b)))}</td>" for b in budgets) + "</tr>"
                for p, v in auc.items())
            auc_html = ('<h3>Mean fault-discovery AUC per policy</h3><div class="scroll"><table><thead><tr><th>Policy</th>'
                        + "".join(f"<th class=num>Budget {b}</th>" for b in budgets) + f"</tr></thead><tbody>{auc_rows}</tbody></table></div>")
        figs = "".join(_figure_tag(title, path) for title, path in figures.items() if "profile" not in title.lower())
        sections.append(("h1", "Policy comparison (hypothesis H1)",
                         f'<p class="sub">Each policy replayed the recorded outcome table of {experiment.get("pool_size")} probes '
                         f"({experiment.get('failure_signatures_in_pool')} distinct failure signatures) with "
                         f"{experiment.get('seeds')} seeds per budget. Cells: mean AUC difference adaptive − baseline "
                         "[95% bootstrap interval] · wins/ties/losses over seeds. H1 is supported at a budget when every "
                         "interval lies above zero.</p>"
                         '<div class="scroll"><table><thead><tr><th class=num>Budget</th><th>H1</th><th class=num>vs fixed</th><th class=num>vs random</th>'
                         f'<th class=num>vs uniform</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>{auc_html}{figs}'))

    # -- failures -----------------------------------------------------------------------------------
    def cases(failures: list[FailureCase]) -> str:
        blocks = []
        for f in failures:
            facts, context = f.evidence.get("key_facts", {}), f.evidence.get("context", {})
            blocks.append(
                f'<details class="case"{" open" if f.index <= 2 else ""}><summary><b>{f.index}. {e(f.dimension.capitalize())}</b>'
                f"<span>{e(truncate(f.question, 110))}</span><span>→ {e(', '.join(f.failure_dimensions))} · "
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
    sections.append(("failures", f"Confirmed failures ({len(card.confirmed_failures)})",
                     '<p class="sub">Each failure is a distinct signature found by the audit, with the evidence that '
                     "certifies it. Click a row to open or close it.</p>" + confirmed + unconfirmed))

    # -- judge accuracy -----------------------------------------------------------------------------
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

    # -- limitations, history, notes, glossary ------------------------------------------------------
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
    profile_fig = next((p for title, p in figures.items() if "profile" in title.lower()), None)
    if profile_fig:
        for i, (anchor, title, body_html) in enumerate(sections):
            if anchor == "profile":
                sections[i] = (anchor, title, body_html + _figure_tag("Reliability profile of the audit", profile_fig))

    toc = "".join(f'<a href="#{a_}">{e(title.split(" (")[0])}</a>' for a_, title, _ in sections)
    body_sections = "".join(f'<section id="{a_}"><h2>{e(title)}</h2>{body_html}</section>' for a_, title, body_html in sections)
    dataset = kb.get("dataset") or t.get("index", "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(card.title)}</title><style>{_CSS}</style></head>
<body><main><header class="top"><h1>{e(card.title)}</h1>
<p class="sub">Target <b>{e(str(t.get("model_id", "?")))}</b> · {e(str(dataset))} · generated {e(card.generated_at)}</p>
<div class="meta">{"".join(tiles)}</div><nav class="toc">{'<a href="#summary">Summary</a>' if summary_html else ""}{toc}</nav></header>
{summary_html}{body_sections}
<p class="scope">{e(card.scope)}</p></main></body></html>"""
