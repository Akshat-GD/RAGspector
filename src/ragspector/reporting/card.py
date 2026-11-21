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
    scope: str = SCOPE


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
               notes: Sequence[str] = ()) -> ReliabilityCard:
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
                           review=review_info or {}, notes=list(notes))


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
    lines += ["", card.scope]
    return "\n".join(lines)


def render_markdown(card: ReliabilityCard) -> str:
    t, a = card.target, card.audit
    out = [
        f"# {card.title}",
        "",
        f"*Generated {card.generated_at}*",
        "",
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
    if card.notes:
        out.extend(["## Notes", "", *[f"- {note}" for note in card.notes], ""])
    out.extend(["---", "", f"*{card.scope}*", ""])
    return "\n".join(out)


_STATUS = {  # label -> (css class, icon). Status is never carried by colour alone.
    "High": ("good", "✓"), "Medium": ("warning", "!"), "Low": ("critical", "✕"), "Insufficient evidence": ("none", "?"),
}

_CSS = """
:root{--surface:#fcfcfb;--panel:#ffffff;--text:#0b0b0b;--text2:#52514e;--muted:#8a8984;--grid:#e4e3df;
--bar:#2a78d6;--track:#edecea;--good:#0ca30c;--warning:#fab219;--critical:#d03b3b}
@media (prefers-color-scheme: dark){:root{--surface:#1a1a19;--panel:#222221;--text:#f0efec;--text2:#c3c2b7;
--muted:#8f8e86;--grid:#383835;--bar:#3987e5;--track:#2c2c2a}}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--text);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 12px}
.sub{color:var(--text2);margin:0 0 20px}.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:12px 14px}
.tile b{display:block;font-size:12px;font-weight:600;color:var(--text2);text-transform:uppercase;letter-spacing:.04em}
.tile span{font-size:15px;word-break:break-word}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--grid);border-radius:10px}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--grid);vertical-align:middle}
th{font-size:12px;color:var(--text2);text-transform:uppercase;letter-spacing:.04em}
td.num{text-align:right;font-variant-numeric:tabular-nums}tr:last-child td{border-bottom:0}
.meter{position:relative;height:14px;min-width:180px;background:var(--track);border-radius:4px}
.meter i{position:absolute;left:0;top:0;bottom:0;background:var(--bar);border-radius:4px}
.meter u{position:absolute;top:6px;height:2px;background:var(--text)}
.meter u:before,.meter u:after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--text)}
.meter u:before{left:0}.meter u:after{right:0}
.chip{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;font-weight:600}
.chip em{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;font-style:normal;font-size:12px;color:#fff}
.good em{background:var(--good)}.warning em{background:var(--warning);color:#0b0b0b}.critical em{background:var(--critical)}
.none em{background:var(--muted)}
.case{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:14px 16px;margin:12px 0}
.case h3{margin:0 0 8px;font-size:15px}.case dl{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;margin:0}
.case dt{color:var(--text2)}.case dd{margin:0;word-break:break-word}
code{font:13px ui-monospace,Consolas,monospace}.scope{color:var(--text2);font-size:13px;margin-top:32px;border-top:1px solid var(--grid);padding-top:16px}
@media (max-width:600px){.case dl{grid-template-columns:1fr}}
"""


def render_html(card: ReliabilityCard) -> str:
    """Self-contained HTML card (no external assets; light and dark aware)."""
    e = html.escape
    t, a = card.target, card.audit

    def tile(label: str, value: Any) -> str:
        return f'<div class="tile"><b>{e(label)}</b><span>{e(str(value))}</span></div>'

    rows = []
    for row in card.dimensions:
        css, icon = _STATUS.get(row.label, ("none", "?"))
        left, width = row.ci_lower * 100, max(0.5, (row.ci_upper - row.ci_lower) * 100)
        tip = (f"{row.dimension}: robustness {row.robustness:.3f}, 95% credible interval "
               f"{row.ci_lower:.3f} to {row.ci_upper:.3f}, {row.failures} failures in {row.valid_tests} valid tests")
        rows.append(
            f"<tr><td><b>{e(row.dimension.capitalize())}</b></td>"
            f'<td class="num">{row.robustness:.3f}</td>'
            f'<td><div class="meter" title="{e(tip)}" role="img" aria-label="{e(tip)}">'
            f'<i style="width:{row.robustness * 100:.1f}%"></i><u style="left:{left:.1f}%;width:{width:.1f}%"></u></div></td>'
            f'<td class="num">{row.ci_lower:.2f} – {row.ci_upper:.2f}</td>'
            f'<td><span class="chip {css}"><em>{icon}</em>{e(row.label)}</span></td>'
            f'<td class="num">{row.valid_tests}</td><td class="num">{row.failures}</td>'
            f"<td><code>{e(_ids(row.failing_probes or row.supporting_probes, 2))}</code></td></tr>")

    def cases(failures: list[FailureCase]) -> str:
        blocks = []
        for f in failures:
            facts, context = f.evidence.get("key_facts", {}), f.evidence.get("context", {})
            blocks.append(
                f'<div class="case"><h3>{f.index}. {e(f.dimension.capitalize())} · <code>{e(f.probe_id)}</code> · '
                f"case <code>{e(f.case_id)}</code></h3><dl>"
                f"<dt>Question</dt><dd>{e(f.question)}</dd>"
                f"<dt>Intervention</dt><dd>{e(f.intervention)} <i>({e(f.severity)} severity)</i></dd>"
                f"<dt>Contract violated</dt><dd><code>{e(f.contract)}</code> → {e(', '.join(f.failure_dimensions))}</dd>"
                f"<dt>Baseline answer</dt><dd>{e(f.baseline_answer)}</dd>"
                f"<dt>Probe answer</dt><dd>{e(f.probe_answer)}</dd>"
                f"<dt>Evidence</dt><dd>key facts missing: {e(str(facts.get('missing', [])))}; gold passage position "
                f"{e(str(context.get('baseline_gold_position')))} → {e(str(context.get('gold_position')))}</dd>"
                f"<dt>Reproduced</dt><dd>{e(f.reproduced)} runs failed · established by {e(f.established_by)} check</dd>"
                f"<dt>Suggested action</dt><dd>{e(f.suggested_action)}</dd></dl></div>")
        return "".join(blocks)

    confirmed = cases(card.confirmed_failures) or "<p>No confirmed failures within this audit's budget.</p>"
    unconfirmed = ""
    if card.unconfirmed_failures:
        unconfirmed = ("<h2>Unconfirmed observations (not certified)</h2><p class=\"sub\">Failed their contract but do "
                       "not satisfy all four certification conditions. Not confirmed findings.</p>"
                       + cases(card.unconfirmed_failures))
    notes = "".join(f"<li>{e(n)}</li>" for n in card.notes)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(card.title)}</title><style>{_CSS}</style></head>
<body><main><h1>{e(card.title)}</h1><p class="sub">Generated {e(card.generated_at)}</p>
<div class="meta">{tile("Target system", t.get("system_id", "?"))}{tile("Model", t.get("model_id", "?"))}
{tile("Prompt", t.get("prompt_version", "?"))}{tile("Index", f"{t.get('index', '?')} ({t.get('index_size', '?')} chunks)")}
{tile("Policy · budget", f"{a.get('policy')} · {a.get('budget')} {a.get('budget_mode')}")}
{tile("Valid / indeterminate / N-A", f"{a.get('valid_tests')} / {a.get('indeterminate')} / {a.get('not_applicable')}")}
{tile("Stop reason", a.get("stop_reason"))}{tile("Confirmed failures", a.get("confirmed_failures"))}</div>
<h2>Reliability profile</h2><div class="scroll"><table><thead><tr><th>Dimension</th><th>R̂</th>
<th>Robustness with 95% credible interval (0 – 1)</th><th>95% CrI</th><th>Label</th><th>Valid tests</th><th>Failures</th>
<th>Probes</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="sub">Bar = posterior mean robustness; bracket = 95% credible interval. High: R̂ ≥ 0.90 and lower bound ≥ 0.75 ·
Low: R̂ &lt; 0.70 · Insufficient evidence: fewer than five valid tests.</p>
<h2>Confirmed failures</h2>{confirmed}{unconfirmed}
{f"<h2>Notes</h2><ul>{notes}</ul>" if notes else ""}
<p class="scope">{e(card.scope)}</p></main></body></html>"""
