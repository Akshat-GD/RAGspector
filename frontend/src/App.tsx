import { useCallback, useEffect, useState } from "react";
import { api, POLICIES, type AuditRecord, type Card, type Comparison, type DimensionRow, type FailureCase,
         type Overview, type RunInfo, type TraceStep } from "./api";
import { DiscoveryChart, LabelChip, Meter } from "./charts";

type Tab = "report" | "card" | "trace" | "compare" | "pool" | "audit";
const TABS: [Tab, string][] = [["report", "Full report"], ["card", "Reliability Card"], ["trace", "Selection trace"],
                               ["compare", "Policy comparison"], ["pool", "Pool & baseline"], ["audit", "Run an audit"]];
const fmt = (v: unknown, digits = 3) =>
  typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(digits)) : v == null ? "–" : String(v);
const family = (name: string) => name.replace("_robustness", "").replace("context_", "");

/** Load a resource whenever its dependencies change; errors become a message, not a crash. */
function useLoad<T>(loader: () => Promise<T>, deps: unknown[]): [T | null, string | null] {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setData(null);
    setError(null);
    loader().then((d) => live && setData(d)).catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return [data, error];
}

function State({ error, what }: { error: string | null; what: string }) {
  return error ? <p className="empty">{what} is not available for this run yet: {error}</p> : <p className="empty">Loading…</p>;
}

function Tiles({ items }: { items: [string, unknown][] }) {
  return <div className="tiles">{items.map(([k, v]) => <div className="tile" key={k}><b>{k}</b><span>{fmt(v)}</span></div>)}</div>;
}

function ProfileTable({ rows }: { rows: DimensionRow[] }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr><th>Dimension</th><th className="num">R̂</th><th>Robustness with 95% credible interval (0–1)</th>
          <th className="num">95% CrI</th><th>Label</th><th className="num">Valid tests</th><th className="num">Failures</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.dimension}>
              <td><b>{r.dimension[0].toUpperCase() + r.dimension.slice(1)}</b></td>
              <td className="num">{r.robustness.toFixed(3)}</td>
              <td><Meter mean={r.robustness} low={r.ci_lower} high={r.ci_upper}
                         title={`${r.dimension}: robustness ${r.robustness.toFixed(3)}, 95% credible interval ${r.ci_lower.toFixed(3)} to ${r.ci_upper.toFixed(3)}, ${r.failures} failures in ${r.valid_tests} valid tests`} /></td>
              <td className="num">{r.ci_lower.toFixed(2)} – {r.ci_upper.toFixed(2)}</td>
              <td><LabelChip label={r.label} /></td>
              <td className="num">{r.valid_tests}</td>
              <td className="num">{r.failures}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Failures({ items }: { items: FailureCase[] }) {
  return (
    <>
      {items.map((f) => (
        <div className="case" key={f.probe_id}>
          <h3>{f.index}. {f.dimension} · <code>{f.probe_id}</code> · case <code>{f.case_id}</code></h3>
          <dl>
            <dt>Question</dt><dd>{f.question}</dd>
            <dt>Intervention</dt><dd>{f.intervention} <i>({f.severity} severity)</i></dd>
            <dt>Contract violated</dt><dd><code>{f.contract}</code> → {f.failure_dimensions.join(", ")}</dd>
            <dt>Baseline answer</dt><dd>{f.baseline_answer}</dd>
            <dt>Probe answer</dt><dd>{f.probe_answer}</dd>
            <dt>Reproduced</dt><dd>{f.reproduced} runs failed · established by {f.established_by} check</dd>
            <dt>Suggested action</dt><dd>{f.suggested_action}</dd>
          </dl>
        </div>
      ))}
    </>
  );
}

/** The complete, self-contained Reliability Card (summary, method, all tests, H1, failures,
 *  judge accuracy, limitations) exactly as the pipeline rendered it. */
function ReportView({ run }: { run: string }) {
  const src = `/api/runs/${encodeURIComponent(run)}/card.html`;
  return (
    <>
      <p className="sub">The full Reliability Card of this run, as written by the pipeline. <a href={src} target="_blank" rel="noreferrer">Open in a new tab</a> (printable, shareable single file) · <a href={`/api/runs/${encodeURIComponent(run)}/card.md`} target="_blank" rel="noreferrer">Markdown</a></p>
      <iframe title={`Reliability Card of ${run}`} src={src} sandbox="allow-same-origin allow-popups"
              style={{ width: "100%", height: "78vh", border: "1px solid var(--grid)", borderRadius: 10, background: "var(--panel)" }} />
    </>
  );
}

function CardView({ run }: { run: string }) {
  const [card, error] = useLoad<Card>(() => api.card(run), [run]);
  if (!card) return <State error={error} what="The Reliability Card" />;
  const a = card.audit, t = card.target;
  return (
    <>
      <Tiles items={[["Target", t.system_id], ["Model", t.model_id], ["Prompt", t.prompt_version], ["Index", t.index],
                     ["Policy · budget", `${a.policy} · ${a.budget}`], ["Valid tests", a.valid_tests],
                     ["Indeterminate / N-A", `${a.indeterminate} / ${a.not_applicable}`], ["Stop reason", a.stop_reason]]} />
      <h2>Reliability profile</h2>
      <ProfileTable rows={card.dimensions} />
      <p className="sub">Bar = posterior mean robustness; bracket = 95% credible interval. High: R̂ ≥ 0.90 and lower bound ≥ 0.75 ·
        Low: R̂ &lt; 0.70 · Insufficient evidence: fewer than five valid tests.</p>
      <h2>Confirmed failures ({card.confirmed_failures.length})</h2>
      {card.confirmed_failures.length ? <Failures items={card.confirmed_failures} /> : <p className="empty">No confirmed failures within this audit's budget.</p>}
      {card.unconfirmed_failures.length > 0 && (<>
        <h2>Unconfirmed observations ({card.unconfirmed_failures.length})</h2>
        <p className="sub">Failed their contract but do not satisfy all four certification conditions. Not confirmed findings.</p>
        <Failures items={card.unconfirmed_failures} />
      </>)}
      {card.notes.length > 0 && (<><h2>Notes</h2><ul className="notes">{card.notes.map((n) => <li key={n}>{n}</li>)}</ul></>)}
      <p className="sub"><a href={`/api/runs/${run}/card.html`} target="_blank" rel="noreferrer">Open printable card</a> · <a href={`/api/runs/${run}/card.md`} target="_blank" rel="noreferrer">Markdown</a></p>
      <p className="scope">{card.scope}</p>
    </>
  );
}

function TraceTable({ steps }: { steps: TraceStep[] }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr><th className="num">#</th><th>Probe</th><th>Family · subtype</th><th>Phase</th><th className="num">p̂ fail</th>
          <th className="num">I</th><th className="num">C</th><th className="num">N</th><th className="num">Cost</th>
          <th className="num">U</th><th>Outcome</th><th className="num">F_t</th></tr></thead>
        <tbody>
          {steps.map((s) => (
            <tr key={s.step}>
              <td className="num">{s.step}</td><td><code>{s.probe_id}</code></td>
              <td>{family(s.family)} · {s.subtype} <i>({s.severity})</i></td><td>{s.phase}</td>
              <td className="num">{s.predicted_failure.toFixed(2)}</td><td className="num">{s.info_gain.toFixed(3)}</td>
              <td className="num">{s.coverage.toFixed(2)}</td><td className="num">{s.novelty.toFixed(2)}</td>
              <td className="num">{s.estimated_cost.toFixed(2)}</td><td className="num">{s.utility.toFixed(3)}</td>
              <td>{s.failed ? <span className="chip critical"><em>✕</em>fail{s.certified ? "" : " (unconfirmed)"}</span>
                            : s.outcome === "pass" ? <span className="chip good"><em>✓</em>pass</span> : s.outcome}</td>
              <td className="num">{s.cumulative_signatures}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TraceView({ run }: { run: string }) {
  const [steps, error] = useLoad<TraceStep[]>(() => api.trace(run), [run]);
  if (!steps) return <State error={error} what="The selection trace" />;
  return (<>
    <p className="sub">Every selection with the failure probability predicted <b>before</b> execution (p̂), the utility terms
      (information gain I, coverage C, novelty N), the estimated cost and the utility U. F_t = distinct certified failure signatures so far.</p>
    <TraceTable steps={steps} />
  </>);
}

function CompareView({ run }: { run: string }) {
  const [data, error] = useLoad<Comparison>(() => api.comparison(run), [run]);
  const [budgetKey, setBudgetKey] = useState<string | null>(null);
  if (!data) return <State error={error} what="The policy comparison" />;
  const keys = Object.keys(data.curves).sort((a, b) => Number(a) - Number(b));
  const key = budgetKey && keys.includes(budgetKey) ? budgetKey : keys[keys.length - 1];
  const budget = Number(key);
  const rows = data.summary.filter((r) => Number(r.budget) === budget && (POLICIES as readonly string[]).includes(String(r.policy)));
  const decision = data.h1.find((d) => Number(d.budget) === budget);
  return (<>
    <Tiles items={[["Eligible pool", data.pool_size], ["Failure signatures in pool", data.f_pool], ["Seeds", data.seeds],
                   ["H1 at this budget", decision?.decision ?? "–"]]} />
    <h2>Fault discovery
      <select style={{ marginLeft: 12 }} value={key} onChange={(e) => setBudgetKey(e.target.value)} aria-label="Budget">
        {keys.map((k) => <option key={k} value={k}>budget {Number(k)} valid tests</option>)}
      </select></h2>
    <DiscoveryChart curves={data.curves[key]} budget={budget} />
    <h2>Metrics at budget {budget} (mean over seeds)</h2>
    <div className="scroll"><table>
      <thead><tr><th>Policy</th><th className="num">Signatures F(B)</th><th className="num">FDE</th><th className="num">AUC</th>
        <th className="num">AUC norm</th><th className="num">Family coverage</th><th className="num">Redundancy</th>
        <th className="num">Cost / failure</th><th className="num">Brier</th></tr></thead>
      <tbody>{rows.map((r) => (
        <tr key={String(r.policy)}><td><b>{String(r.policy)}</b></td>
          {["distinct_signatures_mean", "fde_mean", "auc_mean", "auc_norm_mean", "family_coverage_mean", "redundancy_rate_mean",
            "cost_per_failure_mean", "brier_mean"].map((m) => <td className="num" key={m}>{fmt(r[m])}</td>)}</tr>
      ))}</tbody>
    </table></div>
    {decision && (<>
      <h2>Hypothesis H1: AUC(adaptive) − AUC(baseline), 95% bootstrap interval</h2>
      <div className="scroll"><table>
        <thead><tr><th>Baseline</th><th className="num">Mean difference</th><th className="num">95% interval</th>
          <th className="num">Wins / ties / losses</th></tr></thead>
        <tbody>{decision.comparisons.map((c) => (
          <tr key={c.baseline}><td><b>{c.baseline}</b></td><td className="num">{c.mean_difference.toFixed(3)}</td>
            <td className="num">{c.ci_low.toFixed(3)} – {c.ci_high.toFixed(3)}</td>
            <td className="num">{c.wins} / {c.ties} / {c.losses}</td></tr>
        ))}</tbody>
      </table></div>
      <p className="sub">H1 is <b>{decision.decision}</b> at this budget. It counts as supported only when the interval lies above zero
        for all three baselines; otherwise the result is reported as inconclusive or negative.</p>
    </>)}
  </>);
}

function PoolView({ run }: { run: string }) {
  const [o, error] = useLoad<Overview>(() => api.overview(run), [run]);
  if (!o) return <State error={error} what="The overview" />;
  const pool = (o.pool ?? {}) as Record<string, any>;
  const outcomes = (o.outcomes ?? {}) as Record<string, any>;
  const b = (o.baseline ?? {}) as Record<string, any>;
  const kb = (o.kb ?? {}) as Record<string, any>;
  return (<>
    <h2>Knowledge base</h2>
    <Tiles items={[["Articles", kb.articles], ["Chunks", kb.chunks], ["Embedder", kb.embedder], ["Vector store", kb.vector_store]]} />
    <h2>Baseline (unperturbed system)</h2>
    <Tiles items={[["Cases", b.cases], [`Recall@${b.top_k ?? "k"}`, b.recall_at_k], ["MRR", b.mrr], ["Hit@1", b.hit_at_1],
                   ["Correct", b.correct], ["Applicable", b.applicable], ["Mean latency (s)", b.mean_latency_s]]} />
    <h2>Probe pool <span className="sub">version <code>{pool.pool_version ?? "–"}</code> · review mode {pool.review_mode ?? "–"}</span></h2>
    <div className="scroll"><table>
      <thead><tr><th>Family</th><th className="num">Generated</th><th className="num">Valid</th><th className="num">Needs review</th>
        <th className="num">Eligible</th><th className="num">Pass</th><th className="num">Fail</th></tr></thead>
      <tbody>{Object.entries((pool.by_family ?? {}) as Record<string, Record<string, number>>).map(([name, c]) => (
        <tr key={name}><td><b>{family(name)}</b></td><td className="num">{c.generated}</td><td className="num">{c.valid}</td>
          <td className="num">{c.review_required}</td><td className="num">{c.eligible}</td>
          <td className="num">{outcomes.by_family?.[name]?.pass ?? 0}</td><td className="num">{outcomes.by_family?.[name]?.fail ?? 0}</td></tr>
      ))}</tbody>
    </table></div>
    <p className="sub">{outcomes.failure_signatures_certified ?? 0} certified failure signatures in the outcome table ·
      {" "}{outcomes.improvements ?? 0} improvements.</p>
  </>);
}

function AuditRunner({ run }: { run: string }) {
  const [policy, setPolicy] = useState("adaptive");
  const [budget, setBudget] = useState(30);
  const [seed, setSeed] = useState(0);
  const [record, setRecord] = useState<AuditRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const start = async () => {
    setBusy(true); setError(null); setRecord(null);
    try {
      const { id } = await api.startAudit(run, policy, budget, seed);
      // Poll until the background audit finishes; the trace fills in live.
      for (;;) {
        const current = await api.audit(id);
        setRecord(current);
        if (["finished", "failed", "cancelled"].includes(current.status)) break;
        await new Promise((r) => setTimeout(r, 300));
      }
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  };
  const rows: DimensionRow[] = record?.summary
    ? Object.entries(record.summary.profile).map(([dimension, r]) => ({ dimension, ...r })) : [];

  return (<>
    <p className="sub">Runs a new audit by replaying this run's stored outcome table: no model is called, so it is free and
      reproducible for a given seed.</p>
    <div className="controls">
      <label>Policy<select value={policy} onChange={(e) => setPolicy(e.target.value)}>
        {[...POLICIES, "adaptive-no-info", "adaptive-no-risk", "adaptive-no-coverage", "adaptive-no-novelty", "adaptive-cost-blind", "adaptive-jeffreys"]
          .map((p) => <option key={p}>{p}</option>)}</select></label>
      <label>Budget (valid tests)<input type="number" min={1} max={500} value={budget} onChange={(e) => setBudget(Number(e.target.value))} /></label>
      <label>Seed<input type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
      <button className="primary" onClick={start} disabled={busy} style={{ alignSelf: "end" }}>{busy ? "Running…" : "Run audit"}</button>
    </div>
    {error && <p className="error">{error}</p>}
    {record && (<>
      <h2>Audit #{record.id}: {record.status}{record.stop_reason ? ` (${record.stop_reason})` : ""}</h2>
      {record.error && <p className="error">{record.error}</p>}
      {record.summary && (<>
        <Tiles items={[["Valid tests", record.summary.valid_tests], ["Failed contracts", record.summary.confirmed_failures],
                       ["Distinct certified signatures", record.summary.distinct_signatures]]} />
        <h2>Reliability profile</h2><ProfileTable rows={rows} />
      </>)}
      <h2>Selection trace</h2><TraceTable steps={record.steps} />
    </>)}
  </>);
}

export default function App() {
  const [runs, setRuns] = useState<RunInfo[] | null>(null);
  const [run, setRun] = useState<string | null>(null);
  // The tab lives in the URL hash, so a view can be linked to directly (e.g. /#compare).
  const initial = window.location.hash.slice(1) as Tab;
  const [tab, setTabState] = useState<Tab>(TABS.some(([id]) => id === initial) ? initial : "report");
  const setTab = (next: Tab) => { setTabState(next); window.history.replaceState(null, "", `#${next}`); };
  const [error, setError] = useState<string | null>(null);
  const [building, setBuilding] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const list = await api.runs();
      setRuns(list);
      setRun((current) => (current && list.some((r) => r.name === current) ? current : list[0]?.name ?? null));
      setError(null);
    } catch (e) { setError(`Cannot reach the API: ${(e as Error).message}`); }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  const buildDemo = async () => {
    setBuilding(true);
    try { await api.buildDemo("mock"); await refresh(); setRun("mock"); }
    catch (e) { setError((e as Error).message); }
    setBuilding(false);
  };
  const info = runs?.find((r) => r.name === run);

  return (
    <main>
      <header className="top">
        <div>
          <h1>RAGspector</h1>
          <p className="sub" style={{ margin: 0 }}>Autonomous, budget-aware reliability auditor for RAG systems</p>
        </div>
        <div className="controls">
          {runs && runs.length > 0 && (
            <label>Run<select value={run ?? ""} onChange={(e) => setRun(e.target.value)}>
              {runs.map((r) => <option key={r.name} value={r.name}>{r.name}{r.source ? ` (${r.source})` : ""}</option>)}</select></label>
          )}
          <button onClick={buildDemo} disabled={building} style={{ alignSelf: "end" }}>{building ? "Building demo…" : "Build mock demo run"}</button>
        </div>
      </header>
      {error && <p className="error">{error}</p>}
      {runs && runs.length === 0 && <p className="empty">No runs found yet. Build the deterministic mock demo, or run the notebooks to create one.</p>}
      {run && (<>
        {info?.source === "synthetic" && <p className="sub">This run uses the synthetic demo corpus and a mock generator: it demonstrates the auditor, not a real RAG system.</p>}
        <nav className="tabs" role="tablist">
          {TABS.map(([id, label]) => <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}>{label}</button>)}
        </nav>
        <section style={{ paddingTop: 16 }}>
          {tab === "report" && <ReportView run={run} />}
          {tab === "card" && <CardView run={run} />}
          {tab === "trace" && <TraceView run={run} />}
          {tab === "compare" && <CompareView run={run} />}
          {tab === "pool" && <PoolView run={run} />}
          {tab === "audit" && <AuditRunner run={run} />}
        </section>
      </>)}
    </main>
  );
}
