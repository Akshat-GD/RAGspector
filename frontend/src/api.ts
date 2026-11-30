// Typed client for the RAGspector FastAPI backend (see src/ragspector/api/app.py).

export interface DimensionRow {
  dimension: string;
  robustness: number;
  ci_lower: number;
  ci_upper: number;
  label: string;
  valid_tests: number;
  failures: number;
  supporting_probes: string[];
  failing_probes: string[];
}

export interface FailureCase {
  index: number;
  dimension: string;
  case_id: string;
  probe_id: string;
  subtype: string;
  severity: string;
  contract: string;
  question: string;
  intervention: string;
  baseline_answer: string;
  probe_answer: string;
  failure_dimensions: string[];
  reproduced: string;
  established_by: string;
  suggested_action: string;
}

export interface Card {
  title: string;
  generated_at: string;
  target: Record<string, unknown>;
  audit: Record<string, unknown>;
  dimensions: DimensionRow[];
  confirmed_failures: FailureCase[];
  unconfirmed_failures: FailureCase[];
  notes: string[];
  scope: string;
}

export interface TraceStep {
  step: number;
  probe_id: string;
  base_case_id: string;
  family: string;
  subtype: string;
  severity: string;
  phase: string;
  info_gain: number;
  risk: number;
  coverage: number;
  novelty: number;
  redundancy: number;
  estimated_cost: number;
  utility: number;
  predicted_failure: number;
  remaining_budget: number;
  outcome: string;
  failed: boolean;
  certified: boolean;
  cumulative_signatures: number;
}

export interface Curve {
  mean: number[];
  low: number[];
  high: number[];
}

export interface H1Comparison {
  baseline: string;
  mean_difference: number;
  ci_low: number;
  ci_high: number;
  wins: number;
  ties: number;
  losses: number;
}

export interface H1Decision {
  budget: number;
  decision: string;
  comparisons: H1Comparison[];
}

export interface Comparison {
  pool_size: number;
  f_pool: number;
  budgets: number[];
  seeds: number;
  summary: Record<string, number | string | null>[];
  curves: Record<string, Record<string, Curve>>;
  h1: H1Decision[];
}

export interface RunInfo {
  name: string;
  artefacts: Record<string, boolean>;
  target: Record<string, unknown>;
  written_at: string | null;
  source: string | null;
}

export interface Overview {
  kb: Record<string, unknown> | null;
  baseline: Record<string, unknown> | null;
  pool: Record<string, unknown> | null;
  outcomes: Record<string, unknown> | null;
}

export interface AuditRecord {
  id: number;
  run: string;
  policy: string;
  budget: number;
  seed: number;
  status: string;
  stop_reason: string | null;
  error: string | null;
  steps: TraceStep[];
  summary: {
    profile: Record<string, Omit<DimensionRow, "dimension">>;
    valid_tests: number;
    confirmed_failures: number;
    distinct_signatures: number;
  } | null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      /* the body was not JSON */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json() as Promise<T>;
}

const post = <T,>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  runs: () => request<RunInfo[]>("/api/runs"),
  buildDemo: (name: string) => post<{ run: string }>("/api/runs/demo", { name, n_cases: 40, seeds: 10 }),
  card: (run: string) => request<Card>(`/api/runs/${run}/card`),
  trace: (run: string) => request<TraceStep[]>(`/api/runs/${run}/trace`),
  comparison: (run: string) => request<Comparison>(`/api/runs/${run}/comparison`),
  overview: (run: string) => request<Overview>(`/api/runs/${run}/overview`),
  startAudit: (run: string, policy: string, budget: number, seed: number) =>
    post<{ id: number }>("/api/audits", { run, policy, budget, seed }),
  audit: (id: number) => request<AuditRecord>(`/api/audits/${id}`),
};

/** The four policies always keep the same colour slot (colour follows the entity). */
export const POLICIES = ["adaptive", "fixed", "random", "uniform"] as const;
