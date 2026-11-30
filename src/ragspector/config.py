"""Configuration: one typed object, loadable from a TOML file.

Two ready-made configurations ship in ``configs/``:

``mock.toml``       deterministic end-to-end run -- synthetic demo corpus,
                    hashing embedder, extractive mock generator, lexical judge.
                    No download, no API key.
``wikipedia.toml``  the real experiment of the report -- Wikipedia snapshot,
                    all-MiniLM-L6-v2, an OpenAI-compatible target LLM and
                    (optionally) a separate judge model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


class KBConfig(BaseModel):
    source: Literal["synthetic", "wikipedia", "jsonl", "hotpotqa"] = "synthetic"
    #: HotpotQA: number of questions whose paragraphs form the knowledge base
    #: (ten paragraphs each). The benchmark uses the first ``benchmark.n_cases`` of them;
    #: the remaining questions only contribute distractor paragraphs.
    hotpot_questions: int = 500
    hotpot_seed: int = 13
    #: For ``source = "jsonl"``: a JSONL(.gz) file with {id, title, url, text} records.
    articles_path: Optional[str] = None
    dataset_name: str = "wikimedia/wikipedia"
    dataset_config: str = "20231101.en"
    max_articles: int = 10_000
    chunk_size: int = 1500
    chunk_overlap: int = 200
    embedder: Literal["hashing", "sentence-transformers"] = "hashing"
    embedding_model: str = "all-MiniLM-L6-v2"
    device: str = "auto"
    embed_batch_size: int = 32
    vector_store: Literal["numpy", "chroma"] = "numpy"
    collection: str = "Wikipedia_20231101_10k"
    # synthetic demo world
    demo_seed: int = 7
    demo_towns: int = 20
    demo_scientists: int = 20
    demo_minerals: int = 20


class TargetConfig(BaseModel):
    generator: Literal["mock", "llm"] = "mock"
    env_prefix: str = "RAGSPECTOR_TARGET"
    prompt_version: str = "permissive_v1"
    top_k: int = 5
    temperature: float = 0.1
    max_tokens: int = 1024
    #: Seconds between LLM requests (free-tier rate limits).
    min_interval: float = 0.0
    use_cache: bool = True
    #: Seconds before one HTTP request times out, and HTTP-level retries per call.
    request_timeout: float = 180.0
    http_retries: int = 4
    #: Provider-specific request fields, e.g. ``extra_body = {reasoning = {effort = "low"}}``
    #: for an OpenRouter reasoning model. Part of the configuration under test: it is
    #: recorded in the manifest and in the decoding settings of every response.
    extra_body: dict[str, Any] = Field(default_factory=dict)
    #: Circuit breaker: stop a stage after this many consecutive cases/probes
    #: whose every call failed (rate limit, outage). Completed work is kept.
    max_consecutive_failures: int = 5
    # mock generator behaviour
    mock_position_decay: float = 0.07
    mock_jitter: float = 0.0
    mock_abstain_threshold: float = 0.34
    mock_conflict_policy: str = "naive"
    #: Optional planted fault: "context_truncation" or "last_passage_preference".
    planted_fault: Optional[str] = None


class JudgeConfig(BaseModel):
    #: "lexical" (deterministic token overlap), "nli" (local NLI cross-encoder)
    #: or "llm" (a separately configured judge model).
    kind: Literal["lexical", "nli", "llm"] = "lexical"
    nli_model: str = "cross-encoder/nli-MiniLM2-L6-H768"
    #: The RAGSPECTOR_JUDGE_* model also generates the benchmark questions and the
    #: LLM paraphrases (whatever ``kind`` is), to keep them away from the target model.
    env_prefix: str = "RAGSPECTOR_JUDGE"
    max_retries: int = 2
    min_interval: float = 0.0
    max_tokens: int = 1500
    request_timeout: float = 180.0
    extra_body: dict[str, Any] = Field(default_factory=dict)
    #: Append Qwen3's documented "/no_think" switch to the judge's prompts (only
    #: when the model name contains "qwen3"): without it qwen3 reasons at length
    #: before every JSON verdict, which is slow and can exhaust ``max_tokens``.
    disable_thinking: bool = True


class BenchmarkConfig(BaseModel):
    n_cases: int = 40
    seed: int = 42
    #: Wikipedia benchmark: articles sampled before the length filter.
    sample_articles: int = 0          # 0 -> 2 * n_cases
    min_passage_chars: int = 300
    max_passage_chars: int = 3000
    generation_batch: int = 4


class ProbeConfig(BaseModel):
    seed: int = 42
    #: "auto_screen": checklist screens approve/reject semantic probes (recorded
    #: as auto-screen). "human": only decisions imported from the review CSV count.
    review_mode: Literal["auto_screen", "human"] = "auto_screen"
    min_distractor_chars: int = 200
    llm_paraphrases: bool = False
    #: Draft numeric contradiction fixtures; with auto_verify they are usable
    #: immediately and the verification note says so.
    draft_conflict_fixtures: bool = True
    auto_verify_fixtures: bool = True


class AuditConfig(BaseModel):
    repeats: int = 3
    policy: str = "adaptive"
    budget: int = 40
    budget_mode: Literal["valid_tests", "cost"] = "valid_tests"
    seed: int = 0


class ExperimentConfig(BaseModel):
    budgets: list[int] = Field(default_factory=lambda: [10, 20, 30, 40])
    n_seeds: int = 30
    ablations: bool = True
    bootstrap_samples: int = 10_000
    #: Fraction of benchmark CASES used to tune the utility weights; the policy
    #: comparison with tuned weights is then reported on the remaining cases only.
    validation_fraction: float = 0.4
    tuning_seeds: int = 10
    tuning_grid_step: float = 0.25


class SelectorSettings(BaseModel):
    w_info: float = 0.45
    w_risk: float = 0.25
    w_coverage: float = 0.15
    w_novelty: float = 0.15
    rho: float = 0.5
    tau_dup: float = 0.9
    tau_stop: float = 0.0
    exploration_quota: int = 2
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    stratify_by: list[str] = Field(default_factory=lambda: ["family", "severity"])
    lambda_judge: float = 1.0
    lambda_generation: float = 0.5
    lambda_tokens: float = 0.1


class Settings(BaseModel):
    name: str = "mock"
    data_dir: str = "data/mock"
    kb: KBConfig = Field(default_factory=KBConfig)
    target: TargetConfig = Field(default_factory=TargetConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    probes: ProbeConfig = Field(default_factory=ProbeConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    selector: SelectorSettings = Field(default_factory=SelectorSettings)

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        with open(path, "rb") as handle:
            return cls.model_validate(tomllib.load(handle))

    @classmethod
    def mock(cls, data_dir: str = "data/mock", **overrides: Any) -> "Settings":
        """Deterministic mock configuration (small chunks suit the short demo articles)."""
        settings = cls(name="mock", data_dir=data_dir,
                       kb=KBConfig(source="synthetic", chunk_size=320, chunk_overlap=60,
                                   collection="synthetic_demo"),
                       probes=ProbeConfig(min_distractor_chars=80))
        return settings.model_copy(update=overrides)

    # -- artefact locations (report, Table 4.8) --------------------------------
    def path(self, *parts: str) -> Path:
        return Path(self.data_dir).joinpath(*parts)

    @property
    def paths(self) -> dict[str, Path]:
        return {
            "articles": self.path("raw", "articles.jsonl.gz"),
            "hotpot_records": self.path("raw", "hotpot_records.jsonl"),
            "index": self.path("index"),
            "kb_stats": self.path("raw", "kb_stats.json"),
            "benchmark": self.path("benchmark", "benchmark_v1.jsonl"),
            "rejections": self.path("benchmark", "rejections.jsonl"),
            "case_reviews": self.path("benchmark", "case_reviews.jsonl"),
            "hotpot": self.path("benchmark", "hotpotqa_subset.jsonl"),
            "baselines": self.path("results", "baseline_results_v1.jsonl"),
            "baseline_summary": self.path("results", "baseline_summary.json"),
            "candidates": self.path("candidates", "candidate_probes_v1.jsonl"),
            "eligible": self.path("candidates", "eligible_probes_v1.jsonl"),
            "review_log": self.path("candidates", "review_log.jsonl"),
            "review_queue": self.path("candidates", "review_queue.csv"),
            "fixtures": self.path("candidates", "conflict_fixtures.jsonl"),
            "pool_summary": self.path("candidates", "pool_summary.json"),
            "outcome_table": self.path("results", "outcome_table_v1.jsonl"),
            "outcome_summary": self.path("results", "outcome_summary.json"),
            "human_confirmed": self.path("results", "human_confirmed_failures.json"),
            "human_rejected": self.path("results", "human_rejected_failures.json"),
            "policy_runs": self.path("experiments", "policy_runs.jsonl"),
            "policy_summary": self.path("experiments", "policy_summary.json"),
            "h1": self.path("experiments", "h1_decision.json"),
            "tuning": self.path("experiments", "weight_tuning.json"),
            "figures": self.path("experiments", "figures"),
            "audit": self.path("audit", "audit_result.json"),
            "trace": self.path("audit", "selection_trace.jsonl"),
            "card_json": self.path("reports", "reliability_card.json"),
            "card_md": self.path("reports", "reliability_card.md"),
            "card_html": self.path("reports", "reliability_card.html"),
            "card_txt": self.path("reports", "reliability_card.txt"),
            "cache": self.path("cache", "responses.jsonl"),
            "manifest": self.path("run_manifest.json"),
        }
