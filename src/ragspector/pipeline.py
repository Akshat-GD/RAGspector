"""End-to-end orchestration of every stage.

The notebooks, the CLI and the API are thin wrappers around this class, so there
is exactly one implementation of each stage. Every stage persists its output
(report, Table 4.8) and re-uses it on the next call unless ``force=True``:

    build_kb -> build_benchmark -> run_baselines -> build_probes
             -> build_outcome_table -> compare_policies -> run_audit -> build_card
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from . import __version__
from .audit.engine import AuditResult, LiveOracle, ReplayOracle, applicable_pool, run_audit
from .audit.outcome_table import (BaselineRecord, OutcomeRecord, baseline_retryable, build_outcome_table,
                                  load_baselines, load_outcome_table, recertify, record_retryable, run_baselines,
                                  save_baselines, save_outcome_table, table_summary)
from .benchmark import builder as bench
from .benchmark import hotpot
from .config import Settings
from .demo import synthetic
from .evaluation.evaluator import Evaluator
from .evaluation.judge import Judge, LexicalJudge, LLMJudge, NLIJudge
from .evaluation.metrics import mean, wilson_interval
from .experiments.replay import compare_policies, mean_curves, pool_failure_signatures, summarise
from .experiments.stats import decide_h1
from .io import read_json, read_jsonl, write_json, write_jsonl, write_text
from .kb.chunking import RecursiveCharacterSplitter
from .kb.embeddings import Embedder, build_embedder
from .kb.ingest import build_knowledge_base, index_completeness, iter_articles, stream_wikipedia
from .kb.vector_store import ChromaVectorStore, NumpyVectorStore, VectorStore
from .probes import fixtures as fixture_tools
from .probes.generator import ProbeGenConfig, ProbeGenerator, generate_llm_paraphrases, llm_paraphrase_probes
from .probes.review import ReviewLog, auto_screen, export_review_queue
from .probes.validation import eligible_probes, pool_summary, pool_version, validate_pool
from .rag.adapter import InBuiltRAG, ResponseCache
from .rag.generators import LLMGenerator, MockBehaviour, MockGenerator
from .rag.llm import LLMClient, LLMError, OpenAICompatibleClient
from .rag.planted import plant_fault
from .reporting.card import ReliabilityCard, build_card, render_html, render_markdown, render_text
from .schemas import BenchmarkCase, CandidateProbe
from .selection.cost import CostModel
from .experiments.tuning import split_cases, tune_weights, tuned_config
from .selection.policies import ABLATION_NAMES, EXTRA_BASELINES, POLICY_NAMES, SelectorConfig, make_policy
from .selection.similarity import SimilarityIndex, build_query_vectors


class Pipeline:
    def __init__(self, settings: Optional[Settings] = None, log: Callable[[str], None] | None = print,
                 target_client: Optional[LLMClient] = None, judge_client: Optional[LLMClient] = None) -> None:
        self.settings = settings or Settings.mock()
        self.log = log or (lambda message: None)
        self.paths = self.settings.paths
        self._target_client = target_client
        self._judge_client = judge_client
        self._embedder: Optional[Embedder] = None
        self._store: Optional[VectorStore] = None
        self._rag: Optional[InBuiltRAG] = None
        self._evaluator: Optional[Evaluator] = None
        self._entities = None
        self._judge: Optional[Judge] = None
        # In-memory copies of the artefacts, so stages do not re-read them from disk.
        self._cases = None
        self._baselines = None
        self._probes = None
        self._table = None
        self._check_artefact_dir()

    def _check_artefact_dir(self) -> None:
        """Refuse to mix two experiments in one artefact directory.

        A directory written by another configuration (e.g. the Wikipedia run
        when the HotpotQA config is loaded with the same ``RAGSPECTOR_DATA_DIR``)
        would otherwise be read silently: the wrong benchmark, or an index
        queried with a different embedder of the same dimension.
        """
        path = self.paths["kb_stats"]
        if not path.exists():
            return
        try:
            stats = read_json(path)
        except (OSError, ValueError):
            return
        kb = self.settings.kb
        problems = []
        if stats.get("source") and stats["source"] != kb.source:
            problems.append(f"knowledge-base source {stats['source']!r} (this config: {kb.source!r})")
        saved = str(stats.get("embedder") or "")
        if saved:
            if kb.embedder == "hashing" and not saved.startswith("hashing"):
                problems.append(f"embedder {saved!r} (this config: hashing)")
            elif kb.embedder == "sentence-transformers" and saved != kb.embedding_model:
                problems.append(f"embedder {saved!r} (this config: {kb.embedding_model!r})")
        for key in ("chunk_size", "chunk_overlap"):
            if key in stats and stats[key] != getattr(kb, key):
                problems.append(f"{key} {stats[key]} (this config: {getattr(kb, key)})")
        if problems:
            raise RuntimeError(
                f"The artefact directory {self.settings.data_dir} was built by a different configuration: "
                f"{'; '.join(problems)}. Give every experiment its own directory (set RAGSPECTOR_DATA_ROOT instead "
                "of RAGSPECTOR_DATA_DIR, or change data_dir in the config), or delete the directory to rebuild.")

    # ------------------------------------------------------------------ #
    # Components (built lazily)
    # ------------------------------------------------------------------ #
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            kb = self.settings.kb
            self._embedder = build_embedder(kb.embedder, kb.embedding_model, kb.device, batch_size=kb.embed_batch_size)
        return self._embedder

    @property
    def splitter(self) -> RecursiveCharacterSplitter:
        return RecursiveCharacterSplitter(self.settings.kb.chunk_size, self.settings.kb.chunk_overlap)

    @property
    def cost_model(self) -> CostModel:
        s = self.settings.selector
        return CostModel(s.lambda_judge, s.lambda_generation, s.lambda_tokens)

    @property
    def selector_config(self) -> SelectorConfig:
        s = self.settings.selector
        return SelectorConfig(w_info=s.w_info, w_risk=s.w_risk, w_coverage=s.w_coverage, w_novelty=s.w_novelty,
                              rho=s.rho, tau_dup=s.tau_dup, tau_stop=s.tau_stop,
                              exploration_quota=s.exploration_quota, prior=(s.prior_alpha, s.prior_beta),
                              stratify_by=tuple(s.stratify_by))

    def target_client(self) -> LLMClient:
        if self._target_client is None:
            t = self.settings.target
            self._target_client = OpenAICompatibleClient.from_env(
                t.env_prefix, min_interval=t.min_interval, timeout=t.request_timeout, max_retries=t.http_retries,
                extra_body=t.extra_body)
        return self._target_client

    def judge_client(self) -> LLMClient:
        if self._judge_client is None:
            j = self.settings.judge
            self._judge_client = OpenAICompatibleClient.from_env(
                j.env_prefix, min_interval=j.min_interval, timeout=j.request_timeout, extra_body=j.extra_body,
                disable_thinking=j.disable_thinking)
        return self._judge_client

    def auxiliary_client(self) -> LLMClient:
        """The model that writes benchmark questions and LLM paraphrases.

        The RAGSPECTOR_JUDGE_* model is preferred so that the target model does
        not write its own test (circularity, issue 8). Only when no judge model
        is CONFIGURED does it fall back to the target, with a warning; a
        configured but unreachable judge is an error (see ``check_llm``).
        """
        try:
            return self.judge_client()
        except LLMError:
            if not getattr(self, "_aux_warned", False):
                self._aux_warned = True
                self.log("WARNING: no RAGSPECTOR_JUDGE_* model is configured, so the TARGET model writes the "
                         "benchmark questions / paraphrases (circularity, issue 8). This is recorded in every case.")
            return self.target_client()

    def check_llm(self, roles: Optional[Sequence[str]] = None) -> dict[str, dict[str, Any]]:
        """Send one tiny request to every model this configuration needs.

        Returns ``{role: {"ok", "model", "provider", "reply" | "error"}}``. Run it
        before a long stage: a wrong key, model name or a stopped Ollama server
        then costs one second instead of a stage full of failed calls.
        """
        s = self.settings
        if roles is None:
            roles = []
            if s.target.generator == "llm":
                roles.append("target")
            needs_aux = (s.kb.source in ("wikipedia", "jsonl") and not self.paths["benchmark"].exists()) \
                or (s.probes.llm_paraphrases and not self.paths["candidates"].exists())
            if s.judge.kind == "llm" or needs_aux:
                roles.append("judge")
        report: dict[str, dict[str, Any]] = {}
        for role in roles:
            try:
                client = self.target_client() if role == "target" else (
                    self.judge_client() if s.judge.kind == "llm" else self.auxiliary_client())
                check = getattr(client, "check", None)
                reply = check() if check else client.complete([{"role": "user", "content": "Reply with OK"}],
                                                              max_tokens=256)
                report[role] = {"ok": True, "model": client.model, "provider": client.provider,
                                "reply": reply.text[:80], "latency_s": round(reply.latency_seconds, 2)}
            except Exception as exc:  # report every failure; the caller decides
                report[role] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return report

    def require_llm(self, roles: Optional[Sequence[str]] = None) -> dict[str, dict[str, Any]]:
        """``check_llm`` that raises with a readable message when a model is unusable."""
        report = self.check_llm(roles)
        failed = {role: r["error"] for role, r in report.items() if not r["ok"]}
        if failed:
            details = "; ".join(f"{role}: {error}" for role, error in failed.items())
            raise RuntimeError(f"LLM preflight check failed -- {details}. Check .env (see .env.example); for a local "
                               "judge, start Ollama and pull the model (e.g. `ollama pull qwen3:8b`).")
        for role, r in report.items():
            self.log(f"{role} model OK: {r['model']} via {r['provider']} ({r['latency_s']} s)")
        return report

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self.build_kb()
        return self._store  # type: ignore[return-value]

    @property
    def rag(self) -> InBuiltRAG:
        """The target system under test (optionally with a planted fault)."""
        if self._rag is None:
            t = self.settings.target
            if t.generator == "mock":
                generator = MockGenerator(MockBehaviour(position_decay=t.mock_position_decay, jitter=t.mock_jitter,
                                                        abstain_threshold=t.mock_abstain_threshold,
                                                        conflict_policy=t.mock_conflict_policy))
                cache = None  # the mock is free and deterministic
            else:
                generator = LLMGenerator(self.target_client(), temperature=t.temperature, max_tokens=t.max_tokens)
                cache = ResponseCache(self.paths["cache"]) if t.use_cache else None
            rag = InBuiltRAG(self.embedder, self.store, generator, baseline_top_k=t.top_k,
                             prompt_version=t.prompt_version, cache=cache, name=f"in-built-rag[{self.settings.name}]")
            self._rag = plant_fault(rag, t.planted_fault) if t.planted_fault else rag
        return self._rag

    @property
    def judge(self) -> Judge:
        if self._judge is None:
            j = self.settings.judge
            if j.kind == "llm":
                self._judge = LLMJudge(self.judge_client(), max_retries=j.max_retries, max_tokens=j.max_tokens)
            elif j.kind == "nli":
                self._judge = NLIJudge(j.nli_model, device=self.settings.kb.device)
            else:
                self._judge = LexicalJudge()
        return self._judge

    @property
    def evaluator(self) -> Evaluator:
        if self._evaluator is None:
            self._evaluator = Evaluator(self.judge, embedder=self.embedder, cost_model=self.cost_model)
        return self._evaluator

    # ------------------------------------------------------------------ #
    # Stage 1: knowledge base
    # ------------------------------------------------------------------ #
    def _articles(self):
        kb = self.settings.kb
        if kb.source == "synthetic":
            if self._entities is None:
                self._entities = synthetic.build_world(kb.demo_seed, kb.demo_towns, kb.demo_scientists, kb.demo_minerals)
            return synthetic.world_articles(self._entities)
        if kb.source == "jsonl":
            return iter_articles(kb.articles_path)
        if kb.source == "hotpotqa":
            return hotpot.articles_from_records(self.hotpot_records())
        if not self.paths["articles"].exists():
            self.log(f"streaming {kb.max_articles} articles of {kb.dataset_name}/{kb.dataset_config} ...")
            stats = stream_wikipedia(self.paths["articles"], kb.max_articles, kb.dataset_name, kb.dataset_config)
            self.log(f"saved {stats['articles']} articles in {stats['seconds']:.0f} s (first: {stats['first_title']})")
        return iter_articles(self.paths["articles"])

    def hotpot_records(self) -> list[dict[str, Any]]:
        """The seeded HotpotQA sample (cached on disk after the first download)."""
        kb = self.settings.kb
        n = max(kb.hotpot_questions, self.settings.benchmark.n_cases)
        return hotpot.load_records(n, kb.hotpot_seed, self.paths["hotpot_records"])

    def build_kb(self, force: bool = False) -> dict[str, Any]:
        """Ingest, chunk, embed and index (FR1-FR3). Re-uses a persisted index."""
        kb = self.settings.kb
        index_dir = self.paths["index"]
        if kb.vector_store == "chroma":
            store: VectorStore = ChromaVectorStore(index_dir, kb.collection)
            existing = store.count() > 0
            if existing and not self.paths["kb_stats"].exists() and not force:
                # kb_stats.json is written only after a COMPLETE build.
                raise RuntimeError(f"The ChromaDB index in {index_dir} holds {store.count()} chunks but no "
                                   f"{self.paths['kb_stats'].name}: the build was interrupted. Delete {index_dir} "
                                   "and rebuild the knowledge base.")
        else:
            existing = NumpyVectorStore.exists(index_dir)
            store = NumpyVectorStore.load(index_dir, name=f"numpy-exact:{kb.collection}") if existing \
                else NumpyVectorStore(name=f"numpy-exact:{kb.collection}")
        if existing and not force:
            self._store = store
            stats = read_json(self.paths["kb_stats"]) if self.paths["kb_stats"].exists() else {"chunks": store.count()}
            self.log(f"knowledge base loaded: {store.count()} chunks ({store.name})")
            return stats
        if existing and force:
            if kb.vector_store == "chroma":
                raise RuntimeError(f"Delete {index_dir} to rebuild a ChromaDB index.")
            store = NumpyVectorStore(name=f"numpy-exact:{kb.collection}")

        stats = build_knowledge_base(self._articles(), self.embedder, store, self.splitter,
                                     log=self.log if kb.source != "synthetic" else None)
        if isinstance(store, NumpyVectorStore):
            store.save(index_dir)
        completeness = index_completeness(store)
        stats.update({"index_articles": completeness["articles"], "index_chunks": completeness["chunks"],
                      "source": kb.source, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        write_json(stats, self.paths["kb_stats"])
        self._store = store
        self.log(f"knowledge base built: {stats['articles']} articles -> {stats['chunks']} chunks "
                 f"({stats['chunks_per_article']:.2f} per article) in {stats['seconds']:.1f} s")
        return stats

    # ------------------------------------------------------------------ #
    # Stage 2: benchmark
    # ------------------------------------------------------------------ #
    def build_benchmark(self, force: bool = False) -> list[BenchmarkCase]:
        path = self.paths["benchmark"]
        if self._cases is not None and not force:
            return self._cases
        if path.exists() and not force:
            cases = read_jsonl(path, BenchmarkCase)
            if self.paths["case_reviews"].exists():   # apply persisted reviews deterministically
                cases = bench.apply_case_reviews(cases, read_jsonl(self.paths["case_reviews"]))
            self.log(f"benchmark loaded: {len(cases)} cases")
            self._cases = cases
            return cases

        b, kb = self.settings.benchmark, self.settings.kb
        if kb.source == "synthetic":
            self._articles()
            cases = synthetic.build_benchmark(self._entities, b.n_cases, b.seed, kb.chunk_size, kb.chunk_overlap)
            rejections: list[dict[str, Any]] = []
        elif kb.source == "hotpotqa":
            # Human-written questions; gold chunks located in the index built from
            # the same records. No LLM is involved in building this benchmark.
            cases, rejections = hotpot.cases_from_records(self.hotpot_records(), self.splitter, b.n_cases)
        else:
            # LLM-assisted generation. Prefer the judge/generator model over the
            # target model to limit circularity (issue 8); the model is recorded.
            client = self.auxiliary_client()
            self.require_llm(["judge"])     # fail in one second, not after a stage of failed calls
            passages = bench.sample_source_passages(self.store, b.sample_articles or 2 * b.n_cases, b.seed,
                                                    b.min_passage_chars, b.max_passage_chars)
            if not passages:
                raise RuntimeError("No passage passed the length filter "
                                   f"({b.min_passage_chars}-{b.max_passage_chars} characters); check the index.")
            import random
            passages = random.Random(b.seed).sample(passages, min(b.n_cases, len(passages)))
            candidates = bench.generate_questions(passages, client, b.generation_batch, log=self.log)
            cases, rejections = bench.build_cases(candidates, passages, generator_model=client.model,
                                                  snapshot=kb.dataset_config)
        if not cases:
            write_jsonl(rejections, self.paths["rejections"])   # kept for diagnosis
            reasons = Counter(error for r in rejections for error in r.get("errors", []))
            raise RuntimeError(f"No benchmark case was accepted ({len(rejections)} rejected; reasons: "
                               f"{dict(reasons.most_common(6))}). See {self.paths['rejections']}. Nothing was saved.")
        availability = bench.evidence_availability(cases, self.store)
        if availability["missing"]:
            raise RuntimeError(f"Gold chunks missing from the index: {availability['missing'][:5]}")
        write_jsonl(cases, path)
        write_jsonl(rejections, self.paths["rejections"])
        self.log(f"benchmark built: {len(cases)} accepted, {len(rejections)} rejected; "
                 f"evidence availability {availability['present']}/{availability['total']}")
        self._cases, self._baselines, self._probes, self._table = cases, None, None, None
        return cases

    # ------------------------------------------------------------------ #
    # Stage 3: baselines
    # ------------------------------------------------------------------ #
    def run_baselines(self, cases: Optional[Sequence[BenchmarkCase]] = None, force: bool = False,
                      retry_errors: bool = True) -> dict[str, BaselineRecord]:
        """Run (or load) the baselines. Resumable: finished cases are appended to
        the results file one by one; cases that are missing, or whose runs failed
        for a service reason, are (re-)run. ``retry_errors=False`` is used by the
        replay stages, which must never call the target."""
        path = self.paths["baselines"]
        cases = list(cases) if cases is not None else self.build_benchmark()
        if self._baselines is not None and not force:
            return self._baselines
        existing: dict[str, BaselineRecord] = {}
        if path.exists():
            if force:
                path.unlink()
            else:
                existing = load_baselines(path)
        missing = [c.case_id for c in cases if c.case_id not in existing]
        retry = [c.case_id for c in cases if c.case_id in existing and baseline_retryable(existing[c.case_id])]
        if existing and not missing and (not retry or not retry_errors):
            records = {c.case_id: existing[c.case_id] for c in cases}
            self.log(f"baselines loaded: {len(records)} cases"
                     + (f" ({len(retry)} with failed calls; re-run notebook 02 / the baselines stage to retry them)"
                        if retry else ""))
            self._baselines = records
            return records
        if existing:
            self.log(f"resuming baselines: {len(existing)} cases on disk, {len(missing)} missing, "
                     f"{len(retry)} with failed calls to retry")
        t = self.settings.target
        records = run_baselines(self.rag, self.evaluator, cases, repeats=self.settings.audit.repeats,
                                log=self.log if t.generator != "mock" else None, existing=existing,
                                retry_errors=retry_errors, checkpoint_path=path,
                                max_consecutive_failures=t.max_consecutive_failures)
        save_baselines(records, path)
        summary = self.baseline_summary(cases, records)
        write_json(summary, self.paths["baseline_summary"])
        self.log(f"baselines run: Recall@{summary['top_k']} = {summary['recall_at_k']}, MRR = {summary['mrr']}, "
                 f"correct {summary['correct']}/{summary['cases']}, applicable {summary['applicable']}/{summary['cases']}")
        self._baselines, self._probes, self._table = records, None, None
        return records

    def baseline_summary(self, cases: Sequence[BenchmarkCase], records: dict[str, BaselineRecord]) -> dict[str, Any]:
        """Aggregate baseline performance (cf. report Table 5.4)."""
        metrics = [records[c.case_id].assessment.retrieval_metrics for c in cases]
        n = len(cases)
        hits = sum(1 for m in metrics if (m.get("recall_at_k") or 0) > 0)
        full = sum(1 for m in metrics if (m.get("recall_at_k") or 0) >= 1.0)
        first = sum(1 for m in metrics if m.get("gold_rank") == 1)
        latencies = [records[c.case_id].result.latency_seconds for c in cases
                     if records[c.case_id].result.latency_seconds is not None]
        rounded = lambda v: None if v is None else round(v, 4)  # noqa: E731
        # ArticleHit@k (Eq. 3.8): a retrieved chunk from a gold article counts, even if it is not the gold chunk.
        from .evaluation.metrics import article_hit
        article_hits = [article_hit([str((d.metadata or {}).get("article_id", "")) for d in
                                     (records[c.case_id].result.retrieved_documents or [])], sorted(c.gold_article_ids))
                        for c in cases]
        return {
            "cases": n, "top_k": self.settings.target.top_k,
            "recall_at_k": rounded(mean([m.get("recall_at_k") for m in metrics])),
            # With one gold chunk per case the three recall figures coincide. With
            # several (multi-hop) they differ, so both proportions get their own interval.
            "any_gold_hit_rate": rounded(hits / n) if n else None,
            "any_gold_hit_wilson_95": [round(x, 3) for x in wilson_interval(hits, n)] if n else None,
            "full_recall_rate": rounded(full / n) if n else None,
            "full_recall_wilson_95": [round(x, 3) for x in wilson_interval(full, n)] if n else None,
            "recall_wilson_95": [round(x, 3) for x in wilson_interval(full, n)] if n else None,
            "hit_at_1": rounded(first / n) if n else None,
            "hit_at_1_wilson_95": [round(x, 3) for x in wilson_interval(first, n)] if n else None,
            "precision_at_k": rounded(mean([m.get("precision_at_k") for m in metrics])),
            "article_hit_at_k": rounded(mean(article_hits)),
            "mrr": rounded(mean([m.get("reciprocal_rank") for m in metrics])),
            "correct": sum(records[c.case_id].assessment.correct is True for c in cases),
            "grounded": sum(records[c.case_id].assessment.grounded is True for c in cases),
            "applicable": sum(records[c.case_id].applicable for c in cases),
            "mean_key_fact_recall": rounded(mean([records[c.case_id].assessment.key_fact_recall for c in cases])),
            "mean_faithfulness": rounded(mean([records[c.case_id].assessment.faithfulness for c in cases])),
            "mean_latency_s": rounded(statistics.fmean(latencies)) if latencies else None,
            "median_latency_s": rounded(statistics.median(latencies)) if latencies else None,
            "failed_calls": sum(bool(r.error) for c in cases for r in records[c.case_id].results),
            "truncated_answers": sum(r.metadata.get("finish_reason") == "length"
                                     for c in cases for r in records[c.case_id].results),
            "target": self.target_description(),
            "judge": self.judge_name(),
        }

    # -- descriptions that also work offline (from saved artefacts) ------------
    def target_description(self) -> dict[str, Any]:
        """Description of the system under test.

        Uses the live target when it is already built; otherwise the description
        saved with the baselines, so replay stages and the card can run on the
        result files alone (no index, no API key).
        """
        if self._rag is not None:
            return self._rag.describe()
        path = self.paths["baseline_summary"]
        if path.exists():
            saved = read_json(path).get("target")
            if saved:
                return saved
        return self.rag.describe()

    def judge_name(self) -> str:
        if self._judge is not None:
            return self._judge.name
        for key in ("outcome_summary", "baseline_summary"):
            path = self.paths[key]
            if path.exists():
                name = read_json(path).get("judge")
                if name:
                    return str(name)
        try:
            return self.judge.name
        except Exception as exc:  # e.g. no judge credentials on an analysis machine
            return f"{self.settings.judge.kind} (not instantiated: {type(exc).__name__})"

    # ------------------------------------------------------------------ #
    # Stage 4: probes (generate -> validate -> review gate)
    # ------------------------------------------------------------------ #
    def build_probes(self, cases: Optional[Sequence[BenchmarkCase]] = None,
                     baselines: Optional[dict[str, BaselineRecord]] = None, force: bool = False
                     ) -> tuple[list[CandidateProbe], list[CandidateProbe]]:
        """Returns ``(all validated candidates, eligible pool)``."""
        cases = list(cases) if cases is not None else self.build_benchmark()
        review_log = ReviewLog(self.paths["review_log"])
        if self._probes is not None and not force:
            return self._probes
        if self.paths["candidates"].exists() and not force:
            candidates = read_jsonl(self.paths["candidates"], CandidateProbe)
            review_log.apply(candidates)     # approvals are re-applied from the persistent log (issue 7)
            eligible = eligible_probes(candidates)
            write_jsonl(eligible, self.paths["eligible"])
            self.log(f"probe pool loaded: {len(candidates)} candidates, {len(eligible)} eligible")
            self._probes = (candidates, eligible)
            return candidates, eligible

        baselines = baselines if baselines is not None else self.run_baselines(cases)
        p = self.settings.probes
        generator = ProbeGenerator(
            ProbeGenConfig(seed=p.seed, baseline_top_k=self.settings.target.top_k,
                           min_distractor_chars=p.min_distractor_chars,
                           expected_judge_calls=1.0 if self.settings.judge.kind == "llm" else 0.0),
            cost_model=self.cost_model, retrieve=self.rag.retrieve)

        # Contradiction fixtures: an existing (possibly reviewer-edited) file wins.
        fixtures: dict[str, dict[str, Any]] = {}
        if self.paths["fixtures"].exists():
            fixtures = fixture_tools.load_fixtures(self.paths["fixtures"])
        elif p.draft_conflict_fixtures and self.settings.kb.source != "synthetic":
            drafted = fixture_tools.draft_fixtures(cases, p.seed, auto_verify=p.auto_verify_fixtures)
            fixture_tools.save_fixtures(drafted, self.paths["fixtures"])
            fixtures = {f["case_id"]: f for f in drafted}

        docs = {case_id: record.documents for case_id, record in baselines.items()}
        extra: list[CandidateProbe] = []
        if p.llm_paraphrases:
            client = self.auxiliary_client()
            paraphrases = generate_llm_paraphrases(cases, client, log=self.log)
            if not paraphrases:
                self.log("WARNING: no LLM paraphrase was produced; the pool has no llm_paraphrase probes.")
            # Like every other probe, an LLM paraphrase gets the paraphrase-probe cost estimate (it used to default
            # to 1.0, which favoured it in utility-per-cost selection).
            extra = [probe.model_copy(update={"estimated_cost": generator._cost(probe.modified_query or "",
                                                                                docs.get(probe.base_case_id) or [])})
                     for probe in llm_paraphrase_probes(cases, paraphrases, seed=p.seed)]
        candidates = generator.generate(cases, docs, fixtures=fixtures, extra_query_probes=extra)
        candidates = validate_pool(candidates, cases, self.rag.capabilities(), self.settings.target.top_k)
        review_log.apply(candidates)
        screened = {"approved": 0, "rejected": 0}
        if p.review_mode == "auto_screen":
            screened = auto_screen(candidates, cases, review_log)
        queue = export_review_queue(candidates, cases, self.paths["review_queue"])
        eligible = eligible_probes(candidates)

        write_jsonl(candidates, self.paths["candidates"])
        write_jsonl(eligible, self.paths["eligible"])
        summary = {"pool_version": pool_version(eligible), "candidates": len(candidates),
                   "valid": sum(c.is_valid for c in candidates), "eligible": len(eligible),
                   "by_family": pool_summary(candidates), "review_mode": p.review_mode,
                   "review": review_log.summary(), "review_queue_rows": queue, "auto_screen": screened}
        write_json(summary, self.paths["pool_summary"])
        self.log(f"probe pool built: {len(candidates)} candidates, {summary['valid']} valid, {len(eligible)} eligible "
                 f"(pool version {summary['pool_version']})")
        self._probes, self._table = (candidates, eligible), None
        return candidates, eligible

    def recost_llm_paraphrases(self) -> int:
        """Give ``llm_paraphrase`` probes of an EXISTING pool their paraphrase-probe cost estimate.

        Pools built before 2026-11-21 gave these probes the default cost 1.0. Cost is not part of the
        probe fingerprint, so probe IDs, the outcome table and every cached answer stay valid. Returns
        the number of probes updated (0 when the pool is already correct)."""
        if not self.paths["candidates"].exists():
            return 0
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=False)
        p = self.settings.probes
        generator = ProbeGenerator(
            ProbeGenConfig(seed=p.seed, baseline_top_k=self.settings.target.top_k,
                           min_distractor_chars=p.min_distractor_chars,
                           expected_judge_calls=1.0 if self.settings.judge.kind == "llm" else 0.0),
            cost_model=self.cost_model, retrieve=None)
        docs = {case_id: record.documents for case_id, record in baselines.items()}
        changed = 0
        for key in ("candidates", "eligible"):
            probes = read_jsonl(self.paths[key], CandidateProbe)
            updated = []
            for probe in probes:
                if probe.subtype == "llm_paraphrase":
                    cost = generator._cost(probe.modified_query or "", docs.get(probe.base_case_id) or [])
                    if abs(cost - probe.estimated_cost) > 1e-9:
                        probe = probe.model_copy(update={"estimated_cost": cost})
                        changed += key == "candidates"
                updated.append(probe)
            write_jsonl(updated, self.paths[key])
        self._probes, self._table = None, None
        self.log(f"llm_paraphrase probes re-costed: {changed}")
        return changed

    # ------------------------------------------------------------------ #
    # Stage 5: outcome table
    # ------------------------------------------------------------------ #
    def human_confirmed(self) -> set[str]:
        path = self.paths["human_confirmed"]
        return set(read_json(path)) if path.exists() else set()

    def human_rejected(self) -> set[str]:
        """Judge-only failures a human reviewer rejected as false alarms (recorded as passes)."""
        path = self.paths["human_rejected"]
        return set(read_json(path)) if path.exists() else set()

    def build_outcome_table(self, force: bool = False) -> dict[str, OutcomeRecord]:
        """Execute every eligible, applicable probe ``repeats`` times (resumable).

        The file keeps every record ever measured; the returned table is
        restricted to the CURRENT applicable pool (a review decision can remove
        probes from it without discarding paid-for measurements).
        """
        if self._table is not None and not force:
            return self._table
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases)   # retries baselines whose calls failed
        _, eligible = self.build_probes(cases, baselines)
        pool = applicable_pool(eligible, baselines)
        path = self.paths["outcome_table"]
        if force and path.exists():
            path.unlink()
        t = self.settings.target
        full = build_outcome_table(self.rag, self.evaluator, cases, pool, baselines,
                                   repeats=self.settings.audit.repeats, human_confirmed=self.human_confirmed(),
                                   log=self.log if t.generator != "mock" else None,
                                   checkpoint_path=path, max_consecutive_failures=t.max_consecutive_failures)
        recertify(full, self.human_confirmed(), self.human_rejected())
        save_outcome_table(full, path)
        table = {p.probe_id: full[p.probe_id] for p in pool if p.probe_id in full}
        summary = self._write_outcome_summary(table, eligible, pool)
        self.log(f"outcome table: {summary['probes']} probes, outcomes {summary['outcomes']}, "
                 f"{summary['failure_signatures_certified']} certified failure signatures"
                 + (f"; {summary['records_with_service_errors']} records still have failed calls (re-run to retry)"
                    if summary["records_with_service_errors"] else ""))
        self._table = table
        return table

    def _write_outcome_summary(self, table: dict[str, OutcomeRecord], eligible: Sequence[CandidateProbe],
                               pool: Sequence[CandidateProbe]) -> dict[str, Any]:
        summary = table_summary(table)
        summary["pool_version"] = pool_version(pool)
        summary["eligible"] = len(eligible)
        summary["applicable"] = len(pool)
        summary["pending"] = len(pool) - len(table)
        summary["records_with_service_errors"] = sum(record_retryable(r) for r in table.values())
        summary["judge"] = self.judge_name()
        write_json(summary, self.paths["outcome_summary"])
        return summary

    def load_outcome_table(self) -> dict[str, OutcomeRecord]:
        """The stored outcome table for the REPLAY stages -- never calls a model.

        Returns the records of the current applicable pool, re-certified with
        the latest human confirmations. If the table is incomplete (notebook 04
        interrupted) a warning says how much is missing; replay then uses only
        the recorded probes. Without any stored table the table is built.
        """
        if self._table is not None:
            return self._table
        path = self.paths["outcome_table"]
        if not path.exists():
            return self.build_outcome_table()
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=False)
        _, eligible = self.build_probes(cases, baselines)
        pool = applicable_pool(eligible, baselines)
        full = load_outcome_table(path)
        recertify(full, self.human_confirmed(), self.human_rejected())
        table = {p.probe_id: full[p.probe_id] for p in pool if p.probe_id in full}
        pending = len(pool) - len(table)
        transient = sum(record_retryable(r) for r in table.values())
        if pending or transient:
            self.log(f"WARNING: the outcome table is incomplete -- {pending} of {len(pool)} applicable probes have "
                     f"no record and {transient} records have failed calls. Finish notebook 04 (or the 'outcomes' "
                     "stage) first; until then only the recorded probes are replayed.")
        self._table = table
        return table

    def confirm_failures(self, probe_ids: Sequence[str]) -> int:
        """Record human confirmations of judge-only failures and re-certify the
        stored table. Returns the total number of confirmations."""
        confirmed = sorted(self.human_confirmed() | {str(p).strip() for p in probe_ids if str(p).strip()})
        write_json(confirmed, self.paths["human_confirmed"])
        self._apply_human_review()
        return len(confirmed)

    def reject_failures(self, probe_ids: Sequence[str]) -> int:
        """Record human rejections of judge-only failures (false alarms): each becomes a pass in the
        stored table, keeping its runs as evidence. Returns the total number of rejections."""
        rejected = sorted(self.human_rejected() | {str(p).strip() for p in probe_ids if str(p).strip()})
        write_json(rejected, self.paths["human_rejected"])
        self._apply_human_review()
        return len(rejected)

    def _apply_human_review(self) -> None:
        path = self.paths["outcome_table"]
        if path.exists():
            full = load_outcome_table(path)
            recertify(full, self.human_confirmed(), self.human_rejected())
            save_outcome_table(full, path)
        self._table = None
        table = self.load_outcome_table()
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=False)
        _, eligible = self.build_probes(cases, baselines)
        self._write_outcome_summary(table, eligible, applicable_pool(eligible, baselines))

    def _pool_and_table(self) -> tuple[list[BenchmarkCase], dict[str, BaselineRecord], list[CandidateProbe],
                                       list[CandidateProbe], dict[str, OutcomeRecord]]:
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=False)
        candidates, eligible = self.build_probes(cases, baselines)
        table = self.load_outcome_table()
        pool = [p for p in applicable_pool(eligible, baselines) if p.probe_id in table]
        return cases, baselines, candidates, pool, table

    # ------------------------------------------------------------------ #
    # Stage 6: policy comparison
    # ------------------------------------------------------------------ #
    def compare_policies(self) -> dict[str, Any]:
        """Replay the four policies (and the ablations) over seeds and budgets."""
        _, _, _, pool, table = self._pool_and_table()
        if not pool:
            raise RuntimeError(
                "The applicable probe pool is empty, so there is nothing to compare. Either no baseline was "
                "correct and grounded (see results/baseline_summary.json: 'applicable'), the review gate approved "
                "no probe, or the outcome table has not been built yet (notebook 04).")
        e = self.settings.experiment
        budgets = sorted({min(b, len(pool)) for b in e.budgets if b > 0})
        seeds = list(range(e.n_seeds))
        similarity = SimilarityIndex(build_query_vectors(pool, self.embedder))
        policies = list(POLICY_NAMES) + list(EXTRA_BASELINES) + (list(ABLATION_NAMES) if e.ablations else [])
        rows = compare_policies(pool, table, budgets, seeds, policies, self.selector_config, similarity, log=self.log)
        summary = summarise(rows)
        h1 = decide_h1(rows, n_boot=e.bootstrap_samples)
        ablation = [decide_h1(rows, adaptive="adaptive", baselines=(name,), n_boot=e.bootstrap_samples)
                    for name in ABLATION_NAMES] if e.ablations else []
        versus_thompson = decide_h1(rows, baselines=EXTRA_BASELINES, n_boot=e.bootstrap_samples)
        result = {"pool_size": len(pool), "f_pool": pool_failure_signatures(pool, table), "budgets": budgets,
                  "seeds": len(seeds), "summary": summary, "h1": h1,
                  "ablation": dict(zip(ABLATION_NAMES, ablation)), "versus_thompson": versus_thompson,
                  "curves": mean_curves(rows)}
        write_jsonl(rows, self.paths["policy_runs"])
        write_json({k: v for k, v in result.items() if k != "h1"}, self.paths["policy_summary"])
        write_json(h1, self.paths["h1"])
        for decision in h1:
            self.log(f"H1 at budget {decision['budget']:g}: {decision['decision']}")
        result["rows"] = rows
        return result

    def tune_and_compare(self) -> dict[str, Any]:
        """Tune the utility weights on a validation split, report on held-out cases.

        Cases (not probes) are split, so no probe of a test case is seen during
        tuning. The default-weight and tuned-weight adaptive policies are then
        compared with the baselines on the TEST pool only.
        """
        _, _, _, pool, table = self._pool_and_table()
        e = self.settings.experiment
        validation_ids, test_ids = split_cases([p.base_case_id for p in pool], e.validation_fraction, seed=0)
        validation = [p for p in pool if p.base_case_id in validation_ids]
        test = [p for p in pool if p.base_case_id in test_ids]
        if not validation or not test:
            raise ValueError(f"The applicable pool covers only {len(validation_ids) + len(test_ids)} case(s); "
                             "at least two are needed for a validation/test split.")
        similarity = SimilarityIndex(build_query_vectors(pool, self.embedder))
        budget = max(b for b in e.budgets)
        tuning = tune_weights(validation, table, budget=min(budget, len(validation)), seeds=range(e.tuning_seeds),
                              base=self.selector_config, similarity=similarity, step=e.tuning_grid_step)
        budgets = sorted({min(b, len(test)) for b in e.budgets if b > 0})
        tuned = tuned_config(self.selector_config, tuning["best_weights"])
        rows = compare_policies(test, table, budgets, list(range(e.n_seeds)),
                                list(POLICY_NAMES) + list(EXTRA_BASELINES) + ["adaptive-tuned"],
                                self.selector_config, similarity, custom={"adaptive-tuned": tuned})
        result = {
            "validation_cases": len(validation_ids), "test_cases": len(test_ids),
            "validation_pool": len(validation), "test_pool": len(test),
            "test_f_pool": pool_failure_signatures(test, table), "budgets": budgets,
            "tuning": {k: v for k, v in tuning.items() if k != "grid"}, "grid_top5": tuning["grid"][:5],
            "summary": summarise(rows),
            "h1_default": decide_h1(rows, n_boot=e.bootstrap_samples),
            "h1_tuned": decide_h1(rows, adaptive="adaptive-tuned", n_boot=e.bootstrap_samples),
            "tuned_vs_default": decide_h1(rows, adaptive="adaptive-tuned", baselines=("adaptive",),
                                          n_boot=e.bootstrap_samples),
        }
        write_json(result, self.paths["tuning"])
        self.log(f"weights tuned on {len(validation_ids)} cases: {tuning['best_weights']} "
                 f"(validation AUC {tuning['best_mean_auc']:.2f} vs default {tuning['default_mean_auc']:.2f}); "
                 f"reported on {len(test_ids)} held-out cases")
        return result

    # ------------------------------------------------------------------ #
    # Stage 7: one audit + Reliability Card
    # ------------------------------------------------------------------ #
    def run_audit(self, policy: Optional[str] = None, budget: Optional[int] = None, seed: Optional[int] = None,
                  live: bool = False, on_step=None, should_cancel=None, save: bool = True) -> AuditResult:
        """Run ONE audit. ``live=False`` replays the outcome table; ``live=True``
        executes probes against the target as they are selected."""
        a = self.settings.audit
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=live)
        _, eligible = self.build_probes(cases, baselines)
        if live:
            pool = applicable_pool(eligible, baselines)
            oracle: Any = LiveOracle(self.rag, self.evaluator, cases, baselines, repeats=a.repeats,
                                     human_confirmed=self.human_confirmed())
        else:
            table = self.load_outcome_table()
            pool = [p for p in applicable_pool(eligible, baselines) if p.probe_id in table]
            oracle = ReplayOracle(table)
        similarity = SimilarityIndex(build_query_vectors(pool, self.embedder))
        result = run_audit(make_policy(policy or a.policy, self.selector_config, similarity), pool, oracle,
                           budget=budget or a.budget, seed=a.seed if seed is None else seed,
                           budget_mode=a.budget_mode, on_step=on_step, should_cancel=should_cancel)
        if save:   # exploratory audits can leave the saved audit untouched
            write_json(result, self.paths["audit"])
            write_jsonl(result.steps, self.paths["trace"])
        self.log(f"audit ({result.policy}): {result.valid_tests} valid tests, {result.confirmed_failures} failures, "
                 f"{result.distinct_signatures} certified signatures, stop = {result.stop_reason}")
        return result

    def build_card(self, result: Optional[AuditResult] = None) -> ReliabilityCard:
        """Assemble the Reliability Card. Works from the saved artefacts alone
        (no index, no API key) when the audit has already been run."""
        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=False)
        candidates, eligible = self.build_probes(cases, baselines)
        if result is None:
            result = AuditResult.model_validate(read_json(self.paths["audit"])) if self.paths["audit"].exists() \
                else self.run_audit()
        notes = self.honesty_notes(cases)
        pool_info = read_json(self.paths["pool_summary"]) if self.paths["pool_summary"].exists() else {}
        try:
            study = self.study_context()
        except Exception as exc:  # the extended context must never block the card itself
            self.log(f"WARNING: study context unavailable ({type(exc).__name__}: {exc})")
            study = {}
        card = build_card(result, self.target_description(), candidates, cases, baselines, pool_info=pool_info,
                          review_info=ReviewLog(self.paths["review_log"]).summary(), notes=notes, study=study)
        write_json(card, self.paths["card_json"])
        for key, renderer in (("card_md", render_markdown), ("card_html", render_html), ("card_txt", render_text)):
            write_text(renderer(card), self.paths[key])
        self.write_manifest()
        self.log(f"Reliability Card written to {self.paths['card_md'].parent}")
        return card

    def honesty_notes(self, cases: Sequence[BenchmarkCase]) -> list[str]:
        """Caveats that must travel with the card."""
        notes = []
        s = self.settings
        if s.kb.source == "synthetic":
            notes.append("SYNTHETIC DEMO: fictional corpus and benchmark generated from templates. The results "
                         "demonstrate the auditor; they say nothing about a real RAG system.")
        if s.target.generator == "mock":
            notes.append("The target generator is a deterministic extractive MOCK, not a language model.")
        if s.kb.source == "hotpotqa":
            notes.append("Benchmark: HotpotQA questions and answers (human-written). The knowledge base is built "
                         "from HotpotQA's own paragraphs, so results describe this closed corpus.")
        if s.kb.embedder == "hashing":
            notes.append("Retrieval uses a deterministic lexical hashing embedder, not a semantic encoder.")
        if s.judge.kind == "lexical":
            notes.append("Claims were judged by the deterministic lexical judge: non-numeric contradictions are "
                         "reported as unsupported, and entailment facts are token-overlap estimates.")
        elif s.judge.kind == "nli":
            notes.append(f"Claims and entailment facts were judged by a local NLI model ({s.judge.nli_model}); its "
                         "verdicts are estimates, and failures it alone establishes need human confirmation.")
        else:
            notes.append("Entailment and claim verdicts come from an LLM judge and are estimates; judge-only "
                         "failures appear as confirmed only after human confirmation.")
        if s.probes.review_mode == "auto_screen":
            notes.append("Semantic probes were approved by automatic checklist screening, NOT by human review.")
        reviewed = sum(bool(c.metadata.get("human_reviewed")) for c in cases)
        notes.append(f"{reviewed} of {len(cases)} benchmark cases carry a recorded human review.")
        if s.target.generator == "llm":
            target_model = str(self.target_description().get("model_id") or "")
            writers = {str(c.metadata.get("generation_model")) for c in cases if c.metadata.get("generation_model")}
            if target_model and target_model in writers:
                notes.append(f"Benchmark questions were generated by the target model itself ({target_model}): "
                             "the benchmark may favour it (circularity, issue 8).")
            if s.judge.kind == "llm" and self.judge_name().endswith(target_model) and target_model:
                notes.append("The LLM judge is the target model itself: judge verdicts are not independent.")
        if s.target.planted_fault:
            notes.append(f"A fault was deliberately planted in the target: {s.target.planted_fault}.")
        summary_path = self.paths["outcome_summary"]
        if summary_path.exists():
            summary = read_json(summary_path)
            if summary.get("pending") or summary.get("records_with_service_errors"):
                notes.append(f"The outcome table was incomplete: {summary.get('pending', 0)} applicable probes were "
                             f"never executed and {summary.get('records_with_service_errors', 0)} records had failed "
                             "calls (counted as indeterminate).")
        return notes

    def judge_validation(self) -> Optional[dict[str, Any]]:
        """Notebook 07's validation of the configured judge on RAGTruth, if it was run.

        Looked up in ``<data_dir>/experiments/judge_validation.json``, then in
        ``$RAGTRUTH_DATA_DIR`` and the repository's ``data/ragtruth`` folder."""
        import os

        kind = {"lexical": "lexical", "nli": "nli"}.get(self.settings.judge.kind, "llm")
        candidates = [Path(self.settings.data_dir) / "experiments" / "judge_validation.json"]
        for folder in (os.environ.get("RAGTRUTH_DATA_DIR"), Path(__file__).resolve().parents[2] / "data" / "ragtruth"):
            if folder:
                candidates.append(Path(folder) / f"ragtruth_validation_{kind}.json")
        for path in candidates:
            if path.exists():
                data = read_json(path)
                overall = data.get("overall") or {}
                return {"source": "RAGTruth test split (wandb/RAGTruth-processed)", "detector": data.get("detector"),
                        "evaluated": data.get("evaluated"), "precision": overall.get("precision"),
                        "recall": overall.get("recall"), "f1": overall.get("f1"), "accuracy": overall.get("accuracy"),
                        "by_task_type": {k: {m: v.get(m) for m in ("n", "precision", "recall", "f1")}
                                         for k, v in (data.get("by_task_type") or {}).items()},
                        "file": str(path)}
        return None

    def study_context(self) -> dict[str, Any]:
        """Everything a reader of the card needs besides the audit itself: how the
        knowledge base, benchmark and probe pool were built, the full outcome table,
        the policy comparison (H1), the judge's measured accuracy, limitations and
        the run history. Built from saved artefacts only (no index, no API call)."""
        s, p = self.settings, self.paths
        study: dict[str, Any] = {}

        def load(key: str) -> Any:
            return read_json(p[key]) if p[key].exists() else None

        kb = load("kb_stats") or {}
        dataset = (f"{s.kb.dataset_name} ({s.kb.dataset_config})" if s.kb.source == "wikipedia"
                   else "HotpotQA distractor setting" if s.kb.source == "hotpotqa" else s.kb.source)
        study["knowledge_base"] = {
            "source": s.kb.source, "dataset": dataset, "articles": kb.get("articles"), "chunks": kb.get("chunks"),
            "chunk_size": s.kb.chunk_size, "chunk_overlap": s.kb.chunk_overlap,
            "embedder": kb.get("embedder") or s.kb.embedding_model, "vector_store": kb.get("vector_store"),
            "top_k": s.target.top_k}

        cases = self.build_benchmark()
        baselines = self.run_baselines(cases, retry_errors=False) if p["baselines"].exists() else {}
        writers = sorted({str(c.metadata.get("generation_model")) for c in cases if c.metadata.get("generation_model")})
        fact_kinds = Counter(f.match for c in cases for f in c.key_facts)
        baseline_summary = load("baseline_summary") or {}
        study["benchmark"] = {
            "cases": len(cases), "applicable": sum(r.applicable for r in baselines.values()),
            "human_reviewed": sum(bool(c.metadata.get("human_reviewed")) for c in cases),
            "question_source": ("HotpotQA (human-written)" if s.kb.source == "hotpotqa"
                                else ", ".join(writers) if writers else "not recorded"),
            "key_facts": dict(fact_kinds),
            "baseline": {k: baseline_summary.get(k) for k in ("correct", "grounded", "applicable", "recall_at_k",
                                                               "hit_at_1", "mrr", "median_latency_s", "failed_calls")}}

        pool = load("pool_summary") or {}
        study["probe_pool"] = {"candidates": pool.get("candidates"), "eligible": pool.get("eligible"),
                               "review_mode": pool.get("review_mode"), "review": pool.get("review"),
                               "by_family": pool.get("by_family")}

        outcome = load("outcome_summary")
        if outcome:
            study["outcome_table"] = {k: outcome.get(k) for k in (
                "probes", "outcomes", "by_family", "failure_signatures_certified", "pending",
                "records_with_service_errors", "judge", "applicable")}

        study["evaluation"] = {
            "repeats": s.audit.repeats, "judge": self.judge_name(),
            "certification": "valid execution · passing baseline · reference-based or human-confirmed verdict · "
                             "failed in at least two of the repeated runs"}

        h1, summary = load("h1"), load("policy_summary")
        if h1 and summary:
            main = ["fixed", "random", "uniform", "adaptive", "thompson"]
            auc = {pol: {int(r["budget"]): round(r["auc_mean"], 3) for r in summary.get("summary", [])
                         if r["policy"] == pol} for pol in main}
            study["experiment"] = {
                "budgets": summary.get("budgets"), "seeds": summary.get("seeds"), "pool_size": summary.get("pool_size"),
                "failure_signatures_in_pool": summary.get("f_pool"),
                "h1": [{"budget": int(d["budget"]), "decision": d["decision"],
                        "comparisons": [{k: c[k] for k in ("baseline", "mean_difference", "ci_low", "ci_high",
                                                           "wins", "ties", "losses")} for c in d["comparisons"]]}
                       for d in h1],
                "auc_by_policy": {pol: v for pol, v in auc.items() if v},
                "versus_thompson": [{"budget": int(d["budget"]), "decision": d["decision"],
                                     **{k: d["comparisons"][0][k] for k in ("mean_difference", "ci_low", "ci_high")}}
                                    for d in summary.get("versus_thompson") or [] if d.get("comparisons")]}
            tuning = load("tuning")
            if tuning and tuning.get("h1_tuned"):
                def decisions(rows):
                    return [{"budget": int(d["budget"]), "decision": d["decision"],
                             "comparisons": [{k: c[k] for k in ("baseline", "mean_difference", "ci_low", "ci_high",
                                                                "wins", "ties", "losses")} for c in d["comparisons"]]}
                            for d in rows]
                # Report Table 3.4 / §3.6.6: weights are tuned on a validation subset of cases, frozen, and H1 is
                # decided on the held-out cases. That is the PRE-SPECIFIED (primary) analysis; the full-pool
                # comparison with the default weights above is the secondary analysis.
                study["experiment"]["held_out"] = {
                    "validation_cases": tuning.get("validation_cases"), "test_cases": tuning.get("test_cases"),
                    "test_pool": tuning.get("test_pool"), "test_failure_signatures": tuning.get("test_f_pool"),
                    "tuned_weights": (tuning.get("tuning") or {}).get("best_weights"),
                    "default_weights": (tuning.get("tuning") or {}).get("default_weights"),
                    "h1_tuned": decisions(tuning["h1_tuned"]),
                    "h1_default": decisions(tuning.get("h1_default") or [])}

        validation = self.judge_validation()
        if validation:
            study["judge_validation"] = validation

        figures = {}
        for name, title in (("reliability_profile.png", "Reliability profile"),
                            ("auc_by_budget.png", "Fault discovery (AUC) by budget and policy"),
                            ("h1_auc_differences.png", "H1: AUC difference, adaptive minus baseline (95% CI)"),
                            ("discovery_curve_budget_40.png", "Fault-discovery curve at budget 40")):
            if (p["figures"] / name).exists():
                figures[title] = str(p["figures"] / name)
        study["figures"] = figures

        limitations = []
        if 0 < len(cases) < 30:
            limitations.append(f"Small benchmark: {len(cases)} questions "
                               f"({study['benchmark']['applicable']} with a correct baseline); intervals are wide.")
        limitations.append("One target system was audited; results do not transfer to other models, prompts or "
                           "retrievers without re-running the audit.")
        if validation and (validation.get("precision") or 1) < 0.8:
            limitations.append(f"The {validation.get('detector')} judge has low precision on RAGTruth "
                               f"({validation['precision']:.2f} at recall {validation['recall']:.2f}): its claim "
                               "verdicts over-flag. Certified failures rely on reference-based checks instead.")
        if fact_kinds.get("span"):
            limitations.append("Key facts are checked by exact span matching: an answer that refuses but repeats the "
                               "expected entity (\"there is no mention of X\") can pass that check, so such failures "
                               "rely on the judge and human review.")
        mean_faith = baseline_summary.get("mean_faithfulness")
        limitations.append("The Faithfulness dimension counts a probe as failed only when a claim is contradicted or a "
                           "stated key fact is not supported by the context; unsupported background claims lower the "
                           "claim-level faithfulness score (Eq. 3.29) but do not fail a probe"
                           + (f". The mean claim-level faithfulness of the baseline answers, as scored by "
                              f"{self.judge_name()}, is {mean_faith:.2f}." if mean_faith is not None else "."))
        if h1:
            limitations.append("H1 replays one recorded outcome table: the seeds measure the randomness of test "
                               "selection, not the variability of the RAG system itself.")
        study["limitations"] = limitations

        history_path = Path(s.data_dir) / "run_notes.json"
        study["run_history"] = read_json(history_path) if history_path.exists() else []
        study.update(self._outcome_breakdowns(cases, baselines))
        if summary:
            study["ablations"] = [
                {"variant": name, "budget": int(d["budget"]), "decision": d["decision"],
                 **{k: d["comparisons"][0][k] for k in ("mean_difference", "ci_low", "ci_high", "wins", "ties", "losses")}}
                for name, decisions in (summary.get("ablation") or {}).items() for d in decisions if d.get("comparisons")]
        if p["trace"].exists():
            keep = ("step", "phase", "family", "subtype", "severity", "base_case_id", "outcome", "certified",
                    "new_signature", "failure_dimensions", "info_gain", "utility", "cumulative_signatures")
            study["audit_trace"] = [{k: row.get(k) for k in keep} for row in read_jsonl(p["trace"])]
        manifest = load("manifest") or {}
        study["reproducibility"] = {
            "software_version": manifest.get("ragspector_version"), "run_recorded_at": manifest.get("written_at"),
            "configuration": s.name, "pool_version": (outcome or {}).get("pool_version") or pool.get("pool_version"),
            "seeds": {"benchmark": s.benchmark.seed, "probes": s.probes.seed, "audit": s.audit.seed,
                      "experiment_seeds": s.experiment.n_seeds},
            "decoding": {"temperature": s.target.temperature, "max_tokens": s.target.max_tokens, "top_k": s.target.top_k,
                         "prompt": s.target.prompt_version},
            "budgets": list(s.experiment.budgets), "repeats": s.audit.repeats,
            "bootstrap_samples": s.experiment.bootstrap_samples, "judge": self.judge_name(),
            "question_writer": study["benchmark"]["question_source"]}
        return study

    def _outcome_breakdowns(self, cases: Sequence[BenchmarkCase],
                            baselines: dict[str, BaselineRecord]) -> dict[str, Any]:
        """Per question, subtype, severity and failure type; every failing probe; failure stability."""
        from .reporting.card import describe_intervention
        from .textutils import truncate

        path = self.paths["outcome_table"]
        if not path.exists():
            return {}
        records = read_jsonl(path)
        probes = {}
        if self.paths["candidates"].exists():
            probes = {c.probe_id: c for c in read_jsonl(self.paths["candidates"], CandidateProbe)}
        decided = [r for r in records if r.get("outcome") in ("pass", "fail")]

        def tally(key) -> list[dict[str, Any]]:
            counts: dict[Any, list[int]] = {}
            for r in decided:
                bucket = counts.setdefault(key(r), [0, 0])
                bucket[0] += 1
                bucket[1] += r["outcome"] == "fail"
            return [{"key": k, "tests": v[0], "failed": v[1]} for k, v in counts.items()]

        per_subtype = [{"family": k[0], "subtype": k[1], "tests": row["tests"], "failed": row["failed"]}
                       for row in tally(lambda r: (r["family"], r["subtype"])) for k in [row["key"]]]
        per_subtype.sort(key=lambda x: (x["family"], -x["failed"] / max(x["tests"], 1), x["subtype"]))
        order = {"low": 0, "medium": 1, "high": 2}
        per_severity = sorted(({"severity": row["key"], "tests": row["tests"], "failed": row["failed"]}
                               for row in tally(lambda r: r.get("severity") or "unknown")),
                              key=lambda x: order.get(x["severity"], 9))

        by_case: dict[str, list[dict[str, Any]]] = {}
        for r in decided:
            by_case.setdefault(r["base_case_id"], []).append(r)
        per_question = []
        for case in cases:
            record = baselines.get(case.case_id)
            assessment = record.assessments[0] if record and record.assessments else None
            rows = by_case.get(case.case_id, [])
            per_question.append({
                "case_id": case.case_id, "question": case.query,
                "expected": [f.text for f in case.key_facts] or ([case.reference_answer] if case.reference_answer else []),
                "baseline_answer": truncate(record.results[0].answer or "", 220) if record and record.results else "",
                "baseline_correct": bool(assessment and assessment.correct),
                "applicable": bool(record and record.applicable),
                "gold_rank": (assessment.retrieval_metrics or {}).get("gold_rank") if assessment else None,
                "probes": len(rows), "failed": sum(r["outcome"] == "fail" for r in rows)})

        failing, stability, failure_types = [], Counter(), Counter()
        questions = {c.case_id: c.query for c in cases}
        for r in decided:
            if r["outcome"] != "fail":
                continue
            stability[f"{r.get('n_fail')}/{len(r.get('runs') or [])}"] += 1
            failure_types.update(r.get("failure_dimensions") or [])
            run = next((x for x in r.get("runs") or [] if x.get("outcome") == "fail"), (r.get("runs") or [{}])[0])
            probe = probes.get(r["probe_id"])
            failing.append({
                "probe_id": r["probe_id"], "case_id": r["base_case_id"], "family": r["family"], "subtype": r["subtype"],
                "severity": r.get("severity"), "question": questions.get(r["base_case_id"], ""),
                "change": describe_intervention(probe) if probe else r["subtype"],
                "answer": truncate(run.get("answer") or "", 240), "failure_dimensions": r.get("failure_dimensions") or [],
                "reproduced": f"{r.get('n_fail')}/{len(r.get('runs') or [])}",
                "established_by": (r.get("certification") or {}).get("established_by")})
        intermittent = sum(1 for r in decided if r["outcome"] == "pass" and (r.get("n_fail") or 0) > 0)
        return {"per_subtype": per_subtype, "per_severity": per_severity, "per_question": per_question,
                "failing_probes": failing, "failure_types": dict(failure_types.most_common()),
                "stability": {"failed_runs": dict(stability), "passed_with_a_failed_run": intermittent}}

    def write_manifest(self) -> dict[str, Any]:
        """Everything needed to reproduce the run (experiment metadata).
        API keys are never written; endpoints and models are."""
        s = self.settings
        target = self.target_description()
        judge = self.judge_name()
        endpoints = {role: client.describe() for role, client in
                     (("target", self._target_client), ("judge", self._judge_client))
                     if client is not None and hasattr(client, "describe")}
        model_id = str(target.get("model_id") or "")
        manifest = {
            "ragspector_version": __version__,
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "settings": s.model_dump(mode="json"),
            "target": target,
            "judge": judge,
            "endpoints": endpoints,
            "same_model_as_target_and_judge": bool(s.judge.kind == "llm" and s.target.generator == "llm"
                                                   and model_id and judge.endswith(model_id)),
            "artefacts": {name: str(path) for name, path in self.paths.items() if Path(path).exists()},
        }
        write_json(manifest, self.paths["manifest"])
        return manifest

    # ------------------------------------------------------------------ #
    def run_all(self, force: bool = False, compare: bool = True) -> dict[str, Any]:
        """Run every stage in order and return the main results."""
        kb = self.build_kb(force=force)
        cases = self.build_benchmark(force=force)
        baselines = self.run_baselines(cases, force=force)
        candidates, eligible = self.build_probes(cases, baselines, force=force)
        table = self.build_outcome_table(force=force)
        comparison = self.compare_policies() if compare else None
        audit = self.run_audit()
        card = self.build_card(audit)
        return {"kb": kb, "cases": cases, "baselines": baselines, "candidates": candidates, "eligible": eligible,
                "table": table, "comparison": comparison, "audit": audit, "card": card}
