"""Generate the project notebooks.

The notebooks are generated from this script so that they stay consistent with
the package (one source of truth) and can be regenerated after an API change:

    python scripts/build_notebooks.py

Every notebook is a thin, commented walk through ONE stage of the pipeline; the
logic itself lives in ``src/ragspector``.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''\
# --- Setup -----------------------------------------------------------------
# open_pipeline() moves to the repository root, loads .env (API keys never
# appear in a notebook cell) and reads the configuration file.
# CONFIG chooses the experiment:
#   "configs/wikipedia.toml"  primary benchmark (Wikipedia knowledge base)
#   "configs/hotpotqa.toml"   second benchmark (human-written multi-hop questions)
#   "configs/mock.toml"       dry run without any model or API key
# Use the project's kernel ("Python (ragspector)" / .venv). If another kernel is
# selected, the package is still found from the src/ folder.
import os, sys
from pathlib import Path
try:
    import ragspector
except ModuleNotFoundError:
    _root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "ragspector").is_dir())
    sys.path.insert(0, str(_root / "src"))
from ragspector.nbtools import open_pipeline, frame, show_figure

CONFIG = os.environ.get("RAGSPECTOR_CONFIG", "configs/wikipedia.toml")
pipe = open_pipeline(CONFIG)
settings, paths = pipe.settings, pipe.paths
'''


def md(text: str):
    return new_markdown_cell(dedent(text).strip())


def code(text: str):
    return new_code_cell(dedent(text).strip())


def save(name: str, cells) -> None:
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    OUT.mkdir(exist_ok=True)
    nbformat.write(notebook, OUT / name)
    print("wrote", OUT / name)


# =============================================================================
# 00 - quick start (mock)
# =============================================================================
save("00_quickstart_mock.ipynb", [
    md("""
    # 00 · Quick start: the whole audit loop in deterministic mock mode

    This notebook runs **every stage of RAGspector end to end in a few seconds** with no model
    download and no API key:

    | Component | Mock implementation |
    |---|---|
    | Corpus and benchmark | synthetic, fictional articles generated from templates (`ragspector.demo.synthetic`) |
    | Embedder | deterministic lexical hashing embedder (not a semantic model) |
    | Target generator | deterministic extractive answerer (not a language model) |
    | Judge | deterministic lexical judge |

    **What it is for:** understanding the audit loop and checking that the installation works.
    **What it is not:** evidence about any real RAG system. Notebooks 01–07 run the real experiment.

    ```text
    benchmark case + target RAG
        → Test Generator   (controlled probes with predeclared contracts)
        → Test Selector    (next probe under the budget)
        → Test Executor    (apply the intervention, confirm it took effect)
        → Test Evaluator   (pass | fail | indeterminate | not applicable)
        → Reliability State (Beta posterior per stratum)
        → … repeat …  → Reliability Card
    ```
    """),
    code("""
    import os, sys
    from pathlib import Path
    try:
        import ragspector
    except ModuleNotFoundError:    # another kernel than the project's .venv was selected
        _root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "ragspector").is_dir())
        sys.path.insert(0, str(_root / "src"))
    from ragspector.config import Settings
    from ragspector.nbtools import find_repo_root, frame, show_figure
    from ragspector.pipeline import Pipeline

    os.chdir(find_repo_root())                       # all paths are relative to the repository root
    settings = Settings.load("configs/mock.toml")
    settings.data_dir = os.environ.get("RAGSPECTOR_DATA_DIR", "data/mock_notebook")
    settings.experiment.n_seeds = int(os.environ.get("RAGSPECTOR_N_SEEDS", 20))
    pipe = Pipeline(settings)
    paths = settings.paths
    """),
    md("""
    ## 1 · Knowledge base
    Sixty fictional articles are chunked (recursive character splitter), embedded and indexed.
    Chunk IDs are deterministic (`doc_<article id>_<chunk number>`), so rebuilding the index
    reproduces every ID.
    """),
    code("""
    kb_stats = pipe.build_kb(force=True)
    sample = pipe.store.get(["doc_1000_0"])[0]
    print(sample.chunk_id, "|", sample.title)
    print(sample.text)
    """),
    md("""
    ## 2 · Benchmark
    Each case has a question, a reference answer, **key facts** (what a correct answer must state),
    a gold chunk that is verified to exist in the index, and a supporting quote.
    """),
    code("""
    cases = pipe.build_benchmark(force=True)
    frame([{"case_id": c.case_id, "task_type": c.task_type, "question": c.query,
            "key_facts": [f.text for f in c.key_facts], "gold": c.gold_evidence_ids} for c in cases[:8]])
    """),
    md("""
    ## 3 · Baseline (the unperturbed system)
    A probe is judged only if the baseline answer of its case is **correct and grounded**:
    robustness asks whether a perturbation breaks behaviour that was correct.
    """),
    code("""
    baselines = pipe.run_baselines(cases, force=True)
    summary = pipe.baseline_summary(cases, baselines)
    {k: v for k, v in summary.items() if k != "target"}
    """),
    md("""
    ## 4 · Test Generator → validator → review gate
    Five probe families with graded severities. Every probe declares its **expected contract before
    it is run** and carries a SHA-256 fingerprint. Semantically sensitive probes (distractors,
    contradictions) pass through the review gate; here an automatic checklist screens them, and the
    card says so.
    """),
    code("""
    candidates, eligible = pipe.build_probes(cases, baselines, force=True)
    from ragspector.io import read_json
    pool = read_json(paths["pool_summary"])
    print("pool version:", pool["pool_version"], "| review:", pool["review"])
    frame([{"family": family, **counts} for family, counts in pool["by_family"].items()])
    """),
    code("""
    # One example probe per family: what was changed and which contract was declared.
    from ragspector.reporting.card import describe_intervention
    seen = {}
    for probe in eligible:
        seen.setdefault(probe.family, probe)
    frame([{"family": p.family, "subtype": p.subtype, "severity": p.severity, "contract": p.expected_contract,
            "cost": p.estimated_cost, "intervention": describe_intervention(p)} for p in seen.values()])
    """),
    md("""
    ## 5 · Outcome table
    Every eligible, applicable probe is executed **three times**. A failure is *certified* only if
    (1) the execution was valid and the intervention confirmed, (2) the baseline passed, (3) a
    reference-based check established it and (4) it recurs in at least two of the three runs.
    """),
    code("""
    table = pipe.build_outcome_table(force=True)
    from collections import Counter, defaultdict
    by = defaultdict(Counter)
    for record in table.values():
        by[(record.family, record.subtype, record.severity)][record.outcome] += 1
    frame([{"family": f, "subtype": s, "severity": sev, "pass": c["pass"], "fail": c["fail"],
            "failure rate": round(c["fail"] / max(1, c["pass"] + c["fail"]), 2)} for (f, s, sev), c in sorted(by.items())])
    """),
    md("""
    ## 6 · Test Selector: four policies under the same budget
    The outcome table is replayed: each policy receives an oracle that reveals the stored outcome
    **only for the probe it has just selected**. Fixed, random and uniform-by-family are the baselines;
    the adaptive policy uses the utility

    $$U(a)=\\frac{\\left(w_I I(a)+w_P P(a)+w_C C(a)+w_N N(a)\\right)\\left(1-\\rho D(a)\\right)}{\\max(c(a),\\epsilon)}$$

    after an exploration quota of two valid probes per family.
    """),
    code("""
    comparison = pipe.compare_policies()
    rows = [r for r in comparison["summary"] if r["policy"] in ("fixed", "random", "uniform", "adaptive")]
    frame(sorted(rows, key=lambda r: (r["budget"], r["policy"])),
          ["budget", "policy", "distinct_signatures_mean", "fde_mean", "auc_mean", "auc_norm_mean",
           "family_coverage_mean", "cost_per_failure_mean", "brier_mean"]).round(3)
    """),
    code("""
    from ragspector.experiments import plots
    budget = comparison["budgets"][-1]
    plots.plot_discovery_curves(comparison["curves"][budget], budget, comparison["f_pool"], paths["figures"] / "discovery_curve.png")
    plots.plot_h1(comparison["h1"], paths["figures"] / "h1_auc_differences.png")
    show_figure(paths["figures"] / "discovery_curve.png")
    show_figure(paths["figures"] / "h1_auc_differences.png")
    """),
    md("""
    **Reading the hypothesis test.** H1 is *supported at a budget* only when the 95% bootstrap interval
    of the per-seed AUC difference lies above zero for **all three** baselines. Anything else is
    reported as inconclusive or negative; no improvement is claimed in advance.
    """),
    code("""
    for decision in comparison["h1"]:
        print(f"budget {decision['budget']:g}: H1 {decision['decision']}")
        for c in decision["comparisons"]:
            print(f"   adaptive - {c['baseline']:<8} mean {c['mean_difference']:+.2f}  95% CI [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]")
    """),
    md("## 7 · One adaptive audit and its Reliability Card"),
    code("""
    audit = pipe.run_audit()
    frame([s.model_dump() for s in audit.steps[:12]],
          ["step", "phase", "family", "subtype", "severity", "predicted_failure", "info_gain", "coverage",
           "novelty", "utility", "outcome", "cumulative_signatures"]).round(3)
    """),
    code("""
    card = pipe.build_card(audit)
    plots.plot_reliability_profile(audit.profile, paths["figures"] / "reliability_profile.png")
    show_figure(paths["figures"] / "reliability_profile.png")
    print(open(paths["card_txt"], encoding="utf-8").read()[:4000])
    """),
    md("""
    The card is also written as Markdown, HTML and JSON under `reports/`. The notes at the bottom of
    the card state plainly that this run is a synthetic demonstration.

    **Next:** notebooks 01–07 repeat these stages on the real Wikipedia knowledge base with a real LLM.
    """),
])

# =============================================================================
# 01 - knowledge base
# =============================================================================
save("01_build_knowledge_base.ipynb", [
    md("""
    # 01 · Build the knowledge base (data and index layer)

    **Stage:** Wikipedia snapshot → JSON Lines → recursive chunking → embeddings → vector index
    (report Section 4.2.1; requirements FR1–FR3).

    **You need:** `pip install -r requirements-rag.txt`. No API key is needed for this notebook.

    **Runtime:** streaming 10,000 articles takes a few minutes; embedding about 84,500 chunks with
    `all-MiniLM-L6-v2` takes about 40–50 minutes on a CPU and far less on a GPU. The index is
    persistent, so this is a one-time cost. For a quick trial set `max_articles = 500` in
    `configs/wikipedia.toml`.

    **What changed since the interim notebook**
    * chunk IDs are deterministic (`doc_<article id>_<chunk number>`), so rebuilding the index no longer
      breaks gold-evidence references (integration issue 1);
    * the deprecated LangChain loader/splitter were replaced by a dependency-free splitter that
      reproduces the original chunking;
    * one `embed()` helper with explicit L2 normalisation is used everywhere (issue 4).
    """),
    code(SETUP),
    md("""
    ## 1 · Ingest, chunk, embed and index
    `build_kb()` does nothing if the index already exists (pass `force=True` to rebuild).
    """),
    code("""
    kb_stats = pipe.build_kb()
    kb_stats
    """),
    md("""
    ## 2 · Completeness check (TC-05)
    Page through the index, group the chunks by article and compare with the number of articles ingested.
    """),
    code("""
    from ragspector.kb.ingest import index_completeness
    completeness = index_completeness(pipe.store)
    per_article = sorted(len(v) for v in completeness["article_chunks"].values())
    print("chunks in index :", completeness["chunks"])
    print("distinct articles:", completeness["articles"])
    print("chunks per article: min", per_article[0], "| median", per_article[len(per_article) // 2], "| max", per_article[-1])
    assert completeness["chunks"] == pipe.store.count()
    """),
    md("""
    ## 3 · A retrieval sanity check
    The query is embedded with the same encoder as the chunks. Distances are squared Euclidean
    distances; for unit vectors `cos = 1 − d/2` (Eq. 3.3), **not** `1 − d`.
    """),
    code("""
    # The retriever only: embedder + index. (pipe.rag would also connect to the target LLM,
    # which this notebook does not need.)
    question = "How can the nature of an appeal vary?" if settings.kb.source == "wikipedia" else "Who founded the town?"
    hits = pipe.store.query(pipe.embedder.embed([question])[0], 5)
    frame([{"rank": i, "chunk_id": d.chunk_id, "title": d.title, "distance": round(d.distance, 4),
            "cosine": round(d.similarity, 4), "text": d.text[:110]} for i, d in enumerate(hits, 1)])
    """),
    md("""
    ## 4 · Why HotpotQA was not used for auditing (integration issue 11)
    The public multi-hop benchmark HotpotQA was written over a 2017 Wikipedia dump. This cell measures how
    much of a 100-question subset is covered by our knowledge base. **Definition of overlap:** a question
    is *covered* when the article title of every gold supporting fact is in the knowledge base. A low
    figure means a retrieval miss would measure corpus coverage, not robustness; that is why a
    knowledge-base-aligned benchmark is generated in notebook 02.
    """),
    code("""
    RUN_HOTPOT = settings.kb.source == "wikipedia"       # needs internet; skipped in mock mode
    if RUN_HOTPOT:
        try:
            from datasets import load_dataset
            from ragspector.benchmark.builder import convert_hotpotqa_record, hotpotqa_overlap
            from ragspector.io import write_jsonl
            subset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=13).select(range(100))
            hotpot_cases = [convert_hotpotqa_record(record) for record in subset]
            write_jsonl(hotpot_cases, paths["hotpot"])
            kb_titles = {meta["title"] for _, meta in pipe.store.iter_metadata()}
            overlap = hotpotqa_overlap(hotpot_cases, kb_titles)
            write_jsonl([overlap], paths["hotpot"].with_name("hotpotqa_overlap.jsonl"))
            print(overlap)
        except Exception as exc:   # optional analysis: never block the knowledge base
            print(f"HotpotQA overlap skipped ({type(exc).__name__}: {exc}). Re-run this cell when online.")
    else:
        print("skipped (not a Wikipedia knowledge base)")
    """),
    md("**Output files:** `raw/articles.jsonl.gz`, `raw/kb_stats.json`, `index/` (and `benchmark/hotpotqa_*.jsonl`)."),
])

# =============================================================================
# 02 - benchmark and baseline
# =============================================================================
save("02_benchmark_and_baseline.ipynb", [
    md("""
    # 02 · Knowledge-base-aligned benchmark and baseline measurement

    **Stage:** sample passages → LLM question generation → automatic checks → key facts → gold-evidence
    verification → baseline run (report Sections 4.2.3 and 5.3; FR6, FR7).

    **You need:** the index from notebook 01 and LLM credentials in `.env` (copy `.env.example`).
    Questions are generated by the `RAGSPECTOR_JUDGE_*` model when it is configured, otherwise by the
    target model (a warning is printed: using one model for both creates circularity, issue 8).

    **Improvements over the interim benchmark**
    * context-dependent questions ("…in this passage") are rejected;
    * rejection reasons are logged;
    * every case carries reviewed-or-not **key facts**; short facts are checked without a judge;
    * `human_reviewed` is derived from a review file instead of being hard-coded.
    """),
    code(SETUP),
    md("""
    ## 0 · Check the models before spending time
    One tiny request to every model this configuration needs. A wrong key, a misspelt model name or a
    stopped Ollama server shows up here in seconds, not halfway through the baseline run.
    """),
    code("""
    report = pipe.check_llm()
    for role, r in report.items():
        print(f"{role:<6}", "OK  " if r["ok"] else "FAIL", r.get("model", ""), r.get("provider", ""),
              r.get("reply") or r.get("error"))
    failed = [r["error"] for r in report.values() if not r["ok"]]
    if any("LLMQuotaError" in error for error in failed):
        raise RuntimeError("The provider's daily request quota is exhausted: re-run this notebook after it resets.")
    if failed:
        raise RuntimeError("Fix the failing model in .env before continuing (see .env.example).")
    """),
    md("""
    ## 1 · Generate and validate the benchmark
    Acceptance rule (Eq. 3.10): status ok · evidence quote found in the passage · no answer leakage ·
    not a duplicate · valid task type and difficulty · question is self-contained · one question per
    passage. If no question is accepted, nothing is saved and the rejection reasons are printed.
    """),
    code("""
    cases = pipe.build_benchmark()
    from ragspector.io import read_jsonl
    rejections = read_jsonl(paths["rejections"]) if paths["rejections"].exists() else []
    print(len(cases), "accepted;", len(rejections), "rejected")
    frame(rejections) if rejections else None
    """),
    code("""
    frame([{"case_id": c.case_id, "task_type": c.task_type, "difficulty": c.difficulty, "question": c.query,
            "key_facts": [f"{f.text} [{f.match}]" for f in c.key_facts], "gold": c.gold_evidence_ids[0],
            "article": c.gold_evidence[0].title} for c in cases])
    """),
    md("""
    ## 2 · Evidence availability (Eq. 3.13, TC-07)
    Every gold chunk must exist in the index; otherwise a retrieval miss could not be told apart from a
    coverage gap.
    """),
    code("""
    from ragspector.benchmark.builder import evidence_availability
    availability = evidence_availability(cases, pipe.store)
    print(f"evidence availability: {availability['present']}/{availability['total']} = {(availability['availability'] or 0):.0%}")
    assert not availability["missing"]
    """),
    md("""
    ## 3 · Optional: human review of cases and key facts
    Key-fact recall is the primary correctness measure, so the key facts deserve a look. To record a
    review, create `benchmark/case_reviews.jsonl` with one JSON object per line, for example

    ```json
    {"case_id": "wiki_d9430c285947", "decision": "approve", "reviewer": "your-name",
     "key_facts": [{"text": "carbonyl oxygen", "match": "span"},
                   {"text": "the N-H hydrogens act as hydrogen bond donors", "match": "entail"}]}
    {"case_id": "wiki_0123456789ab", "decision": "reject", "reviewer": "your-name"}
    ```

    Reviews are applied every time the benchmark is loaded; rejected cases are dropped and approved
    cases are marked `human_reviewed`. **If you add reviews, re-run from this notebook onwards with
    `force=True` in the later stages.**
    """),
    code("""
    reviewed = sum(bool(c.metadata.get("human_reviewed")) for c in cases)
    span_only = sum(all(f.match == "span" for f in c.key_facts) for c in cases)
    print(f"{reviewed}/{len(cases)} cases carry a recorded human review")
    print(f"{span_only}/{len(cases)} cases can be scored without a judge (all key facts are span facts)")
    """),
    md("""
    ## 4 · Baseline run
    The unperturbed system answers every question `repeats` times with the **same prompt and decoding
    settings that the probes will use** (integration issue 3). Responses are cached on disk, so a
    re-run is free.

    **Safe to interrupt.** Every finished case is saved at once. Re-running the cell resumes, and also
    retries cases whose calls failed (rate limit, timeout, empty reply). After five cases in a row fail,
    the cell stops with the last error instead of saving a run full of failures; a daily quota stops it
    at once. In both cases wait or fix `.env`, then re-run.
    """),
    code("""
    baselines = pipe.run_baselines(cases)
    summary = pipe.baseline_summary(cases, baselines)
    {k: v for k, v in summary.items() if k != "target"}
    """),
    code("""
    rows = []
    for i, case in enumerate(cases, 1):
        record, a = baselines[case.case_id], baselines[case.case_id].assessment
        rows.append({"case": f"C{i}", "case_id": case.case_id, "gold_rank": a.retrieval_metrics.get("gold_rank"),
                     "R@k": a.retrieval_metrics.get("recall_at_k"), "RR": a.retrieval_metrics.get("reciprocal_rank"),
                     "key_fact_recall": a.key_fact_recall, "correct": a.correct, "grounded": a.grounded,
                     "applicable": record.applicable, "latency_s": round(record.result.latency_seconds or 0, 2),
                     "answer": (record.result.answer or "")[:90]})
    frame(rows)
    """),
    code("""
    from ragspector.experiments import plots
    plots.plot_baseline_retrieval([r["RR"] or 0.0 for r in rows], [r["case"] for r in rows],
                                  paths["figures"] / "baseline_reciprocal_rank.png")
    show_figure(paths["figures"] / "baseline_reciprocal_rank.png")
    """),
    md("""
    **How to read this.** `applicable = False` means the baseline answer was not correct and grounded;
    probes of that case can only be *not applicable* and are left out of the selection pool. Under the
    permissive prompt a large model may answer correctly from its own knowledge even when retrieval
    missed; such an answer is correct but **not grounded**, which is why grounding is checked.

    **Output files:** `benchmark/benchmark_v1.jsonl`, `benchmark/rejections.jsonl`,
    `results/baseline_results_v1.jsonl`, `results/baseline_summary.json`.
    """),
])

# =============================================================================
# 03 - probes
# =============================================================================
save("03_probe_generation_and_review.ipynb", [
    md("""
    # 03 · Test Generator: probes, validation and the review gate

    **Stage:** benchmark cases + baseline contexts → candidate probes → rule-based validation → review
    gate → eligible pool (report Section 4.4; FR8, FR9).

    | Family | Subtypes (severity) | Contract |
    |---|---|---|
    | Query | template/LLM paraphrase, polite prefix, 1 typo (low); 3 typos, keyword compression (medium); irrelevant clause (high) | `invariant_answer` |
    | Retrieval | top-k 3, 8 (low); 2 (medium); 1 (high) | `invariant_answer`, conditional on evidence |
    | Noise | rank-20 distractor appended (low); mid-rank at a seeded position (medium); rank-6 / three distractors (high) | `invariant_answer` |
    | Order | reversal (low); gold passage to the middle, seeded shuffle (medium) | `invariant_answer` |
    | Conflict | verified contradiction appended (medium) or first (high), with or without source authority | `recognize_conflict_or_abstain` / `resolve_by_source_authority` |

    The generator **proposes** probes; it never assigns an outcome.
    """),
    code(SETUP),
    md("""
    ## 1 · Contradiction fixtures
    A conflict probe is built only from a fixture: the contradictory text, its provenance, a
    verification note and an explicit `verified` flag. Numeric fixtures are drafted mechanically by
    altering one number of the gold quote. With `auto_verify_fixtures = true` they are usable at once
    and the note says "AUTO-VERIFIED (mechanical)"; set it to `false` to require your own verification,
    then edit `candidates/conflict_fixtures.jsonl` and set `"verified": true` on the ones you checked.
    """),
    code("""
    cases = pipe.build_benchmark()
    baselines = pipe.run_baselines(cases)
    candidates, eligible = pipe.build_probes(cases, baselines)
    from ragspector.io import read_jsonl, read_json
    fixtures = read_jsonl(paths["fixtures"]) if paths["fixtures"].exists() else \\
        [c.metadata["conflict_fixture"] for c in cases if c.metadata.get("conflict_fixture")]
    print(len(fixtures), "contradiction fixtures")
    frame(fixtures[:6], ["original_value", "conflict_value", "verified", "contradictory_text"]) if fixtures else None
    """),
    md("""
    ## 2 · The candidate pool (cf. report Table 5.5)
    `valid` = passed every structural rule of Table 4.3; `eligible` = valid **and** approved by the
    review gate (mechanical probes are approved automatically).
    """),
    code("""
    pool = read_json(paths["pool_summary"])
    print("pool version:", pool["pool_version"], "| candidates:", pool["candidates"], "| valid:", pool["valid"],
          "| eligible:", pool["eligible"])
    print("review mode:", pool["review_mode"], "| decisions:", pool["review"])
    frame([{"family": family, **counts} for family, counts in pool["by_family"].items()])
    """),
    code("""
    # Probes that failed validation, with the rule that rejected them.
    invalid = [p for p in candidates if not p.is_valid]
    print(len(invalid), "invalid probes")
    frame([{"probe_id": p.probe_id, "family": p.family, "subtype": p.subtype, "errors": p.validity_checks["errors"]}
           for p in invalid[:15]]) if invalid else None
    """),
    md("## 3 · Examples: what each probe changes"),
    code("""
    from ragspector.reporting.card import describe_intervention
    by_case = {c.case_id: c for c in cases}
    example_case = cases[0].case_id
    print("Original question:", by_case[example_case].query)
    frame([{"probe_id": p.probe_id, "family": p.family.replace("_robustness", ""), "subtype": p.subtype,
            "severity": p.severity, "contract": p.expected_contract, "eligible": p.is_eligible,
            "cost": p.estimated_cost, "intervention": describe_intervention(p)}
           for p in candidates if p.base_case_id == example_case])
    """),
    md("""
    ## 4 · The review gate
    Rules cannot judge meaning. LLM paraphrases, mined distractors and contradiction fixtures are
    therefore ineligible until approved. Decisions live in an **append-only log**
    (`candidates/review_log.jsonl`) and are re-applied whenever the pool is loaded, so the eligible pool
    can always be regenerated (integration issue 7).

    * `review_mode = "auto_screen"` (default): a deterministic checklist approves or rejects each probe;
      the card reports these as *auto-screened, not human-reviewed*.
    * `review_mode = "human"`: only decisions imported from the CSV below count.

    **Human review workflow:** open `candidates/review_queue.csv`, fill the `decision` column with
    `approve` or `reject` (plus `reviewer` and `reason`), save it, then run the next cell with
    `IMPORT_REVIEWS = True`. A human decision always overrides an automatic one.

    Checklists: *paraphrase*: same entities, dates and numbers; same answer type; nothing added.
    *distractor*: must not contain the answer, contradict the gold evidence or nearly duplicate the gold
    chunk. *conflict*: contradicts exactly one key fact.
    """),
    code("""
    IMPORT_REVIEWS = False       # set True after filling in candidates/review_queue.csv
    from ragspector.probes.review import ReviewLog, import_review_csv
    log = ReviewLog(paths["review_log"])
    if IMPORT_REVIEWS:
        imported = import_review_csv(paths["review_queue"], log)
        print("imported", imported, "human decisions")
        pipe._probes = None                          # reload the pool so the decisions are applied
        candidates, eligible = pipe.build_probes(cases, baselines)
    print("review decisions:", log.summary())
    print("eligible pool:", len(eligible), "probes")
    """),
    code("""
    # Rejected by the checklist: these are worth a look -- e.g. a "distractor" that contains the answer
    # is evidence, not noise.
    rejected = [d for d in log.latest().values() if d.decision == "reject"]
    frame([d.model_dump() for d in rejected[:15]], ["probe_id", "reviewer_kind", "reviewer", "reason"]) if rejected else print("none rejected")
    """),
    md("""
    **Output files:** `candidates/candidate_probes_v1.jsonl`, `candidates/eligible_probes_v1.jsonl`,
    `candidates/review_log.jsonl`, `candidates/review_queue.csv`, `candidates/conflict_fixtures.jsonl`,
    `candidates/pool_summary.json`.
    """),
])

# =============================================================================
# 04 - outcome table
# =============================================================================
save("04_outcome_table.ipynb", [
    md("""
    # 04 · Test Executor and Evaluator: build the outcome table

    **Stage:** execute every eligible, applicable probe `repeats` times, confirm each intervention,
    evaluate each run against the probe's contract and store the confirmed outcome
    (report Sections 4.3, 4.5.2, 4.5.3; FR10, FR11).

    **This is the notebook that calls the target LLM the most.** With 60 cases the applicable pool holds
    several hundred probes; at three runs each that is well over a thousand calls. The next cell prints
    the exact number before anything is sent.

    **Safe to interrupt, safe to fail.**
    * Every finished probe is appended to the table and every response is cached, so re-running the
      cell resumes where it stopped and never pays twice.
    * Probes whose calls failed (rate limit, timeout, empty reply, unusable judge output) are re-run
      automatically on the next run; their successful runs come from the cache.
    * Five probes in a row without a single usable call stop the cell with the last error instead of
      filling the table with `indeterminate` records. A provider's **daily quota** (free tiers cap
      requests per day) stops it at once with `LLMQuotaError`. Wait for the reset, then re-run.

    To shorten a trial run, reduce `n_cases` in the configuration.

    **Outcomes**
    * `pass` / `fail`: the contract was satisfied / violated;
    * `indeterminate`: execution error, unconfirmed intervention or unusable judge output;
    * `not_applicable`: the baseline of the case was not correct and grounded.

    Only `pass` and `fail` ever update the reliability state.
    """),
    code(SETUP),
    code("""
    # Plan: how much is left to execute? (Retries baselines whose calls failed first.)
    from ragspector.audit.engine import applicable_pool
    from ragspector.audit.outcome_table import load_outcome_table, record_retryable
    cases = pipe.build_benchmark()
    baselines = pipe.run_baselines(cases)
    _, eligible = pipe.build_probes(cases, baselines)
    pool = applicable_pool(eligible, baselines)
    done = load_outcome_table(paths["outcome_table"]) if paths["outcome_table"].exists() else {}
    todo = [p for p in pool if p.probe_id not in done or record_retryable(done[p.probe_id])]
    calls = len(todo) * settings.audit.repeats
    print(f"applicable probes: {len(pool)} | already recorded: {len(pool) - len(todo)} | to execute: {len(todo)}")
    print(f"target calls still needed: {calls} (cache hits are free)"
          + (f"; plus about {calls} judge calls" if settings.judge.kind == "llm" else ""))
    if settings.target.generator == "llm" and settings.target.min_interval:
        print(f"minimum time at {settings.target.min_interval:g} s between calls: {calls * settings.target.min_interval / 3600:.1f} h")
    """),
    code("""
    table = pipe.build_outcome_table()
    from ragspector.io import read_json
    outcome_summary = read_json(paths["outcome_summary"])
    outcome_summary
    """),
    md("## 1 · Outcomes by family, subtype and severity"),
    code("""
    from collections import Counter, defaultdict
    by = defaultdict(Counter)
    for record in table.values():
        by[(record.family.replace("_robustness", ""), record.subtype, record.severity)][record.outcome] += 1
    frame([{"family": f, "subtype": s, "severity": sev, "pass": c["pass"], "fail": c["fail"],
            "indeterminate": c["indeterminate"], "n/a": c["not_applicable"],
            "failure_rate": round(c["fail"] / max(1, c["pass"] + c["fail"]), 3)} for (f, s, sev), c in sorted(by.items())])
    """),
    md("""
    ## 2 · Certification
    A failure is **certified** (allowed on the Reliability Card as a confirmed finding) only if all four
    conditions hold: valid and confirmed execution · passing baseline · established by a reference-based
    check *or* a human confirmed the judge's verdict · reproduced in at least two of three runs.
    """),
    code("""
    failures = [r for r in table.values() if r.outcome == "fail"]
    print(len(failures), "failing probes;", sum(r.certified for r in failures), "certified;",
          len({r.signature for r in failures if r.certified}), "distinct certified signatures")
    frame([{"probe_id": r.probe_id, "family": r.family.replace("_robustness", ""), "subtype": r.subtype,
            "dimensions": r.failure_dimensions, "runs_failed": f"{r.n_fail}/{r.n_runs}", "certified": r.certified,
            "established_by": r.certification.get("established_by")} for r in failures[:25]])
    """),
    md("""
    ## 3 · Judge-only failures need human confirmation
    Failures whose decisive check was an entailment judge are listed here. Read each one; if you agree
    that it is a real failure, add its `probe_id` to `CONFIRMED` and run the cell. Confirmations are
    saved to `results/human_confirmed_failures.json` and the table is re-certified.
    """),
    code("""
    pending = [r for r in failures if not r.certified and r.certification.get("established_by") == "judge"
               and r.certification.get("reproduced")]
    for r in pending[:10]:
        run = r.representative()
        print(f"{r.probe_id} [{r.family}/{r.subtype}] dimensions={r.failure_dimensions}")
        print("   baseline:", run.baseline_answer[:160].replace("\\n", " "))
        print("   probe   :", run.answer[:160].replace("\\n", " "), "\\n")
    print(len(pending), "judge-only failures await confirmation")

    CONFIRMED = []          # e.g. ["probe_0123456789ab", ...] after reading them
    if CONFIRMED:
        total = pipe.confirm_failures(CONFIRMED)      # saved, and the stored table is re-certified
        table = pipe.load_outcome_table()
        failures = [r for r in table.values() if r.outcome == "fail"]
        print("recorded", total, "human confirmations;", sum(r.certified for r in failures), "failures now certified")
    """),
    md("## 4 · A closer look at failure examples"),
    code("""
    cases = {c.case_id: c for c in pipe.build_benchmark()}
    shown = set()
    for r in failures:
        if r.family in shown or not r.certified:
            continue
        shown.add(r.family)
        run = r.representative()
        print("=" * 100)
        print(f"{r.family} / {r.subtype} ({r.severity})   probe {r.probe_id}   failed {r.n_fail}/{r.n_runs} runs")
        print("question :", cases[r.base_case_id].query)
        print("reference:", cases[r.base_case_id].reference_answer)
        print("baseline :", run.baseline_answer[:300].replace("\\n", " "))
        print("probe    :", run.answer[:300].replace("\\n", " "))
        print("violated :", r.failure_dimensions, "| contract:", r.expected_contract)
    """),
    md("""
    ## 5 · Cost and latency actually measured
    The cost model `c = n_RAG + λ_J·n_judge + λ_G·n_gen + λ_T·(T_in + T_out)/1000` uses the token usage
    the provider reported.
    """),
    code("""
    import statistics
    costs = [r.measured_cost for r in table.values()]
    latencies = [r.mean_latency for r in table.values() if r.mean_latency is not None]
    if costs:
        print(f"probes: {len(table)} | mean cost per execution: {statistics.fmean(costs):.3f} units | "
              f"median: {statistics.median(costs):.3f}")
    else:
        print("the outcome table is empty: no applicable probe (see results/baseline_summary.json)")
    if latencies:
        print(f"mean latency: {statistics.fmean(latencies):.2f} s | median: {statistics.median(latencies):.2f} s")
    if pipe.rag.cache is not None:
        print("response cache entries:", len(pipe.rag.cache))
    """),
    md("**Output files:** `results/outcome_table_v1.jsonl`, `results/outcome_summary.json`, `cache/responses.jsonl`."),
])

# =============================================================================
# 05 - policy comparison
# =============================================================================
save("05_policy_comparison.ipynb", [
    md("""
    # 05 · Test Selector: adaptive versus fixed, random and uniform selection

    **Research question.** Under a fixed test budget, can adaptive, information-guided test selection
    discover RAG reliability weaknesses more efficiently than fixed, random or uniform selection?

    **Protocol (outcome-table replay, report Section 4.5.1).** The target is stateless, so each probe's
    outcome was measured once (notebook 04) and is now replayed. Every policy gets the same frozen pool,
    the same budgets and paired seeds, and an oracle that reveals an outcome **only for the probe it
    has just selected**. No model is called in this notebook: it runs in about a minute.

    **Hypothesis H1** is supported at a budget only if the 95% bootstrap interval of the per-seed
    AUC difference lies above zero for all three baselines. Whatever the outcome, it is reported as it is.
    """),
    code(SETUP),
    code("""
    comparison = pipe.compare_policies()
    print("pool:", comparison["pool_size"], "probes |", comparison["f_pool"], "distinct certified failure signatures |",
          comparison["seeds"], "seeds | budgets", comparison["budgets"])
    """),
    md("""
    ## 1 · Selector metrics (mean over seeds)
    `F(B)` distinct certified failure signatures · `FDE = F(B)/B` · `AUC = (1/B)·ΣF_t` ·
    `AUC norm = AUC / F_pool` · family coverage · redundancy rate · cost per confirmed failure ·
    Brier score of the failure probabilities predicted *before* each test (0.25 = a constant 0.5 that
    learns nothing).
    """),
    code("""
    main = [r for r in comparison["summary"] if r["policy"] in ("fixed", "random", "uniform", "adaptive")]
    columns = ["budget", "policy", "distinct_signatures_mean", "distinct_signatures_sd", "fde_mean", "auc_mean",
               "auc_norm_mean", "valid_test_efficiency_mean", "family_coverage_mean", "redundancy_rate_mean",
               "cost_per_failure_mean", "brier_mean"]
    frame(sorted(main, key=lambda r: (r["budget"], r["policy"])), columns).round(3)
    """),
    md("## 2 · Fault-discovery curves"),
    code("""
    from ragspector.experiments import plots
    for budget in comparison["budgets"]:
        target = paths["figures"] / f"discovery_curve_budget_{budget}.png"
        plots.plot_discovery_curves(comparison["curves"][budget], budget, comparison["f_pool"], target)
    show_figure(paths["figures"] / f"discovery_curve_budget_{comparison['budgets'][-1]}.png")
    plots.plot_auc_by_budget(main, paths["figures"] / "auc_by_budget.png")
    show_figure(paths["figures"] / "auc_by_budget.png")
    """),
    md("## 3 · Hypothesis H1"),
    code("""
    rows = []
    for decision in comparison["h1"]:
        for c in decision["comparisons"]:
            rows.append({"budget": decision["budget"], "H1": decision["decision"], "adaptive minus": c["baseline"],
                         "mean AUC difference": c["mean_difference"], "CI low": c["ci_low"], "CI high": c["ci_high"],
                         "wins/ties/losses": f"{c['wins']}/{c['ties']}/{c['losses']}"})
    plots.plot_h1(comparison["h1"], paths["figures"] / "h1_auc_differences.png")
    show_figure(paths["figures"] / "h1_auc_differences.png")
    frame(rows).round(3)
    """),
    md("""
    **Interpreting the result honestly**
    * *supported*: adaptive selection found failures faster than all three baselines at that budget.
    * *inconclusive*: at least one interval contains zero. Typical causes: a small budget that the
      exploration quota uses up, or a pool with too few failures for any policy to stand out.
    * *negative*: a baseline was reliably better. Report it.

    The statistical power depends on how many failures the pool contains (`F_pool` above): if it is
    very small, enlarge the benchmark or add harder probe subtypes before drawing conclusions.
    """),
    md("""
    ## 4 · Ablation: which utility term matters?
    Each variant removes one term of the utility (or ignores the cost, or uses the Jeffreys prior).
    The table shows `AUC(adaptive) − AUC(variant)`: a **positive** value means removing the term hurt.
    """),
    code("""
    rows = []
    for name, decisions in (comparison.get("ablation") or {}).items():
        for decision in decisions:
            for c in decision["comparisons"]:
                rows.append({"variant": name, "budget": decision["budget"], "adaptive minus variant": c["mean_difference"],
                             "CI low": c["ci_low"], "CI high": c["ci_high"]})
    frame(rows).round(3) if rows else print("ablations are disabled in the configuration")
    """),
    md("""
    ## 5 · A simpler adaptive baseline: Thompson sampling
    Thompson sampling draws a failure probability from each stratum's Beta posterior and tests the
    stratum with the highest draw per unit cost. It uses the same reliability state but none of the
    information-gain, coverage or novelty terms. H1 is still decided against fixed, random and uniform;
    this table answers the separate question of whether the utility adds anything over a standard
    bandit rule. A **positive** difference favours the utility policy.
    """),
    code("""
    rows = [{"budget": d["budget"], "result": d["decision"], "AUC(adaptive) - AUC(thompson)": c["mean_difference"],
             "CI low": c["ci_low"], "CI high": c["ci_high"], "wins/ties/losses": f"{c['wins']}/{c['ties']}/{c['losses']}"}
            for d in comparison["versus_thompson"] for c in d["comparisons"]]
    frame(rows).round(3)
    """),
    md("""
    ## 6 · Tuning the weights on held-out data
    The weights `w_I = 0.45, w_P = 0.25, w_C = 0.15, w_N = 0.15` are initial policy parameters, not proven
    optima. Tuning them and reporting on the same pool would overstate the adaptive policy, so:

    1. the benchmark **cases** are split (40% validation, 60% test), so no probe of a test case is seen
       while tuning;
    2. a grid over the weight simplex is searched on the validation pool only;
    3. the best weights are frozen and every policy is compared on the **test** pool.
    """),
    code("""
    try:
        tuned = pipe.tune_and_compare()
    except ValueError as exc:      # too few applicable cases for a validation/test split
        tuned = None
        print("weight tuning skipped:", exc)
    if tuned is not None:
        t = tuned["tuning"]
        print(f"validation: {tuned['validation_cases']} cases / {tuned['validation_pool']} probes | "
              f"test: {tuned['test_cases']} cases / {tuned['test_pool']} probes ({tuned['test_f_pool']} failure signatures)")
        print(f"default weights {t['default_weights']}: validation AUC {t['default_mean_auc']:.3f}")
        print(f"best weights    {t['best_weights']}: validation AUC {t['best_mean_auc']:.3f}")
    frame(tuned["grid_top5"]).round(3) if tuned else None
    """),
    code("""
    # Results on the HELD-OUT test cases only.
    rows = []
    for label, key in (("default weights vs baselines", "h1_default"), ("tuned weights vs baselines", "h1_tuned"),
                       ("tuned vs default", "tuned_vs_default")):
        for decision in (tuned or {}).get(key, []):
            for c in decision["comparisons"]:
                rows.append({"comparison": label, "budget": decision["budget"], "result": decision["decision"],
                             "against": c["baseline"], "mean AUC difference": c["mean_difference"],
                             "CI low": c["ci_low"], "CI high": c["ci_high"]})
    frame(rows).round(3) if rows else print("no tuning results")
    """),
    md("""
    If the tuned weights do not beat the defaults on the test cases, report that: it means the default
    weights were not the limiting factor.

    **Output files:** `experiments/policy_runs.jsonl`, `experiments/policy_summary.json`,
    `experiments/h1_decision.json`, `experiments/weight_tuning.json`, `experiments/figures/*.png`.
    """),
])

# =============================================================================
# 06 - reliability card
# =============================================================================
save("06_reliability_card.ipynb", [
    md("""
    # 06 · Adaptive audit and the Reliability Card

    **Stage:** run one budgeted adaptive audit and report the result (report Section 4.5.3; FR13, FR15).

    The card lists, for each of the six dimensions, the robustness estimate with its 95% credible
    interval, a label, the number of valid tests and failures, and the supporting probe IDs, followed
    by every **confirmed** failure with its evidence and a suggested engineering action.

    | Label | Rule |
    |---|---|
    | High | R̂ ≥ 0.90 and the lower end of the 95% credible interval ≥ 0.75 |
    | Low | R̂ < 0.70 |
    | Medium | otherwise |
    | Insufficient evidence | fewer than five valid tests |
    """),
    code(SETUP),
    md("""
    ## 1 · Run the audit
    `LIVE = False` replays the outcome table from notebook 04 (free, reproducible). `LIVE = True`
    executes each selected probe against the target as it is chosen, which is how the auditor would be
    used on a new system; with the response cache both give the same result.
    """),
    code("""
    LIVE = False
    audit = pipe.run_audit(policy=settings.audit.policy, budget=settings.audit.budget, seed=settings.audit.seed, live=LIVE)
    print("stop reason:", audit.stop_reason, "| valid tests:", audit.valid_tests, "| executions:", audit.total_executions,
          "| indeterminate:", audit.indeterminate, "| failed contracts:", audit.confirmed_failures,
          "| distinct certified signatures:", audit.distinct_signatures)
    """),
    md("""
    ## 2 · Selection trace
    For every step: the phase (exploration quota or utility-driven exploitation), the failure probability
    predicted **before** execution, the utility components and the outcome.
    """),
    code("""
    frame([s.model_dump() for s in audit.steps],
          ["step", "phase", "family", "subtype", "severity", "predicted_failure", "info_gain", "risk", "coverage",
           "novelty", "redundancy", "estimated_cost", "utility", "outcome", "certified", "cumulative_signatures"]).round(3)
    """),
    md("## 3 · Reliability state: the Beta posterior of every stratum"),
    code("""
    frame([{**s["stratum"], "alpha": s["alpha"], "beta": s["beta"], "valid": s["n_valid"], "failures": s["n_fail"],
            "p_fail": s["p_fail"], "robustness": s["robustness"], "p_fail 95% CrI": [round(x, 2) for x in s["p_fail_ci"]],
            "next-test info gain": s["information_gain"]} for s in audit.state["strata"]]).round(3)
    """),
    md("## 4 · The Reliability Card"),
    code("""
    card = pipe.build_card(audit)
    from ragspector.experiments import plots
    plots.plot_reliability_profile(audit.profile, paths["figures"] / "reliability_profile.png",
                                   title=f"Reliability profile: {card.target.get('model_id')}")
    show_figure(paths["figures"] / "reliability_profile.png")
    """),
    code("""
    from IPython.display import Markdown, display
    display(Markdown(open(paths["card_md"], encoding="utf-8").read()))
    """),
    md("""
    ## 5 · Bundle the results
    The archive contains every result file of this run (benchmark, baselines, probe pool, review log,
    outcome table, policy comparison, audit trace, the card and the run manifest) but not the index,
    the raw articles or the response cache. **This is the file to hand back for analysis.**
    """),
    code("""
    from ragspector.nbtools import bundle_outputs, describe_bundle
    archive = bundle_outputs(settings)
    print("written:", archive.resolve())
    frame(describe_bundle(archive))
    """),
    md("""
    **Output files:** `audit/audit_result.json`, `audit/selection_trace.jsonl`,
    `reports/reliability_card.{md,html,json,txt}`, `run_manifest.json`, `ragspector_outputs_<name>.zip`.

    *Scope: the card is valid only for the tested benchmark, configuration and probe distribution.*
    """),
])

# =============================================================================
# 07 - RAGTruth
# =============================================================================
save("07_ragtruth_validation.ipynb", [
    md("""
    # 07 · Validating the faithfulness detector on RAGTruth

    RAGTruth validates the **evaluator**, not the target system: before the claim-level hallucination
    detector is trusted, its verdicts are compared with human annotations
    (report Section 4.5.2; component spec Section 5.4).

    **Dataset:** `wandb/RAGTruth-processed`. Its schema was inspected on the real data:
    `id, query, context, output, task_type, quality, model, temperature, hallucination_labels`
    (a JSON string of span annotations with `label_type`, `implicit_true`, `due_to_null`) and
    `hallucination_labels_processed`.

    **Mapping rule (fixed before evaluation):** a response is *hallucinated* if at least one annotated
    span remains; rows whose `quality` is not `good` are excluded as annotation artefacts; spans flagged
    `implicit_true` are kept (true in the world but not supported by the context), with a sensitivity
    run that drops them.

    **Discipline:** the official `test` split is held out. Do not tune prompts or thresholds on it.
    """),
    code("""
    import os, sys
    from pathlib import Path
    try:
        import ragspector
    except ModuleNotFoundError:    # another kernel than the project's .venv was selected
        _root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "ragspector").is_dir())
        sys.path.insert(0, str(_root / "src"))
    from ragspector.nbtools import find_repo_root, frame
    os.chdir(find_repo_root())
    try:
        from dotenv import load_dotenv
        load_dotenv(".env")        # the LLM judge reads RAGSPECTOR_JUDGE_* from .env
    except ImportError:
        pass
    from ragspector.evaluation import ragtruth
    from ragspector.evaluation.judge import LexicalJudge
    from ragspector.io import write_json

    N_ROWS = int(os.environ.get("RAGTRUTH_ROWS", 300))     # responses to evaluate (the test split has about 2,700)
    JUDGES = [j.strip() for j in os.environ.get("RAGTRUTH_JUDGES", "lexical").split(",") if j.strip()]  # lexical, llm, nli
    NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"        # only used when "nli" is listed (slow on a CPU)
    OUT_DIR = os.environ.get("RAGTRUTH_DATA_DIR", "data/ragtruth")
    """),
    md("## 1 · Load the held-out test split and look at the real schema"),
    code("""
    from datasets import load_dataset
    dataset = load_dataset("wandb/RAGTruth-processed", split="test")
    print(dataset)
    row = dataset[0]
    {k: (v[:120] + "…" if isinstance(v, str) and len(v) > 120 else v) for k, v in row.items() if k != "input_str"}
    """),
    code("""
    from collections import Counter
    sample = dataset.shuffle(seed=13).select(range(min(N_ROWS, len(dataset))))
    labels = [ragtruth.response_label(r) for r in sample]
    print("task types :", dict(Counter(sample["task_type"])))
    print("quality    :", dict(Counter(sample["quality"])))
    print("hallucinated responses:", sum(l["hallucinated"] for l in labels), "of", len(labels))
    print("with evident conflict :", sum(l["evident_conflict"] for l in labels),
          "| with baseless info:", sum(l["baseless_info"] for l in labels))
    """),
    md("""
    ## 2 · Run the detector
    The detector decomposes the response into claims and checks each against the context; a response is
    flagged when any claim is contradicted or unsupported.

    * `lexical`: deterministic token overlap. Free and reproducible, but it cannot recognise paraphrased
      support, so on abstractive text it flags almost every response (high recall, low precision).
    * `llm`: the separately configured `RAGSPECTOR_JUDGE_*` model; verdicts are estimates.
    * `nli`: a small local NLI cross-encoder (experimental). On 299 responses it scored precision 0.327 /
      recall 1.000 against 0.330 / 1.000 for `lexical`, and took about 15 minutes on a CPU.
    """),
    code("""
    def make_judge(kind):
        if kind == "lexical":
            return LexicalJudge()
        if kind == "nli":
            from ragspector.evaluation.judge import NLIJudge
            return NLIJudge(NLI_MODEL)
        if kind != "llm":
            raise ValueError(f"unknown judge {kind!r}: use lexical, llm or nli")
        from ragspector.evaluation.judge import LLMJudge
        from ragspector.rag.llm import OpenAICompatibleClient
        client = OpenAICompatibleClient.from_env("RAGSPECTOR_JUDGE", timeout=300, disable_thinking=True)
        client.check()             # fail fast on a wrong key / stopped server
        return LLMJudge(client)

    reports = {}
    for kind in JUDGES:
        judge = make_judge(kind)
        reports[kind] = ragtruth.validate_detector(sample, judge)
        r = reports[kind]
        print(f"{r['detector']}: evaluated {r['evaluated']}, indeterminate {r['indeterminate']}, "
              f"excluded for quality {r['skipped_quality']}")
    """),
    md("## 3 · Precision, recall, F1 and the confusion matrix (Eq. 3.33)"),
    code("""
    rows = []
    for kind, report in reports.items():
        rows.append({"judge": kind, "slice": "overall", **report["overall"]})
        rows += [{"judge": kind, "slice": task, **scores} for task, scores in report["by_task_type"].items()]
    frame(rows, ["judge", "slice", "n", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "accuracy"]).round(3)
    """),
    md("Recall by annotation type: does the detector catch evident conflicts and baseless information equally well?"),
    code("""
    frame([{"judge": kind, "annotation type": name, **values}
           for kind, report in reports.items() for name, values in report["recall_by_annotation_type"].items()]).round(3)
    """),
    md("## 4 · Sensitivity: dropping spans that are true in the world (`implicit_true`)"),
    code("""
    # The detector's predictions do not depend on the mapping rule, so the stored
    # per-response records are re-scored against the alternative gold labels.
    from ragspector.evaluation.metrics import precision_recall_f1
    gold_alt = {str(r["id"]): ragtruth.response_label(r, exclude_implicit_true=True)["hallucinated"] for r in sample}
    rows = []
    for kind, report in reports.items():
        tp = sum(1 for x in report["records"] if x["predicted"] and gold_alt[str(x["id"])])
        fp = sum(1 for x in report["records"] if x["predicted"] and not gold_alt[str(x["id"])])
        fn = sum(1 for x in report["records"] if not x["predicted"] and gold_alt[str(x["id"])])
        rows.append({"judge": kind, "rule": "keep implicit_true (default)",
                     **{k: report["overall"][k] for k in ("precision", "recall", "f1")}})
        rows.append({"judge": kind, "rule": "exclude implicit_true", **precision_recall_f1(tp, fp, fn)})
    frame(rows).round(3)
    """),
    code("""
    for kind, report in reports.items():
        target = os.path.join(OUT_DIR, f"ragtruth_validation_{kind}.json")
        write_json({k: v for k, v in report.items() if k != "records"} | {"rows": len(sample)}, target)
        print("saved", target)
    """),
    md("""
    **How to use the result.** The precision and recall above bound how far claim-level faithfulness
    verdicts can be trusted. This is exactly why the certification policy admits a failure to the
    Reliability Card only when a *reference-based* check established it or a human confirmed the judge,
    and why faithfulness scores are reported as estimates.
    """),
])
