"""Confirmation analysis (CONFIRMATION_PROTOCOL.md, sections 3-5).

Replays the recorded outcome table of the HotpotQA run over the applicable probes of the
CONFIRMATION SET only: questions 101-500 of the seeded sample, which were not part of the
100-question pilot run. The selector weights are frozen at the values tuned in the pilot run
(results/hotpotqa_first_run/weight_tuning.json). Nothing is tuned here.

It needs no model and no API key. Run it on a COPY of the run folder (files are rewritten):

    python scripts/confirm_analysis.py <copy of the hotpotqa run folder> [--seeds 30] [--pilot-cases 100]
                                        [--first-table <outcome_table_v1.jsonl of the pilot run>]

Output: <copy>/experiments/confirmation.json and a printed summary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "results" / "hotpotqa_first_run"   # compact record of the 100-question pilot run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", help="a COPY of the confirmation run folder")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--pilot-cases", type=int, default=100,
                        help="the first N benchmark cases were the pilot run and are NOT part of the confirmation set")
    parser.add_argument("--first-table", default=None,
                        help="outcome_table_v1.jsonl of the pilot run, for the reproduction check (optional)")
    args = parser.parse_args()

    os.environ["RAGSPECTOR_NO_DOTENV"] = "1"
    os.environ["RAGSPECTOR_DATA_DIR"] = str(Path(args.data_dir).resolve()).replace("\\", "/")
    os.environ["RAGSPECTOR_CONFIG"] = "configs/hotpotqa.toml"
    sys.path.insert(0, str(REPO / "src"))

    from ragspector.experiments.replay import compare_policies, pool_failure_signatures, summarise
    from ragspector.experiments.stats import decide_h1
    from ragspector.experiments.tuning import tuned_config
    from ragspector.io import write_json
    from ragspector.nbtools import open_pipeline
    from ragspector.selection.policies import ABLATION_NAMES, EXTRA_BASELINES, POLICY_NAMES
    from ragspector.selection.similarity import SimilarityIndex, build_query_vectors

    frozen = json.loads((PILOT / "weight_tuning.json").read_text(encoding="utf-8"))["tuning"]["best_weights"]

    pipe = open_pipeline(quiet=True)
    cases, baselines, _, pool, table = pipe._pool_and_table()
    first_ids = {c.case_id for c in cases[:args.pilot_cases]}
    new_cases = [c for c in cases if c.case_id not in first_ids]
    new_pool = [p for p in pool if p.base_case_id not in first_ids]
    if not new_pool:
        raise SystemExit("No applicable probe of a new question has an outcome yet.")

    # Reproduction check on the pilot questions (protocol section 2): same probes, same failure counts.
    reproduction = None
    first_table_path = Path(args.first_table) if args.first_table else None
    if first_table_path and first_table_path.exists():
        first = {r["probe_id"]: r for r in map(json.loads, first_table_path.read_text(encoding="utf-8").splitlines()) if r}
        again = {pid: rec for pid, rec in table.items() if rec.base_case_id in first_ids}
        common = set(first) & set(again)
        reproduction = {"probes_first_run": len(first), "probes_now": len(again), "common": len(common),
                        "same_run_counts": sum(1 for pid in common if (first[pid]["n_fail"], first[pid]["n_pass"])
                                               == (again[pid].n_fail, again[pid].n_pass))}

    # Outcomes of the new questions.
    records = [table[p.probe_id] for p in new_pool]
    by_family: dict[str, Counter] = {}
    for rec in records:
        by_family.setdefault(rec.family, Counter())[rec.outcome] += 1
    families = {name: {"tests": sum(c.values()), "failed": c["fail"],
                       "failure_rate": c["fail"] / sum(c.values()) if sum(c.values()) else None}
                for name, c in sorted(by_family.items())}
    failures = [r for r in records if r.outcome == "fail"]
    pending = [r.probe_id for r in failures if not r.certified]
    established = Counter(str(r.certification.get("established_by")) for r in failures if r.certified)
    usable_cases = {p.base_case_id for p in new_pool}
    correct = sum(1 for c in new_cases if c.case_id in baselines and baselines[c.case_id].assessment.correct)

    e = pipe.settings.experiment
    budgets = sorted({min(b, len(new_pool)) for b in e.budgets if b > 0})
    seeds = list(range(args.seeds))
    similarity = SimilarityIndex(build_query_vectors(new_pool, pipe.embedder))
    policies = list(POLICY_NAMES) + list(EXTRA_BASELINES) + list(ABLATION_NAMES) + ["adaptive-tuned"]
    rows = compare_policies(new_pool, table, budgets, seeds, policies, pipe.selector_config, similarity,
                            log=print, custom={"adaptive-tuned": tuned_config(pipe.selector_config, frozen)})
    n_boot = e.bootstrap_samples
    result = {
        "protocol": "CONFIRMATION_PROTOCOL.md",
        "status": "interim (judge-only failures await human review; they are not counted)" if pending else "final",
        "frozen_tuned_weights": frozen,
        "default_weights": [pipe.selector_config.w_info, pipe.selector_config.w_risk,
                            pipe.selector_config.w_coverage, pipe.selector_config.w_novelty],
        "new_questions": len(new_cases), "new_questions_correct_before_any_change": correct,
        "new_questions_probed": len(usable_cases),
        "probes": len(new_pool), "failed_probes": len(failures),
        "failures_established_by": dict(established), "failures_awaiting_human_review": len(pending),
        "pending_review_probe_ids": pending,
        "f_pool": pool_failure_signatures(new_pool, table),
        "families": families,
        "budgets": budgets, "seeds": len(seeds), "bootstrap_samples": n_boot,
        "reproduction_of_pilot_questions": reproduction,
        "C1_h1_tuned_auc": decide_h1(rows, adaptive="adaptive-tuned", n_boot=n_boot),
        "C1_h1_tuned_fde": decide_h1(rows, adaptive="adaptive-tuned", metric="fde", n_boot=n_boot),
        "C2_h1_default_auc": decide_h1(rows, n_boot=n_boot),
        "C2_h1_default_fde": decide_h1(rows, metric="fde", n_boot=n_boot),
        "C3_adaptive_vs_thompson": decide_h1(rows, baselines=EXTRA_BASELINES, n_boot=n_boot),
        "C3_tuned_vs_thompson": decide_h1(rows, adaptive="adaptive-tuned", baselines=EXTRA_BASELINES, n_boot=n_boot),
        "C4_ablations": {name: decide_h1(rows, baselines=(name,), n_boot=n_boot) for name in ABLATION_NAMES},
        "tuned_vs_default": decide_h1(rows, adaptive="adaptive-tuned", baselines=("adaptive",), n_boot=n_boot),
        "summary": summarise(rows),
    }
    out = Path(args.data_dir) / "experiments" / "confirmation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(result, out)

    def line(decision: dict) -> str:
        parts = [f"{c['baseline']} {c['mean_difference']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]"
                 for c in decision["comparisons"]]
        return f"  budget {decision['budget']:>4g}: {decision['decision']:<12} " + " | ".join(parts)

    print(f"\nSTATUS: {result['status']}")
    print(f"new questions {len(new_cases)}, correct before any change {correct}, probed {len(usable_cases)}; "
          f"probes {len(new_pool)}, failed {len(failures)} ({dict(established)}), awaiting review {len(pending)}")
    if reproduction:
        print("reproduction of the pilot questions:", reproduction)
    for name, f in families.items():
        print(f"  {name:<28} {f['failed']:>4} / {f['tests']:<5} ({f['failure_rate']:.0%})")
    for key in ("C1_h1_tuned_auc", "C1_h1_tuned_fde", "C2_h1_default_auc", "C3_adaptive_vs_thompson", "tuned_vs_default"):
        print(key)
        for decision in result[key]:
            print(line(decision))
    print("C4 ablations at the largest budget (full selector minus the ablated one)")
    for name, decisions in result["C4_ablations"].items():
        print(line(decisions[-1]).replace("  budget", f"  {name:<22} budget"))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
