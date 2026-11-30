"""Command-line interface.

    ragspector demo                      full deterministic mock run (no key, no download)
    ragspector run --config FILE         every stage for a configuration file
    ragspector stage NAME --config FILE  one stage: kb | benchmark | baselines | probes |
                                         outcomes | compare | audit | card
    ragspector card --config FILE        rebuild the Reliability Card from saved artefacts
    ragspector serve                     start the dashboard API (needs the `api` extra)
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .config import Settings
from .pipeline import Pipeline

STAGES = ("kb", "benchmark", "baselines", "probes", "outcomes", "compare", "audit", "card")


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.load(args.config) if getattr(args, "config", None) else Settings.mock()
    if getattr(args, "data_dir", None):
        settings.data_dir = args.data_dir
    return settings


def _run_stage(pipeline: Pipeline, stage: str, force: bool) -> None:
    if stage == "kb":
        pipeline.build_kb(force=force)
    elif stage == "benchmark":
        pipeline.build_benchmark(force=force)
    elif stage == "baselines":
        pipeline.run_baselines(force=force)
    elif stage == "probes":
        pipeline.build_probes(force=force)
    elif stage == "outcomes":
        pipeline.build_outcome_table(force=force)
    elif stage == "compare":
        pipeline.compare_policies()
    elif stage == "audit":
        pipeline.run_audit()
    elif stage == "card":
        pipeline.build_card()


def main(argv: Optional[Sequence[str]] = None) -> int:
    # Windows consoles default to cp1252; the card contains characters such as "R̂".
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="ragspector", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help="TOML configuration file (default: built-in mock configuration)")
        p.add_argument("--data-dir", help="override the artefact directory")
        p.add_argument("--force", action="store_true", help="rebuild even if artefacts exist")

    demo = sub.add_parser("demo", help="deterministic mock run: synthetic corpus, mock generator")
    demo.add_argument("--data-dir", default="data/mock")
    demo.add_argument("--seeds", type=int, default=30, help="seeds for the policy comparison")
    demo.add_argument("--no-compare", action="store_true", help="skip the policy comparison")

    run = sub.add_parser("run", help="run every stage")
    common(run)
    run.add_argument("--no-compare", action="store_true")

    stage = sub.add_parser("stage", help="run one stage")
    stage.add_argument("name", choices=STAGES)
    common(stage)

    card = sub.add_parser("card", help="rebuild the Reliability Card from saved artefacts")
    common(card)

    serve = sub.add_parser("serve", help="start the dashboard API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--data-dir", default="data")

    args = parser.parse_args(argv)

    if args.command == "demo":
        settings = Settings.mock(data_dir=args.data_dir)
        settings.experiment.n_seeds = args.seeds
        result = Pipeline(settings).run_all(force=True, compare=not args.no_compare)
        print()
        print(open(settings.paths["card_txt"], encoding="utf-8").read())
        print(f"\nArtefacts written to: {settings.data_dir}")
        return 0 if result["card"] else 1
    if args.command == "run":
        Pipeline(_settings(args)).run_all(force=args.force, compare=not args.no_compare)
        return 0
    if args.command == "stage":
        _run_stage(Pipeline(_settings(args)), args.name, args.force)
        return 0
    if args.command == "card":
        settings = _settings(args)
        Pipeline(settings).build_card()
        print(open(settings.paths["card_txt"], encoding="utf-8").read())
        return 0
    if args.command == "serve":
        import uvicorn

        from .api.app import create_app

        uvicorn.run(create_app(args.data_dir), host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
