"""FastAPI backend of the RAGspector dashboard.

Every *run* is a directory below the data root (for example ``data/mock`` or
``data/wikipedia``) that holds the artefacts written by the pipeline. The API
exposes those artefacts read-only and can launch new audits:

    GET  /api/health
    GET  /api/runs                         runs and which artefacts each has
    POST /api/runs/demo                    build the deterministic mock run
    GET  /api/runs/{run}/card              Reliability Card (JSON)
    GET  /api/runs/{run}/card.html|.md     rendered card
    GET  /api/runs/{run}/trace             selection trace of the saved audit
    GET  /api/runs/{run}/comparison        policy comparison, curves and H1 decision
    GET  /api/runs/{run}/overview          knowledge base, baseline, pool and outcome summaries
    POST /api/audits                       start an audit (replays the outcome table)
    GET  /api/audits, /api/audits/{id}     status, live trace and result

Audits started here REPLAY the run's stored outcome table, so they never call an
LLM and never cost anything; live execution against a real model is done from
the notebooks or the CLI, where the user controls the spend.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..audit.engine import ReplayOracle, applicable_pool, run_audit
from ..audit.outcome_table import load_baselines, load_outcome_table
from ..config import Settings
from ..io import read_json, read_jsonl
from ..pipeline import Pipeline
from ..schemas import CandidateProbe
from ..selection.policies import ABLATION_NAMES, POLICY_NAMES, make_policy
from .store import AuditStore

STATIC_DIR = Path(__file__).parent / "static"
ARTEFACT_KEYS = ("benchmark", "baselines", "eligible", "outcome_table", "policy_summary", "audit", "card_json")


class AuditRequest(BaseModel):
    run: str = Field(description="name of the run directory, e.g. 'mock'")
    policy: str = "adaptive"
    budget: int = Field(default=40, ge=1, le=5000)
    seed: int = 0


class DemoRequest(BaseModel):
    name: str = Field(default="mock", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    n_cases: int = Field(default=40, ge=5, le=200)
    seeds: int = Field(default=10, ge=1, le=100)
    planted_fault: Optional[str] = None


def create_app(data_root: str | Path = "data") -> FastAPI:
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    store = AuditStore(root / "dashboard.sqlite")
    cancel_flags: dict[int, threading.Event] = {}
    demo_lock = threading.Lock()

    app = FastAPI(title="RAGspector", version=__version__,
                  description="Autonomous, budget-aware reliability auditor for RAG systems")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])
    app.state.store = store

    # ------------------------------------------------------------------ helpers
    def run_settings(run: str) -> Settings:
        if not run.replace("_", "").replace("-", "").isalnum():
            raise HTTPException(status_code=400, detail="invalid run name")
        directory = root / run
        if not directory.is_dir():
            raise HTTPException(status_code=404, detail=f"unknown run: {run}")
        manifest = directory / "run_manifest.json"
        settings = Settings.model_validate(read_json(manifest)["settings"]) if manifest.exists() else Settings.mock()
        settings.data_dir = str(directory)
        return settings

    def artefact(run: str, key: str) -> Path:
        path = run_settings(run).paths[key]
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"run '{run}' has no {key} artefact yet")
        return path

    # ------------------------------------------------------------------ routes
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "policies": list(POLICY_NAMES),
                "ablations": list(ABLATION_NAMES)}

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        listing = []
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            # A run is a folder the pipeline finished writing (it has a manifest); archived or
            # partial folders next to the runs (e.g. superseded results) are not listed.
            if not (directory / "run_manifest.json").exists():
                continue
            paths = Settings(data_dir=str(directory)).paths
            present = {key: paths[key].exists() for key in ARTEFACT_KEYS}
            if not any(present.values()):
                continue
            manifest = read_json(directory / "run_manifest.json") if (directory / "run_manifest.json").exists() else {}
            listing.append({"name": directory.name, "artefacts": present,
                            "target": manifest.get("target", {}), "written_at": manifest.get("written_at"),
                            "source": (manifest.get("settings") or {}).get("kb", {}).get("source")})
        return listing

    @app.post("/api/runs/demo")
    def build_demo(request: DemoRequest) -> dict[str, Any]:
        """Build (or rebuild) a deterministic mock run. Takes a few seconds."""
        if not demo_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="a demo build is already running")
        try:
            settings = Settings.mock(data_dir=str(root / request.name))
            settings.name = request.name
            settings.benchmark.n_cases = request.n_cases
            settings.experiment.n_seeds = request.seeds
            settings.experiment.ablations = False
            settings.target.planted_fault = request.planted_fault
            result = Pipeline(settings, log=None).run_all(force=True)
            return {"run": request.name, "cases": len(result["cases"]), "eligible_probes": len(result["eligible"]),
                    "confirmed_failures": len(result["card"].confirmed_failures)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            demo_lock.release()

    @app.get("/api/runs/{run}/card")
    def card(run: str) -> Any:
        return read_json(artefact(run, "card_json"))

    @app.get("/api/runs/{run}/card.html", response_class=HTMLResponse)
    def card_html(run: str) -> str:
        return artefact(run, "card_html").read_text(encoding="utf-8")

    @app.get("/api/runs/{run}/card.md", response_class=PlainTextResponse)
    def card_markdown(run: str) -> str:
        return artefact(run, "card_md").read_text(encoding="utf-8")

    @app.get("/api/runs/{run}/trace")
    def trace(run: str) -> list[dict[str, Any]]:
        return read_jsonl(artefact(run, "trace"))

    @app.get("/api/runs/{run}/comparison")
    def comparison(run: str) -> dict[str, Any]:
        summary = read_json(artefact(run, "policy_summary"))
        paths = run_settings(run).paths
        summary["h1"] = read_json(paths["h1"]) if paths["h1"].exists() else []
        return summary

    @app.get("/api/runs/{run}/overview")
    def overview(run: str) -> dict[str, Any]:
        paths = run_settings(run).paths
        load = lambda key: read_json(paths[key]) if paths[key].exists() else None  # noqa: E731
        return {"kb": load("kb_stats"), "baseline": load("baseline_summary"), "pool": load("pool_summary"),
                "outcomes": load("outcome_summary")}

    @app.post("/api/audits", status_code=202)
    def start_audit(request: AuditRequest) -> dict[str, Any]:
        if request.policy not in POLICY_NAMES + ABLATION_NAMES:
            raise HTTPException(status_code=400, detail=f"unknown policy: {request.policy}")
        settings = run_settings(request.run)
        paths = settings.paths
        for key in ("eligible", "baselines", "outcome_table"):
            if not paths[key].exists():
                raise HTTPException(status_code=409, detail=f"run '{request.run}' has no {key} artefact; "
                                                            "build the outcome table first")
        audit_id = store.create(request.run, request.policy, request.budget, request.seed)
        cancel = cancel_flags.setdefault(audit_id, threading.Event())

        def work() -> None:
            try:
                store.set_status(audit_id, "running")
                table = load_outcome_table(paths["outcome_table"])
                eligible = read_jsonl(paths["eligible"], CandidateProbe)
                pool = [p for p in applicable_pool(eligible, load_baselines(paths["baselines"])) if p.probe_id in table]
                pipeline = Pipeline(settings, log=None)
                result = run_audit(make_policy(request.policy, pipeline.selector_config), pool, ReplayOracle(table),
                                   budget=request.budget, seed=request.seed, keep_records=False,
                                   should_cancel=cancel.is_set,
                                   on_step=lambda step: store.add_step(audit_id, step.step, step.model_dump(mode="json")))
                store.set_status(audit_id, "cancelled" if result.stop_reason == "cancelled" else "finished",
                                 stop_reason=result.stop_reason, summary={
                                     "profile": result.profile, "valid_tests": result.valid_tests,
                                     "executions": result.total_executions,
                                     "confirmed_failures": result.confirmed_failures,
                                     "distinct_signatures": result.distinct_signatures,
                                     "spent_cost": result.spent_cost, "pool_size": result.pool_size,
                                     "indeterminate": result.indeterminate})
            except Exception as exc:  # a failed audit is recorded, never lost
                store.set_status(audit_id, "failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                cancel_flags.pop(audit_id, None)

        threading.Thread(target=work, name=f"audit-{audit_id}", daemon=True).start()
        return {"id": audit_id, "status": "queued"}

    @app.get("/api/audits")
    def list_audits() -> list[dict[str, Any]]:
        return store.list()

    @app.get("/api/audits/{audit_id}")
    def get_audit(audit_id: int) -> dict[str, Any]:
        record = store.get(audit_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown audit")
        return record

    @app.post("/api/audits/{audit_id}/cancel")
    def cancel_audit(audit_id: int) -> dict[str, Any]:
        flag = cancel_flags.get(audit_id)
        if flag is None:
            raise HTTPException(status_code=409, detail="audit is not running")
        flag.set()
        return {"id": audit_id, "status": "cancelling"}

    # ------------------------------------------------------------------ frontend
    if (STATIC_DIR / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")
    else:
        @app.get("/", include_in_schema=False, response_class=HTMLResponse)
        def index_placeholder() -> str:
            return ("<h1>RAGspector API</h1><p>The dashboard has not been built yet. Run "
                    "<code>npm install &amp;&amp; npm run build</code> in <code>frontend/</code>, "
                    "or open <a href='/docs'>/docs</a> for the API.</p>")

    return app
