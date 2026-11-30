"""Dashboard backend: FastAPI routes and the SQLite audit store."""

import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ragspector.api.app import create_app  # noqa: E402
from ragspector.api.store import AuditStore  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_data")
    with TestClient(create_app(root)) as test_client:
        response = test_client.post("/api/runs/demo", json={"name": "mock", "n_cases": 12, "seeds": 2})
        assert response.status_code == 200, response.text
        yield test_client


def wait_for(client, audit_id, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = client.get(f"/api/audits/{audit_id}").json()
        if record["status"] in ("finished", "failed", "cancelled"):
            return record
        time.sleep(0.05)
    raise AssertionError("audit did not finish in time")


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["policies"] == ["fixed", "random", "uniform", "adaptive"]


def test_runs_listing_and_overview(client):
    runs = client.get("/api/runs").json()
    assert [r["name"] for r in runs] == ["mock"] and all(runs[0]["artefacts"].values())
    assert runs[0]["source"] == "synthetic"
    overview = client.get("/api/runs/mock/overview").json()
    assert overview["kb"]["articles"] == 60 and overview["baseline"]["cases"] == 12
    assert overview["pool"]["eligible"] > 0 and overview["outcomes"]["probes"] > 0


def test_card_trace_and_comparison(client):
    card = client.get("/api/runs/mock/card").json()
    assert [d["dimension"] for d in card["dimensions"]] == ["query", "retrieval", "noise", "conflict", "order", "faithfulness"]
    assert client.get("/api/runs/mock/card.html").text.startswith("<!doctype html>")
    assert "# RAGspector Reliability Card" in client.get("/api/runs/mock/card.md").text
    trace = client.get("/api/runs/mock/trace").json()
    assert trace and trace[0]["step"] == 1 and "utility" in trace[0]
    comparison = client.get("/api/runs/mock/comparison").json()
    assert comparison["h1"] and comparison["summary"] and comparison["curves"]


def test_unknown_run_and_bad_names(client):
    assert client.get("/api/runs/nope/card").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fetc/card").status_code in (400, 404)
    assert client.post("/api/runs/demo", json={"name": "../evil"}).status_code == 422
    assert client.post("/api/audits", json={"run": "mock", "policy": "oracle"}).status_code == 400
    assert client.post("/api/audits", json={"run": "nope"}).status_code == 404
    assert client.get("/api/audits/99999").status_code == 404


def test_audit_runs_in_background_and_is_persisted(client):
    response = client.post("/api/audits", json={"run": "mock", "policy": "adaptive", "budget": 15, "seed": 2})
    assert response.status_code == 202
    record = wait_for(client, response.json()["id"])
    assert record["status"] == "finished" and record["stop_reason"] == "budget_exhausted"
    assert len(record["steps"]) == record["summary"]["executions"] and record["summary"]["valid_tests"] == 15
    assert set(record["summary"]["profile"]) == {"query", "retrieval", "noise", "conflict", "order", "faithfulness"}
    assert record["steps"][0]["predicted_failure"] == 0.5
    listed = client.get("/api/audits").json()
    assert listed[0]["id"] == record["id"] and listed[0]["policy"] == "adaptive"


def test_same_seed_gives_the_same_trace(client):
    ids = [client.post("/api/audits", json={"run": "mock", "policy": "random", "budget": 10, "seed": 5}).json()["id"]
           for _ in range(2)]
    first, second = (wait_for(client, i) for i in ids)
    assert [s["probe_id"] for s in first["steps"]] == [s["probe_id"] for s in second["steps"]]


def test_store_survives_restart(tmp_path):
    store = AuditStore(tmp_path / "db.sqlite")
    audit_id = store.create("mock", "adaptive", 10, 0)
    store.add_step(audit_id, 1, {"step": 1, "probe_id": "probe_x"})
    store.set_status(audit_id, "running")
    store.close()
    reopened = AuditStore(tmp_path / "db.sqlite")
    record = reopened.get(audit_id)
    # An audit that was running when the server stopped is marked failed, not left hanging.
    assert record["status"] == "failed" and record["error"] == "server restarted"
    assert record["steps"] == [{"step": 1, "probe_id": "probe_x"}]
    reopened.close()
